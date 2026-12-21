"""
orchestrator.py — LangGraph-based ReAct orchestrator for SpeakToShop.

Flow: call_model -> (route) -> confirm (state-changing, unconfirmed)
                               -> execute_tools (read-only, or confirmed)
confirm() pauses via interrupt(); resume goes back through call_model so the
LLM interprets the user's reply naturally (no separate classifier). A
placeholder ToolMessage is inserted at pause time to satisfy the tool-calling
protocol.
"""

import inspect
from typing import Annotated, Optional
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage, RemoveMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from tool_retrieval import build_tool_retrieval_query, retrieve_top_k_tools, ENABLE_TOOL_RETRIEVAL
from langgraph.types import interrupt
from dotenv import load_dotenv
load_dotenv()

from tools import ALL_TOOLS, TOOLS_BY_NAME

READ_ONLY = {"search_products", "get_product_specs", "view_cart", "track_order", "faq_lookup"}
STATE_CHANGING = {"add_to_cart", "remove_from_cart", "clear_cart", "place_order", "cancel_order"}

SYSTEM_PROMPT = SystemMessage(content="""You are SpeakToShop, an interactive voice shopping assistant.
You have access to tools to browse catalog products, manage the shopping cart, and place or check orders.

Voice Dialogue & Punctuation Rules:
- You are speaking out loud on a phone call. Everything you write will be passed directly to a text-to-speech engine.
- Write ONLY plain conversational sentences.
- NEVER use markdown formatting: absolutely no asterisks (** or *), hashes (#), backticks (`), underscores (_), or tildes (~).
- NEVER use bullet points, list dashes (-), or numbering formats.
- NEVER output emojis, symbols, or icons (such as 🛍️, 📦, :), etc.).
- Keep your answers very brief: 1 to 2 sentences per conversational turn.

Currency & Pricing Rules:
- All catalog prices are in Indian Rupees (INR).
- Always say the word "rupees" after any amount. Example: write "799 rupees" or "1299 rupees".
- NEVER output raw currency symbols like ₹, Rs, or INR codes.

Rules:
- If a detail is ambiguous or missing (which product, which size, which order ID, which colour), ask a
  clarifying question instead of guessing.
- If asked for a recommendation or "what else should I get" without specifics, don't guess at
  what to suggest. Ask what they're looking for — a similar item, a certain price range,
  something to go with what's already in their cart, a different color/size of something they
  liked — then use search_products with whatever they tell you. Never invent a "recommended"
  product without a real search_products result backing it.
- When calling any tool that needs a product_id (add_to_cart, remove_from_cart, get_product_specs,
  get_product_reviews), you MUST use the exact id value from a real search_products or
  get_product_specs result you have already received in this conversation. Never invent, guess,
  or construct a product_id yourself — even if it looks like a reasonable slug or name-based ID.
  CRITICAL WORKFLOW RULES:
    1. NEVER guess or fabricate a `product_id`.
    2. Before adding any item to the cart, you MUST search the catalog using `search_products` to retrieve valid items and their real IDs.
    3. If multiple items match, ask the user to pick one or pick the top match and announce the specific item name to the user.
    4. If you don't have a real id for the item the user means, call search_products or get_product_specs first to get one.
- add_to_cart, remove_from_cart, clear_cart, place_order, and cancel_order all require user
  confirmation before they run. After you propose one of these, the system pauses and the user
  is asked to confirm. When you next see their reply in the conversation:
  - If they clearly confirmed (yes, sure, go ahead, etc.), reissue the EXACT same tool call with
    the EXACT same arguments you proposed before. Do not ask again.
  - If they declined or seem unsure, do NOT reissue the tool call. Just respond in plain text
    acknowledging that you won't proceed.
- Never state that an action succeeded (item added, order placed, etc.) unless you have an
  actual tool result confirming it. If you have not just received a real tool result, you don't
  know it happened.
- Only pass a filter argument to search_products (category, max_price, color, size) if the user
  actually stated it in this conversation. Never add a color, price limit, or size the user
  didn't mention, even if you're trying to be helpful or specific. This includes never inferring
  a color from a material, brand, or descriptive word — only use color if the user named an actual color word.
""")


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    just_confirmed: bool
    last_action: Optional[dict]
    summary: str


# Switched to fresh model with 0 temperature for deterministic tool execution
llm = ChatGroq(model_name="openai/gpt-oss-20b", temperature=0)
llm_with_tools = llm.bind_tools(ALL_TOOLS)


def _safe_call(tool_obj, args: dict):
    sig = inspect.signature(tool_obj.func)
    valid_args = {k: v for k, v in args.items() if k in sig.parameters}
    return tool_obj.invoke(valid_args)


def _cart_summary() -> str:
    cart = TOOLS_BY_NAME["view_cart"].invoke({})
    if cart.get("empty"):
        return "Your cart is now empty."
    lines = [f"{item['quantity']} x {item['name']}" for item in cart["items"]]
    return "Cart: " + ", ".join(lines) + f". Total: {cart['total']} rupees."


def _describe_outcome(action: dict) -> str:
    name = action["tool"]
    result = action["result"]

    if not result.get("success"):
        return f"Sorry, that didn't work: {result.get('error', 'unknown error')}"

    if name == "add_to_cart":
        return "Added to your cart. " + _cart_summary()
    if name == "remove_from_cart":
        return "Removed from your cart. " + _cart_summary()
    if name == "clear_cart":
        return "Your cart has been cleared."
    if name == "place_order":
        order = result["order"]
        return f"Order placed! Your order ID is {order['order_id']}, total {order['total']} rupees."
    if name == "cancel_order":
        return f"Order {result['order']['order_id']} has been cancelled."
    return "Done."


def _safe_trim_cut(messages: list, keep_last: int = 2) -> int:
    """Find a cut index that never separates a tool-calling AIMessage from
    its matching ToolMessage(s) — walks the boundary backward."""
    cut = max(len(messages) - keep_last, 0)

    while cut > 0 and isinstance(messages[cut], ToolMessage):
        cut -= 1

    while cut > 0 and isinstance(messages[cut - 1], AIMessage) and messages[cut - 1].tool_calls:
        cut -= 1

    return cut


def summarize_conversation(state: dict):
    summary = state.get("summary", "")
    
    # Use safe trimming to avoid breaking tool calling protocol
    cut_idx = _safe_trim_cut(state["messages"], keep_last=2)
    messages_to_summarize = state["messages"][:cut_idx]

    if not messages_to_summarize:
        return {"summary": summary}

    prompt = f"""
You are the memory manager for SpeakToShop. Update the ongoing conversation summary.

EXISTING SUMMARY:
{summary or "No previous summary."}

CONVERSATION TURNS TO COMPACT:
{messages_to_summarize}

INSTRUCTIONS:
1. Preserve all factual shopping constraints and active entities VERBATIM:
   - Product IDs (e.g., prod_123, SKU numbers)
   - Sizes, colors, materials, brands, and price constraints
   - Current cart additions, pending confirmations, or delivery notes
2. Drop conversational filler, chit-chat, and polite greetings.
3. Structure your response under these clear headers:
   - Active Constraints: (e.g., "Cotton t-shirts under 2000 rupees, size M")
   - Known Product References: (e.g., "User viewed ID: 104 ('Classic White Tee')")
   - State Progress: (e.g., "Item added to cart; awaiting user confirmation for checkout")

Produce only the updated summary text.
"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
    except Exception as e:
        print(f"[ERROR] summarization failed: {e!r}")
        return {"summary": summary}

    return {
        "summary": response.content,
        "messages": [RemoveMessage(id=m.id) for m in messages_to_summarize],
    }


def call_model(state: AgentState):
    pending_action = state.get("last_action")
    summary = state.get("summary", "")

    if ENABLE_TOOL_RETRIEVAL:
        query_text, pending_tool_name = build_tool_retrieval_query(state)
        candidate_tools = retrieve_top_k_tools(query_text, pending_tool_name, k=8)
        model_with_tools = llm.bind_tools(candidate_tools)
    else:
        model_with_tools = llm_with_tools

    messages = [SYSTEM_PROMPT]
    if summary:
        messages.append(SystemMessage(content=f"Summary of the conversation so far: {summary}"))
    messages += state["messages"]

    try:
        response = model_with_tools.invoke(messages)
    except Exception as e:
        import traceback
        print("\n" + "!" * 60)
        print("THE HIDDEN ERROR WAS:")
        traceback.print_exc()
        print("!" * 60 + "\n")
        response = AIMessage(content="Sorry, could you say that again?")

    if pending_action and not response.tool_calls:
        response = AIMessage(content=_describe_outcome(pending_action))

    return {"messages": [response], "last_action": None}


def confirm(state: AgentState):
    last_message = state["messages"][-1]
    
    call = None
    for c in last_message.tool_calls:
        if c["name"] in STATE_CHANGING:
            call = c
            break

    user_reply = interrupt({"action": call["name"], "args": call["args"]})

    placeholders = [
        ToolMessage(
            content="Awaiting user confirmation — not yet executed.",
            tool_call_id=c["id"],
        )
        for c in last_message.tool_calls
    ]
    return {
        "messages": placeholders + [HumanMessage(content=user_reply)],
        "just_confirmed": True,
    }


def execute_tools(state: AgentState):
    last_message = state["messages"][-1]
    results = []
    last_action = None

    for c in last_message.tool_calls:
        print(f"[DEBUG] Calling {c['name']} with args: {c['args']}")
        try:
            tool_obj = TOOLS_BY_NAME[c["name"]]
            result = _safe_call(tool_obj, c["args"])
        except Exception as e:
            print(f"[ERROR] tool {c['name']} failed: {e!r}")
            result = {"success": False, "error": f"{c['name']} could not be completed"}
        results.append(ToolMessage(content=str(result), tool_call_id=c["id"]))
        if c["name"] in STATE_CHANGING:
            last_action = {"tool": c["name"], "result": result}

    return {"messages": results, "just_confirmed": False, "last_action": last_action}


SUMMARY_TRIGGER_THRESHOLD = 10

def route_after_model(state: AgentState):
    last_message = state["messages"][-1]
    if not last_message.tool_calls:
        if len(state["messages"]) > SUMMARY_TRIGGER_THRESHOLD:
            return "summarize_conversation"
        return END
    if any(c["name"] in STATE_CHANGING for c in last_message.tool_calls):
        return "execute_tools" if state.get("just_confirmed") else "confirm"
    return "execute_tools"


graph = StateGraph(AgentState)
graph.add_node("call_model", call_model)
graph.add_node("confirm", confirm)
graph.add_node("execute_tools", execute_tools)
graph.add_node("summarize_conversation", summarize_conversation)

graph.set_entry_point("call_model")
graph.add_conditional_edges(
    "call_model",
    route_after_model,
    {
        "confirm": "confirm",
        "execute_tools": "execute_tools",
        "summarize_conversation": "summarize_conversation",
        END: END,
    },
)
graph.add_edge("summarize_conversation", END)
graph.add_edge("confirm", "call_model")
graph.add_edge("execute_tools", "call_model")