"""
tool_retrieval.py — lightweight BM25 tool-schema retrieval with deterministic dependency expansion.
"""

import re
from rank_bm25 import BM25Okapi

from tools import ALL_TOOLS, TOOLS_BY_NAME

ENABLE_TOOL_RETRIEVAL = True

TOOL_DEPENDENCIES = {
    "add_to_cart": ["view_cart", "place_order"],
    "remove_from_cart": ["view_cart", "place_order"],
    "clear_cart": ["view_cart", "place_order"],
    "search_products": ["get_product_specs", "add_to_cart"],
}

AFFIRMATIONS = {
    "yes", "sure", "go ahead", "okay", "ok", "confirm", "proceed", "yep", "do it", "please"
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# --- Eager Initialization (near-zero RAM & <1ms build time) ---
_corpus = [_tokenize(f"{tool.name.replace('_', ' ')} {tool.description}") for tool in ALL_TOOLS]
_bm25_index = BM25Okapi(_corpus)


def build_tool_retrieval_query(state: dict) -> tuple[str, str]:
    messages = state["messages"]
    last_human = ""
    for m in reversed(messages):
        if type(m).__name__ == "HumanMessage":
            last_human = m.content
            break

    # Look back at the last 3 messages to detect any tool waiting for confirmation
    pending_tool_name = ""
    recent_window = messages[-3:] if len(messages) >= 3 else messages
    for m in reversed(recent_window):
        if type(m).__name__ == "AIMessage" and getattr(m, "tool_calls", None):
            pending_tool_name = m.tool_calls[0]["name"]
            break

    return last_human.strip(), pending_tool_name


def retrieve_top_k_tools(query_text: str, pending_tool_name: str = "", k: int = 8) -> list:
    cleaned = query_text.lower().strip("!.,? ")
    relevant_names = set()

    # Affirmation bypass: if user just confirmed, retrieve the pending tool directly
    if cleaned in AFFIRMATIONS and pending_tool_name:
        relevant_names.add(pending_tool_name)
    else:
        scores = _bm25_index.get_scores(_tokenize(query_text))
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )
        relevant_names = {ALL_TOOLS[i].name for i in ranked_indices[:k]}

    if pending_tool_name:
        relevant_names.add(pending_tool_name)

    # Deterministic dependency expansion
    for name in list(relevant_names):
        for dependent in TOOL_DEPENDENCIES.get(name, []):
            relevant_names.add(dependent)

    return [t for t in ALL_TOOLS if t.name in relevant_names]