# SpeakToShop

A voice-driven e-commerce shopping assistant. No clicking, no typing, no touching a screen — you speak, it shops. Search products, manage a cart, place and track orders, and ask policy questions, all hands-free.

Built as a portfolio project by Bibek, a B.Tech CSE (AI/ML) student, targeting ML/AI internship roles in the Indian job market.

## Why this exists

Most "voice assistant" demos only answer questions — order status, FAQs, that kind of thing. This project is an **automation agent**, not a customer-care bot: it actually *performs* actions (adding to cart, placing orders, cancelling orders) rather than just describing what you could do. The interesting engineering problem isn't the voice pipeline (that's fairly standard) — it's building an agent that can safely take real, state-changing actions from ambiguous spoken input without guessing, hallucinating, or executing something the user didn't actually ask for.

## What it can do

- Search the product catalog by category, price, color, and size, combined
- Get full specifications on a product (material, description, sizes) by name or ID
- Answer policy questions (refund, COD, shipping, exchange, cancellation, warranty, etc.) via retrieval over a real FAQ document
- Add, remove, and clear cart items — with quantity merging (asking to add the same item twice increases quantity rather than creating duplicate lines)
- Place an order, track it by ID, or cancel it (if not yet shipped)
- Handle multi-item requests in one sentence ("add a wallet and a t-shirt") — each action gets its own confirmation, but you never have to repeat yourself between them
- Work identically whether you type or speak

## Architecture

```
Voice input (mic) → faster-whisper (STT) → Orchestrator (LLM + tool-calling loop)
                                                    ↓
                                    Confirmation gate (for state-changing actions)
                                                    ↓
                                         Tool layer (11 functions)
                                                    ↓
                                    Data layer (JSON catalog + orders) + RAG (FAQ)
                                                    ↓
                                          Gradio UI (mirrors live state)
                                                    ↓
                                            edge-tts (TTS) → spoken reply
```

**The orchestrator is a ReAct-style loop, not LangGraph.** It uses LangChain (`ChatGroq`, `bind_tools`, message types) for the LLM/tool-calling layer, but the actual decide → execute → observe → repeat loop is hand-rolled in plain Python. This was a deliberate choice made partway through the build — LangGraph would have worked, but the manual loop is simpler to reason about, easier to explain, and gave full control over the confirmation-gating logic below.

**Every state-changing action is gated, one at a time, with real execution in between.** When the model proposes `add_to_cart`, `remove_from_cart`, `clear_cart`, `place_order`, or `cancel_order`, the loop stops and asks the user to confirm before executing anything. Read-only tools (search, specs, FAQ, view cart, track order) execute immediately, since they can't cause harm.

An earlier design tried to *bundle* multiple state-changing actions into a single confirmation by having the LLM plan several steps ahead against a faked "assume success" state. This caused a cluster of real bugs — duplicate actions, hallucinated arguments, confirmations blind to information gathered earlier in the same turn — because the model was being asked to narrate and reason about a state that didn't actually exist yet. The current design gates **one action at a time**, executes it for real, and only *then* lets the model decide what to do next, now working from genuinely accurate state. This means a multi-item request needs multiple separate "yes" confirmations instead of one bundled one — a deliberate trade-off of a few extra spoken exchanges in return for a system that can't lie to itself about what it's already done.

**Outcome reporting is deterministic, not LLM-generated.** After a confirmed action executes, the "what just happened" message (e.g. "Added to your cart. Your cart now has: Leather Wallet x1. Total is ₹799.") is built directly from the real tool result and a real `view_cart()` call in plain Python — never handed to the LLM to narrate. This was a direct fix for a hallucination where the model would occasionally describe cart contents that didn't match reality. Only the *phrasing of the confirmation question itself* is LLM-generated, which is a much lower-stakes place for an occasional wording slip to occur.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| STT | faster-whisper (`tiny.en`, local) | Free, fast enough after tuning; English-only variant skips language detection |
| LLM | Groq API, `openai/gpt-oss-20b`, tool-calling mode, `reasoning_effort="low"` | Free tier, fast (LPU hardware); `"low"` reasoning cut response time ~7x with no correctness loss in testing — `"medium"` was tried and reverted after it triggered a garbled-generation crash |
| Orchestration | LangChain + a custom ReAct loop | Simpler and more debuggable than LangGraph for this scope (see Architecture) |
| TTS | edge-tts (`en-IN-NeerjaNeural`) | Free, no API key, natural-sounding; replaced Coqui TTS after chronic, long-documented dependency conflicts made it unusable |
| RAG (FAQ) | FAISS + HuggingFace `all-MiniLM-L6-v2` embeddings, `MarkdownHeaderTextSplitter` | Free, local, fast; header-based splitting chosen after character-based splitting was shown to bleed unrelated FAQ topics into the same chunk |
| UI | Gradio (`gr.Blocks`, `gr.Soft` theme) | Native browser mic capture works for remote users with zero install — the reason Gradio was chosen over Streamlit |
| Data | Flat JSON files (`products.json`, `orders.json`) | Intentionally simple for a single-user demo — see Limitations |
| Session state | Python `contextvars`, keyed by a per-browser-session UUID | Isolates each user's cart within one running process |

## Known limitations (by design, not oversight)

- **Single process, in-memory cart state.** `contextvars` correctly isolates concurrent users *within one running Python process*, but wouldn't isolate state across multiple distributed server processes — that would need a shared store like Redis.
- **Flat JSON files, not a database.** No transactions, no concurrent-write safety. Fine for a demo; a real deployment would use SQLite → Postgres.
- **No payment gateway, no real inventory, no real shipping.** The address mentioned when an order is placed ("delivered to your saved address") is cosmetic — no address is actually collected or stored anywhere.
- **No order modification, only cancellation** (and only before an order is marked "shipped"). Modifying an already-placed order was scoped out as unnecessary complexity for a portfolio project.
- **No barge-in.** The assistant can't be interrupted mid-response; this was scoped out early as real added complexity (duplex audio handling) for limited portfolio value.
- **Multi-item requests need one confirmation per action**, not one bundled confirmation — see the Architecture section for why.
- **RAG retrieval isn't always perfectly ranked.** `all-MiniLM-L6-v2` is small and fast, and can occasionally rank a related-but-not-ideal FAQ topic above the best match (e.g. "Warranty" briefly outranking "Refund Policy" for a returns question). A deliberate speed/cost-over-precision trade-off.
- **No formal, automated evaluation suite yet.** Correctness was verified through extensive manual scenario testing during development (which caught and fixed real bugs — see below), not a repeatable, scripted test harness.

## Bugs found and fixed during development

This project surfaced a genuinely interesting set of failure modes worth knowing about, since most of them are general lessons about building LLM agents, not one-off mistakes:

- **Hallucinated tool arguments** — the model once called `place_order` with a fabricated `order_id` it invented, for a function that takes no arguments at all. Fixed with a `_safe_call` wrapper that strips any argument not in the tool's real function signature before execution, using `inspect.signature`.
- **Schema validation crashes** — Groq rejected tool calls whenever the model passed an explicit `null` for an optional parameter, because Python's bare `= None` default doesn't produce a nullable JSON schema. Fixed by typing every optional parameter as `Optional[...]`.
- **Outcome hallucination** — described above; fixed by making post-execution reporting deterministic.
- **Confirmation phrasing bugs** — confirmations initially read raw Python dict syntax aloud via TTS, then over-corrected into dumping full raw tool output, then under-corrected into omitting requested information. Fixed by explicitly gating "should this response include extra details" on whether the user's message actually contained a question, verified via a separate strict LLM classification call rather than inferred from a single blended instruction.
- **Stale confirmation state** — after a gated action was confirmed and executed, its placeholder record in conversation history was never updated with the real result, so the model could re-propose an already-completed action later in the same session. Fixed by overwriting that specific message with the real result immediately after execution.
- **Shared global cart across users** — the cart was originally a single module-level dict, meaning every browser session shared the same cart. Fixed with `contextvars`-based per-session isolation, verified with two concurrent browser sessions.

## Evaluation approach

Correctness was validated through structured manual scenario testing during development, covering: individual tool correctness (ambiguous product matches, out-of-stock handling, empty-cart checkout), orchestrator tool-selection and parameter-extraction accuracy, multi-step and compound command handling, and edge cases specifically designed to probe hallucination and ambiguity handling (a deliberately contradictory command — "remove the only item in the cart and place the order" — was tested and confirmed to fail safely with a clear explanation, rather than crashing or creating a phantom order).

A formal, automated, repeatable evaluation suite (e.g. a scripted set of test scenarios checked against expected tool calls) was not built for this version — the test scenarios above exist as manual verification, not code. That would be the natural next step to make evaluation claims more rigorous and repeatable.

## How this would scale

Honest answer, specific to this codebase's actual current limitations, not generic scaling advice:

1. **State isolation** — move from `contextvars` (single-process) to a shared store (Redis) so multiple server instances can share session state.
2. **Persistence** — move from flat JSON files to a real database (SQLite for a next step, Postgres for real concurrency).
3. **Stateless backend + multiple workers** — separate the Gradio frontend from a stateless API layer that can run multiple workers behind a load balancer.
4. **Vector store** — FAISS is fine in-memory for one process; at scale, a managed vector DB (Pinecone, Weaviate, pgvector) would let multiple workers share one index.
5. **Observability** — structured logging, per-turn latency tracking, and error monitoring don't exist yet and would be necessary before any real deployment.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file with:
```
GROQ_API_KEY=your_key_here
```

Run:
```bash
python app.py
```