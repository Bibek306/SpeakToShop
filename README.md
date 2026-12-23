# 🛍️ SpeakToShop

An interactive, voice-powered e-commerce shopping assistant built with **FastAPI**, **Gradio**, **FastRTC**, and **LangGraph**. Speak naturally to browse products, ask policy questions, manage your cart, and place or track orders—with real-time human-in-the-loop confirmation guardrails.

## ✨ Features

- **Real-Time Voice Call (WebRTC):** Hands-free conversational shopping powered by FastRTC (`ReplyOnPause` + Silero VAD) with interruption support and a thread-safe turn lock.
- **Fast, Lightweight Voice Pipeline:**
  - **STT:** Groq `whisper-large-v3-turbo` API for low-latency speech-to-text.
  - **LLM & Agent Orchestration:** LangGraph ReAct state machine powered by Groq (`openai/gpt-oss-20b`), with conversation summarization and session isolation.
  - **TTS:** `edge-tts` (`en-IN-NeerjaNeural`) for natural Indian-English voice responses.
- **Human-in-the-Loop Guardrails:** State-changing actions (`add_to_cart`, `remove_from_cart`, `clear_cart`, `place_order`, `cancel_order`) pause via LangGraph `interrupt()` and ask for explicit confirmation before executing.
- **Lightweight Retrieval (Zero PyTorch):** Uses `rank-bm25` for both FAQ policy lookups (`data/faq.md`) and dynamic tool-schema retrieval (`tool_retrieval.py`) to keep RAM usage well under 512 MB.
- **SQLite Persistence:** Automatically initializes `data/speaktoshop.db` (`products` and `orders` tables) and seeds the catalog from `data/products.json` on first boot.
- **Live UI Panels:** Displays a real-time shopping cart and per-turn latency breakdown (STT, LLM, TTS, Total).

## 📁 Project Structure

```text
SpeakToShop/
├── app.py              # FastAPI entrypoint mounting the Gradio UI
├── voice_pipeline.py   # Gradio + FastRTC WebRTC call interface & live cart
├── orchestrator.py     # LangGraph ReAct agent, interrupts, and summarization
├── runtime.py          # Compiled LangGraph runtime
├── tools.py            # Shopping, cart, order, and FAQ LangChain tools
├── db.py               # SQLite schema initialization & product seeding
├── stt.py              # Speech-to-text (Groq Whisper API)
├── tts.py              # Text-to-speech (Edge TTS)
├── rag.py              # Lightweight BM25 FAQ retriever
├── tool_retrieval.py   # Lightweight BM25 tool retriever + dependency expansion
├── data/
│   ├── products.json   # Seed catalog for SQLite
│   └── faq.md          # Store policy knowledge base
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md

## Live Demo

Try it here: [speaktoshop.onrender.com/ui](https://speaktoshop.onrender.com/ui)

## Quick Start (Local)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY
uvicorn app:app --reload