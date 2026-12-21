import threading
import time
import uuid

import gradio as gr
import numpy as np
from fastrtc import AlgoOptions, ReplyOnPause, WebRTC

from runtime import graph_app
from stt import transcribe_array
from tools import set_session, view_cart
from tts import synthesize_audio

# STUN servers so WebRTC can negotiate across Render's NAT/firewall
RTC_CONFIG = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
}

ALGO_OPTIONS = AlgoOptions(
    audio_chunk_duration=0.6,
    started_talking_threshold=0.2,
    speech_threshold=0.1,
)

# Per-process session & turn lock to prevent overlapping LangGraph calls
_call_session = {"thread_id": f"call-{uuid.uuid4().hex[:8]}"}
_turn_lock = threading.Lock()
_last_metrics = {"stt": 0.0, "llm": 0.0, "tts": 0.0, "total": 0.0}


def _format_cart_markdown() -> str:
    set_session(_call_session["thread_id"])
    cart = view_cart.invoke({})
    if cart.get("empty"):
        return "🛒 **Cart is empty.**"
    lines = ["### 🛒 Your Cart"]
    for item in cart["items"]:
        size_str = f" ({item['size']})" if item.get("size") else ""
        lines.append(
            f"- **{item['quantity']}x {item['name']}**{size_str} — {item['price'] * item['quantity']} rupees"
        )
    lines.append(f"\n**Total:** {cart['total']} rupees")
    return "\n".join(lines)


def _format_metrics_markdown() -> str:
    m = _last_metrics
    return (
        f"**Last turn latency:** "
        f"STT `{m['stt']:.2f}s` | LLM `{m['llm']:.2f}s` | "
        f"TTS `{m['tts']:.2f}s` | **Total `{m['total']:.2f}s`**"
    )


def handle_call_turn(audio: tuple[int, np.ndarray]):
    """Process one spoken user turn: STT -> LangGraph -> TTS."""
    if audio is None:
        return

    sample_rate, audio_data = audio
    if audio_data is None or len(audio_data) == 0:
        return

    with _turn_lock:
        t_start = time.perf_counter()
        thread_id = _call_session["thread_id"]
        set_session(thread_id)

        # 1. Speech-to-Text (Groq Whisper API)
        t0 = time.perf_counter()
        user_text = transcribe_array(audio_data, sample_rate)
        t_stt = time.perf_counter() - t0

        if not user_text:
            return

        # 2. Agent Orchestration (LangGraph)
        t0 = time.perf_counter()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = graph_app.get_state(config)

        if snapshot.next:
            # Resuming from a human-in-the-loop confirmation interrupt()
            from langgraph.types import Command
            result = graph_app.invoke(Command(resume=user_text), config=config)
        else:
            from langchain_core.messages import HumanMessage
            result = graph_app.invoke(
                {"messages": [HumanMessage(content=user_text)]}, config=config
            )

        # If paused on an interrupt, speak a brief confirmation prompt
        new_snapshot = graph_app.get_state(config)
        if new_snapshot.next and new_snapshot.tasks:
            intr = new_snapshot.tasks[0].interrupts[0].value
            action = intr.get("action", "do that")
            reply_text = f"Just to confirm, should I go ahead with {action.replace('_', ' ')}?"
        else:
            reply_text = result["messages"][-1].content

        t_llm = time.perf_counter() - t0

        # 3. Text-to-Speech (Edge TTS)
        t0 = time.perf_counter()
        tts_sample_rate, tts_audio = synthesize_audio(reply_text)
        t_tts = time.perf_counter() - t0

        _last_metrics.update(
            {
                "stt": t_stt,
                "llm": t_llm,
                "tts": t_tts,
                "total": time.perf_counter() - t_start,
            }
        )

        yield (tts_sample_rate, tts_audio)


def _reset_session():
    _call_session["thread_id"] = f"call-{uuid.uuid4().hex[:8]}"
    _last_metrics.update({"stt": 0.0, "llm": 0.0, "tts": 0.0, "total": 0.0})
    return _format_cart_markdown(), _format_metrics_markdown()


with gr.Blocks(title="SpeakToShop") as demo:
    gr.Markdown("## 🛍️ SpeakToShop — Voice Shopping Assistant")
    gr.Markdown(
        "Click **Start** to begin a live voice call. Ask to browse products, check specs, "
        "add items to your cart, or place an order."
    )

    with gr.Row():
        with gr.Column(scale=2):
            audio = WebRTC(
                label="SpeakToShop Call",
                modality="audio",
                mode="send-receive",
                rtc_configuration=RTC_CONFIG,
            )
            audio.stream(
                fn=ReplyOnPause(handle_call_turn, algo_options=ALGO_OPTIONS),
                inputs=[audio],
                outputs=[audio],
                time_limit=180,
            )

        with gr.Column(scale=1):
            cart_md = gr.Markdown(_format_cart_markdown())
            metrics_md = gr.Markdown(_format_metrics_markdown())
            with gr.Row():
                refresh_btn = gr.Button("Refresh Cart")
                reset_btn = gr.Button("New Call Session")

    refresh_btn.click(
        fn=lambda: (_format_cart_markdown(), _format_metrics_markdown()),
        outputs=[cart_md, metrics_md],
    )
    reset_btn.click(
        fn=_reset_session,
        outputs=[cart_md, metrics_md],
    )


if __name__ == "__main__":
    demo.launch()