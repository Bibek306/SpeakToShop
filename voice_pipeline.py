"""
voice_pipeline.py — SpeakToShop: colorful call-only interface with live cart.
"""

import os
import threading
import time
import uuid

import gradio as gr
import numpy as np
from fastrtc import AlgoOptions, ReplyOnPause, WebRTC
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from runtime import compiled_graph
from stt import transcribe_array
from tools import TOOLS_BY_NAME, set_session, view_cart
from tts import synthesize_array

MAX_FAILS = 3

ALGO_OPTIONS = AlgoOptions(audio_chunk_duration=0.6, speech_threshold=0.02)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;700&display=swap');

.gradio-container { background: #FFF9EC !important; }

.hero-header {
    font-family: 'Baloo 2', cursive;
    font-size: 2.2rem;
    color: #2D2A6E;
    margin: 0 0 0.15rem 0;
}
.hero-sub {
    font-family: 'Work Sans', sans-serif;
    color: #57534E;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}

.panel-card {
    background: #FFFFFF !important;
    border-radius: 22px !important;
    padding: 1.4rem 1.6rem !important;
    box-shadow: 0 10px 28px rgba(45, 42, 110, 0.09) !important;
}

.panel-title {
    font-family: 'Baloo 2', cursive;
    font-size: 1.3rem;
    color: #2D2A6E;
    margin-bottom: 0.75rem;
}

.cart-chip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #FFF0EC;
    border-left: 5px solid #FF5D73;
    border-radius: 14px;
    padding: 0.7rem 1rem;
    margin-bottom: 0.55rem;
    font-family: 'Work Sans', sans-serif;
    color: #292524 !important;
}
.cart-chip .qty {
    background: #FF5D73;
    color: white;
    border-radius: 999px;
    padding: 0.15rem 0.65rem;
    font-size: 0.8rem;
    font-weight: 600;
    margin-right: 0.7rem;
}
.cart-total {
    background: #17B890;
    color: white;
    border-radius: 16px;
    padding: 0.85rem 1.1rem;
    text-align: right;
    font-weight: 700;
    font-family: 'Baloo 2', cursive;
    font-size: 1.2rem;
    margin-top: 0.4rem;
}
.cart-empty {
    color: #A8A29E;
    font-style: italic;
    text-align: center;
    padding: 1.5rem 0;
    font-family: 'Work Sans', sans-serif;
}

.latency-row { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.badge {
    border-radius: 999px;
    padding: 0.4rem 0.9rem;
    font-family: 'Work Sans', sans-serif;
    font-size: 0.85rem;
    font-weight: 600;
    color: white;
}
.badge-stt { background: #3D348B; }
.badge-llm { background: #FF5D73; }
.badge-tts { background: #17B890; }
.badge-total { background: #2D2A6E; }
"""

THEME = gr.themes.Soft(
    primary_hue="rose",
    secondary_hue="emerald",
    neutral_hue="stone",
    font=gr.themes.GoogleFont("Work Sans"),
)

if os.getenv("TURN_USERNAME") and os.getenv("TURN_PASSWORD"):
    RTC_CONFIG = {
        "iceServers": [
            {"urls": "stun:stun.relay.metered.ca:80"},
            {
                "urls": "turn:standard.relay.metered.ca:80",
                "username": os.environ["TURN_USERNAME"],
                "credential": os.environ["TURN_PASSWORD"],
            },
            {
                "urls": "turn:standard.relay.metered.ca:80?transport=tcp",
                "username": os.environ["TURN_USERNAME"],
                "credential": os.environ["TURN_PASSWORD"],
            },
            {
                "urls": "turns:standard.relay.metered.ca:443?transport=tcp",
                "username": os.environ["TURN_USERNAME"],
                "credential": os.environ["TURN_PASSWORD"],
            },
        ]
    }
else:
    RTC_CONFIG = {
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": ["stun:stun1.l.google.com:19302"]},
        ]
    }


def _cart_html() -> str:
    set_session(_call_session["session_id"])
    cart = view_cart.invoke({})
    if cart.get("empty"):
        return '<div class="cart-empty">Your cart is empty — start a call and add something!</div>'

    chips = "".join(
        f'<div class="cart-chip">'
        f'<span><span class="qty">{item["quantity"]}x</span> '
        f'<span style="color:#292524;">{item["name"]}</span></span>'
        f'<span style="color:#292524; font-weight:600;">{item["price"] * item["quantity"]} rupees</span>'
        f'</div>'
        for item in cart["items"]
    )
    total_html = f'<div class="cart-total">Total: {cart["total"]} rupees</div>'
    return chips + total_html


def _confirmation_question(payload: dict) -> str:
    action = payload["action"]
    args = payload.get("args", {})

    product_name = None
    if args.get("product_id"):
        try:
            spec = TOOLS_BY_NAME["get_product_specs"].invoke({"product_id": args["product_id"]})
            product_name = spec.get("name")
        except Exception:
            pass

    size = args.get("size")
    size_part = f" in size {size}" if size else ""

    if action == "add_to_cart" and product_name:
        return f"Should I add {args.get('quantity') or 1} {product_name}{size_part} to your cart?"
    if action == "remove_from_cart" and product_name:
        return f"Should I remove {product_name}{size_part} from your cart?"
    if action == "clear_cart":
        return "Should I clear your entire cart?"
    if action == "place_order":
        return "Should I place your order now?"
    if action == "cancel_order" and args.get("order_id"):
        return f"Should I cancel order {args['order_id']}?"
    return f"Are you sure you want to {action.replace('_', ' ')}?"


def _latency_html() -> str:
    last = _call_session.get("last_latency")
    if not last:
        return '<div class="cart-empty">No turns yet — say something to start!</div>'
    return (
        '<div class="latency-row">'
        f'<span class="badge badge-stt">STT {last["stt"]:.2f}s</span>'
        f'<span class="badge badge-llm">LLM {last["llm"]:.2f}s</span>'
        f'<span class="badge badge-tts">TTS {last["tts"]:.2f}s</span>'
        f'<span class="badge badge-total">Total {last["total"]:.2f}s</span>'
        "</div>"
    )


def process_turn(user_text: str, session_id: str, awaiting_confirmation: bool):
    if not user_text or not user_text.strip():
        return "I didn't catch that.", awaiting_confirmation

    set_session(session_id)
    config = {"configurable": {"thread_id": session_id}}

    if awaiting_confirmation:
        result = compiled_graph.invoke(Command(resume=user_text), config=config)
    else:
        result = compiled_graph.invoke(
            {"messages": [HumanMessage(content=user_text)], "just_confirmed": False, "last_action": None},
            config=config,
        )

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        return _confirmation_question(payload), True

    reply = result["messages"][-1].content
    return reply, False


_call_session = {
    "session_id": str(uuid.uuid4()),
    "awaiting_confirmation": False,
    "fail_count": 0,
    "last_latency": None,
}

_turn_lock = threading.Lock()


def _speak(text: str):
    """Synthesize text; return (sample_rate, audio) or None if TTS fails."""
    try:
        return synthesize_array(text)
    except Exception as e:
        print(f"[ERROR] TTS failed: {e!r}")
        return None


def handle_call_turn(audio: tuple[int, np.ndarray]):
    print("[DEBUG] handle_call_turn entered")
    # Prevent FastRTC timeout resets from re-entering an active turn
    if not _turn_lock.acquire(blocking=False):
        print("[DEBUG] Skipping overlapping turn — previous turn still running.")
        return

    try:
        sample_rate, audio_array = audio

        t0 = time.perf_counter()
        try:
            transcript = transcribe_array(audio_array, sample_rate)
        except Exception as e:
            print(f"[ERROR] STT failed: {e!r}")
            return
        t1 = time.perf_counter()
        print(f"[DEBUG] transcript: {transcript!r} (STT: {t1 - t0:.2f}s)")

        if not transcript.strip():
            _call_session["fail_count"] += 1
            if _call_session["fail_count"] >= MAX_FAILS:
                _call_session["fail_count"] = 0
                spoken = _speak("I'm having trouble hearing you. Let's end the call here. Goodbye!")
                if spoken:
                    yield spoken
            return

        _call_session["fail_count"] = 0

        t2 = time.perf_counter()
        try:
            reply_text, next_conf = process_turn(
                transcript, _call_session["session_id"], _call_session["awaiting_confirmation"]
            )
        except Exception as e:
            print(f"[ERROR] process_turn failed: {e!r}")
            reply_text = "Sorry, something went wrong. Could you say that again?"
            next_conf = _call_session["awaiting_confirmation"]
        t3 = time.perf_counter()

        if not isinstance(reply_text, str) or not reply_text.strip():
            reply_text = "Sorry, I didn't catch that. Could you say it again?"

        _call_session["awaiting_confirmation"] = next_conf

        spoken = _speak(reply_text)
        t4 = time.perf_counter()
        if spoken is None:
            return

        stt_time, llm_time, tts_time = t1 - t0, t3 - t2, t4 - t3
        total = t4 - t0
        print(f"[LATENCY] STT: {stt_time:.2f}s | LLM+tools: {llm_time:.2f}s | TTS: {tts_time:.2f}s | Total: {total:.2f}s")
        _call_session["last_latency"] = {"stt": stt_time, "llm": llm_time, "tts": tts_time, "total": total}

        yield spoken
    finally:
        _turn_lock.release()


with gr.Blocks(theme=THEME, css=CUSTOM_CSS, title="SpeakToShop") as demo:
    gr.HTML(
        '<div class="hero-header">🛍️ SpeakToShop</div>'
        '<div class="hero-sub">Your friendly voice-powered shopping companion — just tap and talk.</div>'
    )

    with gr.Row():
        with gr.Column(scale=3, elem_classes=["panel-card"]):
            gr.HTML('<div class="panel-title">📞 Live Voice Call</div>')
            gr.Markdown("Tap the icon and speak naturally — you can interrupt mid-reply, just like a real call.")

            webrtc = WebRTC(
                label="SpeakToShop Call",
                modality="audio",
                mode="send-receive",
                rtc_configuration=RTC_CONFIG,
            )
            webrtc.stream(
                fn=ReplyOnPause(handle_call_turn, algo_options=ALGO_OPTIONS),
                inputs=[webrtc],
                outputs=[webrtc],
            )

        with gr.Column(scale=2):
            with gr.Column(elem_classes=["panel-card"]):
                gr.HTML('<div class="panel-title">🛒 Live Cart</div>')
                cart_display = gr.HTML(_cart_html())
                cart_timer = gr.Timer(2.0)
                cart_timer.tick(fn=_cart_html, outputs=[cart_display])

            with gr.Column(elem_classes=["panel-card"]):
                gr.HTML('<div class="panel-title">⏱️ Last Turn Speed</div>')
                latency_display = gr.HTML(_latency_html())
                latency_timer = gr.Timer(2.0)
                latency_timer.tick(fn=_latency_html, outputs=[latency_display])


if __name__ == "__main__":
    demo.launch()