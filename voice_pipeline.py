"""voice_pipeline.py — SpeakToShop: voice-only shopping interface with live cart."""

import logging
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MAX_FAILS = 3
ALGO_OPTIONS = AlgoOptions(audio_chunk_duration=0.6, speech_threshold=0.02)

THEME = gr.themes.Soft(
    primary_hue="rose",
    secondary_hue="emerald",
    neutral_hue="stone",
    font=gr.themes.GoogleFont("Work Sans"),
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;700&display=swap');
.gradio-container { background: #FFF9EC !important; }
.hero-header { font-family: 'Baloo 2', cursive; font-size: 2.2rem; color: #2D2A6E; margin: 0 0 .15rem; }
.hero-sub { font-family: 'Work Sans', sans-serif; color: #57534E; font-size: 1rem; margin-bottom: 1.5rem; }
.panel-card { background: #FFF !important; border-radius: 22px !important; padding: 1.4rem 1.6rem !important; box-shadow: 0 10px 28px rgba(45,42,110,.09) !important; }
.panel-title { font-family: 'Baloo 2', cursive; font-size: 1.3rem; color: #2D2A6E; margin-bottom: .75rem; }
.cart-chip { display: flex; justify-content: space-between; align-items: center; background: #FFF0EC; border-left: 5px solid #FF5D73; border-radius: 14px; padding: .7rem 1rem; margin-bottom: .55rem; font-family: 'Work Sans', sans-serif; color: #292524 !important; }
.cart-chip .qty { background: #FF5D73; color: #FFF; border-radius: 999px; padding: .15rem .65rem; font-size: .8rem; font-weight: 600; margin-right: .7rem; }
.cart-total { background: #17B890; color: #FFF; border-radius: 16px; padding: .85rem 1.1rem; text-align: right; font: 700 1.2rem 'Baloo 2', cursive; margin-top: .4rem; }
.cart-empty { color: #A8A29E; font-style: italic; text-align: center; padding: 1.5rem 0; font-family: 'Work Sans', sans-serif; }
.latency-row { display: flex; gap: .5rem; flex-wrap: wrap; }
.badge { border-radius: 999px; padding: .4rem .9rem; font: 600 .85rem 'Work Sans', sans-serif; color: #FFF; }
.badge-stt { background: #3D348B; } .badge-llm { background: #FF5D73; }
.badge-tts { background: #17B890; } .badge-total { background: #2D2A6E; }
"""


def _build_rtc_config() -> dict:
    user, pwd = os.getenv("TURN_USERNAME"), os.getenv("TURN_PASSWORD")
    if not (user and pwd):
        return {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
    turn_urls = [
        "turn:standard.relay.metered.ca:80",
        "turn:standard.relay.metered.ca:80?transport=tcp",
        "turns:standard.relay.metered.ca:443?transport=tcp",
    ]
    return {
        "iceServers": [{"urls": "stun:stun.relay.metered.ca:80"}]
        + [{"urls": u, "username": user, "credential": pwd} for u in turn_urls]
    }


RTC_CONFIG = _build_rtc_config()

_call_session = {
    "session_id": str(uuid.uuid4()),
    "awaiting_confirmation": False,
    "fail_count": 0,
    "last_latency": None,
}
_turn_lock = threading.Lock()


def _cart_html() -> str:
    set_session(_call_session["session_id"])
    cart = view_cart.invoke({})
    if cart.get("empty"):
        return '<div class="cart-empty">Your cart is empty — start a call and add something!</div>'

    chips = "".join(
        f'<div class="cart-chip">'
        f'<span style="color:#292524 !important;"><span class="qty">{i["quantity"]}x</span> {i["name"]}</span>'
        f'<span style="color:#292524 !important;"><b>{i["price"] * i["quantity"]} rupees</b></span>'
        f"</div>"
        for i in cart["items"]
    )
    return f'{chips}<div class="cart-total">Total: {cart["total"]} rupees</div>'


def _latency_html() -> str:
    last = _call_session["last_latency"]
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


def _refresh_panels() -> tuple[str, str]:
    return _cart_html(), _latency_html()


def _confirmation_question(payload: dict) -> str:
    action, args = payload["action"], payload.get("args", {})
    name = None
    if args.get("product_id"):
        try:
            name = TOOLS_BY_NAME["get_product_specs"].invoke({"product_id": args["product_id"]}).get("name")
        except Exception:
            pass

    size_part = f" in size {args['size']}" if args.get("size") else ""
    templates = {
        "add_to_cart": name and f"Should I add {args.get('quantity') or 1} {name}{size_part} to your cart?",
        "remove_from_cart": name and f"Should I remove {name}{size_part} from your cart?",
        "clear_cart": "Should I clear your entire cart?",
        "place_order": "Should I place your order now?",
        "cancel_order": args.get("order_id") and f"Should I cancel order {args['order_id']}?",
    }
    return templates.get(action) or f"Are you sure you want to {action.replace('_', ' ')}?"


def process_turn(user_text: str, session_id: str, awaiting_confirmation: bool) -> tuple[str, bool]:
    if not user_text or not user_text.strip():
        return "I didn't catch that.", awaiting_confirmation

    set_session(session_id)
    config = {"configurable": {"thread_id": session_id}}
    payload = (
        Command(resume=user_text)
        if awaiting_confirmation
        else {"messages": [HumanMessage(content=user_text)], "just_confirmed": False, "last_action": None}
    )

    result = compiled_graph.invoke(payload, config=config)
    if "__interrupt__" in result:
        return _confirmation_question(result["__interrupt__"][0].value), True
    return result["messages"][-1].content, False


def _speak(text: str):
    try:
        return synthesize_array(text)
    except Exception as e:
        log.error("TTS failed: %r", e)
        return None


def handle_call_turn(audio: tuple[int, np.ndarray]):
    if not _turn_lock.acquire(blocking=False):
        log.debug("Skipping overlapping turn — previous turn still running.")
        return

    try:
        sample_rate, audio_array = audio

        # 1. Speech-to-Text
        t0 = time.perf_counter()
        try:
            transcript = transcribe_array(audio_array, sample_rate)
        except Exception as e:
            log.error("STT failed: %r", e)
            return
        t1 = time.perf_counter()
        log.info("Transcript: %r (STT: %.2fs)", transcript, t1 - t0)

        if not transcript.strip():
            _call_session["fail_count"] += 1
            if _call_session["fail_count"] >= MAX_FAILS:
                _call_session["fail_count"] = 0
                if spoken := _speak("I'm having trouble hearing you. Let's end the call here. Goodbye!"):
                    yield spoken
            return
        _call_session["fail_count"] = 0

        # 2. Agent / LangGraph
        t2 = time.perf_counter()
        try:
            reply_text, next_conf = process_turn(
                transcript, _call_session["session_id"], _call_session["awaiting_confirmation"]
            )
        except Exception as e:
            log.error("process_turn failed: %r", e)
            reply_text = "Sorry, something went wrong. Could you say that again?"
            next_conf = _call_session["awaiting_confirmation"]
        t3 = time.perf_counter()

        if not isinstance(reply_text, str) or not reply_text.strip():
            reply_text = "Sorry, I didn't catch that. Could you say it again?"
        _call_session["awaiting_confirmation"] = next_conf

        # 3. Text-to-Speech
        spoken = _speak(reply_text)
        t4 = time.perf_counter()
        if spoken is None:
            return

        metrics = {"stt": t1 - t0, "llm": t3 - t2, "tts": t4 - t3, "total": t4 - t0}
        _call_session["last_latency"] = metrics
        log.info(
            "Latency | STT: %.2fs | LLM+tools: %.2fs | TTS: %.2fs | Total: %.2fs",
            metrics["stt"], metrics["llm"], metrics["tts"], metrics["total"],
        )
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
            with gr.Column(elem_classes=["panel-card"]):
                gr.HTML('<div class="panel-title">⏱️ Last Turn Speed</div>')
                latency_display = gr.HTML(_latency_html())

    gr.Timer(2.0).tick(fn=_refresh_panels, outputs=[cart_display, latency_display])


if __name__ == "__main__":
    demo.launch()