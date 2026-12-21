import os

import uvicorn
import gradio as gr
from voice_pipeline import handle_call_turn, _call_session, ALGO_OPTIONS, demo
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Literal
from fastrtc import Stream, ReplyOnPause

from tools import TOOLS_BY_NAME, set_session
from voice_pipeline import handle_call_turn, _call_session, ALGO_OPTIONS

app = FastAPI(
    title="SpeakToShop API",
    description="Voice shopping assistant backend",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AddItemRequest(BaseModel):
    product_id: str
    quantity: int = Field(default=1, ge=1, le=20)
    size: Optional[str] = None


def _raise_if_failed(result):
    if isinstance(result, dict) and result.get("success") is False:
        raise HTTPException(status_code=400, detail=result.get("error", "Request failed"))
    return result


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/cart")
def view_cart():
    set_session(_call_session["session_id"])
    return TOOLS_BY_NAME["view_cart"].invoke({})


@app.post("/cart/add")
def add_to_cart(item: AddItemRequest):
    set_session(_call_session["session_id"])
    result = TOOLS_BY_NAME["add_to_cart"].invoke(item.model_dump())
    return _raise_if_failed(result)


@app.get("/search")
def search_products(
    category: Optional[Literal["Clothing", "Accessories", "Home & Kitchen"]] = None,
    max_price: Optional[float] = Query(default=None, ge=0),
    color: Optional[str] = None,
    size: Optional[str] = None
):
    args = {}
    if category is not None:
        args["category"] = category
    if max_price is not None:
        args["max_price"] = max_price
    if color is not None:
        args["color"] = color
    if size is not None:
        args["size"] = size
    return TOOLS_BY_NAME["search_products"].invoke(args)


stream = Stream(
    handler=ReplyOnPause(handle_call_turn, algo_options=ALGO_OPTIONS),
    mode="send-receive",
    modality="audio",
)
stream.mount(app)

app = gr.mount_gradio_app(app, demo, path="/ui")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port)