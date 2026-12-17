"""Standalone OpenAI-compatible Molmo-7B-D-0924 pointing server (4-bit NF4 + FP16 vision)."""

import base64
import io
import os
import threading
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    BitsAndBytesConfig,
    GenerationConfig,
)

MODEL_ID = os.environ.get("MOLMO_MODEL_ID", "allenai/Molmo-7B-D-0924")
HOST = os.environ.get("MOLMO_HOST", "127.0.0.1")
PORT = int(os.environ.get("MOLMO_PORT", "8122"))

BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    llm_int8_skip_modules=[
        "model.vision_backbone",
        "model.transformer.ff_out",
        "model.transformer.ln_f",
    ],
)

proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=BNB_CONFIG,
    device_map={"": 0},
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
LOCK = threading.Lock()
app = FastAPI(title="Molmo-7B Pointing Server")


class ChatReq(BaseModel):
    model: str = MODEL_ID
    messages: list[dict[str, Any]]
    max_tokens: int = 128


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model": MODEL_ID, "device": str(model.device)}


def extract_texts_and_images(messages: list[dict[str, Any]]) -> tuple[list[str], list[Image.Image]]:
    texts: list[str] = []
    images: list[Image.Image] = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    b64 = url.split(",", 1)[1] if "," in url else url
                    images.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
    return texts, images


@app.post("/v1/chat/completions")
def chat_completions(req: ChatReq) -> dict[str, Any]:
    texts, images = extract_texts_and_images(req.messages)
    inputs = proc.process(images=images if images else None, text="\n".join(texts).strip())
    inputs = {k: v.to(model.device).unsqueeze(0) for k, v in inputs.items()}
    if "images" in inputs:
        inputs["images"] = inputs["images"].to(torch.float16)
    with LOCK, torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        out = model.generate_from_batch(
            inputs,
            GenerationConfig(max_new_tokens=req.max_tokens, stop_strings="<|endoftext|>"),
            tokenizer=proc.tokenizer,
        )
    reply = proc.tokenizer.decode(
        out[0, inputs["input_ids"].size(1):],
        skip_special_tokens=True,
    ).strip()
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ]
    }


def main() -> None:
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
