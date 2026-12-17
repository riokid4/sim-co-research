"""Standalone NVIDIA NIM proxy for RATs with rate-limit backoff and video-block filtering."""

import os
import re
import time
from typing import Any

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

NIM_API_URL = os.environ.get("NIM_API_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
NVIDIA_API_KEY = os.environ["NVIDIA_API_KEY"]
DEFAULT_MODEL = os.environ.get("NIM_MODEL", "moonshotai/kimi-k3.1-pro")
FALLBACK_MODELS = [
    m.strip()
    for m in os.environ.get(
        "NIM_FALLBACK_MODELS",
        "nvidia/nemotron-3.5-super-vl-120b-a12b,qwen/qwen4-35b-a3b,thinkingmachines/inkling-2-small,thinkingmachines/inkling-2-mini",
    ).split(",")
    if m.strip()
]
HOST = os.environ.get("NIM_PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("NIM_PROXY_PORT", "8111"))

app = FastAPI(title="NVIDIA NIM Proxy for RATs")


class ChatRequest(BaseModel):
    model: str = DEFAULT_MODEL
    messages: list[dict[str, Any]]
    temperature: float = 0.2
    max_tokens: int = 8192


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": DEFAULT_MODEL, "upstream": NIM_API_URL}


def strip_unsupported_video_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = []
            for block in content:
                if block.get("type") == "image_url":
                    url = (block.get("image_url") or {}).get("url", "")
                    if "data:video" in url[:32] or "video/" in url[:32]:
                        continue
                parts.append(block)
            cleaned.append({**msg, "content": parts})
        else:
            cleaned.append(msg)
    return cleaned


def resolve_target_model(requested_model: str) -> str:
    if requested_model.startswith("hosted/"):
        return requested_model.split("hosted/", 1)[1]
    return DEFAULT_MODEL


@app.post("/chat/completions")
def chat_completions(req: ChatRequest) -> dict[str, Any]:
    primary = resolve_target_model(req.model)
    candidates = [primary] + [m for m in FALLBACK_MODELS if m != primary]
    cleaned_msgs = strip_unsupported_video_blocks(req.messages)
    last_status = 503
    last_err = ""
    for target in candidates:
        payload = {
            "model": target,
            "messages": cleaned_msgs,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }
        for attempt in range(3):
            try:
                resp = requests.post(
                    NIM_API_URL,
                    headers={
                        "Authorization": f"Bearer {NVIDIA_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=240,
                )
            except requests.RequestException as exc:
                wait_s = 4 * (2 ** attempt)
                print(f"[proxy] Network/timeout error on {target} ({exc}); retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                last_status = 504
                last_err = str(exc)[:400]
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_s = 4 * (2 ** attempt)
                print(f"[proxy] HTTP {resp.status_code} on {target}; retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                last_status = resp.status_code
                last_err = resp.text[:400]
                continue
            if resp.status_code == 404:
                print(f"[proxy] HTTP 404 on {target}; skipping to next fallback...", flush=True)
                last_status = 404
                last_err = resp.text[:400]
                break
            if not resp.ok:
                raise HTTPException(status_code=resp.status_code, detail=resp.text[:400])
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            if msg.get("content") is None:
                msg["content"] = ""
            if isinstance(msg.get("content"), str):
                msg["content"] = re.sub(r"<think>.*?</think>", "", msg["content"], flags=re.DOTALL).strip()
            usage = data.get("usage", {})
            finish_reason = choice.get("finish_reason", "stop")
            print(
                f"[proxy] model={target} | prompt={usage.get('prompt_tokens')} "
                f"completion={usage.get('completion_tokens')} done={finish_reason}",
                flush=True,
            )
            return data
        print(f"[proxy] {target} unavailable after retries; trying next fallback...", flush=True)
    raise HTTPException(status_code=last_status, detail=f"All NIM models unavailable: {last_err}")


def main() -> None:
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
