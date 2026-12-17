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
    target = resolve_target_model(req.model)
    payload = {
        "model": target,
        "messages": strip_unsupported_video_blocks(req.messages),
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
    }
    last_err = ""
    for attempt in range(4):
        resp = requests.post(
            NIM_API_URL,
            headers={
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=240,
        )
        if resp.status_code in (429, 502, 503, 504):
            wait_s = 5 * (2 ** attempt)
            print(f"[proxy] HTTP {resp.status_code} from NIM; retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)
            last_err = resp.text[:400]
            continue
        if not resp.ok:
            raise HTTPException(status_code=resp.status_code, detail=resp.text[:400])
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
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
    raise HTTPException(status_code=429, detail=f"NIM rate-limit/transient error after retries: {last_err}")


def main() -> None:
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
