"""OpenAI-compatible server for a DeepSeek-V4 MLX build.

Loads one build and serves `/v1/chat/completions`, so any OpenAI-shaped client — `hi`,
`curl`, an SDK — can drive it:

    python scripts/serve.py /path/DeepSeek-V4-Flash-8bit --port 8080

    [profiles.dsv4]                       # hi.toml
    provider  = "ollama"                  # OpenAI wire format, no API key
    model     = "deepseek-v4-flash"
    base_url  = "http://127.0.0.1:8080/v1"

**Requests are serialised.** The model holds a single KV/compressor cache per
generation and weights are hundreds of GB; running two turns concurrently would either
corrupt the cache or double the memory. A lock queues them instead of failing.

**Thinking mode** is selected by the request, in precedence order:

1. an explicit ``thinking_mode`` field (``"chat"`` / ``"thinking"``);
2. OpenAI's ``reasoning_effort`` — its ``low|medium|high`` map onto V4's
   ``low|high|max``, and its presence implies thinking mode;
3. a model name ending in ``-thinking``.

Reasoning is returned in a separate ``reasoning_content`` field (the convention
DeepSeek's own API uses) rather than being folded into ``content``, and is streamed as
its own delta so a client can render it apart from the answer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from deepseek_v4_mlx.chat import (REASONING_EFFORTS, THINKING_MODES, build_prompt,
                                  chat as chat_once, stream_completion)
from deepseek_v4_mlx.generate import load_tokenizer
from deepseek_v4_mlx.load import load

# OpenAI's effort levels -> V4's. OpenAI has no "max"; "high" is the strongest it sends.
_EFFORT_MAP = {"low": "low", "medium": "high", "high": "max", "minimal": "low"}

STATE: dict = {}
LOCK = threading.Lock()
app = FastAPI(title="deepseek-v4-mlx")


class ChatRequest(BaseModel):
    messages: list[dict]
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    thinking_mode: str | None = None
    reasoning_effort: str | None = None
    tools: list[dict] | None = None


def resolve_mode(req: ChatRequest) -> tuple[str, str | None]:
    """Decide (thinking_mode, reasoning_effort) from an OpenAI-shaped request."""
    effort = None
    if req.reasoning_effort:
        effort = _EFFORT_MAP.get(req.reasoning_effort.lower())
        if effort is None:
            raise HTTPException(400, f"reasoning_effort must be one of "
                                     f"{sorted(_EFFORT_MAP)} or {list(REASONING_EFFORTS)}")
    if req.thinking_mode:
        if req.thinking_mode not in THINKING_MODES:
            raise HTTPException(400, f"thinking_mode must be one of {list(THINKING_MODES)}")
        return req.thinking_mode, effort
    if effort:
        return "thinking", effort
    if req.model and req.model.endswith("-thinking"):
        return "thinking", None
    return "chat", None


def attach_tools(messages: list[dict], tools: list[dict] | None) -> list[dict]:
    """encoding_dsv4 reads tools off the message, not a top-level field."""
    if not tools:
        return messages
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "user":
            m.setdefault("tools", tools)
            break
    return out


@app.get("/v1/models")
def list_models():
    mid = STATE["model_id"]
    return {"object": "list", "data": [
        {"id": mid, "object": "model", "owned_by": "pipenetwork"},
        {"id": f"{mid}-thinking", "object": "model", "owned_by": "pipenetwork"},
    ]}


@app.get("/health")
def health():
    return {"status": "ok", "model": STATE["model_id"],
            "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 1)}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    if not req.messages:
        raise HTTPException(400, "messages must not be empty")
    mode, effort = resolve_mode(req)
    n = req.max_completion_tokens or req.max_tokens or 512
    messages = attach_tools(req.messages, req.tools)
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    mid = req.model or STATE["model_id"]

    if not req.stream:
        with LOCK:
            r = chat_once(STATE["model"], STATE["args"], STATE["tok"], messages,
                          thinking_mode=mode, reasoning_effort=effort, max_new_tokens=n)
        msg: dict = {"role": "assistant", "content": r["content"]}
        if r.get("reasoning_content"):
            msg["reasoning_content"] = r["reasoning_content"]
        if r.get("tool_calls"):
            msg["tool_calls"] = r["tool_calls"]
        finish = "tool_calls" if r.get("tool_calls") else \
                 "length" if r.get("truncated") else "stop"
        return {"id": cid, "object": "chat.completion", "created": created, "model": mid,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"completion_tokens": r.get("tokens", 0)}}

    def sse():
        def frame(delta: dict, finish=None):
            return "data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk", "created": created,
                "model": mid,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }) + "\n\n"

        yield frame({"role": "assistant", "content": ""})
        prompt = build_prompt(messages, mode, effort)
        produced = 0
        # Hold the lock for the whole stream: the cache is per-generation state and a
        # second request interleaving into it would corrupt both turns.
        with LOCK:
            for kind, delta in stream_completion(STATE["model"], STATE["args"],
                                                 STATE["tok"], prompt,
                                                 thinking_mode=mode, max_new_tokens=n):
                if kind == "done":
                    produced = delta
                    break
                yield frame({"reasoning_content": delta} if kind == "reasoning"
                            else {"content": delta})
        yield frame({}, finish="length" if produced >= n else "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-id", default="deepseek-v4-flash")
    ap.add_argument("--wired-limit-gb", type=int, default=450)
    ap.add_argument("--warmup", action="store_true",
                    help="run one token at startup so the first real request is not "
                         "paying to page the whole model in from disk")
    a = ap.parse_args()

    try:
        mx.set_wired_limit(int(a.wired_limit_gb * 1e9))
    except Exception as e:
        print(f"[serve] wired limit: {e}", flush=True)

    print(f"[serve] loading {a.model_path}", flush=True)
    t0 = time.time()
    model, args = load(a.model_path, lazy=True)
    tok = load_tokenizer(a.model_path)
    STATE.update(model=model, args=args, tok=tok, model_id=a.model_id)
    print(f"[serve] loaded in {time.time()-t0:.0f}s", flush=True)

    if a.warmup:
        t0 = time.time()
        chat_once(model, args, tok, [{"role": "user", "content": "hi"}], max_new_tokens=1)
        print(f"[serve] warmup {time.time()-t0:.0f}s, "
              f"resident ~{mx.get_peak_memory()/1e9:.0f} GB", flush=True)

    import uvicorn
    print(f"[serve] http://{a.host}:{a.port}/v1  model_id={a.model_id}", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
