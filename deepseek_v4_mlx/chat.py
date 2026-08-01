"""Chat interface — prompt formatting, thinking modes and tool calls.

DeepSeek-V4 is a *reasoning* model: raw completion (``greedy_generate`` on plain text)
works but bypasses the whole chat protocol. The real format lives in DeepSeek's
``encoding_dsv4.py``, vendored beside this module (MIT, © DeepSeek, unmodified) so a
downloaded build is self-contained.

Two thinking modes, which differ in how the assistant turn is opened:

* ``"chat"``      — prompt ends ``<｜Assistant｜></think>``; the model answers directly.
* ``"thinking"``  — prompt ends ``<｜Assistant｜><think>``; the model reasons, emits
  ``</think>``, then answers. ``reasoning_effort`` (``"low"``/``"high"``/``"max"``)
  applies only here.

The returned dict separates ``reasoning_content`` from ``content``, so the thinking
block is available without being mixed into the answer.

    from deepseek_v4_mlx.load import load
    from deepseek_v4_mlx.chat import chat
    from deepseek_v4_mlx.generate import load_tokenizer

    model, args = load("dsv4-mixed")
    tok = load_tokenizer("dsv4-mixed")
    out = chat(model, args, tok, [{"role": "user", "content": "What is 15 x 4?"}])
    print(out["content"])
"""

from __future__ import annotations

import mlx.core as mx

from . import encoding_dsv4 as E
from .cache import make_cache

THINKING_MODES = ("chat", "thinking")
REASONING_EFFORTS = ("low", "high", "max")


def build_prompt(messages: list[dict], thinking_mode: str = "chat",
                 reasoning_effort: str | None = None, **kw) -> str:
    """Render messages into the V4 prompt string.

    ``messages`` follows the OpenAI shape; ``tools`` may be attached to a message per
    ``encoding_dsv4``. The BOS token is inserted **as text** here, which is why the
    tokenizer must not add another (`add_bos_token: false` in the shipped config).
    """
    if thinking_mode not in THINKING_MODES:
        raise ValueError(f"thinking_mode must be one of {THINKING_MODES}")
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}")
    return E.encode_messages(messages, thinking_mode=thinking_mode,
                             reasoning_effort=reasoning_effort, **kw)


def generate_completion(model, args, tok, prompt: str, max_new_tokens: int = 512,
                        eos_id: int | None = None, verbose: bool = False):
    """Greedy-decode one assistant turn. Returns (text, stopped_on_eos, n_tokens)."""
    if eos_id is None:
        eos_id = tok.convert_tokens_to_ids(E.eos_token)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    cache = make_cache(args, bsz=1, max_seq_len=len(ids) + max_new_tokens + 8)

    logits = model(mx.array([ids]), last_logit_only=True, cache=cache)
    nxt = int(mx.argmax(logits[0, -1]).item())
    out, hit_eos = [], False
    for _ in range(max_new_tokens):
        if nxt == eos_id:
            hit_eos = True
            break
        out.append(nxt)
        logits = model(mx.array([[nxt]]), last_logit_only=True, cache=cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        if verbose and len(out) % 16 == 0:
            print(f"[chat] {len(out)} tokens", flush=True)
    return tok.decode(out), hit_eos, len(out)


def stream_completion(model, args, tok, prompt: str, thinking_mode: str = "chat",
                      max_new_tokens: int = 512, eos_id: int | None = None):
    """Yield ``(kind, delta)`` as the turn is generated; ``kind`` is 'reasoning' or 'content'.

    Deltas come from re-decoding the whole token list and diffing against what has
    already been emitted, rather than decoding each token alone — a single BPE token
    can be a partial UTF-8 sequence, and decoding it in isolation yields replacement
    characters mid-word for anything non-ASCII.

    In thinking mode the split point is the ``</think>`` marker: everything before it
    is reasoning, everything after is the answer.

    The final item is always ``("done", n_tokens)`` so a caller can tell truncation
    from a natural stop — deltas and tokens are not one-to-one (a delta covers
    whatever new text decoding produced), so counting yields would misreport it.
    """
    if eos_id is None:
        eos_id = tok.convert_tokens_to_ids(E.eos_token)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    cache = make_cache(args, bsz=1, max_seq_len=len(ids) + max_new_tokens + 8)

    logits = model(mx.array([ids]), last_logit_only=True, cache=cache)
    nxt = int(mx.argmax(logits[0, -1]).item())

    out: list[int] = []
    emitted = 0
    in_reasoning = thinking_mode == "thinking"
    for _ in range(max_new_tokens):
        if nxt == eos_id:
            break
        out.append(nxt)
        text = tok.decode(out)
        if len(text) > emitted:
            delta, emitted = text[emitted:], len(text)
            if in_reasoning and E.thinking_end_token in text:
                # the marker just completed — split this delta around it
                head, _, tail = delta.partition(E.thinking_end_token)
                if head:
                    yield "reasoning", head
                in_reasoning = False
                if tail:
                    yield "content", tail
            else:
                yield ("reasoning" if in_reasoning else "content"), delta
        logits = model(mx.array([[nxt]]), last_logit_only=True, cache=cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
    yield "done", len(out)


def chat(model, args, tok, messages: list[dict], thinking_mode: str = "chat",
         reasoning_effort: str | None = None, max_new_tokens: int = 512,
         verbose: bool = False) -> dict:
    """One assistant turn. Returns the parsed message dict.

    Keys: ``role``, ``content``, ``reasoning_content``, ``tool_calls`` (OpenAI format).

    The parser requires a well-formed turn *including* the EOS token, so the raw text
    is returned under ``content`` with ``truncated: True`` when generation hit
    ``max_new_tokens`` first — raising there would throw away a usable partial answer.
    """
    prompt = build_prompt(messages, thinking_mode, reasoning_effort)
    text, hit_eos, n = generate_completion(model, args, tok, prompt,
                                           max_new_tokens=max_new_tokens, verbose=verbose)
    if not hit_eos:
        # Truncated turns cannot go through the strict parser, but a thinking turn
        # that already closed its block is still separable — otherwise the reasoning,
        # the `</think>` marker and the partial answer all arrive glued together.
        reasoning = ""
        if thinking_mode == "thinking" and E.thinking_end_token in text:
            reasoning, _, text = text.partition(E.thinking_end_token)
        return {"role": "assistant", "content": text, "reasoning_content": reasoning,
                "tool_calls": [], "truncated": True, "tokens": n}
    try:
        msg = E.parse_message_from_completion_text(text + E.eos_token, thinking_mode)
    except Exception as e:
        # malformed turn — surface the raw text rather than losing it
        return {"role": "assistant", "content": text, "reasoning_content": "",
                "tool_calls": [], "parse_error": str(e), "tokens": n}
    msg["truncated"] = False
    msg["tokens"] = n
    return msg
