"""Greedy generation with an incremental cache."""

from __future__ import annotations

import mlx.core as mx

from .cache import make_cache


def greedy_generate(model, args, prompt_ids, max_new_tokens: int = 32,
                    eos_id: int | None = 1, max_seq_len: int | None = None,
                    verbose: bool = False):
    """Prefill the prompt, then decode one token at a time against the cache."""
    ids = list(prompt_ids)
    cache = make_cache(args, bsz=1,
                       max_seq_len=max_seq_len or (len(ids) + max_new_tokens + 8))

    logits = model(mx.array([ids]), last_logit_only=True, cache=cache)
    nxt = int(mx.argmax(logits[0, -1]).item())
    ids.append(nxt)
    if verbose:
        print(f"[gen] prefilled {len(prompt_ids)} tokens", flush=True)

    for _ in range(max_new_tokens - 1):
        if eos_id is not None and nxt == eos_id:
            break
        logits = model(mx.array([[nxt]]), last_logit_only=True, cache=cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        ids.append(nxt)
    return ids


def load_tokenizer(path_or_repo: str = "deepseek-ai/DeepSeek-V3"):
    """DeepSeek-V4 ships no tokenizer; V3's matches (same padded 129280 vocab,
    same bos/eos, all V4 special tokens present)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path_or_repo, trust_remote_code=True)
