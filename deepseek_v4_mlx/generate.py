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


V3_TOKENIZER = "deepseek-ai/DeepSeek-V3"


def load_tokenizer(path_or_repo: str | None = None):
    """Load the tokenizer, preferring one bundled with the build.

    DeepSeek-V4 ships **no tokenizer** — the upstream repo has only
    ``encoding/encoding_dsv4.py``, which renders prompt *strings* and imports no
    tokenizer at all. DeepSeek-V3's is the correct one: identical padded
    ``vocab_size`` 129280 over 128815 real tokens (the remaining 465 ids are
    untrained padding slots with no token), ``bos=0``/``eos=1`` matching V4's
    ``generation_config.json``, and every V4 special token present.

    Published builds bundle those files, so pass the model directory and nothing is
    fetched at runtime. Falling back to the V3 repo keeps older local builds working
    but needs network and a live third-party repo — prefer the bundled copy.
    """
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    import json
    import os

    if path_or_repo and os.path.isdir(path_or_repo):
        tk = os.path.join(path_or_repo, "tokenizer.json")
        if os.path.exists(tk):
            # Load the tokenizer file directly. AutoTokenizer.from_pretrained on a
            # build directory reads config.json first and raises on the unknown
            # `deepseek_v4` model_type — so it cannot be used here at all.
            kw = {}
            cfg = os.path.join(path_or_repo, "tokenizer_config.json")
            if os.path.exists(cfg):
                c = json.load(open(cfg))
                for k in ("bos_token", "eos_token", "pad_token", "unk_token"):
                    v = c.get(k)
                    if isinstance(v, dict):
                        v = v.get("content")
                    if v:
                        kw[k] = v
                for k in ("add_bos_token", "add_eos_token", "model_max_length",
                          "clean_up_tokenization_spaces"):
                    if k in c and c[k] is not None:
                        kw[k] = c[k]
            return PreTrainedTokenizerFast(tokenizer_file=tk, **kw)
        path_or_repo = None          # local dir without a bundled tokenizer
    return AutoTokenizer.from_pretrained(path_or_repo or V3_TOKENIZER,
                                         trust_remote_code=True)
