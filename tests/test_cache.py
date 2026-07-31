"""Decode-vs-prefill consistency: the cache must reproduce full recomputation.

No reference needed — this is a self-consistency property that any correct cache
has. For a prompt of n tokens, the logits for position n+k obtained by prefilling
n and decoding k times must equal the logits from prefilling all n+k at once.

That is a strong test here: it exercises the circular window buffer, the
compressor's rolling span state (including the overlap shift), the indexer's own
state and compressed-KV buffer, and the boundary where a span closes mid-decode.

Prompt lengths are chosen to land on both sides of a span boundary and of the
sliding window.

    python tests/test_cache.py
"""

import os
import sys

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deepseek_v4_mlx.cache import make_cache
from deepseek_v4_mlx.config import ModelArgs
from deepseek_v4_mlx.model import Model

CFG = dict(
    vocab_size=256, dim=128, n_layers=3, n_hash_layers=1, moe_inter_dim=64,
    n_heads=4, head_dim=128, rope_head_dim=64, q_lora_rank=64, o_lora_rank=32,
    o_groups=2, window_size=8, norm_eps=1e-6,
    n_routed_experts=8, n_shared_experts=1, n_activated_experts=3,
    score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0,
    compress_ratios=(0, 4, 128),
    compress_rope_theta=40000.0, original_seq_len=1024, rope_theta=10000.0,
    rope_factor=16.0, beta_fast=32, beta_slow=1,
    index_n_heads=4, index_head_dim=128, index_topk=4,
    hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
)


def randomize(model, rng):
    """Give every parameter a small random value (zeros would hide index bugs)."""
    from mlx.utils import tree_flatten, tree_unflatten
    new = []
    for k, v in tree_flatten(model.parameters()):
        if v.dtype in (mx.int32, mx.int64, mx.uint32):
            new.append((k, mx.array(rng.integers(0, CFG["n_routed_experts"],
                                                 size=v.shape).astype(np.int32))))
        else:
            scale = 0.6 if k.endswith(("norm.weight", "_norm.weight")) else 0.05
            a = (rng.standard_normal(v.shape) * scale).astype(np.float32)
            if k.endswith("norm.weight"):
                a += 1.0
            new.append((k, mx.array(a)))
    model.update(tree_unflatten(new))


def run(tag, n_prompt, n_decode):
    rng = np.random.default_rng(31)
    args = ModelArgs(max_seq_len=n_prompt + n_decode + 16, **CFG)
    model = Model(args)
    randomize(model, rng)

    total = n_prompt + n_decode
    ids = rng.integers(0, CFG["vocab_size"], size=(1, total)).astype(np.int32)

    # --- reference: recompute the whole sequence for each length ---
    full = []
    for k in range(n_decode + 1):
        lg = model(mx.array(ids[:, :n_prompt + k]), last_logit_only=True)
        mx.eval(lg)
        full.append(np.array(lg[0, 0].astype(mx.float32)))

    # --- cached: prefill once, then step ---
    cache = make_cache(args, bsz=1, max_seq_len=total + 16)
    lg = model(mx.array(ids[:, :n_prompt]), last_logit_only=True, cache=cache)
    mx.eval(lg)
    cached = [np.array(lg[0, 0].astype(mx.float32))]
    for k in range(n_decode):
        nxt = ids[:, n_prompt + k:n_prompt + k + 1]
        lg = model(mx.array(nxt), last_logit_only=True, cache=cache)
        mx.eval(lg)
        cached.append(np.array(lg[0, 0].astype(mx.float32)))

    worst = 0.0
    worst_k = -1
    for k, (a, b) in enumerate(zip(full, cached)):
        rel = np.abs(a - b).max() / max(np.abs(a).max(), 1e-9)
        if rel > worst:
            worst, worst_k = rel, k
    agree = np.mean([full[k].argmax() == cached[k].argmax() for k in range(len(full))])
    print(f"  [{tag:32s}] steps={len(full)} worst rel={worst:.2e} (at step {worst_k}) "
          f"argmax {agree*100:.0f}%")
    assert worst < 2e-2, f"{tag}: decode diverges from prefill ({worst:.2e} at step {worst_k})"
    assert agree == 1.0, f"{tag}: argmax disagrees"


def main():
    print("decode vs prefill consistency:")
    run("prompt on span boundary", 16, 6)      # 16 % 4 == 0
    run("prompt mid-span", 14, 6)              # 14 % 4 == 2, partial span replayed
    run("prompt shorter than window", 5, 6)    # 5 < window 8
    run("decode across window wrap", 12, 10)   # crosses window_size 8
    print("\nCACHE CONSISTENCY PASS")


if __name__ == "__main__":
    main()
