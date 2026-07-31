"""Parity: MLX sparse attention vs a NumPy transcription of the TileLang kernel.

The kernel cannot run here, so the reference side is written directly from
`sparse_attn_kernel` — plain (not online) softmax, which is the same function.
Cases cover full visibility, partial masking, all-masked rows (where only the sink
remains, so the output must be exactly zero), and multi-chunk sequences.

    python tests/test_sparse_attn.py
"""

import os
import sys

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deepseek_v4_mlx.sparse_attention import sparse_attn


def ref_sparse_attn(q, kv, sink, idx, scale):
    """NumPy transcription of sparse_attn_kernel (inference/kernel.py:277)."""
    b, m, h, d = q.shape
    out = np.zeros((b, m, h, d), dtype=np.float32)
    for bi in range(b):
        for mi in range(m):
            ids = idx[bi, mi]
            gathered = np.stack([kv[bi, t] if t >= 0 else np.zeros(d, np.float32) for t in ids])
            logits = (q[bi, mi] @ gathered.T) * scale        # [h, k]
            logits = np.where(ids[None, :] >= 0, logits, -np.inf)
            mx_ = logits.max(axis=-1)
            mx_ = np.maximum(mx_, sink)                       # sink joins the max
            w = np.exp(logits - mx_[:, None])
            w = np.where(ids[None, :] >= 0, w, 0.0)
            denom = w.sum(-1) + np.exp(sink - mx_)
            out[bi, mi] = (w @ gathered) / denom[:, None]
    return out


def run(tag, b, m, h, d, n, k, mask_frac, chunk, seed=0):
    rng = np.random.default_rng(seed)
    q = (rng.standard_normal((b, m, h, d)) * 0.5).astype(np.float32)
    kv = (rng.standard_normal((b, n, d)) * 0.5).astype(np.float32)
    sink = (rng.standard_normal(h) * 0.5).astype(np.float32)
    idx = rng.integers(0, n, size=(b, m, k)).astype(np.int32)
    if mask_frac > 0:
        idx = np.where(rng.random(idx.shape) < mask_frac, np.int32(-1), idx)

    scale = d ** -0.5
    r = ref_sparse_attn(q, kv, sink, idx, scale)
    o = np.array(sparse_attn(mx.array(q), mx.array(kv), mx.array(sink),
                             mx.array(idx), scale, chunk=chunk))
    dmax = np.abs(o - r).max()
    rel = dmax / max(np.abs(r).max(), 1e-9)
    print(f"  [{tag:30s}] max|Δ|={dmax:.3e} rel={rel:.2e}")
    assert rel < 2e-5, f"{tag}: rel {rel}"
    return o, idx


def main():
    print("sparse attention parity:")
    run("all visible", 2, 12, 8, 64, n=40, k=10, mask_frac=0.0, chunk=256)
    run("30% masked", 2, 12, 8, 64, n=40, k=10, mask_frac=0.3, chunk=256)
    run("80% masked", 2, 12, 8, 64, n=40, k=10, mask_frac=0.8, chunk=256)
    run("chunked (chunk < m)", 2, 40, 8, 64, n=64, k=12, mask_frac=0.2, chunk=16)
    run("single head", 1, 8, 1, 32, n=20, k=6, mask_frac=0.25, chunk=256)

    # all-masked row: only the sink survives, so output must be exactly zero
    rng = np.random.default_rng(5)
    b, m, h, d, n, k = 1, 3, 4, 32, 10, 5
    q = rng.standard_normal((b, m, h, d)).astype(np.float32)
    kv = rng.standard_normal((b, n, d)).astype(np.float32)
    sink = rng.standard_normal(h).astype(np.float32)
    idx = np.full((b, m, k), -1, np.int32)
    o = np.array(sparse_attn(mx.array(q), mx.array(kv), mx.array(sink),
                             mx.array(idx), d ** -0.5))
    print(f"  [{'fully masked -> sink only':30s}] max|out|={np.abs(o).max():.3e} (expect 0)")
    assert np.abs(o).max() == 0.0 and np.isfinite(o).all()

    print("\nSPARSE ATTENTION PARITY PASS")


if __name__ == "__main__":
    main()
