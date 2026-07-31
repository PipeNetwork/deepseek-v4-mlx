"""Gather-based sparse attention — the MLX stand-in for the TileLang kernel.

Each query position attends to an explicit list of KV indices rather than a
contiguous range. Semantics transcribed from ``sparse_attn_kernel`` in
``inference/kernel.py``:

* ``kv`` is a **single** shared vector per position — MLA, so key and value are
  the same tensor, not two projections;
* an index of ``-1`` means "not visible": its logit is ``-inf`` and it contributes
  nothing;
* the learned ``attn_sink`` enters the softmax **denominator only**. It carries no
  value vector, so a head whose real logits are all small attends to essentially
  nothing rather than being forced to distribute weight over whatever is present.

The reference computes this with an online (FlashAttention-style) softmax for
memory reasons. A plain max-subtracted softmax is numerically equivalent; queries
are chunked here so the gathered ``[b, chunk, k, d]`` block stays bounded.
"""

from __future__ import annotations

import mlx.core as mx

NEG_INF = -1e30


def _gather_kv(kv: mx.array, idx: mx.array) -> mx.array:
    """``kv`` [b, n, d], ``idx`` [b, m, k] -> [b, m, k, d], row 0 for negative idx."""
    b, n, d = kv.shape
    flat = kv.reshape(b * n, d)
    safe = mx.maximum(idx, 0).astype(mx.int32)
    base = (mx.arange(b, dtype=mx.int32) * n).reshape(b, 1, 1)
    return flat[(safe + base).reshape(-1)].reshape(*idx.shape, d)


def sparse_attn(q: mx.array, kv: mx.array, attn_sink: mx.array, topk_idxs: mx.array,
                softmax_scale: float, chunk: int = 256) -> mx.array:
    """Attend each query to its own list of KV positions.

    ``q``          [b, m, h, d]
    ``kv``         [b, n, d]      shared key/value (MLA)
    ``attn_sink``  [h]            per-head null-attention logit
    ``topk_idxs``  [b, m, k]      int32, -1 = masked
    returns        [b, m, h, d]
    """
    b, m, h, d = q.shape
    sink = attn_sink.astype(mx.float32).reshape(1, 1, h, 1)

    outs = []
    for start in range(0, m, chunk):
        stop = min(start + chunk, m)
        qc = q[:, start:stop].astype(mx.float32)          # [b, c, h, d]
        ic = topk_idxs[:, start:stop]                     # [b, c, k]
        kvc = _gather_kv(kv, ic).astype(mx.float32)       # [b, c, k, d]

        # [b, c, h, k]
        logits = mx.einsum("bchd,bckd->bchk", qc, kvc) * softmax_scale
        valid = (ic >= 0)[:, :, None, :]
        logits = mx.where(valid, logits, NEG_INF)

        mmax = mx.max(logits, axis=-1, keepdims=True)             # [b, c, h, 1]
        # the sink competes with the real logits for the running max
        mmax = mx.maximum(mmax, sink)
        w = mx.exp(logits - mmax)
        w = mx.where(valid, w, 0.0)
        denom = mx.sum(w, axis=-1, keepdims=True) + mx.exp(sink - mmax)

        o = mx.einsum("bchk,bckd->bchd", w, kvc) / denom
        outs.append(o.astype(q.dtype))

    return mx.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]
