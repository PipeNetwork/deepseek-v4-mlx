"""The sparse-attention indexer — a second attention that decides what the first reads.

Each ratio-4 layer runs this alongside its sliding window. It keeps its own
:class:`Compressor` (the Hadamard-rotated, FP4 variant), scores every compressed
span against the current queries, and returns the indices of the top
``index_topk`` spans. Attention then reads its local window **plus exactly those**.

Scoring is deliberately cheap and low-precision: queries are Hadamard-rotated and
FP4-simulated, scores are ReLU'd before a learned per-head weighting collapses the
head axis. Positions the query may not see are marked ``-1`` rather than dropped,
so the returned index block stays rectangular for the gather downstream.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .compressor import Compressor
from .config import ModelArgs
from .fakequant import fake_quant_fp4
from .layers import apply_rotary_emb, hadamard_transform

NEG_INF = -1e30


class Indexer(nn.Module):
    def __init__(self, args: ModelArgs, compress_ratio: int = 4):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.compress_ratio = compress_ratio
        self.softmax_scale = self.head_dim ** -0.5

        self.wq_b = nn.Linear(args.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.weights_proj = nn.Linear(args.dim, self.n_heads, bias=False)
        self.compressor = Compressor(args, compress_ratio, self.head_dim, rotate=True)

    def __call__(self, x: mx.array, qr: mx.array, cos: mx.array, sin: mx.array,
                 offset: int):
        """Prefill: choose compressed spans for every query position.

        ``x``  [b, s, dim]        — hidden state, feeds the compressor and weighting
        ``qr`` [b, s, q_lora_rank] — the shared low-rank query, before wq_b
        ``offset`` — where compressed entries begin in attention's KV cache, so the
        returned indices address that cache directly.

        Returns ``[b, s, k]`` int32 indices, with ``-1`` marking "not visible".
        """
        bsz, seqlen, _ = x.shape
        ratio, rd = self.compress_ratio, self.rope_head_dim

        q = self.wq_b(qr).reshape(bsz, seqlen, self.n_heads, self.head_dim)
        rot = apply_rotary_emb(q[..., -rd:], cos[:seqlen], sin[:seqlen])
        q = mx.concatenate([q[..., :-rd], rot], axis=-1)
        q = hadamard_transform(q)
        q = fake_quant_fp4(q, 32)

        kv = self.compressor(x, cos, sin)          # [b, nb, head_dim] or None
        if kv is None:
            return None
        nb = kv.shape[1]

        # per-head score, ReLU'd, then collapsed by a learned per-head weight
        w = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        scores = mx.einsum("bshd,btd->bsht", q.astype(mx.float32), kv.astype(mx.float32))
        scores = mx.maximum(scores, 0.0) * w[..., None].astype(mx.float32)
        scores = mx.sum(scores, axis=2)            # [b, s, nb]

        # span t is visible to query s only once the span is complete: t < (s+1)//ratio
        vis = mx.arange(nb)[None, :] < (mx.arange(1, seqlen + 1)[:, None] // ratio)
        scores = scores + mx.where(vis, 0.0, NEG_INF)[None]

        k = min(self.index_topk, nb)
        # argpartition yields unsigned indices; go to int32 before the -1 sentinel
        idx = mx.argpartition(-scores, k - 1, axis=-1)[..., :k].astype(mx.int32)

        # invisible spans may still be picked when fewer than k are visible; mark them
        picked_vis = mx.take_along_axis(
            mx.broadcast_to(vis[None], (bsz, seqlen, nb)), idx, axis=-1)
        return mx.where(picked_vis, idx + offset, mx.array(-1, mx.int32))

    def step(self, x: mx.array, qr: mx.array, cos: mx.array, sin: mx.array,
             pos: int, cache, offset: int):
        """Decode one token: extend the compressed index, then pick top-k spans."""
        rd = self.rope_head_dim
        bsz = x.shape[0]

        pooled = self.compressor.step(x, pos, cache.idx_comp, cos, sin)
        if pooled is not None:
            cache._adopt(pooled.dtype)
            cache.idx_kv[:, pos // self.compress_ratio] = pooled[:, 0]

        nb = (pos + 1) // self.compress_ratio
        if nb <= 0:
            return None

        q = self.wq_b(qr).reshape(bsz, 1, self.n_heads, self.head_dim)
        rot = apply_rotary_emb(q[..., -rd:], cos[pos:pos + 1], sin[pos:pos + 1])
        q = mx.concatenate([q[..., :-rd], rot], axis=-1)
        q = fake_quant_fp4(hadamard_transform(q), 32)

        kv = cache.idx_kv[:, :nb]
        w = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        scores = mx.einsum("bshd,btd->bsht", q.astype(mx.float32), kv.astype(mx.float32))
        scores = mx.maximum(scores, 0.0) * w[..., None].astype(mx.float32)
        scores = mx.sum(scores, axis=2)                        # [b, 1, nb]

        k = min(self.index_topk, nb)
        idx = mx.argpartition(-scores, k - 1, axis=-1)[..., :k].astype(mx.int32)
        return idx + offset
