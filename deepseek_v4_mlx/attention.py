"""DeepSeek-V4 attention — MLA over a sliding window plus selected compressed spans.

Shape of one layer:

* queries go through a low-rank bottleneck (``wq_a`` -> ``q_norm`` -> ``wq_b``),
  then get a **weightless** per-head RMS normalization;
* a single shared KV vector per position (MLA) — key and value are the same tensor;
* every layer attends to the last ``window_size`` tokens; compression layers also
  attend to a set of pooled spans, chosen by :class:`Indexer` at ratio 4 or taken
  wholesale at ratio 128;
* the output has the rotary embedding applied **in reverse** before a grouped
  low-rank projection (``wo_a`` per group, then a shared ``wo_b``).

Only the prefill path is implemented. Decode reuses the same math against a rolling
cache and is added with the cache object.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .compressor import Compressor
from .config import ModelArgs
from .fakequant import fake_quant_kv
from .indexer import Indexer
from .layers import RMSNorm, apply_rotary_emb, precompute_freqs_cis
from .sparse_attention import sparse_attn


def window_topk_idxs(window_size: int, seqlen: int) -> mx.array:
    """[s, w] indices of the local window for each query, -1 where out of range."""
    base = mx.arange(seqlen).reshape(-1, 1)
    w = min(seqlen, window_size)
    idx = mx.maximum(base - window_size + 1, 0) + mx.arange(w).reshape(1, -1)
    return mx.where(idx > base, mx.array(-1, mx.int32), idx.astype(mx.int32))


def compress_topk_idxs(ratio: int, seqlen: int, offset: int) -> mx.array:
    """[s, s//ratio] indices of every *complete* span, -1 where not yet visible."""
    nb = seqlen // ratio
    m = mx.broadcast_to(mx.arange(nb).reshape(1, -1), (seqlen, nb))
    vis = m < (mx.arange(1, seqlen + 1).reshape(-1, 1) // ratio)
    return mx.where(vis, (m + offset).astype(mx.int32), mx.array(-1, mx.int32))


class Attention(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.n_groups = args.o_groups
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratio(layer_id)
        self.eps = args.norm_eps
        self.softmax_scale = args.head_dim ** -0.5

        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False)
        self.kv_norm = RMSNorm(self.head_dim, self.eps)
        self.wo_a = nn.Linear(self.n_heads * self.head_dim // self.n_groups,
                              self.n_groups * self.o_lora_rank, bias=False)
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, self.dim, bias=False)

        if self.compress_ratio:
            self.compressor = Compressor(args, self.compress_ratio, self.head_dim)
            self.indexer = Indexer(args, self.compress_ratio) if self.compress_ratio == 4 else None

        # compression layers use YaRN on a longer rope base; pure sliding-window
        # layers disable YaRN entirely and use the standard base
        if self.compress_ratio:
            orig_len, theta = args.original_seq_len, args.compress_rope_theta
        else:
            orig_len, theta = 0, args.rope_theta
        self._rope = (args.rope_head_dim, orig_len, theta, args.rope_factor,
                      args.beta_fast, args.beta_slow)
        self._cos = None
        self._sin = None

    def _freqs(self, seqlen: int):
        if self._cos is None or self._cos.shape[0] < seqlen:
            rd, orig_len, theta, factor, bf, bs = self._rope
            self._cos, self._sin = precompute_freqs_cis(rd, seqlen, orig_len, theta,
                                                        factor, bf, bs)
        return self._cos[:seqlen], self._sin[:seqlen]

    def __call__(self, x: mx.array) -> mx.array:
        bsz, seqlen, _ = x.shape
        rd = self.rope_head_dim
        cos, sin = self._freqs(seqlen)

        # --- queries: low-rank, then a weightless per-head RMS ---
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).reshape(bsz, seqlen, self.n_heads, self.head_dim)
        qf = q.astype(mx.float32)
        q = (qf * mx.rsqrt(mx.mean(mx.square(qf), axis=-1, keepdims=True) + self.eps)).astype(q.dtype)
        q = mx.concatenate([q[..., :-rd], apply_rotary_emb(q[..., -rd:], cos, sin)], axis=-1)

        # --- shared KV (MLA) ---
        kv = self.kv_norm(self.wkv(x))
        kv = mx.concatenate([kv[..., :-rd], apply_rotary_emb(kv[..., -rd:], cos, sin)], axis=-1)
        kv = fake_quant_kv(kv, rd, 64)

        idxs = mx.broadcast_to(window_topk_idxs(self.window_size, seqlen)[None],
                               (bsz, seqlen, min(seqlen, self.window_size)))

        if self.compress_ratio:
            offset = seqlen                       # compressed entries follow the window KV
            if self.indexer is not None:
                cidx = self.indexer(x, qr, cos, sin, offset)
            else:
                cidx = mx.broadcast_to(
                    compress_topk_idxs(self.compress_ratio, seqlen, offset)[None],
                    (bsz, seqlen, seqlen // self.compress_ratio))
            if cidx is not None:
                idxs = mx.concatenate([idxs, cidx], axis=-1)
            kv_c = self.compressor(x, cos, sin)
            if kv_c is not None:
                kv = mx.concatenate([kv, kv_c], axis=1)

        o = sparse_attn(q, kv, self.attn_sink, idxs, self.softmax_scale)

        # positional rotation is *undone* on the way out
        o = mx.concatenate([o[..., :-rd], apply_rotary_emb(o[..., -rd:], cos, sin, inverse=True)],
                           axis=-1)

        # grouped low-rank output projection
        o = o.reshape(bsz, seqlen, self.n_groups, -1)
        wo_a = self.wo_a.weight.reshape(self.n_groups, self.o_lora_rank, -1)
        o = mx.einsum("bsgd,grd->bsgr", o.astype(mx.float32), wo_a.astype(mx.float32))
        return self.wo_b(o.reshape(bsz, seqlen, -1).astype(x.dtype))
