"""Learned KV compression — V4 pools spans of tokens into single cache entries.

Instead of caching every position, compression layers pool ``compress_ratio``
consecutive tokens into one entry using a *learned gate*: a projection scores each
position, the scores are softmaxed across the span, and the KV vectors are summed
under those weights. A per-slot positional embedding (``ape``) lets the gate know
where inside the span a token sat.

Ratio-4 layers additionally **overlap**: each pooled entry sees 2x ratio positions
— the current span plus the preceding one — so information is not lost at span
boundaries. That is what the doubled ``wkv`` / ``wgate`` output width is for: the
first ``head_dim`` channels carry the overlapping (previous-span) contribution and
the second ``head_dim`` the current one.

Only the prefill path (``start_pos == 0``) lives here. Incremental decode
maintains rolling state buffers and is added alongside the attention cache.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import ModelArgs
from .fakequant import fake_quant_fp4, fake_quant_kv
from .layers import RMSNorm, apply_rotary_emb, hadamard_transform

NEG_INF = -1e30


class Compressor(nn.Module):
    """Pools ``compress_ratio`` tokens into one KV entry via a learned softmax gate."""

    def __init__(self, args: ModelArgs, compress_ratio: int = 4,
                 head_dim: int = 512, rotate: bool = False):
        super().__init__()
        self.dim = args.dim
        self.head_dim = head_dim
        self.rope_head_dim = args.rope_head_dim
        self.compress_ratio = compress_ratio
        self.overlap = compress_ratio == 4
        self.rotate = rotate
        coff = 1 + self.overlap

        self.ape = mx.zeros((compress_ratio, coff * head_dim), dtype=mx.float32)
        self.wkv = nn.Linear(self.dim, coff * head_dim, bias=False)
        self.wgate = nn.Linear(self.dim, coff * head_dim, bias=False)
        self.norm = RMSNorm(head_dim, args.norm_eps)

    def _overlap_transform(self, t: mx.array, value: float) -> mx.array:
        """[b, n, ratio, 2d] -> [b, n, 2*ratio, d].

        Slots ``[ratio:]`` take the *second* half of the channels from this span;
        slots ``[:ratio]`` take the *first* half from the **previous** span. The
        first span has no predecessor, so its leading slots stay at ``value``
        (0 for KV, -inf for scores, so the softmax ignores them).
        """
        b, n, r, _ = t.shape
        d = self.head_dim
        cur = t[..., d:]                       # [b, n, ratio, d]
        prev = t[..., :d]                      # [b, n, ratio, d]
        pad = mx.full((b, 1, r, d), value, dtype=t.dtype)
        prev_shifted = mx.concatenate([pad, prev[:, :-1]], axis=1)
        return mx.concatenate([prev_shifted, cur], axis=2)   # [b, n, 2*ratio, d]

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array):
        """Prefill: compress ``x`` [b, s, dim] into [b, s//ratio, head_dim].

        Returns ``None`` when the sequence is shorter than one full span, matching
        the reference's ``should_compress`` short-circuit.
        """
        bsz, seqlen, _ = x.shape
        ratio, d, rd = self.compress_ratio, self.head_dim, self.rope_head_dim
        dtype = x.dtype

        if seqlen < ratio:
            return None

        xf = x.astype(mx.float32)
        kv = self.wkv(xf)
        score = self.wgate(xf)

        remainder = seqlen % ratio
        cutoff = seqlen - remainder
        if remainder:
            kv = kv[:, :cutoff]
            score = score[:, :cutoff]

        nb = cutoff // ratio
        kv = kv.reshape(bsz, nb, ratio, -1)
        score = score.reshape(bsz, nb, ratio, -1) + self.ape

        if self.overlap:
            kv = self._overlap_transform(kv, 0.0)
            score = self._overlap_transform(score, NEG_INF)

        kv = mx.sum(kv * mx.softmax(score, axis=2), axis=2)   # [b, nb, d]
        kv = self.norm(kv.astype(dtype))

        # one rope position per pooled span, taken at the span's first token
        c = cos[:cutoff:ratio]
        s = sin[:cutoff:ratio]
        rot = apply_rotary_emb(kv[..., -rd:], c, s)
        kv = mx.concatenate([kv[..., :-rd], rot], axis=-1)

        return self._finish(kv, rd)

    def _finish(self, kv: mx.array, rd: int) -> mx.array:
        # QAT simulation: the indexer's compressor rotates then fakes FP4 over the
        # whole vector; the attention compressor fakes FP8 on the non-rope half only.
        if self.rotate:
            kv = hadamard_transform(kv)
            return fake_quant_fp4(kv, 32)
        return fake_quant_kv(kv, rd, 64)

    def step(self, x: mx.array, pos: int, cache, cos: mx.array, sin: mx.array):
        """Decode one token. Returns the pooled entry when ``pos`` closes a span.

        ``x`` is [b, 1, dim]. Between span boundaries this only accumulates state
        and returns ``None`` — the caller writes nothing to the KV buffer.
        """
        ratio, d, rd = self.compress_ratio, self.head_dim, self.rope_head_dim
        dtype = x.dtype
        xf = x.astype(mx.float32)
        kv = self.wkv(xf)[:, 0]                       # [b, coff*d]
        score = self.wgate(xf)[:, 0] + self.ape[pos % ratio]

        if self.overlap:
            cache.write(ratio + pos % ratio, kv, score)
        else:
            cache.write(pos % ratio, kv, score)

        if (pos + 1) % ratio != 0:
            return None

        if self.overlap:
            # first half of the channels from the previous span, second half from this
            kv_s = mx.concatenate([cache.kv_state[:, :ratio, :d],
                                   cache.kv_state[:, ratio:, d:]], axis=1)
            sc_s = mx.concatenate([cache.score_state[:, :ratio, :d],
                                   cache.score_state[:, ratio:, d:]], axis=1)
        else:
            kv_s, sc_s = cache.kv_state, cache.score_state

        pooled = mx.sum(kv_s * mx.softmax(sc_s, axis=1), axis=1, keepdims=True)
        if self.overlap:
            cache.shift()

        pooled = self.norm(pooled.astype(dtype))
        # the span's rope position is its first token
        p = pos + 1 - ratio
        rot = apply_rotary_emb(pooled[..., -rd:], cos[p:p + 1], sin[p:p + 1])
        pooled = mx.concatenate([pooled[..., :-rd], rot], axis=-1)
        return self._finish(pooled, rd)
