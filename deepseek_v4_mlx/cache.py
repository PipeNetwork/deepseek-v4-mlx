"""Incremental decode state for DeepSeek-V4.

Three things persist between tokens, and they have different shapes:

* **the sliding window** — a *circular* buffer of ``window_size`` KV entries.
  Position ``p`` lives at slot ``p % window_size``, so reading it back in
  chronological order means rotating the slot list, not slicing it.
* **compressed spans** — appended after the window in the same buffer, one entry
  per completed span at slot ``window_size + p // ratio``.
* **the compressor's partial span** — the tokens seen since the last span closed,
  held as running ``kv``/``score`` state. Ratio-4 layers keep two spans' worth,
  because their pooling overlaps the previous span.

The indexer keeps its own compressor state and its own compressed-KV buffer,
independent of attention's.
"""

from __future__ import annotations

import mlx.core as mx

NEG_INF = -1e30


class CompressorCache:
    """Rolling state for one compressor's in-progress span."""

    def __init__(self, bsz: int, ratio: int, head_dim: int, overlap: bool):
        coff = 1 + overlap
        self.ratio = ratio
        self.overlap = overlap
        self.head_dim = head_dim
        self.kv_state = mx.zeros((bsz, coff * ratio, coff * head_dim), dtype=mx.float32)
        self.score_state = mx.full((bsz, coff * ratio, coff * head_dim), NEG_INF,
                                   dtype=mx.float32)

    def write(self, slot: int, kv: mx.array, score: mx.array):
        """Record one token's contribution at ``slot``."""
        self.kv_state[:, slot] = kv
        self.score_state[:, slot] = score

    def shift(self):
        """After closing an overlapping span, the current half becomes the previous."""
        r = self.ratio
        self.kv_state[:, :r] = self.kv_state[:, r:]
        self.score_state[:, :r] = self.score_state[:, r:]


class LayerCache:
    """Per-layer decode state: window + compressed KV, plus compressor state."""

    def __init__(self, bsz: int, args, layer_id: int, max_seq_len: int,
                 dtype=mx.bfloat16):
        self.window = args.window_size
        self.ratio = args.compress_ratio(layer_id)
        self.offset = 0
        self.dtype = dtype

        n_comp = (max_seq_len // self.ratio) if self.ratio else 0
        self.kv = mx.zeros((bsz, self.window + n_comp, args.head_dim), dtype=dtype)

        if self.ratio:
            self.comp = CompressorCache(bsz, self.ratio, args.head_dim, self.ratio == 4)
        else:
            self.comp = None

        if self.ratio == 4:
            self.idx_comp = CompressorCache(bsz, self.ratio, args.index_head_dim, True)
            self.idx_kv = mx.zeros((bsz, n_comp, args.index_head_dim), dtype=dtype)
        else:
            self.idx_comp = None
            self.idx_kv = None

    def _adopt(self, dtype):
        """Match the precision actually flowing through the model.

        Allocating bf16 while the forward runs in fp32 truncates every cached KV on
        write. The absolute error is small, but it flips discrete decisions
        downstream — expert top-k and indexer span selection — so decode drifts away
        from full recomputation far faster than the rounding alone suggests.
        """
        if dtype == self.dtype:
            return
        self.dtype = dtype
        self.kv = self.kv.astype(dtype)
        if self.idx_kv is not None:
            self.idx_kv = self.idx_kv.astype(dtype)

    # ---- window ----

    def put_window(self, pos: int, kv: mx.array):
        self._adopt(kv.dtype)
        self.kv[:, pos % self.window] = kv

    def put_window_prefill(self, kv: mx.array):
        """Seed the circular buffer from a prefill of ``s`` tokens.

        Keeps the last ``window`` entries, placed so that position ``p`` sits at
        slot ``p % window`` — the same invariant decode maintains.
        """
        self._adopt(kv.dtype)
        s = kv.shape[1]
        if s <= self.window:
            self.kv[:, :s] = kv
            return
        tail = kv[:, -self.window:]                 # positions s-window .. s-1
        cut = s % self.window                       # where position s-1 lands + 1
        self.kv[:, cut:self.window] = tail[:, :self.window - cut]
        self.kv[:, :cut] = tail[:, self.window - cut:]

    def put_compressed(self, span: int, kv: mx.array):
        self._adopt(kv.dtype)
        self.kv[:, self.window + span] = kv

    def put_compressed_prefill(self, kv: mx.array):
        self._adopt(kv.dtype)
        n = kv.shape[1]
        self.kv[:, self.window:self.window + n] = kv

    # ---- index lists for one decoding step ----

    def window_idxs(self, pos: int) -> mx.array:
        """Window slots in chronological order for a query at ``pos``."""
        w = self.window
        if pos >= w - 1:
            p = pos % w
            return mx.concatenate([mx.arange(p + 1, w), mx.arange(0, p + 1)]).astype(mx.int32)
        return mx.concatenate([mx.arange(pos + 1),
                               mx.full((w - pos - 1,), -1)]).astype(mx.int32)

    def compressed_idxs(self, pos: int) -> mx.array:
        """Every span completed by ``pos``, addressed in the shared buffer."""
        n = (pos + 1) // self.ratio
        if n <= 0:
            return mx.zeros((0,), dtype=mx.int32)
        return (mx.arange(n) + self.window).astype(mx.int32)


def make_cache(args, bsz: int = 1, max_seq_len: int | None = None):
    """One :class:`LayerCache` per layer."""
    max_seq_len = max_seq_len or 4096
    return [LayerCache(bsz, args, i, max_seq_len) for i in range(args.n_layers)]
