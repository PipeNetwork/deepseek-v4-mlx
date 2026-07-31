"""Core DeepSeek-V4 layers: RMSNorm, YaRN rope, and the Hadamard rotation.

Transcribed from ``inference/model.py``. Two details are easy to get wrong and are
called out where they occur:

* rope is applied to the **last** ``rope_head_dim`` channels only, pairing
  *adjacent* elements as (real, imag) — not the split-halves convention used by
  Llama-style models;
* attention applies the rope **inverse** to its output (``apply_rotary_emb(...,
  inverse=True)``), which is why the conjugate path exists here at all.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm computed in fp32, returning the input dtype (matches reference)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        xf = x.astype(mx.float32)
        var = mx.mean(mx.square(xf), axis=-1, keepdims=True)
        xf = xf * mx.rsqrt(var + self.eps)
        return (self.weight * xf).astype(dtype)


def precompute_freqs_cis(dim: int, seqlen: int, original_seq_len: int, base: float,
                         factor: float, beta_fast: int, beta_slow: int):
    """YaRN-scaled rotary frequencies, returned as (cos, sin) of shape [seqlen, dim//2].

    MLX has no complex dtype in the ops we need, so the reference's ``polar``
    representation is carried as an explicit cos/sin pair.

    ``original_seq_len == 0`` disables YaRN entirely, which the reference uses for
    the pure sliding-window layers.
    """
    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(mn, mx_, d):
        if mn == mx_:
            mx_ += 0.001
        lin = (mx.arange(d, dtype=mx.float32) - mn) / (mx_ - mn)
        return mx.clip(lin, 0, 1)

    freqs = 1.0 / (base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = mx.arange(seqlen, dtype=mx.float32)
    ang = t[:, None] * freqs[None, :]          # [seqlen, dim//2]
    return mx.cos(ang), mx.sin(ang)


def apply_rotary_emb(x: mx.array, cos: mx.array, sin: mx.array, inverse: bool = False) -> mx.array:
    """Rotate ``x`` [..., s, (h,) d] using adjacent-pair complex multiplication.

    ``cos``/``sin`` are [s, d//2]. ``inverse=True`` conjugates (de-rotates), which
    attention uses on its output.
    """
    dtype = x.dtype
    xf = x.astype(mx.float32)
    shape = xf.shape
    xf = xf.reshape(*shape[:-1], shape[-1] // 2, 2)
    xr, xi = xf[..., 0], xf[..., 1]

    # broadcast [s, d//2] against [b, s, d//2] or [b, s, h, d//2]
    if xr.ndim == 4:
        c = cos[None, :, None, :]
        s = sin[None, :, None, :]
    else:
        c = cos[None, :, :]
        s = sin[None, :, :]
    if inverse:
        s = -s

    out = mx.stack([xr * c - xi * s, xr * s + xi * c], axis=-1)
    return out.reshape(shape).astype(dtype)


def hadamard_transform(x: mx.array, scale: float | None = None) -> mx.array:
    """Fast Walsh-Hadamard transform along the last axis (power-of-two length).

    Stands in for ``fast_hadamard_transform.hadamard_transform``, which the indexer
    uses to spread information across channels before FP4 quantization. The
    reference always calls it with ``scale = d ** -0.5``; that is the default here.
    """
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError(f"hadamard_transform needs a power-of-two last dim, got {d}")
    if scale is None:
        scale = d ** -0.5

    dtype = x.dtype
    y = x.astype(mx.float32)
    lead = y.shape[:-1]
    h = 1
    while h < d:
        # pair up elements h apart and apply the 2x2 butterfly
        y = y.reshape(*lead, d // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = mx.stack([a + b, a - b], axis=-2)
        y = y.reshape(*lead, d)
        h *= 2
    return (y * scale).astype(dtype)


def swiglu(gate: mx.array, up: mx.array, limit: float = 0.0) -> mx.array:
    """SwiGLU with V4's asymmetric clamp: ``up`` two-sided, ``gate`` upper-only."""
    g = gate.astype(mx.float32)
    u = up.astype(mx.float32)
    if limit > 0:
        u = mx.clip(u, -limit, limit)
        g = mx.minimum(g, limit)
    return (g * mx.sigmoid(g)) * u
