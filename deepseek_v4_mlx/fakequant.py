"""Activation fake-quantization — the inference-time half of DeepSeek-V4's QAT.

V4 was quantization-aware trained, and the reference *simulates* that quantization
during inference: several activations are rounded through FP8 (or FP4) and back to
bf16 before use. These are the ``inplace=True`` calls to ``act_quant`` /
``fp4_act_quant`` in ``inference/model.py``, and they are not optional — skipping
them changes the numbers the model was trained to see.

Both follow the same shape:

  1. take the absolute max over each block along the last axis,
  2. round the scale **up to a power of two**: ``2**ceil(log2(amax / dtype_max))``
     (this is what ``scale_fmt="ue8m0"`` means),
  3. divide, round to the target format, multiply back.

Applied at:

  * ``kv[..., :-rope_dim]`` in attention and the compressor — FP8, 64-wide blocks;
    the rope channels stay bf16 so positional precision is not degraded,
  * indexer queries and its compressed KV — FP4, 32-wide blocks, after a Hadamard
    rotation.
"""

from __future__ import annotations

import mlx.core as mx

FP8_MAX = 448.0    # e4m3fn
FP4_MAX = 6.0      # e2m1

# e2m1 magnitudes; used to round a scaled value to the nearest representable FP4.
_E2M1_POS = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=mx.float32)


def _pow2_scale(amax: mx.array, dtype_max: float) -> mx.array:
    """``2**ceil(log2(amax / dtype_max))``, matching ``fast_round_scale``.

    Guarded so an all-zero block yields scale 1 rather than 0 or a NaN.
    """
    r = amax / dtype_max
    r = mx.maximum(r, 1e-38)
    return mx.power(mx.array(2.0, mx.float32), mx.ceil(mx.log2(r)))


def _blockify(x: mx.array, block: int):
    n = x.shape[-1]
    if n % block:
        raise ValueError(f"last dim {n} not divisible by block {block}")
    return x.reshape(*x.shape[:-1], n // block, block)


def fake_quant_fp8(x: mx.array, block: int = 64) -> mx.array:
    """Round ``x`` through e4m3 with per-block power-of-two scales, back to input dtype."""
    dtype = x.dtype
    shape = x.shape
    xb = _blockify(x.astype(mx.float32), block)
    amax = mx.max(mx.abs(xb), axis=-1, keepdims=True)
    s = _pow2_scale(amax, FP8_MAX)
    q = mx.from_fp8(mx.to_fp8(xb / s), mx.float32) * s
    return q.reshape(shape).astype(dtype)


def fake_quant_fp4(x: mx.array, block: int = 32) -> mx.array:
    """Round ``x`` through e2m1 with per-block power-of-two scales, back to input dtype.

    MLX has no fp4 cast, so rounding is done by snapping |v| to the nearest of the
    eight e2m1 magnitudes (ties-to-even is not modelled; the reference kernel casts
    via hardware, which rounds to nearest-even, so extreme midpoints can differ by
    one code — well below the noise this simulation represents).
    """
    dtype = x.dtype
    shape = x.shape
    xb = _blockify(x.astype(mx.float32), block)
    amax = mx.max(mx.abs(xb), axis=-1, keepdims=True)
    s = _pow2_scale(amax, FP4_MAX)
    v = mx.clip(xb / s, -FP4_MAX, FP4_MAX)

    sign = mx.sign(v)
    mag = mx.abs(v)
    # nearest of the 8 magnitudes: compare against midpoints
    lut = _E2M1_POS
    diffs = mx.abs(mag[..., None] - lut.reshape(*([1] * mag.ndim), -1))
    nearest = mx.argmin(diffs, axis=-1)
    q = sign * lut[nearest]
    return (q * s).reshape(shape).astype(dtype)


def fake_quant_kv(kv: mx.array, rope_dim: int, block: int = 64) -> mx.array:
    """FP8-simulate the non-rope channels of a KV vector, leaving rope channels alone.

    Mirrors ``act_quant(kv[..., :-rd], 64, ..., inplace=True)`` in the reference,
    which quantizes a *slice* in place.
    """
    nope = fake_quant_fp8(kv[..., :-rope_dim], block)
    return mx.concatenate([nope, kv[..., -rope_dim:]], axis=-1)
