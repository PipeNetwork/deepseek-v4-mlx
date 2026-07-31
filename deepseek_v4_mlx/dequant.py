"""Dequantize DeepSeek-V4's natively-quantized checkpoint to bf16.

The published checkpoint is quantized in *two* different formats, and neither is
a format MLX can consume directly:

  * **Most matmul weights** — FP8 ``e4m3`` stored as ``uint8`` ``[out, in]``, with
    one ``e8m0`` (exponent-only) scale per ``128x128`` block:
    ``scale[ceil(out/128), ceil(in/128)]``.
  * **Routed experts** (``expert_dtype: "fp4"``) — FP4 ``e2m1`` packed **two values
    per byte** into ``int8 [out, in//2]``, with one ``e8m0`` scale per 32 values
    along the input dim: ``scale[out, in//32]``.

Everything else (norms, gate weights, compressor projections, embeddings, the LM
head, the HC parameters) is already bf16 or fp32 and passes through untouched.

The `e8m0` format is exponent-only: byte ``b`` denotes ``2**(b - 127)``, with
``b == 0`` reserved for zero. That makes every scale an exact power of two, so
applying it is lossless in fp32.
"""

from __future__ import annotations

import mlx.core as mx

FP8_BLOCK = 128   # e4m3 weights: 128x128 scale blocks
FP4_BLOCK = 32    # e2m1 experts: 32 values per scale, along the input dim

# FP4 e2m1 code -> value. 1 sign bit, 2 exponent bits, 1 mantissa bit; the 8
# representable magnitudes are {0, .5, 1, 1.5, 2, 3, 4, 6} with a sign.
# Transcribed from FP4_TABLE in the reference inference/convert.py — note code 8
# ("negative zero") maps to +0.0 there, so it does the same here.
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def e8m0_to_float(scale_u8: mx.array) -> mx.array:
    """Decode exponent-only fp8 scales: byte b -> 2**(b-127), with 0 -> 0."""
    e = scale_u8.astype(mx.int32)
    val = mx.power(mx.array(2.0, mx.float32), (e - 127).astype(mx.float32))
    return mx.where(e == 0, mx.array(0.0, mx.float32), val)


def _expand_blocks(scale: mx.array, rows: int, cols: int, br: int, bc: int) -> mx.array:
    """Broadcast a per-block scale grid up to full [rows, cols], then crop.

    Crop matters: block counts use ceil, so the expanded grid can overhang the
    weight when a dimension is not a multiple of the block size.
    """
    s = mx.repeat(mx.repeat(scale, br, axis=0), bc, axis=1)
    return s[:rows, :cols]


def dequant_fp8(weight_u8: mx.array, scale_u8: mx.array, dtype=mx.bfloat16) -> mx.array:
    """FP8 e4m3 ``[out, in]`` + e8m0 ``[out/128, in/128]`` block scales -> ``dtype``."""
    w = mx.from_fp8(weight_u8, mx.float32)
    rows, cols = w.shape
    s = _expand_blocks(e8m0_to_float(scale_u8), rows, cols, FP8_BLOCK, FP8_BLOCK)
    return (w * s).astype(dtype)


def unpack_fp4(packed_i8: mx.array) -> mx.array:
    """Unpack ``int8 [out, in//2]`` of two e2m1 nibbles into float32 ``[out, in]``.

    Low nibble holds the even (lower) input index, high nibble the odd one — the
    same ordering torch uses for ``float4_e2m1fn_x2``.
    """
    b = packed_i8.view(mx.uint8).astype(mx.int32)
    lo = b & 0x0F
    hi = (b >> 4) & 0x0F
    lut = mx.array(_E2M1, mx.float32)
    vals = mx.stack([lut[lo], lut[hi]], axis=-1)      # [out, in//2, 2]
    return vals.reshape(vals.shape[0], -1)            # [out, in]


def dequant_fp4(weight_i8: mx.array, scale_u8: mx.array, dtype=mx.bfloat16) -> mx.array:
    """Packed FP4 e2m1 ``[out, in//2]`` + e8m0 ``[out, in//32]`` scales -> ``dtype``."""
    w = unpack_fp4(weight_i8)                          # [out, in]
    rows, cols = w.shape
    s = _expand_blocks(e8m0_to_float(scale_u8), rows, cols, 1, FP4_BLOCK)
    return (w * s).astype(dtype)


def is_fp4_expert(name: str) -> bool:
    """Routed-expert matmuls are the FP4 ones; shared experts are FP8."""
    return ".experts." in name and ".shared_experts." not in name


def dequant_pair(name: str, weight: mx.array, scale: mx.array, dtype=mx.bfloat16) -> mx.array:
    """Dequantize one (weight, scale) pair, choosing the format from the name."""
    if is_fp4_expert(name):
        return dequant_fp4(weight, scale, dtype)
    return dequant_fp8(weight, scale, dtype)
