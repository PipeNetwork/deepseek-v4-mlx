"""Parity: MLX dequant vs an independent NumPy decode, on real checkpoint tensors.

Both quantized formats in the published checkpoint are covered:
  * FP8 e4m3 + 128x128 e8m0 block scales (attention, shared experts, LM-adjacent)
  * packed FP4 e2m1 + 32-wide e8m0 scales (routed experts)

The NumPy side decodes the raw bytes from first principles (bit fields for e4m3,
FP4_TABLE lookup for e2m1) rather than calling the MLX helpers, so agreement is
evidence about the format, not just self-consistency.

    python tests/test_dequant.py [SHARD]
"""

import os
import sys

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepseek_v4_mlx.dequant import dequant_fp8, dequant_fp4, unpack_fp4, e8m0_to_float

SRC = "/Users/david/llm/DeepSeek-V4-Flash-0731-src"
SHARD = sys.argv[1] if len(sys.argv) > 1 else "model-00005-of-00048.safetensors"

# FP4_TABLE from reference inference/convert.py:11
FP4_TABLE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def np_e4m3_decode(b: np.ndarray) -> np.ndarray:
    """Decode fp8 e4m3fn bytes from their bit fields (no library call)."""
    b = b.astype(np.uint32)
    sign = np.where((b >> 7) & 1, -1.0, 1.0).astype(np.float32)
    exp = ((b >> 3) & 0x0F).astype(np.int32)
    man = (b & 0x07).astype(np.float32)
    # normal: 2^(e-7) * (1 + m/8);  subnormal (e==0): 2^-6 * (m/8)
    normal = np.power(2.0, (exp - 7).astype(np.float32)) * (1.0 + man / 8.0)
    subnorm = np.float32(2.0 ** -6) * (man / 8.0)
    return (sign * np.where(exp == 0, subnorm, normal)).astype(np.float32)


def np_e8m0_decode(b: np.ndarray) -> np.ndarray:
    e = b.astype(np.int32)
    return np.where(e == 0, 0.0, np.power(2.0, (e - 127).astype(np.float32))).astype(np.float32)


def main():
    path = os.path.join(SRC, SHARD)
    t = mx.load(path)
    fails = 0

    # ---------- FP8 ----------
    fp8_names = sorted({k[:-len(".weight")] for k in t
                        if k.endswith(".weight") and k[:-len(".weight")] + ".scale" in t
                        and t[k].dtype == mx.uint8})
    print(f"FP8 tensors in {SHARD}: {len(fp8_names)}  (checking 3)")
    for n in fp8_names[:3]:
        w, s = t[n + ".weight"], t[n + ".scale"]
        got = np.array(dequant_fp8(w, s, mx.float32))
        wq = np.array(w).astype(np.uint8)
        want = np_e4m3_decode(wq)
        sc = np_e8m0_decode(np.array(s).astype(np.uint8))
        sc = np.repeat(np.repeat(sc, 128, 0), 128, 1)[:want.shape[0], :want.shape[1]]
        want = want * sc
        d = np.abs(got - want).max()
        rel = d / max(np.abs(want).max(), 1e-9)
        print(f"  {n:52s} {str(tuple(w.shape)):16s} max|Δ|={d:.3e} rel={rel:.2e}")
        if d > 1e-6:
            fails += 1

    # ---------- FP4 ----------
    fp4_names = sorted({k[:-len(".weight")] for k in t
                        if k.endswith(".weight") and k[:-len(".weight")] + ".scale" in t
                        and t[k].dtype == mx.int8})
    print(f"\nFP4 tensors in {SHARD}: {len(fp4_names)}  (checking 3)")
    for n in fp4_names[:3]:
        w, s = t[n + ".weight"], t[n + ".scale"]
        got = np.array(dequant_fp4(w, s, mx.float32))
        raw = np.array(w).astype(np.uint8)
        lo, hi = raw & 0x0F, (raw >> 4) & 0x0F
        want = np.stack([FP4_TABLE[lo], FP4_TABLE[hi]], axis=-1).reshape(raw.shape[0], -1)
        sc = np.repeat(np_e8m0_decode(np.array(s).astype(np.uint8)), 32, axis=1)[:, :want.shape[1]]
        want = want * sc
        d = np.abs(got - want).max()
        print(f"  {n:52s} {str(tuple(w.shape)):16s} -> {str(tuple(got.shape)):14s} max|Δ|={d:.3e}")
        if d > 1e-6:
            fails += 1
        # e2m1 admits at most 8 distinct magnitudes within one 32-wide scale block
        u = len(np.unique(np.abs(got[0, :32])))
        assert u <= 8, f"{n}: {u} distinct magnitudes in a block, expected <=8"

    print("\nDEQUANT PARITY " + ("PASS" if fails == 0 else f"FAIL ({fails})"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
