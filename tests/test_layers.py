"""Parity: MLX core layers vs the REFERENCE torch implementation, run directly.

`precompute_freqs_cis`, `apply_rotary_emb` and `RMSNorm` in inference/model.py are
pure PyTorch — no TileLang — so they are imported and executed here rather than
transcribed. That makes this a test against the shipped implementation itself.

Hadamard is checked against an explicit H-matrix product, and SwiGLU against the
reference `Expert.forward` clamping.

    python tests/test_layers.py
"""

import os
import sys

import numpy as np
import torch
import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))

from deepseek_v4_mlx.layers import (RMSNorm, precompute_freqs_cis, apply_rotary_emb,
                                    hadamard_transform, swiglu)

# reference/model.py imports kernel.py (tilelang) at module import time; stub it so
# the pure-torch functions can be imported on a machine without CUDA/tilelang.
import types
if "kernel" not in sys.modules:
    stub = types.ModuleType("kernel")
    for fn in ("act_quant", "fp4_act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn",
               "hc_split_sinkhorn"):
        setattr(stub, fn, lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("tilelang kernel not available in this test")))
    sys.modules["kernel"] = stub
import model as REF


def check(name, got, want, tol):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    d = np.abs(got - want).max()
    scale = max(np.abs(want).max(), 1e-9)
    print(f"  {name:34s} max|Δ|={d:.3e}  rel={d/scale:.2e}")
    assert d <= tol, f"{name}: {d} > {tol}"


def main():
    rng = np.random.default_rng(0)
    D, S, H = 512, 37, 4
    RD = 64

    # ---- RMSNorm ----
    x = rng.standard_normal((2, S, D)).astype(np.float32)
    w = rng.standard_normal(D).astype(np.float32)
    ref = REF.RMSNorm(D, 1e-6)
    with torch.no_grad():
        ref.weight.copy_(torch.from_numpy(w))
        r = ref(torch.from_numpy(x)).numpy()
    m = RMSNorm(D, 1e-6)
    m.weight = mx.array(w)
    check("RMSNorm", np.array(m(mx.array(x))), r, 2e-5)

    # ---- YaRN freqs + rope (3D: [b, s, d]) ----
    for tag, orig_len, theta in (("YaRN on ", 65536, 160000.0), ("YaRN off", 0, 10000.0)):
        r_cis = REF.precompute_freqs_cis(RD, S, orig_len, theta, 16.0, 32, 1)
        cos, sin = precompute_freqs_cis(RD, S, orig_len, theta, 16.0, 32, 1)
        check(f"freqs_cis real [{tag}]", np.array(cos), r_cis.real.numpy(), 2e-6)
        check(f"freqs_cis imag [{tag}]", np.array(sin), r_cis.imag.numpy(), 2e-6)

        xr = rng.standard_normal((2, S, RD)).astype(np.float32)
        rt = torch.from_numpy(xr.copy())
        REF.apply_rotary_emb(rt, r_cis)                      # in-place
        check(f"rope 3D       [{tag}]",
              np.array(apply_rotary_emb(mx.array(xr), cos, sin)), rt.numpy(), 2e-5)

        # 4D: [b, s, h, d]
        xh = rng.standard_normal((2, S, H, RD)).astype(np.float32)
        ht = torch.from_numpy(xh.copy())
        REF.apply_rotary_emb(ht, r_cis)
        check(f"rope 4D       [{tag}]",
              np.array(apply_rotary_emb(mx.array(xh), cos, sin)), ht.numpy(), 2e-5)

        # inverse must undo the forward rotation
        fwd = apply_rotary_emb(mx.array(xr), cos, sin)
        back = apply_rotary_emb(fwd, cos, sin, inverse=True)
        check(f"rope inverse  [{tag}]", np.array(back), xr, 2e-5)

    # ---- Hadamard vs explicit matrix ----
    d = 128
    H_mat = np.ones((1, 1), dtype=np.float32)
    while H_mat.shape[0] < d:
        H_mat = np.block([[H_mat, H_mat], [H_mat, -H_mat]])
    v = rng.standard_normal((3, d)).astype(np.float32)
    check("hadamard_transform", np.array(hadamard_transform(mx.array(v))),
          (v @ H_mat.T) * d ** -0.5, 2e-4)

    # ---- SwiGLU with V4's asymmetric clamp, vs reference Expert math ----
    g = (rng.standard_normal((5, 16)) * 8).astype(np.float32)
    u = (rng.standard_normal((5, 16)) * 8).astype(np.float32)
    gt, ut = torch.from_numpy(g), torch.from_numpy(u)
    ut_c = torch.clamp(ut, min=-10.0, max=10.0)
    gt_c = torch.clamp(gt, max=10.0)
    r = (torch.nn.functional.silu(gt_c) * ut_c).numpy()
    check("swiglu (limit=10)", np.array(swiglu(mx.array(g), mx.array(u), 10.0)), r, 2e-5)

    print("\nLAYER PARITY PASS")


if __name__ == "__main__":
    main()
