"""Torch stand-ins for the TileLang kernels, so reference/model.py can run on a Mac.

These are written from the kernel *descriptions* in inference/kernel.py — block
absolute max, power-of-two scale rounding, cast, cast back — not from the MLX port,
so a parity test using them compares two independent implementations.

Only the pieces needed to execute the pure-math paths are provided. `fp8_gemm`,
`fp4_gemm` and `sparse_attn` raise, since the reference only reaches them for
weight dtypes and code paths the parity tests avoid.
"""

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _pow2_scale(amax, dtype_max):
    r = torch.clamp(amax / dtype_max, min=1e-38)
    return torch.pow(2.0, torch.ceil(torch.log2(r)))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=None, inplace=False):
    """Block-wise FP8 e4m3 quantization; inplace=True does fused quant+dequant."""
    orig = x.shape
    xb = x.float().reshape(*orig[:-1], orig[-1] // block_size, block_size)
    amax = xb.abs().amax(-1, keepdim=True)
    s = _pow2_scale(amax, FP8_MAX)
    q = (xb / s).to(torch.float8_e4m3fn).float() * s
    q = q.reshape(orig).to(x.dtype)
    if inplace:
        x.copy_(q)
        return x
    return q, s.squeeze(-1)


def fp4_act_quant(x, block_size=32, inplace=False):
    """Block-wise FP4 e2m1 quantization; inplace=True does fused quant+dequant."""
    orig = x.shape
    xb = x.float().reshape(*orig[:-1], orig[-1] // block_size, block_size)
    amax = xb.abs().amax(-1, keepdim=True)
    s = _pow2_scale(amax, FP4_MAX)
    v = torch.clamp(xb / s, -FP4_MAX, FP4_MAX)
    lut = _E2M1.to(v.device)
    idx = (v.abs().unsqueeze(-1) - lut).abs().argmin(-1)
    q = torch.sign(v) * lut[idx]
    q = (q * s).reshape(orig).to(x.dtype)
    if inplace:
        x.copy_(q)
        return x
    return q


def _hadamard(n, device, dtype):
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def hadamard_transform(x, scale=None):
    d = x.shape[-1]
    if scale is None:
        scale = d ** -0.5
    h = _hadamard(d, x.device, torch.float32)
    return (x.float() @ h.t() * scale).to(x.dtype)


def _unavailable(name):
    def f(*a, **k):
        raise RuntimeError(f"{name} is a TileLang kernel and is not stubbed")
    return f


fp8_gemm = _unavailable("fp8_gemm")
fp4_gemm = _unavailable("fp4_gemm")
sparse_attn = _unavailable("sparse_attn")
hc_split_sinkhorn = _unavailable("hc_split_sinkhorn")
