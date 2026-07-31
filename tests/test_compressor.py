"""Parity: MLX Compressor prefill vs the REFERENCE torch Compressor.

Covers both variants:
  * ratio 4  — overlapping spans, doubled projection width, attention compressor
  * ratio 128 — non-overlapping, and the indexer variant with Hadamard + FP4

The reference reaches TileLang only for the QAT fake-quant, which tests/kernel_stub.py
supplies in torch from the kernel description. The pooling math itself — gate
softmax across the span, positional embedding, overlap shift — is pure torch and
runs as shipped.

    python tests/test_compressor.py
"""

import os
import sys
import types

import numpy as np
import torch
import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))

import kernel_stub
sys.modules["kernel"] = kernel_stub          # reference/model.py does `from kernel import ...`
import model as REF
REF.rotate_activation = kernel_stub.hadamard_transform   # needs fast_hadamard_transform otherwise

from deepseek_v4_mlx.config import ModelArgs
from deepseek_v4_mlx.compressor import Compressor
from deepseek_v4_mlx.layers import precompute_freqs_cis


def run(tag, ratio, head_dim, rotate, seqlen, dim=256):
    rng = np.random.default_rng(3)
    coff = 2 if ratio == 4 else 1

    ra = REF.ModelArgs(dim=dim, rope_head_dim=64, norm_eps=1e-6, max_batch_size=2,
                       max_seq_len=seqlen + 8)
    ma = ModelArgs(dim=dim, rope_head_dim=64, norm_eps=1e-6)

    rc = REF.Compressor(ra, ratio, head_dim, rotate).float()
    mc = Compressor(ma, ratio, head_dim, rotate)

    ape = rng.standard_normal((ratio, coff * head_dim)).astype(np.float32) * 0.1
    wkv = rng.standard_normal((coff * head_dim, dim)).astype(np.float32) * 0.05
    wg = rng.standard_normal((coff * head_dim, dim)).astype(np.float32) * 0.05
    nw = rng.standard_normal(head_dim).astype(np.float32) * 0.1 + 1.0
    with torch.no_grad():
        rc.ape.copy_(torch.from_numpy(ape))
        rc.wkv.weight.copy_(torch.from_numpy(wkv))
        rc.wgate.weight.copy_(torch.from_numpy(wg))
        rc.norm.weight.copy_(torch.from_numpy(nw))
    mc.ape = mx.array(ape)
    mc.wkv.weight = mx.array(wkv)
    mc.wgate.weight = mx.array(wg)
    mc.norm.weight = mx.array(nw)

    # reference writes into a caller-provided kv_cache and reads freqs from itself
    B = 2
    r_cis = REF.precompute_freqs_cis(64, seqlen + 8, 0, 10000.0, 16.0, 32, 1)
    rc.kv_cache = torch.zeros(B, (seqlen + 8) // ratio, head_dim)
    rc.freqs_cis = r_cis
    cos, sin = precompute_freqs_cis(64, seqlen + 8, 0, 10000.0, 16.0, 32, 1)

    x = (rng.standard_normal((B, seqlen, dim)) * 1.2).astype(np.float32)
    with torch.no_grad():
        r_out = rc(torch.from_numpy(x), 0)
    m_out = mc(mx.array(x), cos, sin)

    if r_out is None or m_out is None:
        print(f"  [{tag}] both returned None (seqlen {seqlen} < ratio {ratio})")
        assert r_out is None and m_out is None
        return

    r = r_out.numpy()
    m = np.array(m_out)
    assert r.shape == m.shape, f"{tag}: shape {m.shape} vs {r.shape}"
    d = np.abs(m - r).max()
    rel = d / max(np.abs(r).max(), 1e-9)
    print(f"  [{tag:28s}] out {str(r.shape):18s} max|Δ|={d:.3e} rel={rel:.2e}")
    assert rel <= 3e-3, f"{tag}: rel {rel}"


def main():
    print("compressor prefill parity:")
    run("ratio 4, overlap", 4, 512, False, seqlen=64)
    run("ratio 4, ragged tail", 4, 512, False, seqlen=70)      # seqlen % ratio != 0
    run("ratio 128, no overlap", 128, 512, False, seqlen=256)
    run("ratio 4, indexer (fp4)", 4, 128, True, seqlen=64)
    run("shorter than one span", 4, 512, False, seqlen=3)
    print("\nCOMPRESSOR PARITY PASS")


if __name__ == "__main__":
    main()
