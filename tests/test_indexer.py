"""Parity: MLX Indexer vs the REFERENCE torch Indexer (prefill).

Index selection is a top-k over scores, so exact index equality is not the right
assertion — ties and float ordering can permute picks. What must match is the
*set* of selected spans, and the visibility marking (-1 for spans a query cannot
see yet).

    python tests/test_indexer.py
"""

import os
import sys

import numpy as np
import torch
import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))

import kernel_stub
sys.modules["kernel"] = kernel_stub
import model as REF
REF.rotate_activation = kernel_stub.hadamard_transform

from deepseek_v4_mlx.config import ModelArgs
from deepseek_v4_mlx.indexer import Indexer
from deepseek_v4_mlx.layers import precompute_freqs_cis


def main():
    rng = np.random.default_rng(11)
    DIM, QLR, NH, HD, RATIO, TOPK = 256, 128, 8, 128, 4, 6
    B, S = 2, 48
    OFFSET = 100

    ra = REF.ModelArgs(dim=DIM, q_lora_rank=QLR, index_n_heads=NH, index_head_dim=HD,
                       index_topk=TOPK, rope_head_dim=64, norm_eps=1e-6,
                       max_batch_size=B, max_seq_len=S + 8)
    ma = ModelArgs(dim=DIM, q_lora_rank=QLR, index_n_heads=NH, index_head_dim=HD,
                   index_topk=TOPK, rope_head_dim=64, norm_eps=1e-6)

    ri = REF.Indexer(ra, RATIO).float()
    mi = Indexer(ma, RATIO)

    wq = rng.standard_normal((NH * HD, QLR)).astype(np.float32) * 0.05
    wp = rng.standard_normal((NH, DIM)).astype(np.float32) * 0.05
    ape = rng.standard_normal((RATIO, 2 * HD)).astype(np.float32) * 0.1
    ckv = rng.standard_normal((2 * HD, DIM)).astype(np.float32) * 0.05
    cg = rng.standard_normal((2 * HD, DIM)).astype(np.float32) * 0.05
    cn = (rng.standard_normal(HD) * 0.1 + 1.0).astype(np.float32)

    with torch.no_grad():
        ri.wq_b.weight.copy_(torch.from_numpy(wq))
        ri.weights_proj.weight.copy_(torch.from_numpy(wp))
        ri.compressor.ape.copy_(torch.from_numpy(ape))
        ri.compressor.wkv.weight.copy_(torch.from_numpy(ckv))
        ri.compressor.wgate.weight.copy_(torch.from_numpy(cg))
        ri.compressor.norm.weight.copy_(torch.from_numpy(cn))
    mi.wq_b.weight = mx.array(wq)
    mi.weights_proj.weight = mx.array(wp)
    mi.compressor.ape = mx.array(ape)
    mi.compressor.wkv.weight = mx.array(ckv)
    mi.compressor.wgate.weight = mx.array(cg)
    mi.compressor.norm.weight = mx.array(cn)

    r_cis = REF.precompute_freqs_cis(64, S + 8, 0, 10000.0, 16.0, 32, 1)
    ri.freqs_cis = r_cis
    ri.kv_cache = torch.zeros(B, (S + 8) // RATIO, HD)
    cos, sin = precompute_freqs_cis(64, S + 8, 0, 10000.0, 16.0, 32, 1)

    x = (rng.standard_normal((B, S, DIM)) * 1.2).astype(np.float32)
    qr = (rng.standard_normal((B, S, QLR)) * 1.0).astype(np.float32)

    with torch.no_grad():
        r_idx = ri(torch.from_numpy(x), torch.from_numpy(qr), 0, OFFSET).numpy()
    m_idx = np.array(mi(mx.array(x), mx.array(qr), cos, sin, OFFSET))

    print(f"  shapes: reference {r_idx.shape}  mlx {m_idx.shape}")
    assert r_idx.shape == m_idx.shape

    # -1 marking must agree exactly — that is visibility, not a tie-break
    r_invalid = (r_idx < 0)
    m_invalid = (m_idx < 0)
    agree_mask = (r_invalid == m_invalid).mean()
    print(f"  invisible-span (-1) marking agreement   {agree_mask*100:.2f}%")
    assert agree_mask == 1.0

    # selected sets must match per query position
    same = 0
    total = 0
    for b in range(r_idx.shape[0]):
        for s in range(r_idx.shape[1]):
            rv = set(int(v) for v in r_idx[b, s] if v >= 0)
            mv = set(int(v) for v in m_idx[b, s] if v >= 0)
            same += (rv == mv)
            total += 1
    print(f"  selected-span set agreement             {same/total*100:.2f}%  ({same}/{total})")
    assert same == total, "selected span sets differ"

    # offsets must address attention's cache
    valid = m_idx[m_idx >= 0]
    print(f"  index range [{valid.min()}, {valid.max()}]  (offset {OFFSET})")
    assert valid.min() >= OFFSET

    print("\nINDEXER PARITY PASS")


if __name__ == "__main__":
    main()
