"""Parity: MLX Gate / Expert / MoE vs the REFERENCE torch modules, run directly.

Reference Gate, Expert and MoE are pure PyTorch (bf16 Linear falls through to
F.linear), so they execute here without the tilelang kernels. Both routing modes
are covered — scored (`sqrtsoftplus` + selection bias) and hash (`tid2eid` lookup).

    python tests/test_moe.py
"""

import os
import sys
import types

import numpy as np
import torch
import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))

if "kernel" not in sys.modules:
    stub = types.ModuleType("kernel")
    for fn in ("act_quant", "fp4_act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn",
               "hc_split_sinkhorn"):
        setattr(stub, fn, lambda *a, **k: None)
    sys.modules["kernel"] = stub
import model as REF

from deepseek_v4_mlx.config import ModelArgs
from deepseek_v4_mlx.moe import Gate, MoE


def check(name, got, want, tol):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    d = np.abs(got - want).max()
    print(f"  {name:38s} max|Δ|={d:.3e}")
    assert d <= tol, f"{name}: {d} > {tol}"


def build(n_hash_layers, layer_id, seed=0):
    """Matched reference/MLX pair with identical random weights."""
    rng = np.random.default_rng(seed)
    DIM, INTER, NE, TOPK, VOCAB = 128, 64, 16, 4, 512

    ra = REF.ModelArgs(dim=DIM, moe_inter_dim=INTER, n_routed_experts=NE,
                       n_activated_experts=TOPK, n_shared_experts=1, vocab_size=VOCAB,
                       n_hash_layers=n_hash_layers, score_func="sqrtsoftplus",
                       route_scale=1.5, swiglu_limit=10.0)
    ma = ModelArgs(dim=DIM, moe_inter_dim=INTER, n_routed_experts=NE,
                   n_activated_experts=TOPK, n_shared_experts=1, vocab_size=VOCAB,
                   n_hash_layers=n_hash_layers, score_func="sqrtsoftplus",
                   route_scale=1.5, swiglu_limit=10.0)

    with torch.no_grad():
        rmoe = REF.MoE(layer_id, ra).float()
    mmoe = MoE(layer_id, ma)

    gw = rng.standard_normal((NE, DIM)).astype(np.float32) * 0.05
    with torch.no_grad():
        rmoe.gate.weight.copy_(torch.from_numpy(gw))
    mmoe.gate.weight = mx.array(gw)

    if n_hash_layers > layer_id:
        # Real tid2eid rows hold DISTINCT experts (verified on the checkpoint: 0 of
        # 5000 sampled rows repeat). Sampling without replacement matches that;
        # sampling with replacement would create duplicate-expert rows, where the
        # reference's scatter and a sum-over-topk legitimately disagree.
        tid = np.stack([rng.choice(NE, size=TOPK, replace=False) for _ in range(VOCAB)]).astype(np.int32)
        with torch.no_grad():
            rmoe.gate.tid2eid.copy_(torch.from_numpy(tid))
        mmoe.gate.tid2eid = mx.array(tid)
    else:
        gb = rng.standard_normal(NE).astype(np.float32) * 0.3
        with torch.no_grad():
            rmoe.gate.bias.copy_(torch.from_numpy(gb))
        mmoe.gate.bias = mx.array(gb)

    # experts: reference holds a ModuleList; MLX holds stacked [NE, out, in]
    w1 = rng.standard_normal((NE, INTER, DIM)).astype(np.float32) * 0.05
    w2 = rng.standard_normal((NE, DIM, INTER)).astype(np.float32) * 0.05
    w3 = rng.standard_normal((NE, INTER, DIM)).astype(np.float32) * 0.05
    with torch.no_grad():
        for i in range(NE):
            rmoe.experts[i].w1.weight.copy_(torch.from_numpy(w1[i]))
            rmoe.experts[i].w2.weight.copy_(torch.from_numpy(w2[i]))
            rmoe.experts[i].w3.weight.copy_(torch.from_numpy(w3[i]))
    mmoe.experts.gate_proj.weight = mx.array(w1)
    mmoe.experts.down_proj.weight = mx.array(w2)
    mmoe.experts.up_proj.weight = mx.array(w3)

    s1 = rng.standard_normal((INTER, DIM)).astype(np.float32) * 0.05
    s2 = rng.standard_normal((DIM, INTER)).astype(np.float32) * 0.05
    s3 = rng.standard_normal((INTER, DIM)).astype(np.float32) * 0.05
    with torch.no_grad():
        rmoe.shared_experts.w1.weight.copy_(torch.from_numpy(s1))
        rmoe.shared_experts.w2.weight.copy_(torch.from_numpy(s2))
        rmoe.shared_experts.w3.weight.copy_(torch.from_numpy(s3))
    mmoe.shared_experts.w1.weight = mx.array(s1)
    mmoe.shared_experts.w2.weight = mx.array(s2)
    mmoe.shared_experts.w3.weight = mx.array(s3)

    return rmoe, mmoe, DIM, VOCAB


def run(tag, n_hash_layers, layer_id):
    print(f"\n[{tag}]  n_hash_layers={n_hash_layers} layer_id={layer_id}")
    rmoe, mmoe, DIM, VOCAB = build(n_hash_layers, layer_id)
    rng = np.random.default_rng(7)
    B, S = 2, 12
    x = (rng.standard_normal((B, S, DIM)) * 1.5).astype(np.float32)
    ids = rng.integers(0, VOCAB, size=(B, S)).astype(np.int64)

    with torch.no_grad():
        rw, ri = rmoe.gate(torch.from_numpy(x).view(-1, DIM), torch.from_numpy(ids).flatten())
        ry = rmoe(torch.from_numpy(x), torch.from_numpy(ids)).numpy()

    mw, mi = mmoe.gate(mx.array(x).reshape(-1, DIM), mx.array(ids).reshape(-1))
    my = np.array(mmoe(mx.array(x), mx.array(ids)))

    # expert selection must match as a set (tie order is unspecified)
    ri_s = np.sort(ri.numpy(), axis=-1)
    mi_s = np.sort(np.array(mi), axis=-1)
    agree = (ri_s == mi_s).all(axis=-1).mean()
    print(f"  expert selection agreement          {agree*100:.1f}%")
    assert agree == 1.0, "expert selection differs"

    # routing weights compared in the same (sorted-by-index) order
    ro = np.argsort(ri.numpy(), axis=-1)
    mo = np.argsort(np.array(mi), axis=-1)
    check("routing weights", np.take_along_axis(np.array(mw), mo, -1),
          np.take_along_axis(rw.numpy(), ro, -1), 2e-5)
    check("MoE output", my, ry, 3e-4)


def main():
    run("scored routing", 0, 3)     # layer 3 with n_hash_layers=0 -> scored
    run("hash routing", 3, 0)       # layer 0 with n_hash_layers=3 -> tid2eid lookup
    print("\nMoE PARITY PASS")


if __name__ == "__main__":
    main()
