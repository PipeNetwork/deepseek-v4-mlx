"""Parity: MLX Attention vs the REFERENCE torch Attention (prefill).

Runs all three layer flavours:
  * no compression      — pure sliding window, YaRN off
  * ratio 128           — window + every complete span, no indexer
  * ratio 4             — window + indexer-selected spans

The reference's sparse_attn is a TileLang kernel, so kernel_stub routes it to a
NumPy/torch transcription of the same math. Everything else in Attention.forward —
the low-rank q path, the weightless per-head RMS, MLA's shared KV, the inverse
rope on the output, the grouped o-projection — is torch and runs as shipped.

    python tests/test_attention.py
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


def torch_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Transcription of sparse_attn_kernel, in torch so the reference can run."""
    b, m, h, d = q.shape
    q = q.float(); kv = kv.float(); sink = attn_sink.float()
    idx = topk_idxs.long()
    safe = idx.clamp(min=0)
    gathered = torch.stack([kv[i][safe[i]] for i in range(b)])        # [b,m,k,d]
    valid = (idx >= 0).unsqueeze(2)                                   # [b,m,1,k]
    logits = torch.einsum("bmhd,bmkd->bmhk", q, gathered) * softmax_scale
    logits = torch.where(valid, logits, torch.full_like(logits, -float("inf")))
    mx_ = logits.amax(-1, keepdim=True)
    mx_ = torch.maximum(mx_, sink.view(1, 1, h, 1))
    w = torch.exp(logits - mx_)
    w = torch.where(valid, w, torch.zeros_like(w))
    denom = w.sum(-1, keepdim=True) + torch.exp(sink.view(1, 1, h, 1) - mx_)
    return (torch.einsum("bmhk,bmkd->bmhd", w, gathered) / denom).to(torch.float32)


kernel_stub.sparse_attn = torch_sparse_attn
sys.modules["kernel"] = kernel_stub
import model as REF
REF.sparse_attn = torch_sparse_attn
REF.rotate_activation = kernel_stub.hadamard_transform

from deepseek_v4_mlx.config import ModelArgs
from deepseek_v4_mlx.attention import Attention


def copy_linear(rmod, mmod, arr):
    with torch.no_grad():
        rmod.weight.copy_(torch.from_numpy(arr))
    mmod.weight = mx.array(arr)


def run(tag, ratios, layer_id, seqlen, dim=256, n_heads=4, head_dim=128,
        qlr=128, olr=64, groups=2, win=8):
    rng = np.random.default_rng(17)
    B = 2
    common = dict(dim=dim, n_heads=n_heads, head_dim=head_dim, rope_head_dim=64,
                  q_lora_rank=qlr, o_lora_rank=olr, o_groups=groups, window_size=win,
                  norm_eps=1e-6, index_n_heads=4, index_head_dim=128, index_topk=5,
                  original_seq_len=1024, rope_theta=10000.0, compress_rope_theta=40000.0,
                  rope_factor=16.0, beta_fast=32, beta_slow=1)
    ra = REF.ModelArgs(compress_ratios=tuple(ratios), max_batch_size=B,
                       max_seq_len=seqlen + 16, **common)
    ma = ModelArgs(compress_ratios=tuple(ratios), max_seq_len=seqlen + 16, **common)

    ratt = REF.Attention(layer_id, ra).float()
    matt = Attention(layer_id, ma)

    def r(*shape, s=0.05):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    copy_linear(ratt.wq_a, matt.wq_a, r(qlr, dim))
    copy_linear(ratt.wq_b, matt.wq_b, r(n_heads * head_dim, qlr))
    copy_linear(ratt.wkv, matt.wkv, r(head_dim, dim))
    copy_linear(ratt.wo_a, matt.wo_a, r(groups * olr, n_heads * head_dim // groups))
    copy_linear(ratt.wo_b, matt.wo_b, r(dim, groups * olr))
    for rn, mn, d_ in ((ratt.q_norm, matt.q_norm, qlr), (ratt.kv_norm, matt.kv_norm, head_dim)):
        w = (rng.standard_normal(d_) * 0.1 + 1.0).astype(np.float32)
        with torch.no_grad():
            rn.weight.copy_(torch.from_numpy(w))
        mn.weight = mx.array(w)
    sink = r(n_heads, s=0.5)
    with torch.no_grad():
        ratt.attn_sink.copy_(torch.from_numpy(sink))
    matt.attn_sink = mx.array(sink)

    ratio = ratios[layer_id]
    if ratio:
        coff = 2 if ratio == 4 else 1
        ape = r(ratio, coff * head_dim, s=0.1)
        ckv, cg = r(coff * head_dim, dim), r(coff * head_dim, dim)
        cn = (rng.standard_normal(head_dim) * 0.1 + 1.0).astype(np.float32)
        with torch.no_grad():
            ratt.compressor.ape.copy_(torch.from_numpy(ape))
            ratt.compressor.wkv.weight.copy_(torch.from_numpy(ckv))
            ratt.compressor.wgate.weight.copy_(torch.from_numpy(cg))
            ratt.compressor.norm.weight.copy_(torch.from_numpy(cn))
        matt.compressor.ape = mx.array(ape)
        matt.compressor.wkv.weight = mx.array(ckv)
        matt.compressor.wgate.weight = mx.array(cg)
        matt.compressor.norm.weight = mx.array(cn)

        if ratio == 4:
            iw = r(4 * 128, qlr)
            ip = r(4, dim)
            iape = r(4, 2 * 128, s=0.1)
            ikv, ig = r(2 * 128, dim), r(2 * 128, dim)
            inorm = (rng.standard_normal(128) * 0.1 + 1.0).astype(np.float32)
            with torch.no_grad():
                ratt.indexer.wq_b.weight.copy_(torch.from_numpy(iw))
                ratt.indexer.weights_proj.weight.copy_(torch.from_numpy(ip))
                ratt.indexer.compressor.ape.copy_(torch.from_numpy(iape))
                ratt.indexer.compressor.wkv.weight.copy_(torch.from_numpy(ikv))
                ratt.indexer.compressor.wgate.weight.copy_(torch.from_numpy(ig))
                ratt.indexer.compressor.norm.weight.copy_(torch.from_numpy(inorm))
            matt.indexer.wq_b.weight = mx.array(iw)
            matt.indexer.weights_proj.weight = mx.array(ip)
            matt.indexer.compressor.ape = mx.array(iape)
            matt.indexer.compressor.wkv.weight = mx.array(ikv)
            matt.indexer.compressor.wgate.weight = mx.array(ig)
            matt.indexer.compressor.norm.weight = mx.array(inorm)

    x = (rng.standard_normal((B, seqlen, dim)) * 1.0).astype(np.float32)
    with torch.no_grad():
        r_out = ratt(torch.from_numpy(x), 0).numpy()
    m_out = np.array(matt(mx.array(x)))

    assert r_out.shape == m_out.shape, f"{tag}: {m_out.shape} vs {r_out.shape}"
    d = np.abs(m_out - r_out).max()
    rel = d / max(np.abs(r_out).max(), 1e-9)
    print(f"  [{tag:26s}] out {str(r_out.shape):16s} max|Δ|={d:.3e} rel={rel:.2e}")
    assert rel < 5e-3, f"{tag}: rel {rel}"


def main():
    print("attention prefill parity:")
    run("no compression", (0, 0), 0, seqlen=24)
    run("ratio 128", (0, 128), 1, seqlen=256)
    run("ratio 4 + indexer", (0, 4), 1, seqlen=32)
    print("\nATTENTION PARITY PASS")


if __name__ == "__main__":
    main()
