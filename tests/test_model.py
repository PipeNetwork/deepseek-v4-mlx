"""End-to-end parity: a tiny full DeepSeek-V4 vs the REFERENCE torch Transformer.

This is the test that matters — every mechanism at once, wired together, with the
Hyper-Connection stream running the length of the model. Random weights on a small
config, both implementations fed identical tensors, logits compared.

The reference's TileLang kernels are substituted (fake-quant, Sinkhorn, sparse
attention) by transcriptions written from their published descriptions; everything
else runs as shipped, including the layer stack and the HC wiring.

    python tests/test_model.py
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
from test_attention import torch_sparse_attn


def torch_hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """Transcription of hc_split_sinkhorn_kernel (inference/kernel.py:372).

    The kernel signature is 2-D [n, mix_hc]; the wrapper flattens leading dims and
    restores them. Done with trailing-axis indexing here so any leading shape works.
    """
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]
    comb = comb.reshape(*comb.shape[:-1], hc, hc)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


kernel_stub.sparse_attn = torch_sparse_attn
kernel_stub.hc_split_sinkhorn = torch_hc_split_sinkhorn
sys.modules["kernel"] = kernel_stub
import model as REF
REF.sparse_attn = torch_sparse_attn
REF.hc_split_sinkhorn = torch_hc_split_sinkhorn
REF.rotate_activation = kernel_stub.hadamard_transform

from deepseek_v4_mlx.config import ModelArgs
from deepseek_v4_mlx.model import Model

CFG = dict(
    vocab_size=512, dim=128, n_layers=4, n_hash_layers=2, moe_inter_dim=64,
    n_heads=4, head_dim=128, rope_head_dim=64, q_lora_rank=64, o_lora_rank=32,
    o_groups=2, window_size=8, norm_eps=1e-6,
    n_routed_experts=8, n_shared_experts=1, n_activated_experts=3,
    score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0,
    compress_ratios=(0, 4, 128, 0),
    compress_rope_theta=40000.0, original_seq_len=1024, rope_theta=10000.0,
    rope_factor=16.0, beta_fast=32, beta_slow=1,
    index_n_heads=4, index_head_dim=128, index_topk=4,
    hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
)


def transplant(rm, mm, rng):
    """Copy random weights into both models."""
    def w(*shape, s=0.05):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def setl(rmod, mmod, arr):
        with torch.no_grad():
            rmod.weight.copy_(torch.from_numpy(arr))
        mmod.weight = mx.array(arr)

    def setnorm(rmod, mmod, d):
        a = (rng.standard_normal(d) * 0.1 + 1.0).astype(np.float32)
        with torch.no_grad():
            rmod.weight.copy_(torch.from_numpy(a))
        mmod.weight = mx.array(a)

    def setp(rparam, arr):
        with torch.no_grad():
            rparam.copy_(torch.from_numpy(arr))

    V, D, HC = CFG["vocab_size"], CFG["dim"], CFG["hc_mult"]
    emb = w(V, D, s=0.02)
    setp(rm.embed.weight, emb); mm.embed.weight = mx.array(emb)
    setnorm(rm.norm, mm.norm, D)
    head = w(V, D, s=0.02)
    setp(rm.head.weight, head); mm.head.weight = mx.array(head)

    hf = w(HC, HC * D, s=0.02); setp(rm.hc_head_fn, hf); mm.hc_head_fn = mx.array(hf)
    hb = w(HC, s=0.3); setp(rm.hc_head_base, hb); mm.hc_head_base = mx.array(hb)
    hs = w(1, s=0.5); setp(rm.hc_head_scale, hs); mm.hc_head_scale = mx.array(hs)

    mix = (2 + HC) * HC
    for li in range(CFG["n_layers"]):
        rb, mb = rm.layers[li], mm.layers[li]
        for nm in ("attn", "ffn"):
            fn = w(mix, HC * D, s=0.02)
            ba = w(mix, s=0.3)
            sc = w(3, s=0.5)
            setp(getattr(rb, f"hc_{nm}_fn"), fn); setattr(mb, f"hc_{nm}_fn", mx.array(fn))
            setp(getattr(rb, f"hc_{nm}_base"), ba); setattr(mb, f"hc_{nm}_base", mx.array(ba))
            setp(getattr(rb, f"hc_{nm}_scale"), sc); setattr(mb, f"hc_{nm}_scale", mx.array(sc))
        setnorm(rb.attn_norm, mb.attn_norm, D)
        setnorm(rb.ffn_norm, mb.ffn_norm, D)

        # attention
        ra, ma = rb.attn, mb.attn
        NH, HD, QLR, OLR, G = CFG["n_heads"], CFG["head_dim"], CFG["q_lora_rank"], CFG["o_lora_rank"], CFG["o_groups"]
        setl(ra.wq_a, ma.wq_a, w(QLR, D))
        setl(ra.wq_b, ma.wq_b, w(NH * HD, QLR))
        setl(ra.wkv, ma.wkv, w(HD, D))
        setl(ra.wo_a, ma.wo_a, w(G * OLR, NH * HD // G))
        setl(ra.wo_b, ma.wo_b, w(D, G * OLR))
        setnorm(ra.q_norm, ma.q_norm, QLR)
        setnorm(ra.kv_norm, ma.kv_norm, HD)
        sk = w(NH, s=0.5); setp(ra.attn_sink, sk); ma.attn_sink = mx.array(sk)

        ratio = CFG["compress_ratios"][li]
        if ratio:
            coff = 2 if ratio == 4 else 1
            ape = w(ratio, coff * HD, s=0.1)
            setp(ra.compressor.ape, ape); ma.compressor.ape = mx.array(ape)
            setl(ra.compressor.wkv, ma.compressor.wkv, w(coff * HD, D))
            setl(ra.compressor.wgate, ma.compressor.wgate, w(coff * HD, D))
            setnorm(ra.compressor.norm, ma.compressor.norm, HD)
            if ratio == 4:
                INH, IHD = CFG["index_n_heads"], CFG["index_head_dim"]
                setl(ra.indexer.wq_b, ma.indexer.wq_b, w(INH * IHD, QLR))
                setl(ra.indexer.weights_proj, ma.indexer.weights_proj, w(INH, D))
                iape = w(ratio, 2 * IHD, s=0.1)
                setp(ra.indexer.compressor.ape, iape); ma.indexer.compressor.ape = mx.array(iape)
                setl(ra.indexer.compressor.wkv, ma.indexer.compressor.wkv, w(2 * IHD, D))
                setl(ra.indexer.compressor.wgate, ma.indexer.compressor.wgate, w(2 * IHD, D))
                setnorm(ra.indexer.compressor.norm, ma.indexer.compressor.norm, IHD)

        # MoE
        NE, TOPK, INTER = CFG["n_routed_experts"], CFG["n_activated_experts"], CFG["moe_inter_dim"]
        gw = w(NE, D)
        setp(rb.ffn.gate.weight, gw); mb.ffn.gate.weight = mx.array(gw)
        if li < CFG["n_hash_layers"]:
            tid = np.stack([rng.choice(NE, size=TOPK, replace=False)
                            for _ in range(V)]).astype(np.int32)
            setp(rb.ffn.gate.tid2eid, torch.from_numpy(tid).int().numpy())
            mb.ffn.gate.tid2eid = mx.array(tid)
        else:
            gb = w(NE, s=0.3)
            setp(rb.ffn.gate.bias, gb); mb.ffn.gate.bias = mx.array(gb)

        e1 = w(NE, INTER, D); e2 = w(NE, D, INTER); e3 = w(NE, INTER, D)
        for i in range(NE):
            setp(rb.ffn.experts[i].w1.weight, e1[i])
            setp(rb.ffn.experts[i].w2.weight, e2[i])
            setp(rb.ffn.experts[i].w3.weight, e3[i])
        mb.ffn.experts.gate_proj.weight = mx.array(e1)
        mb.ffn.experts.down_proj.weight = mx.array(e2)
        mb.ffn.experts.up_proj.weight = mx.array(e3)

        s1, s2, s3 = w(INTER, D), w(D, INTER), w(INTER, D)
        setl(rb.ffn.shared_experts.w1, mb.ffn.shared_experts.w1, s1)
        setl(rb.ffn.shared_experts.w2, mb.ffn.shared_experts.w2, s2)
        setl(rb.ffn.shared_experts.w3, mb.ffn.shared_experts.w3, s3)


def main():
    rng = np.random.default_rng(23)
    B, S = 1, 24

    ra = REF.ModelArgs(max_batch_size=B, max_seq_len=S + 16, dtype="bf16",
                       scale_fmt=None, scale_dtype="fp32", **CFG)
    ma = ModelArgs(max_seq_len=S + 16, **CFG)

    with torch.no_grad():
        rm = REF.Transformer(ra).float()
    mm = Model(ma)
    transplant(rm, mm, rng)

    ids = rng.integers(0, CFG["vocab_size"], size=(B, S)).astype(np.int64)

    with torch.no_grad():
        _, r_logits, _ = rm(torch.from_numpy(ids), 0)
    r_logits = r_logits.float().numpy()                       # [B, V] — last position only

    m_logits = np.array(mm(mx.array(ids), last_logit_only=True))[:, 0]   # [B, V]

    print(f"  logits shape: reference {r_logits.shape}  mlx {m_logits.shape}")
    assert r_logits.shape == m_logits.shape

    d = np.abs(m_logits - r_logits).max()
    rel = d / max(np.abs(r_logits).max(), 1e-9)
    print(f"  max|Δ|      = {d:.3e}")
    print(f"  mean|Δ|     = {np.abs(m_logits - r_logits).mean():.3e}")
    print(f"  mean|ref|   = {np.abs(r_logits).mean():.3e}   (rel max Δ = {rel:.2e})")

    r_top = r_logits.argmax(-1)
    m_top = m_logits.argmax(-1)
    print(f"  argmax agreement = {(r_top == m_top).mean()*100:.1f}%")

    # ranking agreement over the whole vocabulary is the stricter check
    corr = np.corrcoef(r_logits.ravel(), m_logits.ravel())[0, 1]
    print(f"  logit correlation = {corr:.8f}")

    assert rel < 5e-3, f"relative error {rel}"
    assert (r_top == m_top).all(), "argmax disagrees"
    print("\nFULL MODEL PARITY PASS")


if __name__ == "__main__":
    main()
