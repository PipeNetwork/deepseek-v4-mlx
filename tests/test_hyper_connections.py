"""Parity: MLX Hyper-Connections vs a NumPy transcription of the reference kernel.

The reference `hc_split_sinkhorn` is a TileLang GPU kernel, so it cannot be run
here directly. It is, however, pure elementwise math plus row/column reductions —
transcribed below straight from `inference/kernel.py` so the two implementations
are independent expressions of the same spec rather than one calling the other.

    python tests/test_hyper_connections.py
"""

import os
import sys

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepseek_v4_mlx.hyper_connections import split_sinkhorn, hc_pre, hc_post


def ref_split_sinkhorn(mixes, hc_scale, hc_base, hc=4, iters=20, eps=1e-6):
    """NumPy transcription of hc_split_sinkhorn_kernel (inference/kernel.py:372)."""
    n = mixes.shape[0]
    pre = 1.0 / (1.0 + np.exp(-(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]))) + eps
    post = 2.0 / (1.0 + np.exp(-(mixes[:, hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])))

    comb = np.empty((n, hc, hc), dtype=np.float32)
    for j in range(hc):
        for k in range(hc):
            comb[:, j, k] = mixes[:, j * hc + k + hc * 2] * hc_scale[2] + hc_base[j * hc + k + hc * 2]

    # row softmax + eps
    row_max = comb.max(axis=2, keepdims=True)
    comb = np.exp(comb - row_max)
    comb = comb / comb.sum(axis=2, keepdims=True) + eps
    # one column normalization
    comb = comb / (comb.sum(axis=1, keepdims=True) + eps)
    # iters-1 full sweeps
    for _ in range(iters - 1):
        comb = comb / (comb.sum(axis=2, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=1, keepdims=True) + eps)
    return pre, post, comb


def main():
    rng = np.random.default_rng(0)
    HC, D, B, S = 4, 64, 2, 7
    mix_hc = (2 + HC) * HC

    mixes = rng.standard_normal((B * S, mix_hc)).astype(np.float32) * 2.0
    hc_scale = rng.standard_normal(3).astype(np.float32)
    hc_base = rng.standard_normal(mix_hc).astype(np.float32)

    r_pre, r_post, r_comb = ref_split_sinkhorn(mixes, hc_scale, hc_base, HC)
    m_pre, m_post, m_comb = split_sinkhorn(mx.array(mixes), mx.array(hc_scale),
                                           mx.array(hc_base), HC)
    mx.eval(m_pre, m_post, m_comb)

    for name, r, m in (("pre", r_pre, m_pre), ("post", r_post, m_post), ("comb", r_comb, m_comb)):
        d = np.abs(np.array(m) - r).max()
        print(f"  {name:5s} max|Δ| = {d:.3e}   shape {tuple(m.shape)}")
        assert d < 2e-5, f"{name} mismatch: {d}"

    # comb should be close to doubly stochastic after 20 Sinkhorn iterations
    c = np.array(m_comb)
    print(f"  comb row sums  in [{c.sum(-1).min():.4f}, {c.sum(-1).max():.4f}]")
    print(f"  comb col sums  in [{c.sum(-2).min():.4f}, {c.sum(-2).max():.4f}]")

    # hc_pre / hc_post against NumPy transcriptions of Block.hc_pre / Block.hc_post.
    # Values, not just shapes: an axis mix-up in hc_post produces the right shape and
    # stays finite, so a shape assertion alone passes a wrong implementation.
    x_np = rng.standard_normal((B, S, HC, D)).astype(np.float32)
    fn_np = (rng.standard_normal((mix_hc, HC * D)) * 0.02).astype(np.float32)
    x = mx.array(x_np)
    hc_fn = mx.array(fn_np)

    xf = x_np.reshape(B, S, -1)
    rsq = 1.0 / np.sqrt((xf ** 2).mean(-1, keepdims=True) + 1e-6)
    mixes_np = (xf @ fn_np.T) * rsq
    p_np, po_np, cb_np = ref_split_sinkhorn(mixes_np.reshape(-1, mix_hc), hc_scale, hc_base, HC)
    p_np = p_np.reshape(B, S, HC); po_np = po_np.reshape(B, S, HC); cb_np = cb_np.reshape(B, S, HC, HC)
    y_np = (p_np[..., None] * x_np).sum(2)                      # Block.hc_pre

    y, post, comb = hc_pre(x, hc_fn, mx.array(hc_scale), mx.array(hc_base), HC, 20, 1e-6, 1e-6)
    mx.eval(y, post, comb)
    for name, r, m in (("hc_pre out", y_np, y), ("hc_pre post", po_np, post),
                       ("hc_pre comb", cb_np, comb)):
        d = np.abs(np.array(m) - r).max()
        print(f"  {name:12s} max|Δ| = {d:.3e}")
        assert d < 5e-5, f"{name}: {d}"

    # Block.hc_post: out[..., k, :] = post[k]*y + sum_j comb[..., j, k] * residual[..., j, :]
    out_np = po_np[..., None] * y_np[..., None, :] + np.einsum("bsjk,bsjd->bskd", cb_np, x_np)
    out = hc_post(y, x, post, comb)
    mx.eval(out)
    d = np.abs(np.array(out) - out_np).max()
    print(f"  {'hc_post':12s} max|Δ| = {d:.3e}   shape {tuple(out.shape)}")
    assert out.shape == (B, S, HC, D)
    assert d < 5e-5, f"hc_post: {d}"

    # guard the specific axis mix-up: the wrong broadcast indexes residual by k
    wrong = po_np[..., None] * y_np[..., None, :] + np.einsum("bsjk,bskd->bskd", cb_np, x_np)
    assert np.abs(wrong - out_np).max() > 1e-3, "test cannot distinguish the two forms"
    print(f"  (wrong-axis form differs by {np.abs(wrong - out_np).max():.3e} — test is discriminating)")

    print("\nHYPER-CONNECTIONS PARITY PASS")


if __name__ == "__main__":
    main()
