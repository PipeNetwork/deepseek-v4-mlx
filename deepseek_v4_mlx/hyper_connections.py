"""Hyper-Connections (HC) — DeepSeek-V4's replacement for the plain residual stream.

Instead of carrying one hidden state, a V4 block carries ``hc_mult`` (=4) parallel
copies. Each sub-layer:

  * ``hc_pre``  reduces the 4 copies to 1 via learned per-copy weights, and also
    emits the ``post`` (expand) weights and a ``comb`` (combination) matrix,
  * the sub-layer (attention or MoE) runs on that single reduced state,
  * ``hc_post`` writes the result back out to 4 copies, mixing in the previous 4
    via ``comb``.

All three weight sets come from one projection of the flattened state, split and
normalized by :func:`split_sinkhorn`. ``comb`` is made doubly-stochastic-ish by
Sinkhorn iteration (alternating row/column normalization), which is what keeps the
4 streams from collapsing into each other.

Ported from the reference ``hc_split_sinkhorn_kernel`` in ``inference/kernel.py``
and ``Block.hc_pre`` / ``Block.hc_post`` in ``inference/model.py``. The kernel is
pure elementwise + reductions, so this is a faithful transcription rather than an
approximation.
"""

from __future__ import annotations

import mlx.core as mx


def split_sinkhorn(mixes: mx.array, hc_scale: mx.array, hc_base: mx.array,
                   hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
    """Split one projection into (pre, post, comb).

    ``mixes``: [..., (2 + hc) * hc]  -- the projected+normalized state
    ``hc_scale``: [3]                -- one scale per output group
    ``hc_base``:  [(2 + hc) * hc]    -- one bias per output element

    Returns ``pre`` [..., hc], ``post`` [..., hc], ``comb`` [..., hc, hc].

    Layout matches the reference kernel exactly: the first ``hc`` entries feed
    ``pre``, the next ``hc`` feed ``post``, and the remaining ``hc*hc`` form
    ``comb`` in row-major order.
    """
    hc = hc_mult
    mixes = mixes.astype(mx.float32)
    scale = hc_scale.astype(mx.float32)
    base = hc_base.astype(mx.float32)

    # pre: sigmoid(x*s0 + b) + eps          -- strictly positive reduce weights
    pre = mx.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    # post: 2*sigmoid(x*s1 + b)             -- expand weights, mean 1 at init
    post = 2.0 * mx.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])

    comb = mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]
    comb = comb.reshape(*comb.shape[:-1], hc, hc)

    # Row softmax, then one column normalization, then (iters-1) full Sinkhorn
    # sweeps. The eps terms are inside the divisions in the reference kernel;
    # keeping them there matters because comb rows can get very small.
    comb = mx.softmax(comb, axis=-1) + eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)

    return pre, post, comb


def hc_pre(x: mx.array, hc_fn: mx.array, hc_scale: mx.array, hc_base: mx.array,
           hc_mult: int, sinkhorn_iters: int, norm_eps: float, hc_eps: float):
    """Reduce the ``hc`` residual copies to one state.

    ``x``: [b, s, hc, d] -> returns ([b, s, d], post [b,s,hc], comb [b,s,hc,hc]).

    The projection input is the *flattened* [b, s, hc*d] state scaled by its RMS
    reciprocal — note the reference multiplies by rsqrt AFTER the linear, which is
    equivalent here only because rsqrt is per-token; it is transcribed in that
    order to keep the arithmetic bit-for-bit comparable.
    """
    shape = x.shape
    dtype = x.dtype
    xf = x.reshape(*shape[:2], -1).astype(mx.float32)
    rsqrt = mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + norm_eps)
    mixes = (xf @ hc_fn.astype(mx.float32).T) * rsqrt
    pre, post, comb = split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    y = mx.sum(pre[..., None] * xf.reshape(shape), axis=2)
    return y.astype(dtype), post, comb


def hc_post(x: mx.array, residual: mx.array, post: mx.array, comb: mx.array) -> mx.array:
    """Expand the sub-layer output back to ``hc`` copies and mix in the residual.

    ``x``: [b, s, d]; ``residual``: [b, s, hc, d]; returns [b, s, hc, d].

    Output copy ``k`` is ``post[k]*x + sum_j comb[j, k] * residual[j]`` — residual is
    indexed by ``j``, the axis being summed, so it must sit on axis 2 of the product
    (the reference's ``residual.unsqueeze(-2)``). Broadcasting it onto axis 3 instead
    silently computes ``(sum_j comb[j, k]) * residual[k]``, which has the right shape
    and stays finite, so only a value comparison catches it.
    """
    prod = comb[..., None] * residual[..., :, None, :]     # [b, s, j, k, d]
    out = post[..., None] * x[..., None, :] + mx.sum(prod, axis=2)
    return out.astype(x.dtype)


def hc_head(x: mx.array, hc_fn: mx.array, hc_scale: mx.array, hc_base: mx.array,
            norm_eps: float, hc_eps: float) -> mx.array:
    """Final reduction before the LM head: like :func:`hc_pre` but weights only.

    Uses the raw sigmoid gate without the Sinkhorn split, matching
    ``Block.hc_head`` in the reference.
    """
    shape = x.shape
    dtype = x.dtype
    xf = x.reshape(*shape[:2], -1).astype(mx.float32)
    rsqrt = mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + norm_eps)
    mixes = (xf @ hc_fn.astype(mx.float32).T) * rsqrt
    pre = mx.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    y = mx.sum(pre[..., None] * xf.reshape(shape), axis=2)
    return y.astype(dtype)
