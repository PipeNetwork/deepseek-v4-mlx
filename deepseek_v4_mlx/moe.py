"""DeepSeek-V4 MoE: hash-or-score routing, clamped-SwiGLU experts, one shared expert.

Two things differ from every other MoE in ``mlx-lm``:

* **The first ``n_hash_layers`` layers do not score experts at all.** They read the
  six expert indices straight out of a ``tid2eid[vocab_size, n_activated]`` table
  indexed by *token id*, so routing there is independent of context.
* **The selection bias does not reach the routing weights.** Scores are captured
  *before* the bias is added; the bias only reorders the top-k. Applying it to the
  weights too is the obvious mistake and would be invisible on a smoke test.

Routing weights are applied after ``down_proj`` rather than before it as in the
reference. ``down_proj`` is linear and the weight is one scalar per token, so
``w2(w * h) == w * w2(h)``; doing it afterwards is what lets the batched
:class:`SwitchGLU` gather-matmul be used instead of a 256-iteration Python loop.

That rewrite sums each token's expert outputs, whereas the reference scatters them.
The two agree as long as a token's expert indices are distinct — which holds for
this checkpoint: every sampled ``tid2eid`` row contains 6 distinct experts, and
scored routing takes a top-k, which cannot repeat.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import SwitchGLU

from .config import ModelArgs


class ClampedSwiGLU(nn.Module):
    """SwiGLU with V4's asymmetric clamp: ``up`` two-sided, ``gate`` upper-only.

    Called as ``activation(x_up, x_gate)`` to match ``SwitchGLU``.
    """

    def __init__(self, limit: float = 0.0):
        super().__init__()
        self.limit = limit

    def __call__(self, x, gate):
        if self.limit > 0:
            x = mx.clip(x, -self.limit, self.limit)
            gate = mx.minimum(gate, self.limit)
        return nn.silu(gate) * x


class Gate(nn.Module):
    """Routes each token to ``n_activated_experts`` experts.

    ``hash=True`` layers use the ``tid2eid`` lookup and carry no bias; scored
    layers carry a per-expert selection bias.
    """

    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.hash = args.is_hash_layer(layer_id)
        n_exp = args.n_experts_for(layer_id)
        self.weight = mx.zeros((n_exp, args.dim))
        if self.hash:
            self.tid2eid = mx.zeros((args.vocab_size, args.n_activated_experts), dtype=mx.int32)
        else:
            self.bias = mx.zeros((n_exp,), dtype=mx.float32)

    def __call__(self, x: mx.array, input_ids: mx.array | None = None):
        scores = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        if self.score_func == "softmax":
            scores = mx.softmax(scores, axis=-1)
        elif self.score_func == "sigmoid":
            scores = mx.sigmoid(scores)
        else:  # sqrtsoftplus
            scores = mx.sqrt(nn.softplus(scores))

        original_scores = scores
        if not self.hash:
            # bias shifts *selection* only — weights are read from original_scores
            scores = scores + self.bias
            indices = mx.argpartition(-scores, self.topk - 1, axis=-1)[..., :self.topk]
            # argpartition does not order within the partition; sort so the expert
            # order matches topk() and the gathered weights line up.
            part = mx.take_along_axis(scores, indices, axis=-1)
            order = mx.argsort(-part, axis=-1)
            indices = mx.take_along_axis(indices, order, axis=-1)
        else:
            indices = self.tid2eid[input_ids]

        weights = mx.take_along_axis(original_scores, indices, axis=-1)
        if self.score_func != "softmax":
            weights = weights / mx.sum(weights, axis=-1, keepdims=True)
        weights = weights * self.route_scale
        return weights, indices


class MoE(nn.Module):
    """256 routed experts (top-6) plus 1 always-on shared expert."""

    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.gate = Gate(layer_id, args)
        act = ClampedSwiGLU(args.swiglu_limit)
        self.experts = SwitchGLU(args.dim, args.moe_inter_dim,
                                 args.n_experts_for(layer_id), activation=act)
        self.shared_experts = SharedExpert(args.dim, args.moe_inter_dim, args.swiglu_limit)

    def __call__(self, x: mx.array, input_ids: mx.array | None = None) -> mx.array:
        shape = x.shape
        xf = x.reshape(-1, self.dim)
        ids = input_ids.reshape(-1) if input_ids is not None else None

        weights, indices = self.gate(xf, ids)
        y = self.experts(xf, indices)                       # [tokens, topk, dim]
        y = (y * weights[..., None].astype(y.dtype)).sum(axis=-2)
        y = y + self.shared_experts(xf)
        return y.reshape(shape).astype(x.dtype)


class SharedExpert(nn.Module):
    """The always-on expert. Same clamped SwiGLU, no routing weight."""

    def __init__(self, dim: int, inter_dim: int, limit: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim, bias=False)
        self.w2 = nn.Linear(inter_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, inter_dim, bias=False)
        self.limit = limit

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        gate = self.w1(x).astype(mx.float32)
        up = self.w3(x).astype(mx.float32)
        if self.limit > 0:
            up = mx.clip(up, -self.limit, self.limit)
            gate = mx.minimum(gate, self.limit)
        h = nn.silu(gate) * up
        return self.w2(h.astype(dtype))
