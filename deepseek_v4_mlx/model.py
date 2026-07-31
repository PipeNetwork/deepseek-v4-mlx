"""DeepSeek-V4 block and full model.

The block is where Hyper-Connections meet the sub-layers: instead of
``x = x + attn(norm(x))`` it is

    residual = x                      # [b, s, hc, d]
    x, post, comb = hc_pre(x, ...)    # 4 copies -> 1
    x = attn(attn_norm(x))
    x = hc_post(x, residual, post, comb)   # 1 -> 4, mixing the previous 4

and the same again around the MoE. The MoE additionally takes ``input_ids``,
because hash-routed layers look their experts up by token id.

The model expands the embedding to ``hc_mult`` identical copies on the way in and
collapses them with a single gate (``hc_head``) on the way out.

DSpark and the MTP head are deliberately absent: they hang off the reference's
``forward_spec`` path and are not used for ordinary generation.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .attention import Attention
from .config import ModelArgs
from .hyper_connections import hc_head, hc_post, hc_pre
from .layers import RMSNorm
from .moe import MoE


class Block(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.hc_mult = args.hc_mult
        self.hc_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps

        self.attn = Attention(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.attn_norm = RMSNorm(args.dim, args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps)

        mix_hc = (2 + args.hc_mult) * args.hc_mult
        hc_dim = args.hc_mult * args.dim
        self.hc_attn_fn = mx.zeros((mix_hc, hc_dim), dtype=mx.float32)
        self.hc_ffn_fn = mx.zeros((mix_hc, hc_dim), dtype=mx.float32)
        self.hc_attn_base = mx.zeros((mix_hc,), dtype=mx.float32)
        self.hc_ffn_base = mx.zeros((mix_hc,), dtype=mx.float32)
        self.hc_attn_scale = mx.zeros((3,), dtype=mx.float32)
        self.hc_ffn_scale = mx.zeros((3,), dtype=mx.float32)

    def __call__(self, x: mx.array, input_ids: mx.array | None = None,
                 cache=None) -> mx.array:
        residual = x
        h, post, comb = hc_pre(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
                               self.hc_mult, self.hc_iters, self.norm_eps, self.hc_eps)
        h = self.attn(self.attn_norm(h), cache)
        x = hc_post(h, residual, post, comb)

        residual = x
        h, post, comb = hc_pre(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
                               self.hc_mult, self.hc_iters, self.norm_eps, self.hc_eps)
        h = self.ffn(self.ffn_norm(h), input_ids)
        return hc_post(h, residual, post, comb)


class Model(nn.Module):
    """embed -> expand to hc copies -> blocks -> collapse -> norm -> logits."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.hc_mult = args.hc_mult
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.layers = [Block(i, args) for i in range(args.n_layers)]
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.head = nn.Linear(args.dim, args.vocab_size, bias=False)

        self.hc_head_fn = mx.zeros((args.hc_mult, args.hc_mult * args.dim), dtype=mx.float32)
        self.hc_head_base = mx.zeros((args.hc_mult,), dtype=mx.float32)
        self.hc_head_scale = mx.zeros((1,), dtype=mx.float32)

    def __call__(self, input_ids: mx.array, last_logit_only: bool = False,
                 cache=None) -> mx.array:
        h = self.embed(input_ids)
        # the four Hyper-Connection streams start as identical copies
        h = mx.broadcast_to(h[:, :, None, :], (*h.shape[:2], self.hc_mult, h.shape[-1]))

        for i, layer in enumerate(self.layers):
            h = layer(h, input_ids, cache[i] if cache is not None else None)

        h = hc_head(h, self.hc_head_fn, self.hc_head_scale, self.hc_head_base,
                    self.args.norm_eps, self.args.hc_eps)
        h = self.norm(h)
        if last_logit_only:
            h = h[:, -1:]
        # the reference keeps the LM head in fp32
        return self.head(h.astype(mx.float32))
