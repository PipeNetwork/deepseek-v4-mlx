"""Configuration for DeepSeek-V4 (MLX port).

Parses the HuggingFace ``config.json`` layout published with
``deepseek-ai/DeepSeek-V4-Flash-0731``. The reference ``inference/config.json``
uses different key names for the same values (``dim`` vs ``hidden_size``,
``n_layers`` vs ``num_hidden_layers``, ...), so both spellings are accepted —
handy for running the reference and this port off one file during parity work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _get(d: dict, *names, default=None):
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


@dataclass
class ModelArgs:
    vocab_size: int = 129280
    dim: int = 4096
    n_layers: int = 43
    n_hash_layers: int = 3
    moe_inter_dim: int = 2048

    # attention (MLA)
    n_heads: int = 64
    head_dim: int = 512
    rope_head_dim: int = 64
    q_lora_rank: int = 1024
    o_lora_rank: int = 1024
    o_groups: int = 8
    window_size: int = 128
    norm_eps: float = 1e-6

    # MoE
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    n_activated_experts: int = 6
    score_func: str = "sqrtsoftplus"
    route_scale: float = 1.5
    swiglu_limit: float = 10.0

    # KV compression: one ratio per layer (0 = none, pure sliding window)
    compress_ratios: tuple = ()
    compress_rope_theta: float = 160000.0

    # rope / YaRN
    original_seq_len: int = 65536
    rope_theta: float = 10000.0
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    max_seq_len: int = 1048576

    # sparse-attention indexer
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512

    # hyper-connections
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # REAP: experts kept in the *scored* layers (None = unpruned)
    reap_kept_experts: int | None = None

    # side-paths dropped for inference (kept for provenance)
    n_mtp_layers: int = 0
    dspark_block_size: int = 0
    dspark_target_layer_ids: tuple = ()

    @property
    def nope_head_dim(self) -> int:
        return self.head_dim - self.rope_head_dim

    def compress_ratio(self, layer_id: int) -> int:
        """Compression ratio for a layer; 0 means pure sliding-window attention."""
        if layer_id < len(self.compress_ratios):
            return int(self.compress_ratios[layer_id])
        return 0

    def is_hash_layer(self, layer_id: int) -> bool:
        """First ``n_hash_layers`` route experts by token-id lookup, not by score."""
        return layer_id < self.n_hash_layers

    def n_experts_for(self, layer_id: int) -> int:
        """Routed-expert count for a layer — REAP prunes only the scored layers.

        Hash layers index a fixed ``tid2eid`` table, so dropping an expert there
        would leave table entries pointing at nothing. They keep the full set, and
        a pruned checkpoint therefore has *two* expert counts. Storing one global
        ``n_routed_experts`` would silently build the hash layers too small and
        load garbage into them.
        """
        if self.reap_kept_experts and not self.is_hash_layer(layer_id):
            return self.reap_kept_experts
        return self.n_routed_experts

    @classmethod
    def from_dict(cls, c: dict) -> "ModelArgs":
        rope = _get(c, "rope_scaling", default={}) or {}
        return cls(
            vocab_size=_get(c, "vocab_size", default=129280),
            dim=_get(c, "hidden_size", "dim", default=4096),
            n_layers=_get(c, "num_hidden_layers", "n_layers", default=43),
            n_hash_layers=_get(c, "num_hash_layers", "n_hash_layers", default=0),
            moe_inter_dim=_get(c, "moe_intermediate_size", "moe_inter_dim", default=2048),
            n_heads=_get(c, "num_attention_heads", "n_heads", default=64),
            head_dim=_get(c, "head_dim", default=512),
            rope_head_dim=_get(c, "qk_rope_head_dim", "rope_head_dim", default=64),
            q_lora_rank=_get(c, "q_lora_rank", default=1024),
            o_lora_rank=_get(c, "o_lora_rank", default=1024),
            o_groups=_get(c, "o_groups", default=8),
            window_size=_get(c, "sliding_window", "window_size", default=128),
            norm_eps=_get(c, "rms_norm_eps", "norm_eps", default=1e-6),
            n_routed_experts=_get(c, "n_routed_experts", default=256),
            n_shared_experts=_get(c, "n_shared_experts", default=1),
            n_activated_experts=_get(c, "num_experts_per_tok", "n_activated_experts", default=6),
            score_func=_get(c, "scoring_func", "score_func", default="sqrtsoftplus"),
            route_scale=_get(c, "routed_scaling_factor", "route_scale", default=1.5),
            swiglu_limit=_get(c, "swiglu_limit", default=0.0),
            compress_ratios=tuple(_get(c, "compress_ratios", default=()) or ()),
            compress_rope_theta=_get(c, "compress_rope_theta", default=160000.0),
            original_seq_len=_get(rope, "original_max_position_embeddings",
                                  default=_get(c, "original_seq_len", default=65536)),
            rope_theta=_get(c, "rope_theta", default=10000.0),
            rope_factor=_get(rope, "factor", default=_get(c, "rope_factor", default=16.0)),
            beta_fast=_get(rope, "beta_fast", default=_get(c, "beta_fast", default=32)),
            beta_slow=_get(rope, "beta_slow", default=_get(c, "beta_slow", default=1)),
            max_seq_len=_get(c, "max_position_embeddings", "max_seq_len", default=1048576),
            index_n_heads=_get(c, "index_n_heads", default=64),
            index_head_dim=_get(c, "index_head_dim", default=128),
            index_topk=_get(c, "index_topk", default=512),
            hc_mult=_get(c, "hc_mult", default=4),
            hc_sinkhorn_iters=_get(c, "hc_sinkhorn_iters", default=20),
            hc_eps=_get(c, "hc_eps", default=1e-6),
            reap_kept_experts=(c.get("reap") or {}).get("kept_experts"),
            n_mtp_layers=_get(c, "num_nextn_predict_layers", "n_mtp_layers", default=0),
            dspark_block_size=_get(c, "dspark_block_size", default=0),
            dspark_target_layer_ids=tuple(_get(c, "dspark_target_layer_ids", default=()) or ()),
        )

    @property
    def raw(self) -> dict[str, Any]:
        return {"model_type": "deepseek_v4"}
