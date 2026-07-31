"""Load a converted DeepSeek-V4 MLX build."""

from __future__ import annotations

import glob
import json
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .config import ModelArgs
from .convert import bits_for, is_quant_target
from .model import Model


def quant_predicate(group_size: int, bits: int, expert_bits: int | None):
    """Quantize exactly what the converter did, at the same per-tensor bit width.

    Returning a dict rather than True lets a mixed build load: MLX applies the
    per-module ``{"group_size", "bits"}`` it returns. Answering plain ``True`` would
    quantize every module at the top-level ``bits`` and silently mis-read the
    experts, which are stored at ``expert_bits``.
    """
    def pred(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        w = getattr(module, "weight", None)
        if w is None:
            return False
        name = path + ".weight"
        if not is_quant_target(name, w.shape[-1], group_size):
            return False
        return {"group_size": group_size, "bits": bits_for(name, bits, expert_bits)}
    return pred


def load(path: str, lazy: bool = False):
    cfg = json.load(open(os.path.join(path, "config.json")))
    args = ModelArgs.from_dict(cfg)
    model = Model(args)

    q = cfg.get("quantization")
    if q:
        nn.quantize(model, group_size=q["group_size"], bits=q["bits"],
                    class_predicate=quant_predicate(q["group_size"], q["bits"],
                                                    q.get("expert_bits")))

    loaded = set()
    for shard in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        w = mx.load(shard)
        model.load_weights(list(w.items()), strict=False)
        if not lazy:
            # materialize this shard now (bounded graph) rather than building one
            # enormous eval over every parameter at the end
            mx.eval(list(w.values()))
        loaded.update(w.keys())
        del w

    expected = {k for k, _ in tree_flatten(model.parameters())}
    missing = expected - loaded
    if missing:
        raise ValueError(f"{len(missing)} params missing from checkpoint, "
                         f"e.g. {sorted(missing)[:3]}")

    model.eval()
    return model, args
