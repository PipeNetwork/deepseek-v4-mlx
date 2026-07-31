"""Load a converted DeepSeek-V4 MLX build."""

from __future__ import annotations

import glob
import json
import os

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .config import ModelArgs
from .convert import is_quant_target
from .model import Model


def quant_predicate(group_size: int):
    """Quantize exactly the modules the converter did, so the loaded module set
    matches the checkpoint rather than being inferred."""
    def pred(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        w = getattr(module, "weight", None)
        if w is None:
            return False
        return is_quant_target(path + ".weight", w.shape[-1], group_size)
    return pred


def load(path: str, lazy: bool = False):
    cfg = json.load(open(os.path.join(path, "config.json")))
    args = ModelArgs.from_dict(cfg)
    model = Model(args)

    q = cfg.get("quantization")
    if q:
        nn.quantize(model, group_size=q["group_size"], bits=q["bits"],
                    class_predicate=quant_predicate(q["group_size"]))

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
