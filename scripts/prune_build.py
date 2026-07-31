"""REAP-prune an already-converted MLX build, streaming, at several ratios at once.

Pruning the quantized build is equivalent to pruning bf16 and requantizing: expert
subsetting runs along the expert axis (0) while affine quant groups run along the
input dim, so the two are independent. That makes this one fast pass instead of a
full reconvert per ratio.

**Only the scored layers are pruned.** Hash layers index a fixed ``tid2eid`` table
and keep all 256 experts, so a pruned build carries two expert counts — recorded as
``reap.kept_experts`` and applied per layer by ``ModelArgs.n_experts_for``.

    python scripts/prune_build.py <SRC_BUILD> <usage.npz> <ratio,ratio,...>
"""

import json
import os
import re
import shutil
import sys

import numpy as np
import mlx.core as mx

SRC = sys.argv[1]
USAGE = sys.argv[2]
RATIOS = [int(r) for r in (sys.argv[3] if len(sys.argv) > 3 else "25,37").split(",")]

_LAYER_RE = re.compile(r"^layers\.(\d+)\.")
_SHARD_CAP = 5_000_000_000


def keep_indices(usage, ratio):
    """Top-K experts by REAP saliency, per scored layer."""
    counts = usage["counts"].astype(np.float64)
    sal = usage["saliency"].astype(np.float64)
    NE = int(usage["n_experts"])
    K = int(round(NE * (1 - ratio / 100)))
    S = sal / np.maximum(counts, 1.0)
    S = np.where(counts == 0, -1.0, S)          # never-used experts prune first
    order = np.argsort(-S, axis=1)
    keep = np.sort(order[:, :K], axis=1)        # sorted so expert order stays stable
    retained = np.take_along_axis(sal, keep, axis=1).sum(1) / np.maximum(sal.sum(1), 1e-9)
    return keep, K, retained


def subset(name, arr, keep_row, layer_ids_map):
    """Subset one tensor to the kept experts, if it belongs to a pruned layer."""
    m = _LAYER_RE.match(name)
    if m is None:
        return arr
    layer = int(m.group(1))
    slot = layer_ids_map.get(layer)
    if slot is None:                             # hash layer, or not an expert tensor
        return arr
    idx = mx.array(keep_row[slot])

    leaf = name.rsplit(".", 1)[-1]
    if ".ffn.experts." in name and ".shared_experts." not in name:
        if leaf in ("weight", "scales", "biases"):
            return arr[idx]                      # [E, ...] -> [K, ...]
    if name.endswith("ffn.gate.weight"):
        return arr[idx]                          # router rows: routed experts only
    if name.endswith("ffn.gate.bias"):
        return arr[idx]
    return arr


def main():
    usage = np.load(USAGE)
    layer_ids = usage["layer_ids"].tolist()
    layer_ids_map = {li: slot for slot, li in enumerate(layer_ids)}
    NE = int(usage["n_experts"])

    outputs = {}
    for r in RATIOS:
        keep, K, retained = keep_indices(usage, r)
        dst = f"{SRC.rstrip('/')}-REAP{r}".replace("DeepSeek-V4-Flash-", "DeepSeek-V4-Flash-")
        outputs[r] = dict(keep=keep, K=K, dst=dst,
                          idx={}, buf={}, bytes=0, sid=0)
        print(f"[prune] REAP{r}: keep {K}/{NE} in {len(layer_ids)} scored layers "
              f"(hash layers keep {NE}) | saliency retained "
              f"mean {100*retained.mean():.1f}% worst {100*retained.min():.1f}%", flush=True)
        os.makedirs(dst, exist_ok=True)

    def flush(st):
        if not st["buf"]:
            return
        st["sid"] += 1
        fn = f"model-{st['sid']:05d}.safetensors"
        mx.save_safetensors(os.path.join(st["dst"], fn), st["buf"], metadata={"format": "mlx"})
        for k in st["buf"]:
            st["idx"][k] = fn
        st["buf"] = {}
        st["bytes"] = 0

    index = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    for shard in shards:
        tensors = mx.load(os.path.join(SRC, shard))
        for name, arr in tensors.items():
            for r, st in outputs.items():
                out = subset(name, arr, st["keep"], layer_ids_map)
                mx.eval(out)
                st["buf"][name] = out
                st["bytes"] += out.nbytes
                if st["bytes"] >= _SHARD_CAP:
                    flush(st)
        del tensors
        print(f"[prune] {shard}", flush=True)

    src_cfg = json.load(open(os.path.join(SRC, "config.json")))
    for r, st in outputs.items():
        flush(st)
        n = st["sid"]
        remap = {}
        for i in range(1, n + 1):
            old, new = f"model-{i:05d}.safetensors", f"model-{i:05d}-of-{n:05d}.safetensors"
            os.rename(os.path.join(st["dst"], old), os.path.join(st["dst"], new))
            remap[old] = new
        wm = {k: remap[v] for k, v in st["idx"].items()}
        total = sum(os.path.getsize(os.path.join(st["dst"], f)) for f in set(wm.values()))
        json.dump({"metadata": {"total_size": total}, "weight_map": wm},
                  open(os.path.join(st["dst"], "model.safetensors.index.json"), "w"), indent=2)

        cfg = dict(src_cfg)
        cfg["reap"] = {"kept_experts": st["K"], "ratio_pct": r,
                       "hash_layers_keep": NE, "scored_layers": len(layer_ids)}
        json.dump(cfg, open(os.path.join(st["dst"], "config.json"), "w"), indent=2)

        for f in os.listdir(SRC):
            if f.endswith((".json", ".jinja", ".txt")) and f not in (
                    "config.json", "model.safetensors.index.json"):
                shutil.copy2(os.path.join(SRC, f), os.path.join(st["dst"], f))
        print(f"[prune] wrote {st['dst']} ({n} shards, {total/1e9:.0f} GB)", flush=True)

    print("[prune] ALL DONE")


if __name__ == "__main__":
    main()
