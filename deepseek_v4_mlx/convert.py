"""Streaming DeepSeek-V4 checkpoint -> MLX, with optional affine quantization.

The published weights are FP8/FP4 (see :mod:`.dequant`), so conversion is
dequantize-then-requantize rather than a straight cast. It runs one source shard
at a time and the layout cooperates: no shard spans more than one layer, so a
layer's 256 experts are always resident together and can be stacked without
buffering the model.

Three transforms are applied:

* **dequantize** — every ``(weight, scale)`` pair to bf16; FP4 for routed experts,
  FP8 for everything else;
* **stack experts** — the checkpoint stores ``ffn.experts.{0..255}.w{1,2,3}``
  separately; MLX's ``SwitchGLU`` wants one ``[n_experts, out, in]`` tensor per
  projection (``w1 -> gate_proj``, ``w3 -> up_proj``, ``w2 -> down_proj``);
* **drop the side-paths** — ``mtp.*`` covers both the multi-token-prediction head
  and DSpark, neither of which is used for ordinary generation.

``bits=None`` writes bf16; ``bits in {2,3,4,5,6,8}`` affine-quantizes the matmul
weights, leaving norms, the router, ``tid2eid``, the compressor projections and the
Hyper-Connection parameters in their original precision.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil

import mlx.core as mx

from .dequant import dequant_pair, is_fp4_expert

_EXPERT_RE = re.compile(r"^(layers\.\d+\.ffn)\.experts\.(\d+)\.(w[123])$")
_PROJ = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}

_SHARD_CAP_BYTES = 5_000_000_000

# Leaves that get affine-quantized; everything else keeps its source precision.
#
# `wo_a` is deliberately excluded. It is a *block-diagonal* projection — input
# group g multiplies only block g of the weight — which attention implements by
# reshaping the weight to [n_groups, o_lora_rank, -1]. After nn.quantize a
# Linear's `.weight` is the packed uint32 tensor, so that reshape would carve up
# packed bytes rather than logical weights. Keeping it unquantized costs ~1.4B
# parameters (about 2% of a 4-bit build) and keeps the reshape meaningful. Moving
# it to a SwitchLinear would recover that, at the cost of a layout change.
_QUANT_LEAVES = {"wq_a", "wq_b", "wkv", "wo_b", "w1", "w2", "w3",
                 "gate_proj", "up_proj", "down_proj", "embed", "head"}


def should_drop(name: str) -> bool:
    """MTP and DSpark live under `mtp.` and are inference-irrelevant here."""
    return name.startswith("mtp.")


def is_routed_expert(out_name: str) -> bool:
    """The stacked routed-expert matmuls — 98% of all quantized parameters.

    They ship natively as FP4 (16 levels), which 4-bit affine reproduces almost
    exactly, so precision spent above 4 bits here buys little while costing nearly
    the whole build size. Everything else is ~5B parameters and effectively free to
    keep at high precision.
    """
    return ".ffn.experts." in out_name and ".shared_experts." not in out_name


def is_quant_target(out_name: str, in_dim: int, group_size: int) -> bool:
    if not out_name.endswith(".weight"):
        return False
    leaf = out_name[: -len(".weight")].rsplit(".", 1)[-1]
    if leaf not in _QUANT_LEAVES:
        return False
    # the router gate and tid2eid share the `gate` prefix but are not in _QUANT_LEAVES
    return in_dim % group_size == 0


def bits_for(out_name: str, bits: int, expert_bits: int | None) -> int:
    """Per-tensor bit width. ``expert_bits`` splits routed experts from the rest."""
    if expert_bits is not None and is_routed_expert(out_name):
        return expert_bits
    return bits


def _collect(tensors: dict) -> dict:
    """Dequantize pairs, stack experts, drop side-paths. Returns MLX-named bf16."""
    out: dict[str, mx.array] = {}
    experts: dict[str, dict[int, mx.array]] = {}

    names = [n for n in tensors if not should_drop(n)]
    for name in names:
        if name.endswith(".scale"):
            continue                                   # consumed with its weight
        arr = tensors[name]
        base = name[: -len(".weight")] if name.endswith(".weight") else name
        scale_name = base + ".scale"
        if scale_name in tensors:
            arr = dequant_pair(base, arr, tensors[scale_name], mx.bfloat16)

        m = _EXPERT_RE.match(base)
        if m:
            prefix, idx, w = m.group(1), int(m.group(2)), m.group(3)
            key = f"{prefix}.experts.{_PROJ[w]}.weight"
            experts.setdefault(key, {})[idx] = arr
            continue

        if base.endswith("tid2eid"):
            out[base] = arr.astype(mx.int32)           # stored int64, only needs int32
            continue

        out[name if name.endswith(".weight") else base] = arr

    for key, byidx in experts.items():
        stacked = mx.stack([byidx[i] for i in sorted(byidx)], axis=0)
        out[key] = stacked
    return out


def convert(src: str, dst: str, bits: int | None = None, group_size: int = 64,
            out_dtype=mx.bfloat16, verbose: bool = True,
            expert_bits: int | None = None) -> str:
    os.makedirs(dst, exist_ok=True)
    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    weight_map = index["weight_map"]

    shard_to_names: dict[str, list[str]] = {}
    for n, s in weight_map.items():
        shard_to_names.setdefault(s, []).append(n)

    out_index: dict[str, str] = {}
    buf: dict[str, mx.array] = {}
    nbytes = 0
    shard_id = 0
    dropped = 0

    def flush():
        nonlocal buf, nbytes, shard_id
        if not buf:
            return
        shard_id += 1
        fname = f"model-{shard_id:05d}.safetensors"
        mx.save_safetensors(os.path.join(dst, fname), buf, metadata={"format": "mlx"})
        for k in buf:
            out_index[k] = fname
        buf = {}
        nbytes = 0

    for shard in sorted(shard_to_names):
        tensors = mx.load(os.path.join(src, shard))
        dropped += sum(1 for n in tensors if should_drop(n))
        converted = _collect(tensors)
        for out_name, arr in converted.items():
            if bits is not None and is_quant_target(out_name, arr.shape[-1], group_size):
                b = bits_for(out_name, bits, expert_bits)
                qw, sc, bi = mx.quantize(arr, group_size=group_size, bits=b)
                base = out_name[: -len(".weight")]
                items = ((out_name, qw), (base + ".scales", sc), (base + ".biases", bi))
            else:
                keep_fp32 = arr.dtype == mx.float32 or arr.dtype == mx.int32
                items = ((out_name, arr if keep_fp32 else arr.astype(out_dtype)),)
            for k, v in items:
                mx.eval(v)
                buf[k] = v
                nbytes += v.nbytes
            if nbytes >= _SHARD_CAP_BYTES:
                flush()
        del tensors, converted
        if verbose:
            print(f"[convert] {shard} -> {shard_id} shards written", flush=True)
    flush()

    _finalize(dst, out_index, shard_id)
    _write_config(src, dst, bits, group_size, expert_bits)
    _copy_aux(src, dst)
    if verbose:
        print(f"[convert] dropped {dropped} mtp/dspark tensors")
    return dst


def _finalize(dst, out_index, n):
    remap = {}
    for i in range(1, n + 1):
        old, new = f"model-{i:05d}.safetensors", f"model-{i:05d}-of-{n:05d}.safetensors"
        if os.path.exists(os.path.join(dst, old)):
            os.rename(os.path.join(dst, old), os.path.join(dst, new))
        remap[old] = new
    wm = {k: remap[v] for k, v in out_index.items()}
    total = sum(os.path.getsize(os.path.join(dst, f)) for f in set(wm.values()))
    json.dump({"metadata": {"total_size": total}, "weight_map": wm},
              open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)


def _write_config(src, dst, bits, group_size, expert_bits=None):
    cfg = json.load(open(os.path.join(src, "config.json")))
    # the source quantization_config describes FP8/FP4 weights that no longer exist
    cfg.pop("quantization_config", None)
    cfg.pop("expert_dtype", None)
    if bits is not None:
        q = {"group_size": group_size, "bits": bits}
        if expert_bits is not None:
            q["expert_bits"] = expert_bits
        cfg["quantization"] = q
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)


def _copy_aux(src, dst):
    for pat in ("tokenizer*", "*.json", "*.jinja", "*.txt", "encoding"):
        for p in glob.glob(os.path.join(src, pat)):
            base = os.path.basename(p)
            if base in ("config.json", "model.safetensors.index.json"):
                continue
            target = os.path.join(dst, base)
            if os.path.isdir(p):
                shutil.copytree(p, target, dirs_exist_ok=True)
            else:
                shutil.copy2(p, target)
