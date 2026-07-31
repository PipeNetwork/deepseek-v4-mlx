"""Prepare + upload one DeepSeek-V4 MLX build to pipenetwork/DeepSeek-V4-Flash-MLX-<name>.

Bundles the `deepseek_v4_mlx` loader into the repo — the `deepseek_v4` architecture
is in no released runtime, so the weights are unusable without it — and writes a
model card carrying the measured perplexity table.

    python scripts/upload_quant.py 4bit /path/DeepSeek-V4-Flash-4bit [--card-only]
"""

import argparse
import glob
import json
import os
import shutil

from huggingface_hub import HfApi, create_repo

REPO_OWNER = "pipenetwork"
BASE = "deepseek-ai/DeepSeek-V4-Flash-0731"
PKG_DIR = os.path.join(os.path.dirname(__file__), "..", "deepseek_v4_mlx")

VARIANTS = ["8bit", "6bit", "mixed-4_8bit", "4bit"]
SIZES = {"8bit": "~303 GB", "6bit": "~233 GB", "mixed-4_8bit": "~165 GB", "4bit": "~162 GB"}
NOTES = {
    "8bit": "highest fidelity",
    "6bit": "+0.6% vs 8-bit for 70 GB less",
    "mixed-4_8bit": "**recommended** — 4-bit experts, 8-bit everything else",
    "4bit": "smallest; +5.2% vs 8-bit",
}
# wikitext-2-raw-v1 test, 199,485 tokens, identical windows for every build.
# Measured by scripts/ppl_large.py; differences established by paired bootstrap.
PPL = {"8bit": 5.9878, "6bit": 6.0260, "mixed-4_8bit": 6.1262, "4bit": 6.3005}
# local build-dir suffix -> published variant name
DIRNAME = {"mixed-4_8bit": "mixed-e4"}


def _dir_size_gb(path):
    return sum(os.path.getsize(os.path.join(dp, f))
               for dp, _, fs in os.walk(path) for f in fs
               if f.endswith(".safetensors")) / 1e9


def measured_sizes(src):
    sizes = dict(SIZES)
    root = os.path.dirname(os.path.abspath(src))
    for v in VARIANTS:
        d = os.path.join(root, f"DeepSeek-V4-Flash-{DIRNAME.get(v, v)}")
        if os.path.isdir(d):
            gb = _dir_size_gb(d)
            if gb > 0:
                sizes[v] = f"~{gb:.0f} GB"
    return sizes


def _precision(name):
    if name.startswith("mixed-"):
        e, o = name[len("mixed-"):].replace("bit", "").split("_")
        return (f"quantized with **{e}-bit routed experts and {o}-bit everything else** "
                f"(affine group quant, group size 64)")
    return f"quantized to **{name.replace('bit', '')}-bit** (affine group quant, group size 64)"


def model_card(name, sizes):
    rows = "\n".join(
        f"| [{v}](https://huggingface.co/{REPO_OWNER}/DeepSeek-V4-Flash-MLX-{v}) | {sizes[v]} | "
        + (f"{PPL[v]:.4f} |" if PPL.get(v) else "— |")
        + f" {NOTES[v]} |"
        for v in VARIANTS
    )
    return f"""---
license: mit
base_model: {BASE}
base_model_relation: quantized
pipeline_tag: text-generation
library_name: mlx
tags:
- mlx
- moe
- deepseek
- deepseek-v4
---

# DeepSeek-V4-Flash-MLX-{name}

MLX (Apple Silicon) conversion of [{BASE}](https://huggingface.co/{BASE}),
{_precision(name)}.

**Code / loader:** [github.com/PipeNetwork/deepseek-v4-mlx](https://github.com/PipeNetwork/deepseek-v4-mlx)

DeepSeek-V4-Flash is a **304B-parameter** sparse-MoE model. Its `deepseek_v4`
architecture is **not** implemented in any released runtime — not `transformers`,
and not `mlx-lm` (which carries `deepseek`, `_v2`, `_v3`, `_v32`). This repo bundles
a from-scratch MLX port under `deepseek_v4_mlx/`, validated against DeepSeek's own
reference implementation.

## Builds

| Variant | Size | wikitext-2 ppl | Notes |
|---|---:|---:|---|
{rows}

Perplexity is teacher-forced over **wikitext-2-raw-v1 test**, 199,485 tokens in 195
windows of 1024 — identical windows for every build. Differences are established by
a **paired** bootstrap over shared windows, which removes window-difficulty variance:
independent intervals overlap almost entirely and settle nothing, while the paired
interval is ~10x tighter. Every gap quoted here is significant at 95%.

### Why `mixed-4_8bit` is the recommended build

The routed experts are **98.1%** of all quantized parameters, and they ship natively
as FP4. Keeping them at 4 bits while raising everything else — attention,
embeddings, shared experts, about 5B parameters — to 8 bits costs **3 GB** and
recovers **56%** of the gap between 4-bit and 8-bit. Per parameter, the non-expert
weights are roughly 50x more quantization-sensitive.

Two variants were built, measured, and **not** published:

* **group-size 32** (matching FP4's native 32-value scale blocks) is 0.5% *worse*
  than group 64 and 18 GB larger. Finer scaling improves raw tensor reconstruction
  but not prediction — the mismatch is that FP4's levels are non-uniform while
  affine's are evenly spaced, which no group size fixes.
* **3-bit experts** collapse the model entirely (perplexity 1.4e7, degenerate token
  loops). 4-bit sits just above a cliff for this checkpoint, not in the middle of a
  gentle curve.

## ⚠️ Loading requires the bundled loader

```bash
pip install mlx mlx-lm transformers
```
```python
from deepseek_v4_mlx.load import load
from deepseek_v4_mlx.generate import greedy_generate, load_tokenizer

model, args = load("/path/to/this/repo")
tok = load_tokenizer()          # DeepSeek-V3's tokenizer — see below
ids = tok("The capital of France is")["input_ids"]
print(tok.decode(greedy_generate(model, args, ids, max_new_tokens=32)))
```

**The base repo ships no tokenizer** — only `encoding/encoding_dsv4.py`, which renders
prompt *strings*. DeepSeek-V3's tokenizer is the correct one: same padded `vocab_size`
129280 over 128815 real tokens, `bos=0`/`eos=1` matching V4's `generation_config.json`,
and every V4 special token present.

## What this port implements

| Mechanism | Notes |
|---|---|
| **Hyper-Connections** | the residual stream carries **4 parallel copies**, mixed by a Sinkhorn-normalized combination matrix |
| **Hash-routed experts** | the first 3 MoE layers pick experts from a `tid2eid[vocab, 6]` table keyed on token id — routing independent of context |
| **Learned KV compression** | gated pooling over spans, alternating ratio 4/128, overlapping windows at ratio 4 |
| **Sparse-attention indexer** | scores compressed spans, keeps the top 512 for attention to read |
| **MLA + grouped output LoRA** | single shared KV vector; `o_groups: 8` block-diagonal output projection |
| **sqrt-softplus routing**, clamped SwiGLU, attention sinks | |

The source checkpoint is **doubly pre-quantized** — FP8 `e4m3` with `e8m0` 128x128
block scales for most matmuls, FP4 `e2m1` packed two-per-byte for routed experts — so
conversion dequantizes both formats before requantizing. Both decode paths are
bit-exact against an independent implementation.

Dropped: the multi-token-prediction head and **DSpark** (speculative decode over
5-token blocks in the last three layers). Both hang off the reference's `forward_spec`
path and are unused for ordinary generation.

`wo_a` is kept unquantized: it is a block-diagonal projection the model reshapes by
group, and a packed quantized weight cannot be reshaped that way. Costs ~2% of build size.

License: MIT (inherits the base model).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=VARIANTS)
    ap.add_argument("src")
    ap.add_argument("--card-only", action="store_true",
                    help="re-render and push README.md only, no weight transfer")
    a = ap.parse_args()

    repo = f"{REPO_OWNER}/DeepSeek-V4-Flash-MLX-{a.name}"
    create_repo(repo, repo_type="model", private=False, exist_ok=True)
    card = model_card(a.name, measured_sizes(a.src))

    if a.card_only:
        HfApi().upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                            repo_id=repo, repo_type="model",
                            commit_message="Refresh model card")
        print(f"CARD REFRESHED {repo}")
        return

    pkg_dst = os.path.join(a.src, "deepseek_v4_mlx")
    os.makedirs(pkg_dst, exist_ok=True)
    for f in glob.glob(os.path.join(PKG_DIR, "*.py")):
        shutil.copy2(f, pkg_dst)
    with open(os.path.join(a.src, "README.md"), "w") as fh:
        fh.write(card)

    HfApi().upload_large_folder(repo_id=repo, folder_path=a.src, repo_type="model")
    print(f"UPLOADED {repo}")


if __name__ == "__main__":
    main()
