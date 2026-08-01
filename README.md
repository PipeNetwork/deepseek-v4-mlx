# DeepSeek-V4 · MLX

Run **[deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)**
— a **304B-parameter** sparse-MoE model — on Apple Silicon with [MLX](https://github.com/ml-explore/mlx).

<p>
<a href="https://huggingface.co/collections/pipenetwork/deepseek-v4-flash-mlx-6a6d407286c3ec95d72627ec"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-ffcc00"></a>
<img alt="MLX" src="https://img.shields.io/badge/MLX-Apple%20Silicon-black">
<img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4--Flash%20304B-7c3aed">
<img alt="Arch" src="https://img.shields.io/badge/arch-HyperConnections%20%2B%20MoE%20%2B%20MLA-blue">
<img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

`model_type: deepseek_v4` is implemented in **no released runtime** — not
`transformers`, and not `mlx-lm` (which carries `deepseek`, `_v2`, `_v3`, `_v32`). This
is a from-scratch port, validated to **1.2e-06** against DeepSeek's own reference
implementation.

```text
> The capital of France is
Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany

> Q: What is 15 times 4?
A: 15 times 4 is 60. The answer is 60.
```
<sub>— greedy decode on an M3 Ultra.</sub>

---

## 📦 Download a build

Seven builds — browse them as a
[**🤗 collection**](https://huggingface.co/collections/pipenetwork/deepseek-v4-flash-mlx-6a6d407286c3ec95d72627ec), or pick from the table.
Perplexity is teacher-forced over **wikitext-2-raw-v1 test**, 199,485 tokens in 195
windows of 1024 — *identical windows for every build*.

| Build | Size | Runs on | ppl | vs 8-bit |
|---|---:|---|---:|---:|
| [**8bit**](https://huggingface.co/pipenetwork/DeepSeek-V4-Flash-MLX-8bit) | 304 GB | 512 GB | 5.9878 | — |
| [**6bit**](https://huggingface.co/pipenetwork/DeepSeek-V4-Flash-MLX-6bit) | 233 GB | 256 GB | 6.0260 | +0.6% |
| [**mixed-4_8bit**](https://huggingface.co/pipenetwork/DeepSeek-V4-Flash-MLX-mixed-4_8bit) ⭐ | 165 GB | 192 GB | 6.1262 | +2.3% |
| [4bit](https://huggingface.co/pipenetwork/DeepSeek-V4-Flash-MLX-4bit) | 162 GB | 192 GB | 6.3005 | +5.2% |
| [**REAP25**](https://huggingface.co/pipenetwork/DeepSeek-V4-Flash-MLX-REAP25) | 129 GB | 192 GB | 6.4025 | +6.9% |
| [REAP37](https://huggingface.co/pipenetwork/DeepSeek-V4-Flash-MLX-REAP37) | 111 GB | 128 GB | 6.9634 | +16.3% |
| [REAP50](https://huggingface.co/pipenetwork/DeepSeek-V4-Flash-MLX-REAP50) | 93 GB | 128 GB | 7.7520 | +29.5% |

**⭐ Take `mixed-4_8bit`.** It keeps the routed experts at 4 bits and everything else at
8, which costs **3 GB over plain 4-bit** and recovers **56%** of the gap to 8-bit.
**`REAP25`** is the pick if you need to go smaller — its perplexity is *statistically
indistinguishable* from plain 4-bit (paired ratio 1.016, CI [0.998, 1.038]) at 33 GB less.

---

## 🧬 What makes V4 architecturally unusual

Six mechanisms with no equivalent in V3.2, each of which had to be written from scratch.

### Hyper-Connections — the residual stream is not one tensor

`hc_mult: 4`, `hc_sinkhorn_iters: 20`

A normal block reads one hidden state and adds one back. A V4 block carries **four
parallel copies**. Each sub-layer:

```
residual = x                          # [b, s, 4, d]
x, post, comb = hc_pre(x)             # reduce 4 -> 1 with learned per-copy weights
x = attn(norm(x))                     # sub-layer runs on the single reduced state
x = hc_post(x, residual, post, comb)  # expand 1 -> 4, mixing the previous four
```

All three weight sets — reduce, expand, combine — come from **one** projection of the
flattened `[b, s, 4*d]` state, split three ways. The combination matrix is then pushed
through **20 Sinkhorn iterations** (alternating row/column normalization) until it is
near doubly-stochastic, which is what stops the four streams collapsing into copies of
each other. Every tensor shape downstream inherits the extra axis; the mixing projection
is `[24, 16384]` per sub-layer, where `24 = (2 + 4) × 4`.

### Hash-routed experts — the first three layers don't score anything

`num_hash_layers: 3`

Standard MoE scores every expert against the hidden state and takes the top-k. V4 does
that from layer 3 onward. For layers 0–2 it instead reads the experts out of a fixed
`tid2eid[129280, 6]` **int table indexed by token id**. Routing there is completely
context-independent: the same token always takes the same six experts.

This has a sharp consequence for pruning — see [REAP](#-reap-pruned-builds) below.

### Learned KV compression — alternating, and *learned*

`compress_ratios: [0, 0, 4, 128, 4, 128, ...]`, `compress_rope_theta: 160000`

Attention layers alternate between compressing 4 tokens into one cache entry and
compressing 128. The compression is **learned**: a projection scores each position, the
scores are softmaxed *across the span*, and the KV vectors are summed under those
weights. A per-slot positional embedding (`ape`) tells the gate where in the span a token
sat.

Ratio-4 layers **overlap** — each pooled entry sees the current span *plus the preceding
one*, so information isn't lost at span boundaries. That is what the doubled `wkv`/`wgate`
output width encodes: the first `head_dim` channels carry the previous span's
contribution, the second `head_dim` the current one.

Compressed entries get their own RoPE base (160000 vs the standard 10000) because they
represent *spans* rather than positions. Layers with no compression run pure
sliding-window attention over 128 tokens and disable YaRN entirely.

### A second attention decides what the first may read

`index_n_heads: 64`, `index_head_dim: 128`, `index_topk: 512`

Alongside the sliding window, each ratio-4 layer runs an **indexer**: its own 64-head
attention with its own compressor. It scores every compressed span, keeps the top 512,
and hands those positions to the real attention — which then reads its local window
**plus exactly those**.

The indexer is quantization-aware by construction: it applies a **Hadamard rotation** to
spread information across channels, then simulates FP4 on its queries and keys before
scoring.

### MLA with a grouped output LoRA — and the rope run backwards

`head_dim: 512`, `num_key_value_heads: 1`, `o_groups: 8`, `o_lora_rank: 1024`

V3 factored the *query* projection through a low-rank bottleneck. V4 does the same on the
**output** projection, and splits it into 8 groups that each get their own rank-1024
factor — a block-diagonal matmul where input group *g* touches only block *g*.

Two details that are easy to implement wrongly and produce plausible-but-wrong text
rather than an error:

- **Attention applies the *inverse* rotary embedding to its output** before that
  projection. Positional rotation is undone on the way out, not just applied on the way in.
- **The learned per-head attention sink enters the softmax *denominator only*.** It
  carries no value vector, so a head whose real logits are all weak attends to
  essentially *nothing*, rather than being forced to spread weight over whatever is in
  range.

Also note MLA caches **one** 512-dim vector per position that serves as both key *and*
value — "gather the KV" is a single gather, not two.

### Smaller, but still load-bearing

- **`sqrt(softplus(x))` routing** instead of softmax or sigmoid.
- **The router's selection bias does not reach the routing weights.** Scores are captured
  *before* the bias is added; the bias only reorders the top-k. Applying it to both is
  invisible on a smoke test.
- **Clamped SwiGLU** (`swiglu_limit: 10.0`), asymmetric: the up projection is bounded on
  both sides, the gate only from above.

### The weights ship in two quantization formats at once

There is **no bf16 release** — the published checkpoint is 167 GB for 304B parameters
(~4.4 bits/weight) because it is quantized twice over, differently:

| Applies to | Weight format | Scale | Block |
|---|---|---|---:|
| attention, shared experts, embeddings | FP8 `e4m3` as `uint8 [out, in]` | `e8m0` | 128 × 128 |
| **routed experts** | FP4 `e2m1`, **two per byte**, as `int8 [out, in//2]` | `e8m0` | 32 |

Scales are exponent-only — byte `b` means `2^(b−127)` — so every scale is an exact power
of two and applying it is lossless. `mx.from_fp8` decodes e4m3 natively; FP4 needs manual
nibble unpacking, where the **low** nibble is the *even* input index. Both decode paths
here are **bit-exact** against an independent from-first-principles implementation.

### What this port omits

`mtp.*` — both the **multi-token-prediction head** and **DSpark** (speculative decode over
5-token blocks in the last three layers, with a Markov head over token IDs and a
confidence head deciding how much of each block to keep). Both hang off the reference's
separate `forward_spec` path and are unused for ordinary generation. 4,705 tensors dropped.

---

## 🚀 Quick start

```bash
pip install mlx mlx-lm transformers
hf download pipenetwork/DeepSeek-V4-Flash-MLX-mixed-4_8bit --local-dir dsv4-mixed
```

```python
from deepseek_v4_mlx.load import load
from deepseek_v4_mlx.generate import greedy_generate, load_tokenizer

model, args = load("dsv4-mixed")
tok = load_tokenizer()                     # DeepSeek-V3's tokenizer — see below
ids = tok("The capital of France is")["input_ids"]
print(tok.decode(greedy_generate(model, args, ids, max_new_tokens=64)))
```

Each published repo bundles `deepseek_v4_mlx/`, so the weights are usable without cloning
this repo. For builds near your memory ceiling, raise the wired limit once per boot:

```bash
sudo sysctl iogpu.wired_limit_mb=400000   # adjust to your RAM
```

### Serve it (OpenAI-compatible)

```bash
python scripts/serve.py /path/DeepSeek-V4-Flash-8bit --port 8080 --warmup
```

Serves `/v1/chat/completions`, `/v1/models` and `/health`, so any OpenAI-shaped client
works. For [`hi`](https://github.com/PipeNetwork/hi):

```toml
[profiles.dsv4]
provider = "ollama"                    # OpenAI wire format, no API key
model    = "deepseek-v4-flash"
base_url = "http://127.0.0.1:8080/v1"
```

Thinking mode comes from the request — an explicit `thinking_mode`, or OpenAI's
`reasoning_effort` (`low|medium|high` → V4's `low|high|max`), or a model id ending
`-thinking`. Reasoning is returned in a separate `reasoning_content` field and streamed
as its own delta, so a client can render it apart from the answer.

`--warmup` pages the weights in at startup; without it the first request pays that cost
(80s vs 10s on a 304 GB build). Requests are serialised — one generation cache, hundreds
of GB of weights.

### Chat, thinking modes and tool calls

V4 is a *reasoning* model. Raw completion works but bypasses the chat protocol, which
lives in DeepSeek's `encoding_dsv4.py` — vendored into the package so builds are
self-contained.

```python
from deepseek_v4_mlx.chat import chat

out = chat(model, args, tok, [{"role": "user", "content": "Is 91 prime?"}],
           thinking_mode="thinking", reasoning_effort="low", max_new_tokens=256)
print(out["reasoning_content"])   # "... Check 7: 7 * 13 = 91. Yes, divisible by 7 ..."
print(out["content"])             # "No, 91 is not prime. It is composite because 7 x 13 = 91."
```

`thinking_mode="chat"` ends the prompt `<｜Assistant｜></think>` and answers directly;
`"thinking"` ends it `<｜Assistant｜><think>` so the model reasons first.
`reasoning_effort` (`low`/`high`/`max`) applies only to thinking mode. The result splits
`reasoning_content` from `content` and carries `tool_calls` in OpenAI format — and stays
split even when generation is truncated.

### Tokenizer

Every published build **bundles the official tokenizer**, so nothing is fetched at runtime —
`load_tokenizer("<model dir>")` reads it from the build.

Worth knowing if you work from an older local copy: the upstream repo **did not ship a
tokenizer at first** — only `encoding/encoding_dsv4.py`, which renders prompt *strings* and
imports no tokenizer at all. DeepSeek has since published `tokenizer.json`. In the interim
this port used **DeepSeek-V3's**, which is exactly equivalent for text: verified to produce
**identical ids** on English, code, Chinese, French and emoji, and identical special-token
ids (`bos=0`, `eos=1`, `<｜User｜>` 128803, `<｜Assistant｜>` 128804). V4's own file simply
also declares the 465 padding slots (129,280 entries vs V3's 128,815 real tokens).
`load_tokenizer()` falls back to the V3 repo when a build has no bundled tokenizer.

---

## ✅ Validation

Every component is checked against **DeepSeek's own `inference/model.py`, executed
directly** — only the TileLang GPU kernels are substituted, by transcriptions written from
their published descriptions.

| Component | Result |
|---|---|
| FP8 + FP4 → bf16 dequant | **bit-exact (0.0)** vs independent byte decode |
| Hyper-Connections + Sinkhorn | 9.5e-07 |
| RMSNorm / YaRN rope / Hadamard / SwiGLU | ~1e-07 |
| MoE — hash + scored routing | ~3e-07 |
| Compressor (4 variants) | ~5e-07 |
| Indexer | 100% span-set + visibility agreement |
| Sparse attention (gather + sink) | ~2e-07 |
| MLA attention, all 3 layer types | ~2e-06 |
| **Full model, end to end** | **1.2e-06, logit correlation 1.0000** |
| **Decode cache vs full recompute** | **~5e-07, argmax 100%** |
| Converter parameter coverage | exact — 1328 / 1328 |

```bash
for t in hyper_connections dequant layers moe compressor indexer \
         sparse_attn attention model cache; do python tests/test_$t.py; done
```

The decode-cache test is a self-consistency property needing no reference: logits from
prefilling *n* tokens then decoding *k* must equal prefilling *n+k* outright. It exercises
the circular window buffer, the compressor's rolling span state, the overlap shift, and
the indexer's private state all at once.

---

## 📊 Findings

### Mixed precision beats uniform, by a lot

Routed experts are **98.1%** of all quantized parameters. Everything else — attention,
embeddings, shared experts — is ~5B parameters. Raising *only that 2%* from 4-bit to 8-bit
costs **3 GB** and recovers **56%** of the 4-bit→8-bit quality gap. Per parameter, the
non-expert weights are roughly **50× more quantization-sensitive**.

### Two variants built, measured, and rejected

- **group_size 32** — matching FP4's native 32-value scale blocks — is **0.5% worse** than
  group 64 and 18 GB larger. Finer scaling *does* improve raw tensor reconstruction (8.5%
  vs 9.7% error) but not prediction. The mismatch is that FP4's 16 levels are
  **non-uniform** (0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6) while affine's are evenly spaced —
  equal level *count*, different level *placement*, which no group size fixes.
- **3-bit experts collapse the model entirely** — perplexity 1.4e7, degenerate token loops
  (`"iscodelinebreakcodelineFrance..."`). Verified not a bug: MLX 3-bit quantization is
  fine, `QuantizedSwitchLinear` is fine, stored weights match the source at exactly 3-bit's
  round-trip error, and the loaded module config is correct. **4-bit sits just above a
  cliff for this checkpoint**, not in the middle of a gentle curve.

### 🧬 REAP-pruned builds

[REAP (Cerebras, arXiv:2510.13999)](https://arxiv.org/abs/2510.13999) drops the
lowest-**saliency** routed experts, where saliency is the mean of
`router_weight × ‖expert_output‖₂` over the tokens routed to that expert — its actual
contribution, not how often it fires. The router renormalizes over survivors.

**Only 40 of the 43 layers can be pruned.** The three hash-routed layers index a fixed
`tid2eid` table with no router to renormalize, so dropping an expert there would leave
table entries pointing at nothing. They keep all 256 — meaning a pruned checkpoint carries
**two** expert counts, resolved per layer by `ModelArgs.n_experts_for`.

| Build | Experts kept | Saliency retained | ppl | vs unpruned |
|---|---:|---:|---:|---:|
| `mixed-4_8bit` | 256 | 100% | 6.1262 | — |
| `REAP25` | 192 | 96.2% | 6.4025 | +4.5% |
| `REAP37` | 161 | 91.5% | 6.9634 | +13.7% |
| `REAP50` | 128 | 83.9% | 7.7520 | +26.5% |

**Saliency retention predicts damage poorly.** 96.2% retained still costs 4.5%, and the
last 12 points of retention cost 22 points of perplexity. Treat the curve as a screen for
whether pruning is viable at all, then measure.

### How these numbers were established

Differences are settled by a **paired bootstrap over shared eval windows**, not by
independent confidence intervals. Every build scores the same 195 windows, so most of each
independent interval's width is *window difficulty* — independent CIs for 4- and 6-bit
overlap almost entirely and settle nothing. Pairing removes that shared variance and
tightens the interval from **±5.4% to ±0.4%**.

This matters: a first attempt using 6 hand-written passages (**275 tokens**) reported
4-bit *beating* 8-bit by 6.4% — the wrong ordering, driven by one passage swinging 1.5×.

---

## 🔄 Converting and evaluating yourself

```bash
# convert (dequantizes FP8 + FP4, then requantizes; ~65-90s per build)
python scripts/convert_cli.py --src /path/DeepSeek-V4-Flash-0731-src \
    --dst out-mixed --bits 8 --expert-bits 4

# evaluate: build the corpus once, score every build on identical windows
python scripts/ppl_corpus.py  ppl_corpus.npy 200000
python scripts/ppl_large.py   out-mixed ppl_corpus.npy 1024
python scripts/ppl_compare.py                      # paired bootstrap across builds

# REAP: calibrate (disjoint from the eval set, verified), profile, prune
python scripts/calib_corpus.py calib_corpus.npy 150000
python scripts/profile_experts.py out-mixed calib_corpus.npy expert_usage.npz
python scripts/prune_build.py    out-mixed expert_usage.npz 25,37,50
```

Conversion streams one source shard at a time — the layout cooperates, since no shard
spans more than one layer, so a layer's 256 experts are always resident together and can
be stacked without buffering the model.

**`wo_a` is deliberately left unquantized.** It is the block-diagonal output projection,
which attention implements by reshaping the weight to `[n_groups, o_lora_rank, -1]`; after
`nn.quantize` a Linear's `.weight` is the *packed uint32* tensor, so that reshape would
carve up packed bytes rather than logical weights. Costs ~2% of build size.

---

## Reference implementation

DeepSeek's own `inference/` code is vendored under [`reference/`](reference/) — MIT, © DeepSeek,
unmodified. It is the specification this port is validated against, and pinning it in-tree
keeps parity results reproducible against a known revision. See
[`reference/README.md`](reference/README.md) for provenance and a re-fetch snippet.

License: MIT (inherits the base model).
