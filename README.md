# DeepSeek-V4 · MLX

MLX (Apple Silicon) port of **[deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)**
— a 304B-total sparse-MoE model whose `deepseek_v4` architecture is in **no** current
runtime: not `mlx-lm` (which has `deepseek`, `_v2`, `_v3`, `_v32`), not `transformers`.

## What is new in V4

Beyond DeepSeek-V3.2, V4 adds several mechanisms that need implementing from scratch:

| Mechanism | Config | Notes |
|---|---|---|
| **Hyper-Connections** | `hc_mult: 4`, `hc_sinkhorn_iters: 20` | the residual stream carries **4 parallel copies**; each sub-layer reduces 4→1 and expands 1→4, mixed by a Sinkhorn-normalized combination matrix |
| **Hash-routed experts** | `num_hash_layers: 3` | the first 3 MoE layers pick experts from a `tid2eid[vocab, 6]` lookup on the **token id**, not from scores |
| **KV compression** | `compress_ratios` (4/128 alternating) | learned gated pooling over consecutive tokens, with overlapping windows at ratio 4 |
| **Sparse-attention indexer** | `index_topk: 512` | scores compressed KV to select which positions attention may read |
| **Grouped output LoRA** | `o_groups: 8`, `o_lora_rank: 1024` | V3 had a q-LoRA only |
| **sqrtsoftplus routing** | `scoring_func` | `sqrt(softplus(x))` instead of softmax/sigmoid |
| **Clamped SwiGLU** | `swiglu_limit: 10.0` | |

The checkpoint is also **doubly pre-quantized**: FP8 `e4m3` with `e8m0` 128×128 block
scales for most matmuls, and FP4 `e2m1` packed two-per-byte for the routed experts.

## Status

| Component | State |
|---|---|
| FP8 + FP4 → bf16 dequant | ✅ **bit-exact** vs independent decode |
| Hyper-Connections + Sinkhorn | ✅ parity 1.2e-07 |
| Config plumbing | ✅ |
| RMSNorm / YaRN rope / Hadamard / SwiGLU | ✅ parity ~1e-07 vs reference torch |
| MoE — hash + scored routing | ✅ parity ~3e-07 vs reference torch |
| QAT activation fake-quant | ✅ |
| Compressor (learned KV pooling) | ✅ parity ~5e-07, all 4 variants |
| Indexer (sparse selection) | ✅ 100% span-set + visibility agreement |
| Sparse attention (gather + sink) | ✅ parity ~2e-07 |
| MLA attention, prefill | ✅ parity ~2e-06, all 3 layer flavours |
| Block / model assembly | ✅ |
| **Full model, end to end** | ✅ **parity 1.2e-06, logit correlation 1.0000** |
| Streaming converter (FP8/FP4 → MLX) | ✅ exact 1328/1328 parameter coverage |
| **Real weights, 4-bit** | ✅ **runs — 151 GB, coherent output** |
| Incremental decode cache | ✅ decode == prefill to ~5e-07 |
| **Generation** | ✅ **8.9 tok/s on the 304B 4-bit build** |
| Quant sweep + upload | 🔜 |

### Real-weight check (4-bit, 151 GB)

```
'The capital of France is'        -> ' Paris' (24.3)
'The capital of Japan is'         -> ' Tokyo' (23.4)
'The chemical symbol for gold is' -> ' Au'    (23.2)
'def fibonacci(n):'               -> ' if'    (22.2)
```

```text
> The capital of France is
Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany

> Q: What is 15 times 4?
A: 15 times 4 is 60. The answer is 60.
```
<sub>— greedy decode, 4-bit build, ~8.9 tok/s on an M3 Ultra.</sub>

**Tokenizer.** The repo ships no tokenizer — only `encoding/encoding_dsv4.py`, which
renders prompt *strings*. DeepSeek-V3's tokenizer is the right one: same padded
`vocab_size` 129280 over 128815 real tokens, `bos=0`/`eos=1` matching V4's
`generation_config.json`, and every V4 special token present. Confirmed empirically —
misaligned ids could not produce the answers above.

All parity figures are against DeepSeek's own `inference/model.py`, executed
directly — only the TileLang kernels are substituted, by transcriptions written
from their published descriptions.

DSpark (speculative decode, layers 40–42) and the MTP head are side-paths off
`forward_spec` and are not required for standard generation; they are out of scope
for the first working build.

## Tests

```bash
python tests/test_hyper_connections.py   # vs NumPy transcription of the TileLang kernel
python tests/test_dequant.py             # vs from-first-principles byte decode
```

Reference implementation (`inference/model.py`, `kernel.py`, `convert.py`) is vendored
under `reference/` — it is the spec these ports are validated against.
