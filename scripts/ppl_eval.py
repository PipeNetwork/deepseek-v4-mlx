"""Teacher-forcing perplexity for one DeepSeek-V4 MLX build.

Every build sees the same fixed held-out passages, so absolute perplexity matters
less than that the numbers are directly comparable across bit widths. Results are
appended to a shared JSON so a sweep lands in one table.

    python scripts/ppl_eval.py <MODEL_DIR> [OUT_JSON]
"""

import json
import os
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deepseek_v4_mlx.load import load
from deepseek_v4_mlx.generate import load_tokenizer

MODEL = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "/Users/david/llm/dsv4-out/ppl_results.json"

try:
    mx.set_wired_limit(int(400e9))
except Exception as e:
    print("[warn]", e, flush=True)

PASSAGES = [
    "The lighthouse keeper had not spoken to another human being in forty-one days. "
    "Each morning he climbed the spiral stair, wound the great lamp, and recorded the "
    "weather in a leather book whose pages had begun to smell of salt and kerosene.",
    "In distributed systems, a consensus protocol must guarantee that all non-faulty "
    "nodes agree on a single value even when some nodes fail or messages are delayed. "
    "Paxos achieves this through a two-phase prepare-and-accept exchange among proposers, "
    "acceptors, and learners.",
    "def merge_sort(a):\n    if len(a) <= 1:\n        return a\n    mid = len(a) // 2\n"
    "    left, right = merge_sort(a[:mid]), merge_sort(a[mid:])\n    return merge(left, right)",
    "A train leaves the station travelling at 60 km/h. A second train leaves an hour "
    "later at 90 km/h on the same track. Setting 60(t+1) = 90t gives 30t = 60, so t = 2 "
    "hours after the second train departs.",
    "La mémoire est le gardien de toutes choses. Sans elle, la raison ne pourrait "
    "accomplir son office, ni les arts fleurir, ni les cités demeurer debout.",
    "量子力学描述了微观粒子的行为，其中最著名的是不确定性原理，它指出粒子的位置和动量不能同时被精确测量。",
]


def main():
    name = os.path.basename(MODEL.rstrip("/"))
    print(f"[ppl] loading {name}", flush=True)
    t0 = time.time()
    model, args = load(MODEL, lazy=True)
    print(f"[ppl] loaded in {time.time()-t0:.0f}s", flush=True)
    tok = load_tokenizer()

    tot_nll, tot_tok, per_passage = 0.0, 0, []
    for p in PASSAGES:
        ids = tok(p)["input_ids"][:400]
        if len(ids) < 8:
            continue
        lg = model(mx.array([ids]))[0].astype(mx.float32)
        lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        nll = -lg[mx.arange(len(ids) - 1), mx.array(ids[1:])]
        s = float(nll.sum().item())
        tot_nll += s
        tot_tok += len(ids) - 1
        per_passage.append(round(float(mx.exp(mx.array(s / (len(ids) - 1))).item()), 3))
        mx.clear_cache()

    ppl = float(mx.exp(mx.array(tot_nll / tot_tok)).item())
    print(f"[ppl] {name}: perplexity {ppl:.4f}  (per-passage {per_passage})", flush=True)

    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    res[name] = {"perplexity": round(ppl, 4), "per_passage": per_passage,
                 "tokens": tot_tok}
    json.dump(res, open(OUT, "w"), indent=2)
    print(f"[ppl] saved -> {OUT}")


if __name__ == "__main__":
    main()
