"""Perplexity over a large held-out corpus, identical tokens for every build.

Reads the token array written by ``ppl_corpus.py``, splits it into fixed-length
windows, and teacher-forces each one. Reports the aggregate plus a bootstrap
confidence interval over windows — with ~200 windows the CI is what tells you
whether a gap between builds means anything, which a 6-passage eval could not.

    python scripts/ppl_large.py <MODEL_DIR> [CORPUS.npy] [SEQ_LEN]
"""

import json
import math
import os
import sys
import time

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deepseek_v4_mlx.load import load

MODEL = sys.argv[1]
CORPUS = sys.argv[2] if len(sys.argv) > 2 else "/Users/david/llm/dsv4-out/ppl_corpus.npy"
SEQ = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
OUT = "/Users/david/llm/dsv4-out/ppl_large_results.json"

try:
    mx.set_wired_limit(int(400e9))
except Exception as e:
    print("[warn]", e, flush=True)


def bootstrap_ci(win_nll, win_tok, n=2000, seed=0):
    """95% CI for corpus perplexity, resampling windows."""
    rng = np.random.default_rng(seed)
    k = len(win_nll)
    idx = rng.integers(0, k, size=(n, k))
    nll = win_nll[idx].sum(1)
    tok = win_tok[idx].sum(1)
    ppl = np.exp(nll / tok)
    return float(np.percentile(ppl, 2.5)), float(np.percentile(ppl, 97.5))


def main():
    name = os.path.basename(MODEL.rstrip("/"))
    ids_all = np.load(CORPUS)
    n_win = len(ids_all) // SEQ
    print(f"[ppl] {name}: {n_win} windows x {SEQ} tokens = {n_win*SEQ:,}", flush=True)

    model, args = load(MODEL, lazy=True)

    win_nll, win_tok = [], []
    t0 = time.time()
    for w in range(n_win):
        ids = ids_all[w * SEQ:(w + 1) * SEQ].tolist()
        lg = model(mx.array([ids]))[0].astype(mx.float32)
        lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        nll = -lg[mx.arange(len(ids) - 1), mx.array(ids[1:])]
        win_nll.append(float(nll.sum().item()))
        win_tok.append(len(ids) - 1)
        mx.clear_cache()
        if (w + 1) % 20 == 0 or w == n_win - 1:
            done = sum(win_tok)
            cur = math.exp(sum(win_nll) / done)
            el = time.time() - t0
            print(f"[ppl] {w+1}/{n_win} windows  ppl {cur:.4f}  "
                  f"({done/el:.0f} tok/s, {el:.0f}s)", flush=True)

    win_nll = np.array(win_nll)
    win_tok = np.array(win_tok)
    ppl = float(np.exp(win_nll.sum() / win_tok.sum()))
    lo, hi = bootstrap_ci(win_nll, win_tok)
    print(f"[ppl] {name}: perplexity {ppl:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
          f"over {int(win_tok.sum()):,} tokens", flush=True)

    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res[name] = {"perplexity": round(ppl, 4), "ci95": [round(lo, 4), round(hi, 4)],
                 "tokens": int(win_tok.sum()), "windows": int(n_win), "seq_len": SEQ,
                 "window_nll": win_nll.tolist(), "window_tok": win_tok.tolist()}
    json.dump(res, open(OUT, "w"), indent=2)
    print(f"[ppl] saved -> {OUT}")


if __name__ == "__main__":
    main()
