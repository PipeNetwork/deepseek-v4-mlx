"""Build the REAP calibration corpus — deliberately disjoint from the eval set.

Two properties matter and are easy to get wrong:

* **Disjoint from the eval corpus.** Perplexity is measured on wikitext-2 *test*.
  Calibrating on that same text would fit pruning decisions to the eval set and
  inflate REAP's apparent quality. Only the *train* split is used here, and the
  result is checked for n-gram overlap against the eval tokens before saving.
* **Diverse.** Routing specializes, and an expert that only fires on code or on
  Chinese looks worthless to a monolingual English profiler and gets pruned first.
  This mixes English prose, ~10 other languages, and real code.

    python scripts/calib_corpus.py [OUT.npy] [N_TOKENS]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deepseek_v4_mlx.generate import load_tokenizer

OUT = sys.argv[1] if len(sys.argv) > 1 else "/Users/david/llm/dsv4-out/calib_corpus.npy"
N_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 150_000
EVAL_CORPUS = "/Users/david/llm/dsv4-out/ppl_corpus.npy"

LANGS = ["zh", "es", "fr", "de", "ru", "ja", "ar", "hi", "pt", "ko"]


def add(chunks, text, cap=3000):
    text = (text or "").strip()
    if len(text) >= 200:
        chunks.append(text[:cap])


def main():
    from datasets import load_dataset
    parts = {}

    # 1) English prose — wikitext TRAIN only (test is the eval set)
    ch = []
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    for t in ds["text"]:
        add(ch, t)
        if len(ch) >= 400:
            break
    parts["wikitext-2/train"] = ch

    # 2) multilingual — routing specializes by language
    ch = []
    for lang in LANGS:
        try:
            d = load_dataset("wikimedia/wikipedia", f"20231101.{lang}",
                             split="train", streaming=True)
            n = 0
            for ex in d:
                add(ch, ex.get("text", ""))
                n += 1
                if n >= 12:
                    break
        except Exception as e:
            print(f"[calib] {lang} skipped: {str(e)[:60]}", flush=True)
    parts["wikipedia x10 langs"] = ch

    # 3) code
    ch = []
    try:
        d = load_dataset("bigcode/the-stack-smol", split="train", streaming=True)
        for i, ex in enumerate(d):
            add(ch, ex.get("content", ""))
            if len(ch) >= 150:
                break
    except Exception as e:
        print(f"[calib] the-stack-smol skipped: {str(e)[:60]}", flush=True)
        try:
            d = load_dataset("code-search-net/code_search_net", "python",
                             split="train", streaming=True, trust_remote_code=True)
            for ex in d:
                add(ch, ex.get("whole_func_string", ""))
                if len(ch) >= 150:
                    break
        except Exception as e2:
            print(f"[calib] code fallback failed: {str(e2)[:60]}", flush=True)
    parts["code"] = ch

    for k, v in parts.items():
        print(f"[calib] {k:22s} {len(v):4d} chunks, {sum(map(len, v)):>9,} chars", flush=True)

    text = "\n\n".join(c for v in parts.values() for c in v)
    tok = load_tokenizer()
    ids = np.array(tok(text)["input_ids"][:N_TOKENS], dtype=np.int32)
    print(f"[calib] tokenized -> {len(ids):,} tokens", flush=True)

    # leakage check: 32-gram overlap against the eval corpus
    if os.path.exists(EVAL_CORPUS):
        ev = np.load(EVAL_CORPUS)
        N = 32
        ev_grams = {ev[i:i + N].tobytes() for i in range(0, len(ev) - N, N)}
        hits = sum(ids[i:i + N].tobytes() in ev_grams for i in range(0, len(ids) - N, N))
        total = len(range(0, len(ids) - N, N))
        print(f"[calib] eval-set 32-gram overlap: {hits}/{total} ({100*hits/max(total,1):.3f}%)")
        if hits / max(total, 1) > 0.01:
            raise SystemExit("calibration overlaps the eval set — pruning would be fit to it")
    else:
        print("[calib] eval corpus not found; skipping leakage check", flush=True)

    np.save(OUT, ids)
    print(f"[calib] saved -> {OUT}")


if __name__ == "__main__":
    main()
