"""Tokenize a held-out corpus once, so every build is scored on identical tokens.

Writing the token ids to disk matters: if each build re-tokenized or re-sampled its
own text, differences between builds would be confounded with differences in what
they were asked to predict. One file, one token sequence, every build.

    python scripts/ppl_corpus.py [OUT.npy] [N_TOKENS]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deepseek_v4_mlx.generate import load_tokenizer

OUT = sys.argv[1] if len(sys.argv) > 1 else "/Users/david/llm/dsv4-out/ppl_corpus.npy"
N_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000


def gather_text(target_chars: int):
    """Held-out text, preferring wikitext-2 (the standard perplexity benchmark)."""
    chunks, source = [], None

    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        chunks = [t for t in ds["text"] if t.strip()]
        source = "wikitext-2-raw-v1/test"
    except Exception as e:
        print(f"[corpus] wikitext unavailable ({str(e)[:70]}); falling back", flush=True)

    if sum(len(c) for c in chunks) < target_chars:
        try:
            from datasets import load_dataset
            ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT",
                              split="train", streaming=True)
            for i, ex in enumerate(ds):
                chunks.append(ex["text"])
                if sum(len(c) for c in chunks) >= target_chars or i > 20000:
                    break
            source = (source + " + fineweb") if source else "fineweb sample-10BT"
        except Exception as e:
            print(f"[corpus] fineweb unavailable ({str(e)[:70]})", flush=True)

    if not chunks:
        raise SystemExit("no corpus available — cannot build a held-out set")
    return "\n\n".join(chunks), source


def main():
    # ~4.5 chars/token is a safe over-estimate; trimmed to N_TOKENS after encoding
    text, source = gather_text(int(N_TOKENS * 5))
    print(f"[corpus] source: {source}  ({len(text):,} chars)", flush=True)

    tok = load_tokenizer()
    ids = tok(text)["input_ids"]
    print(f"[corpus] tokenized: {len(ids):,} tokens", flush=True)
    ids = np.array(ids[:N_TOKENS], dtype=np.int32)

    np.save(OUT, ids)
    print(f"[corpus] saved {len(ids):,} tokens -> {OUT}")
    with open(OUT.replace(".npy", ".meta.txt"), "w") as f:
        f.write(f"source: {source}\ntokens: {len(ids)}\n")


if __name__ == "__main__":
    main()
