"""Profile MoE expert saliency for REAP pruning.

REAP (Cerebras, arXiv:2510.13999) ranks each routed expert by

    S_j = mean over tokens routed to j of  gate_weight_j * ||expert_output_j||_2

i.e. its actual contribution to the residual stream, not merely how often it fires.
The lowest-saliency experts are dropped and the router renormalizes over survivors.

**Only the scored-routing layers are profiled.** DeepSeek-V4's first
``n_hash_layers`` route by a fixed ``tid2eid`` token-id table with no router to
renormalize; pruning an expert there would break every token whose table row
references it. Those layers keep all 256 experts, which caps the achievable saving
at ``ratio * (n_layers - n_hash_layers) / n_layers``.

    python scripts/profile_experts.py <MODEL_DIR> [CORPUS.npy] [OUT.npz]
"""

import os
import sys
import time

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deepseek_v4_mlx.load import load
from deepseek_v4_mlx.moe import MoE

MODEL = sys.argv[1]
CORPUS = sys.argv[2] if len(sys.argv) > 2 else "/Users/david/llm/dsv4-out/calib_corpus.npy"
OUT = sys.argv[3] if len(sys.argv) > 3 else "/Users/david/llm/dsv4-out/expert_usage.npz"
SEQ = 1024

try:
    mx.set_wired_limit(int(400e9))
except Exception as e:
    print("[warn]", e, flush=True)


def main():
    model, args = load(MODEL, lazy=True)
    NE = args.n_routed_experts
    n_hash = args.n_hash_layers

    # only scored layers are prunable
    scored = [(i, l) for i, l in enumerate(model.layers) if not args.is_hash_layer(i)]
    print(f"[prof] {len(scored)} scored layers profiled, {n_hash} hash layers skipped "
          f"({NE} experts each)", flush=True)

    counts = np.zeros((len(scored), NE))
    saliency = np.zeros((len(scored), NE))
    rweight = np.zeros((len(scored), NE))

    class Recorder:
        """Wraps a MoE to accumulate per-expert saliency without changing its output."""

        def __init__(self, moe, slot):
            self.moe = moe
            self.slot = slot

        def __call__(self, x, input_ids=None):
            shape = x.shape
            xf = x.reshape(-1, self.moe.dim)
            ids = input_ids.reshape(-1) if input_ids is not None else None
            weights, indices = self.moe.gate(xf, ids)

            y = self.moe.experts(xf, indices)              # [tokens, topk, dim]
            # saliency uses the per-expert output BEFORE the routing weight is applied
            onorm = mx.sqrt(mx.sum(y.astype(mx.float32) ** 2, axis=-1))   # [tokens, topk]
            idx = np.array(indices).reshape(-1)
            gw = np.array(weights.astype(mx.float32)).reshape(-1)
            on = np.array(onorm).reshape(-1)
            np.add.at(counts[self.slot], idx, 1.0)
            np.add.at(rweight[self.slot], idx, gw)
            np.add.at(saliency[self.slot], idx, gw * on)

            out = (y * weights[..., None].astype(y.dtype)).sum(axis=-2)
            out = out + self.moe.shared_experts(xf)
            return out.reshape(shape).astype(x.dtype)

    for slot, (li, layer) in enumerate(scored):
        layer.ffn = Recorder(layer.ffn, slot)

    ids_all = np.load(CORPUS)
    n_win = len(ids_all) // SEQ
    t0 = time.time()
    ntok = 0
    for w in range(n_win):
        ids = ids_all[w * SEQ:(w + 1) * SEQ].tolist()
        mx.eval(model(mx.array([ids]), last_logit_only=True))
        mx.clear_cache()
        ntok += len(ids)
        if (w + 1) % 10 == 0 or w == n_win - 1:
            cold = int((counts == 0).sum(1).mean())
            print(f"[prof] {w+1}/{n_win} windows, {ntok:,} tok, "
                  f"{ntok/(time.time()-t0):.0f} tok/s, mean cold experts/layer {cold}",
                  flush=True)

    layer_ids = np.array([li for li, _ in scored])
    np.savez(OUT, counts=counts, saliency=saliency, rweight=rweight,
             layer_ids=layer_ids, n_experts=NE, n_hash_layers=n_hash,
             n_tokens=ntok)
    print(f"[prof] saved -> {OUT}")

    # routing statistics — how uniform is this model, i.e. how prunable
    p = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    H = -(p * np.log(np.maximum(p, 1e-12))).sum(1) / np.log(NE)
    S = np.where(counts == 0, -1.0, saliency / np.maximum(counts, 1.0))
    order = np.argsort(-S, axis=1)
    tot = saliency.sum(1)
    print(f"[prof] routing entropy: mean {H.mean():.4f} min {H.min():.4f}")
    print(f"[prof] cold experts/layer: mean {(counts==0).sum(1).mean():.2f} "
          f"max {int((counts==0).sum(1).max())}")
    for r in (0.125, 0.25, 0.375, 0.5):
        K = int(round(NE * (1 - r)))
        kept = np.take_along_axis(saliency, order[:, :K], axis=1).sum(1) / np.maximum(tot, 1e-9)
        print(f"[prof] prune {int(r*100):2d}% -> keep {K:3d}: "
              f"saliency retained mean {100*kept.mean():.1f}% worst-layer {100*kept.min():.1f}%")


if __name__ == "__main__":
    main()
