"""CLI: convert a DeepSeek-V4 checkpoint to MLX.

  python scripts/convert_cli.py --src /path/DeepSeek-V4-Flash-0731-src --dst out-4bit --bits 4
"""
import argparse, os, sys, time
import mlx.core as mx
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deepseek_v4_mlx.convert import convert

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--bits", type=int, default=None, choices=[2, 3, 4, 5, 6, 8])
ap.add_argument("--group-size", type=int, default=64)
ap.add_argument("--expert-bits", type=int, default=None, choices=[2,3,4,5,6,8],
                help="bit width for routed experts (98%% of params); others use --bits")
ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
a = ap.parse_args()
if a.device == "cpu":
    mx.set_default_device(mx.cpu)
t0 = time.time()
print(f"[convert] {a.src} -> {a.dst} bits={a.bits} expert_bits={a.expert_bits} group_size={a.group_size}", flush=True)
convert(a.src, a.dst, bits=a.bits, group_size=a.group_size, expert_bits=a.expert_bits)
print(f"[convert] done in {time.time()-t0:.0f}s -> {a.dst}")
