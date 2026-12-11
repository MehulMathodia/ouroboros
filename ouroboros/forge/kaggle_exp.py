"""One forge experiment on a Kaggle GPU: swaps in the T4 backend (vLLM + fp16), then runs the normal loop.

  python -m ouroboros.forge.kaggle_exp --run k_mbpp_15b_s0 --kind mbpp|kod --model Qwen/... --seed 0 [--smoke]
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--kind", choices=["mbpp", "kod"], default="mbpp")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="tiny task lists, 1 round: checks the pipeline end to end")
    a = ap.parse_args(argv)
    from . import model as M, model_t4 as T
    M.load, M.sample, M.train_lora = T.load, T.sample, T.train_lora      # the loop calls M.* at run time
    from .loop import Forge
    from .loop_kod import KodForge
    cfg = {"model": a.model, "seed": a.seed, "iterations": 1 if a.smoke else a.iterations}
    if a.smoke:
        cfg["k"] = 2
    f = (KodForge if a.kind == "kod" else Forge)(a.run, cfg)
    if a.smoke:
        for key, n in (("train", 24), ("mbpp_test", 40), ("humaneval", 20), ("kod_heldout", 20)):
            if key in f.tasks:
                f.tasks[key] = f.tasks[key][:n]
    f.run()


if __name__ == "__main__":
    sys.exit(main())
