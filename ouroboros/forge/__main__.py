"""python -m ouroboros.forge --run pilot [--iterations 3] [--model Qwen/Qwen2.5-Coder-0.5B-Instruct]

Run with the forge venv (it has CUDA torch + transformers + peft):
  .forge-venv\\Scripts\\python -m ouroboros.forge --run pilot
"""
from __future__ import annotations

import argparse
import sys

from ..config import RUNS_DIR


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="ouroboros.forge")
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--model")
    ap.add_argument("--k", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    from ..__main__ import _take_lock
    from .loop import Forge
    cfg = {k: v for k, v in {"iterations": a.iterations, "model": a.model, "k": a.k, "seed": a.seed}.items()
           if v is not None}
    run_dir = RUNS_DIR / "forge" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = _take_lock(run_dir)
    try:
        Forge(a.run, cfg).run()
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
