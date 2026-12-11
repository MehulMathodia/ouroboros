"""Benchmark loading and the three-way split.

  selection  - every child is scored here; this score drives the archive / parent selection.
  screen     - first slice of selection; cheap early rejection of broken children.
  test       - HELD-OUT. Never sent to a genome, never summarised for improve(). Only used to
               confirm that a selection-set win is real before a new level is declared.

MBPP ids 11-510 are the standard test split -> held-out pool. Ids 511-974 -> selection pool.
"""
from __future__ import annotations

import json
import random
import re
import urllib.request

from .config import DATA_DIR

MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"


def load_mbpp() -> list[dict]:
    path = DATA_DIR / "mbpp.jsonl"
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MBPP_URL, path)
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            tests = [t.strip() for t in d["test_list"]]
            tasks.append({
                "id": f"mbpp/{d['task_id']}",
                "num": d["task_id"],
                "prompt": d["text"].strip(),
                "setup": (d.get("test_setup_code") or "").strip(),
                "visible_tests": tests[:1],
                "hidden_tests": tests,           # superset of visible
            })
    return tasks


def splits(cfg: dict) -> dict[str, list[dict]]:
    tcfg = cfg["tasks"]
    if tcfg["benchmark"] != "mbpp":
        raise ValueError(f"unknown benchmark {tcfg['benchmark']!r}")
    tasks = load_mbpp()
    sel_pool = [t for t in tasks if 511 <= t["num"] <= 974]
    test_pool = [t for t in tasks if 11 <= t["num"] <= 510]
    rng = random.Random(tcfg["split_seed"])
    selection = rng.sample(sel_pool, tcfg["selection_size"])
    test = random.Random(tcfg["split_seed"] + 1).sample(test_pool, tcfg["test_size"])
    return {"selection": selection, "screen": selection[: tcfg["screen_size"]], "test": test,
            "all": tasks}


def public_view(t: dict) -> dict:
    """What a genome is allowed to see. Hidden tests never leave the harness process."""
    return {"id": t["id"], "prompt": t["prompt"], "visible_tests": list(t["visible_tests"]), "setup": t["setup"]}


def build_program(code: str, t: dict, tests: list[str]) -> str:
    parts = [code.rstrip(), ""]
    if t.get("setup"):
        parts += [t["setup"], ""]
    parts += tests
    return "\n".join(parts) + "\n"


_WS = re.compile(r"\s+")


def norm_text(s: str) -> str:
    return _WS.sub(" ", s.lower()).strip()
