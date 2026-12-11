"""Tasks for v2: MBPP (practice pool + exam) and HumanEval (a second exam, to check that gains transfer).

  practice pool: MBPP task_ids 511-974 (validation + train, 464 problems). The model trains only on these.
  exam A:        MBPP task_ids 11-510 (the standard 500-problem test split). Never trained on.
  exam B:        HumanEval (164 problems, different style). Never trained on.
"""
from __future__ import annotations

import gzip
import json
import re
import urllib.request

from ..config import DATA_DIR

HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"


def _entry_from_test(test: str) -> str | None:
    m = re.match(r"\s*assert\s+(?:not\s+)?\(?\s*(?:set\(|abs\(|math\.isclose\()?\s*([A-Za-z_]\w*)\s*\(", test)
    return m.group(1) if m else None


def mbpp() -> list[dict]:
    out = []
    for line in open(DATA_DIR / "mbpp.jsonl", encoding="utf-8"):
        d = json.loads(line)
        tests = [t.strip() for t in d["test_list"]] + [t.strip() for t in d.get("challenge_test_list") or []]
        entry = _entry_from_test(tests[0])
        out.append({
            "id": f"mbpp/{d['task_id']}", "num": d["task_id"], "entry": entry,
            "prompt": (f"{d['text'].strip()}\nYour code should pass this test:\n{tests[0]}\n"
                       "Write the Python function in a ```python code block."),
            "setup": (d.get("test_setup_code") or "").strip(), "tests": tests, "reference": d["code"],
        })
    return out


def humaneval() -> list[dict]:
    p = DATA_DIR / "HumanEval.jsonl.gz"
    if not p.exists():
        urllib.request.urlretrieve(HUMANEVAL_URL, p)
    out = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append({
                "id": d["task_id"], "entry": d["entry_point"], "stub": d["prompt"],
                "prompt": ("Complete the following Python function. Return the complete function in a ```python "
                           f"code block.\n```python\n{d['prompt']}```"),
                "test": d["test"], "reference": d["prompt"] + d["canonical_solution"],
            })
    return out


def splits() -> dict[str, list[dict]]:
    m = mbpp()
    return {"train": [t for t in m if 511 <= t["num"] <= 974],
            "mbpp_test": [t for t in m if 11 <= t["num"] <= 510],
            "humaneval": humaneval()}


def program(task: dict, code: str) -> str:
    """The full program the verifier runs: the solution followed by ALL of the task's tests."""
    if task["id"].startswith("mbpp/"):
        parts = [code.rstrip()]
        if task["setup"]:
            parts.append(task["setup"])
        parts += task["tests"]
        return "\n\n".join(parts) + "\n"
    # HumanEval: keep the stub's imports; if the model returned only a body, attach it to the stub
    body = code if re.search(rf"def\s+{re.escape(task['entry'])}\s*\(", code) else task["stub"] + code
    imports = "\n".join(l for l in task["stub"].splitlines() if l.startswith(("import ", "from ")))
    return f"{imports}\n\n{body.rstrip()}\n\n{task['test']}\n\ncheck({task['entry']})\n"
