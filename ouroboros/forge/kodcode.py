"""v2.1 practice pool: KodCode-Light-RL-10K (CC BY-NC 4.0; research use only).

10,000 coding problems from many sources (LeetCode, Codeforces, APPS, TACO, algorithms, data structures, ...),
each with a reference solution and pytest unit tests. Compared with MBPP-only practice, this is a much broader
distribution, to test whether self-training gains TRANSFER to HumanEval.

Filtering, all with a fixed seed:
  - standard-library only (reference solution and tests), like MBPP;
  - decontaminated against both exams: a practice problem is dropped if it shares >= 50% of an exam problem's
    word 5-grams;
  - a pool for practice plus a separate held-out set (an in-distribution exam for this pool).
"""
from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from ..config import DATA_DIR

PATH = DATA_DIR / "kodcode_light_rl_10k.parquet"
STDLIB = set(sys.stdlib_module_names) | {"solution", "pytest", "__future__"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _imports(code: str) -> set[str]:
    return set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", code, re.M))


def _grams(text: str, n: int = 5) -> set[tuple]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def load(exam_texts: list[str], n_practice: int = 1000, n_heldout: int = 300, seed: int = 0) -> dict:
    import pandas as pd
    if not PATH.exists():                       # e.g. on Kaggle: fetch from the Hugging Face hub
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download("KodCode/KodCode-Light-RL-10K", "data/train-00000-of-00001.parquet",
                                    repo_type="dataset"), PATH)
    df = pd.read_parquet(PATH)
    keep = [i for i, r in df.iterrows()
            if _imports(r["solution"]) <= STDLIB and _imports(r["test"]) <= STDLIB and len(r["test_info"]) == 1]
    df = df.loc[keep]
    exam_grams = [g for g in (_grams(t) for t in exam_texts) if g]
    def contaminated(q: str) -> bool:
        qg = _grams(q)
        return any(len(eg & qg) >= 0.5 * len(eg) for eg in exam_grams)
    clean = df[~df["question"].apply(contaminated)]
    stats = {"total": 10000, "stdlib_only": len(df), "decontaminated": len(clean), "dropped_as_contaminated": len(df) - len(clean)}
    idx = list(clean.index)
    random.Random(seed).shuffle(idx)
    def task(r) -> dict:
        info = r["test_info"][0]
        return {"id": f"kod/{r['question_id']}", "entry": info["function_name"], "kind": "pytest",
                "prompt": (f"{r['question'].strip()}\n\nWrite the function `{info['function_declaration'].strip()}` in "
                           "Python. Return it in a ```python code block."),
                "test": r["test"], "reference": r["solution"], "subset": r["subset"], "difficulty": r["gpt_difficulty"]}
    held = [task(clean.loc[i]) for i in idx[:n_heldout]]
    pool = [task(clean.loc[i]) for i in idx[n_heldout:n_heldout + n_practice]]
    broken_p = DATA_DIR / "kodcode_broken_refs.json"     # problems whose own reference solution fails its tests
    if broken_p.exists():
        import json
        broken = set(json.loads(broken_p.read_text(encoding="utf-8")))
        held = [t for t in held if t["id"] not in broken]
        pool = [t for t in pool if t["id"] not in broken]
        stats["excluded_broken_reference"] = len(broken)
    return {"practice": pool, "heldout": held, "stats": stats}


PYTEST_RUNNER = r'''
import os as _os, sys as _sys
_real = lambda p: _os.path.normcase(_os.path.realpath(p))   # realpath: 8.3 short names (MEHULM~1) -> long names
_HOME = _real(_os.getcwd())
_NULL = _real(_os.devnull)   # the null device (\\.\nul on Windows) is harmless
_READ_OK = [_real(p) for p in
            (_sys.prefix, _sys.base_prefix, _os.environ.get("SystemRoot", r"C:\Windows"))]
_DENY = {"socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen", "os.system",
         "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.kill", "_winapi.CreateProcess", "os.fork",
         "webbrowser.open", "winreg.ConnectRegistry"}
_FS = {"os.remove", "os.rmdir", "os.rename", "shutil.rmtree", "os.chmod", "os.truncate", "os.mkdir", "shutil.move",
       "shutil.copyfile", "os.symlink", "os.link"}
def _inside(p, b):
    return p == b or p.startswith(b.rstrip(_os.sep) + _os.sep)
def _hook(ev, args):
    if ev == "open":
        p = args[0] if args else None
        if p is None or isinstance(p, int):
            return
        try:
            rp = _real(_os.fsdecode(p))
        except Exception:
            return
        if _inside(rp, _HOME) or rp == _NULL:
            return
        mode = args[1] if len(args) > 1 else "r"
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or not any(_inside(rp, a) for a in _READ_OK):
            raise PermissionError("sandbox: path not allowed: " + rp)
    elif ev in _DENY:
        raise PermissionError("sandbox: " + ev)
    elif ev in _FS:
        p = args[0] if args else "."
        if isinstance(p, int) or not _inside(_real(_os.fsdecode(p)), _HOME):
            raise PermissionError("sandbox: file operation outside workspace")
import pytest   # import before the hook: pytest's own startup reads only the Python installation
_sys.addaudithook(_hook)
del _hook
_sys.path.insert(0, _HOME)
_sys.exit(pytest.main(["-q", "-x", "-p", "no:cacheprovider", "--no-header", "-o", "console_output_style=classic",
                       "test_solution.py"]))
'''


def _classify(rc: int, timed_out: bool, out: str, entry: str) -> str:
    if timed_out:
        return "timeout"
    if rc == 0:
        return "pass"
    if "SyntaxError" in out or "IndentationError" in out:
        return "syntax_error"
    if re.search(rf"cannot import name '{re.escape(entry)}'", out):
        return "wrong_name"
    if rc == 1 and "AssertionError" in out or re.search(r"\bassert\b.*\n.*E\s+assert", out):
        return "wrong_answer"
    return "runtime_error"


def run_pytest(code: str, test: str, entry: str, timeout: float = 20.0) -> dict:
    if not re.search(r"^\s*(from\s+solution\s+import|import\s+solution)", test, re.M):
        test = "from solution import *\n" + test        # ~15% of KodCode tests assume the function is in scope
    d = tempfile.mkdtemp(prefix="forge_kod_")
    try:
        for name, text in (("solution.py", code), ("test_solution.py", test), ("_run.py", PYTEST_RUNNER)):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        os.makedirs(os.path.join(d, "tmp"), exist_ok=True)
        env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "TEMP": os.path.join(d, "tmp"), "TMP": os.path.join(d, "tmp"),
               "PYTHONIOENCODING": "utf-8"}
        timed_out, rc, out = False, -1, ""
        try:
            p = subprocess.run([sys.executable, "-X", "utf8", "_run.py"], cwd=d, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW, env=env)
            rc, out = p.returncode, (p.stdout or "") + (p.stderr or "")
        except subprocess.TimeoutExpired:
            timed_out = True
        return {"status": _classify(rc, timed_out, out, entry), "err": out[-300:]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_many(jobs: list[tuple[str, str, str]], workers: int = 8) -> list[dict]:
    """jobs = [(solution_code, test_code, entry)]"""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda j: run_pytest(*j), jobs))
