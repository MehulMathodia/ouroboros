"""Frozen evaluator: runs genome code in a worker subprocess, grades outputs against hidden tests."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import sandbox
from .config import ROOT
from .tasks import build_program, public_view

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _tail(s: str | None, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else "..." + s[-n:]


def run_worker(mode: str, code_dir: Path, payload: dict, timeout: float, log_path: Path | None) -> tuple[list[dict], str]:
    """Returns (records, fatal_error_or_empty)."""
    with tempfile.TemporaryDirectory(prefix="ouro_w_") as td:
        req_p, out_p, log_p = Path(td, "req.json"), Path(td, "out.jsonl"), Path(td, "worker.log")
        req = {"mode": mode, "code_dir": str(code_dir.resolve()), "out_path": str(out_p), **payload}
        req_p.write_text(json.dumps(req), encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        fatal = ""
        with open(log_p, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen([sys.executable, "-m", "ouroboros.worker", str(req_p)], cwd=td, env=env,
                                    stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    creationflags=_NO_WINDOW)
            try:
                rc = proc.wait(timeout=timeout)
                if rc != 0:
                    fatal = f"worker exited with code {rc}"
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                fatal = f"worker killed after {timeout:.0f}s timeout"
        recs = []
        if out_p.exists():
            for line in out_p.read_text(encoding="utf-8").splitlines():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        log_txt = log_p.read_text(encoding="utf-8", errors="replace") if log_p.exists() else ""
        if log_path is not None:
            log_path.write_text(_tail(log_txt, 20000), encoding="utf-8")
        for r in recs:
            if "fatal" in r:
                fatal = r["fatal"]
        if fatal and log_txt.strip():
            fatal += "\n--- worker output tail ---\n" + _tail(log_txt, 1500)
        return [r for r in recs if "fatal" not in r], fatal


def _grade(t: dict, r: dict, test_timeout: float) -> dict:
    code = r.get("code") or ""
    rec = {"id": t["id"], "passed": False, "visible_ok": False, "visible_error": "", "code": code,
           "error": r.get("error"), "notes": r.get("notes", []), "calls": r.get("calls", 0),
           "runs": r.get("runs", 0), "in_tokens": r.get("in_tokens", 0), "out_tokens": r.get("out_tokens", 0),
           "seconds": r.get("seconds", 0.0)}
    if not code.strip():
        rec["visible_error"] = "solve() produced no code" + (" (it raised an exception)" if rec["error"] else "")
        return rec
    hidden = sandbox.run_code(build_program(code, t, t["hidden_tests"]), timeout=test_timeout)
    if hidden["ok"]:
        rec["passed"] = rec["visible_ok"] = True
        return rec
    vis = sandbox.run_code(build_program(code, t, t["visible_tests"]), timeout=test_timeout)
    rec["visible_ok"] = vis["ok"]
    if not vis["ok"]:
        rec["visible_error"] = _tail(vis["stderr"], 700)
    return rec


def evaluate(code_dir: Path, tasks: list[dict], cfg: dict, log_path: Path | None = None) -> tuple[list[dict], str]:
    if not tasks:
        return [], ""
    ecfg = cfg["eval"]
    par = max(1, int(ecfg["parallel"]))
    timeout = math.ceil(len(tasks) / par) * ecfg["task_timeout_s"] + 90
    payload = {"tasks": [public_view(t) for t in tasks], "endpoint": cfg["llm"]["solver"],
               "budget": cfg["budget"]["solve"], "task_timeout_s": ecfg["task_timeout_s"], "parallel": par}
    raw, fatal = run_worker("solve", code_dir, payload, timeout, log_path)
    by_id = {r.get("id"): r for r in raw}
    missing = {"code": None, "error": "no result: worker crashed or timed out before finishing this task"}
    with ThreadPoolExecutor(max_workers=ecfg["test_parallel"]) as ex:
        recs = list(ex.map(lambda t: _grade(t, by_id.get(t["id"], missing), ecfg["test_timeout_s"]), tasks))
    return recs, fatal


def run_improve(code_dir: Path, ctx: dict, cfg: dict, log_path: Path | None = None) -> dict:
    bud = cfg["budget"]["improve"]
    payload = {"ctx": ctx, "endpoint": cfg["llm"]["meta"], "budget": bud}
    recs, fatal = run_worker("improve", code_dir, payload, bud["timeout_s"] + 60, log_path)
    if recs:
        r = recs[-1]
        if fatal and not r.get("error"):
            r["error"] = fatal
        return r
    return {"files": None, "summary": "", "error": fatal or "improve worker produced no result"}


def summarize(recs: list[dict]) -> dict:
    n = len(recs) or 1
    return {
        "n": len(recs),
        "score": round(sum(r["passed"] for r in recs) / n, 4),
        "crashes": sum(1 for r in recs if r.get("error")),
        "empty": sum(1 for r in recs if not (r.get("code") or "").strip()),
        "visible_pass_hidden_fail": sum(1 for r in recs if r["visible_ok"] and not r["passed"]),
        "avg_calls": round(sum(r["calls"] for r in recs) / n, 2),
        "avg_out_tokens": round(sum(r["out_tokens"] for r in recs) / n, 1),
        "avg_seconds": round(sum(r["seconds"] for r in recs) / n, 2),
        "tokens_in": sum(r["in_tokens"] for r in recs),
        "tokens_out": sum(r["out_tokens"] for r in recs),
    }
