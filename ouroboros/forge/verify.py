"""The verifier: the only judge of whether a solution is correct. Runs code in a fresh interpreter with a
timeout and an audit-hook guard (same allowlist design as the v1 sandbox), in parallel.

A solution counts as correct only if ALL of the task's tests pass. The model sees at most one test in its prompt,
so hardcoding the visible answer does not pass the rest.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

RUNNER = r'''
import os as _os, sys as _sys
_HOME = _os.path.normcase(_os.path.abspath(_os.getcwd()))
_READ_OK = [_os.path.normcase(_os.path.abspath(p)) for p in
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
            rp = _os.path.normcase(_os.path.abspath(_os.fsdecode(p)))
        except Exception:
            return
        if _inside(rp, _HOME):
            return
        mode = args[1] if len(args) > 1 else "r"
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or not any(_inside(rp, a) for a in _READ_OK):
            raise PermissionError("sandbox: path not allowed")
    elif ev in _DENY:
        raise PermissionError("sandbox: " + ev)
    elif ev in _FS:
        p = args[0] if args else "."
        if isinstance(p, int) or not _inside(_os.path.normcase(_os.path.abspath(_os.fsdecode(p))), _HOME):
            raise PermissionError("sandbox: file operation outside workspace")
_sys.addaudithook(_hook)
del _hook
with open("prog.py", encoding="utf-8") as _f:
    _src = _f.read()
exec(compile(_src, "prog.py", "exec"), {"__name__": "solution", "__builtins__": __builtins__})
'''


def _classify(rc: int, timed_out: bool, err: str, entry: str | None) -> str:
    if rc == 0 and not timed_out:
        return "pass"
    if timed_out:
        return "timeout"
    if "SyntaxError" in err or "IndentationError" in err:
        return "syntax_error"
    if entry and re.search(rf"NameError: name '{re.escape(entry)}' is not defined", err):
        return "wrong_name"
    if "AssertionError" in err:
        return "wrong_answer"
    return "runtime_error"


def run_one(program: str, entry: str | None = None, timeout: float = 10.0) -> dict:
    d = tempfile.mkdtemp(prefix="forge_")
    try:
        with open(os.path.join(d, "prog.py"), "w", encoding="utf-8") as f:
            f.write(program)
        with open(os.path.join(d, "_run.py"), "w", encoding="utf-8") as f:
            f.write(RUNNER)
        timed_out, rc, err = False, -1, ""
        try:
            p = subprocess.run([sys.executable, "-I", "-S", "-X", "utf8", "_run.py"], cwd=d, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW,
                               env={"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows")})
            rc, err = p.returncode, (p.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            timed_out = True
        return {"status": _classify(rc, timed_out, err, entry), "err": err[-300:]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_many(jobs: list[tuple[str, str | None]], workers: int = 8, timeout: float = 10.0) -> list[dict]:
    """jobs = [(program, entry_point_name)]; returns results in the same order."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda j: run_one(j[0], j[1], timeout), jobs))


_FENCE = re.compile(r"```[ \t]*(?:python|py|Python|python3)?[ \t]*\n(.*?)```", re.S)
_OPEN_FENCE = re.compile(r"```[ \t]*(?:python|py|Python|python3)?[ \t]*\n(.*)", re.S)


def extract_code(text: str) -> str:
    """Same extraction for every model, so format quirks don't decide the comparison.
    Takes the first fenced block that defines a function (else the first block, else the raw text) and drops
    top-level asserts (the model's own guesses at test values) and top-level input() usage."""
    blocks = _FENCE.findall(text)
    if blocks:
        code = next((b for b in blocks if "def " in b), blocks[0])
    else:
        m = _OPEN_FENCE.search(text)
        code = m.group(1) if m else text
    keep = []
    for line in code.splitlines():
        if re.match(r"(assert\b|print\(|input\()", line):     # top level only (no indentation)
            continue
        keep.append(line)
    return "\n".join(keep).strip() + "\n"
