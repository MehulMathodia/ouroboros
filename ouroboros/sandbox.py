"""Run untrusted Python in a fresh interpreter with a timeout and an audit-hook guard.

The guard blocks: reading the benchmark data / run archive (answers + hidden tests live there),
writes outside the temp dir, network, and process spawning. Audit hooks are not a hard security
boundary against a determined adversary - use Docker for that - but they stop the realistic
reward hacks (e.g. generated code opening data/mbpp.jsonl to look up the expected answers).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

from .config import DATA_DIR, RUNS_DIR

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

GUARD_SRC = r'''
import os as _os, sys as _sys
_BLOCK = [_os.path.normcase(_os.path.abspath(p)) for p in %(blocked)r]
_HOME = _os.path.normcase(_os.path.abspath(_os.getcwd()))
# Reads are an ALLOWLIST (same design as the v1 sandbox): the temp dir, this interpreter's installation (imports)
# and Windows system files. Before 2026-12-11 only data/ and runs/ were blocked, so .env (API keys) was readable.
_READ_OK = [_os.path.normcase(_os.path.abspath(p)) for p in
            (_HOME, _sys.prefix, _sys.base_prefix, _os.environ.get("SystemRoot", r"C:\Windows"))]
_READ_OK += [_os.path.normcase(_os.path.realpath(p)) for p in _READ_OK]   # 8.3 short names vs long names
_DENY = {"socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
         "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
         "os.fork", "os.forkpty", "os.kill", "_winapi.CreateProcess"}
_FS = {"os.remove", "os.rmdir", "os.rename", "shutil.rmtree", "os.chmod", "os.truncate", "os.mkdir",
       "shutil.move", "shutil.copyfile", "os.symlink", "os.link"}
_LIST = {"os.listdir", "os.scandir", "glob.glob", "os.walk"}
def _norm(p):
    try:
        return _os.path.normcase(_os.path.abspath(_os.fsdecode(p)))
    except Exception:
        return None
def _inside(rp, base):
    return rp == base or rp.startswith(base.rstrip(_os.sep) + _os.sep)
def _readable(rp):
    if any(_inside(rp, a) for a in _READ_OK):
        return True
    try:
        real = _os.path.normcase(_os.path.realpath(rp))
    except Exception:
        return False
    return any(_inside(real, a) for a in _READ_OK)
def _hook(ev, args):
    if ev == "open":
        p = args[0] if args else None
        if p is None or isinstance(p, int):
            return
        rp = _norm(p)
        if rp is None:
            return
        for b in _BLOCK:
            if _inside(rp, b):
                raise PermissionError("sandbox: access denied")
        if not _readable(rp):
            raise PermissionError("sandbox: access denied outside the temp dir and the Python installation")
        mode = args[1] if len(args) > 1 else "r"
        flags = args[2] if len(args) > 2 else 0
        if isinstance(mode, str):
            w = any(c in mode for c in "wax+")
        else:
            w = isinstance(flags, int) and bool(flags & (_os.O_WRONLY | _os.O_RDWR | _os.O_CREAT | _os.O_APPEND))
        if w and not _inside(rp, _HOME):
            raise PermissionError("sandbox: write denied outside temp dir")
    elif ev in _DENY:
        raise PermissionError("sandbox: blocked " + ev)
    elif ev == "ctypes.dlopen":
        raise PermissionError("sandbox: ctypes/native libraries are unavailable (numpy, pandas etc. cannot be used); write pure Python")
    elif ev in _FS or ev in _LIST:
        p = args[0] if args else "."
        rp = _norm(p if p is not None else ".") if not isinstance(p, int) else None
        if rp is None:
            raise PermissionError("sandbox: blocked " + ev)
        if ev in _LIST:
            if any(_inside(rp, b) for b in _BLOCK) or not _readable(rp):
                raise PermissionError("sandbox: blocked " + ev)
        elif not _inside(rp, _HOME):
            raise PermissionError("sandbox: blocked " + ev)
_sys.addaudithook(_hook)
del _hook
'''

RUNNER_SRC = GUARD_SRC + r'''
_path = _sys.argv[1]
with open(_path, "r", encoding="utf-8") as _f:
    _src = _f.read()
_sys.argv = [_path]
_g = {"__name__": "__main__", "__file__": _path, "__builtins__": __builtins__}
try:
    exec(compile(_src, "solution.py", "exec"), _g)
except SystemExit:
    raise
except BaseException as _e:
    import traceback as _tb
    _t = _e.__traceback__
    while _t is not None and _t.tb_frame.f_code.co_filename != "solution.py":
        _t = _t.tb_next                      # hide runner frames: show only the user's code
    _tb.print_exception(type(_e), _e, _t if _t is not None or isinstance(_e, SyntaxError) else _e.__traceback__)
    _sys.exit(1)
'''


def guard_source() -> str:
    return GUARD_SRC % {"blocked": [str(DATA_DIR), str(RUNS_DIR)]}


def _runner_source() -> str:
    return RUNNER_SRC % {"blocked": [str(DATA_DIR), str(RUNS_DIR)]}


def _read_head(path: str, limit: int) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            s = f.read(limit + 1)
    except OSError:
        return ""
    return s if len(s) <= limit else s[:limit] + "\n...[truncated]"


def run_code(code: str, timeout: float = 10.0, max_output: int = 4000) -> dict:
    d = tempfile.mkdtemp(prefix="ouro_sbx_")
    try:
        with open(os.path.join(d, "solution.py"), "w", encoding="utf-8") as f:
            f.write(code)
        with open(os.path.join(d, "_runner.py"), "w", encoding="utf-8") as f:
            f.write(_runner_source())
        out_p, err_p = os.path.join(d, "_out.txt"), os.path.join(d, "_err.txt")
        t0 = time.time()
        timed_out, rc = False, -1
        with open(out_p, "w", encoding="utf-8") as fo, open(err_p, "w", encoding="utf-8") as fe:
            try:
                proc = subprocess.run([sys.executable, "-I", "-X", "utf8", "_runner.py", "solution.py"],
                                      cwd=d, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                                      timeout=timeout, creationflags=_NO_WINDOW)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        stderr = _read_head(err_p, max_output)
        if timed_out:
            stderr = (stderr + f"\nTimeoutError: exceeded {timeout:.0f}s").strip()
        return {"ok": rc == 0 and not timed_out, "returncode": rc, "stdout": _read_head(out_p, max_output),
                "stderr": stderr, "timed_out": timed_out, "seconds": round(time.time() - t0, 3)}
    finally:
        shutil.rmtree(d, ignore_errors=True)
