"""Sandbox for the agent's own Python: runs in the agent venv with ML libraries.

Allowed: reading the workspace, the Python installation and Windows system files; writing inside the workspace;
native libraries (numpy etc).
Blocked: reading anything else (the project .env with API keys, the user's files, hidden labels, harness memory),
registry environment variables, network (all internet access goes through harness tools, which only do GET),
spawning processes, writing outside the workspace. Secrets are stripped from the environment.
Audit hooks stop accidents, casual cheating and naive prompt injection, not a determined adversary: ctypes (needed
by lightgbm/xgboost) can call the OS directly. OS-level isolation (a separate low-privilege Windows user, Windows
Sandbox, or Docker/WSL2) is the next hardening step.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from ..config import DATA_DIR, ROOT, RUNS_DIR
from ..keys import clean_env

VENV_PY = ROOT / ".agent-venv" / "Scripts" / "python.exe"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

RUNNER = r'''
import os as _os, sys as _sys
_HOME = _os.path.normcase(_os.path.abspath(%(home)r))
_BLOCK = [_os.path.normcase(_os.path.abspath(p)) for p in %(blocked)r]
# Reads are an ALLOWLIST: the workspace, this interpreter's own installation (venv + base Python, needed for
# imports) and Windows system files. Everything else - the project's .env with API keys, the user's documents,
# browser profiles - is unreadable, so a prompt-injected agent has nothing sensitive to leak.
_READ_OK = [_os.path.normcase(_os.path.abspath(p)) for p in
            (_sys.prefix, _sys.base_prefix, _os.environ.get("SystemRoot", r"C:\Windows"))]
_DENY = set(%(deny)r)
_FS = {"os.remove", "os.rmdir", "os.rename", "shutil.rmtree", "os.chmod", "os.truncate", "os.mkdir",
       "shutil.move", "shutil.copyfile", "os.symlink", "os.link", "os.utime"}
_LIST = {"os.listdir", "os.scandir", "glob.glob", "os.walk"}
def _norm(p):
    try:
        return _os.path.normcase(_os.path.abspath(_os.fsdecode(p)))
    except Exception:
        return None
def _inside(rp, base):
    return rp == base or rp.startswith(base.rstrip(_os.sep) + _os.sep)
def _blocked(rp):
    if _inside(rp, _HOME):
        return False
    return any(_inside(rp, b) for b in _BLOCK) or not any(_inside(rp, a) for a in _READ_OK)
def _hook(ev, args):
    if ev in ("winreg.OpenKey", "winreg.CreateKey", "winreg.ConnectRegistry"):
        if ev == "winreg.ConnectRegistry":       # args = (computer_name, key); local access is needed (dateutil tz)
            if args and args[0] is not None:
                raise PermissionError("sandbox: remote registry access is blocked")
            return
        if len(args) > 1 and "environment" in str(args[1]).lower():   # user/system env vars can hold API keys
            raise PermissionError("sandbox: reading environment variables from the registry is blocked")
        return
    if ev == "open":
        p = args[0] if args else None
        if p is None or isinstance(p, int):
            return
        rp = _norm(p)
        if rp is None:
            return
        if _blocked(rp):
            raise PermissionError("sandbox: that path is off-limits (only your workspace and the Python install are readable)")
        mode = args[1] if len(args) > 1 else "r"
        flags = args[2] if len(args) > 2 else 0
        if isinstance(mode, str):
            w = any(c in mode for c in "wax+")
        else:
            w = isinstance(flags, int) and bool(flags & (_os.O_WRONLY | _os.O_RDWR | _os.O_CREAT | _os.O_APPEND))
        if w and not _inside(rp, _HOME):
            raise PermissionError("sandbox: writes are only allowed inside your workspace")
    elif ev in _DENY:
        raise PermissionError("sandbox: " + ev + " is blocked. No network or subprocesses inside run_python: "
                              "use the fetch_url/download/pip_install tools; use n_jobs=1 or threads.")
    elif ev in _FS or ev in _LIST:
        p = args[0] if args else "."
        rp = _norm(p if p is not None else ".") if not isinstance(p, int) else None
        if rp is None:
            raise PermissionError("sandbox: blocked " + ev)
        if ev in _LIST:
            if _blocked(rp):
                raise PermissionError("sandbox: that path is off-limits")
        elif not _inside(rp, _HOME):
            raise PermissionError("sandbox: file operations only inside your workspace")
_sys.addaudithook(_hook)
del _hook
_sys.path.insert(0, _os.path.join(_HOME, "skills"))
_sys.path.insert(0, _HOME)
_path = _sys.argv[1]
with open(_path, "r", encoding="utf-8") as _f:
    _src = _f.read()
_sys.argv = [_path]
_g = {"__name__": "__main__", "__file__": _path, "__builtins__": __builtins__}
try:
    exec(compile(_src, _os.path.basename(_path), "exec"), _g)
except SystemExit:
    raise
except BaseException as _e:
    import traceback as _tb
    _t = _e.__traceback__
    while _t is not None and _t.tb_frame.f_code.co_filename != _os.path.basename(_path):
        _t = _t.tb_next
    _tb.print_exception(type(_e), _e, _t if _t is not None else _e.__traceback__)
    _sys.exit(1)
'''


def _clip(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    h = n // 2
    return s[:h] + f"\n...[{len(s) - n} chars omitted]...\n" + s[-h:]


# Audit events the runner refuses. Network and process events can be allowed in config.toml [mind.security];
# opening the user's web browser never can.
NET_EVENTS = ["socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname"]
PROC_EVENTS = ["subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.kill",
               "_winapi.CreateProcess", "os.fork"]
ALWAYS_DENIED = ["webbrowser.open"]


def run(workspace: Path, code: str, timeout: float = 300, max_output: int = 8000, tag: str = "run",
        allow_network: bool = False, allow_subprocess: bool = False) -> dict:
    ws = workspace.resolve()
    (ws / "tmp").mkdir(parents=True, exist_ok=True)
    (ws / "skills").mkdir(parents=True, exist_ok=True)
    runs_dir = ws / ".runs"
    runs_dir.mkdir(exist_ok=True)
    stamp = f"{tag}_{int(time.time() * 1000)}"
    script = runs_dir / f"{stamp}.py"
    script.write_text(code, encoding="utf-8")
    runner = runs_dir / "_runner.py"
    deny = ALWAYS_DENIED + ([] if allow_network else NET_EVENTS) + ([] if allow_subprocess else PROC_EVENTS)
    runner.write_text(RUNNER % {"home": str(ws), "blocked": [str(DATA_DIR), str(RUNS_DIR), str(ROOT / "ouroboros")],
                                "deny": deny}, encoding="utf-8")
    out_p, err_p = runs_dir / f"{stamp}.out", runs_dir / f"{stamp}.err"
    env = clean_env({"TEMP": str(ws / "tmp"), "TMP": str(ws / "tmp"), "PYTHONIOENCODING": "utf-8",
                     "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": str(ws / "tmp" / "mpl"),
                     "USERPROFILE": str(ws), "HOME": str(ws)})
    t0, rc, timed_out = time.time(), -1, False
    with open(out_p, "w", encoding="utf-8") as fo, open(err_p, "w", encoding="utf-8") as fe:
        try:
            p = subprocess.run([str(VENV_PY), "-I", "-X", "utf8", str(runner), str(script)], cwd=ws, env=env,
                               stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, timeout=timeout,
                               creationflags=_NO_WINDOW)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
    out = out_p.read_text(encoding="utf-8", errors="replace")
    err = err_p.read_text(encoding="utf-8", errors="replace")
    for f in (out_p, err_p):
        f.unlink(missing_ok=True)
    if timed_out:
        err += f"\nTimeoutError: run_python exceeded {timeout:.0f}s and was killed"
    return {"ok": rc == 0 and not timed_out, "returncode": rc, "seconds": round(time.time() - t0, 1),
            "stdout": _clip(out, max_output), "stderr": _clip(err, max_output // 2), "script": script.name}


def dir_size_mb(p: Path) -> float:
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e6
