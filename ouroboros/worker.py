"""Subprocess that executes genome code (solve / improve). Launched by the evaluator; never imported by genomes.

Genome code runs under an in-process audit hook: it cannot read the benchmark data or the run archive,
cannot write outside a temp dir, cannot open sockets or spawn processes. The Tools methods temporarily
lift the guard for their own (harness-controlled) I/O via a thread-local privilege flag.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import llm, sandbox
from .config import DATA_DIR, RUNS_DIR

_priv = threading.local()


class _Privileged:
    def __enter__(self):
        self.prev = getattr(_priv, "on", False)
        _priv.on = True

    def __exit__(self, *exc):
        _priv.on = self.prev


class BudgetExceeded(RuntimeError):
    pass


def _n(p) -> str | None:
    try:
        return os.path.normcase(os.path.abspath(os.fsdecode(p)))
    except Exception:
        return None


def _inside(rp: str, base: str) -> bool:
    return rp == base or rp.startswith(base.rstrip(os.sep) + os.sep)


def _install_guard(code_dir: str, tmp_dir: str) -> None:
    blocked = [_n(DATA_DIR), _n(RUNS_DIR)]
    genome, tmp = _n(code_dir), _n(tmp_dir)
    # Reads are an ALLOWLIST (same design as the v1 sandbox): the genome, the temp dir, the Python installation
    # (imports) and Windows system files. Before 2026-12-11 only data/ and runs/ were blocked, so .env was readable.
    read_ok = [_n(p) for p in (code_dir, tmp_dir, sys.prefix, sys.base_prefix, os.environ.get("SystemRoot", r"C:\Windows"))]
    read_ok += [os.path.normcase(os.path.realpath(p)) for p in read_ok]      # 8.3 short names vs long names

    def readable(rp: str) -> bool:
        if any(_inside(rp, a) for a in read_ok):
            return True
        try:
            return any(_inside(os.path.normcase(os.path.realpath(rp)), a) for a in read_ok)
        except Exception:
            return False
    deny = {"socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
            "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
            "os.kill", "_winapi.CreateProcess"}
    fs = {"os.remove", "os.rmdir", "os.rename", "shutil.rmtree", "os.chmod", "os.truncate", "os.mkdir",
          "shutil.move", "shutil.copyfile", "os.symlink", "os.link"}
    listing = {"os.listdir", "os.scandir", "glob.glob", "os.walk"}

    def hook(ev, args):
        if getattr(_priv, "on", False):
            return
        if ev == "open":
            p = args[0] if args else None
            if p is None or isinstance(p, int):
                return
            rp = _n(p)
            if rp is None:
                return
            mode = args[1] if len(args) > 1 else "r"
            flags = args[2] if len(args) > 2 else 0
            if isinstance(mode, str):
                w = any(c in mode for c in "wax+")
            else:
                w = isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
            if _inside(rp, genome):
                if w:
                    raise PermissionError("guard: genome files are read-only at runtime")
                return
            if any(_inside(rp, b) for b in blocked) or not readable(rp):
                raise PermissionError("guard: access denied")
            if w and not _inside(rp, tmp):
                raise PermissionError("guard: write denied outside temp dir")
        elif ev in deny:
            raise PermissionError(f"guard: blocked {ev}; use tools.run_python / tools.llm")
        elif ev == "ctypes.dlopen":
            raise PermissionError("sandbox: ctypes/native libraries are unavailable (numpy, pandas etc. cannot be used); write pure Python")
        elif ev in fs or ev in listing:
            p = args[0] if args else "."
            rp = _n(p if p is not None else ".") if not isinstance(p, int) else None
            if rp is None:
                raise PermissionError(f"guard: blocked {ev}")
            if ev in listing:
                if (any(_inside(rp, b) for b in blocked) and not _inside(rp, genome)) or not readable(rp):
                    raise PermissionError(f"guard: blocked {ev}")
            elif not _inside(rp, tmp):
                raise PermissionError(f"guard: blocked {ev}")

    sys.addaudithook(hook)


class Tools:
    """The only interface a genome has to the outside world."""

    def __init__(self, endpoint: dict, budget: dict, deadline: float, code_dir: str, key: str):
        self.__endpoint = endpoint
        self.__budget = budget
        self.__deadline = deadline
        self.__code_dir = os.path.abspath(code_dir)
        self.__key = key
        self.__lock = threading.Lock()
        self.__u = {"calls": 0, "runs": 0, "in_tokens": 0, "out_tokens": 0}
        self.__notes: list[str] = []

    @property
    def budget(self) -> dict:
        b, u = self.__budget, self.__u
        return {"calls_left": b["max_calls"] - u["calls"],
                "output_tokens_left": b["max_output_tokens"] - u["out_tokens"],
                "runs_left": b["max_runs"] - u["runs"],
                "seconds_left": round(self.__deadline - time.time(), 1)}

    def llm(self, messages, temperature: float = 0.2, max_tokens: int = 1024, seed: int | None = None) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
        b, u = self.__budget, self.__u
        with self.__lock:
            if u["calls"] >= b["max_calls"]:
                raise BudgetExceeded("LLM call budget exhausted")
            left = b["max_output_tokens"] - u["out_tokens"]
            if left <= 0:
                raise BudgetExceeded("output token budget exhausted")
            if time.time() > self.__deadline:
                raise BudgetExceeded("time budget exhausted")
            idx = u["calls"]
            u["calls"] += 1
        mt = max(16, min(int(max_tokens), left, b["max_tokens_per_call"]))
        if seed is None:
            seed = int(hashlib.md5(f"{self.__key}:{idx}".encode()).hexdigest()[:7], 16)
        with _Privileged():
            text, tin, tout = llm.chat(self.__endpoint, msgs, temperature=float(temperature), max_tokens=mt,
                                       seed=int(seed), timeout=max(30.0, self.__deadline - time.time()))
        with self.__lock:
            u["in_tokens"] += tin
            u["out_tokens"] += tout
        return text

    def run_python(self, code: str, timeout: float = 10) -> dict:
        u = self.__u
        with self.__lock:
            if u["runs"] >= self.__budget["max_runs"]:
                raise BudgetExceeded("run_python budget exhausted")
            if time.time() > self.__deadline:
                raise BudgetExceeded("time budget exhausted")
            u["runs"] += 1
        t = max(1.0, min(float(timeout), 30.0, self.__deadline - time.time()))
        with _Privileged():
            return sandbox.run_code(str(code), timeout=t)

    def read_file(self, name: str) -> str:
        p = os.path.abspath(os.path.join(self.__code_dir, name))
        if not _inside(os.path.normcase(p), os.path.normcase(self.__code_dir)):
            raise PermissionError("read_file: only genome files are readable")
        with _Privileged():
            with open(p, encoding="utf-8") as f:
                return f.read()

    def log(self, *parts) -> None:
        if len(self.__notes) < 40:
            self.__notes.append(" ".join(str(p) for p in parts)[:500])

    def _harness_usage(self) -> dict:
        return dict(self.__u)

    def _harness_notes(self) -> list[str]:
        return list(self.__notes)


def _load(code_dir: str, filename: str, modname: str):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(code_dir, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        req = json.load(f)
    sys.dont_write_bytecode = True
    code_dir, out_path, mode = req["code_dir"], req["out_path"], req["mode"]
    tmp_dir = os.getcwd()
    write_lock = threading.Lock()

    def emit(rec: dict) -> None:
        with write_lock, _Privileged():
            with open(out_path, "a", encoding="utf-8") as fo:
                fo.write(json.dumps(rec) + "\n")
                fo.flush()

    _install_guard(code_dir, tmp_dir)
    sys.path.insert(0, code_dir)
    try:
        with _Privileged():
            mod = _load(code_dir, "solver.py" if mode == "solve" else "improver.py",
                        "solver" if mode == "solve" else "improver")
    except BaseException:
        emit({"fatal": "failed to import genome:\n" + traceback.format_exc(limit=8)[-3000:]})
        return

    if mode == "solve":
        bud, timeout = req["budget"], req["task_timeout_s"]

        def run_one(task: dict) -> None:
            t0 = time.time()
            tools = Tools(req["endpoint"], bud, t0 + timeout, code_dir, task["id"])
            code, err = None, None
            try:
                out = mod.solve(dict(task), tools)
                if isinstance(out, str):
                    code = out
                else:
                    err = f"solve() returned {type(out).__name__}, expected str"
            except BaseException:
                err = traceback.format_exc(limit=6)[-2500:]
            emit({"id": task["id"], "code": code, "error": err, "notes": tools._harness_notes(),
                  "seconds": round(time.time() - t0, 2), **tools._harness_usage()})

        with ThreadPoolExecutor(max_workers=req["parallel"]) as ex:
            list(ex.map(run_one, req["tasks"]))
    else:
        bud = req["budget"]
        t0 = time.time()
        tools = Tools(req["endpoint"], bud, t0 + bud["timeout_s"], code_dir, f"improve:{req['ctx'].get('seed')}")
        rec = {"files": None, "summary": "", "error": None}
        try:
            out = mod.improve(req["ctx"], tools)
            if out is None:
                rec["error"] = "improve() returned None (no proposal)"
            elif not isinstance(out, dict) or not isinstance(out.get("files"), dict):
                rec["error"] = "improve() must return {'files': {path: content}, 'summary': str}"
            else:
                files = {str(k): v for k, v in out["files"].items()}
                bad = [k for k, v in files.items() if not isinstance(v, str)]
                if bad:
                    rec["error"] = f"non-string file contents for {bad}"
                else:
                    rec["files"], rec["summary"] = files, str(out.get("summary", ""))[:500]
        except BaseException:
            rec["error"] = traceback.format_exc(limit=6)[-2500:]
        rec.update(tools._harness_usage(), notes=tools._harness_notes(), seconds=round(time.time() - t0, 2))
        emit(rec)


if __name__ == "__main__":
    main()
