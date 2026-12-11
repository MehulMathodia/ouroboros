"""CLI.

  python -m ouroboros run    [--run NAME] [--iterations N] [--hours H] [--config FILE] [--new-config]
  python -m ouroboros status [--run NAME]
  python -m ouroboros stop   [--run NAME]
  python -m ouroboros eval   --genome DIR [--split screen|selection|test]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import RUNS_DIR, load_config


def _log_to(path: Path):
    def log(msg: str):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":     # os.kill(pid, 0) would send CTRL_C_EVENT on Windows
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259             # STILL_ACTIVE
    import os
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _take_lock(run_dir: Path) -> Path:
    """One live/exam process per run: two would overwrite each other's state.json."""
    import os
    lock = run_dir / "LOCK"
    if lock.exists():
        try:
            pid = int(lock.read_text().split()[0])
        except (ValueError, IndexError, OSError):
            pid = 0
        if pid and pid != os.getpid() and _pid_alive(pid):
            sys.exit(f"run '{run_dir.name}' is already live (pid {pid}). Stop it first: python -m ouroboros stop --run {run_dir.name}")
    lock.write_text(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return lock


def _check_backend(cfg: dict) -> None:
    from . import llm
    for role in ("solver", "meta"):
        ep = cfg["llm"][role]
        try:
            llm.chat(ep, [{"role": "user", "content": "Reply with: ok"}], max_tokens=8, timeout=300)
        except llm.LLMError as e:
            sys.exit(f"[{role}] LLM backend not usable ({ep['model']} @ {ep['base_url']}): {e}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="ouroboros")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", default="main")
    r.add_argument("--iterations", type=int, default=0, help="0 = unlimited")
    r.add_argument("--hours", type=float, default=0, help="0 = unlimited")
    r.add_argument("--config", default=None)
    r.add_argument("--new-config", action="store_true", help="resume with current config.toml instead of the run's snapshot")
    s = sub.add_parser("status")
    s.add_argument("--run", default="main")
    k = sub.add_parser("stop")
    k.add_argument("--run", default="main")
    e = sub.add_parser("eval")
    e.add_argument("--genome", required=True)
    e.add_argument("--split", default="screen", choices=["screen", "selection", "test"])
    e.add_argument("--config", default=None)
    lv = sub.add_parser("live", help="v1: let the autonomous agent live (practice episodes + exams)")
    lv.add_argument("--run", default="mind")
    lv.add_argument("--hours", type=float, default=0)
    lv.add_argument("--episodes", type=int, default=0, help="practice episodes this session (0 = unlimited)")
    lv.add_argument("--config", default=None)
    ex = sub.add_parser("exam", help="v1: run an exam now")
    ex.add_argument("--run", default="mind")
    ex.add_argument("--config", default=None)
    ms = sub.add_parser("mind-status")
    ms.add_argument("--run", default="mind")
    md = sub.add_parser("models", help="list models your API keys can use")
    bl = sub.add_parser("baselines", help="score stronger reference models on the exam splits")
    bl.add_argument("--time", type=int, default=300, help="AutoGluon seconds per dataset")
    a = ap.parse_args(argv)

    if a.cmd in ("live", "exam"):
        from .mind.life import Life
        cfg = load_config(a.config)
        (RUNS_DIR / a.run).mkdir(parents=True, exist_ok=True)
        lock = _take_lock(RUNS_DIR / a.run)
        (RUNS_DIR / a.run / "STOP").unlink(missing_ok=True)
        try:
            life = Life(a.run, cfg, _log_to(RUNS_DIR / a.run / "life.log"))
            try:
                if a.cmd == "live":
                    life.live(hours=a.hours, max_episodes=a.episodes)
                else:
                    life.exam()
                    life.save()
            except KeyboardInterrupt:
                life.save()
                print("\n[life] interrupted; state saved.")
        finally:
            lock.unlink(missing_ok=True)
        return
    if a.cmd == "mind-status":
        p = RUNS_DIR / a.run / "REPORT.md"
        print(p.read_text(encoding="utf-8") if p.exists() else f"no report at {p}")
        return
    if a.cmd == "baselines":
        from .mind.baselines import compute
        compute(a.time)
        return
    if a.cmd == "models":
        from .mind.models import show
        show(load_config())
        return

    if a.cmd == "run":
        from .evolve import Run
        cfg = load_config(a.config)
        run = Run(a.run, cfg, use_new_config=a.new_config)
        (run.dir / "STOP").unlink(missing_ok=True)
        _check_backend(run.cfg)
        try:
            run.run(a.iterations, a.hours, _log_to(run.dir / "run.log"))
        except KeyboardInterrupt:
            print("\n[run] interrupted; state saved after the last completed iteration.")
    elif a.cmd == "status":
        p = RUNS_DIR / a.run / "REPORT.md"
        print(p.read_text(encoding="utf-8") if p.exists() else f"no report at {p}")
    elif a.cmd == "stop":
        d = RUNS_DIR / a.run
        d.mkdir(parents=True, exist_ok=True)
        (d / "STOP").write_text("stop\n")
        print(f"STOP written; the run halts after its current iteration ({d / 'STOP'})")
    elif a.cmd == "eval":
        from . import evaluator
        from .genome import build_memo_index, static_check
        from .tasks import splits
        cfg = load_config(a.config)
        sp = splits(cfg)
        gd = Path(a.genome)
        static_check(gd, build_memo_index(sp["all"]))
        t0 = time.time()
        recs, fatal = evaluator.evaluate(gd, sp[a.split], cfg)
        summ = evaluator.summarize(recs)
        if fatal:
            print("worker problem:", fatal)
        for rec in recs:
            if not rec["passed"]:
                print(f"FAIL {rec['id']}: {(rec.get('error') or rec.get('visible_error') or 'hidden tests failed')[-200:]!r}")
        print(json.dumps(summ, indent=1))
        print(f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
