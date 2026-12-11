"""Run the Kaggle CLI as the user's MAIN account only.

This wrapper passes one explicitly chosen token file (OUROBOROS_KAGGLE_TOKEN_FILE) and points the client at an
empty config folder, so it never picks up other credentials found on the machine.
Kaggle's terms allow one account per person.
The token is passed through the environment of the child process only; it is never printed or written elsewhere.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ..config import ROOT

MAIN_TOKEN_FILE = Path(os.environ.get("OUROBOROS_KAGGLE_TOKEN_FILE", Path.home() / ".kaggle" / "access_token.main"))
CFG_DIR = ROOT / ".kaggle-cfg"          # empty on purpose (git-ignored)


def _env() -> dict:
    if os.environ.get("OUROBOROS_ALLOW_KAGGLE_MAIN") != "1":
        raise RuntimeError("The main Kaggle account is reserved for competitions (user's decision, 2026-12-10). "
                           "Set OUROBOROS_ALLOW_KAGGLE_MAIN=1 only if the user explicitly allows it for a run.")
    token = MAIN_TOKEN_FILE.read_text(encoding="utf-8").strip()
    CFG_DIR.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
    env.update({"KAGGLE_API_TOKEN": token, "KAGGLE_CONFIG_DIR": str(CFG_DIR), "PYTHONIOENCODING": "utf-8"})
    return env


def kaggle(*args: str, timeout: float = 600) -> subprocess.CompletedProcess:
    exe = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "kaggle.cli"]
    return subprocess.run(cmd + list(args), env=_env(), capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")


if __name__ == "__main__":
    p = kaggle(*sys.argv[1:])
    print(p.stdout[-4000:], p.stderr[-2000:])
