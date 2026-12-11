"""API keys: process env -> Windows user env (registry, so no restart needed) -> project .env file.

Keys live only in the harness process. They are never passed to the agent's sandbox, written to logs,
or shown to the model.
"""
from __future__ import annotations

import os

from .config import ROOT


def get_key(name: str) -> str:
    if not name:
        return ""
    v = os.environ.get(name, "")
    if v:
        return v.strip()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            v, _ = winreg.QueryValueEx(k, name)
            if v:
                return str(v).strip()
    except (ImportError, OSError):
        pass
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, val = line.partition("=")
                if k.strip() == name:
                    return val.strip().strip('"').strip("'")
    return ""


def secret_values(min_len: int = 12) -> set[str]:
    """Every secret value the harness knows of (.env entries + secret-looking env vars), for outbound leak checks."""
    vals = {v for k, v in os.environ.items() if k in SECRET_ENV_NAMES
            or any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                vals.add(line.partition("=")[2].strip().strip('"').strip("'"))
    return {v for v in vals if len(v) >= min_len}


SECRET_ENV_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY",
                    "ANTHROPIC_API_KEY", "CEREBRAS_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN",
                    "CLAUDE_CODE_MESSAGING_TOKEN", "GITHUB_TOKEN", "GH_TOKEN")


def clean_env(extra: dict | None = None) -> dict:
    """Environment for untrusted subprocesses: no secrets, no tokens."""
    env = {k: v for k, v in os.environ.items()
           if k not in SECRET_ENV_NAMES and not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    if extra:
        env.update(extra)
    return env
