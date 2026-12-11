"""Paths and configuration. This package is the FROZEN core: genomes can never edit or read it."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
SEED_DIR = ROOT / "seed_genome"

DEFAULTS: dict = {
    "llm": {
        # Any Ollama model, or any OpenAI-compatible endpoint (provider = "openai").
        "solver": {"provider": "ollama", "base_url": "http://localhost:11434",
                   "model": "qwen2.5-coder:7b", "num_ctx": 8192, "keep_alive": "30m"},
        "meta": {"provider": "ollama", "base_url": "http://localhost:11434",
                 "model": "qwen2.5-coder:7b", "num_ctx": 8192, "keep_alive": "30m"},
    },
    "tasks": {
        "benchmark": "mbpp",
        "selection_size": 60,   # scored every child; drives the archive
        "screen_size": 15,      # first slice of selection set; cheap early reject
        "test_size": 150,       # HELD-OUT; only used to confirm level-ups, never shown to genomes
        "split_seed": 1337,
    },
    "eval": {
        "parallel": 4,          # concurrent tasks inside the worker (Ollama batches them)
        "task_timeout_s": 240,
        "test_timeout_s": 10,
        "test_parallel": 8,
    },
    "budget": {
        "solve": {"max_calls": 8, "max_output_tokens": 8000, "max_tokens_per_call": 2048, "max_runs": 20},
        "improve": {"max_calls": 6, "max_output_tokens": 16000, "max_tokens_per_call": 4096,
                    "max_runs": 30, "timeout_s": 1500},
    },
    "evolve": {
        "lambda": 10.0,             # parent-selection sharpness (DGM-style)
        "alpha0": "mean",           # sigmoid midpoint; "mean" = mean archive score, or a float
        "screen_margin": 0.15,      # reject child if screen score < parent's - margin
        "test_trigger_margin": 0.03,  # test-eval child if selection score beats level holder by this
        "levelup_p": 0.05,          # paired-bootstrap p-value needed to declare a new level
        "failures_shown": 8,
        "seed": 0,
    },
    "limits": {"max_file_chars": 40000, "max_genome_chars": 80000},
    # ---- v1: the autonomous agent ----
    "mind": {
        "brain": [   # tried in order; on quota exhaustion the next one takes over
            {"name": "gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
             "model": "gemini-2.5-flash", "api_key_env": "GEMINI_API_KEY", "min_interval_s": 6},
            {"name": "groq", "base_url": "https://api.groq.com/openai/v1",
             "model": "openai/gpt-oss-120b", "api_key_env": "GROQ_API_KEY", "min_interval_s": 3},
        ],
        "research_model": "gemini-2.5-flash",
        "temperature": 0.4,
        "practice_steps": 30,
        "exam_steps": 16,
        "exam_every": 4,
        "practice_submissions": 3,
        "workspace_quota_mb": 4000,
        # Limits and security switches (moved out of the code 2026-12-11; these are the values that were hardcoded).
        "limits": {"run_python_timeout_s": 300, "run_python_max_timeout_s": 900, "output_chars": 8000,
                   "download_max_mb": 300, "notes_chars": 6000, "digest_lessons": 25, "digest_episodes": 8},
        "security": {"sandbox_network": False, "sandbox_subprocess": False, "allow_private_ips": False},
        # held-out exam: real OpenML classification datasets the agent may never practice on
        "exam_datasets": [40701, 1461, 1590, 1067, 31, 1494],
        "banned_url_parts": ["bank-marketing", "bank+marketing", "bank-full", "adult.data", "adult.test",
                             "/adult", "kc1", "credit-g", "german.data", "statlog+german", "qsar", "biodeg",
                             "churn"],
    },
}


def _merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v


def load_config(path: str | Path | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path) if path else ROOT / "config.toml"
    if p.exists():
        with open(p, "rb") as f:
            _merge(cfg, tomllib.load(f))
    return cfg
