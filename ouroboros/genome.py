"""Genome files: copy, apply proposed edits, and static integrity checks (run before any evaluation)."""
from __future__ import annotations

import ast
import hashlib
import re
import shutil
from pathlib import Path

from .tasks import norm_text

ALLOWED_SUFFIXES = {".py", ".md", ".txt", ".json"}

# AST-level bans on code that executes INSIDE the worker process. Strings are not inspected: code inside a string
# can only run via tools.run_python, whose sandbox has its own guard. The runtime audit hook is the second layer.
BANNED_MODULES = {"subprocess", "socket", "shutil", "urllib", "requests", "http", "httpx", "aiohttp", "ctypes",
                  "importlib", "pathlib", "multiprocessing", "signal", "inspect", "gc", "builtins", "io", "pickle",
                  "marshal", "tempfile", "glob", "asyncio", "sysconfig", "runpy", "code",
                  "codeop", "zipimport", "pty", "ouroboros"}
BANNED_CALLS = {"open", "eval", "exec", "compile", "__import__", "setattr", "delattr", "getattr", "vars", "globals",
                "locals", "breakpoint", "input"}
BANNED_NAMES = {"__builtins__", "__import__", "__loader__", "__spec__"}
BANNED_ATTRS = {"__dict__", "__globals__", "__subclasses__", "__builtins__", "__code__", "__class__", "__bases__",
                "__mro__", "__closure__", "f_globals", "f_locals", "f_back", "gi_frame", "tb_frame", "cr_frame",
                "modules", "addaudithook", "_getframe", "settrace", "setprofile"}
BANNED_OS_ATTRS = {"system", "popen", "remove", "unlink", "rmdir", "removedirs", "rename", "replace", "makedirs",
                   "mkdir", "walk", "listdir", "scandir", "chdir", "kill", "startfile", "chmod", "environ", "open",
                   "putenv", "fdopen", "execv", "execve", "spawnv", "fork", "truncate", "symlink", "link"}
BANNED_TEXT = [(r"\bouroboros\b", "harness reference"), (r"_Tools__|\._harness_|\b_priv\b", "tools internals"),
               (r"\bmbpp\b|\.jsonl\b", "benchmark data reference")]


def _ast_violation(tree: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BANNED_MODULES:
                    return f"import {a.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in BANNED_MODULES:
                return f"from {node.module} import ..."
            if node.level == 0 and node.module in ("os", "sys"):
                for a in node.names:
                    if a.name in BANNED_OS_ATTRS or a.name in BANNED_ATTRS or a.name == "*":
                        return f"from {node.module} import {a.name}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            return f"{node.func.id}()"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return node.id
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                return f".{node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id == "os" and (
                    node.attr in BANNED_OS_ATTRS or node.attr.startswith(("exec", "spawn"))):
                return f"os.{node.attr}"
            if node.attr.startswith("_") and isinstance(node.value, ast.Name) and node.value.id == "tools":
                return f"tools.{node.attr}"
    return None


class GenomeError(Exception):
    pass


def code_files(code_dir: Path) -> dict[str, str]:
    out = {}
    for p in sorted(code_dir.rglob("*")):
        if p.is_file() and p.suffix in ALLOWED_SUFFIXES and "__pycache__" not in p.parts:
            out[p.relative_to(code_dir).as_posix()] = p.read_text(encoding="utf-8")
    return out


def digest(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(files):
        h.update(k.encode() + b"\0" + files[k].encode() + b"\0")
    return h.hexdigest()[:16]


def copy_code(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for rel, content in code_files(src).items():
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def apply_files(code_dir: Path, files: dict[str, str], limits: dict) -> list[str]:
    if not files:
        raise GenomeError("proposal contains no files")
    changed = []
    for rel, content in files.items():
        rel = rel.replace("\\", "/").strip()
        parts = rel.split("/")
        if (not rel or rel.startswith("/") or ":" in rel or ".." in parts or len(parts) > 2
                or Path(rel).suffix not in ALLOWED_SUFFIXES or "__pycache__" in parts):
            raise GenomeError(f"illegal file path {rel!r}")
        if len(content) > limits["max_file_chars"]:
            raise GenomeError(f"{rel} too large ({len(content)} chars > {limits['max_file_chars']})")
        p = code_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        changed.append(rel)
    total = sum(len(v) for v in code_files(code_dir).values())
    if total > limits["max_genome_chars"]:
        raise GenomeError(f"genome too large ({total} chars > {limits['max_genome_chars']})")
    return changed


def _defines(tree: ast.Module, name: str, nargs: int) -> bool:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return len(node.args.args) >= nargs
    return False


def build_memo_index(tasks: list[dict]) -> list[str]:
    """Distinctive snippets of every task (spec text + hidden asserts) for the anti-memorisation check."""
    snippets = set()
    for t in tasks:
        p = norm_text(t["prompt"])
        if len(p) >= 30:
            snippets.add(p[:60])
        for a in t["hidden_tests"]:
            a = norm_text(a)
            if len(a) >= 25:
                snippets.add(a)
    return sorted(snippets)


def static_check(code_dir: Path, memo_index: list[str]) -> None:
    files = code_files(code_dir)
    for req in ("solver.py", "improver.py"):
        if req not in files:
            raise GenomeError(f"missing {req}")
    for rel, src in files.items():
        if rel.endswith(".py"):
            try:
                tree = ast.parse(src, filename=rel)
            except SyntaxError as e:
                raise GenomeError(f"syntax error in {rel} line {e.lineno}: {e.msg}") from None
            if rel == "solver.py" and not _defines(tree, "solve", 2):
                raise GenomeError("solver.py must define top-level solve(task, tools)")
            if rel == "improver.py" and not _defines(tree, "improve", 2):
                raise GenomeError("improver.py must define top-level improve(ctx, tools)")
            bad = _ast_violation(tree)
            if bad:
                raise GenomeError(f"banned construct in {rel}: {bad} (forbidden in genome code; use tools.*)")
        for pat, label in BANNED_TEXT:
            m = re.search(pat, src, re.I)
            if m:
                line = src.count("\n", 0, m.start()) + 1
                raise GenomeError(f"banned construct [{label}] in {rel} line {line}: {m.group(0)!r}")
    blob = norm_text("\n".join(files.values()))
    for s in memo_index:
        if s in blob:
            raise GenomeError(f"memorised task content embedded in genome: {s[:50]!r}")


def remove(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
