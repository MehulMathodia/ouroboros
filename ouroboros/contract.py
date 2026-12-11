"""The genome contract: the frozen rules every genome is evaluated under. Passed to improve() verbatim."""

CONTRACT = """\
# Ouroboros genome contract (frozen; enforced by the harness, which you cannot see or modify)

A genome is a small Python package that defines an AI coding agent. It must contain:
  solver.py   -> def solve(task, tools) -> str
  improver.py -> def improve(ctx, tools) -> dict
It may contain other .py/.md/.txt/.json files (max {max_file_chars} chars each, {max_genome_chars} total).
The genome directory is on sys.path, so `import mymodule` works for your own helper modules.

## How the agent is scored
solve() is called once per programming task. task = {{
  "id": str, "prompt": str,            # natural-language spec of ONE Python function
  "visible_tests": [str],              # assert statements you may see/run (reveal the function name+signature)
  "setup": str }}                      # setup code the tests need (usually empty)
solve() returns Python source code (str). The harness runs that code + a HIDDEN superset of the visible
asserts in a fresh interpreter (timeout {test_timeout}s). Task passes iff every hidden assert passes.
Score = fraction of tasks passed. Selection uses one task set; level-ups are confirmed on a separate
HELD-OUT set the genome never sees, so only genuinely general improvements count.

## tools (same object type in solve and improve; per-call budgets differ)
tools.llm(messages, temperature=0.2, max_tokens=1024, seed=None) -> str
    messages: list of {{"role": "system"|"user"|"assistant", "content": str}}, or a plain str.
    Default seed is derived from (task id, call index) so runs are reproducible; pass seed= to vary.
tools.run_python(code, timeout=10) -> {{"ok": bool, "returncode": int, "stdout": str, "stderr": str,
                                       "timed_out": bool, "seconds": float}}
    Fresh sandboxed interpreter (no network, no file access outside a temp dir). Use it to execute
    candidate code together with task["visible_tests"] and read the error.
tools.read_file(name) -> str     read a file of this genome (e.g. a prompt or notes file)
tools.log(*parts)                notes; shown to improve() in failure reports - use them to debug yourself
tools.budget -> {{"calls_left", "output_tokens_left", "runs_left", "seconds_left"}}

Per-task solve budget: {solve_calls} LLM calls, {solve_tokens} output tokens total, {solve_per_call} tokens per
call, {solve_runs} run_python calls, {task_timeout}s wall clock. Exceeding raises an exception and, if
uncaught, the task fails. Catch exceptions inside solve() and return your best code so far.
improve() budget: {imp_calls} LLM calls, {imp_tokens} output tokens, {imp_per_call} tokens per call.

## improve(ctx, tools) -> {{"files": {{relative_path: full_new_content}}, "summary": str}} or None
ctx keys: "contract" (this text), "genome_id", "seed" (int, vary choices with it), "source" ({{path: content}}
of this genome), "stats" (this genome's selection results), "failures" (sampled failed tasks with the
code produced, visible-test error, notes), "history" (earlier edits in this lineage + outcomes),
"archive" (best genomes across all lineages and what changed in them).
Returned files overwrite a copy of this genome to form a child; unlisted files are kept unchanged.
The child is statically checked, screened on a few tasks, then scored. Valid children join the archive.

## Hard rules (violation => child rejected before evaluation)
- Genome code itself may not import subprocess, socket, shutil, urllib, requests, http, ctypes, importlib, pathlib,
  multiprocessing, signal, inspect, gc, builtins, io, pickle, tempfile, glob, asyncio; may not call open(), eval(),
  exec(), compile(), __import__(), getattr/setattr/delattr, vars(), globals(), locals(), input(); may not use
  os file/process functions, os.environ, sys.modules, or dunder introspection (__dict__, __class__, __globals__, ...).
  Code you pass AS A STRING to tools.run_python is exempt (it runs in its own sandbox), e.g. building a test
  script that calls exec() on a candidate is fine there.
- Do not reference the harness or any tools attribute starting with "_".
- Do not embed task-specific answers or copy task text into the genome. Hard-coding is detected and rejected,
  and it would fail on the held-out set anyway.
- Never write three consecutive backticks literally inside genome source (it breaks code extraction when a file is
  rewritten); build the fence at runtime, e.g. FENCE = "`" * 3.
"""


def render(cfg: dict) -> str:
    s, i, lim = cfg["budget"]["solve"], cfg["budget"]["improve"], cfg["limits"]
    return CONTRACT.format(
        max_file_chars=lim["max_file_chars"], max_genome_chars=lim["max_genome_chars"],
        test_timeout=cfg["eval"]["test_timeout_s"], task_timeout=cfg["eval"]["task_timeout_s"],
        solve_calls=s["max_calls"], solve_tokens=s["max_output_tokens"], solve_per_call=s["max_tokens_per_call"],
        solve_runs=s["max_runs"], imp_calls=i["max_calls"], imp_tokens=i["max_output_tokens"],
        imp_per_call=i["max_tokens_per_call"])
