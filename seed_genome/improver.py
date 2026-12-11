"""Generation-0 self-improvement procedure.

The harness calls improve() with this genome's own source, its failures and its edit history.
It asks the LLM for ONE focused change, smoke-tests the rewritten file in the sandbox, feeds any
error back for a fix, and returns the file.

Targets: usually solver.py. Sometimes meta_strategy.md (the guidance this procedure gives the LLM, so the
agent's way of improving itself evolves) and occasionally this file itself.
"""
import ast
import random
import re

FENCE = "`" * 3
TARGET_WEIGHTS = {"solver.py": 0.80, "meta_strategy.md": 0.15, "improver.py": 0.05}
MAX_FAILURES = 5
MAX_ROUNDS = 3
MAX_STRATEGY_CHARS = 4000
CODE_BLOCK = re.compile(r"^" + FENCE + r"[ \t]*(?:[\w+-]+)?[ \t]*\n(.*?)^[ \t]*" + FENCE + r"[ \t]*$", re.S | re.M)

DEFAULT_STRATEGY = "(no meta_strategy.md found)"

# Appended to a proposed solver.py and run in the sandbox with fake tools: catches syntax errors,
# missing helpers / NameErrors and wrong return types before the harness spends a real evaluation on it.
SOLVER_SMOKE = '''

class _FakeTools:
    def __init__(self, tests_pass):
        self.tests_pass, self.calls, self.runs = tests_pass, 0, 0
    @property
    def budget(self):
        return {"calls_left": 8 - self.calls, "output_tokens_left": 8000, "runs_left": 20 - self.runs,
                "seconds_left": 200.0}
    def llm(self, messages, temperature=0.2, max_tokens=1024, seed=None):
        self.calls += 1
        if self.calls > 8:
            raise RuntimeError("LLM call budget exhausted")
        f = "`" * 3
        return "Here you go:\\n" + f + "python\\ndef smoke_sum(a, b):\\n    return a + b\\n" + f + "\\n"
    def run_python(self, code, timeout=10):
        self.runs += 1
        if self.runs > 20:
            raise RuntimeError("run_python budget exhausted")
        if self.tests_pass:
            return {"ok": True, "returncode": 0, "stdout": "", "stderr": "", "timed_out": False, "seconds": 0.01}
        return {"ok": False, "returncode": 1, "stdout": "", "timed_out": False, "seconds": 0.01,
                "stderr": "Traceback (most recent call last):\\n  File \\"solution.py\\", line 3\\nAssertionError"}
    def read_file(self, name):
        if name not in _GENOME_FILES:
            raise FileNotFoundError("genome has no file " + repr(name))
        return _GENOME_FILES[name]
    def log(self, *parts):
        pass

_task = {"id": "smoke/1", "prompt": "Write a function that returns the sum of two numbers.",
         "visible_tests": ["assert smoke_sum(4, 5) == 9"], "setup": ""}
for _passing in (True, False):
    try:
        _out = solve(dict(_task), _FakeTools(_passing))
    except Exception as _e:
        raise AssertionError(("when visible tests pass" if _passing else "when visible tests keep failing")
                             + ", solve() raised " + type(_e).__name__ + ": " + str(_e)
                             + " -- solve() must catch exceptions, respect tools.budget and return its best code")
    assert isinstance(_out, str), "solve() must return a str, got " + type(_out).__name__
    assert "def smoke_sum" in _out, "solve() did not return the code produced by the LLM: " + repr(_out)[:300]
    _ns = {}
    try:
        exec(compile(_out, "returned_code", "exec"), _ns)
    except SyntaxError as _e:
        raise AssertionError("solve() returned text that is not valid Python (markdown fences or prose must be "
                             "stripped; return plain code only): " + repr(_out)[:200])
    assert _ns["smoke_sum"](4, 5) == 9, "the code returned by solve() does not work"
print("SMOKE_OK")
'''

LINT_CALLS = {"open", "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "vars", "globals",
              "locals", "input"}
LINT_MODULES = {"subprocess", "socket", "shutil", "urllib", "requests", "http", "ctypes", "importlib", "pathlib",
                "multiprocessing", "signal", "inspect", "gc", "builtins", "io", "pickle", "tempfile", "glob", "asyncio"}


def _lint(code):
    """Catch the contract's most common hard-rule violations before the harness rejects the child."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError line {e.lineno}: {e.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in LINT_CALLS:
            return (f"line {node.lineno}: calling {node.func.id}() in genome code is forbidden. If you need it to test "
                    "a candidate, put it inside the script string you pass to tools.run_python.")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                if n.split(".")[0] in LINT_MODULES:
                    return f"line {node.lineno}: importing {n} is forbidden in genome code."
    return None


def _improver_smoke(ctx):
    """Smoke test for a rewritten improver.py: run it on a reduced ctx with fake tools, for several seeds."""
    small = dict(ctx)
    small["failures"] = ctx["failures"][:2]
    small["contract"] = ctx["contract"][:400]
    return ("""

class _FakeTools:
    budget = {"calls_left": 6, "output_tokens_left": 16000, "runs_left": 30, "seconds_left": 900.0}
    def __init__(self, source):
        self.source = source
    def llm(self, messages, temperature=0.2, max_tokens=1024, seed=None):
        f = "`" * 3
        text = " ".join(m["content"] if isinstance(m, dict) else str(m) for m in messages) if not isinstance(messages, str) else messages
        name = "improver.py" if "Current improver.py" in text else "solver.py"
        return "SUMMARY: smoke test" + chr(10) + f + "python" + chr(10) + self.source[name] + chr(10) + f + chr(10)
    def run_python(self, code, timeout=10):
        return {"ok": True, "returncode": 0, "stdout": "SMOKE_OK", "stderr": "", "timed_out": False, "seconds": 0.01}
    def read_file(self, name):
        return self.source.get(name, "")
    def log(self, *parts):
        pass

_ctx = """ + repr(small) + """
_good = 0
for _seed in range(4):
    _ctx["seed"] = _seed
    _out = improve(dict(_ctx), _FakeTools(_ctx["source"]))
    if _out is None:
        continue
    assert isinstance(_out, dict) and isinstance(_out.get("files"), dict) and _out["files"], "bad return: " + repr(_out)[:300]
    assert all(isinstance(v, str) for v in _out["files"].values()), "file contents must be str"
    _good += 1
assert _good >= 2, "improve() returned None for most seeds even with a perfect fake LLM"
print("SMOKE_OK")
""")


def _fence(code):
    return FENCE + "python\n" + code + "\n" + FENCE


def _extract_code(text):
    blocks = CODE_BLOCK.findall(text)
    return max(blocks, key=len).strip() if blocks else None


def _summary(text):
    m = re.search(r"SUMMARY:\s*(.+)", text)
    if m:
        return m.group(1).strip()[:300]
    lines = text.strip().splitlines()
    return lines[0][:300] if lines else ""


def _format_failures(failures):
    out = []
    for i, f in enumerate(failures, 1):
        part = [f"### Failure {i}",
                f"Spec: {f['prompt']}",
                f"Visible test: {' | '.join(f['visible_tests'])}",
                "Code returned by solve():",
                _fence((f.get("code") or "<none>")[:1200])]
        if f.get("error"):
            part.append("solve() raised:\n" + f["error"][-600:])
        if f.get("visible_ok"):
            part.append("Visible test PASSED but hidden tests FAILED (wrong on other inputs).")
        else:
            part.append("Visible test FAILED:\n" + (f.get("visible_error") or "")[-500:])
        if f.get("notes"):
            part.append("solve() notes: " + " / ".join(f["notes"])[:400])
        out.append("\n".join(part))
    return "\n\n".join(out)


def _format_history(history):
    if not history:
        return "(no earlier edits in this lineage)"
    return "\n".join(f"- [{h['outcome']}] {h['summary']}" for h in history[-8:])


def _format_archive(archive):
    return "\n".join(f"- {a['id']} score={a['score']:.3f}: {a['summary']}" for a in archive[:6]) or "(empty)"


def _pick_target(rng):
    r, acc = rng.random(), 0.0
    for name, w in TARGET_WEIGHTS.items():
        acc += w
        if r < acc:
            return name
    return "solver.py"


def improve(ctx, tools):
    rng = random.Random(ctx.get("seed", 0))
    src = ctx["source"]
    target = _pick_target(rng)
    if target == "meta_strategy.md" and "meta_strategy.md" not in src:
        target = "solver.py"
    strategy = src.get("meta_strategy.md", DEFAULT_STRATEGY)
    st = ctx["stats"]
    stats = (f"score={st['score']:.3f} on {st['n']} tasks; avg LLM calls/task={st['avg_calls']}; "
             f"avg output tokens/task={st['avg_out_tokens']}; crashes={st['crashes']}; empty outputs={st['empty']}; "
             f"passed visible but failed hidden={st['visible_pass_hidden_fail']}")
    failures = ctx["failures"][:MAX_FAILURES]
    history = _format_history(ctx.get("history"))
    archive = _format_archive(ctx.get("archive", []))

    if target == "meta_strategy.md":
        file_rules = ("Output the COMPLETE new meta_strategy.md inside ONE code block tagged markdown, at most "
                      f"{MAX_STRATEGY_CHARS} characters. Never write three backticks inside it.")
        prompt = ("You are improving the self-improvement strategy of an autonomous AI coding agent.\n"
                  "meta_strategy.md below is the guidance the agent gives an LLM each time it edits its own solver. "
                  "Edits are accepted only if they keep or raise the score on hidden tests.\n\n"
                  f"## Current meta_strategy.md\n{FENCE}markdown\n{strategy}\n{FENCE}\n\n"
                  f"## Current solver.py (context)\n{_fence(src['solver.py'])}\n\n## Performance\n{stats}\n\n"
                  f"## Edit history in this lineage (evidence of what works)\n{history}\n\n"
                  f"## Best genomes so far\n{archive}\n\n"
                  "## Your job\nRewrite meta_strategy.md so future solver edits are more likely to be accepted and to "
                  "raise the score: keep advice that led to accepted edits, drop or correct advice behind rejected "
                  "ones, add concrete lessons from the history. Be specific and short.\n"
                  f"{file_rules}\n\nReply format: first line `SUMMARY: <one sentence>`, then the code block.")
    else:
        file_rules = (f"Output the COMPLETE new {target} in ONE python code block: every import, constant and helper "
                      "function it uses must be included (nothing is kept from the old file). Never write three "
                      "backticks literally inside the code; use FENCE = \"`\" * 3 as the current file does.")
        if target == "solver.py":
            job = (f"## Strategy guidance\n{strategy}\n\n## Your job\n"
                   "1. Diagnose the most common failure pattern in 2-4 sentences.\n"
                   "2. Make ONE focused change to solver.py that fixes it without breaking what already works. "
                   "The change must alter WHAT CODE solve() RETURNS in the failing cases (logging alone changes "
                   "nothing). Do not repeat an idea the history shows was rejected or made things worse.\n"
                   f"3. {file_rules} Keep `def solve(task, tools)`; it must return plain Python code (a str, no "
                   "markdown) and must never raise.")
            body = (f"## Current solver.py\n{_fence(src['solver.py'])}\n\n"
                    f"## Performance\n{stats}\n\n## Sample failures\n{_format_failures(failures)}")
        else:
            job = ("## Your job\nimprover.py is the procedure that proposes edits to this agent. Make ONE change "
                   "that makes it better at producing accepted, score-improving edits.\n"
                   f"{file_rules} Keep `def improve(ctx, tools)` and its return format.")
            body = (f"## Current improver.py\n{_fence(src['improver.py'])}\n\n## Performance\n{stats}")
        prompt = (f"You are improving an autonomous AI coding agent by editing its own source code.\n\n"
                  f"{ctx['contract']}\n\n{body}\n\n## Edit history in this lineage\n{history}\n\n"
                  f"## Best genomes so far (all lineages)\n{archive}\n\n{job}\n\n"
                  "Reply format: first line `SUMMARY: <one sentence describing the change>`, "
                  "then the diagnosis, then the code block.")

    messages = [{"role": "user", "content": prompt}]
    summary = ""
    for rnd in range(MAX_ROUNDS):
        reply = tools.llm(messages, temperature=0.7 if rnd == 0 else 0.3, max_tokens=4096)
        summary = summary or _summary(reply)
        code = _extract_code(reply)
        problem = _check(target, code, ctx, tools)
        if problem is None:
            return {"files": {target: code + ("\n" if target.endswith(".md") else "")},
                    "summary": f"[{target}] {summary}"}
        tools.log(f"round {rnd + 1} ({target}): {problem[:300]}")
        # keep the context small: original prompt + last reply + the error
        messages = [messages[0], {"role": "assistant", "content": reply},
                    {"role": "user", "content": problem + f"\n\nFix it. {file_rules}"}]
    return None


def _check(target, code, ctx, tools):
    """Return None if the proposed file looks safe to submit, else a description of the problem."""
    if target == "meta_strategy.md":
        if not code or len(code) < 50:
            return "Your reply did not contain the new meta_strategy.md in one code block."
        if len(code) > MAX_STRATEGY_CHARS:
            return f"meta_strategy.md is {len(code)} characters; the limit is {MAX_STRATEGY_CHARS}."
        if FENCE in code:
            return "meta_strategy.md must not contain three backticks."
        return None
    required = "def solve(" if target == "solver.py" else "def improve("
    if not code or required not in code:
        return f"Your reply did not contain the complete {target} (with `{required}`) in one python code block."
    lint = _lint(code)
    if lint:
        return "Your file breaks a hard rule: " + lint
    if target == "solver.py":
        files = {k: v for k, v in ctx["source"].items()}
        files["solver.py"] = code
        smoke = "\n_GENOME_FILES = " + repr(files) + "\n" + SOLVER_SMOKE
    else:
        smoke = _improver_smoke(ctx)
    r = tools.run_python(code + "\n" + smoke, timeout=20)
    if "SMOKE_OK" in r["stdout"]:
        return None
    return "A smoke test of your file (fake tools, trivial task) failed:\n" + (r["stderr"] or r["stdout"] or "no output")[-1500:]
