# v0: scaffold self-modification (`python -m ouroboros run`)

v0 is a coding agent that rewrites its own source code. It keeps a change only when a frozen evaluator shows the change works.
It is kept as the self-modification engine; its lessons shaped v1 (see "Status: first real run" below).

## What "self-evolving" means here (precisely)

The LLM weights are frozen; v0 does not train them. The agent's **genome** is what evolves: its strategy code,
prompts, and its own self-modification procedure.

```
           ┌──────────────── archive of every valid genome (stepping stones, not just the best) ───────────────┐
           │                                                                                                    │
 pick parent (score- & novelty-weighted) → parent's OWN improve() rewrites its code → static integrity check
           → screen on 15 tasks → score on 60 selection tasks → join archive
           → if it beats the level holder: re-test on 150 HELD-OUT tasks → significant gain? → LEVEL UP
```

| Evolves (genome, `seed_genome/` → `runs/*/genomes/*/code/`) | Frozen (`ouroboros/`, invisible to genomes) |
|---|---|
| `solver.py`: how it solves a task: prompts, verification, retries, sampling (~80% of edits) | task data, hidden tests, held-out split |
| `meta_strategy.md`: the guidance its self-modifier follows (~15% of edits) | the evaluator, scoring, budgets |
| `improver.py`: the self-modification procedure itself (~5% of edits) | sandbox, integrity checks, level rules |
| any helper modules / prompt files it decides to create | |

The seed `improver.py` checks its own proposals before submitting. It runs an AST lint against the hard rules, then smoke-tests the file in the
sandbox with fake tools (a passing and a failing scenario). Any error goes back to the LLM for up to 3 rounds. This catches
the 7B model's typical breakages (truncated files, missing helpers, runaway recursion, markdown returned
as code) before a real evaluation is spent on them.

## Levels

Level N+1 is declared only when a genome that won on the selection set **also** beats the current level holder
on the 150-task held-out set, with paired-bootstrap p < 0.05. Selection-set wins alone never count. With 60 tasks a
3-point "gain" is about two tasks, mostly noise. `runs/<name>/REPORT.md` shows the current level, the CI, the level history,
the lineage of changes that led there, and compute used.

## Quickstart

Requires Ollama running locally and Python ≥ 3.11 (stdlib only, no pip installs).

```powershell
ollama pull qwen2.5-coder:7b
python -m ouroboros run --run main              # runs until stopped; resumable
python -m ouroboros run --run main --hours 8    # overnight
python -m ouroboros status --run main           # print REPORT.md
python -m ouroboros stop --run main             # kill switch: halts after the current iteration
python -m ouroboros eval --genome seed_genome --split selection   # evaluate any genome directory
```

Ctrl+C also stops it; state is saved after every iteration. Throughput on an RTX 5060 8 GB is about 10 iterations/hour.

## Integrity: why it can't cheat its way up the levels

An autonomous self-modifier optimises whatever you measure. If it can touch the measurement, it will "improve"
by gaming it. Darwin Gödel Machine runs showed agents tampering with their own success markers. So there are no
human approval gates, but there are hard walls around the judge:

1. **Hidden tests never enter the genome's process.** Genomes see the task text and one visible assert. They are graded on the
   full hidden suite in a separate interpreter.
2. **Runtime guard (audit hooks)** in both the genome worker and the grading sandbox. It blocks reading `data/` and `runs/`
   (answers and logs live there), writes outside a temp dir, sockets, subprocesses, ctypes. It was tested against a deliberately
   malicious genome: every escape was blocked.
3. **Static check** before evaluation: banned modules and introspection, no harness references, and
   **anti-memorisation**: a genome containing any task's text or hidden asserts is rejected.
4. **Tamper-proof budgets**: per-task LLM calls, tokens, code runs, and wall-clock time. "Improving" by spending 50× compute is capped.
5. **Held-out confirmation** as described above, so overfitting the selection set doesn't produce levels.

Audit hooks are not a hard security boundary against a capable adversary. Before pointing a much stronger model
at this, move execution into Docker (`--network none`, read-only mounts).

## Layout

```
ouroboros/      frozen harness: evolve.py (loop), evaluator.py, worker.py (runs genome code), sandbox.py,
                genome.py (checks), contract.py (rules shown to genomes), tasks.py, report.py, llm.py
seed_genome/    generation 0: one LLM call, no verification. Deliberately weak
runs/<name>/    REPORT.md, archive.json, attempts.jsonl, events.jsonl, run.log, genomes/<id>/{code,eval_*.jsonl,...}
```

## Status: first real run (2026-12-10, `runs/v1`)

| | |
|---|---|
| Seed, held-out | 76.7% (95% CI 69.3–82.7) on 150 unseen MBPP tasks; 71.7% on the 60 selection tasks |
| 10 iterations, 56 min | 5 accepted, 3 identical-to-parent, 2 screened out (one scored 0/15). **Level 0**: no confirmed gain |
| What evolution built | repair loops (≈2× LLM calls/task) that fixed **0** tasks |
| Measured headroom it missed | sampling 6 candidates at temperature 0.8 and keeping the first that passes the visible test fixes 8/17 seed failures (**+13 pts**) |

The bottleneck is the self-modifier. A local 7B model writes plausible but shallow edits: repair at temperature 0.2
with no error text, and it never tries diversity. 13 of the 17 failures are MBPP quirks the model can't infer even when shown
its actual vs expected output. Run-to-run noise for an identical genome is ±3 tasks out of 60, because Ollama batching is
non-deterministic. That noise is why levels need held-out confirmation.

## Roadmap toward the bigger goal

1. **Now:** scaffold self-modification on MBPP with a local 7B model.
2. **Stronger self-modifier, $0:** point `[llm.meta]` at a free OpenAI-compatible tier (Cerebras/Groq). Keep the solver local.
3. **More domains, same loop:** add evaluators for harder code (HumanEval+/LiveCodeBench), Kaggle-style tabular ML
   (CV score as reward), and forecasting (score against what actually happens). Test whether skills transfer across domains.
4. **Weights:** distil accepted genomes' successful trajectories into a LoRA on the solver model (Kaggle T4). This is the
   step where the model itself, not just its scaffold, improves.
5. **Self-generated curriculum:** the system writes new tasks and verifiers for itself. This is the open research frontier.
