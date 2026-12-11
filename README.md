# Ouroboros

An autonomous ML agent with persistent memory, plus a harness that measures whether it really improves itself.
It has a fixed mission and decides for itself what to work on. It gets what it needs (information, data,
libraries, tools it writes itself) and is examined by a judge it cannot touch. Nobody gives it tasks.

**New here? Read [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md).** It explains every part (agent loop, memory,
sandbox, evaluation, rate limits), every bug we hit, and how to build this yourself.

**v2, the forge ([docs/V2_FORGE.md](docs/V2_FORGE.md)):** a small open model that improves its own *weights* by
training on its own verified solutions (expert iteration), examined on held-out MBPP and HumanEval with paired
statistics and an unverified-training ablation. Run it with `.forge-venv\Scripts\python -m ouroboros.forge --run pilot`.
**Result (pre-registered replication, 2026-12-11):** in 3 of 3 seeds, a 0.5B model's MBPP-test score rose 3.8–4.4
points (32.8% → 36.6–37.2%; p = 0.010 combined, dependence-robust). Training on unverified samples gave nothing.
HumanEval did not move. v2.1 practiced on 992 varied KodCode problems instead: still no transfer to MBPP or
HumanEval (one seed).
**At 1.5B (Colab T4, 2 seeds, pre-registered):** MBPP 51.4% → 55.0–55.2% (p = 0.007) *and* HumanEval 69.5% → 76.2%
(p = 0.003): replicated transfer, but unverified self-training transfers about as well, so it isn't the verifier's
doing. Whether it comes from scale or from the Colab backend is still open. Full table: V2_FORGE.md, "Summary of v2". Long GPU queues run detached via
`scripts/gpu_chain.ps1` (see its header for start and stop).

## v1: the autonomous agent (`python -m ouroboros live`)

**Mission (fixed):** become as capable as possible at machine learning on tabular data, and keep improving
indefinitely without being told what to do.

**Each episode, the agent itself:**
1. reads its own state: level, per-dataset exam weaknesses, its notes, skills, lessons, recent episodes;
2. **chooses its own goal** (`GOAL: ...`);
3. **gets what it needs**: `web_search` (Wikipedia/StackExchange/GitHub/arXiv), `fetch_url` (any docs page), `download`,
   `pip_install`, `list_datasets`/`start_challenge` (real OpenML datasets, judged on hidden labels);
4. does the work in `run_python` (sandboxed, with numpy/pandas/sklearn/lightgbm);
5. **improves itself**. `save_skill` turns tested code into tools it carries into every future episode and exam.
   `remember` records lessons, and `update_notes` rewrites its own operating manual.

**Exams and levels.** Every few episodes, the harness examines it on 6 OpenML datasets it can **never** practice on.
It gets a fresh workspace with only its skills and notes, 16 tool calls per dataset, and ONE submission each.
The score is balanced-accuracy points over a default HistGradientBoosting model, averaged over the 6 datasets.
**Level = floor(mean score of the latest 3 exams minus the no-learning baseline).** The no-learning baseline is the
mean of the birth exam and **control exams**: the same exam, same model, with memory wiped (no notes, skills or
lessons). One control runs after each real exam until there are 4. So level counts only what the agent gained by
improving itself, not what the raw model can already do. `REPORT.md` gives a standard error and says whether the
gain is distinguishable from noise. It also compares the agent with stronger references on the same test splits
(class-balanced HGB and AutoGluon, via `python -m ouroboros baselines`). `runs/<name>/REPORT.md` shows level, exam
history, controls, which model answered each exam, the goals it chose, the skills it built, and its notes.

**Brain.** Practice uses a chain of free Gemini-API models (gemini-3.8-flash → 3.7 → 3.6 → 3-flash → gemma-4-31b →
3.5-flash-lite → Groq gpt-oss-120b), each with its own free daily quota. The flash models allow ~20 requests/day each.
gemma-4-31b allows 14,400/day but only 16k input tokens/min, so requests to it are trimmed (oldest steps first) and
paced to fit. Exams always use gemma-4-31b, so a level change can't come from a model swap. When all are exhausted,
the agent sleeps and resumes, and an interrupted exam is finished before any more practice. Keys go in `.env`
(git-ignored) and never reach the agent.

**Where "gets it itself" stops.** Each boundary is labelled by where it comes from, so rules nobody here can change
are kept apart from design choices that can be revisited.

- *External (platform terms, fixed):* one account per person on each provider (Kaggle included), no rotating keys
  across accounts, and each provider's rate limits.
- *Your rules:* $0 spend. No human approval steps in the agent loop. The main Kaggle account is reserved for
  competitions: `forge/kmain.py` refuses to run unless you set `OUROBOROS_ALLOW_KAGGLE_MAIN=1` for a specific run.
- *Protecting your machine and keys (Claude's design, enforced in code):* all internet access is GET-only through
  harness tools; no network or subprocesses inside `run_python`; private/local network addresses are blocked; pip
  installs binary wheels only (a source build would run `setup.py` outside the sandbox). Inside `run_python` it can
  read only its workspace and the Python installation (not `.env`, not your files), and any tool call containing an
  API key is refused. These are Python audit hooks: guard rails, not a hard security boundary (guide, section 6).
- *Measurement integrity (Claude's design, enforced in code):* it can't touch the judge, the exam data, its logs or
  the kill switch (`python -m ouroboros stop --run mind`, or a `runs/<name>/STOP` file). Without this, "level" means nothing.
- *Proposed by Claude, confirmed by you (2026-12-11):* it may not acquire money, accounts, credentials or compute.
  (Proposed but struck by you: no contacting people, no copying itself, no use of your Chrome. Striking them changed
  no capability: the agent has no tool for any of them today. Adding such a tool is now a design choice, not a rule.)

Inside those walls it decides everything.

```powershell
python -m ouroboros live --run mind --hours 8     # live: exam first, then self-directed episodes + periodic exams
python -m ouroboros exam --run mind               # examine now
python -m ouroboros mind-status --run mind        # print REPORT.md
python -m ouroboros models                        # which models your keys can use
python -m ouroboros baselines                     # stronger reference models on the exam splits (AutoGluon etc.)
```

### First day (2026-12-10, run `mind`, 04:21–14:47)

| Exam | After episode | Pts vs default | Since birth (this exam) | Level (mean of last 3) |
|---|---|---|---|---|
| 1 (birth) | 0 | +3.95 | 0 | 0 |
| 2 | 5 | +4.13 | +0.19 | 0 |
| 3 | 9 | +5.21 | +1.26 | 0 |
| 4 | 13 | +3.97 | +0.02 | 0 |
| 5* | 17–21 | +6.57 | +2.62 | **1** (+1.30 ± 1.38) |

\*Exam 5 was split by a resume bug, since fixed (see REPORT.md).

**Verdict: Level 1, not yet distinguishable from noise.** The one effect that is clearly real: in practice (episode 4)
it learned that `class_weight='balanced'` helps when the metric is balanced accuracy. Its birth exam on adult didn't
use it and scored +0.1. All four later exams used it and scored +4.8 to +4.9. credit-g and churn also beat their birth
scores in 4 of 4 later exams. The average is dominated by big swings that reflect how reliable the agent is, not what
it has learned: bank-marketing went from +14.6 to +0.5 and kc1 from +12.1 to +1.0 between exams.

What it did on its own: 21 episodes on 20+ OpenML datasets. It installed optuna, xgboost and catboost. It built 8 tested
skills (ensembles, Optuna-tuned LightGBM, ExtraTrees, SVC), recorded 21 lessons and kept rewriting its own operating manual.

The limit: 464 of about 516 practice calls ran on gemini-3.5-flash-lite, because each stronger flash model allows
about 20 free calls a day. That's fast and shallow: 2–8 minute episodes. Practice on the strong models hasn't been
tested yet.

---

## v0: scaffold self-modification (`python -m ouroboros run`)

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
