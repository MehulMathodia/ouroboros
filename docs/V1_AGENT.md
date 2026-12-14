# v1: the autonomous agent (`python -m ouroboros live`)

> **Final status (2026-12-12, after 52 episodes and 12 exams): Level 0.** The mean of the last 3 exams is
> **−1.09 ± 1.48 points** (1 standard error) relative to its no-learning baseline (the birth exam plus 4 control
> exams taken with memory wiped). That is indistinguishable from zero: across about 2 days of self-directed practice,
> the agent did not measurably improve itself. The day-1 numbers below were the state at the time; the run's
> `REPORT.md` (in `runs/mind/`, not in the repo) has the full exam history.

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
- *The owner's rules:* $0 spend. No human approval steps in the agent loop. The owner's Kaggle account is reserved
  for competitions: `forge/kmain.py` refuses to run unless `OUROBOROS_ALLOW_KAGGLE_MAIN=1` is set for a specific run.
- *Protecting the machine and keys (Claude's design, enforced in code):* all internet access is GET-only through
  harness tools; no network or subprocesses inside `run_python`; private/local network addresses are blocked; pip
  installs binary wheels only (a source build would run `setup.py` outside the sandbox). Inside `run_python` it can
  read only its workspace and the Python installation (not `.env`, not the owner's files), and any tool call containing an
  API key is refused. These are Python audit hooks: guard rails, not a hard security boundary (guide, section 6).
- *Measurement integrity (Claude's design, enforced in code):* it can't touch the judge, the exam data, its logs or
  the kill switch (`python -m ouroboros stop --run mind`, or a `runs/<name>/STOP` file). Without this, "level" means nothing.
- *Proposed by Claude, confirmed by the owner (2026-12-11):* it may not acquire money, accounts, credentials or compute.
  (Proposed but struck by the owner: no contacting people, no copying itself, no use of the owner's browser. Striking them changed
  no capability: the agent has no tool for any of them today. Adding such a tool is now a design choice, not a rule.)

Inside those walls it decides everything.

```powershell
python -m ouroboros live --run mind --hours 8     # live: exam first, then self-directed episodes + periodic exams
python -m ouroboros exam --run mind               # examine now
python -m ouroboros mind-status --run mind        # print REPORT.md
python -m ouroboros models                        # which models your keys can use
python -m ouroboros baselines                     # stronger reference models on the exam splits (AutoGluon etc.)
```

## First day (2026-12-10, run `mind`, 04:21–14:47)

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
