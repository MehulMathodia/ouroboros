# Ouroboros

Can a small model get better by practising on its own work? This repo holds two experiments on that question,
run on $0 of compute (an 8 GB laptop GPU and the free Colab T4):

- **v2, the forge:** a small code model trains on its own solutions (expert iteration). **Result: it reliably
  improves on what it practises. At 1.5B the gain transfers to an unseen benchmark, but training on unchecked
  solutions transfers too.**
- **v1, an autonomous ML agent:** it picks its own goals, keeps notes and writes its own tools, and is examined
  against memory-wiped copies of itself. **Result: no measurable self-improvement (Level 0).**

![Pass rate change vs base model per self-training round](docs/figures/v2_results.png)

## v2 result: self-training a code model

Each round: sample 8 solutions per practice problem (MBPP 511–974), keep only the ones that pass all tests in a
sandbox, LoRA fine-tune the base model on them, repeat for 3 rounds. Exams: greedy pass@1 on MBPP-test (500
problems) and HumanEval (164), never trained on. Model: Qwen2.5-Coder-Instruct. The ablation trains round 1 on the
same number of *unchecked* samples.

| Model | Practised on | Seeds | Gain on what it practised | Gain on HumanEval (transfer) | Unchecked-training ablation (round 1) |
|---|---|---|---|---|---|
| 0.5B (local GPU) | MBPP | 3 | **+3.8 to +4.4 pts** (32.8% → 36.6–37.2%), p = 0.010 | none (−1.2 to +1.2) | +0 on MBPP; checked beat it in 3 of 3 seeds |
| 0.5B (local GPU) | KodCode (992 varied problems) | 2 | **+4.0 to +5.4 pts** (41.6% → 45.6–47.0%), p = 0.033 | none (MBPP none either) | *hurt* KodCode (−2.7, −3.4 pts); exploratory |
| 1.5B (Colab T4) | MBPP | 2 | **+3.6 to +3.8 pts** (51.4% → 55.0–55.2%), p = 0.007 | **+6.7 pts** (69.5% → 76.2%, both seeds), p = 0.003 | transfers too (+8/−3, +9/−0 problems) |
| 0.5B (Colab T4) | MBPP | 1 | +2.0 pts at round 3 (p = 0.11; +3.6 at round 2) | **no** by the pre-registered test (+3.0 pts, p = 0.20) | −2.2 on MBPP (checked beat it by +32/−7 problems); rose on HumanEval |

p-values: one-sided exact McNemar on paired per-problem results, combined over seeds as 2 × min p (the seeds share
the same base-model exam, so they aren't independent). Full tables, per-round numbers and every pre-registered
hypothesis with its verdict: [docs/V2_FORGE.md](docs/V2_FORGE.md).

**What this shows**
- Training on its own checked solutions improves a small code model on the distribution it practises on. This held
  across 2 model sizes and 2 practice pools: the round-3 score rose in all 8 runs, clearly when seeds are combined
  (the single 0.5B run on Colab was weaker: +2.0 points, p = 0.11). The confirming runs were pre-registered.
- At 0.5B nothing transfers, and the checking matters: unchecked training gave nothing on MBPP and made KodCode worse.
- At 1.5B the gain carries over to HumanEval: 12–14 more problems solved out of 164. In seed 0, 11 of the 12 newly
  solved problems were wrong answers that became right, not formatting fixes. The same 0.5B setup on the same
  hardware didn't transfer significantly, which points to model size.

**What it doesn't show**
- **That the checker causes the transfer.** At 1.5B, one round of training on *unchecked* samples also raised
  HumanEval. Why is not shown; a likely candidate is that fine-tuning on its own outputs brings out ability the
  model already has rather than teaching new skill.
- **Anything new about the method.** Expert iteration on code is established (STaR, ReST-EM). This is a small,
  carefully controlled replication with an ablation, not a new technique.
- **Large or general effects.** Gains are 4–7 points on public benchmarks the models may have seen in pretraining
  (not checked), with 2–3 seeds per setting.
- **That the hardware setup plays no part.** The 1.5B runs also used different hardware and precision (Colab T4,
  vLLM, fp16) than the local 0.5B runs. A pre-registered control ran the 0.5B model on the T4 setup: no significant
  HumanEval transfer (+3.0 points, p = 0.20), so by the rule fixed in advance the transfer goes with model size.
  But that 0.5B model did drift up on HumanEval, so a smaller contribution from the setup isn't ruled out (one seed).

**How it was kept honest**
- Hypotheses and decision rules were committed to git before each run (for example `dc9a50e`, `cf29b00`). Git
  timestamps are self-reported, and the first replication's hypotheses were written before the run but committed
  after it; the first commit message says so.
- Per-problem paired tests instead of comparing percentages; an ablation that trains on unchecked samples; fresh
  seeds for confirmation; negative results reported (no transfer at 0.5B, the KodCode transfer hypothesis failed).
- Per-problem results for every run are in [docs/results/v2_passbits.json](docs/results/v2_passbits.json).
  `python scripts/results.py check` recomputes every round-3-vs-base test from them (standard library only).

## v1 result: an autonomous agent that didn't improve itself

An LLM agent (free Gemini/Gemma API tiers) with a fixed mission: get better at tabular ML. It chooses its own goal
each episode, searches the web, installs libraries, practises on OpenML datasets and saves tested code as skills it
carries into later episodes. Every few episodes it takes an exam on 6 datasets it can never practise on. Its
"level" counts only the gain over **control exams**: the same exam taken by the same model with its memory wiped.

After 52 episodes and 12 exams: **Level 0, −1.09 ± 1.48 points** over the no-learning baseline (5 memory-wiped
runs). It built 17 skills and recorded 48 lessons, but its exam scores didn't rise. One real, narrow effect: a
lesson about `class_weight='balanced'` lifted the adult dataset from +0.1 to +3.9–4.9 points in every later exam.
Without the memory-wiped controls, its raw exam scores (mostly +4 to +6 points over a default model) would have
looked like self-improvement. Details: [docs/V1_AGENT.md](docs/V1_AGENT.md).

v0, an earlier prototype that rewrote its own scaffold code, also stayed at Level 0:
[docs/V0_SCAFFOLD.md](docs/V0_SCAFFOLD.md).

## Run it

```powershell
# v2 on a local CUDA GPU (8 GB is enough for 0.5B): needs torch, transformers, peft
python -m ouroboros.forge --run my_run --seed 0
# report with paired tests: runs/forge/my_run/REPORT.md

# v2 on a free Colab or Kaggle T4: open notebooks/forge_portable.ipynb, set the options cell, run all
# (it carries its own code and installs vLLM)

python scripts/results.py check                     # re-check the published tests (stdlib only)
python scripts/make_figure.py                       # rebuild the figure (matplotlib)

# v1: keys for free LLM tiers in .env (never committed, never shown to the agent)
python -m ouroboros live --run mind --hours 8
python -m ouroboros stop --run mind
```

## Repository

```
ouroboros/forge/    v2: data, sandboxed verifier, sampling + LoRA training (local and T4 backends), loop, stats
ouroboros/mind/     v1: agent loop, tools, sandbox, memory, exams, judge
ouroboros/          v0 harness and shared code
notebooks/          self-contained Colab/Kaggle notebook for v2
docs/               V2_FORGE.md (all v2 results), V1_AGENT.md, V0_SCAFFOLD.md, LEARNING_GUIDE.md, results/, figures/
scripts/            results export/check, figure, Windows run management
```

[docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) explains every part of the system and the 33 bugs hit along the
way, with what each taught. Built with Claude Code as an AI pair programmer; commits are co-authored accordingly.
