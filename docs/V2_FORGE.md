# Ouroboros v2: the forge (a model that trains itself on its own verified work)

v1 improved only its *notes*; the model underneath never changed. v2 changes the model's **weights**. A small
open model practices, a verifier keeps only its correct solutions, the model is fine-tuned on them, and the
improved model practices again. This is the core loop behind self-improving reasoning models (STaR, ReST-EM,
expert iteration), run at a scale your laptop can afford.

## The idea in one picture

```
            +--------------------------------------------------------------+
            |                                                              |
            v                                                              |
   model M_t --sample k=8 solutions per practice problem--> 3,712 attempts |
                                                              |            |
                                     verifier (sandbox, ALL tests)          |
                                                              |            |
                                  keep correct ones (<=4 unique/problem)    |
                                                              |            |
                          LoRA fine-tune the BASE model on them --> M_t+1 --+
                                                              |
                         exam: greedy pass@1 on 664 problems never trained on
```

Why it can work: sampling 8 times finds correct solutions to problems the model usually gets wrong with one
attempt. Training on those makes the right answer more likely on the first try. That is *amortizing search into
weights*. The verifier is what makes it trustworthy: the model never learns from its own wrong answers.

## Why a verifier is the whole game

v1 showed that measuring improvement is the hard part. Code has a property most domains lack: **a perfect, free,
unlimited judge.** Run the program and check the tests. AlphaZero had the same thing (game rules), and it's why
self-improvement works in games, math and code before anywhere else.

Our verifier (`forge/verify.py`):
- runs each program in a fresh Python with a timeout and the same audit-hook allowlist as the v1 sandbox;
- counts a solution as correct only if **all** tests pass. The model sees one test, the verifier checks three,
  so hardcoding the visible answer fails;
- was validated before use: all 464 practice reference solutions and all 164 HumanEval references pass. It
  blocks reading the answer file and kills infinite loops.

## Files

| File | What it does |
|---|---|
| `forge/data.py` | MBPP practice pool (task 511–974, 464 problems), MBPP exam (11–510, 500), HumanEval exam (164). Prompts and the program the verifier runs |
| `forge/verify.py` | Sandboxed parallel test runner; `extract_code()` (the same for every model, so format quirks don't decide comparisons) |
| `forge/model.py` | Load model (+LoRA), batched sampling, LoRA training (loss on response tokens only) |
| `forge/loop.py` | The loop, the ablation, paired statistics, REPORT.md |

Run: `.forge-venv\Scripts\python -m ouroboros.forge --run pilot`. Output: `runs/forge/pilot/REPORT.md`, plus every
sample and exam answer as JSONL.

## How the result is kept honest

1. **Held-out exams.** The model trains only on MBPP 511–974. It's examined on MBPP 11–510 and on HumanEval, a
   different benchmark, to check that gains transfer.
2. **Paired comparison.** Every exam problem is compared between the new model and the base model:
   "fixed" (fail→pass) and "broken" (pass→fail). An exact McNemar test gives a p-value. This is far more
   sensitive than comparing two percentages, because it removes problem-difficulty noise.
3. **Ablation: the verifier vs. "just fine-tuning on yourself".** In round 1 we also train on the same number of
   *unverified* samples. If that helps as much, the gain is not from learning correct programs.
4. **Failure categories.** Each failure is labelled `wrong_name`, `syntax_error`, `wrong_answer`,
   `runtime_error` or `timeout`. Fine-tuning can raise scores just by teaching the model to name the function as
   the test expects. That's format learning, and the table exposes it.
5. **Training from the base model each round** (ReST-EM style), so errors don't compound through a chain of
   fine-tunes.

## What can go wrong (look for these in the results)

- **Format learning masquerading as skill.** Watch `wrong_name` shrink while `wrong_answer` stays flat.
- **Plateau.** Published results usually gain most in round 1–2, then flatten as the model only re-learns
  problems it could already solve sometimes.
- **Collapse / narrowing.** Training only on its own outputs can reduce diversity, so later rounds solve fewer
  practice problems at least once.
- **Contamination.** MBPP and HumanEval are public; the base model may have seen them. This inflates absolute
  scores, not the paired improvement.
- **Seed noise.** One training seed per round. A small gain could flip with another seed. Repeat with 2–3 seeds
  before claiming anything.

## Pilot result (2026-12-10, run `pilot`, Qwen2.5-Coder-0.5B-Instruct, local RTX 5060, about 2.3 hours)

| Model | MBPP-test (500) | vs base (paired) | HumanEval (164) | vs base (paired) |
|---|---|---|---|---|
| base | 32.8% | - | 57.3% | - |
| round 1, **unverified** (ablation) | 32.8% | +25 / −25, p = 1.00 | 55.5% | +8 / −11, p = 0.65 |
| round 1 | 34.6% | +31 / −22, p = 0.27 | 59.1% | +11 / −8, p = 0.65 |
| round 2 | 35.6% | +45 / −31, p = 0.14 | 58.5% | +13 / −11, p = 0.84 |
| round 3 | **37.0%** | **+50 / −29, p = 0.024** | 56.7% | +13 / −14, p = 1.00 |

Practice problems solved at least once: 273 → 282 → 287 of 464 (newly solved per round: +9, then +5).

**What this shows**
- On the MBPP exam, the model's own weights got better: +4.2 points after 3 rounds, rising every round.
  Training on *unverified* samples gave exactly zero. The verifier is the ingredient that makes it work.
- The gain is real programming, not format. `wrong_name` and `syntax_error` were rare from the start.

**What it does not show**
- **No transfer.** HumanEval stayed flat (57.3% → 56.7%). The model got better at MBPP-style problems, the
  distribution it practiced on, not at programming in general.
- **Not conclusive.** p = 0.024 is one of 8 tests run on these results. After a multiple-comparison correction
  (Bonferroni, 8 tests: threshold about 0.006) it is not significant. The steady round-by-round rise is more
  convincing than any single p-value, but it's still one training seed.
- **Plateauing.** Newly solved practice problems shrank (+9, +5), the usual pattern for this method.

**To make it conclusive:** 3 training seeds per round; a larger model (1.5B–3B on a Kaggle T4); a broader practice
pool than MBPP, so transfer has a chance; and the success criterion written down **before** the run, e.g. "MBPP
gain with p < 0.01 across seeds and HumanEval not worse".

## Pre-registered replication (written 2026-12-10 22:30, BEFORE seeds 1 and 2 were run)

The pilot (seed 0) generated the hypothesis, so it doesn't count as confirmation. Two fresh runs repeat the
**exact same protocol** with seeds 1 and 2 (`runs/forge/rep_s1`, `runs/forge/rep_s2`). Different seeds mean
different practice samples, training order and LoRA initialization. Base-model exams are greedy, so they're
identical across seeds.

**Primary hypothesis (H1): verified self-training improves the in-distribution exam.**
Holds only if BOTH:
1. In each fresh seed, the round-3 model has a positive net paired gain over base on MBPP-test
   (fixed > broken); and
2. Fisher's method combining the two seeds' one-sided McNemar p-values gives **p < 0.05**.

**Secondary hypothesis (H2): the verifier is the active ingredient.**
In both fresh seeds, round-1 verified beats round-1 unverified on MBPP-test (more problems passed).

**Exploratory (no claim either way):** HumanEval change; practice coverage per round; failure categories.

**Decision rule, fixed in advance:**
- H1 holds → "replicated: verified self-training improved a 0.5B model's own weights on in-distribution coding
  problems (MBPP), across seeds."
- H1 fails → "not replicated: the pilot's gain is not distinguishable from seed noise."
- Either way, HumanEval transfer is reported, not claimed.

Results go in `runs/forge/SUMMARY.md` (`python -m ouroboros.forge.summary`).

## Replication result (2026-12-11): H1 and H2 hold

| Seed | MBPP-test, base → round 3 | fixed / broken | one-sided p | Round 1: verified vs unverified (MBPP passes) | HumanEval, base → round 3 |
|---|---|---|---|---|---|
| rep_s1 (1) | 32.8% → 36.6% | 48 / 29 | 0.020 | 174 vs 161 | 57.3% → 58.5% |
| rep_s2 (2) | 32.8% → 37.2% | 45 / 23 | 0.005 | 185 vs 164 | 57.3% → 56.1% |
| pilot (0), not part of the test | 32.8% → 37.0% | 50 / 29 | 0.012 | 173 vs 164 | 57.3% → 56.7% |

Fisher's method over the two fresh seeds: p = 0.001. By the rule fixed in advance: **replicated: verified
self-training improved a 0.5B model's own weights on in-distribution coding problems (MBPP), across seeds.**

**What it shows:** in all 3 seeds, training on its own *verified* solutions raised the model's MBPP-test score by
3.8 to 4.4 points, and training on the same number of *unverified* samples did not (round 1: −0.6 to 0 points).

**What it does not show, or shows only weakly**
- **The Fisher p overstates the evidence.** Fisher's method assumes independent p-values. Both seeds are compared
  with the same base-model answers on the same 500 problems, so they aren't fully independent. A combination that
  is valid under any dependence (Bonferroni: 2 × the smaller p) gives **p = 0.010**, still below 0.05. Each seed is
  also below 0.05 on its own. Quote 0.010, not 0.001.
- **No transfer.** HumanEval is flat in all 3 seeds (56.1–58.5% vs 57.3%). The model got better at MBPP-style
  problems, not at programming in general. That is what v2.1 tests.
- **"Rises every round" did not replicate.** rep_s2 went 37.0% → 34.4% → 37.2%: most of its gain came in round 1.
  Round-to-round noise is about ±2 points, so rounds 2–3 add little that can be distinguished from noise.
- **H2 is weaker than H1.** Its pre-registered rule was only "more problems passed". An exploratory paired test of
  round-1 verified vs unverified gives one-sided p = 0.13 (pilot), 0.043 (rep_s1) and 0.003 (rep_s2): the right
  direction every time, but convincing in one seed only.
- **Modest effect, small model:** 33% → 37% on one benchmark family. MBPP is public, so contamination may inflate
  absolute scores (not the paired gain, which compares the same model before and after).
- **The pre-registration is self-attested.** The project has no git history, so nothing timestamps the hypotheses
  independently of the results. Before the next pre-registration: `git init` and commit the hypotheses first.

## v2.1: broad practice, to test transfer (queued after the replication)

The pilot improved MBPP but not HumanEval. The obvious suspect: every practice problem was MBPP-style. v2.1 keeps
everything else fixed and swaps the practice pool for **992 varied KodCode problems** (LeetCode, Codeforces, APPS,
TACO, algorithms, data structures, ...; `forge/kodcode.py`, `forge/loop_kod.py`):

- **Standard library only** (9,661 of 10,000), like MBPP.
- **Decontaminated:** 230 problems dropped for sharing ≥ 50% of an exam problem's word 5-grams with MBPP-test or
  HumanEval. Without this, a "transfer" gain could just be exam questions leaking in through the practice pool.
- **Checked with real pytest** in the same sandbox. Validated on all 1,300 selected problems: 1,290 reference
  solutions pass, and the 10 whose own reference fails are excluded.
- **Three exams:** MBPP-test and HumanEval (both now out-of-distribution) plus 298 held-out KodCode problems
  (in-distribution).
- k = 4 samples per problem (992 × 4 ≈ 4,000 attempts, the same budget as the pilot's 464 × 8).

What would count as transfer: HumanEval and MBPP rise along with KodCode-held-out. If only KodCode-held-out rises,
self-training learns its practice distribution and nothing broader.

Two engineering lessons from building it, both added to the guide's bug table:
- **Windows 8.3 short paths.** The temp folder came back as `C:\Users\MEHULM~1\...` while pytest opened files
  under the long name, so the sandbox's "is this inside the workspace?" string check failed for every file. Fix:
  compare `os.path.realpath()` of both.
- **Dataset quirks.** About 15% of KodCode test files assume the function is already in scope and skip
  `from solution import ...`. Validating reference solutions first caught it, as it caught MBPP's broken references.

## v2.1 result (2026-12-11, one seed, exploratory): no transfer

| Exam | base | round 1, unverified | round 1 | round 2 | round 3 (vs base, paired) |
|---|---|---|---|---|---|
| KodCode held-out (298, practice distribution) | 41.6% | 38.9% | 44.6% | 47.0% | 45.6% (+33/−21, p = 0.13) |
| MBPP-test (500) | 32.8% | 32.4% | 33.4% | 32.8% | 33.2% (+33/−31, p = 0.90) |
| HumanEval (164) | 57.3% | 52.4% | 58.5% | 59.1% | 56.7% (+12/−13, p = 1.00) |

Practice problems solved at least once: 531 → 567 → 607 of 992 (sample pass rate 33% → 40% → 45%).

**Reading, by the criterion written before the run** ("if only KodCode-held-out rises, self-training learns its
practice distribution and nothing broader"): that is what happened, and even the KodCode gain is not significant at
round 3. Round 2's p = 0.04 is the best of three uncorrected looks, so it doesn't count.

**Together with the MBPP replication:** at 0.5B, verified self-training improves the distribution it practices on
(MBPP, 3 of 3 seeds; KodCode, a similar ~4-point trend but n.s. with 298 problems), and nothing measurably
transfers to other benchmarks, whether the practice pool is narrow (MBPP) or broad (KodCode).

**Not shown:** one seed only; a bigger model (1.5B+) might transfer where 0.5B doesn't; the held-out KodCode set
is small (298), so a real 3-4 point gain needs more problems or seeds to detect.

**An unexplained cost:** round-2/3 training ran about 2.7× slower than round 1, even on AC after the relaunch.
Untested hypothesis: in the daytime, desktop apps held ~2.6 GB of the 8 GB of VRAM, and Windows' CUDA "sysmem
fallback" silently spills overflow to system RAM. To test: watch `nvidia-smi` memory during training, or set
"CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" for python.exe (NVIDIA Control Panel), which turns a
silent slowdown into an out-of-memory error.

## Pre-registered: next two experiments (written 2026-12-11 23:29 IST, committed to git BEFORE either run started)

**A. Does the effect scale, and does a bigger model transfer?** Run `colab_mbpp_Qwen2.5-Coder-1.5B-Instruct_s0`:
Qwen2.5-Coder-**1.5B**-Instruct, the pilot's protocol (MBPP practice 464 × k = 8, 3 rounds, unverified ablation at
round 1, training from the base model each round), on a free Colab T4 with the T4 backend (`model_t4.py`: vLLM fp16
sampling, fp16 LoRA training). One seed.
- **H3 (in-distribution):** round 3 vs base on MBPP-test: net gain > 0 and one-sided exact McNemar p < 0.05.
- **H4 (transfer):** round 3 vs base on HumanEval: net gain > 0 and one-sided p < 0.05.
- **H5 (verifier):** round-1 verified passes more MBPP-test problems than round-1 unverified.
- Decision: one seed, so a pass is reported as "suggestive at 1.5B", never "replicated". Absolute scores are not
  comparable with the 0.5B runs (different model and backend); only the paired comparisons within the run count.

**B. Second seed for v2.1.** Run `kod_s1`: the exact kod_s0 protocol, seed 1, same practice pool and held-out set
(the split is fixed by seed 0). Local GPU.
- **H6 (primary, fresh seed only):** round 3 vs base on KodCode held-out: net gain > 0 and one-sided p < 0.05.
- **H7 (transfer):** round 3 vs base on HumanEval, and on MBPP-test: one-sided p < 0.05 for either counts as
  transfer *only* if the same exam also has a positive net gain in kod_s0.
- Secondary, both seeds: combined one-sided p = 2 × min(p_s0, p_s1) (valid under dependence; Fisher is not, see
  above). kod_s0 is already known, so only H6/H7 on the fresh seed are confirmatory.

## Result A (2026-12-12): at 1.5B, a gain that transfers (one seed, pre-registered)

Run `colab_mbpp_Qwen2.5-Coder-1.5B-Instruct_s0` on a free Colab T4, 18:05–19:32 UTC (87 minutes). Results:
`runs/forge/colab_15b/`.

| Model | MBPP-test (500) | vs base: fixed / broken, one-sided p | HumanEval (164) | vs base, one-sided p |
|---|---|---|---|---|
| base | 51.4% | - | 69.5% | - |
| round 1, unverified | 51.0% | +15 / −17, p = 0.70 | 72.6% | +8 / −3, p = 0.11 |
| round 1 | 52.6% | +18 / −12, p = 0.18 | 75.6% | +10 / −0, p = 0.001 |
| round 2 | 54.0% | +28 / −15, p = 0.033 | 75.6% | +13 / −3, p = 0.011 |
| round 3 | **55.2%** | **+32 / −13, p = 0.003** | **76.2%** | **+12 / −1, p = 0.002** |

**Pre-registered verdicts:** H3 (MBPP) holds; H4 (HumanEval transfer) holds; H5 (verified beats unverified at round
1 on MBPP) holds by its rule, 263 vs 255 passes, but weakly (exploratory paired p = 0.10). Both H3 and H4 also pass
a correction for two tests (threshold 0.025). By the rule written in advance: **suggestive at 1.5B, not replicated.**

**Is the HumanEval gain real programming or format?** Checked on the 12 problems that went from fail to pass: 11 were
`wrong_answer` before and 1 `runtime_error`. Output length and structure didn't change (no new prints, asserts or
`__main__` blocks). In the example inspected (HumanEval/6), the base model forgot the last group of the input and the
round-3 model handles it. It looks like better logic, not format.

**What it does not show**
- **One seed.** The 0.5B pilot also looked convincing after one seed; its replication then held for MBPP but showed
  the round-by-round pattern was noise. The next run should be 1.5B with seed 1.
- **Scale vs. backend is confounded.** The 1.5B run used the T4 backend (vLLM fp16 sampling, fp16 training); the
  0.5B runs used the local one (HF generate, bf16). "Transfer appears at 1.5B" could partly be "transfer appears
  with this backend". A clean test: run 0.5B through the T4 backend once.
- **Part of the HumanEval gain may not need the verifier.** The unverified ablation also rose on HumanEval
  (+8 / −3, not significant); verified vs unverified at round 1 on HumanEval: +8/−3, one-sided p = 0.11.
- **Small numbers.** +12 / −1 is 13 discordant problems out of 164. The p-value is exact, but the size of the gain
  (+6.7 points) is uncertain; a second seed would narrow it.

## Pre-registered: replication and confound check (written 2026-12-12 01:09 IST, committed before either run)

**C. Replicate Result A with a fresh seed.** Run `colab_mbpp_Qwen2.5-Coder-1.5B-Instruct_s1`: identical to Result A
except seed 1 (different practice samples, training order and LoRA initialization; base exams are greedy, so the
base model's answers should match Result A's).
- **H8 (in-distribution, replicated):** seed 1's round 3 beats base on MBPP-test (net > 0, one-sided p < 0.05),
  AND combined over seeds 0 and 1, 2 × min(p) < 0.05.
- **H9 (transfer, replicated):** the same two conditions on HumanEval.
- Decision: H8 and H9 hold → "replicated across 2 seeds at 1.5B". H9 fails → "the HumanEval transfer in Result A
  did not replicate".

**D. Separate scale from backend.** Run `colab_mbpp_Qwen2.5-Coder-0.5B-Instruct_s0`: the 0.5B model through the same
T4 backend as Result A (vLLM fp16 sampling, fp16 training), seed 0.
- **H10:** round 3 beats base on HumanEval (net > 0, one-sided p < 0.05).
- Reading, fixed now: H10 fails while H9 holds → the transfer goes with scale, not with the backend. H10 holds → the
  backend (or fp16 training) can produce transfer at 0.5B too, and "scale causes transfer" is not supported.
- Also reported (no claim): MBPP gain at 0.5B on this backend, for comparison with the local 0.5B runs.

## Result C (2026-12-12): the 1.5B result replicates, but the verifier is not what makes it transfer

Run `colab_mbpp_Qwen2.5-Coder-1.5B-Instruct_s1` (seed 1), Colab T4, 20:10–21:34 UTC. A first attempt died when the
Colab session was reset at 19:55 (no Drive persistence, so nothing survived); it was restarted from scratch. Base
exams are identical to Result A's (greedy decoding), as expected.

| Seed 1 | MBPP-test (500) | vs base, one-sided p | HumanEval (164) | vs base, one-sided p |
|---|---|---|---|---|
| base | 51.4% | - | 69.5% | - |
| round 1, unverified | 50.8% | +17 / −20, p = 0.74 | 75.0% | **+9 / −0, p = 0.002** |
| round 1 | 53.0% | +22 / −14, p = 0.12 | 75.0% | +10 / −1, p = 0.006 |
| round 2 | 54.8% | +30 / −13, p = 0.007 | 77.4% | +14 / −1, p = 0.0005 |
| round 3 | **55.0%** | **+33 / −15, p = 0.007** | **76.2%** | **+14 / −3, p = 0.006** |

**Pre-registered verdicts** (2 × min p over seeds 0 and 1): **H8 holds** (MBPP, combined p = 0.007); **H9 holds**
(HumanEval, combined p = 0.003). By the rule written in advance: **replicated across 2 seeds at 1.5B.**

**What the ablation adds, and it changes the story:** the *unverified* round-1 model also improved on HumanEval in
both seeds (+8 / −3 in seed 0, +9 / −0 in seed 1), about as much as the verified one (+10 / −0, +10 / −1). So the
transfer to HumanEval does not need the verifier: fine-tuning the 1.5B model on its own MBPP-style outputs, right
or wrong, makes it better at HumanEval. The verifier's measurable advantage is on MBPP itself, and it is small
(round 1, verified vs unverified: 263 vs 255 and 265 vs 254 problems, p = 0.10 and 0.06).

**Honest one-line summary:** at 1.5B, self-training on its own solutions reliably improves both the practice
distribution (+3.6 to +3.8 points) and an unseen benchmark (+6.7 points), in 2 of 2 seeds; the verifier helps
in-distribution a little, and the transfer happens with or without it. *Why* unverified self-training transfers is
not shown (candidates: self-distillation sharpening, style/format consistency the fixed-problem check didn't catch).

Raw files for seed 1 stayed on the Colab VM (the browser blocked the second automatic download); the numbers above
were computed there with the same paired test.

## Result B (2026-12-12): v2.1 second seed: in-distribution gain replicates, still no transfer

Run `kod_s1` (seed 1, local GPU, same practice pool and held-out set as kod_s0; base exams identical).

| Exam (round 3 vs base) | kod_s0 | kod_s1 (fresh seed) | combined, 2 × min p |
|---|---|---|---|
| KodCode held-out (298) | 41.6% → 45.6%, +33 / −21, p = 0.067 | 41.6% → **47.0%**, +33 / −17, **p = 0.016** | **0.033** |
| HumanEval (164) | 57.3% → 56.7%, p = 0.66 | 57.3% → 55.5%, p = 0.78 | 1.00 |
| MBPP-test (500) | 32.8% → 33.2%, p = 0.45 | 32.8% → 33.0%, p = 0.50 | 0.90 |

**Pre-registered verdicts:** **H6 holds** (fresh seed, p = 0.016): practicing on KodCode improves KodCode. **H7
fails**: no transfer to HumanEval or MBPP, in either seed. kod_s0's in-distribution gain (p = 0.067) was real but
underpowered with 298 problems; the second seed settled it.

## Summary of v2 (final, 2026-12-15)

| Model | Practice on | Seeds | In-distribution gain | Transfer to HumanEval | Needs the verifier? |
|---|---|---|---|---|---|
| 0.5B (local) | MBPP | 3 | **yes**, +3.8 to +4.4 pts (p = 0.010) | no | yes for MBPP (unverified gave +0) |
| 0.5B (local) | KodCode | 2 | **yes**, +4.0 to +5.4 pts (p = 0.033) | no (MBPP also no) | yes for KodCode (exploratory, see below) |
| 1.5B (Colab T4) | MBPP | 2 | **yes**, +3.6 to +3.8 pts (p = 0.007) | **yes**, +6.7 pts (p = 0.003) | weakly for MBPP; **no** for the transfer |
| 0.5B (Colab T4) | MBPP | 1 | weak: +2.0 pts at round 3 (p = 0.11), +3.6 at round 2 (p = 0.011) | **no** by the pre-registered test (+3.0 pts, p = 0.20; H10 fails) | yes for MBPP (+32 / −7 vs unverified); unverified also rose on HumanEval |

**The claim this supports:** verified self-training reliably improves a small code model on the distribution it
practices on, across model sizes, practice pools and seeds. At 0.5B nothing transfers. At 1.5B, gains transfer to
HumanEval, but unverified self-training transfers about as well, so the transfer is not the verifier's doing.
**Scale vs backend (Result D):** H10 fails, so by the reading fixed in advance the 1.5B transfer goes with scale, not
with the T4 backend. The 0.5B model on that backend did drift up on HumanEval without reaching significance, so
"the backend contributes nothing" is not shown; one seed.

**Correction (2026-12-14): the KodCode runs did include the unverified ablation.** The table above first said "not
tested separately"; the round-1 unverified exams were in both runs' files all along. Exploratory (no hypothesis was
registered for it), recomputed with `scripts/results.py` data:

| Round 1, KodCode held-out (298) | base | unverified | verified | verified vs unverified, one-sided p |
|---|---|---|---|---|
| kod_s0 | 41.6% | 38.9% (+12 / −20) | 44.6% (+23 / −14) | +28 / −11, p = 0.005 |
| kod_s1 | 41.6% | 38.3% (+13 / −23) | 43.3% (+16 / −11) | +27 / −12, p = 0.012 |

On KodCode, training on unchecked samples made the 0.5B model *worse* in both seeds, and verified training beat it.
Same direction on HumanEval in both seeds (verified vs unverified +16 / −6 and +16 / −4), mostly because unverified
training lowered HumanEval (57.3% → 52.4% and 51.8%). So at 0.5B the verifier clearly matters; at 1.5B it matters
little for MBPP and not at all for the HumanEval transfer.

## Run D, first attempt (2026-12-12): incomplete (repeated as Result D)

0.5B through the T4 backend, seed 0, same Colab VM as Result C. Colab disconnected the runtime ("due to inactivity
or reaching its maximum duration") during the round-3 exam, after the VM had been up about 2.5 hours, and then
refused a new GPU ("usage limits"). Only per-round scores survived, from the notebook's cell output:

| 0.5B, T4 backend | MBPP-test | HumanEval |
|---|---|---|
| base | 32.4% | 58.5% |
| round 1, unverified | 30.8% | 61.6% |
| round 1 | 34.8% | 61.0% |
| round 2 | 35.8% | 59.8% |
| round 3 | lost | lost |

No paired tests are possible without per-problem results, so **H10 is untested** and stays pre-registered as
written. The base scores are close to the local backend's (32.8% / 57.3%), so the backend barely changes the
starting point. The run will be repeated when the Colab quota resets. Since this failure, every exam also logs its
per-problem pass/fail string, so the cell output (autosaved with the notebook in Drive) is enough to redo the
paired tests even if the VM dies.

## Result D (2026-12-15): H10 fails; by its rule, the transfer goes with scale

Run `colab_mbpp_Qwen2.5-Coder-0.5B-Instruct_s0`, repeated from scratch on a free Colab T4, 21:04–21:52 UTC on
2026-12-14 (48 minutes). Raw files: `runs/forge/colab_05b_t4/` (git-ignored); per-problem results in
`docs/results/v2_passbits.json`.

| 0.5B, T4 backend, seed 0 | MBPP-test (500) | vs base: fixed / broken, one-sided p | HumanEval (164) | vs base, one-sided p |
|---|---|---|---|---|
| base | 32.4% | - | 59.1% | - |
| round 1, unverified | 30.2% | +13 / −24, p = 0.98 | 64.6% | +13 / −4, p = 0.025 |
| round 1 | 35.2% | +28 / −14, p = 0.022 | 63.4% | +11 / −4, p = 0.059 |
| round 2 | 36.0% | +37 / −19, p = 0.011 | 61.6% | +13 / −9, p = 0.26 |
| round 3 | 34.4% | +32 / −22, p = 0.11 | 62.2% | **+14 / −9, p = 0.20** |

**Pre-registered verdict: H10 fails** (round 3 vs base on HumanEval, p = 0.20 ≥ 0.05). By the reading written
before the run (H10 fails while H9 holds): **the transfer goes with scale, not with the backend.**

What that rule does not capture (exploratory; one seed):
- On this backend the 0.5B model moved *up* on HumanEval in every round (+2.4 to +5.5 points), while the local
  0.5B runs ended between −1.2 and +1.2. None of the T4 0.5B round-3 gains is significant, and the 1.5B gain is
  larger and cleaner (+6.7 points; +12 / −1 and +14 / −3). Supported: a clear transfer needed the bigger model.
  Not shown: that the backend (vLLM sampling, fp16 training) contributes nothing.
- The unverified round-1 model rose on HumanEval again (+13 / −4, p = 0.025 uncorrected) while falling on MBPP
  (+13 / −24), the same pattern as at 1.5B. On MBPP, verified beat unverified at round 1 by **+32 / −7**
  (p < 0.0001), the clearest verifier effect in the project.
- The in-distribution gain was weaker at round 3 (+2.0 points, p = 0.11) than in the local 0.5B runs (+3.8 to +4.4)
  after peaking at round 2 (+3.6, p = 0.011). rep_s2 dipped and recovered the same way, so this may be noise.
- **vLLM's fp16 greedy decoding is not bit-reproducible:** base HumanEval was 58.5% in the lost first attempt and
  59.1% here (one problem); base MBPP matched exactly. Paired tests compare models within one run, so this doesn't
  bias them, but a one-problem difference between runs means nothing.

## Scaling up (free, one account per platform)

`notebooks/forge_portable.ipynb` runs one 1.5B experiment on your own Colab T4 (`python -m ouroboros.forge.portable`
rebuilds it from the current code). **Smoke-tested on a real Colab T4 on 2026-12-11** (Qwen2.5-Coder-1.5B, `SMOKE = True`):
`pip install vllm` worked on Colab's CUDA 13 runtime; vLLM sampled in fp16 on the T4; fp16 LoRA training ran;
the merged model went to local disk; vLLM restarted cleanly after training (GPU memory back to 193 MiB between
launches); the report was written. 17.7 minutes for the whole smoke run, most of it vLLM engine start-ups (about
1.5 minutes each, two per exam). Results: `runs/forge/colab_smoke_1.5b/`. **Not shown:** how long a full run takes,
and whether it fits a free Colab session; memory at full scale (500-problem exams, ~1,000 training pairs); and
resuming via Google Drive after a disconnect (the smoke test ran with `USE_DRIVE = False`). A code review on 2026-12-11 found
and fixed two bugs it would have hit: merged models were saved under `runs/`, which the notebook links to Google
Drive (about 12 GB per run, against Drive's 15 GB free tier), and vLLM could refuse to start after a training step
because the training process still held GPU memory. A CPU test with a stand-in for vLLM checked the plumbing; a
merge of a real adapter matched the unmerged model (max logit difference 0.010). A smoke-test bug was also fixed
afterwards: the experiment's output was block-buffered, so the notebook's "live progress" showed nothing until the
end (`PYTHONUNBUFFERED=1` now).

The local pilot uses a 0.5B model on your 8GB GPU. To scale:
- A Kaggle T4 (16GB) fits a 1.5B–3B model with LoRA, and vLLM (Linux) samples about 10× faster than
  HF `generate`.
- Package `ouroboros/forge` as a Kaggle dataset, push a script with `kaggle kernels push`, pull results with
  `kaggle kernels output`. One run of 3 rounds fits well within one account's 30 GPU-hours per week.

## Where this sits toward the "Slave" north star

This is the first piece of Ouroboros that changes its own intelligence rather than its notes. It's still far
from open-ended self-improvement: it needs a verifier, the gains plateau, and it only learns what its own sampling
can find. The next steps toward something more open-ended are known research directions:

1. **Let the model propose its own practice problems** (Absolute Zero, 2025): it writes programs and inputs; the
   executor computes outputs, so labels are free and unlimited.
2. **Curriculum:** practice on problems solved sometimes, not always or never. That's where learning happens.
3. **Connect v1 and v2:** the autonomous agent decides what the forge should train on next.

Reading: *STaR* (Zelikman et al., 2022); *Beyond Human Data: Scaling Self-Training for Problem-Solving with
Language Models* (ReST-EM, Singh et al., 2023); *Absolute Zero* (Zhao et al., 2025); *Program Synthesis with
Large Language Models* (the MBPP paper, Austin et al., 2021).
