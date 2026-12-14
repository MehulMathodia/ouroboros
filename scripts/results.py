"""Per-problem v2 results, exported so the paired tests can be re-checked without the (git-ignored) runs/ folder.

  python scripts/results.py export   # runs/forge/* -> docs/results/v2_passbits.json (needs the raw runs)
  python scripts/results.py check    # recompute every "round 3 vs base" test from the JSON (stdlib only)

For each run, exam and model ("base", "iter1_unverified", "iter1".."iter3") the JSON holds one character per exam
problem: 1 = passed, 0 = failed, in the order of that exam's "ids". The paired test compares two models on the same
problems: b = problems fixed (fail -> pass), c = problems broken (pass -> fail); one-sided exact McNemar
p = P(X >= b), X ~ Binomial(b + c, 1/2).
"""
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs", "forge")
OUT = os.path.join(ROOT, "docs", "results", "v2_passbits.json")
TAGS = ["base", "iter1_unverified", "iter1", "iter2", "iter3"]
M05, M15 = "Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# run name -> (folder under runs/forge, model, seed, practice pool, backend, pre-registered?)
RUN_INFO = {
    "pilot": ("pilot", M05, 0, "mbpp", "local RTX 5060, HF bf16", "no (generated the hypothesis)"),
    "rep_s1": ("rep_s1", M05, 1, "mbpp", "local RTX 5060, HF bf16", "yes (H1, H2)"),
    "rep_s2": ("rep_s2", M05, 2, "mbpp", "local RTX 5060, HF bf16", "yes (H1, H2)"),
    "kod_s0": ("kod_s0", M05, 0, "kodcode", "local RTX 5060, HF bf16", "no (exploratory; transfer criterion written before the run)"),
    "kod_s1": ("kod_s1", M05, 1, "kodcode", "local RTX 5060, HF bf16", "yes (H6, H7)"),
    "colab15_s0": ("colab_15b/colab_mbpp_Qwen2.5-Coder-1.5B-Instruct_s0", M15, 0, "mbpp", "Colab T4, vLLM + fp16",
                   "yes (H3-H5)"),
    "colab05_s0": ("colab_05b_t4/colab_mbpp_Qwen2.5-Coder-0.5B-Instruct_s0", M05, 0, "mbpp", "Colab T4, vLLM + fp16",
                   "yes (H10)"),
}

# Run C (1.5B, seed 1): the raw files stayed on the Colab VM, so only the paired counts computed there exist.
SUMMARY_ONLY = {
    "colab15_s1": {
        "model": M15, "seed": 1, "practice": "mbpp", "backend": "Colab T4, vLLM + fp16", "preregistered": "yes (H8, H9)",
        "note": "per-problem files lost with the Colab VM; counts computed there with the same code",
        "round3_vs_base": {"mbpp_test": {"n": 500, "base": 257, "iter3": 275, "fixed": 33, "broken": 15},
                           "humaneval": {"n": 164, "base": 114, "iter3": 125, "fixed": 14, "broken": 3}},
    },
}


def one_sided_p(b, c):
    n = b + c
    return 1.0 if n == 0 else sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n


def export():
    out = {"format": __doc__.strip().splitlines()[-4:], "runs": {}, "summary_only": SUMMARY_ONLY}
    for name, (folder, model, seed, practice, backend, prereg) in RUN_INFO.items():
        d = os.path.join(RUNS, folder)
        exams = {}
        for f in sorted(os.listdir(d)):
            m = re.fullmatch(r"exam_(base|iter\d(?:_unverified)?)_(.+)\.jsonl", f)
            if not m:
                continue
            tag, exam = m.groups()
            rows = [json.loads(l) for l in open(os.path.join(d, f), encoding="utf-8")]
            ids = [str(r["id"]) for r in rows]
            e = exams.setdefault(exam, {"ids": ids, "models": {}})
            if e["ids"] != ids:  # same problems, same order in every exam file of a run
                order = {i: k for k, i in enumerate(ids)}
                rows = [rows[order[i]] for i in e["ids"]]
            e["models"][tag] = "".join("1" if r["status"] == "pass" else "0" for r in rows)
        out["runs"][name] = {"model": model, "seed": seed, "practice": practice, "backend": backend,
                             "preregistered": prereg, "exams": exams}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT, f"({os.path.getsize(OUT) // 1024} KB)")


def check():
    data = json.load(open(OUT, encoding="utf-8"))
    print(f"{'run':<12} {'exam':<12} {'base':>7} {'round 3':>8} {'fixed':>6} {'broken':>7} {'one-sided p':>12}")
    for name, r in data["runs"].items():
        for exam, e in r["exams"].items():
            base, new = e["models"]["base"], e["models"].get("iter3")
            if new is None:
                continue
            b = sum(x == "1" and y == "0" for x, y in zip(new, base))
            c = sum(x == "0" and y == "1" for x, y in zip(new, base))
            n = len(base)
            print(f"{name:<12} {exam:<12} {100 * base.count('1') / n:6.1f}% {100 * new.count('1') / n:7.1f}% "
                  f"{b:>6} {c:>7} {one_sided_p(b, c):12.4f}")
    for name, r in data["summary_only"].items():
        for exam, s in r["round3_vs_base"].items():
            print(f"{name:<12} {exam:<12} {100 * s['base'] / s['n']:6.1f}% {100 * s['iter3'] / s['n']:7.1f}% "
                  f"{s['fixed']:>6} {s['broken']:>7} {one_sided_p(s['fixed'], s['broken']):12.4f}  (counts only)")


if __name__ == "__main__":
    {"export": export, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
