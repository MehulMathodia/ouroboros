"""Combine forge runs (seeds) and evaluate the pre-registered hypotheses (docs/V2_FORGE.md).

  python -m ouroboros.forge.summary [--runs pilot rep_s1 rep_s2] [--confirm rep_s1 rep_s2]
"""
from __future__ import annotations

import argparse
import json
import math

from ..config import RUNS_DIR
from .loop import mcnemar_p


def one_sided_p(b: int, c: int) -> float:
    """P(at least b fixed out of b+c discordant pairs | no effect): evidence that the new model is better."""
    n = b + c
    return 1.0 if n == 0 else sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n


def fisher(ps: list[float]) -> float:
    """Fisher's method: X = -2 sum ln p ~ chi2 with 2k df. Closed form for even df."""
    x = -2 * sum(math.log(max(p, 1e-300)) for p in ps)
    k = len(ps)
    return math.exp(-x / 2) * sum((x / 2) ** i / math.factorial(i) for i in range(k))


def paired(R: dict, name: str, ref: str, exam: str) -> tuple[int, int, int]:
    a, b = R[name][exam]["pass"], R[ref][exam]["pass"]
    return sum(a), sum(1 for x, y in zip(a, b) if x and not y), sum(1 for x, y in zip(a, b) if y and not x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["pilot", "rep_s1", "rep_s2"])
    ap.add_argument("--confirm", nargs="+", default=["rep_s1", "rep_s2"], help="fresh seeds used for the test")
    a = ap.parse_args(argv)
    runs = {}
    for r in a.runs:
        p = RUNS_DIR / "forge" / r / "state.json"
        if p.exists():
            runs[r] = json.loads(p.read_text(encoding="utf-8"))
    L = ["# Ouroboros v2 (forge): all seeds\n",
         "Pre-registered hypotheses: docs/V2_FORGE.md. The pilot (seed 0) generated the hypothesis; only the "
         f"fresh seeds {', '.join(a.confirm)} are used to test it.\n",
         "| Run (seed) | Model | MBPP-test | vs base fixed/broken (two-sided p) | HumanEval | vs base fixed/broken (p) |",
         "|---|---|---|---|---|---|"]
    for r, st in runs.items():
        R = st["results"]
        for name in ["base", "iter1_unverified", "iter1", "iter2", "iter3"]:
            if name not in R:
                continue
            cells = []
            for exam in ("mbpp_test", "humaneval"):
                k, f, b = paired(R, name, "base", exam)
                n = len(R[name][exam]["pass"])
                cells += [f"{100 * k / n:.1f}%", "-" if name == "base" else f"+{f}/-{b} ({mcnemar_p(f, b):.3f})"]
            L.append(f"| {r} ({st['cfg']['seed']}) | {name} | " + " | ".join(cells) + " |")
    # pre-registered tests
    conf = [r for r in a.confirm if r in runs and "iter3" in runs[r]["results"]]
    L.append("\n## Pre-registered tests\n")
    if len(conf) < len(a.confirm):
        L.append(f"Waiting for runs to finish: {', '.join(r for r in a.confirm if r not in conf)}.")
    else:
        gains, ps, h2 = [], [], []
        for r in conf:
            R = runs[r]["results"]
            _, f, b = paired(R, "iter3", "base", "mbpp_test")
            gains.append(f - b)
            ps.append(one_sided_p(f, b))
            h2.append(sum(R["iter1"]["mbpp_test"]["pass"]) > sum(R["iter1_unverified"]["mbpp_test"]["pass"]))
            L.append(f"- {r}: round-3 vs base on MBPP net {f - b:+d} (fixed {f}, broken {b}), one-sided p = {one_sided_p(f, b):.4f}; "
                     f"round-1 verified {sum(R['iter1']['mbpp_test']['pass'])} vs unverified "
                     f"{sum(R['iter1_unverified']['mbpp_test']['pass'])}")
        pf = fisher(ps)
        h1 = all(g > 0 for g in gains) and pf < 0.05
        L.append(f"- Fisher combined p = {pf:.4f}")
        L.append(f"\n**H1 (verified self-training improves MBPP): {'HOLDS' if h1 else 'FAILS'}** "
                 f"(all seeds positive: {all(g > 0 for g in gains)}; combined p < 0.05: {pf < 0.05})")
        L.append(f"\n**H2 (verified beats unverified at round 1, both seeds): {'HOLDS' if all(h2) else 'FAILS'}**")
        L.append("\nDecision (fixed in advance): " + (
            "replicated: verified self-training improved a 0.5B model's own weights on in-distribution coding problems "
            "(MBPP), across seeds." if h1 else
            "not replicated: the pilot's gain is not distinguishable from seed noise."))
    out = RUNS_DIR / "forge" / "SUMMARY.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
