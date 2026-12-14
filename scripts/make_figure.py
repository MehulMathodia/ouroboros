"""Make the v2 results figure: docs/figures/v2_results.png.

Change vs the base model (percentage points, pass@1 greedy) after each self-training round, on MBPP-test
(the distribution it practises on) and HumanEval (never practised on). Thin lines are individual seeds;
thick lines are the seed mean. Hollow markers: round 1 trained on UNCHECKED samples (the ablation).

Data: docs/results/v2_passbits.json (per-problem results; see scripts/results.py). Seed 1 of the 1.5B run kept its
raw files on the Colab VM, so its per-round pass rates are copied from docs/V2_FORGE.md (Result C), where they were
computed with the same code.

Run:  .forge-venv\\Scripts\\python scripts/make_figure.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = json.load(open(os.path.join(ROOT, "docs", "results", "v2_passbits.json"), encoding="utf-8"))
OUT = os.path.join(ROOT, "docs", "figures", "v2_results.png")
TAGS = ["base", "iter1", "iter2", "iter3", "iter1_unverified"]
EXAMS = ["mbpp_test", "humaneval"]


def from_json(run):
    """Pass rate (%) per (model tag, exam) from the exported per-problem results."""
    exams = DATA["runs"][run]["exams"]
    return {(t, ex): 100.0 * exams[ex]["models"][t].count("1") / len(exams[ex]["models"][t]) for t in TAGS for ex in EXAMS}


# Result C (1.5B, seed 1): raw files stayed on the Colab VM; numbers from docs/V2_FORGE.md.
RESULT_C = {
    ("base", "mbpp_test"): 51.4, ("base", "humaneval"): 69.5,
    ("iter1_unverified", "mbpp_test"): 50.8, ("iter1_unverified", "humaneval"): 75.0,
    ("iter1", "mbpp_test"): 53.0, ("iter1", "humaneval"): 75.0,
    ("iter2", "mbpp_test"): 54.8, ("iter2", "humaneval"): 77.4,
    ("iter3", "mbpp_test"): 55.0, ("iter3", "humaneval"): 76.2,
}

GROUPS = [
    {
        "label": "0.5B local", "note": "0.5B, local GPU (3 seeds)", "color": "#257de0",
        "seeds": [from_json(r) for r in ("pilot", "rep_s1", "rep_s2")],
    },
    {
        "label": "1.5B T4", "note": "1.5B, Colab T4 (2 seeds)", "color": "#f47230",
        "seeds": [from_json("colab15_s0"), RESULT_C],
    },
    {   # Result D: same hardware/precision as the 1.5B runs, to separate model size from setup
        "label": "0.5B T4", "note": "0.5B, Colab T4 (1 seed)", "color": "#00b894",
        "seeds": [from_json("colab05_s0")],
    },
]

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 7, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.linewidth": 0.6, "xtick.major.width": 0, "ytick.major.width": 0,
})

fig, axes = plt.subplots(1, 2, figsize=(4.0, 3.0), dpi=300, sharey=True)
fig.subplots_adjust(left=0.1, right=0.835, top=0.72, bottom=0.2, wspace=0.58)
xs = [0, 1, 2, 3]
titles = {"mbpp_test": "MBPP-test (practised on)", "humaneval": "HumanEval (never practised on)"}

for ax, ex in zip(axes, EXAMS):
    ax.set_facecolor(SURF)
    ax.axhline(0, color="#bdbdbd", lw=0.7, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ends = []
    for g in GROUPS:
        deltas = [[s[(t, ex)] - s[("base", ex)] for t in TAGS[:4]] for s in g["seeds"]]
        for d in deltas:
            ax.plot(xs, d, color=g["color"], lw=0.6, alpha=0.35, zorder=2)
        mean = [sum(col) / len(col) for col in zip(*deltas)]
        ax.plot(xs, mean, color=g["color"], lw=1.6, marker="o", ms=3.2, mec=SURF, mew=0.8, zorder=4)
        unv = [s[("iter1_unverified", ex)] - s[("base", ex)] for s in g["seeds"]]
        ax.plot([1.18], [sum(unv) / len(unv)], ls="none", marker="o", ms=3.6, mfc=SURF, mec=g["color"],
                mew=1.1, zorder=5)
        ends.append([mean[-1], mean[-1], g["label"]])
    # End labels: keep at least 1.2 points apart so they don't collide.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 1.2)
    for val, y, label in ends:
        ax.annotate(f"{label}  {val:+.1f}", (3, val), xytext=(3.12, y), textcoords="data", va="center",
                    fontsize=6.5, color=TEXT, annotation_clip=False)
    ax.set_title(titles[ex], fontsize=7, color=TEXT, loc="left", pad=4)
    ax.set_xticks(xs, ["base", "1", "2", "3"])
    ax.set_xlabel("self-training round", fontsize=6.5)
    ax.set_xlim(-0.2, 3.25)
    ax.tick_params(labelsize=6.5, pad=2)

axes[0].set_ylabel("change vs base (points)", fontsize=6.5)
axes[0].set_ylim(-3, 9)

fig.text(0.03, 0.955, "Pass rate change vs base model, per self-training round", fontsize=8.5, weight="bold")
fig.text(0.03, 0.905, "Qwen2.5-Coder-Instruct, pass@1 greedy. Thick: seed mean; thin: each seed.", fontsize=6.3,
         color=TEXT2)
# Legend, 2 x 2: series identity plus the hollow-marker meaning.
for (x, y), g in zip([(0.03, 0.85), (0.52, 0.85), (0.03, 0.80)], GROUPS):
    fig.lines.append(plt.Line2D([x, x + 0.04], [y, y], transform=fig.transFigure, color=g["color"], lw=1.6))
    fig.text(x + 0.05, y, g["note"], fontsize=6.2, va="center")
fig.lines.append(plt.Line2D([0.54], [0.80], transform=fig.transFigure, ls="none", marker="o", ms=3.6,
                            mfc=SURF, mec=TEXT2, mew=1.1))
fig.text(0.57, 0.80, "round 1 on unchecked samples", fontsize=6.2, va="center")
fig.text(0.03, 0.035, "0.5B on the T4 setup separates model size from hardware/precision (local bf16 vs T4 fp16).\n"
         "Hypotheses pre-registered; paired McNemar tests in docs/V2_FORGE.md.", fontsize=5.6, color=TEXT2,
         va="bottom")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, facecolor=SURF)
print("wrote", OUT)
for g in GROUPS:
    for ex in EXAMS:
        d = [s[("iter3", ex)] - s[("base", ex)] for s in g["seeds"]]
        print(g["label"], ex, "round-3 deltas per seed:", [round(v, 1) for v in d])
