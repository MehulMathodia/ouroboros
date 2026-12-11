"""Human-readable progress report (REPORT.md), regenerated after every iteration."""
from __future__ import annotations

from collections import Counter


def _pct(x):
    return "-" if x is None else f"{x:.1%}"


def _hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m"


def _cell(s: str, n: int = 90) -> str:
    s = (s or "").replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def write(run) -> None:
    st, cfg, arch = run.state, run.cfg, run.archive
    if st is None or not arch:
        return
    atts = [a for a in run.attempts() if a.get("outcome") not in ("infra_error", "harness_error")]
    lv = st["levels"][-1]
    seed = st["levels"][0]
    outcomes = Counter(a["outcome"] for a in atts)
    tok = st["tokens"]
    L = []
    L.append(f"# Ouroboros: run `{st['name']}`\n")
    L.append(f"Solver LLM `{cfg['llm']['solver']['model']}` · meta LLM `{cfg['llm']['meta']['model']}` · "
             f"benchmark `{cfg['tasks']['benchmark']}` · started {st['created']} · compute time {_hms(st['elapsed_s'])} · "
             f"iterations {st['iteration']}\n")
    L.append(f"## LEVEL {st['level']}\n")
    ci = lv["test_ci"]
    L.append(f"**Level holder `{lv['genome']}`**: held-out pass rate **{_pct(lv['test_score'])}** "
             f"(95% CI {_pct(ci[0])} to {_pct(ci[1])}) on {cfg['tasks']['test_size']} tasks it has never seen.  ")
    if st["level"] == 0:
        L.append("No improvement on held-out has been confirmed yet. Level 0 is the hand-written seed.\n")
    else:
        L.append(f"Seed (level 0): {_pct(seed['test_score'])} → **{lv['delta_seed']:+.1%}** absolute. "
                 f"Last level-up: {lv['delta_prev']:+.1%} over the previous holder (paired bootstrap p={lv['p']}).\n")
    L.append("> A level is declared only when a genome that won on the selection set ALSO beats the current holder "
             f"on the held-out set at p<{cfg['evolve']['levelup_p']}. Selection-set gains alone don't count, "
             "because with ~60 tasks many of them are noise.\n")

    L.append("## Level history\n")
    L.append("| Level | Genome | Held-out | 95% CI | Δ prev | Δ seed | p | LLM calls/task | Iter | When | Change that got it there |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in st["levels"]:
        L.append(f"| {x['level']} | `{x['genome']}` | {_pct(x['test_score'])} | {_pct(x['test_ci'][0])}–{_pct(x['test_ci'][1])} "
                 f"| {x['delta_prev']:+.1%} | {x['delta_seed']:+.1%} | {x['p'] if x['p'] is not None else '-'} "
                 f"| {x.get('avg_calls', '-')} | {x['iteration']} | {x['time'][5:16].replace('T', ' ')} | {_cell(x['summary'])} |")
    L.append("")

    L.append("## Search progress\n")
    n = len(atts)
    acc = outcomes.get("accepted", 0)
    L.append(f"Attempts {n} · accepted {acc} ({acc / n:.0%} acceptance)" if n else "No attempts yet.")
    if n:
        L.append(" · " + " · ".join(f"{k} {v}" for k, v in outcomes.most_common() if k != "accepted"))
        tested = [a for a in atts if a.get("test")]
        L.append(f"\nHeld-out confirmations attempted {len(tested)}, levels gained {st['level']}.")
    L.append(f"\nArchive size {len(arch)} · best selection score {max(e['sel_score'] for e in arch):.3f} "
             f"(seed {arch[0]['sel_score']:.3f})\n")

    L.append("## Top of archive (selection set)\n")
    L.append("| Genome | Parent | Gen | Selection | Held-out | Calls/task | Out tok/task | Children | Change |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for e in sorted(arch, key=lambda e: -e["sel_score"])[:12]:
        L.append(f"| `{e['id']}` | {e['parent'] or '-'} | {e['gen']} | {e['sel_score']:.3f} | {_pct(e['test_score'])} "
                 f"| {e['stats']['avg_calls']} | {e['stats']['avg_out_tokens']:.0f} | {e['n_children']}/{e['n_attempts']} "
                 f"| {_cell(e['summary'], 70)} |")
    L.append("")

    L.append("## Lineage of the level holder\n")
    chain = list(reversed(run.lineage(st["level_holder"])))
    for gid in chain:
        e = run.entry(gid)
        L.append(f"- `{gid}` sel {e['sel_score']:.3f}{' · held-out ' + _pct(e['test_score']) if e['test_score'] is not None else ''}: {_cell(e['summary'], 140)}")
    L.append("")

    L.append("## Recent attempts\n")
    for a in atts[-15:][::-1]:
        tail = f"accepted ({a.get('delta', 0):+.3f})" if a["outcome"] == "accepted" else f"{a['outcome']}: {_cell(a.get('reason', ''), 80)}"
        L.append(f"- it {a['iter']} `{a.get('child', '?')}` ← `{a.get('parent', '?')}` · {_cell(a.get('summary', ''), 80)} · {tail}")
    L.append("")

    L.append("## Compute\n")
    L.append(f"Solver: {tok['solver_calls']:,} LLM calls, {tok['solver_in']:,} in / {tok['solver_out']:,} out tokens. "
             f"Meta (self-modification): {tok['meta_calls']:,} calls, {tok['meta_in']:,} in / {tok['meta_out']:,} out tokens.\n")
    (run.dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
