"""REPORT.md for the autonomous agent: level, exam history, what it chose to do, what it built."""
from __future__ import annotations


def _c(s, n=110):
    s = (s or "").replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def _strong_baselines(exams, controls) -> list[str]:
    """Compare the agent with stronger reference models on the same exam splits (data/strong_baselines.json)."""
    import json
    from ..config import DATA_DIR
    p = DATA_DIR / "strong_baselines.json"
    if not p.exists():
        return []
    sb = json.loads(p.read_text(encoding="utf-8"))
    recent = exams[-3:] if len(exams) > 1 else exams
    nolearn = [exams[0]] + list(controls)
    def mean_score(group, did):
        v = [t["score"] for e in group for t in e["tasks"] if t["dataset_id"] == did]
        return sum(v) / len(v) if v else None
    names = [k for k in next(iter(sb.values()))["scores"]]
    L = ["\n## How good is it really? Comparison with stronger baselines\n",
         "Balanced accuracy on the same held-out test split. The agent's numbers are averages over exams.\n",
         "| Dataset | " + " | ".join(names) + f" | Agent, no learning ({len(nolearn)} run{'s' if len(nolearn) > 1 else ''}) | Agent, last {len(recent)} exams |",
         "|---" * (3 + len(names)) + "|"]
    tot = {n: [] for n in names + ["nolearn", "agent"]}
    for did, d in sb.items():
        did_i = int(did)
        a, z = mean_score(recent, did_i), mean_score(nolearn, did_i)
        for n in names:
            tot[n].append(d["scores"][n])
        tot["nolearn"].append(z); tot["agent"].append(a)
        f = lambda x: f"{x:.4f}" if x is not None else "-"
        L.append(f"| {d['name']} | " + " | ".join(f(d["scores"][n]) for n in names) + f" | {f(z)} | {f(a)} |")
    avg = lambda v: sum(v) / len(v) if v and None not in v else None
    f = lambda x: f"**{x:.4f}**" if x is not None else "-"
    L.append("| **mean** | " + " | ".join(f(avg(tot[n])) for n in names) + f" | {f(avg(tot['nolearn']))} | {f(avg(tot['agent']))} |")
    L.append("\n> " + next(iter(sb.values())).get("legend", ""))
    return L


def write(life) -> None:
    st, mem = life.state, life.memory
    exams, eps, skills, lessons = st["exams"], mem.episodes(), mem.skills(), mem.lessons()
    u = st.get("usage", {})
    L = [f"# Ouroboros (autonomous): run `{life.name}`\n",
         f"Started {st['created']} · episodes {st['episodes']} · exams {len(exams)} · skills {len(skills)} · "
         f"lessons {len(lessons)} · LLM calls {u.get('calls', 0):,} ({u.get('in', 0):,} in / {u.get('out', 0):,} out tokens)"
         + (f" · **sleeping (out of free quota) since {st['sleeping_since']}**" if st.get("sleeping_since") else "") + "\n"]
    if exams:
        last = exams[-1]
        peak = max(e["level"] for e in exams)
        L.append(f"## LEVEL {last['level']}  (peak {peak})\n")
        roll, k, se = last.get("rolling_pts", last.get("since_birth_pts", 0)), last.get("rolling_k", 1), last.get("noise_se")
        bn, bp = last.get("baseline_n", 1), last.get("baseline_pts", exams[0]["score_pts"])
        L.append(f"**{roll:+.2f} points over its no-learning baseline** (mean of its last {k} exams minus the mean of "
                 f"{bn} memory-wiped run{'s' if bn > 1 else ''}: the birth exam"
                 + (f" + {bn - 1} control exam{'s' if bn > 2 else ''}" if bn > 1 else "")
                 + (f"; ± {se:.2f}, 1 standard error" if se is not None else "") + "). "
                 f"Latest exam #{last['n']}: {last['score_pts']:+.2f} balanced-accuracy points over a default "
                 f"HistGradientBoosting model, averaged over {len(last['tasks'])} held-out datasets the agent never practices "
                 f"on (no-learning baseline: {bp:+.2f}). Wins vs default {last['wins']}/{len(last['tasks'])}.\n")
        if se is not None:
            verdict = ("larger than 2 standard errors, so probably real" if roll > 2 * se
                       else "within 2 standard errors, so NOT yet distinguishable from noise")
            L.append(f"**Is the improvement real?** {roll:+.2f} is {verdict} (run-to-run SD {last['noise_sd']:.2f} pts, "
                     f"pooled from the no-learning runs and the post-birth exams).\n")
        L.append("> Level = floor(mean of the latest 3 exams minus the no-learning baseline). The no-learning baseline is "
                 "the mean score of the same exam taken by the same model with its memory wiped (no notes, skills or "
                 "lessons): the birth exam plus control exams. So level counts only what the agent gained by improving "
                 "itself, not what the raw model can already do. A single exam swings by 1-2 points (single datasets by up "
                 "to ~14), which is why level averages several exams.\n")
        L.append("## Exam history\n")
        L.append("| Exam | After episode | Pts vs default | Level | Wins | Skills | Brain (calls) | " + " | ".join(t["name"][:14] for t in last["tasks"]) + " |")
        L.append("|---" * (7 + len(last["tasks"])) + "|")
        for e in exams:
            cells = " | ".join(f"{100 * t['gain']:+.1f}{'' if t['submitted'] else '✗'}" for t in e["tasks"])
            brains = ", ".join(f"{k} ({v})" for k, v in (e.get("models") or {}).items()) or "-"
            L.append(f"| {e['n']}{'*' if e.get('note') else ''} | {e['after_episode']} | {e['score_pts']:+.2f} | {e['level']} | {e['wins']} | {e['skills']} | {brains} | {cells} |")
        L.append("\n> Exams answered by different models are not directly comparable: a drop after falling back to a "
                 "weaker model is the model, not forgetting.")
        for e in exams:
            if e.get("note"):
                L.append(f"\n> Exam {e['n']}: {e['note']}")
        ctl = st.get("controls", [])
        if ctl:
            L.append("\n## Control exams (memory wiped: what it scores with no learning)\n")
            L.append("| Control | Taken after episode | Pts vs default | " + " | ".join(t["name"][:14] for t in ctl[0]["tasks"]) + " |")
            L.append("|---" * (3 + len(ctl[0]["tasks"])) + "|")
            L.append(f"| birth exam | 0 | {exams[0]['score_pts']:+.2f} | " + " | ".join(f"{100 * t['gain']:+.1f}" for t in exams[0]["tasks"]) + " |")
            for c in ctl:
                L.append(f"| {c['n']} | {c['after_episode']} | {c['score_pts']:+.2f} | "
                         + " | ".join(f"{100 * t['gain']:+.1f}{'' if t['submitted'] else '✗'}" for t in c["tasks"]) + " |")
        L.extend(_strong_baselines(exams, ctl))
        L.append("")
    else:
        L.append("## Not yet examined\n")
    L.append("## Episodes (goals chosen by the agent itself)\n")
    for e in eps[-25:][::-1]:
        subs = [x for x in e.get("events", []) if "submit" in x]
        best = max((x["gain"] for x in subs), default=None)
        L.append(f"- **ep {e['episode']}** ({e.get('minutes', '?')} min, {e.get('steps', '?')} steps"
                 + (f", best submission {100 * best:+.2f} pts" if best is not None else "") + f"): GOAL {_c(e.get('goal'), 200)}  \n"
                 f"  {_c(e.get('summary'), 400)}")
    L.append("")
    L.append("## Skills it has built\n")
    for s in skills:
        L.append(f"- `{s['name']}` (ep {s['episode']}, {s['chars']} chars): {_c(s['description'], 160)}")
    if not skills:
        L.append("(none yet)")
    L.append("")
    L.append("## Its notes (self-written operating manual)\n")
    L.append("```\n" + (mem.notes().strip() or "(empty)") + "\n```\n")
    L.append("## Practice challenges\n")
    for cid, c in list(life.challenges.items())[-20:]:
        best = c.get("best")
        L.append(f"- {cid} {c['name']}: baseline {c['baseline']:.4f}"
                 + (f", best {best:.4f} ({100 * (best - c['baseline']):+.2f} pts)" if best is not None else ", not submitted"))
    (life.dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
