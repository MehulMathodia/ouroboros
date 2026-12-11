"""v2.1: the same self-training loop, but practicing on ~1,000 varied KodCode problems instead of MBPP.

Question: does a broader practice distribution make the gains TRANSFER (to HumanEval, and to MBPP, which is now
also out-of-distribution)? A third exam, 300 held-out KodCode problems, measures the in-distribution gain.

  .forge-venv\\Scripts\\python -m ouroboros.forge.loop_kod --run kod_s0 [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from ..config import RUNS_DIR
from . import data, kodcode, verify
from .loop import DEFAULTS, Forge, mcnemar_p, wilson

EXAMS = ("mbpp_test", "humaneval", "kod_heldout")
KOD_DEFAULTS = {**DEFAULTS, "practice": "kodcode", "k": 4, "practice_n": 1000}


class KodForge(Forge):
    def __init__(self, run: str, cfg: dict | None = None, log=print):
        super().__init__(run, {**KOD_DEFAULTS, **(cfg or {})}, log)
        exam_texts = ([t["prompt"].split("\nYour code should pass")[0] for t in self.tasks["mbpp_test"]]
                      + [t["stub"] for t in self.tasks["humaneval"]])
        K = kodcode.load(exam_texts, n_practice=self.cfg["practice_n"], seed=0)   # pool fixed across seeds
        self.tasks["train"], self.tasks["kod_heldout"] = K["practice"], K["heldout"]
        self.state["pool_stats"] = K["stats"]

    def _verify(self, tasks: list[dict], codes: list[str]) -> list[dict]:
        if tasks and tasks[0].get("kind") == "pytest":
            return kodcode.run_many([(c, t["test"], t["entry"]) for t, c in zip(tasks, codes)])
        return verify.run_many([(data.program(t, c), t["entry"]) for t, c in zip(tasks, codes)])

    def examine(self, name: str, adapter: str | None) -> dict:
        if name in self.state["results"]:
            return self.state["results"][name]
        from . import model as M
        import torch
        self.log(f"[{name}] exam (greedy pass@1)")
        mdl, tok = M.load(self.cfg["model"], adapter)
        res = {}
        for exam in EXAMS:
            tasks = self.tasks[exam]
            outs = M.sample(mdl, tok, [t["prompt"] for t in tasks], n=1, temperature=0.0,
                            max_new_tokens=self.cfg["max_new_tokens"], batch_size=self.cfg["eval_batch"], log=lambda *a: None)
            ver = self._verify(tasks, [verify.extract_code(o[0]) for o in outs])
            res[exam] = {"pass": [int(v["status"] == "pass") for v in ver], "status": dict(Counter(v["status"] for v in ver))}
            with open(self.dir / f"exam_{name}_{exam}.jsonl", "w", encoding="utf-8") as f:
                for t, o, v in zip(tasks, outs, ver):
                    f.write(json.dumps({"id": t["id"], "status": v["status"], "output": o[0]}) + "\n")
            k = sum(res[exam]["pass"])
            self.log(f"[{name}] {exam}: {k}/{len(tasks)} = {100 * k / len(tasks):.1f}%  {res[exam]['status']}")
            # Per-problem pass/fail as one string: on Colab the log goes into the cell output, which is autosaved
            # with the notebook, so the paired tests can be redone even if the VM dies before results are copied off.
            self.log(f"[{name}] {exam} passbits {''.join(map(str, res[exam]['pass']))}")
        del mdl
        torch.cuda.empty_cache()
        self.state["results"][name] = res
        self.save()
        return res

    def practice(self, it: int, adapter: str | None) -> list[dict]:
        p = self.dir / f"samples_it{it}.jsonl"
        if p.exists():
            return [json.loads(l) for l in open(p, encoding="utf-8")]
        from . import model as M
        import torch
        tasks = self.tasks["train"]
        self.log(f"[iter {it}] practice: {len(tasks)} KodCode problems x {self.cfg['k']} samples")
        mdl, tok = M.load(self.cfg["model"], adapter)
        outs = M.sample(mdl, tok, [t["prompt"] for t in tasks], n=self.cfg["k"], temperature=self.cfg["temperature"],
                        max_new_tokens=self.cfg["max_new_tokens"], batch_size=self.cfg["sample_batch"],
                        seed=self.cfg["seed"] + it, log=self.log)
        del mdl
        torch.cuda.empty_cache()
        flat_t, meta = [], []
        for t, os_ in zip(tasks, outs):
            for o in os_:
                code = verify.extract_code(o)
                flat_t.append(t)
                meta.append({"id": t["id"], "prompt": t["prompt"], "output": o, "code": code})
        ver = self._verify(flat_t, [m["code"] for m in meta])
        rows = [{**m, "status": v["status"]} for m, v in zip(meta, ver)]
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return rows

    def report(self) -> None:
        R, st = self.state["results"], self.state
        if "base" not in R:
            return
        n_pool = len(self.tasks["train"])
        L = [f"# Ouroboros v2.1 (forge, broad practice): run `{self.dir.name}`\n",
             f"Model `{self.cfg['model']}` self-training on {n_pool} varied KodCode problems (not MBPP). "
             f"Seed {self.cfg['seed']}. Started {st['created']}.\n",
             f"Pool: {st.get('pool_stats')}\n",
             "Exams (greedy pass@1, never trained on): MBPP-test (500, now out-of-distribution), HumanEval (164, "
             "out-of-distribution), KodCode held-out (in-distribution). Paired vs base: fixed/broken, exact McNemar p.\n",
             "| Model | " + " | ".join(f"{e} | vs base" for e in EXAMS) + " |", "|---" * (1 + 2 * len(EXAMS)) + "|"]
        order = ["base", "iter1_unverified"] + [f"iter{i}" for i in range(1, self.cfg["iterations"] + 1)]
        for name in order:
            if name not in R:
                continue
            cells = []
            for exam in EXAMS:
                ps, bs = R[name][exam]["pass"], R["base"][exam]["pass"]
                k, n = sum(ps), len(ps)
                lo, hi = wilson(k, n)
                cells.append(f"{100 * k / n:.1f}% ({100 * lo:.0f}–{100 * hi:.0f})")
                if name == "base":
                    cells.append("-")
                else:
                    b = sum(1 for x, y in zip(ps, bs) if x and not y)
                    c = sum(1 for x, y in zip(ps, bs) if y and not x)
                    cells.append(f"+{b}/-{c}, p={mcnemar_p(b, c):.3f}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        if st.get("practice"):
            L.append(f"\n## Practice rounds\n\n| Round | Solved at least once (of {n_pool}) | Sample pass rate | Verified pairs |")
            L.append("|---|---|---|---|")
            for k, v in st["practice"].items():
                L.append(f"| {k} | {v['solved_at_least_once']} | {100 * v['sample_pass_rate']:.1f}% | {v['verified_pairs']} |")
        if st.get("training"):
            L.append("\n## Training runs\n")
            for k, v in st["training"].items():
                L.append(f"- `{k}`: {v['examples']} examples, {v['steps']} steps, final loss {v['final_loss']}, {v['seconds']} s")
        L.append("\n> KodCode is CC BY-NC 4.0 (research use only). Practice problems were decontaminated against both "
                 "exams (dropped if they share >= 50% of an exam problem's word 5-grams). One training seed per run.")
        (self.dir / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="ouroboros.forge.loop_kod")
    ap.add_argument("--run", default="kod_s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int)
    a = ap.parse_args(argv)
    from ..__main__ import _take_lock
    run_dir = RUNS_DIR / "forge" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = _take_lock(run_dir)
    try:
        cfg = {"seed": a.seed, **({"iterations": a.iterations} if a.iterations else {})}
        KodForge(a.run, cfg).run()
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
