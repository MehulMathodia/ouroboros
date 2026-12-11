"""The v2 self-improvement loop (expert iteration / ReST-EM) and its report.

  iteration 0: examine the base model (greedy pass@1 on MBPP-test and HumanEval)
  iteration t: the current model samples k solutions per practice problem -> verifier keeps the correct ones ->
               a fresh LoRA is trained FROM THE BASE MODEL on them -> examine -> the new model samples next round
  ablation:    at iteration 1, also train on the same number of UNVERIFIED samples. If that helps as much, the
               gain comes from fine-tuning on its own outputs (format, style), not from the verifier.

Resumable: every finished stage is recorded in state.json and skipped on restart.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

from ..config import RUNS_DIR
from . import data, verify

DEFAULTS = {"model": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "iterations": 3, "k": 8, "temperature": 0.8,
            "max_new_tokens": 512, "cap_per_problem": 4, "epochs": 2, "lr": 1e-4, "lora_r": 16,
            "sample_batch": 64, "eval_batch": 32, "ablation": True, "seed": 0}


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test: b = fixed (fail->pass), c = broken (pass->fail)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _norm_code(code: str) -> str:
    code = re.sub(r"#.*", "", code)
    return re.sub(r"\s+", " ", code).strip()


class Forge:
    def __init__(self, run: str, cfg: dict | None = None, log=print):
        self.dir = RUNS_DIR / "forge" / run
        self.dir.mkdir(parents=True, exist_ok=True)
        sp = self.dir / "state.json"
        self.state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else \
            {"cfg": {**DEFAULTS, **(cfg or {})}, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
        self.cfg = self.state["cfg"]
        self._logf = open(self.dir / "forge.log", "a", encoding="utf-8")
        self._print = log
        self.tasks = data.splits()

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        self._print(line)
        self._logf.write(line + "\n")
        self._logf.flush()

    def save(self) -> None:
        tmp = self.dir / "state.tmp"
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        tmp.replace(self.dir / "state.json")
        self.report()

    # ---------- stages ----------
    def examine(self, name: str, adapter: str | None) -> dict:
        if name in self.state["results"]:
            return self.state["results"][name]
        from . import model as M
        self.log(f"[{name}] exam (greedy pass@1)")
        mdl, tok = M.load(self.cfg["model"], adapter)
        res = {}
        for exam in ("mbpp_test", "humaneval"):
            tasks = self.tasks[exam]
            outs = M.sample(mdl, tok, [t["prompt"] for t in tasks], n=1, temperature=0.0,
                            max_new_tokens=self.cfg["max_new_tokens"], batch_size=self.cfg["eval_batch"],
                            log=lambda *a: None)
            ver = verify.run_many([(data.program(t, verify.extract_code(o[0])), t["entry"]) for t, o in zip(tasks, outs)])
            res[exam] = {"pass": [int(v["status"] == "pass") for v in ver],
                         "status": dict(Counter(v["status"] for v in ver))}
            with open(self.dir / f"exam_{name}_{exam}.jsonl", "w", encoding="utf-8") as f:
                for t, o, v in zip(tasks, outs, ver):
                    f.write(json.dumps({"id": t["id"], "status": v["status"], "output": o[0]}) + "\n")
            k = sum(res[exam]["pass"])
            self.log(f"[{name}] {exam}: {k}/{len(tasks)} = {100 * k / len(tasks):.1f}%  {res[exam]['status']}")
            # Per-problem pass/fail as one string: on Colab the log goes into the cell output, which is autosaved
            # with the notebook, so the paired tests can be redone even if the VM dies before results are copied off.
            self.log(f"[{name}] {exam} passbits {''.join(map(str, res[exam]['pass']))}")
        del mdl
        import torch
        torch.cuda.empty_cache()
        self.state["results"][name] = res
        self.save()
        return res

    def practice(self, it: int, adapter: str | None) -> list[dict]:
        """The current model attempts every practice problem k times; the verifier labels every attempt."""
        p = self.dir / f"samples_it{it}.jsonl"
        if p.exists():
            return [json.loads(l) for l in open(p, encoding="utf-8")]
        from . import model as M
        self.log(f"[iter {it}] practice: {len(self.tasks['train'])} problems x {self.cfg['k']} samples")
        mdl, tok = M.load(self.cfg["model"], adapter)
        tasks = self.tasks["train"]
        outs = M.sample(mdl, tok, [t["prompt"] for t in tasks], n=self.cfg["k"], temperature=self.cfg["temperature"],
                        max_new_tokens=self.cfg["max_new_tokens"], batch_size=self.cfg["sample_batch"],
                        seed=self.cfg["seed"] + it, log=self.log)
        del mdl
        import torch
        torch.cuda.empty_cache()
        jobs, meta = [], []
        for t, os_ in zip(tasks, outs):
            for o in os_:
                code = verify.extract_code(o)
                jobs.append((data.program(t, code), t["entry"]))
                meta.append({"id": t["id"], "prompt": t["prompt"], "output": o, "code": code})
        ver = verify.run_many(jobs)
        rows = [{**m, "status": v["status"]} for m, v in zip(meta, ver)]
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return rows

    def build_sets(self, rows: list[dict], it: int) -> tuple[list, list, dict]:
        """Verified set: up to cap unique correct solutions per problem. Unverified set: same size, random."""
        rng = random.Random(self.cfg["seed"] + 100 + it)
        by_id: dict[str, list] = {}
        for r in rows:
            by_id.setdefault(r["id"], []).append(r)
        verified = []
        for rid, rs in by_id.items():
            seen = set()
            for r in rs:
                if r["status"] == "pass" and _norm_code(r["code"]) not in seen and len(seen) < self.cfg["cap_per_problem"]:
                    seen.add(_norm_code(r["code"]))
                    verified.append((r["prompt"], r["output"]))
        unverified = [(r["prompt"], r["output"]) for r in rng.sample(rows, min(len(verified), len(rows)))]
        solved = sum(any(r["status"] == "pass" for r in rs) for rs in by_id.values())
        stats = {"problems": len(by_id), "solved_at_least_once": solved, "samples": len(rows),
                 "sample_pass_rate": round(sum(r["status"] == "pass" for r in rows) / max(1, len(rows)), 4),
                 "verified_pairs": len(verified), "status": dict(Counter(r["status"] for r in rows))}
        return verified, unverified, stats

    def train(self, name: str, pairs: list) -> str:
        out = self.dir / "adapters" / name
        if (out / "adapter_config.json").exists():
            return str(out)
        from . import model as M
        self.log(f"[{name}] LoRA training on {len(pairs)} examples (from the base model)")
        info = M.train_lora(self.cfg["model"], pairs, out, epochs=self.cfg["epochs"], lr=self.cfg["lr"],
                            r=self.cfg["lora_r"], alpha=2 * self.cfg["lora_r"], seed=self.cfg["seed"], log=self.log)
        self.state.setdefault("training", {})[name] = info
        self.save()
        return str(out)

    def run(self) -> None:
        self.log(f"forge run {self.dir.name}: {self.cfg}")
        self.examine("base", None)
        adapter = None
        for it in range(1, self.cfg["iterations"] + 1):
            rows = self.practice(it, adapter)
            verified, unverified, stats = self.build_sets(rows, it)
            self.state.setdefault("practice", {})[f"iter{it}"] = stats
            self.log(f"[iter {it}] practice: solved {stats['solved_at_least_once']}/{stats['problems']} problems at least "
                     f"once, sample pass rate {100 * stats['sample_pass_rate']:.1f}%, {stats['verified_pairs']} verified pairs")
            self.save()
            if it == 1 and self.cfg["ablation"]:
                self.examine("iter1_unverified", self.train("iter1_unverified", unverified))
            adapter = self.train(f"iter{it}", verified)
            self.examine(f"iter{it}", adapter)
        self.log(f"done. Report: {self.dir / 'REPORT.md'}")

    # ---------- report ----------
    def report(self) -> None:
        R, st = self.state["results"], self.state
        if "base" not in R:
            return
        L = [f"# Ouroboros v2 (forge): run `{self.dir.name}`\n",
             f"Model `{self.cfg['model']}` improving its own weights by training on its own verified solutions. "
             f"Started {st['created']}.\n",
             "Exams are greedy pass@1 on problems never trained on: MBPP test split (500) and HumanEval (164). "
             "'Fixed/broken' compare each problem with the base model (paired); p is an exact McNemar test.\n",
             "| Model | MBPP-test pass@1 (95% CI) | vs base: fixed / broken, p | HumanEval pass@1 (95% CI) | vs base: fixed / broken, p |",
             "|---|---|---|---|---|"]
        order = ["base", "iter1_unverified"] + [f"iter{i}" for i in range(1, self.cfg["iterations"] + 1)]
        for name in order:
            if name not in R:
                continue
            cells = []
            for exam in ("mbpp_test", "humaneval"):
                ps, bs = R[name][exam]["pass"], R["base"][exam]["pass"]
                k, n = sum(ps), len(ps)
                lo, hi = wilson(k, n)
                cells.append(f"{100 * k / n:.1f}% ({100 * lo:.1f}–{100 * hi:.1f})")
                if name == "base":
                    cells.append("-")
                else:
                    b = sum(1 for x, y in zip(ps, bs) if x and not y)
                    c = sum(1 for x, y in zip(ps, bs) if y and not x)
                    cells.append(f"+{b} / -{c}, p={mcnemar_p(b, c):.3f}")
            label = {"iter1_unverified": "iter 1, UNVERIFIED (ablation)"}.get(name, name)
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L.append("\n## Why it failed (MBPP-test), per model\n")
        L.append("`wrong_name` and `syntax_error` are mostly format problems; `wrong_answer`, `runtime_error` and "
                 "`timeout` are real programming errors. Gains that only shrink `wrong_name` are format learning, "
                 "not better programming.\n")
        cats = ["pass", "wrong_answer", "runtime_error", "wrong_name", "syntax_error", "timeout"]
        L.append("| Model | " + " | ".join(cats) + " |")
        L.append("|---" * (len(cats) + 1) + "|")
        for name in order:
            if name in R:
                s = R[name]["mbpp_test"]["status"]
                L.append(f"| {name} | " + " | ".join(str(s.get(c, 0)) for c in cats) + " |")
        if st.get("practice"):
            L.append("\n## Practice rounds (training data the model generated for itself)\n")
            L.append("| Round | Practice problems solved at least once (of 464) | Sample pass rate | Verified training pairs |")
            L.append("|---|---|---|---|")
            for k, v in st["practice"].items():
                L.append(f"| {k} | {v['solved_at_least_once']} | {100 * v['sample_pass_rate']:.1f}% | {v['verified_pairs']} |")
        if st.get("training"):
            L.append("\n## Training runs\n")
            for k, v in st["training"].items():
                L.append(f"- `{k}`: {v['examples']} examples, {v['steps']} optimizer steps, final loss {v['final_loss']}, {v['seconds']} s")
        L.append("\n> Limits: one training seed per round (seed-to-seed variance not yet measured); MBPP and HumanEval are "
                 "public, so the base model may have seen them in pretraining. That affects the absolute scores, not "
                 "the paired comparison with the base model.")
        (self.dir / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
