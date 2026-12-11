"""The evolution loop. Fully autonomous: no human approval anywhere in the loop.

Each iteration:
  1. pick a parent from the archive (score-weighted, novelty-weighted, DGM-style)
  2. run the PARENT'S OWN improve() to propose an edit to itself      (self-modification)
  3. static integrity check -> screen on a few tasks -> full selection eval
  4. valid children join the archive (stepping stones are kept, not just the best)
  5. if a child clearly beats the current level holder on selection, re-test it on the HELD-OUT set;
     a level-up is declared only if the held-out gain is statistically significant (paired bootstrap)
"""
from __future__ import annotations

import json
import random
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

from . import evaluator, report
from .config import RUNS_DIR, SEED_DIR
from .contract import render as render_contract
from .genome import GenomeError, apply_files, build_memo_index, code_files, copy_code, digest, static_check
from .stats import paired_bootstrap, sigmoid, wilson
from .tasks import splits


class InfraError(RuntimeError):
    """LLM backend down etc. - not the genome's fault; the attempt is not counted."""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _tail(s, n):
    s = s or ""
    return s if len(s) <= n else "..." + s[-n:]


def _infra(text: str | None) -> bool:
    return bool(text) and "LLMError" in text


class Run:
    def __init__(self, name: str, cfg: dict, use_new_config: bool = False):
        self.name = name
        self.dir = RUNS_DIR / name
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg_p = self.dir / "config.json"
        if cfg_p.exists() and not use_new_config:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        self.cfg = cfg
        sp = splits(cfg)
        self.sel, self.screen, self.test = sp["selection"], sp["screen"], sp["test"]
        self.task_by_id = {t["id"]: t for t in sp["all"]}
        self.memo = build_memo_index(sp["all"])
        self.contract = render_contract(cfg)
        self.state = self._load("state.json", None)
        self.archive: list[dict] = self._load("archive.json", [])

    # ---------- persistence ----------
    def _load(self, fn, default):
        p = self.dir / fn
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def _save(self, fn, obj):
        p = self.dir / fn
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        tmp.replace(p)

    def save(self):
        self._save("state.json", self.state)
        self._save("archive.json", self.archive)
        report.write(self)

    def event(self, kind: str, **kw):
        with open(self.dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": now(), "kind": kind, **kw}) + "\n")

    def attempts(self) -> list[dict]:
        p = self.dir / "attempts.jsonl"
        if not p.exists():
            return []
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def _log_attempt(self, att: dict):
        with open(self.dir / "attempts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(att) + "\n")

    def gdir(self, gid: str) -> Path:
        return self.dir / "genomes" / gid

    def code_dir(self, gid: str) -> Path:
        return self.gdir(gid) / "code"

    def entry(self, gid: str) -> dict:
        return next(e for e in self.archive if e["id"] == gid)

    def save_recs(self, gid, split, recs):
        with open(self.gdir(gid) / f"eval_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def load_recs(self, gid, split) -> list[dict]:
        p = self.gdir(gid) / f"eval_{split}.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def stop_requested(self) -> bool:
        return (self.dir / "STOP").exists()

    def _new_id(self) -> str:
        i = self.state["next_id"]
        self.state["next_id"] += 1
        return f"g{i:04d}"

    def _tokens(self, role: str, recs_or_rec):
        t = self.state["tokens"]
        items = recs_or_rec if isinstance(recs_or_rec, list) else [recs_or_rec]
        for r in items:
            t[f"{role}_calls"] += r.get("calls", 0) or 0
            t[f"{role}_in"] += r.get("in_tokens", 0) or 0
            t[f"{role}_out"] += r.get("out_tokens", 0) or 0

    def _evaluate(self, gid: str, tasks: list[dict], tag: str) -> list[dict]:
        recs, fatal = evaluator.evaluate(self.code_dir(gid), tasks, self.cfg, self.gdir(gid) / f"worker_{tag}.log")
        self._tokens("solver", recs)
        n_infra = sum(1 for r in recs if _infra(r.get("error")))
        if n_infra >= max(2, len(recs) // 2):
            raise InfraError(f"{n_infra}/{len(recs)} tasks hit LLM backend errors: "
                             + _tail(next(r["error"] for r in recs if _infra(r.get("error"))), 300))
        if fatal:
            for r in recs:
                if not r["passed"] and not r.get("error"):
                    r["error"] = _tail(fatal, 1500)
        return recs

    # ---------- init ----------
    def init(self, log=print):
        if self.state is not None:
            return
        self.state = {"name": self.name, "created": now(), "iteration": 0, "next_id": 1, "level": 0,
                      "level_holder": "g0000", "levels": [], "elapsed_s": 0.0,
                      "tokens": {k: 0 for k in ("solver_calls", "solver_in", "solver_out",
                                                "meta_calls", "meta_in", "meta_out")}}
        gid = "g0000"
        copy_code(SEED_DIR, self.code_dir(gid))
        static_check(self.code_dir(gid), self.memo)
        t0 = time.time()
        log(f"[init] evaluating seed genome on {len(self.sel)} selection tasks ...")
        recs = self._evaluate(gid, self.sel, "selection")
        self.save_recs(gid, "selection", recs)
        s = evaluator.summarize(recs)
        e = {"id": gid, "parent": None, "gen": 0, "created": now(), "summary": "seed genome (single LLM call)",
             "digest": digest(code_files(self.code_dir(gid))), "sel_score": s["score"], "stats": s,
             "screen_score": None, "test_score": None, "test_ci": None, "n_attempts": 0, "n_children": 0,
             "inherited": False, "iteration": 0}
        self.archive = [e]
        log(f"[init] seed selection score {s['score']:.3f}; evaluating on {len(self.test)} HELD-OUT tasks ...")
        self._test_eval(e)
        self.state["levels"].append({"level": 0, "genome": gid, "test_score": e["test_score"], "test_ci": e["test_ci"],
                                     "sel_score": e["sel_score"], "delta_prev": 0.0, "delta_seed": 0.0, "p": None,
                                     "iteration": 0, "time": now(), "summary": e["summary"],
                                     "avg_calls": s["avg_calls"]})
        self.state["elapsed_s"] += time.time() - t0
        self.event("init", genome=gid, sel=e["sel_score"], test=e["test_score"])
        self.save()
        log(f"[init] LEVEL 0 baseline: held-out {e['test_score']:.1%} "
            f"(95% CI {e['test_ci'][0]:.1%}-{e['test_ci'][1]:.1%})")

    def _test_eval(self, e: dict):
        recs = self._evaluate(e["id"], self.test, "test")
        self.save_recs(e["id"], "test", recs)
        k = sum(r["passed"] for r in recs)
        e["test_score"] = round(k / len(recs), 4)
        e["test_ci"] = [round(x, 4) for x in wilson(k, len(recs))]
        e["test_stats"] = evaluator.summarize(recs)

    # ---------- evolution ----------
    def select_parent(self, rng: random.Random) -> dict:
        ev = self.cfg["evolve"]
        scores = [e["sel_score"] for e in self.archive]
        a0 = sum(scores) / len(scores) if ev["alpha0"] == "mean" else float(ev["alpha0"])
        w = [sigmoid(ev["lambda"] * (e["sel_score"] - a0)) / (1 + e["n_attempts"]) for e in self.archive]
        return rng.choices(self.archive, weights=w)[0]

    def lineage(self, gid: str) -> list[str]:
        chain, cur = [], gid
        while cur:
            chain.append(cur)
            cur = self.entry(cur)["parent"]
        return chain

    def build_ctx(self, parent: dict, rng: random.Random) -> dict:
        recs = self.load_recs(parent["id"], "selection")
        fails = [r for r in recs if not r["passed"]]
        rng.shuffle(fails)
        failures = []
        for r in fails[: self.cfg["evolve"]["failures_shown"]]:
            t = self.task_by_id[r["id"]]
            failures.append({"id": r["id"], "prompt": t["prompt"], "visible_tests": t["visible_tests"],
                             "code": (r.get("code") or "")[:2500], "error": _tail(r.get("error"), 1200),
                             "visible_ok": r["visible_ok"], "visible_error": r.get("visible_error", ""),
                             "notes": (r.get("notes") or [])[:10]})
        lin = set(self.lineage(parent["id"]))
        history = []
        for a in self.attempts():
            if a.get("parent") in lin and a.get("outcome") not in ("infra_error", "harness_error"):
                if a["outcome"] == "accepted":
                    d = a.get("delta", 0)
                    if d > 0.005:
                        oc = f"IMPROVED score by {d:+.3f}"
                    elif d < -0.005:
                        oc = f"valid but score DROPPED {d:+.3f}"
                    else:
                        oc = "valid but NO score change - this idea did not help; try a different lever"
                else:
                    oc = f"rejected ({a['outcome']}: {_tail(a.get('reason', ''), 120)})"
                history.append({"summary": a.get("summary") or "(no summary)", "outcome": oc,
                                "target": ",".join(a.get("changed", [])) or "?"})
        top = sorted(self.archive, key=lambda e: -e["sel_score"])[:8]
        return {"contract": self.contract, "genome_id": parent["id"], "seed": rng.randrange(2 ** 31),
                "source": code_files(self.code_dir(parent["id"])), "stats": evaluator.summarize(recs),
                "failures": failures, "history": history[-12:],
                "archive": [{"id": e["id"], "score": e["sel_score"], "summary": e["summary"]} for e in top]}

    def _reject(self, att: dict, outcome: str, reason: str, log) -> dict:
        att.update(outcome=outcome, reason=_tail(reason, 2000), seconds=round(time.time() - att["_t0"], 1))
        att.pop("_t0", None)
        self._log_attempt(att)
        log(f"[it {att['iter']}] {att['child']} <- {att['parent']} | {_tail(att.get('summary', ''), 90)} | "
            f"REJECTED {outcome}: {_tail(reason.splitlines()[-1] if reason else '', 100)}")
        return att

    def iterate(self, log=print) -> dict:
        it = self.state["iteration"] + 1
        n_arch = len(self.archive)
        try:
            return self._iterate(it, log)
        except Exception as ex:
            # backend outage or harness bug - not the genome's fault: roll back so the parent isn't penalised
            del self.archive[n_arch:]
            for e in self.archive:
                if "_snap" in e:
                    e["n_attempts"], e["n_children"] = e["_snap"]
            self.state["iteration"] = it - 1
            kind = "infra_error" if isinstance(ex, InfraError) else "harness_error"
            self._log_attempt({"iter": it, "outcome": kind, "reason": _tail(f"{type(ex).__name__}: {ex}", 800),
                               "time": now()})
            raise
        finally:
            for e in self.archive:
                e.pop("_snap", None)

    def _iterate(self, it: int, log) -> dict:
        ev = self.cfg["evolve"]
        for e in self.archive:
            e["_snap"] = (e["n_attempts"], e["n_children"])
        rng = random.Random(ev["seed"] * 1_000_003 + it)
        parent = self.select_parent(rng)
        cid = self._new_id()
        att = {"iter": it, "parent": parent["id"], "child": cid, "time": now(), "_t0": time.time()}
        gdir, pdir, cdir = self.gdir(cid), self.code_dir(parent["id"]), self.code_dir(cid)
        gdir.mkdir(parents=True, exist_ok=True)

        # 1. self-modification: the parent's own improve() proposes the child
        res = evaluator.run_improve(pdir, self.build_ctx(parent, rng), self.cfg, gdir / "improve.log")
        self._tokens("meta", res)
        if _infra(res.get("error")):
            raise InfraError(_tail(res["error"], 400))
        parent["n_attempts"] += 1
        self.state["iteration"] = it
        att["summary"] = res.get("summary", "")
        (gdir / "proposal.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        if res.get("error") or not res.get("files"):
            notes = " | ".join(res.get("notes") or [])
            return self._reject(att, "improve_failed", (res.get("error") or "no files proposed")
                                + (f" | improver notes: {notes}" if notes else ""), log)

        # 2. build + static integrity check
        copy_code(pdir, cdir)
        try:
            att["changed"] = apply_files(cdir, res["files"], self.cfg["limits"])
            static_check(cdir, self.memo)
        except GenomeError as e:
            return self._reject(att, "invalid", str(e), log)
        fc, fp = code_files(cdir), code_files(pdir)
        if fc == fp:
            return self._reject(att, "no_change", "proposal identical to parent", log)

        # 3. evaluation (inherit if only the improver changed and the solver does not import it)
        solve_side_same = ({k: v for k, v in fc.items() if k != "improver.py"}
                           == {k: v for k, v in fp.items() if k != "improver.py"})
        imports_improver = any(re.search(r"^\s*(import|from)\s+improver\b", v, re.M)
                               for k, v in fc.items() if k.endswith(".py") and k != "improver.py")
        inherited = solve_side_same and not imports_improver
        precs = self.load_recs(parent["id"], "selection")
        if inherited:
            recs = precs
            screen_score = None
        else:
            screen_ids = {t["id"] for t in self.screen}
            srecs = self._evaluate(cid, self.screen, "screen")
            self.save_recs(cid, "screen", srecs)
            screen_score = sum(r["passed"] for r in srecs) / len(srecs)
            pscreen = sum(r["passed"] for r in precs if r["id"] in screen_ids) / len(screen_ids)
            if screen_score < pscreen - ev["screen_margin"]:
                crash = next((r["error"] for r in srecs if r.get("error")), "")
                return self._reject(att, "screened_out",
                                    f"screen {screen_score:.2f} vs parent {pscreen:.2f}"
                                    + (f"; example error: {_tail(crash, 600)}" if crash else ""), log)
            recs = srecs + self._evaluate(cid, self.sel[len(self.screen):], "selection")
        self.save_recs(cid, "selection", recs)
        s = evaluator.summarize(recs)
        e = {"id": cid, "parent": parent["id"], "gen": parent["gen"] + 1, "created": now(),
             "summary": att["summary"] or "(no summary)", "digest": digest(fc), "sel_score": s["score"],
             "stats": s, "screen_score": screen_score, "test_score": None, "test_ci": None, "n_attempts": 0,
             "n_children": 0, "inherited": inherited, "iteration": it}
        self.archive.append(e)
        parent["n_children"] += 1
        att.update(outcome="accepted", delta=round(s["score"] - parent["sel_score"], 4), sel=s["score"],
                   inherited=inherited)

        # 4. level check on the held-out set
        holder = self.entry(self.state["level_holder"])
        if not inherited and s["score"] >= holder["sel_score"] + ev["test_trigger_margin"]:
            log(f"[it {it}] {cid} selection {s['score']:.3f} > level holder {holder['sel_score']:.3f}; "
                f"confirming on {len(self.test)} held-out tasks ...")
            self._test_eval(e)
            a = {r["id"]: int(r["passed"]) for r in self.load_recs(cid, "test")}
            b = {r["id"]: int(r["passed"]) for r in self.load_recs(holder["id"], "test")}
            ids = sorted(a)
            diff, p = paired_bootstrap([a[i] for i in ids], [b[i] for i in ids], seed=it)
            att["test"] = {"score": e["test_score"], "vs_holder": round(diff, 4), "p": round(p, 4)}
            if diff > 0 and p < ev["levelup_p"]:
                self._level_up(e, diff, p, it, log)
            else:
                log(f"[it {it}] not confirmed on held-out: {e['test_score']:.1%} vs holder "
                    f"{holder['test_score']:.1%} (diff {diff:+.3f}, p={p:.3f}) - selection win was noise/overfit")
        att["seconds"] = round(time.time() - att.pop("_t0"), 1)
        self._log_attempt(att)
        log(f"[it {it}] {cid} <- {parent['id']} | {_tail(att['summary'], 90)} | accepted sel={s['score']:.3f} "
            f"({att['delta']:+.3f}){' [inherited]' if inherited else ''} | {att['seconds'] / 60:.1f} min")
        return att

    def _level_up(self, e: dict, diff: float, p: float, it: int, log):
        seed_test = self.state["levels"][0]["test_score"]
        self.state["level"] += 1
        self.state["level_holder"] = e["id"]
        lv = {"level": self.state["level"], "genome": e["id"], "test_score": e["test_score"], "test_ci": e["test_ci"],
              "sel_score": e["sel_score"], "delta_prev": round(diff, 4), "delta_seed": round(e["test_score"] - seed_test, 4),
              "p": round(p, 4), "iteration": it, "time": now(), "summary": e["summary"],
              "avg_calls": e["stats"]["avg_calls"]}
        self.state["levels"].append(lv)
        e["level"] = lv["level"]
        self.event("level_up", **lv)
        bar = "=" * 72
        log(f"\n{bar}\n  OUROBOROS LEVEL UP -> LEVEL {lv['level']}\n"
            f"  genome {e['id']}: held-out {e['test_score']:.1%} (95% CI {e['test_ci'][0]:.1%}-{e['test_ci'][1]:.1%})\n"
            f"  {lv['delta_prev']:+.1%} vs previous level (p={p:.3f}), {lv['delta_seed']:+.1%} vs seed\n"
            f"  change: {_tail(e['summary'], 120)}\n{bar}\n")

    def run(self, max_iterations: int = 0, max_hours: float = 0, log=print):
        self.init(log)
        t_start, done, infra_streak, err_streak = time.time(), 0, 0, 0
        log(f"[run] {self.name}: level {self.state['level']}, archive {len(self.archive)}, "
            f"iteration {self.state['iteration']}. Stop: create {self.dir / 'STOP'} or Ctrl+C.")
        while True:
            if self.stop_requested():
                log("[run] STOP file found - stopping.")
                break
            if max_iterations and done >= max_iterations:
                break
            if max_hours and (time.time() - t_start) / 3600 >= max_hours:
                break
            t0 = time.time()
            try:
                self.iterate(log)
                infra_streak = err_streak = 0
                done += 1
            except InfraError as ex:
                infra_streak += 1
                self.event("infra_error", error=str(ex))
                log(f"[run] LLM backend problem ({infra_streak}/5): {_tail(str(ex), 200)}")
                if infra_streak >= 5:
                    log("[run] backend keeps failing - stopping. Is Ollama running?")
                    break
                time.sleep(30)
            except Exception:
                err_streak += 1
                tb = traceback.format_exc()
                self.event("harness_error", error=tb[-3000:])
                log(f"[run] harness error ({err_streak}/3):\n{_tail(tb, 1500)}")
                if err_streak >= 3:
                    log("[run] repeated harness errors - stopping.")
                    break
            finally:
                self.state["elapsed_s"] += time.time() - t0
                self.save()
        self.save()
        log(f"[run] done. Level {self.state['level']}. Report: {self.dir / 'REPORT.md'}")
