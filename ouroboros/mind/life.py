"""The agent's life: self-directed practice episodes, periodic exams on held-out datasets, levels.

Nobody gives it tasks. Each episode it reads its own state (level, exam weaknesses, notes, skills, lessons),
chooses a goal, and pursues it with tools. Exams are run by the harness on datasets it may never practice on;
its level is the average balanced-accuracy points it gains over a default model on those datasets.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
import traceback
from pathlib import Path

from ..config import DEFAULTS, RUNS_DIR
from .brain import Brain, BrainError, OutOfQuota
from .memory import Memory
from .tools import Toolbox, copy_skills
from . import judge

MISSION = ("Become as capable as possible at machine learning on tabular data: given any dataset, produce models "
           "that beat strong baselines on unseen data. Keep improving yourself, indefinitely, without anyone telling "
           "you what to do.")

RULES = """How your world works:
- You live across episodes. Only these persist between episodes: notes.md (your operating manual; rewrite it with
  update_notes), lessons (remember), skills (Python modules you save with save_skill, importable in run_python in
  every future episode and exam), and files in your workspace.
- Practice: list_datasets / dataset_info -> start_challenge(dataset_id) gives challenges/<id>/train.csv, test.csv,
  README.md. submit(...) is scored by an independent judge on hidden labels against a default HistGradientBoosting
  baseline. Submissions per challenge are limited: use cross-validation on train.csv, submit only your best.
- Exams: periodically the harness examines you on held-out datasets you can never practice on, with only your skills
  and notes, a small tool budget and ONE submission each. Exam score = average balanced-accuracy points you gain over
  a default HistGradientBoosting model. Your LEVEL = your mean score over the latest 3 exams minus your no-learning
  baseline (your birth exam and control exams taken with your memory wiped): it counts only what you gained by
  improving yourself. Build skills that are general and fast enough to apply under a tight budget.
  In exams, notes/lessons/skills cannot be changed; anything you write there is discarded.
- Getting what you need: web_search (Wikipedia, StackExchange, GitHub, arXiv), fetch_url (read any public page,
  e.g. library docs or papers), search_papers (arXiv), download (any public file), pip_install (any PyPI package,
  binary wheels). You also know a lot already: use your own knowledge first, look things up when unsure.
- Limits (enforced): <<LIMITS>>
  writes only inside your workspace. You cannot create accounts, spend money, use credentials, contact people, or
  touch the judge or exam data.
- Be efficient: every tool call spends budget. Do substantial work per run_python call and print compact results."""


# Bump whenever MISSION or RULES change. Every exam and control stores it, so REPORT.md shows which exams saw which
# prompt (a prompt change between exams is a possible confound for the level).
RULES_VERSION = "2026-12-11"      # corrected the level description (was "points gained since your birth exam")
OLD_RULES = "2026-12-10"          # exams recorded before versioning existed
MAX_REPLY_CHARS = 4000            # longer assistant text is clipped in the context (not in the log)


def _settings(cfg: dict) -> tuple[dict, dict]:
    return ({**DEFAULTS["mind"]["limits"], **cfg.get("limits", {})},
            {**DEFAULTS["mind"]["security"], **cfg.get("security", {})})


def rules_text(cfg: dict) -> str:
    """RULES with the limits filled in from config.toml, so the agent is told exactly what is enforced."""
    lim, sec = _settings(cfg)
    what = {(False, False): "has no network and no subprocesses (use n_jobs=1 or threads)",
            (True, False): "has network access but no subprocesses (use n_jobs=1 or threads)",
            (False, True): "has no network (subprocesses are allowed)",
            (True, True): "has network access and may start subprocesses"}[(bool(sec["sandbox_network"]),
                                                                            bool(sec["sandbox_subprocess"]))]
    return RULES.replace("<<LIMITS>>", f"run_python {what}, max {lim['run_python_max_timeout_s']} s per call,")


def rules_id(cfg: dict) -> str:
    """Version + hash of the rendered prompt rules: changes when the text OR a config limit shown in it changes."""
    return f"{RULES_VERSION}/{hashlib.sha1((MISSION + rules_text(cfg)).encode()).hexdigest()[:8]}"


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def level_of(score_pts: float) -> int:
    return max(0, int(math.floor(score_pts)))


ROLL = 3   # level uses the mean of the latest ROLL post-birth exams: one exam swings by 1-2 points on its own


def level_stats(scores: list[float], controls: list[float] = ()) -> dict:
    """scores = score_pts of every real exam in order; scores[0] is the birth exam.
    controls = score_pts of control exams (same exam, same model, memory wiped = the birth condition).
    baseline = mean(birth + controls): what the agent scores with NO learning.
    rolling_pts = mean(latest ROLL post-birth exams) - baseline.
    sd = pooled run-to-run SD from the no-learning group and the post-birth exams (the latter also contain any real
    trend, so this overstates noise: conservative). se = standard error of rolling_pts (two-sample)."""
    birth, post = scores[0], scores[1:]
    base = [birth] + list(controls)
    b = sum(base) / len(base)
    if not post:
        return {"rolling_pts": 0.0, "rolling_k": 0, "baseline_pts": round(b, 3), "baseline_n": len(base),
                "noise_sd": None, "noise_se": None}
    win = post[-ROLL:]
    roll = sum(win) / len(win) - b
    groups = [g for g in (base, post) if len(g) >= 2]
    sd = se = None
    if groups:
        sd = math.sqrt(sum((len(g) - 1) * statistics.variance(g) for g in groups) / sum(len(g) - 1 for g in groups))
        se = sd * math.sqrt(1 / len(win) + 1 / len(base))
    return {"rolling_pts": round(roll, 3), "rolling_k": len(win), "baseline_pts": round(b, 3), "baseline_n": len(base),
            "noise_sd": None if sd is None else round(sd, 3), "noise_se": None if se is None else round(se, 3)}


class Life:
    def __init__(self, name: str, cfg: dict, log=print):
        self.name, self.log = name, log
        self.dir = RUNS_DIR / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg["mind"]
        self.ws = self.dir / "workspace"
        self.ws.mkdir(exist_ok=True)
        self.judge_root = self.dir / "judge"
        self.judge_root.mkdir(exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        self.memory = Memory(self.dir, self.ws)
        self.brain = Brain(self.cfg["brain"])
        # Exams use ONE fixed model so that level changes reflect what the agent built (skills, notes, lessons),
        # not which model happened to have quota left.
        self.exam_brain = Brain(self.cfg.get("exam_brain") or self.cfg["brain"][:1])
        self.exam_ids = [int(x) for x in self.cfg["exam_datasets"]]
        self.banned_url_parts = [s.lower() for s in self.cfg.get("banned_url_parts", [])] + \
                                [f"/data/{i}" for i in self.exam_ids] + [f"dataset_{i}.pq" for i in self.exam_ids]
        self.state = self._load("state.json", {"created": _now(), "episodes": 0, "exams": [], "usage": {},
                                               "sleeping_since": None})
        self.challenges = self._load("challenges.json", {})
        self.exam_challenges: dict = {}
        self.control_mode = False

    # ---------- persistence ----------
    def _load(self, fn, default):
        p = self.dir / fn
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def _save(self, fn, obj):
        p = self.dir / fn
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        tmp.replace(p)

    def save_challenges(self):
        self._save("challenges.json", self.challenges)

    def save(self):
        self._merge_usage(self.brain)
        self._merge_usage(self.exam_brain)
        self._save("state.json", self.state)
        self.save_challenges()
        from . import report
        report.write(self)

    def _merge_usage(self, brain):
        u = self.state.setdefault("usage", {})
        for k, v in brain.usage.items():
            if k == "by_provider":
                bp = u.setdefault("by_provider", {})
                for pn, d in v.items():
                    acc = bp.setdefault(pn, {"calls": 0, "in": 0, "out": 0})
                    for kk in acc:
                        acc[kk] += d[kk]
            else:
                u[k] = u.get(k, 0) + v
        brain.usage = {"calls": 0, "in": 0, "out": 0, "by_provider": {}}

    def stop_requested(self) -> bool:
        return (self.dir / "STOP").exists()

    # ---------- one episode (practice or exam task) ----------
    def _system(self, mode: str) -> str:
        if self.control_mode:   # control exam: the birth condition (empty notes/skills/lessons, never examined)
            mem, exams = self._blank_memory(), []
        else:
            mem, exams = self.memory, self.state["exams"]
        lim, _ = _settings(self.cfg)
        return (f"You are Ouroboros, an autonomous, self-improving AI agent.\n\nYOUR MISSION (fixed): {MISSION}\n\n"
                f"{rules_text(self.cfg)}\n\n# Your current state\n\n"
                f"{mem.digest(exams, max_lessons=lim['digest_lessons'], max_episodes=lim['digest_episodes'])}\n\n"
                f"(Mode: {mode}. Time: {_now()}.)")

    def _blank_memory(self) -> Memory:
        d = self.dir / "control_blank"           # stays empty: exam tools cannot write memory
        return Memory(d, d / "workspace")

    def _restat(self) -> None:
        """Recompute every exam's level against the current no-learning baseline (birth + all control exams)."""
        ctl = [c["score_pts"] for c in self.state.get("controls", [])]
        scores = [e["score_pts"] for e in self.state["exams"]]
        for i, e in enumerate(self.state["exams"]):
            st = level_stats(scores[: i + 1], ctl)
            e.update(st)
            e["level"] = level_of(st["rolling_pts"])

    def run_agent(self, mode: str, first_user: str, toolbox: Toolbox, max_steps: int, log_path: Path) -> dict:
        brain = self.exam_brain if mode == "exam" else self.brain
        messages = [{"role": "system", "content": self._system(mode)}, {"role": "user", "content": first_user}]
        goal, text_streak, steps = "", 0, 0
        logf = open(log_path, "a", encoding="utf-8")

        def log_msg(m):
            m = dict(m)
            if isinstance(m.get("content"), str) and len(m["content"]) > 20000:
                m["content"] = m["content"][:20000] + "...[log truncated]"
            logf.write(json.dumps(m, ensure_ascii=False) + "\n")
            logf.flush()

        for m in messages:
            log_msg(m)
        if mode == "practice":
            # one tool-free turn so the agent commits to (and we record) its self-chosen goal and plan
            messages[1] = {"role": "user", "content": first_user + "\n\nFirst, before using any tool: reply with "
                           "`GOAL: <one line>` and a 2-4 line plan (no tool calls in this reply)."}
            msg, prov = brain.chat(messages, tools=None, temperature=self.cfg["temperature"], max_tokens=6000)
            gm = re.search(r"GOAL:\s*(.+)", msg.get("content") or "")
            goal = gm.group(1).strip()[:300] if gm else (msg.get("content") or "").strip().split("\n")[0][:300]
            plan = {"role": "assistant", "content": msg.get("content") or "", "_provider": prov}
            messages += [plan, {"role": "user", "content": "Good. Now execute your plan with your tools."}]
            for mm in messages[-2:]:
                log_msg(mm)
        try:
            while steps < max_steps and not toolbox.ended:
                if self.stop_requested():
                    break
                self._compact(messages)
                msg, prov = brain.chat(messages, tools=toolbox.schemas(), temperature=self.cfg["temperature"])
                log_msg({"provider": prov, **msg})              # the log keeps the full reply
                content = msg.get("content") or ""
                if len(content) > MAX_REPLY_CHARS:
                    # Degenerate replies happen (2026-12-11: 20,000 chars of "<thought>" from Gemma). Kept whole,
                    # one would sit in the context and push every later request over the 16k tokens/min limit.
                    msg = {**msg, "content": content[:MAX_REPLY_CHARS] +
                           f"\n...[{len(content) - MAX_REPLY_CHARS} more characters of this reply omitted]"}
                messages.append(msg)
                if not goal:
                    m = re.search(r"GOAL:\s*(.+)", content)
                    if m:
                        goal = m.group(1).strip()[:300]
                calls = msg.get("tool_calls") or []
                if not calls:
                    text_streak += 1
                    if text_streak >= 3:
                        break
                    nudge = {"role": "user", "content": f"Continue: use your tools ({max_steps - steps} tool calls "
                             "left), or call end_episode if you are done."}
                    messages.append(nudge)
                    log_msg(nudge)
                    continue
                text_streak = 0
                for c in calls:
                    steps += 1
                    fn = c.get("function", {})
                    name = fn.get("name", "")
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("arguments must be an object")
                    except (json.JSONDecodeError, ValueError) as e:
                        result = f"ERROR: could not parse arguments as JSON: {e}"
                    else:
                        self.log(f"    [{mode} step {steps}] {name}({_brief(args)})")
                        result = toolbox.call(name, args)
                    left = max_steps - steps
                    if left <= 3 and not toolbox.ended:
                        if mode == "exam":
                            result += (f"\n[{left} tool calls left - if you have not submitted yet, write your best "
                                       "predictions and call submit NOW; an exam without a submission scores chance]")
                        else:
                            result += f"\n[{left} tool calls left - wrap up: save skills, record lessons, end_episode]"
                    tm = {"role": "tool", "tool_call_id": c.get("id", ""), "content": result}
                    messages.append(tm)
                    log_msg({**tm, "name": name})
                    if toolbox.ended:
                        break
            if not toolbox.ended and not self.stop_requested():
                messages.append({"role": "user", "content": "Your tool budget is used up. In 3-5 sentences: what did "
                                 "you do, what did you measure, what did you learn, what should you do next?"})
                msg, _ = brain.chat(messages, tools=None, temperature=0.2)
                toolbox.summary = (msg.get("content") or "")[:1500]
                log_msg(msg)
        finally:
            logf.close()
        return {"goal": goal, "steps": steps, "summary": toolbox.summary, "events": toolbox.events}

    @staticmethod
    def _compact(messages: list[dict], keep_last: int = 12, max_len: int = 700) -> None:
        for m in messages[2:-keep_last]:
            c = m.get("content")
            if m.get("role") == "tool" and isinstance(c, str) and len(c) > max_len:
                m["content"] = c[:400] + "\n...[older output truncated]...\n" + c[-250:]

    # ---------- practice ----------
    def practice_episode(self) -> dict:
        k = self.state["episodes"] + 1
        self.log(f"[episode {k}] practice - the agent chooses its own goal")
        tb = Toolbox(self, "practice", self.ws, self.judge_root, k, self.cfg["practice_submissions"],
                     self.cfg["research_model"])
        first = (f"Episode {k} begins. You have {self.cfg['practice_steps']} tool calls.\n"
                 "Decide what to do. Start your reply with one line `GOAL: <one concrete, measurable goal for this "
                 "episode that best advances your mission>` (use your exam weaknesses, notes and past episodes), then "
                 "pursue it with tools. Before you finish: save reusable, tested code with save_skill, record lessons "
                 "with remember, update notes.md if how you work should change, then call end_episode.")
        t0 = time.time()
        res = self.run_agent("practice", first, tb, self.cfg["practice_steps"], self.dir / "logs" / f"episode_{k:04d}.jsonl")
        rec = {"episode": k, "mode": "practice", "time": _now(), "minutes": round((time.time() - t0) / 60, 1), **res}
        self.memory.add_episode(rec)
        self.state["episodes"] = k
        subs = [e for e in res["events"] if "submit" in e]
        best = max((e["gain"] for e in subs), default=None)
        self.log(f"[episode {k}] GOAL: {res['goal'][:160]}")
        self.log(f"[episode {k}] {res['steps']} steps, {rec['minutes']} min, submissions {len(subs)}"
                 + (f", best {100 * best:+.2f} pts vs baseline" if best is not None else "")
                 + f", skills saved {sum('skill' in e for e in res['events'])}, lessons {sum('lesson' in e for e in res['events'])}")
        self.log(f"[episode {k}] summary: {res['summary'][:300]}")
        return rec

    # ---------- exam ----------
    def exam(self, control: bool = False) -> dict:
        """A real exam (agent with all its memory) or, if control=True, a control exam: identical tasks and model but
        a blank memory (no notes, skills, lessons, exam history), i.e. the birth condition. Controls measure what the
        agent scores WITHOUT learning, so real exams can be compared against a distribution instead of one sample."""
        key = "control_in_progress" if control else "exam_in_progress"
        n = len(self.state.get("controls", []) if control else self.state["exams"]) + 1
        tag = f"control {n}" if control else f"exam {n}"
        ed = self.dir / "exams" / (f"control_{n:03d}" if control else f"exam_{n:03d}")
        ws, jroot = ed / "workspace", ed / "judge"
        ws.mkdir(parents=True, exist_ok=True)
        if not control:
            copy_skills(self.ws, ws)
        self.exam_challenges = {}
        prog = self.state.get(key)
        if not prog or prog.get("n") != n:
            prog = {"n": n, "tasks": [], "models": {}}
            self.state[key] = prog
        done_ids = {t["dataset_id"] for t in prog["tasks"]}
        self.log(f"[{tag}] {len(self.exam_ids)} held-out datasets, {self.cfg['exam_steps']} tool calls each, 1 submission"
                 + (" - MEMORY WIPED (no notes/skills/lessons)" if control else "")
                 + (f" (resuming: {len(done_ids)} already done)" if done_ids else ""))
        before = {k: dict(v) for k, v in self.exam_brain.usage["by_provider"].items()}
        tasks = list(prog["tasks"])
        self.control_mode = control
        try:
            for did in self.exam_ids:
                if did in done_ids:
                    continue
                if self.stop_requested():
                    raise KeyboardInterrupt
                cid = f"{'ctl' if control else 'exam'}{n:03d}_{did}"
                meta = judge.create(did, ws / "challenges" / cid, jroot / cid)
                self.exam_challenges[cid] = {"dataset_id": did, "name": meta["name"], "judge_dir": str(jroot / cid),
                                             "subs_left": 1, "baseline": meta["baseline"], "best": None}
                tb = Toolbox(self, "exam", ws, jroot, self.state["episodes"], 1, self.cfg["research_model"])
                label = 1 if control else n   # a control sees exactly what the birth exam saw
                first = (f"EXAM task (exam #{label}). Solve this challenge with your skills and notes. You have "
                         f"{self.cfg['exam_steps']} tool calls and exactly ONE submission, so validate with "
                         f"cross-validation before submitting. Write the submission CSV, call submit(challenge_id="
                         f"'{cid}', path=...), then end_episode.\n\nchallenge_id: {cid}\nfiles: challenges/{cid}/\n\n{meta['readme']}")
                res = self.run_agent("exam", first, tb, self.cfg["exam_steps"], ed / f"{cid}.jsonl")
                c = self.exam_challenges[cid]
                submitted = c["best"] is not None
                if not submitted and self.stop_requested():
                    raise KeyboardInterrupt   # stopped mid-task: don't record a chance score; the task reruns on resume
                score = c["best"] if submitted else meta["chance"]
                tasks.append({"dataset_id": did, "name": meta["name"], "score": score, "baseline": meta["baseline"],
                              "gain": round(score - meta["baseline"], 5), "submitted": submitted, "steps": res["steps"]})
                for k, v in self.exam_brain.usage["by_provider"].items():
                    prog["models"][k] = prog["models"].get(k, 0) + v["calls"] - before.get(k, {}).get("calls", 0)
                before = {k: dict(v) for k, v in self.exam_brain.usage["by_provider"].items()}
                prog["tasks"] = tasks
                self._save("state.json", self.state)
                self.log(f"[{tag}] {meta['name']}: {score:.4f} vs baseline {meta['baseline']:.4f} "
                         f"({100 * (score - meta['baseline']):+.2f} pts){'' if submitted else ' NO SUBMISSION'}")
        finally:
            self.control_mode = False
        pts = 100 * sum(t["gain"] for t in tasks) / len(tasks)
        models = {k: c for k, c in prog["models"].items() if c > 0}
        self.state.pop(key, None)
        bar = "=" * 72
        if control:
            result = {"n": n, "time": _now(), "after_episode": self.state["episodes"], "score_pts": round(pts, 3),
                      "models": models, "wins": sum(t["gain"] > 0 for t in tasks), "tasks": tasks,
                      "rules": rules_id(self.cfg)}
            self.state.setdefault("controls", []).append(result)
            (ed / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
            self._restat()
            last = self.state["exams"][-1]
            self.log(f"\n{bar}\n  CONTROL EXAM #{n} (memory wiped = no learning): {pts:+.2f} pts over the default model\n"
                     f"  no-learning baseline is now {last['baseline_pts']:+.2f} (mean of {last['baseline_n']} runs) -> "
                     f"current level {last['level']} ({last['rolling_pts']:+.2f} pts)\n{bar}\n")
            return result
        birth = self.state["exams"][0]["score_pts"] if self.state["exams"] else pts
        prev = self.state["exams"][-1] if self.state["exams"] else None
        result = {"n": n, "time": _now(), "after_episode": self.state["episodes"], "score_pts": round(pts, 3),
                  "since_birth_pts": round(pts - birth, 3), "models": models,
                  "wins": sum(t["gain"] > 0 for t in tasks), "tasks": tasks,
                  "skills": len(self.memory.skills()), "lessons": len(self.memory.lessons()), "rules": rules_id(self.cfg)}
        prev_rules = prev.get("rules", OLD_RULES) if prev else result["rules"]
        if prev_rules != result["rules"]:
            result["note"] = (f"first exam with agent prompt version {result['rules']}; earlier exams and controls saw "
                              f"version {prev_rules}. A prompt change between exams can shift scores by itself.")
        self.state["exams"].append(result)
        self._restat()                      # fills rolling_pts, baseline, noise and level
        (ed / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        lv = result["level"]
        delta = f", {pts - prev['score_pts']:+.2f} vs previous exam" if prev else ""
        head = "LEVEL UP" if prev and lv > max(e["level"] for e in self.state["exams"][:-1]) else "EXAM RESULT"
        noise = f" ± {result['noise_se']:.2f} (1 SE)" if result.get("noise_se") is not None else ""
        self.log(f"\n{bar}\n  OUROBOROS {head}: LEVEL {lv}  ({result['rolling_pts']:+.2f}{noise} pts over the no-learning "
                 f"baseline, mean of last {result['rolling_k']} exams)\n"
                 f"  exam #{n}: {pts:+.2f} balanced-accuracy points over the default model (avg of {len(tasks)} held-out "
                 f"datasets){delta}; no-learning baseline {result['baseline_pts']:+.2f} ({result['baseline_n']} runs)\n"
                 f"  wins {result['wins']}/{len(tasks)} | skills {result['skills']} | lessons {result['lessons']}\n{bar}\n")
        return result

    def _maybe_control(self) -> None:
        """After a real exam, run one control exam until there are `controls_wanted`. Interleaving them with real
        exams (instead of running all at once) also controls for drift in the exam model over time."""
        if len(self.state.get("controls", [])) < int(self.cfg.get("controls_wanted", 0)):
            self.exam(control=True)

    # ---------- the loop ----------
    def live(self, hours: float = 0, max_episodes: int = 0, exam_first: bool = True):
        t_start, done, errors = time.time(), 0, 0
        self.log(f"[life] {self.name}: {self.state['episodes']} episodes so far, {len(self.state['exams'])} exams. "
                 f"Stop: create {self.dir / 'STOP'} or Ctrl+C.")
        while True:
            if self.stop_requested():
                self.log("[life] STOP file found.")
                break
            if hours and time.time() - t_start > hours * 3600:
                break
            try:
                if exam_first and not self.state["exams"]:
                    self.exam()
                elif self.state.get("exam_in_progress"):
                    self.exam()   # finish an interrupted exam before any practice: one exam = one snapshot of the agent
                    self._maybe_control()
                elif self.state.get("control_in_progress"):
                    self.exam(control=True)
                elif max_episodes and done >= max_episodes:
                    break
                else:
                    self.practice_episode()
                    done += 1
                    if done % self.cfg["exam_every"] == 0 or (max_episodes and done >= max_episodes):
                        self.exam()
                        self._maybe_control()
                errors = 0
                self.state["sleeping_since"] = None
            except OutOfQuota as e:
                self.state["sleeping_since"] = self.state["sleeping_since"] or _now()
                self.log(f"[life] out of free quota on every provider - sleeping 30 min ({str(e)[:150]})")
                self.save()
                for _ in range(180):
                    if self.stop_requested():
                        break
                    time.sleep(10)
                for b in (self.brain, self.exam_brain):
                    for p in b.providers:
                        b.benched.pop(p["name"], None)
                continue
            except KeyboardInterrupt:
                self.log("[life] interrupted")
                break
            except (BrainError, judge.JudgeError, OSError) as e:
                errors += 1
                self.log(f"[life] error ({errors}/6), retrying in 10 min: {str(e)[:300]}")
                if errors >= 6:
                    break
                for _ in range(60):
                    if self.stop_requested():
                        break
                    time.sleep(10)
            except Exception:
                errors += 1
                self.log(f"[life] unexpected error ({errors}/3):\n{traceback.format_exc()[-1500:]}")
                if errors >= 3:
                    break
            finally:
                self.save()
        self.save()
        self.log(f"[life] paused. Report: {self.dir / 'REPORT.md'}")


def _brief(args: dict) -> str:
    out = []
    for k, v in args.items():
        s = str(v).replace("\n", " ")
        out.append(f"{k}={s[:60]}{'…' if len(s) > 60 else ''}")
    return ", ".join(out)[:200]
