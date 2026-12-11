"""What persists across the agent's episodes: its notes (self-written operating manual), lessons,
skills (code it wrote and tested), and episode summaries."""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path

NOTES_LIMIT = 6000


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


class Memory:
    def __init__(self, run_dir: Path, workspace: Path):
        self.dir = run_dir / "mind"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ws = workspace
        (self.ws / "skills").mkdir(parents=True, exist_ok=True)
        self.notes_p = self.dir / "notes.md"
        self.lessons_p = self.dir / "lessons.jsonl"
        self.episodes_p = self.dir / "episodes.jsonl"
        self.skills_p = self.dir / "skills.json"
        self.history_dir = self.dir / "notes_history"
        self.history_dir.mkdir(exist_ok=True)

    # ---- notes: the agent's own operating manual (self-modification of how it works) ----
    def notes(self) -> str:
        return self.notes_p.read_text(encoding="utf-8") if self.notes_p.exists() else ""

    def set_notes(self, text: str, episode: int, limit: int = NOTES_LIMIT) -> None:
        if self.notes_p.exists():
            (self.history_dir / f"notes_before_ep{episode:04d}_{int(time.time())}.md").write_text(self.notes(), encoding="utf-8")
        self.notes_p.write_text(text[:limit], encoding="utf-8")

    # ---- lessons ----
    def add_lesson(self, text: str, episode: int) -> None:
        with open(self.lessons_p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": _now(), "episode": episode, "lesson": text[:600]}) + "\n")

    def lessons(self) -> list[dict]:
        if not self.lessons_p.exists():
            return []
        return [json.loads(x) for x in self.lessons_p.read_text(encoding="utf-8").splitlines() if x.strip()]

    # ---- episodes ----
    def add_episode(self, rec: dict) -> None:
        with open(self.episodes_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def episodes(self) -> list[dict]:
        if not self.episodes_p.exists():
            return []
        return [json.loads(x) for x in self.episodes_p.read_text(encoding="utf-8").splitlines() if x.strip()]

    # ---- skills ----
    def skills(self) -> list[dict]:
        return json.loads(self.skills_p.read_text(encoding="utf-8")) if self.skills_p.exists() else []

    def register_skill(self, name: str, description: str, code: str, episode: int) -> dict:
        sigs = []
        try:
            for node in ast.parse(code).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                    if isinstance(node, ast.FunctionDef):
                        args = [a.arg for a in node.args.args]
                        sigs.append(f"{node.name}({', '.join(args)})")
                    else:
                        sigs.append(f"class {node.name}")
        except SyntaxError:
            pass
        entry = {"name": name, "description": description[:400], "api": sigs[:12], "episode": episode,
                 "updated": _now(), "chars": len(code)}
        skills = [s for s in self.skills() if s["name"] != name] + [entry]
        self.skills_p.write_text(json.dumps(skills, indent=1), encoding="utf-8")
        return entry

    # ---- what the agent sees about itself at the start of every episode ----
    def digest(self, exams: list[dict], max_lessons: int = 25, max_episodes: int = 8) -> str:
        parts = []
        if exams:
            last = exams[-1]
            rows = "\n".join(f"  - {t['name']}: {t['score']:.4f} vs baseline {t['baseline']:.4f} "
                             f"({100 * t['gain']:+.2f} pts){'' if t.get('submitted') else ' [NO SUBMISSION]'}"
                             for t in last["tasks"])
            trend = " -> ".join(f"{e['score_pts']:+.2f}" for e in exams[-6:])
            parts.append(f"## Your level: {last['level']} ({last.get('rolling_pts', last.get('since_birth_pts', 0)):+.2f} pts "
                         f"over your no-learning baseline, mean of your last {last.get('rolling_k', 1)} exams). "
                         f"Exam #{last['n']}: {last['score_pts']:+.2f} balanced-accuracy points over the default baseline, "
                         f"averaged over {len(last['tasks'])} held-out datasets\n"
                         f"Exam history (pts): {trend}\nLatest exam per dataset:\n{rows}")
        else:
            parts.append("## Your level: not yet examined")
        notes = self.notes().strip()
        parts.append("## Your notes (notes.md - your own operating manual; rewrite with update_notes)\n"
                     + (notes if notes else "(empty)"))
        sk = self.skills()
        if sk:
            parts.append("## Your skills (importable in run_python, e.g. `from %s import ...`)\n" % sk[0]["name"]
                         + "\n".join(f"- {s['name']}: {s['description']}  API: {', '.join(s['api'])}" for s in sk[-60:]))
        else:
            parts.append("## Your skills\n(none yet)")
        ls = self.lessons()[-max_lessons:]
        if ls:
            parts.append("## Lessons you recorded (most recent last)\n" + "\n".join(f"- [ep {l['episode']}] {l['lesson']}" for l in ls))
        eps = self.episodes()[-max_episodes:]
        if eps:
            parts.append("## Your recent episodes\n" + "\n".join(
                f"- ep {e['episode']} ({e['mode']}): GOAL {e.get('goal', '?')[:200]} | RESULT {e.get('summary', '')[:400]}"
                for e in eps))
        return "\n\n".join(parts)
