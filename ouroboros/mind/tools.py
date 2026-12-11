"""The agent's tools: how it gets what it needs. All internet access is GET-only and goes through here."""
from __future__ import annotations

import html
import ipaddress
import json
import re
import shutil
import socket
import subprocess
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from ..config import DEFAULTS
from ..keys import clean_env, secret_values
from . import judge, sandbox
from .brain import BrainError

OUTBOUND_TOOLS = {"web_search", "search_papers", "fetch_url", "download", "pip_install"}

UA = {"User-Agent": "Mozilla/5.0 (ouroboros-research-agent)"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PKG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?((==|>=|<=|~=|!=|<|>)[A-Za-z0-9.*+!-]+)?$")


class ToolError(Exception):
    pass


def _check_url(url: str, banned: list[str], allow_private: bool = False) -> None:
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ToolError("only http(s) URLs are allowed")
    low = url.lower()
    for b in banned:
        if b in low:
            raise ToolError(f"URL refers to an exam dataset ({b}); exam data is off-limits")
    if allow_private:                     # config.toml [mind.security] allow_private_ips
        return
    try:
        for info in socket.getaddrinfo(u.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise ToolError("local / private network addresses are off-limits")
    except socket.gaierror:
        raise ToolError(f"cannot resolve host {u.hostname}") from None


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self.skip += 1
        elif tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "pre"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def _html_to_text(s: str) -> str:
    p = _Text()
    try:
        p.feed(s)
        t = "".join(p.out)
    except Exception:
        t = re.sub(r"<[^>]+>", " ", s)
    t = html.unescape(t)
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", t)).strip()


def _get(url: str, max_bytes: int, timeout: float = 60) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = r.headers.get("Content-Type", "")
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ToolError(f"response larger than {max_bytes / 1e6:.0f} MB")
    return data, ctype


def _getj(url: str) -> dict:
    import gzip
    req = urllib.request.Request(url, headers={"User-Agent": "ouroboros-agent/1.0", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=30) as r:
        b = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            b = gzip.decompress(b)
    return json.loads(b.decode("utf-8", "replace"))


def _strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).replace("\n", " ")


def _safe_path(ws: Path, rel: str) -> Path:
    p = (ws / rel).resolve()
    if p != ws.resolve() and ws.resolve() not in p.parents:
        raise ToolError("path must stay inside your workspace")
    return p


def _fn(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


S, I, N = {"type": "string"}, {"type": "integer"}, {"type": "number"}

SPECS = {
    "web_search": _fn("web_search", "Search the web's technical sources at once: Wikipedia, StackExchange "
                      "(stats, datascience, stackoverflow), GitHub repositories and arXiv. Returns titles + URLs + "
                      "excerpts; read promising ones with fetch_url (fetch_url also works on any docs site).",
                      {"query": S}, ["query"]),
    "search_papers": _fn("search_papers", "Search arXiv. Returns titles, links and abstract excerpts.",
                         {"query": S, "max_results": I}, ["query"]),
    "fetch_url": _fn("fetch_url", "GET a web page / text file and return readable text (paged by `start`).",
                     {"url": S, "start": I}, ["url"]),
    "download": _fn("download", "(description set from config.toml in Toolbox.schemas)",
                    {"url": S, "path": S}, ["url", "path"]),
    "pip_install": _fn("pip_install", "Install PyPI packages (binary wheels only) into your Python environment.",
                       {"packages": {"type": "array", "items": S}}, ["packages"]),
    "run_python": _fn("run_python", "(description set from config.toml in Toolbox.schemas)",
                      {"code": S, "timeout": I}, ["code"]),
    "write_file": _fn("write_file", "Write a text file in your workspace.", {"path": S, "content": S}, ["path", "content"]),
    "read_file": _fn("read_file", "Read a text file from your workspace (paged by `start`).", {"path": S, "start": I}, ["path"]),
    "list_files": _fn("list_files", "List files in a workspace directory.", {"path": S}),
    "list_datasets": _fn("list_datasets", "List practice datasets from OpenML (real public datasets) filtered by size.",
                         {"min_rows": I, "max_rows": I, "max_features": I, "offset": I}),
    "dataset_info": _fn("dataset_info", "Describe an OpenML dataset (target, description) before starting it.",
                        {"dataset_id": I}, ["dataset_id"]),
    "start_challenge": _fn("start_challenge", "Create a judged practice challenge from an OpenML dataset: you get "
                           "train.csv / test.csv / README.md in challenges/<id>/; the judge keeps the test labels.",
                           {"dataset_id": I, "target": S}, ["dataset_id"]),
    "submit": _fn("submit", "Submit predictions (CSV with columns id,prediction) for a challenge. The judge scores them "
                  "on hidden labels and compares with the default-model baseline. Limited submissions: validate with "
                  "cross-validation first and submit only your best.", {"challenge_id": S, "path": S},
                  ["challenge_id", "path"]),
    "save_skill": _fn("save_skill", "Save reusable code as a skill module skills/<name>.py, available in every future "
                      "episode and exam. test_code must exercise it (it runs with skills/ importable) and must pass.",
                      {"name": S, "description": S, "code": S, "test_code": S}, ["name", "description", "code", "test_code"]),
    "remember": _fn("remember", "Record a lesson for your future self (shown at the start of every episode).",
                    {"lesson": S}, ["lesson"]),
    "update_notes": _fn("update_notes", "(description set from config.toml in Toolbox.schemas)",
                        {"content": S}, ["content"]),
    "end_episode": _fn("end_episode", "Finish this episode with a summary: what you did, measured results, what next.",
                       {"summary": S}, ["summary"]),
}

PRACTICE_TOOLS = list(SPECS)
EXAM_TOOLS = ["web_search", "search_papers", "fetch_url", "pip_install", "run_python", "write_file", "read_file",
              "list_files", "submit", "end_episode"]


class Toolbox:
    def __init__(self, life, mode: str, workspace: Path, judge_root: Path, episode: int,
                 submissions_per_challenge: int, research_model: str):
        self.life, self.mode, self.ws, self.judge_root = life, mode, workspace, judge_root
        self.episode = episode
        self.subs = submissions_per_challenge
        self.research_model = research_model
        self.ended = False
        self.summary = ""
        self.events: list[dict] = []           # notable outcomes for the episode record
        self.names = PRACTICE_TOOLS if mode == "practice" else EXAM_TOOLS
        self.lim = {**DEFAULTS["mind"]["limits"], **life.cfg.get("limits", {})}
        self.sec = {**DEFAULTS["mind"]["security"], **life.cfg.get("security", {})}

    def _descriptions(self) -> dict:
        """Tool descriptions that state a limit are generated from config, so the agent is told what is enforced."""
        lim, sec = self.lim, self.sec
        rule = {(False, False): "No network, no subprocesses.", (True, False): "Network allowed, no subprocesses.",
                (False, True): "No network; subprocesses allowed.",
                (True, True): "Network and subprocesses allowed."}[(bool(sec["sandbox_network"]), bool(sec["sandbox_subprocess"]))]
        return {
            "run_python": "Run a Python script in your workspace (cwd = workspace; skills/ importable; numpy, pandas, "
                          f"scikit-learn, lightgbm preinstalled). {rule} Print concise results; output is truncated. "
                          f"Max timeout {lim['run_python_max_timeout_s']} s.",
            "download": f"GET a file from the internet into your workspace (max {lim['download_max_mb']} MB).",
            "update_notes": f"Rewrite notes.md, your operating manual (max {lim['notes_chars']} chars). It is shown to "
                            "you at the start of every episode and exam. Keep it concise and actionable.",
        }

    def schemas(self) -> list[dict]:
        desc = self._descriptions()
        out = []
        for n in self.names:
            s = SPECS[n]
            if n in desc:
                s = {**s, "function": {**s["function"], "description": desc[n]}}
            out.append(s)
        return out

    def _run(self, code: str, timeout: float, tag: str = "run") -> dict:
        return sandbox.run(self.ws, code, timeout=timeout, max_output=self.lim["output_chars"], tag=tag,
                           allow_network=bool(self.sec["sandbox_network"]),
                           allow_subprocess=bool(self.sec["sandbox_subprocess"]))

    def call(self, name: str, args: dict) -> str:
        if name not in self.names:
            return f"ERROR: tool {name!r} is not available in {self.mode} mode"
        if name in OUTBOUND_TOOLS:   # second layer behind the sandbox: never send a known secret anywhere
            blob = json.dumps(args, ensure_ascii=False)
            blob += urllib.parse.unquote_plus(blob)
            if any(s in blob for s in secret_values()):
                return "ERROR: refused: the request contains a secret (API key). Secrets never leave this machine."
        try:
            return getattr(self, "t_" + name)(**args)
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except (ToolError, judge.JudgeError, BrainError) as e:
            return f"ERROR: {e}"
        except Exception as e:
            return f"ERROR: {type(e).__name__}: {str(e)[:500]}"

    # ---------- getting information ----------
    def t_web_search(self, query: str) -> str:
        from concurrent.futures import ThreadPoolExecutor
        qe = urllib.parse.quote_plus

        def wiki():
            d = _getj("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=3&srsearch=" + qe(query))
            return [f"- [Wikipedia] {x['title']}: https://en.wikipedia.org/wiki/{x['title'].replace(' ', '_')}\n  "
                    f"{_strip(x.get('snippet', ''))[:200]}" for x in d["query"]["search"]]

        def se(site):
            d = _getj("https://api.stackexchange.com/2.3/search/excerpts?order=desc&sort=relevance&pagesize=3&site="
                      + site + "&q=" + qe(query))
            return [f"- [{site}] {html.unescape(x.get('title', ''))}: https://{site}.stackexchange.com/q/{x.get('question_id')}"
                    .replace("stackoverflow.stackexchange.com", "stackoverflow.com")
                    + f"\n  {_strip(x.get('excerpt', ''))[:200]}" for x in d.get("items", [])]

        def gh():
            d = _getj("https://api.github.com/search/repositories?per_page=3&q=" + qe(query))
            return [f"- [GitHub] {x['full_name']} ({x.get('stargazers_count', 0)} stars): {x['html_url']}\n  "
                    f"{(x.get('description') or '')[:200]}" for x in d.get("items", [])]

        def arx():
            return [l for l in self.t_search_papers(query, 3).split("\n- ") if l.strip()][:3]

        jobs = [wiki, lambda: se("stats"), lambda: se("datascience"), lambda: se("stackoverflow"), gh, arx]
        out = []
        with ThreadPoolExecutor(6) as ex:
            for fut in [ex.submit(j) for j in jobs]:
                try:
                    out += fut.result(timeout=45)
                except Exception as e:
                    out.append(f"(a source failed: {type(e).__name__})")
        return "\n".join(out)[:7000] or "no results"

    def t_search_papers(self, query: str, max_results: int = 5) -> str:
        words = [w for w in re.findall(r"[A-Za-z0-9-]+", query) if len(w) > 2][:8]
        q = urllib.parse.urlencode({"search_query": " AND ".join(f"all:{w}" for w in words) or "all:learning",
                                    "max_results": min(int(max_results), 10), "sortBy": "relevance"})
        data, _ = _get("http://export.arxiv.org/api/query?" + q, 5_000_000)
        txt = data.decode("utf-8", "replace")
        out = []
        for entry in re.findall(r"<entry>(.*?)</entry>", txt, re.S):
            title = re.sub(r"\s+", " ", (re.search(r"<title>(.*?)</title>", entry, re.S) or [None, ""])[1])
            link = (re.search(r"<id>(.*?)</id>", entry) or [None, ""])[1]
            summ = re.sub(r"\s+", " ", (re.search(r"<summary>(.*?)</summary>", entry, re.S) or [None, ""])[1])
            out.append(f"- {title.strip()} ({link})\n  {summ.strip()[:400]}")
        return "\n".join(out) or "no results"

    def t_fetch_url(self, url: str, start: int = 0) -> str:
        _check_url(url, self.life.banned_url_parts, bool(self.sec["allow_private_ips"]))
        data, ctype = _get(url, 5_000_000)
        txt = data.decode("utf-8", "replace")
        if "html" in ctype or txt.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
            txt = _html_to_text(txt)
        start = max(0, int(start))
        chunk = txt[start:start + 12000]
        more = f"\n...[{len(txt) - start - 12000} more chars; call again with start={start + 12000}]" if len(txt) > start + 12000 else ""
        return chunk + more

    def t_download(self, url: str, path: str) -> str:
        _check_url(url, self.life.banned_url_parts, bool(self.sec["allow_private_ips"]))
        dest = _safe_path(self.ws, path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if sandbox.dir_size_mb(self.ws) > self.life.cfg["workspace_quota_mb"]:
            raise ToolError("workspace quota exceeded; delete files first")
        req = urllib.request.Request(url, headers=UA)
        n = 0
        with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                n += len(chunk)
                if n > self.lim["download_max_mb"] * 1e6:
                    f.close()
                    dest.unlink(missing_ok=True)
                    raise ToolError(f"file larger than {self.lim['download_max_mb']} MB")
                f.write(chunk)
        return f"saved {n / 1e6:.2f} MB to {dest.relative_to(self.ws)}"

    def t_pip_install(self, packages: list) -> str:
        pk = [str(p).strip() for p in packages if str(p).strip()]
        bad = [p for p in pk if not PKG_RE.match(p)]
        if bad or not pk:
            raise ToolError(f"invalid package spec(s): {bad or pk}")
        p = subprocess.run([str(sandbox.VENV_PY), "-m", "pip", "install", "--only-binary=:all:",
                            "--disable-pip-version-check", "--no-input", *pk], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=900, env=clean_env(), creationflags=_NO_WINDOW)
        tail = (p.stdout + p.stderr).strip().splitlines()[-12:]
        self.events.append({"pip": pk, "ok": p.returncode == 0})
        return ("OK: " if p.returncode == 0 else "FAILED: ") + "\n".join(tail)

    # ---------- doing ----------
    def t_run_python(self, code: str, timeout: int | None = None) -> str:
        if sandbox.dir_size_mb(self.ws) > self.life.cfg["workspace_quota_mb"]:
            return "ERROR: workspace quota exceeded; delete large files first"
        t = self.lim["run_python_timeout_s"] if timeout is None else int(timeout)
        r = self._run(code, timeout=max(5, min(t, self.lim["run_python_max_timeout_s"])))
        s = f"[exit {r['returncode']}, {r['seconds']}s]\n"
        if r["stdout"].strip():
            s += r["stdout"].rstrip() + "\n"
        if r["stderr"].strip():
            s += "--- stderr ---\n" + r["stderr"].rstrip()
        return s

    def t_write_file(self, path: str, content: str) -> str:
        p = _safe_path(self.ws, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} chars to {p.relative_to(self.ws)}"

    def t_read_file(self, path: str, start: int = 0) -> str:
        p = _safe_path(self.ws, path)
        txt = p.read_text(encoding="utf-8", errors="replace")
        start = max(0, int(start))
        more = f"\n...[{len(txt) - start - 12000} more chars; start={start + 12000}]" if len(txt) > start + 12000 else ""
        return txt[start:start + 12000] + more

    def t_list_files(self, path: str = ".") -> str:
        p = _safe_path(self.ws, path)
        if not p.exists():
            raise ToolError("no such directory")
        items = []
        for c in sorted(p.iterdir())[:200]:
            if c.name == ".runs":
                continue
            items.append(f"{c.name}/" if c.is_dir() else f"{c.name}  ({c.stat().st_size / 1e3:.1f} KB)")
        return "\n".join(items) or "(empty)"

    # ---------- practice & judging ----------
    def t_list_datasets(self, min_rows: int = 500, max_rows: int = 100000, max_features: int = 500, offset: int = 0) -> str:
        rows = judge.list_datasets(int(min_rows), int(max_rows), int(max_features), 25, int(offset),
                                   exclude=set(self.life.exam_ids))
        done = {c["dataset_id"] for c in self.life.challenges.values()}
        return "\n".join(f"- id {r['id']}: {r['name']} | rows {r['rows']}, features {r['features']}, "
                         f"classes {r['classes'] or 'n/a (regression?)'}, missing values {r['missing_values']}"
                         f"{'  [already practiced]' if r['id'] in done else ''}" for r in rows) or "no datasets"

    def t_dataset_info(self, dataset_id: int) -> str:
        if int(dataset_id) in self.life.exam_ids:
            raise ToolError("that is an exam dataset; it is off-limits")
        i = judge.dataset_info(int(dataset_id))
        return json.dumps({k: i[k] for k in ("id", "name", "target", "licence", "description")}, indent=1)

    def t_start_challenge(self, dataset_id: int, target: str | None = None) -> str:
        did = int(dataset_id)
        if did in self.life.exam_ids:
            raise ToolError("that is an exam dataset; it is off-limits for practice")
        cid = f"c{len(self.life.challenges) + 1:03d}_{did}"
        pub = self.ws / "challenges" / cid
        jd = self.judge_root / cid
        meta = judge.create(did, pub, jd, target=target or None)
        self.life.challenges[cid] = {"dataset_id": did, "name": meta["name"], "judge_dir": str(jd),
                                     "public_dir": str(pub), "subs_left": self.subs, "baseline": meta["baseline"],
                                     "metric": meta["metric"], "best": None, "episode": self.episode}
        self.life.save_challenges()
        self.events.append({"challenge": cid, "name": meta["name"], "baseline": meta["baseline"]})
        return f"challenge_id: {cid}\nfiles: challenges/{cid}/train.csv, test.csv, README.md\n\n{meta['readme']}"

    def t_submit(self, challenge_id: str, path: str) -> str:
        reg = self.life.challenges if self.mode == "practice" else self.life.exam_challenges
        c = reg.get(challenge_id)
        if not c:
            raise ToolError(f"unknown challenge {challenge_id!r}; known: {list(reg)[-10:]}")
        if c["subs_left"] <= 0:
            raise ToolError("no submissions left for this challenge")
        sub = _safe_path(self.ws, path)
        if not sub.exists():
            raise ToolError(f"{path} does not exist")
        res = judge.score(Path(c["judge_dir"]), sub)
        if "error" in res:
            return f"REJECTED (does not count against your limit): {res['error']}"
        c["subs_left"] -= 1
        if c["best"] is None or res["score"] > c["best"]:
            c["best"] = res["score"]
        c.setdefault("history", []).append(res["score"])
        (self.life.save_challenges() if self.mode == "practice" else None)
        self.events.append({"submit": challenge_id, **res})
        return (f"{res['metric']} = {res['score']:.4f} | baseline {res['baseline']:.4f} | "
                f"{100 * res['gain']:+.2f} points | submissions left: {c['subs_left']}")

    # ---------- self-improvement ----------
    def t_save_skill(self, name: str, description: str, code: str, test_code: str) -> str:
        if not re.match(r"^[a-z][a-z0-9_]{1,40}$", name):
            raise ToolError("skill name must be a lowercase identifier (a-z, 0-9, _)")
        if len(code) > 30000:
            raise ToolError("skill code too long (max 30000 chars); keep skills focused")
        skills_dir = self.ws / "skills"
        skills_dir.mkdir(exist_ok=True)
        target = skills_dir / f"{name}.py"
        backup = target.read_text(encoding="utf-8") if target.exists() else None
        target.write_text(code, encoding="utf-8")
        r = self._run(test_code, timeout=600, tag=f"skilltest_{name}")
        if not r["ok"]:
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                target.write_text(backup, encoding="utf-8")
            return f"SKILL NOT SAVED - test failed:\n{r['stderr'][-2500:] or r['stdout'][-1500:]}"
        entry = self.life.memory.register_skill(name, description, code, self.episode)
        self.events.append({"skill": name})
        return f"skill saved: {name} (API: {', '.join(entry['api'])}); test output: {r['stdout'][-500:]}"

    def t_remember(self, lesson: str) -> str:
        self.life.memory.add_lesson(lesson, self.episode)
        self.events.append({"lesson": lesson[:200]})
        return "remembered"

    def t_update_notes(self, content: str) -> str:
        self.life.memory.set_notes(content, self.episode, limit=self.lim["notes_chars"])
        self.events.append({"notes_updated": len(content)})
        return f"notes.md updated ({min(len(content), self.lim['notes_chars'])} chars)"

    def t_end_episode(self, summary: str) -> str:
        self.ended = True
        self.summary = summary
        return "episode ended"


def copy_skills(src_ws: Path, dst_ws: Path) -> None:
    s, d = src_ws / "skills", dst_ws / "skills"
    d.mkdir(parents=True, exist_ok=True)
    if s.exists():
        for f in s.glob("*.py"):
            shutil.copy2(f, d / f.name)
