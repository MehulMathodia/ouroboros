"""The agent's brain: OpenAI-compatible tool-calling chat with provider fallback and quota handling.

Providers are tried in order. A provider that returns a daily-quota 429 is benched until the next day;
a per-minute 429 is retried after the suggested delay. When every provider is exhausted the agent sleeps.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import date

from ..keys import get_key


class BrainError(RuntimeError):
    pass


class OutOfQuota(BrainError):
    """Every provider is out of quota; caller should sleep and retry later."""


_RETRY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"|try again in (\d+(?:\.\d+)?)s|retry.after[^\d]*(\d+)', re.I)


def est_tokens(obj) -> int:
    """Rough input-token estimate. Measured 2026-12-10 on gemma-4-31b: a 43.8k-char request (JSON chars) was billed
    12,812 input tokens, i.e. ~3.4 chars/token."""
    return int(len(json.dumps(obj, ensure_ascii=False)) / 3.4)


def _cut(s: str, head: int, tail: int) -> str:
    return s if len(s) <= head + tail + 40 else s[:head] + "\n...[truncated to fit context budget]...\n" + s[-tail:]


def _cut_call(tc: dict, head: int = 250, tail: int = 100) -> dict:
    """A tool call with long string arguments (usually code) shortened."""
    fn = dict(tc.get("function", {}))
    try:
        args = json.loads(fn.get("arguments") or "{}")
        args = {k: _cut(v, head, tail) if isinstance(v, str) else v for k, v in args.items()} if isinstance(args, dict) else {}
    except json.JSONDecodeError:
        args = {}
    fn["arguments"] = json.dumps(args, ensure_ascii=False)
    return {**tc, "function": fn}


def fit_messages(messages: list[dict], budget: int) -> list[dict]:
    """Copy of the conversation shrunk (oldest material first) until est_tokens <= budget. The caller's list is untouched.
    1) older tool outputs  2) older tool-call arguments (code)  3) all tool outputs  4) drop the oldest steps."""
    msgs = [dict(m) for m in messages]
    if est_tokens(msgs) <= budget:
        return msgs
    tool_idx = [i for i, m in enumerate(msgs) if m.get("role") == "tool"]
    asst_idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and m.get("tool_calls")]
    for i in tool_idx[:-2]:
        if isinstance(msgs[i].get("content"), str):
            msgs[i]["content"] = _cut(msgs[i]["content"], 300, 200)
    if est_tokens(msgs) <= budget:
        return msgs
    for i in [i for i, m in enumerate(msgs) if m.get("role") == "assistant"][:-2]:
        if isinstance(msgs[i].get("content"), str):
            msgs[i]["content"] = _cut(msgs[i]["content"], 400, 200)
    for i in asst_idx[:-2]:
        msgs[i]["tool_calls"] = [_cut_call(tc) for tc in msgs[i]["tool_calls"]]
    if est_tokens(msgs) <= budget:
        return msgs
    for i in tool_idx:
        if isinstance(msgs[i].get("content"), str):
            msgs[i]["content"] = _cut(msgs[i]["content"], 1800, 1000)
    dropped = 0
    while est_tokens(msgs) > budget - 40:          # 40: room for the "omitted" note added below
        # drop the oldest step (a message plus the tool results that answer it); never orphan a tool message
        j = 3
        while j < len(msgs) and msgs[j].get("role") == "tool":
            j += 1
        if j >= len(msgs) - 1:
            break                                  # only the head and the latest step are left
        dropped += j - 2
        del msgs[2:j]
    if est_tokens(msgs) > budget - 40:
        # Last resort: the head plus the latest step alone are over budget. On 2026-12-11 a degenerate 20,000-char
        # reply ("<thought>" repeated) made every request unfittable. Shorten everything except the system prompt
        # rather than send a request that can never pass.
        for m in msgs[1:]:
            if isinstance(m.get("content"), str):
                m["content"] = _cut(m["content"], 1500, 500)
            if m.get("tool_calls"):
                m["tool_calls"] = [_cut_call(tc) for tc in m["tool_calls"]]
    if dropped:
        msgs[1] = {**msgs[1], "content": (msgs[1].get("content") or "")
                   + f"\n\n[{dropped} earlier messages of this episode were omitted to fit the model's context budget]"}
    return msgs


def _post(url: str, body: dict, key: str, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                                          "User-Agent": "ouroboros-agent/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Brain:
    def __init__(self, providers: list[dict], usage_path=None):
        self.providers = [p for p in providers if p.get("local") or get_key(p.get("api_key_env", ""))]
        if not self.providers:
            names = ", ".join(p.get("api_key_env", "?") for p in providers)
            raise BrainError(f"no API key found for any provider ({names}); set one as a user env var")
        self.benched: dict[str, str] = {}          # provider name -> date benched
        self.lock = threading.Lock()
        self.usage_path = usage_path
        self.usage = {"calls": 0, "in": 0, "out": 0, "by_provider": {}}
        self.last_call: dict[str, float] = {}
        self.window: dict[str, deque] = {}         # provider name -> recent (time, est_tokens), for "tpm" pacing

    def _pace(self, p: dict, est: int) -> None:
        """Wait until this request fits the provider's tokens-per-minute window, then record it."""
        w = self.window.setdefault(p["name"], deque())
        while True:
            now = time.time()
            while w and now - w[0][0] > 60:
                w.popleft()
            if not w or sum(t for _, t in w) + est <= 0.9 * p["tpm"]:
                break
            time.sleep(max(1.0, 60.5 - (now - w[0][0])))
        w.append((time.time(), est))

    def _available(self) -> list[dict]:
        today = date.today().isoformat()
        out = []
        for p in self.providers:
            d = self.benched.get(p["name"])
            if d and d == today:
                continue
            out.append(p)
        return out

    @staticmethod
    def _for_provider(messages: list[dict], pname: str, gemini: bool = False) -> list[dict]:
        """Provider-specific fields (e.g. Gemini thought signatures) are only sent back to the provider that made them."""
        out = []
        for m in messages:
            o = {k: v for k, v in m.items() if not k.startswith("_")}
            if m.get("role") == "assistant" and m.get("_provider") != pname:
                o = {k: v for k, v in o.items() if k in ("role", "content", "tool_calls")}
                if o.get("tool_calls"):
                    o["tool_calls"] = [{"id": tc.get("id", ""), "type": "function",
                                        "function": {"name": tc["function"]["name"],
                                                     "arguments": tc["function"].get("arguments") or "{}"}}
                                       for tc in o["tool_calls"]]
                    if gemini:   # Gemini 3 requires a signature on past calls; documented placeholder for foreign history
                        for tc in o["tool_calls"]:
                            tc["extra_content"] = {"google": {"thought_signature": "skip_thought_signature_validator"}}
                if o.get("content") is None:
                    o["content"] = ""
            elif m.get("role") == "tool":
                o = {"role": "tool", "tool_call_id": m.get("tool_call_id", ""), "content": m.get("content", "")}
            out.append(o)
        return out

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.4,
             max_tokens: int = 8192, timeout: float = 300) -> tuple[dict, str]:
        """Returns (assistant_message_dict, provider_name)."""
        last_err = None
        quota_failures = 0
        candidates = self._available()
        for p in candidates:
            unavailable_since = None
            attempt = 0
            send, est = messages, 0
            if p.get("tpm"):   # tokens-per-minute-limited provider: one request must fit inside one minute's budget
                tools_est = est_tokens(tools or [])
                send = fit_messages(messages, int(0.85 * p["tpm"]) - tools_est)
                est = est_tokens(send) + tools_est
                if est > 0.95 * p["tpm"]:
                    last_err = f"{p['name']}: request ~{est} tokens cannot fit its {p['tpm']} tokens/min limit"
                    quota_failures += 1
                    continue
            while attempt < 5:
                attempt += 1
                gap = p.get("min_interval_s", 0)
                wait = self.last_call.get(p["name"], 0) + gap - time.time()
                if wait > 0:
                    time.sleep(wait)
                if p.get("tpm"):
                    self._pace(p, est)
                body = {"model": p["model"], "messages": self._for_provider(send, p["name"], "generativelanguage" in p["base_url"]), "temperature": temperature,
                        "max_tokens": max_tokens}
                if tools:
                    body["tools"] = tools
                body.update(p.get("extra_body", {}))
                try:
                    self.last_call[p["name"]] = time.time()
                    d = _post(p["base_url"].rstrip("/") + "/chat/completions", body,
                              get_key(p.get("api_key_env", "")) or "local", timeout)
                except urllib.error.HTTPError as e:
                    detail = e.read().decode("utf-8", "replace")[:2000]
                    last_err = f"{p['name']} HTTP {e.code}: {detail[:400]}"
                    if e.code in (413, 429):
                        low = detail.lower()
                        quota_ids = re.findall(r'"quotaId"\s*:\s*"([^"]+)"', detail)
                        qv = re.findall(r'"quotaValue"\s*:\s*"?(\d+)', detail)
                        if quota_ids:
                            last_err = f"{p['name']} HTTP {e.code} quota {','.join(quota_ids)} limit {','.join(qv) or '?'}"
                        if quota_ids:   # Google: decide from the quota id, not the (generic) message text
                            daily = any("perday" in q.lower() for q in quota_ids)
                        else:           # Groq / others
                            daily = any(s in low for s in ("per day", "requests per day", "tokens per day", "(rpd)", "(tpd)"))
                        req_lim = re.search(r"limit\s*(\d+).{0,40}?requested\s*(\d+)", low)
                        too_big = e.code == 413 or (req_lim and int(req_lim.group(2)) > int(req_lim.group(1)))
                        m = _RETRY_RE.search(detail)
                        delay = float(next(g for g in m.groups() if g)) if m else 20 * (attempt + 1)
                        if too_big:
                            quota_failures += 1
                            break                      # this request can never fit this provider: next provider
                        if daily or delay > 600:
                            self.benched[p["name"]] = date.today().isoformat()
                            quota_failures += 1
                            break                      # next provider
                        time.sleep(min(delay + 1, 120))
                        if attempt == 5:
                            quota_failures += 1
                        continue
                    if e.code in (500, 502, 503, 504):
                        # "high demand" outages: keep waiting (up to ~15 min) rather than abandoning the step
                        unavailable_since = unavailable_since or time.time()
                        if time.time() - unavailable_since < 900:
                            attempt -= 1 if attempt > 1 else 0
                            time.sleep(min(60, 10 + 5 * attempt))
                            continue
                        break
                    if e.code == 400 and ("tool_use_failed" in detail or "failed to parse tool call" in detail.lower()):
                        time.sleep(2)
                        continue                       # model emitted malformed tool JSON: resample
                    break                              # auth/other error: try next provider
                except (urllib.error.URLError, TimeoutError, OSError) as e:
                    last_err = f"{p['name']} {type(e).__name__}: {e}"
                    time.sleep(5 * (attempt + 1))
                    continue
                try:
                    msg = d["choices"][0]["message"]
                except (KeyError, IndexError, TypeError):
                    last_err = f"{p['name']} malformed response: {str(d)[:300]}"
                    time.sleep(3)
                    continue
                u = d.get("usage") or {}
                with self.lock:
                    self.usage["calls"] += 1
                    self.usage["in"] += u.get("prompt_tokens", 0) or 0
                    self.usage["out"] += u.get("completion_tokens", 0) or 0
                    bp = self.usage["by_provider"].setdefault(p["name"], {"calls": 0, "in": 0, "out": 0})
                    bp["calls"] += 1
                    bp["in"] += u.get("prompt_tokens", 0) or 0
                    bp["out"] += u.get("completion_tokens", 0) or 0
                clean = {k: v for k, v in msg.items() if v is not None}
                clean["role"] = "assistant"
                clean["_provider"] = p["name"]
                if not clean.get("content") and not clean.get("tool_calls"):
                    clean["content"] = ""
                return clean, p["name"]
        if not self._available() or (candidates and quota_failures >= len(candidates)):
            raise OutOfQuota(last_err or "all providers out of quota")
        raise BrainError(last_err or "no provider succeeded")


def gemini_grounded(question: str, model: str, timeout: float = 120) -> str:
    """Google-Search-grounded answer via the native Gemini API (free tier includes grounding)."""
    key = get_key("GEMINI_API_KEY") or get_key("GOOGLE_API_KEY")
    if not key:
        raise BrainError("no Gemini key for grounded research")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": question}]}], "tools": [{"google_search": {}}]}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise BrainError(f"grounded research HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
    cand = (d.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
    srcs = []
    for ch in (cand.get("groundingMetadata") or {}).get("groundingChunks", []) or []:
        w = ch.get("web") or {}
        if w.get("uri"):
            srcs.append(f"- {w.get('title', '')}: {w['uri']}")
    return text.strip() + ("\n\nSources:\n" + "\n".join(srcs[:8]) if srcs else "")
