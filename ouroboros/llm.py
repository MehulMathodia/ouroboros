"""Minimal stdlib LLM client: Ollama native API or any OpenAI-compatible endpoint."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

_THINK = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    pass


def _post(url: str, body: dict, headers: dict, timeout: float, retries: int = 4) -> dict:
    data = json.dumps(body).encode("utf-8")
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read()[:400].decode("utf-8", "replace")
            if e.code in (408, 429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise LLMError(f"HTTP {e.code} from {url}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if attempt < retries:
                time.sleep(min(30, 2 * 2 ** attempt))
                continue
            raise LLMError(f"{type(e).__name__} calling {url}: {e}") from None
    raise LLMError("unreachable")


def chat(endpoint: dict, messages: list[dict], temperature: float = 0.2, max_tokens: int = 1024,
         seed: int | None = None, timeout: float = 600) -> tuple[str, int, int]:
    """Returns (text, prompt_tokens, completion_tokens)."""
    provider = endpoint.get("provider", "ollama")
    if provider == "ollama":
        opts = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": endpoint.get("num_ctx", 8192)}
        if seed is not None:
            opts["seed"] = seed
        body = {"model": endpoint["model"], "messages": messages, "stream": False, "options": opts,
                "keep_alive": endpoint.get("keep_alive", "30m")}
        d = _post(endpoint["base_url"].rstrip("/") + "/api/chat", body, {}, timeout)
        text = (d.get("message") or {}).get("content", "") or ""
        tin, tout = d.get("prompt_eval_count", 0) or 0, d.get("eval_count", 0) or 0
    else:
        key = os.environ.get(endpoint.get("api_key_env", ""), "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        body = {"model": endpoint["model"], "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens}
        if seed is not None and endpoint.get("send_seed", True):
            body["seed"] = seed
        d = _post(endpoint["base_url"].rstrip("/") + "/chat/completions", body, headers, timeout)
        try:
            text = d["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"malformed response: {str(d)[:300]}") from None
        u = d.get("usage") or {}
        tin, tout = u.get("prompt_tokens", 0) or 0, u.get("completion_tokens", 0) or 0
    return _THINK.sub("", text).strip(), int(tin), int(tout)
