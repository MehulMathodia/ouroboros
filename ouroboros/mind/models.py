"""List the models each configured provider key can access (to pick the strongest free one)."""
import json
import urllib.request

from ..keys import get_key


def list_models(p: dict) -> list[str]:
    key = get_key(p["api_key_env"])
    if not key:
        return []
    req = urllib.request.Request(p["base_url"].rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}", "User-Agent": "ouroboros-agent/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode("utf-8"))
    return sorted(m["id"] for m in d.get("data", []))


def show(cfg: dict) -> None:
    for p in cfg["mind"]["brain"]:
        key = get_key(p["api_key_env"])
        print(f"== {p['name']} ({p['api_key_env']}: {'set' if key else 'NOT SET'}) configured model: {p['model']}")
        if key:
            try:
                for m in list_models(p):
                    print("   ", m)
            except Exception as e:
                print("   error:", str(e)[:300])
