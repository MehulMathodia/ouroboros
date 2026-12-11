"""Harness side of the judge: fetch OpenML datasets, create challenges, score submissions."""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from pathlib import Path

from ..config import DATA_DIR
from ..keys import clean_env
from .sandbox import VENV_PY

UA = {"User-Agent": "Mozilla/5.0 (ouroboros-research-agent)"}
WORKER = Path(__file__).with_name("judge_worker.py")
CACHE = DATA_DIR / "openml"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class JudgeError(RuntimeError):
    pass


def _get_json(url: str, timeout: float = 60) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def dataset_info(did: int) -> dict:
    d = _get_json(f"https://www.openml.org/api/v1/json/data/{did}")["data_set_description"]
    def _list(v):
        if not v:
            return []
        return v if isinstance(v, list) else [v]
    return {"id": int(d["id"]), "name": d["name"], "target": d.get("default_target_attribute"),
            "parquet_url": d.get("parquet_url"), "ignore": _list(d.get("ignore_attribute")) + _list(d.get("row_id_attribute")),
            "description": re.sub(r"\s+", " ", d.get("description") or "")[:1500], "status": d.get("status"),
            "licence": d.get("licence")}


def list_datasets(min_rows=500, max_rows=100000, max_features=500, limit=25, offset=0, exclude=()) -> list[dict]:
    url = (f"https://www.openml.org/api/v1/json/data/list/limit/{limit * 3}/offset/{offset}/status/active/"
           f"number_instances/{min_rows}..{max_rows}/number_features/1..{max_features}")
    try:
        rows = _get_json(url)["data"]["dataset"]
    except Exception as e:
        raise JudgeError(f"OpenML list failed: {e}") from None
    out, seen = [], set()
    for r in rows:
        if r["did"] in exclude or r["name"] in seen:
            continue
        seen.add(r["name"])
        q = {x["name"]: x["value"] for x in r.get("quality", [])}
        out.append({"id": r["did"], "name": r["name"], "rows": int(float(q.get("NumberOfInstances", 0))),
                    "features": int(float(q.get("NumberOfFeatures", 0))),
                    "classes": int(float(q.get("NumberOfClasses", 0) or 0)),
                    "missing_values": int(float(q.get("NumberOfMissingValues", 0) or 0))})
        if len(out) >= limit:
            break
    return out


def _download(url: str, dest: Path, max_mb: float = 400) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    tmp = dest.with_suffix(".part")
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            n += len(chunk)
            if n > max_mb * 1e6:
                raise JudgeError(f"dataset larger than {max_mb} MB")
            f.write(chunk)
    tmp.replace(dest)


def _run_worker(args: list[str], timeout: float = 900) -> dict:
    p = subprocess.run([str(VENV_PY), "-X", "utf8", str(WORKER), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout, env=clean_env(),
                       creationflags=_NO_WINDOW)
    lines = [x for x in p.stdout.strip().splitlines() if x.startswith("{")]
    if p.returncode != 0 or not lines:
        raise JudgeError((p.stderr or p.stdout)[-800:])
    return json.loads(lines[-1])


def create(did: int, public_dir: Path, judge_dir: Path, target: str | None = None, max_rows: int = 100000) -> dict:
    info = dataset_info(did)
    if info["status"] != "active":
        raise JudgeError(f"dataset {did} is not active on OpenML")
    tgt = target or info["target"]
    if not tgt:
        raise JudgeError(f"dataset {did} has no default target; pass target=<column>")
    if "," in tgt:
        tgt = tgt.split(",")[0]
    if not info["parquet_url"]:
        raise JudgeError(f"dataset {did} has no parquet file on OpenML")
    pq = CACHE / f"{did}.pq"
    if not pq.exists():
        _download(info["parquet_url"], pq)
    meta = _run_worker(["prep", str(pq), tgt, json.dumps(info["ignore"]), str(public_dir), str(judge_dir),
                        str(did), str(max_rows)])
    meta.update(dataset_id=did, name=info["name"], description=info["description"])
    (judge_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    readme = (f"# Challenge: {info['name']} (OpenML dataset {did})\n\n"
              f"Task: {meta['task']}. Target column: `{tgt}`. Metric: {meta['metric']} on hidden test labels.\n"
              f"Files: train.csv ({meta['n_train']} rows, includes `{tgt}`), test.csv ({meta['n_test']} rows, no target).\n"
              f"Both have an `id` column. Submit a CSV with columns `id,prediction` covering every test id.\n"
              f"Reference: a default HistGradientBoosting model scores {meta['baseline']:.4f} on this split. "
              f"Constant prediction scores about {meta['chance']:.3f}.\n"
              + (f"Classes: {meta['classes']}\n" if meta.get("classes") else "")
              + f"\nDataset description (from OpenML):\n{info['description'][:1200]}\n")
    (public_dir / "README.md").write_text(readme, encoding="utf-8")
    return {**meta, "readme": readme}


def score(judge_dir: Path, submission: Path) -> dict:
    return _run_worker(["score", str(judge_dir), str(submission)], timeout=300)
