"""Stronger reference models on the exam splits, so the agent is compared with more than a default model.

  python -m ouroboros baselines [--time 300]

Each exam dataset is rebuilt with judge.create (same seed, so the same train/test split the exams use) and scored
by the same judge as the agent. Results go to data/strong_baselines.json. data/ is blocked inside the agent's
sandbox, so it can never read these predictions.

  - Default HGB: sklearn HistGradientBoosting, default settings. This is the exam's reference: level points are
    measured against it.
  - HGB balanced: the same model with class_weight='balanced', the one-line change a practitioner makes when the
    metric is balanced accuracy.
  - AutoGluon: AutoML (good_quality preset, eval_metric=balanced_accuracy, which also calibrates the decision
    threshold for binary tasks). Runs in its own venv (.baseline-venv) so its dependencies can't break the agent's.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ..config import DATA_DIR, ROOT, load_config
from ..keys import clean_env
from . import judge
from .sandbox import VENV_PY

BASE_PY = ROOT / ".baseline-venv" / "Scripts" / "python.exe"
OUT = DATA_DIR / "strong_baselines.json"

HGB_BALANCED = r'''
import sys, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
pub, target, out = sys.argv[1], sys.argv[2], sys.argv[3]
tr = pd.read_csv(pub + "/train.csv"); te = pd.read_csv(pub + "/test.csv")
y = tr.pop(target).astype(str)
Xtr, Xte = tr.drop(columns=["id"]), te.drop(columns=["id"])
cat = [c for c in Xtr.columns if not pd.api.types.is_numeric_dtype(Xtr[c])]   # object or pandas "str" dtype
for c in cat:
    codes = {v: i for i, v in enumerate(pd.concat([Xtr[c], Xte[c]]).astype(str).unique())}
    Xtr[c] = Xtr[c].astype(str).map(codes); Xte[c] = Xte[c].astype(str).map(codes)
mask = [c in cat for c in Xtr.columns]
clf = HistGradientBoostingClassifier(random_state=0, class_weight="balanced",
                                     categorical_features=mask if any(mask) else None)
clf.fit(Xtr, y)
pd.DataFrame({"id": te["id"], "prediction": clf.predict(Xte)}).to_csv(out, index=False)
'''

AUTOGLUON = r'''
import os, shutil, sys, pandas as pd
from autogluon.tabular import TabularPredictor
pub, target, out, tl = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
tr = pd.read_csv(pub + "/train.csv").drop(columns=["id"]); te = pd.read_csv(pub + "/test.csv")
tr[target] = tr[target].astype(str)
model_dir = os.path.join(os.path.dirname(os.path.abspath(out)), "ag_model")   # same drive as cwd (Windows relpath)
shutil.rmtree(model_dir, ignore_errors=True)
p = TabularPredictor(label=target, eval_metric="balanced_accuracy", path=model_dir, verbosity=0)
p.fit(tr, time_limit=tl, presets="good_quality")
pd.DataFrame({"id": te["id"], "prediction": p.predict(te.drop(columns=["id"]))}).to_csv(out, index=False)
'''


def _run(py: Path, code: str, args: list[str], workdir: Path, timeout: int) -> None:
    script = workdir / "_baseline_script.py"
    script.write_text(code, encoding="utf-8")
    p = subprocess.run([str(py), str(script), *args], capture_output=True, text=True, timeout=timeout,
                       cwd=str(workdir), env=clean_env())
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout)[-1500:])


def compute(time_limit: int = 300, log=print) -> dict:
    cfg = load_config()["mind"]
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    ag = f"AutoGluon ({time_limit}s)"
    legend = ("Default HGB = sklearn HistGradientBoosting with default settings (the exam's reference). HGB balanced = "
              "the same model with class_weight='balanced'. " + f"{ag} = AutoML, good_quality preset, "
              "balanced-accuracy metric with decision-threshold calibration, tree models only (torch not installed, so its "
              "neural nets are skipped). All scored by the same judge on the same held-out test split as the agent's exams.")
    for did in cfg["exam_datasets"]:
        if str(did) in out and (ag in out[str(did)]["scores"] or not BASE_PY.exists()):
            continue                                  # already computed
        d = DATA_DIR / "baselines" / str(did)
        pub, jd = d / "public", d / "judge"
        meta = judge.create(int(did), pub, jd)
        scores = {"Default HGB": meta["baseline"]}
        _run(VENV_PY, HGB_BALANCED, [str(pub), meta["target"], str(d / "hgb_balanced.csv")], d, 1800)
        scores["HGB balanced"] = judge.score(jd, d / "hgb_balanced.csv")["score"]
        if BASE_PY.exists():
            _run(BASE_PY, AUTOGLUON, [str(pub), meta["target"], str(d / "autogluon.csv"), str(time_limit)], d,
                 time_limit * 4 + 900)
            scores[ag] = judge.score(jd, d / "autogluon.csv")["score"]
        out[str(did)] = {"name": meta["name"], "scores": scores, "legend": legend}
        OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
        log(f"[baselines] {meta['name']}: " + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()))
    return out
