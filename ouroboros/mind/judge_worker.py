"""Trusted judge subprocess (runs in the agent venv because it needs pandas/sklearn, but WITHOUT the sandbox guard).

  prep  <parquet> <target> <ignore_json> <out_public_dir> <out_judge_dir> <seed> <max_rows>
  score <judge_dir> <submission_csv>
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import train_test_split


def _task_type(y: pd.Series) -> str:
    if y.dtype == object or str(y.dtype) in ("category", "bool", "string") or y.nunique() <= 20:
        return "classification"
    return "regression"


def _baseline(Xtr, ytr, Xte, task):
    Xtr, Xte = Xtr.copy(), Xte.copy()
    cat_cols = [c for c in Xtr.columns if Xtr[c].dtype == object or str(Xtr[c].dtype) in ("category", "bool", "string")]
    for c in cat_cols:
        cats = {v: i for i, v in enumerate(pd.concat([Xtr[c], Xte[c]]).astype(str).unique())}
        Xtr[c] = Xtr[c].astype(str).map(cats)
        Xte[c] = Xte[c].astype(str).map(cats)
    mask = [c in cat_cols for c in Xtr.columns]
    if task == "classification":
        m = HistGradientBoostingClassifier(random_state=0, categorical_features=mask if any(mask) else None)
    else:
        m = HistGradientBoostingRegressor(random_state=0, categorical_features=mask if any(mask) else None)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def metric(task, y_true, y_pred):
    if task == "classification":
        return float(balanced_accuracy_score(pd.Series(y_true).astype(str), pd.Series(y_pred).astype(str)))
    return float(r2_score(y_true.astype(float), pd.to_numeric(pd.Series(y_pred), errors="coerce").fillna(0)))


def prep(pq, target, ignore_json, pub, jd, seed, max_rows):
    import os
    df = pd.read_parquet(pq)
    ignore = [c for c in json.loads(ignore_json) if c in df.columns and c != target]
    df = df.drop(columns=ignore)
    if target not in df.columns:
        raise SystemExit(f"target {target!r} not in columns {list(df.columns)[:30]}")
    df = df[df[target].notna()].reset_index(drop=True)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    y = df[target]
    task = _task_type(y)
    if task == "classification":
        y = y.astype(str)
        vc = y.value_counts()
        keep = y.isin(vc[vc >= 2].index)
        df, y = df[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    X = df.drop(columns=[target])
    strat = y if task == "classification" else None
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed, stratify=strat)
    Xtr, Xte, ytr, yte = X.iloc[idx_tr], X.iloc[idx_te], y.iloc[idx_tr], y.iloc[idx_te]
    os.makedirs(pub, exist_ok=True)
    os.makedirs(jd, exist_ok=True)
    train = Xtr.copy()
    train[target] = ytr.values
    train.insert(0, "id", idx_tr)
    train.to_csv(os.path.join(pub, "train.csv"), index=False)
    test = Xte.copy()
    test.insert(0, "id", idx_te)
    test.to_csv(os.path.join(pub, "test.csv"), index=False)
    pd.DataFrame({"id": idx_te, "y": yte.values}).to_csv(os.path.join(jd, "answers.csv"), index=False)
    base_pred = _baseline(Xtr, ytr, Xte, task)
    base = metric(task, yte.values, base_pred)
    meta = {"task": task, "target": target, "metric": "balanced_accuracy" if task == "classification" else "r2",
            "baseline": round(base, 5), "chance": round(1.0 / y.nunique(), 5) if task == "classification" else 0.0,
            "n_train": len(train), "n_test": len(test), "n_features": X.shape[1],
            "classes": sorted(y.unique().tolist())[:50] if task == "classification" else None}
    json.dump(meta, open(os.path.join(jd, "meta.json"), "w"))
    print(json.dumps(meta))


def score(jd, sub):
    import os
    meta = json.load(open(os.path.join(jd, "meta.json")))
    ans = pd.read_csv(os.path.join(jd, "answers.csv"))
    try:
        s = pd.read_csv(sub)
    except Exception as e:
        print(json.dumps({"error": f"could not read submission CSV: {e}"}))
        return
    cols = [c.lower() for c in s.columns]
    if "id" not in cols or len(s.columns) < 2:
        print(json.dumps({"error": f"submission must have columns id,prediction; got {list(s.columns)[:10]}"}))
        return
    s.columns = cols
    pcol = "prediction" if "prediction" in cols else [c for c in cols if c != "id"][0]
    s = s.drop_duplicates("id").set_index("id")
    missing = (~ans["id"].isin(s.index)).sum()
    if missing:
        print(json.dumps({"error": f"submission is missing {missing} of {len(ans)} test ids"}))
        return
    pred = s.loc[ans["id"], pcol].values
    if meta["task"] == "classification":
        pred = pd.Series(pred).astype(str)
        # tolerate 1.0 vs 1 style mismatches
        classes = set(map(str, meta["classes"] or []))
        def fix(v):
            if v in classes:
                return v
            try:
                f = float(v)
                for c in classes:
                    try:
                        if float(c) == f:
                            return c
                    except ValueError:
                        pass
            except ValueError:
                pass
            return v
        pred = pred.map(fix)
    m = metric(meta["task"], ans["y"].values, pred)
    print(json.dumps({"metric": meta["metric"], "score": round(m, 5), "baseline": meta["baseline"],
                      "gain": round(m - meta["baseline"], 5)}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]), int(sys.argv[8]))
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3])
