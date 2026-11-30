"""Logistic-regression stacking over OOF predictions of several runs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def logit(p):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def nested(X, y, folds):
    oof = np.zeros(len(y))
    per_fold = []
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        m = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
        per_fold.append(float(roc_auc_score(y[va], oof[va])))
    return float(roc_auc_score(y, oof)), per_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("COMP_DATA_DIR", "data")))
    ap.add_argument("--min-gain", type=float, default=0.00002)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}")
    sample = pd.read_csv(args.data / "sample_submission.csv", dtype={"id": str})
    id_col = sample.columns[0]
    pred_col = sample.columns[1]

    names, oofs, tests = [], [], []
    ref = None
    for run in args.runs:
        oof = pd.read_csv(run / "oof.csv", dtype={id_col: str})
        key = oof[[id_col, "fold"]]
        if ref is None:
            ref, y = key, oof["target"].to_numpy()
        elif not key.equals(ref) or not np.array_equal(y, oof["target"].to_numpy()):
            raise SystemExit(f"id/fold/target differ in {run}")
        sub = pd.read_csv(run / "submission.csv", dtype={id_col: str})
        if not sub[id_col].equals(sample[id_col]):
            sub = sub.set_index(id_col).loc[sample[id_col]].reset_index()
        names.append(run.name)
        oofs.append(logit(oof["p_1"]))
        tests.append(logit(sub[pred_col]))
    folds = ref["fold"].to_numpy()
    X, T = np.column_stack(oofs), np.column_stack(tests)
    members = {n: float(roc_auc_score(y, X[:, i])) for i, n in enumerate(names)}
    for n, a in members.items():
        print(f"member {n}: oof auc {a:.5f}")

    chosen = list(range(len(names)))
    if args.greedy:
        chosen = [int(np.argmax([members[n] for n in names]))]
        best = nested(X[:, chosen], y, folds)[0]
        while True:
            cands = [
                (nested(X[:, [*chosen, j]], y, folds)[0], j)
                for j in range(len(names))
                if j not in chosen
            ]
            if not cands:
                break
            auc, j = max(cands)
            if auc - best <= args.min_gain:
                break
            chosen.append(j)
            best = auc
            print(f"greedy add {names[j]}: {auc:.5f}")
        print("chosen:", [names[i] for i in chosen])
    auc, per_fold = nested(X[:, chosen], y, folds)
    for f, a in enumerate(per_fold):
        print(f"fold {f}: {a:.5f}")
    print(f"stack nested oof auc: {auc:.5f}")

    model = LogisticRegression(C=1.0, max_iter=1000).fit(X[:, chosen], y)
    pred = model.predict_proba(T[:, chosen])[:, 1]
    out = sample.copy()
    out[pred_col] = pred
    args.out.mkdir(parents=True)
    out.to_csv(args.out / "submission.csv", index=False)
    metrics = {
        "cv_oof": auc,
        "cv_folds": per_fold,
        "members": members,
        "chosen": [names[i] for i in chosen],
        "coefs": dict(zip([names[i] for i in chosen], map(float, model.coef_[0]), strict=True)),
        "intercept": float(model.intercept_[0]),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
