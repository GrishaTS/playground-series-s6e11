"""Optuna search for the hgb model on the same folds as every other run.

Usage: uv run --locked --extra tune python scripts/tune.py --trials 50
Writes configs/hgb_tuned.yaml; the real run is `comp train` on that config.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import optuna
import yaml
from sklearn.preprocessing import LabelEncoder

from competition.config import data_file, load_config
from competition.model import build_model
from competition.pipeline import make_splits, read_frame, score

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--base", default=str(root / "configs/hgb_reg.yaml"))
parser.add_argument("--trials", type=int, default=50)
args = parser.parse_args()

config = load_config(Path(args.base))
data = config["data"]
frame = read_frame(
    data_file(Path(os.environ["COMP_DATA_DIR"]), data["train_file"]), data["id_column"]
)
target = LabelEncoder().fit_transform(frame[data["target_column"]])
features = data["features"]
folds = list(make_splits(frame, target, config))
out = Path(os.environ["COMP_OUTPUT_DIR"])


def objective(trial: optuna.Trial) -> float:
    cfg = {
        **config,
        "model": {
            "kind": "hgb",
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 63),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 1000, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-2, 50, log=True),
            "early_stopping": False,
        },
    }
    scores = []
    for step, (train, valid) in enumerate(folds):
        model = build_model(frame[features], cfg)
        model.fit(frame.iloc[train][features], target[train])
        scores.append(
            score(target[valid], model.predict_proba(frame.iloc[valid][features]), "roc_auc")
        )
        trial.report(float(np.mean(scores)), step)
        if trial.should_prune():
            raise optuna.TrialPruned
    return float(np.mean(scores))


study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=config["seed"]),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
    storage=f"sqlite:///{out / 'optuna_hgb.db'}",
    study_name="hgb",
    load_if_exists=True,
)
study.optimize(objective, n_trials=args.trials)
print("best", study.best_value, study.best_params)

best = {"kind": "hgb", **study.best_params, "early_stopping": False}
tuned = {
    **config,
    "name": "hgb_tuned",
    "model": best,
    "hypothesis": f"Optuna ({len(study.trials)} trials, TPE, same folds) finds better hgb "
    f"params than hgb_reg; search best mean AUC {study.best_value:.5f}.",
}
(root / "configs/hgb_tuned.yaml").write_text(yaml.safe_dump(tuned, sort_keys=False))
