import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder

from competition.config import data_file, load_config
from competition.model import build_model
from competition.tracking import Run, file_hash


def make_splits(frame: pd.DataFrame, target: np.ndarray, config: dict):
    split = config["split"]
    options = {"n_splits": split["n_splits"]}
    if split["kind"] == "stratified":
        yield from StratifiedKFold(**options, shuffle=True, random_state=config["seed"]).split(
            frame, target
        )
    elif split["kind"] == "group":
        column = split["group_column"]
        if frame[column].isna().any():
            raise ValueError("Group column contains missing values")
        yield from StratifiedGroupKFold(**options, shuffle=True, random_state=config["seed"]).split(
            frame, target, groups=frame[column]
        )
    elif split["kind"] == "time":
        column = split["time_column"]
        if frame[column].isna().any() or not frame[column].is_monotonic_increasing:
            raise ValueError(
                "Time column must be sorted in increasing order without missing values"
            )
        for train, valid in TimeSeriesSplit(**options, gap=split.get("gap", 0)).split(frame):
            if frame[column].iloc[train].max() >= frame[column].iloc[valid].min():
                raise ValueError(
                    "Time folds must not split a timestamp across train and validation"
                )
            yield train, valid
    else:
        raise ValueError("split.kind must be stratified, group or time")


def score(target: np.ndarray, probabilities: np.ndarray, metric: str) -> float:
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(target, probabilities.argmax(axis=1)))
    if probabilities.shape[1] == 2:
        return float(roc_auc_score(target, probabilities[:, 1]))
    return float(roc_auc_score(target, probabilities, multi_class="ovr", average="macro"))


def read_frame(path: Path, id_column: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={id_column: str})
    if id_column not in frame or frame[id_column].isna().any():
        raise ValueError(f"Missing IDs in {path.name}")
    if frame[id_column].duplicated().any():
        raise ValueError(f"Duplicate IDs in {path.name}")
    return frame


def write_submission(
    sample: pd.DataFrame,
    test_ids: pd.Series,
    probabilities: np.ndarray,
    encoder: LabelEncoder,
    config: dict,
    output: Path,
) -> None:
    id_column = config["data"]["id_column"]
    if sample[id_column].duplicated().any() or sample[id_column].isna().any():
        raise ValueError("Submission template must have unique, non-missing IDs")
    if set(sample[id_column]) != set(test_ids):
        raise ValueError("Test IDs and sample submission IDs differ")
    if not np.isfinite(probabilities).all():
        raise ValueError("Predictions contain non-finite values")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Class probabilities must be between zero and one")
    columns = [column for column in sample if column != id_column]
    if config.get("prediction", "probability") == "label":
        if len(columns) != 1:
            raise ValueError("Label submissions need one prediction column")
        values = encoder.inverse_transform(probabilities.argmax(axis=1)).reshape(-1, 1)
    elif len(columns) == 1 and probabilities.shape[1] == 2:
        values = probabilities[:, 1:2]
    elif set(columns) == {str(label) for label in encoder.classes_}:
        values = probabilities[:, [list(map(str, encoder.classes_)).index(c) for c in columns]]
    else:
        raise ValueError("Submission columns must match the model's class labels")
    predictions = pd.DataFrame(values, index=test_ids.to_numpy(), columns=columns)
    submission = sample.copy()
    for column in columns:
        submission[column] = predictions.loc[sample[id_column], column].to_numpy()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".parquet":
        submission.to_parquet(output, index=False)
    else:
        submission.to_csv(output, index=False)


def predict_run(*, run_dir: Path, data_dir: Path, output: Path) -> None:
    config = load_config(run_dir / "config.yaml")
    data = config["data"]
    test = read_frame(data_file(data_dir, data["test_file"]), data["id_column"])
    sample_path = data_file(data_dir, data["sample_submission_file"])
    if sample_path.suffix == ".parquet":
        sample = pd.read_parquet(sample_path)
        sample[data["id_column"]] = sample[data["id_column"]].astype(str)
    else:
        sample = read_frame(sample_path, data["id_column"])
    artifact = joblib.load(run_dir / "model.joblib")
    probabilities = artifact["model"].predict_proba(test[artifact["features"]])
    write_submission(
        sample, test[data["id_column"]], probabilities, artifact["encoder"], config, output
    )


def train_run(config_path: Path, data_dir: Path, output_dir: Path, project: Path) -> Path:
    config = load_config(config_path)
    with Run(config, output_dir, project) as run:
        started = time.monotonic()
        data = config["data"]
        train_path = data_file(data_dir, data["train_file"])
        frame = read_frame(train_path, data["id_column"])
        if frame[data["target_column"]].isna().any():
            raise ValueError("Training labels contain missing values")
        features = data["features"]
        if not features or data["target_column"] in features or len(set(features)) != len(features):
            raise ValueError("Features must be unique, non-empty and exclude the target")
        encoder = LabelEncoder().fit(frame[data["target_column"]])
        target = encoder.transform(frame[data["target_column"]])
        if len(encoder.classes_) < 2:
            raise ValueError("Classification needs at least two classes")
        probabilities = np.full((len(frame), len(encoder.classes_)), np.nan)
        fold_ids = np.full(len(frame), -1)
        fold_scores = []
        for fold, (train, valid) in enumerate(make_splits(frame, target, config)):
            if len(np.unique(target[train])) != len(encoder.classes_):
                raise ValueError("A training fold is missing a class; change the split")
            model = build_model(frame[features], config)
            model.fit(frame.iloc[train][features], target[train])
            probabilities[valid] = model.predict_proba(frame.iloc[valid][features])
            fold_ids[valid] = fold
            fold_score = score(target[valid], probabilities[valid], config["metric"])
            fold_scores.append(fold_score)
            run.metric(f"fold_{fold}", fold_score)
        covered = fold_ids >= 0
        run.metric("cv_oof", score(target[covered], probabilities[covered], config["metric"]))
        run.metric("cv_mean", np.mean(fold_scores))
        run.metric("cv_std", np.std(fold_scores))
        run.metric("oof_coverage", covered.mean())
        folds = pd.DataFrame({data["id_column"]: frame[data["id_column"]], "fold": fold_ids})
        folds.to_csv(run.path / "folds.csv", index=False)
        oof = folds.copy()
        oof["target"] = target
        for index in range(len(encoder.classes_)):
            oof[f"p_{index}"] = probabilities[:, index]
        oof.to_csv(run.path / "oof.csv", index=False)
        classes = [str(label) for label in encoder.classes_]
        (run.path / "classes.json").write_text(json.dumps(classes) + "\n")
        model = build_model(frame[features], config)
        model.fit(frame[features], target)
        joblib.dump(
            {"model": model, "encoder": encoder, "features": features}, run.path / "model.joblib"
        )
        run.manifest["data_sha256"] = {
            name: file_hash(data_file(data_dir, name))
            for name in (data["train_file"], data["test_file"], data["sample_submission_file"])
        }
        run.manifest["split_sha256"] = file_hash(run.path / "folds.csv")
        run.manifest["classes_sha256"] = hashlib.sha256(json.dumps(classes).encode()).hexdigest()
        predict_run(
            run_dir=run.path,
            data_dir=data_dir,
            output=run.path / config.get("submission_file", "submission.csv"),
        )
        run.metric("seconds", time.monotonic() - started)
    return run.path
