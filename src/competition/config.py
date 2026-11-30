from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    for field in ("competition", "name", "seed", "data", "split", "model", "metric"):
        if field not in config:
            raise ValueError(f"Missing config field: {field}")
    if config["metric"] not in {"roc_auc", "balanced_accuracy"}:
        raise ValueError("Supported metrics: roc_auc, balanced_accuracy")
    if config.get("prediction", "probability") not in {"probability", "label"}:
        raise ValueError("prediction must be probability or label")
    submission = config.get("submission_file", "submission.csv")
    if (
        not isinstance(submission, str)
        or Path(submission).name != submission
        or "\\" in submission
        or Path(submission).suffix not in {".csv", ".parquet"}
    ):
        raise ValueError("submission_file must be a CSV or Parquet filename")
    return config


def data_file(root: Path, name: str) -> Path:
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Data files must stay inside the data directory")
    return path
