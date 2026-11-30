from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def create_demo(data_dir: Path) -> None:
    names = ("train.csv", "test.csv", "sample_submission.csv")
    if any((data_dir / name).exists() for name in names):
        raise FileExistsError("Demo would overwrite existing data; choose a new data directory")
    values, labels = make_classification(
        n_samples=300, n_features=4, n_informative=3, n_redundant=0, random_state=42
    )
    frame = pd.DataFrame(values, columns=[f"f{i}" for i in range(4)])
    frame["category"] = np.where(frame["f0"] > 0, "positive", "negative")
    train, test = frame.iloc[:240].copy(), frame.iloc[240:].copy()
    train.insert(0, "id", [f"train-{i:04}" for i in range(len(train))])
    test.insert(0, "id", [f"test-{i:04}" for i in range(len(test))])
    train["target"] = labels[:240]
    data_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(data_dir / names[0], index=False)
    test.to_csv(data_dir / names[1], index=False)
    pd.DataFrame({"id": test["id"], "target": 0.0}).to_csv(data_dir / names[2], index=False)
