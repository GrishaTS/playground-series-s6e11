import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import demo_config
from sklearn.preprocessing import LabelEncoder

from competition.demo import create_demo
from competition.pipeline import make_splits, predict_run, train_run, write_submission
from competition.reporting import export_report, record_score


@pytest.fixture
def experiment(tmp_path):
    project = Path(__file__).parents[1]
    config = demo_config(project)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    data = tmp_path / "data"
    create_demo(data)
    return project, config, config_path, data, tmp_path / "runs"


def test_train_predict_and_report(experiment, tmp_path, monkeypatch):
    project, config, config_path, data, outputs = experiment
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://unreachable.invalid:5000")
    run = train_run(config_path, data, outputs, project)
    manifest = json.loads((run / "manifest.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert manifest["status"] == "FINISHED"
    assert manifest["source_sha256"]
    assert metrics["oof_coverage"] == 1
    assert 0 <= metrics["cv_oof"] <= 1
    oof = pd.read_csv(run / "oof.csv")
    assert len(oof) == 240
    assert oof["id"].is_unique
    assert oof[["p_0", "p_1"]].notna().all().all()
    assert set(oof["fold"]) == {0, 1, 2}
    prediction = tmp_path / "again.csv"
    predict_run(run_dir=run, data_dir=data, output=prediction)
    pd.testing.assert_frame_equal(pd.read_csv(prediction), pd.read_csv(run / "submission.csv"))
    assert joblib.load(run / "model.joblib")["features"] == config["data"]["features"]
    record_score(run, public=0.7, private=None, note="Synthetic test score")
    report = tmp_path / "results.csv"
    export_report(outputs, report)
    summary = pd.read_csv(report)
    assert summary.loc[0, "public_lb"] == 0.7
    assert "train-0000" not in report.read_text()
    assert "unreachable.invalid" not in (run / "environment.json").read_text()


def test_group_folds_do_not_share_people(experiment):
    _, config, _, _, _ = experiment
    frame = pd.DataFrame({"person": np.repeat(np.arange(24), 4)})
    target = np.tile([0, 1, 0, 1], 24)
    config["split"] = {"kind": "group", "n_splits": 3, "group_column": "person"}
    seen = []
    for train, valid in make_splits(frame, target, config):
        assert not set(frame.iloc[train]["person"]) & set(frame.iloc[valid]["person"])
        seen.extend(valid)
    assert sorted(seen) == list(range(len(frame)))


def test_time_split_never_trains_on_the_future(experiment):
    _, config, _, _, _ = experiment
    frame = pd.DataFrame({"time": range(40)})
    config["split"] = {"kind": "time", "n_splits": 3, "time_column": "time", "gap": 2}
    for train, valid in make_splits(frame, np.arange(40) % 2, config):
        assert train.max() + 2 < valid.min()
    frame.loc[0, "time"] = 100
    with pytest.raises(ValueError, match="sorted"):
        list(make_splits(frame, np.arange(40) % 2, config))


def test_time_split_rejects_shared_timestamp(experiment):
    _, config, _, _, _ = experiment
    frame = pd.DataFrame({"time": [1] * 40})
    config["split"] = {"kind": "time", "n_splits": 3, "time_column": "time"}
    with pytest.raises(ValueError, match="timestamp"):
        list(make_splits(frame, np.arange(40) % 2, config))


def test_submission_aligns_by_id_not_position(experiment, tmp_path):
    _, config, _, _, _ = experiment
    sample = pd.DataFrame({"id": ["b", "a"], "target": [0, 0]})
    output = tmp_path / "submission.csv"
    write_submission(
        sample,
        pd.Series(["a", "b"]),
        np.array([[0.9, 0.1], [0.2, 0.8]]),
        LabelEncoder().fit([0, 1]),
        config,
        output,
    )
    submission = pd.read_csv(output)
    assert submission["id"].tolist() == ["b", "a"]
    assert submission["target"].tolist() == [0.8, 0.1]
    with pytest.raises(FileExistsError):
        write_submission(
            sample,
            pd.Series(["a", "b"]),
            np.array([[0.9, 0.1], [0.2, 0.8]]),
            LabelEncoder().fit([0, 1]),
            config,
            output,
        )


def test_preprocessing_does_not_learn_validation_values(experiment):
    from competition.model import build_model

    _, config, _, _, _ = experiment
    training = pd.DataFrame({"number": [0, 2, 4, 6], "kind": ["known"] * 4})
    validation = pd.DataFrame({"number": [1000], "kind": ["new"]})
    model = build_model(training, config).fit(training, [0, 1, 0, 1])
    numeric = model["preprocess"].named_transformers_["numeric"]
    assert numeric["scale"].mean_[0] == 3
    assert model.predict_proba(validation).shape == (1, 2)
    assert numeric["scale"].mean_[0] == 3


def test_failed_run_is_recorded(experiment):
    project, config, config_path, data, outputs = experiment
    config["data"]["features"].append("target")
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="exclude the target"):
        train_run(config_path, data, outputs, project)
    manifest = json.loads(next(outputs.glob("*/manifest.json")).read_text())
    assert manifest["status"] == "FAILED"
    assert manifest["error_type"] == "ValueError"


def test_demo_refuses_existing_data(tmp_path):
    create_demo(tmp_path)
    original = (tmp_path / "train.csv").read_bytes()
    with pytest.raises(FileExistsError):
        create_demo(tmp_path)
    assert (tmp_path / "train.csv").read_bytes() == original


def test_data_paths_cannot_escape_root(tmp_path):
    from competition.config import data_file

    with pytest.raises(ValueError, match="inside"):
        data_file(tmp_path, "../outside.csv")


def test_multiclass_label_submission(experiment, tmp_path):
    _, config, _, _, _ = experiment
    config["prediction"] = "label"
    output = tmp_path / "labels.csv"
    write_submission(
        pd.DataFrame({"id": ["a", "b"], "model": ["", ""]}),
        pd.Series(["a", "b"]),
        np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]]),
        LabelEncoder().fit(["alpha", "beta", "gamma"]),
        config,
        output,
    )
    assert pd.read_csv(output)["model"].tolist() == ["gamma", "alpha"]


def test_parquet_submission(experiment, tmp_path):
    _, config, _, _, _ = experiment
    output = tmp_path / "submission.parquet"
    write_submission(
        pd.DataFrame({"id": ["a"], "target": [0]}),
        pd.Series(["a"]),
        np.array([[0.2, 0.8]]),
        LabelEncoder().fit([0, 1]),
        config,
        output,
    )
    assert pd.read_parquet(output).loc[0, "target"] == 0.8


def test_repeated_runs_have_identical_splits_and_oof(experiment):
    project, _, config, data, outputs = experiment
    first = train_run(config, data, outputs, project)
    second = train_run(config, data, outputs, project)
    assert first != second
    assert (first / "folds.csv").read_bytes() == (second / "folds.csv").read_bytes()
    pd.testing.assert_frame_equal(pd.read_csv(first / "oof.csv"), pd.read_csv(second / "oof.csv"))


def test_submission_filename_cannot_escape_run(experiment):
    from competition.config import load_config

    _, config, path, _, _ = experiment
    config["submission_file"] = "../outside.csv"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="filename"):
        load_config(path)


@pytest.mark.parametrize("dtype", ["string", "object"])
def test_missing_categories_and_numbers_are_imputed(experiment, dtype):
    from competition.model import build_model

    _, config, _, _, _ = experiment
    frame = pd.DataFrame(
        {"number": [1.0, None, 3.0, 4.0], "kind": pd.Series(["a", None, "b", "a"], dtype=dtype)}
    )
    model = build_model(frame, config).fit(frame, [0, 1, 0, 1])
    assert np.isfinite(model.predict_proba(frame)).all()
