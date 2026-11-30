import json
from types import SimpleNamespace

import pytest
import yaml

from competition.sync import sync_run


class Client:
    def __init__(self):
        self.created = 0
        self.artifacts = []
        self.metrics = []
        self.status = None
        self.fail = False

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="test")

    def search_runs(self, *args, **kwargs):
        return []

    def create_run(self, *args, **kwargs):
        self.created += 1
        return SimpleNamespace(info=SimpleNamespace(run_id="remote-id"))

    def set_tag(self, *args):
        pass

    def log_param(self, *args):
        pass

    def log_metric(self, run, name, value):
        self.metrics.append((name, value))

    def log_artifact(self, run, path):
        if self.fail:
            raise ConnectionError("offline")
        self.artifacts.append(path)

    def set_terminated(self, run, status):
        self.status = status


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example.invalid")
    manifest = {
        "run_id": "local-123",
        "experiment": "kaggle/test",
        "name": "test",
        "status": "FINISHED",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "metrics.json").write_text(json.dumps({"cv_oof": 0.8}))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"seed": 42, "metric": "roc_auc"}))
    (tmp_path / "environment.json").write_text("{}")
    (tmp_path / "model.joblib").write_text("private model")
    (tmp_path / "oof.csv").write_text("private IDs")
    return tmp_path


def test_sync_is_repeatable_and_only_uploads_metadata(local_run):
    client = Client()
    assert sync_run(local_run, client) == "remote-id"
    assert sync_run(local_run, client) == "remote-id"
    assert client.created == 1
    assert len(client.artifacts) == 4
    assert len(client.metrics) == 1
    assert not any("joblib" in path or "oof" in path for path in client.artifacts)
    assert client.status == "FINISHED"


def test_sync_recovers_after_a_network_failure(local_run):
    client = Client()
    client.fail = True
    with pytest.raises(ConnectionError):
        sync_run(local_run, client)
    assert (local_run / "metrics.json").is_file()
    client.fail = False
    sync_run(local_run, client)
    assert client.created == 1
    assert len(client.metrics) == 1
    assert len(client.artifacts) == 4


def test_changed_score_is_synced_without_duplicate_run(local_run):
    client = Client()
    sync_run(local_run, client)
    (local_run / "metrics.json").write_text(json.dumps({"cv_oof": 0.8, "public_lb": 0.75}))
    sync_run(local_run, client)
    assert client.created == 1
    assert len(client.metrics) == 2
    assert len(client.artifacts) == 5


def test_cannot_reuse_receipt_for_a_different_server(local_run, monkeypatch):
    client = Client()
    sync_run(local_run, client)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://different.invalid")
    with pytest.raises(ValueError, match="different"):
        sync_run(local_run, client)


def test_sync_requires_finished_run(local_run):
    path = local_run / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["status"] = "RUNNING"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="finish"):
        sync_run(local_run, Client())


def test_real_local_mlflow_roundtrip(local_run, monkeypatch, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'tracking.db'}")
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'tracking.db'}")
    run_id = sync_run(local_run, client)
    assert sync_run(local_run, client) == run_id
    remote = client.get_run(run_id)
    assert remote.info.status == "FINISHED"
    assert remote.data.metrics["cv_oof"] == 0.8
    assert len(client.search_runs([remote.info.experiment_id])) == 1
