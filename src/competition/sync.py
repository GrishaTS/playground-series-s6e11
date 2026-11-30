import hashlib
import json
import os
from pathlib import Path

import yaml

from competition.tracking import file_hash, write_json


def sync_run(run_dir: Path, client=None) -> str:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["status"] not in {"FINISHED", "FAILED"}:
        raise ValueError("Wait for the local run to finish before syncing")
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise ValueError("Set MLFLOW_TRACKING_URI outside the repository")
    destination = hashlib.sha256(uri.encode()).hexdigest()
    state_path = run_dir / ".mlflow-sync.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state and state["destination"] != destination:
        raise ValueError("This run was synced to a different tracking destination")
    if client is None:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(manifest["experiment"])
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(manifest["experiment"])
    )
    if not state:
        matches = client.search_runs(
            [experiment_id], filter_string=f"tags.local_run_id = '{manifest['run_id']}'"
        )
        run_id = (
            matches[0].info.run_id
            if matches
            else client.create_run(
                experiment_id,
                tags={"local_run_id": manifest["run_id"], "mlflow.runName": manifest["name"]},
            ).info.run_id
        )
        state = {"destination": destination, "run_id": run_id, "artifacts": {}, "metrics": {}}
        write_json(state_path, state)
    run_id = state["run_id"]
    tags = {
        key: str(manifest[key])
        for key in ("git_commit", "git_dirty", "source_sha256", "split_sha256", "hypothesis")
        if key in manifest
    }
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    for key in ("seed", "metric"):
        client.log_param(run_id, key, str(config[key]))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    for name, value in metrics.items():
        if state["metrics"].get(name) != value:
            client.log_metric(run_id, name, value)
            state["metrics"][name] = value
            write_json(state_path, state)
    for name in ("config.yaml", "manifest.json", "metrics.json", "environment.json"):
        path = run_dir / name
        digest = file_hash(path)
        if state["artifacts"].get(name) != digest:
            client.log_artifact(run_id, str(path))
            state["artifacts"][name] = digest
            write_json(state_path, state)
    client.set_terminated(run_id, manifest["status"])
    return run_id
