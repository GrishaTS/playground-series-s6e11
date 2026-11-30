import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml
from conftest import demo_config

from competition.demo import create_demo
from competition.packaging import build_bundle
from competition.pipeline import train_run


def test_real_bundle_predicts_without_project_checkout(tmp_path):
    project = Path(__file__).parents[1]
    data = tmp_path / "data"
    create_demo(data)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(demo_config(project)))
    run = train_run(config_path, data, tmp_path / "runs", project)
    bundle = build_bundle(project, run, tmp_path / "bundle", "grishats", "baseline", "model-input")
    inputs, working = tmp_path / "input", tmp_path / "working"
    working.mkdir()
    artifact = inputs / "datasets" / "grishats" / "model-input" / "versions" / "1"
    artifact.parent.mkdir(parents=True)
    shutil.copytree(bundle / "dataset", artifact)
    competition = yaml.safe_load((project / "configs/baseline.yaml").read_text())["competition"]
    shutil.copytree(data, inputs / "competitions" / competition)
    script = (bundle / "kernel" / "run.py").read_text()
    script = script.replace("/kaggle/input", str(inputs)).replace("/kaggle/working", str(working))
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=working,
        env={**os.environ, "PYTHONPATH": "", "MLFLOW_TRACKING_URI": "http://offline.invalid"},
        check=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(working / "submission.csv"), pd.read_csv(run / "submission.csv")
    )
    assert not list(artifact.rglob(".env"))
    assert not list(artifact.rglob(".git"))
    assert "offline.invalid" not in json.dumps(json.loads((bundle / "manifest.json").read_text()))
