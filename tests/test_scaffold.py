from pathlib import Path

import pytest
import yaml

from competition.scaffold import new_project


def test_new_project_is_a_fresh_copy(tmp_path):
    template = Path(__file__).parents[1]
    destination = tmp_path / "new-competition"
    new_project(template, destination, "some-competition")
    assert (destination / ".git").is_dir()
    assert not (destination / "outputs").exists()
    assert not (destination / ".env").exists()
    config = yaml.safe_load((destination / "configs/baseline.yaml").read_text())
    assert config["competition"] == "some-competition"
    assert (destination / "uv.lock").read_bytes() == (template / "uv.lock").read_bytes()
    with pytest.raises(FileExistsError):
        new_project(template, destination, "another")
