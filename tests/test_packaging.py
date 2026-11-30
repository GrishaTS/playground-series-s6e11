import hashlib
import json
import subprocess
import sys

import pytest

from competition.packaging import build_bundle


@pytest.fixture
def workspace(tmp_path):
    project = tmp_path / "project"
    run = project / "runs" / "one"
    package = run / "source" / "competition"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "pipeline.py").write_text("VERSION = 'snapshot'\n")
    (run / "model.joblib").write_bytes(b"model")
    (run / "config.yaml").write_text("competition: titanic\nsubmission_file: submission.csv\n")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in package.glob("*.py")}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    (run / "manifest.json").write_text(json.dumps({"source_sha256": digest}))
    (project / ".env").write_text("SECRET")
    (package / ".env").write_text("SECRET")
    (package / "private.txt").write_text("private")
    (package / ".git").mkdir()
    (package / ".git" / "secret.py").write_text("SECRET")
    current = project / "src" / "competition"
    current.mkdir(parents=True)
    (current / "pipeline.py").write_text("VERSION = 'new'\n")
    return project, run, tmp_path / "bundle"


def test_bundle_snapshot_metadata_and_hashes(workspace):
    project, run, destination = workspace
    assert build_bundle(project, run, destination, "owner", "my-kernel", "my-input") == destination
    dataset = destination / "dataset"
    assert "snapshot" in (dataset / "source/competition/pipeline.py").read_text()
    assert not list(destination.rglob(".env"))
    assert not list(destination.rglob("secret.py"))
    assert not list(destination.rglob("private.txt"))
    metadata = json.loads((destination / "kernel/kernel-metadata.json").read_text())
    assert metadata["dataset_sources"] == ["owner/my-input"]
    assert metadata["competition_sources"] == ["titanic"]
    assert metadata["is_private"] and not metadata["enable_internet"] and not metadata["enable_gpu"]
    assert json.loads((dataset / "dataset-metadata.json").read_text())["licenses"] == [
        {"name": "other"}
    ]
    manifest = json.loads((destination / "manifest.json").read_text())
    assert (
        manifest["run_manifest"]["source_sha256"]
        == json.loads((run / "manifest.json").read_text())["source_sha256"]
    )
    for relative, digest in manifest["files"].items():
        assert hashlib.sha256((destination / relative).read_bytes()).hexdigest() == digest
    script = (destination / "kernel/run.py").read_text()
    assert 'artifact / "source"' in script and '"competitions"' in script


def test_existing_destination_untouched(workspace):
    project, run, destination = workspace
    destination.mkdir()
    (destination / "keep").write_text("original")
    with pytest.raises(FileExistsError):
        build_bundle(project, run, destination, "owner", "kernel", "input")
    assert (destination / "keep").read_text() == "original"


def test_symlinks_rejected(workspace):
    project, run, destination = workspace
    (run / "source/competition/link.py").symlink_to(project / ".env")
    with pytest.raises(ValueError, match="Symlink"):
        build_bundle(project, run, destination, "owner", "kernel", "input")
    assert not destination.exists()


@pytest.mark.parametrize("field", ["owner", "kernel_slug", "input_slug"])
def test_traversal_slug_rejected(workspace, field):
    project, run, destination = workspace
    values = {"owner": "owner", "kernel_slug": "kernel", "input_slug": "input"}
    values[field] = "../secret"
    with pytest.raises(ValueError):
        build_bundle(project, run, destination, **values)
    assert not destination.exists()


def test_destination_inside_run_rejected(workspace):
    project, run, _ = workspace
    with pytest.raises(ValueError):
        build_bundle(project, run, run / "bundle", "owner", "kernel", "input")


def test_modified_snapshot_rejected(workspace):
    project, run, destination = workspace
    (run / "source/competition/pipeline.py").write_text("changed")
    with pytest.raises(ValueError, match="does not match"):
        build_bundle(project, run, destination, "owner", "kernel", "input")
    assert not destination.exists()


def test_generated_script_runs_with_nested_mount(workspace, tmp_path):
    project, run, destination = workspace
    package = run / "source/competition"
    (package / "pipeline.py").write_text(
        "def predict_run(*, run_dir, data_dir, output):\n"
        "    output.write_text(str(run_dir) + '\\n' + str(data_dir))\n"
    )
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in package.glob("*.py")}
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(
                    json.dumps(hashes, sort_keys=True).encode()
                ).hexdigest()
            }
        )
    )
    build_bundle(project, run, destination, "owner", "kernel", "my-input")
    input_root = tmp_path / "input"
    nested = input_root / "datasets/owner/my-input"
    nested.parent.mkdir(parents=True)
    import shutil

    shutil.copytree(destination / "dataset", nested)
    working = tmp_path / "working"
    working.mkdir()
    script = (
        (destination / "kernel/run.py")
        .read_text()
        .replace("/kaggle/input", str(input_root))
        .replace("/kaggle/working", str(working))
    )
    subprocess.run([sys.executable, "-c", script], check=True)
    assert (working / "submission.csv").read_text().splitlines() == [
        str(nested),
        str(input_root / "competitions/titanic"),
    ]
