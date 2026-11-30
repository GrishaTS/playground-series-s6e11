from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import yaml


def _slug(value: str, name: str) -> None:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value)
        or len(value) > 50
    ):
        raise ValueError(f"Invalid {name}: {value!r}")


def _file(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file, not a symlink: {path}")


def build_bundle(
    project: Path, run_dir: Path, destination: Path, owner: str, kernel_slug: str, input_slug: str
) -> Path:
    for name, value in (("owner", owner), ("kernel_slug", kernel_slug), ("input_slug", input_slug)):
        _slug(value, name)
    if len(input_slug) < 3:
        raise ValueError("input_slug must contain at least 3 characters")
    project, run_dir, destination = (
        Path(project).absolute(),
        Path(run_dir).absolute(),
        Path(destination).absolute(),
    )
    package = run_dir / "source" / "competition"
    for path in (project, run_dir, run_dir / "source", package):
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Expected a directory, not a symlink: {path}")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    resolved_destination = destination.resolve()
    if resolved_destination.is_relative_to(
        (project / "src").resolve()
    ) or resolved_destination.is_relative_to(run_dir.resolve()):
        raise ValueError("Destination must be outside the source and run directories")
    artifacts = [run_dir / name for name in ("model.joblib", "config.yaml", "manifest.json")]
    for path in artifacts:
        _file(path)
    config = yaml.safe_load(artifacts[1].read_text())
    competition = config["competition"]
    _slug(competition, "competition")
    submission = config.get("submission_file", "submission.csv")
    if (
        not isinstance(submission, str)
        or Path(submission).name != submission
        or submission in ("", ".", "..")
        or "\\" in submission
    ):
        raise ValueError("submission_file must be a filename")
    sources = []
    for root, dirs, files in os.walk(package, followlinks=False):
        root = Path(root)
        for name in dirs + files:
            if (root / name).is_symlink():
                raise ValueError(f"Symlink in source package: {root / name}")
        dirs[:] = [name for name in dirs if not name.startswith(".") and name != "__pycache__"]
        sources.extend(
            root / name for name in files if name.endswith(".py") and not name.startswith(".")
        )
    run_manifest = json.loads(artifacts[2].read_text())
    source_hashes = {
        source.relative_to(package).as_posix(): hashlib.sha256(source.read_bytes()).hexdigest()
        for source in sorted(sources)
    }
    source_digest = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    if run_manifest.get("source_sha256") != source_digest:
        raise ValueError("Run source snapshot does not match its manifest")
    requirements = project / "requirements-kaggle.txt"
    if requirements.exists() or requirements.is_symlink():
        _file(requirements)
    destination.mkdir(parents=True, exist_ok=False)
    dataset, kernel = destination / "dataset", destination / "kernel"
    dataset.mkdir()
    kernel.mkdir()
    for source in sources:
        target = dataset / "source" / "competition" / source.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for source in artifacts:
        shutil.copyfile(source, dataset / source.name)
    if requirements.exists():
        shutil.copyfile(requirements, dataset / "requirements.txt")
    dataset_metadata = {
        "title": ("Model " + input_slug)[:50],
        "id": f"{owner}/{input_slug}",
        "description": (
            "Code and model artifacts remain subject to their original and competition terms."
        ),
        "licenses": [{"name": "other"}],
    }
    kernel_metadata = {
        "id": f"{owner}/{kernel_slug}",
        "title": kernel_slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [f"{owner}/{input_slug}"],
        "competition_sources": [competition],
        "kernel_sources": [],
    }
    (dataset / "dataset-metadata.json").write_text(json.dumps(dataset_metadata, indent=2) + "\n")
    (kernel / "kernel-metadata.json").write_text(json.dumps(kernel_metadata, indent=2) + "\n")
    script = f"""#!/usr/bin/env python3
from pathlib import Path
import sys

input_root = Path("/kaggle/input")
artifact = input_root / {input_slug!r}
if not (artifact / "model.joblib").is_file():
    matches = [
        p.parent for p in input_root.rglob("model.joblib")
        if {input_slug!r} in p.parts and (p.parent / "source" / "competition").is_dir()
    ]
    if len(matches) != 1:
        raise RuntimeError("Could not uniquely locate the bundled model")
    artifact = matches[0]
sys.path.insert(0, str(artifact / "source"))
from competition.pipeline import predict_run

data_dir = input_root / "competitions" / {competition!r}
if not data_dir.is_dir() and (input_root / {competition!r}).is_dir():
    data_dir = input_root / {competition!r}
predict_run(
    run_dir=artifact, data_dir=data_dir,
    output=Path("/kaggle/working") / {submission!r},
)
"""
    (kernel / "run.py").write_text(script)
    (kernel / "run.py").chmod(0o755)
    hashes = {
        p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(destination.rglob("*"))
        if p.is_file()
    }
    (destination / "manifest.json").write_text(
        json.dumps({"files": hashes, "run_manifest": run_manifest}, indent=2) + "\n"
    )
    return destination
