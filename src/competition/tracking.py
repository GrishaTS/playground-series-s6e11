import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import yaml


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash(package_dir: Path) -> str:
    paths = sorted(package_dir.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Source snapshots cannot contain symlinks")
    files = [
        path
        for path in paths
        if path.suffix == ".py"
        and not any(
            part.startswith(".") or part == "__pycache__"
            for part in path.relative_to(package_dir).parts
        )
    ]
    entries = {path.relative_to(package_dir).as_posix(): file_hash(path) for path in files}
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def git_state(project: Path) -> dict:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, check=False
    )
    if result.returncode:
        return {"git_commit": None, "git_dirty": True}
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=project, capture_output=True, text=True, check=True
    )
    return {"git_commit": result.stdout.strip(), "git_dirty": bool(status.stdout.strip())}


class Run:
    def __init__(self, config: dict, output_dir: Path, project: Path):
        now = datetime.now(UTC)
        self.path = output_dir / f"{now:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        self.path.mkdir(parents=True)
        source = Path(__file__).parent
        snapshot = self.path / "source" / "competition"
        source_hash(source)
        for path in source.rglob("*.py"):
            relative = path.relative_to(source)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            destination = snapshot / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        self.manifest = {
            "run_id": self.path.name,
            "experiment": f"kaggle/{config['competition']}",
            "name": config["name"],
            "hypothesis": config.get("hypothesis", ""),
            "created_at": now.isoformat(),
            "status": "RUNNING",
            "source_sha256": source_hash(snapshot),
            **git_state(project),
        }
        (self.path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        for name in ("pyproject.toml", "uv.lock"):
            if (project / name).is_file():
                shutil.copyfile(project / name, self.path / name)
        packages = ("numpy", "pandas", "scikit-learn", "joblib", "pyyaml", "pyarrow")
        write_json(
            self.path / "environment.json",
            {
                "python": platform.python_version(),
                "system": platform.system(),
                "packages": {name: importlib.metadata.version(name) for name in packages},
            },
        )
        self.metrics: dict[str, float] = {}
        self.save()

    def save(self) -> None:
        write_json(self.path / "manifest.json", self.manifest)
        write_json(self.path / "metrics.json", self.metrics)

    def metric(self, name: str, value: float) -> None:
        self.metrics[name] = float(value)
        self.save()

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        self.manifest["status"] = "FAILED" if error_type else "FINISHED"
        self.manifest["finished_at"] = datetime.now(UTC).isoformat()
        if error_type:
            self.manifest["error_type"] = error_type.__name__
        self.save()
