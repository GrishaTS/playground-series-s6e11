import shutil
import subprocess
from pathlib import Path

import yaml


def new_project(template: Path, destination: Path, competition: str) -> None:
    from competition.packaging import _slug

    _slug(competition, "competition")
    if destination.exists():
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(template.resolve()):
        raise ValueError("Create competition projects outside the template directory")
    files = [
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "LICENSE",
        "Makefile",
        ".python-version",
        ".gitignore",
        ".env.example",
        ".pre-commit-config.yaml",
    ]
    directories = ["src", "tests", "configs", ".github"]
    for name in files + directories:
        if not (template / name).exists():
            raise FileNotFoundError(f"Missing template file: {name}")
    destination.mkdir(parents=True)
    for name in files:
        shutil.copyfile(template / name, destination / name)
    for name in directories:
        shutil.copytree(
            template / name,
            destination / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".DS_Store"),
        )
    config_path = destination / "configs" / "baseline.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["competition"] = competition
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run(["git", "init", "-q", "-b", "main", str(destination)], check=True)
