import csv
import json
import math
from pathlib import Path

from competition.tracking import write_json


def record_score(run_dir: Path, public: float | None, private: float | None, note: str) -> None:
    path = run_dir / "metrics.json"
    metrics = json.loads(path.read_text())
    for name, value in (("public_lb", public), ("private_lb", private)):
        if value is not None:
            if not math.isfinite(value):
                raise ValueError("Leaderboard score must be finite")
            metrics[name] = value
    write_json(path, metrics)
    if note:
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["conclusion"] = note
        write_json(manifest_path, manifest)


def export_report(output_dir: Path, destination: Path) -> None:
    fields = [
        "run_id",
        "name",
        "status",
        "hypothesis",
        "cv_oof",
        "cv_mean",
        "cv_std",
        "public_lb",
        "private_lb",
        "seconds",
        "git_commit",
        "git_dirty",
        "source_sha256",
        "split_sha256",
        "conclusion",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for path in sorted(output_dir.glob("*/manifest.json")):
            manifest = json.loads(path.read_text())
            metrics_path = path.parent / "metrics.json"
            metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            writer.writerow({**manifest, **metrics})
