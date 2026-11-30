import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Competition experiments and offline artifacts")
    commands = parser.add_subparsers(dest="command", required=True)
    data_default = Path(os.environ.get("COMP_DATA_DIR", "data"))
    output_default = Path(os.environ.get("COMP_OUTPUT_DIR", "outputs"))
    demo = commands.add_parser(
        "demo", help="create synthetic example data without overwriting files"
    )
    demo.add_argument("--data", type=Path, default=data_default)
    train = commands.add_parser("train", help="cross-validate, refit and write a submission")
    train.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    train.add_argument("--data", type=Path, default=data_default)
    train.add_argument("--output", type=Path, default=output_default)
    predict = commands.add_parser("predict", help="predict using a trusted local run")
    predict.add_argument("run", type=Path)
    predict.add_argument("--data", type=Path, default=data_default)
    predict.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("report", help="export run metrics without raw data")
    report.add_argument("--output", type=Path, default=output_default)
    report.add_argument("--out", type=Path, default=Path("results/experiments.csv"))
    score = commands.add_parser("score", help="record an observed leaderboard score or conclusion")
    score.add_argument("run", type=Path)
    score.add_argument("--public", type=float)
    score.add_argument("--private", type=float)
    score.add_argument("--note", default="")
    sync = commands.add_parser("sync", help="explicitly upload run metadata to MLflow")
    sync.add_argument("run", type=Path)
    sync.add_argument(
        "--confirm-access",
        action="store_true",
        required=True,
        help="confirm the tracking server's readers are allowed to see this experiment",
    )
    bundle = commands.add_parser("bundle", help="prepare private Kaggle inputs without uploading")
    bundle.add_argument("run", type=Path)
    bundle.add_argument("--out", type=Path, required=True)
    bundle.add_argument("--owner", required=True)
    bundle.add_argument("--kernel-slug", required=True)
    bundle.add_argument("--input-slug", required=True)
    new = commands.add_parser("new", help="copy this template into a fresh local Git repository")
    new.add_argument("destination", type=Path)
    new.add_argument("--competition", required=True)
    args = parser.parse_args()
    if args.command == "demo":
        from competition.demo import create_demo

        create_demo(args.data)
        print(f"Synthetic data: {args.data}")
    elif args.command == "train":
        from competition.pipeline import train_run

        print(train_run(args.config, args.data, args.output, Path.cwd()))
    elif args.command == "predict":
        script = (
            "import sys; from pathlib import Path; "
            "from competition.pipeline import predict_run; "
            "predict_run(run_dir=Path(sys.argv[1]), "
            "data_dir=Path(sys.argv[2]), output=Path(sys.argv[3]))"
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(args.run.resolve()),
                str(args.data.resolve()),
                str(args.out.resolve()),
            ],
            env={**os.environ, "PYTHONPATH": str(args.run.resolve() / "source")},
            check=True,
        )
        print(args.out)
    elif args.command == "report":
        from competition.reporting import export_report

        export_report(args.output, args.out)
        print(args.out)
    elif args.command == "score":
        from competition.reporting import record_score

        record_score(args.run, args.public, args.private, args.note)
    elif args.command == "sync":
        from competition.sync import sync_run

        print(sync_run(args.run))
    elif args.command == "bundle":
        from competition.packaging import build_bundle

        print(
            build_bundle(
                Path.cwd(), args.run, args.out, args.owner, args.kernel_slug, args.input_slug
            )
        )
    elif args.command == "new":
        from competition.scaffold import new_project

        new_project(Path.cwd(), args.destination, args.competition)
        print(args.destination)
