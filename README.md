# Kaggle competition template

Run experiments locally or on Kaggle, keep their configurations and predictions, and
compare results in MLflow. Training works without a tracking server or network connection.
The included CPU example uses synthetic classification data. Its scores are not competition results.

## Run the example

Install [uv](https://docs.astral.sh/uv/), then run from this directory:

```sh
uv sync --locked
make demo
make train
make report
make check
```

`make train` prints the new run directory. Each run contains its resolved config, dependency
lockfile, environment versions, source snapshot, data and split hashes, per-fold metrics,
OOF predictions, fitted model, and submission. OOF predictions are produced only for rows
held out during training. Time splits leave the initial training window without OOF predictions;
`oof_coverage` records the fraction scored.

Copy the printed run path into `RUN` to predict again without retraining:

```sh
RUN=outputs/your-run-directory
uv run --locked comp predict "$RUN" --out outputs/repeated-submission.csv
```

The last two commands use a run-specific path; replace it with a real run directory.
Prediction uses the run's saved Python source, even if the working code changes afterward.
Existing prediction files are never overwritten. Only load `model.joblib` from runs you trust:
joblib artifacts can execute Python when loaded.

## Start a competition

```sh
uv run --locked comp new ../credit-card-fraud --competition playground-series-s6e11
```

This copies the template into a new directory and initializes an empty Git repository.
It does not copy data, runs, credentials, or Git history. No commits or uploads are made.
The copied config still describes the synthetic example; change it before training real data.

Download competition files after accepting its rules. Set `COMP_DATA_DIR` to their directory
and `COMP_OUTPUT_DIR` to a private artifact directory, preferably outside a synced source tree.
The CLI also accepts `--data` and `--output`. `.env.example` lists the environment variables;
`.env` is not loaded automatically.

Edit `configs/baseline.yaml`: set the ID, target, feature columns, file names, split, and metric.
The baseline supports numeric and categorical features with imputation, encoding, scaling,
and logistic regression. Preprocessing is fitted inside each training fold. For text, images,
or signals, replace `model.py` and the data loader rather than adding parallel training notebooks.

Split options are `stratified`, `group` (set `group_column`), and `time` (set `time_column`
and optionally `gap`). Time data must be sorted and cannot split an identical timestamp
between train and validation. Keep folds fixed while comparing ideas. The default submission
contains the probability of the second sorted target class; use `prediction: label` for labels.
Multiple probability columns must match the string representations of the target classes.

Training never submits to Kaggle. Record actual leaderboard scores and conclusions afterward:

```sh
uv run --locked comp score "$RUN" --note "Review the fold errors before changing the model."
uv run --locked comp report --out results/experiments.csv
```

`comp score` accepts `--public` and `--private`. Enter scores observed on Kaggle, not estimates.
Keep smoke runs separate from full validation runs. New runs get new directories; failed runs
retain their status and partial metrics. A source snapshot preserves uncommitted Python changes,
but final candidates should also reference a clean Git commit.

## Sync metadata to MLflow

Use the existing tracking server. A separate experiment name is not an access-control boundary:
check that its readers are allowed to see competition configurations and results before syncing.
Put the server address and credentials in environment variables, never in YAML or notebook outputs.

```sh
uv sync --locked --extra tracking
uv run --locked --extra tracking comp sync "$RUN" --confirm-access
```

MLflow connection commands are not tested against a remote server. The optional client is pinned
to 3.17.2 to match the existing setup; confirm the server version before changing it.
`comp sync` uploads the config, manifest, metrics, and environment metadata. It does not upload
source code, row IDs, raw data, OOF predictions, or model weights. A local sync receipt binds
the run to its destination and prevents duplicate runs and repeated uploads during normal retries.
Interrupted requests can still produce duplicate metric history entries; training is unaffected.
After adding a leaderboard score or conclusion, run the same sync command again.

## Prepare an offline Kaggle run

```sh
uv run --locked comp bundle "$RUN" --out bundles/candidate \
  --owner YOUR_KAGGLE_USERNAME --kernel-slug baseline-inference --input-slug baseline-model
```

Replace the username and competition settings before packaging. The bundle contains a private
CPU kernel and input-dataset metadata, the run's source snapshot, model, and config. It excludes
credentials, raw data, unrelated project files, and Git history. Packaging refuses symlinks,
modified source snapshots, and existing destination directories. The dataset license is `other`:
check the competition and upstream terms before any upload or redistribution.

The kernel imports the bundled code and calls the same inference function used locally.
Internet access is disabled; there is no MLflow connection or package download at inference time.
The Kaggle image must already provide compatible dependencies. The bundle does not include a
Linux wheelhouse. An optional `requirements-kaggle.txt` is copied as a dependency reference,
not installed. Test the exact candidate on Kaggle before the deadline.

For competitions with custom inference APIs, adapt the kernel entry point to the organizer's API.
The generated kernel is for file-based inference, not every competition format.
Actual Kaggle execution, uploading, and scoring require a separate explicit action and have not
been tested on the platform. The official CLI supports these operations:
[Kaggle kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## Keep the public repository small

Commit code, configs, `uv.lock`, selected aggregate reports, and reviewed figures.
Keep data, artifacts, credentials, local instructions, and working notes out of Git.
Do not put competition data or private identifiers in public notebook outputs.
Preserve licenses and links for reused code, models, and datasets. During a competition,
follow its rules on private code sharing and public code announcements.

```sh
make hooks
make secrets
```

Hooks require `gitleaks` on PATH and check formatting and staged secrets. `make secrets` checks
both history and working files. Before publication, also review history, notebook metadata,
outputs, and file sizes; verify the commands from a fresh copy without your private MLflow server.
The CI workflow runs lint and tests on synthetic data without secrets or remote services.
It includes the `tracking` extra for the local MLflow integration test; the default test run skips it.

Keep the final README focused on the task, official or archival status, validation, resource
requirements, measured improvements, failed ideas, and reproduction commands. Public results
must remain readable without access to the private tracking server.
