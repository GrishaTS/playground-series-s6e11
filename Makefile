.PHONY: sync hooks lint format test check demo train report secrets

sync:
	uv sync --locked

hooks:
	uv run --locked pre-commit install

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

test:
	uv run --locked pytest

check: lint test

demo:
	uv run --locked comp demo

train:
	uv run --locked comp train --config configs/baseline.yaml

report:
	uv run --locked comp report --out results/experiments.csv

secrets:
	@if git rev-parse --verify HEAD >/dev/null 2>&1; then gitleaks git --redact --no-banner .; fi
	@git ls-files --cached --others --exclude-standard -z | xargs -0 -n 1 gitleaks dir --redact --no-banner
