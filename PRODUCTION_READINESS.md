# Production Readiness

## Stack

- Python 3.11+ CLI (`ml_tracker/cli.py`) built with Typer
- Tabular ML evaluation via `scikit-learn`, `pandas`, `numpy`, and `matplotlib`
- CI pipeline: GitHub Actions (`.github/workflows/ci.yml`)

## Implemented

- Strict CLI argument validation (`--cv-folds` bounded to `2..10`, typed `Path` inputs)
- Dependency consistency check (`pip check`), linting (`ruff check .`), and unit tests (`pytest -v`) in CI
- Documented security policy in `SECURITY.md`

## Planned for Scale

- Input CSV schema/size validation and safe path sanitization for `--out-dir`
- Artifact integrity hashing (SHA-256) for exported Markdown reports and charts
- Dependency lockfile generation (`pip-compile` / `uv.lock`) and automated vulnerability scanning (`pip-audit`)
- Structured JSON logging option for batch pipeline orchestration
