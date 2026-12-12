# ML Experiment Tracker CLI

An end-to-end **Classical ML & Data Engineering** CLI tool built with **Python 3.11+**, **Scikit-Learn**, **Pandas**, **Typer**, and **Matplotlib** for automated tabular preprocessing, cross-validation, hyperparameter tuning, and Markdown report generation.

---

## Key Features

- **Automated Feature Engineering:** `ColumnTransformer` handles median/most-frequent imputation, standard scaling, and one-hot encoding (`ml_tracker/pipeline.py`).
- **Baseline Comparison & Tuning:** Runs `GridSearchCV` + `StratifiedKFold` across `LogisticRegression`, `RandomForest`, and `GradientBoosting`.
- **Auto-Generated Reports & Charts:** Outputs `report.md` with CV ROC-AUC, Test ROC-AUC, Test PR-AUC, plus `roc_curves.png` and `pr_curves.png` (`ml_tracker/report.py`).

---

## Project Structure

```text
├── .github/workflows/
│   └── ci.yml             # ruff + pytest CI
├── ml_tracker/
│   ├── __init__.py
│   ├── cli.py             # Typer CLI entrypoint
│   ├── pipeline.py        # Preprocessing, CV & GridSearchCV pipeline
│   └── report.py          # Markdown & Matplotlib chart generator
├── tests/
│   └── test_pipeline.py   # Pipeline, report & CLI tests
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run on built-in synthetic dataset (or pass --csv data.csv)
python -m ml_tracker.cli --out-dir reports

# Run tests & linter
ruff check .
pytest -v
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.

---

## Visual Architecture & Reproducible Benchmarks


## Architecture Flow

```mermaid
flowchart LR
    A[Tabular CSV / Synthetic] --> B[ColumnTransformer Preprocess]
    B --> C[StratifiedKFold + GridSearchCV]
    C --> D[LR · RandomForest · GradientBoosting]
    D --> E[ROC-PR Curves + Markdown Report]
```

![Architecture Diagram](assets/architecture.svg)

![Benchmark Output](assets/demo_output.svg)

```bash
python scripts/benchmark.py   # regenerates benchmarks/results.json
```
