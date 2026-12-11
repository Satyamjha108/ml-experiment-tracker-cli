"""Typer CLI entrypoint for comparing ML experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from ml_tracker.pipeline import build_synthetic_dataset, run_experiments
from ml_tracker.report import generate_report

app = typer.Typer(help="Automated tabular ML experiment runner & Markdown report generator.")


@app.command()
def compare(
    csv_path: Annotated[Path | None, typer.Option("--csv", help="Path to input CSV dataset.")] = None,
    target: Annotated[str, typer.Option("--target", help="Target column name.")] = "target",
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Output directory.")] = Path("reports"),
    cv_folds: Annotated[int, typer.Option("--cv-folds", min=2, max=10)] = 3,
) -> None:
    """Run baseline model comparison and generate a Markdown + chart report."""
    df = pd.read_csv(csv_path) if csv_path is not None else build_synthetic_dataset()
    results = run_experiments(df, target_col=target, cv_folds=cv_folds)
    report_path = generate_report(results, out_dir=out_dir)

    for r in results:
        typer.echo(
            f"{r.name:18s} | CV AUC={r.cv_roc_auc:.4f} | Test AUC={r.test_roc_auc:.4f} | PR-AUC={r.test_pr_auc:.4f}"
        )
    typer.echo(f"Report saved to {report_path}")


if __name__ == "__main__":
    app()
