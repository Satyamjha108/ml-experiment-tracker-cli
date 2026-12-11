from pathlib import Path

from typer.testing import CliRunner

from ml_tracker.cli import app
from ml_tracker.pipeline import build_synthetic_dataset, run_experiments
from ml_tracker.report import generate_report

runner = CliRunner()


def test_run_experiments_and_generate_report(tmp_path: Path) -> None:
    df = build_synthetic_dataset(n_samples=180)
    results = run_experiments(df, target_col="target", cv_folds=3)
    assert len(results) == 3
    assert results[0].test_roc_auc >= results[-1].test_roc_auc

    report_path = generate_report(results, out_dir=tmp_path)
    assert report_path.exists()
    assert (tmp_path / "roc_curves.png").exists()
    assert (tmp_path / "pr_curves.png").exists()


def test_cli_compare_command(tmp_path: Path) -> None:
    res = runner.invoke(app, ["--out-dir", str(tmp_path), "--cv-folds", "2"])
    assert res.exit_code == 0
    assert (tmp_path / "report.md").exists()
