"""Markdown report and Matplotlib chart generator."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml_tracker.pipeline import ModelResult


def generate_report(results: list[ModelResult], out_dir: str | Path) -> Path:
    """Write ROC/PR charts and a Markdown evaluation report to out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    roc_path = out_path / "roc_curves.png"
    pr_path = out_path / "pr_curves.png"

    fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
    for r in results:
        ax_roc.plot(r.fpr, r.tpr, label=f"{r.name} (AUC={r.test_roc_auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax_roc.set_title("ROC Curves")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=150)
    plt.close(fig_roc)

    fig_pr, ax_pr = plt.subplots(figsize=(6, 4))
    for r in results:
        ax_pr.plot(r.recall, r.precision, label=f"{r.name} (AP={r.test_pr_auc:.3f})")
    ax_pr.set_title("Precision-Recall Curves")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left")
    fig_pr.tight_layout()
    fig_pr.savefig(pr_path, dpi=150)
    plt.close(fig_pr)

    lines = [
        "# ML Experiment Evaluation Report",
        "",
        "| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Best Params |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        lines.append(
            f"| **{r.name}** | {r.cv_roc_auc:.4f} | {r.test_roc_auc:.4f} | "
            f"{r.test_pr_auc:.4f} | `{r.best_params}` |"
        )
    lines.extend(
        [
            "",
            "## Diagnostic Charts",
            "",
            "![ROC Curves](roc_curves.png)",
            "",
            "![Precision-Recall Curves](pr_curves.png)",
            "",
        ]
    )

    report_path = out_path / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
