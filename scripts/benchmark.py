"""Reproducible benchmark runner for ML Experiment Tracker CLI."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_tracker.pipeline import build_synthetic_dataset, run_experiments


def main() -> None:
    df = build_synthetic_dataset(n_samples=400, random_state=42)
    tracemalloc.start()
    t0 = time.perf_counter()
    results = run_experiments(df, target_col="target", cv_folds=3, random_state=42)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    payload = {
        "dataset_rows": len(df),
        "total_latency_ms": elapsed_ms,
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3),
        "models": [
            {
                "name": r.name,
                "cv_roc_auc": r.cv_roc_auc,
                "test_roc_auc": r.test_roc_auc,
                "test_pr_auc": r.test_pr_auc,
                "best_params": r.best_params,
            }
            for r in results
        ],
    }

    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
