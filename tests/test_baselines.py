"""Tests for Phase 6 baseline training, checkpoints, and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_classification_metrics, find_optimal_f1_threshold


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_metrics_and_threshold_calibration() -> None:
    y = np.array([0, 0, 0, 1, 1, 0, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.85, 0.75, 0.4, 0.05, 0.9])
    th = find_optimal_f1_threshold(y, p)
    m = compute_classification_metrics(y, p, th)
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["f1"] == 1.0


def test_baseline_results_and_checkpoints_exist() -> None:
    res_json = PROJECT_ROOT / "results" / "baseline_results.json"
    res_csv = PROJECT_ROOT / "results" / "baseline_results.csv"
    assert res_json.exists(), "Run Phase 6 train_baselines first."
    assert res_csv.exists()
    data = json.loads(res_json.read_text(encoding="utf-8"))
    expected = {"logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm"}
    assert set(data["models"].keys()) == expected
    for mname in expected:
        assert (PROJECT_ROOT / "checkpoints" / "baselines" / f"{mname}.joblib").exists()
        m = data["models"][mname]["test_clean_metrics"]
        assert 0.0 < m["pr_auc"] < 1.0
        assert 0.5 < m["roc_auc"] < 1.0
        assert set(data["models"][mname]["test_clean_by_completion"].keys()) == {"20%", "40%", "60%", "80%"}
