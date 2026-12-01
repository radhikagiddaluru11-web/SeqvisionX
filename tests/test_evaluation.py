"""Unit and integration tests for Phase 9 statistical evaluation, ablations, and cross-dataset adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.cross_dataset import harmonize_synerise_tables
from src.evaluation.early_prediction import paired_significance_test, stratified_bootstrap_ci


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_and_mcnemar_logic() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=500)
    p_good = np.clip(y * 0.7 + rng.uniform(0, 0.3, size=500), 0.0, 1.0)
    p_weak = np.clip(y * 0.3 + rng.uniform(0, 0.6, size=500), 0.0, 1.0)
    ci = stratified_bootstrap_ci(y, p_good, n_boot=50, seed=42)
    assert ci["pr_auc_ci95"][0] <= ci["pr_auc_mean"] <= ci["pr_auc_ci95"][1]
    sig = paired_significance_test(y, p_good, (p_good >= 0.5).astype(int), p_weak, (p_weak >= 0.5).astype(int), n_boot=50)
    assert sig["delta_pr_auc_mean"] > 0.0


def test_synerise_canonical_schema_adapter(tmp_path: Path) -> None:
    pd.DataFrame({"client_id": [1, 1], "timestamp": ["2025-01-01 10:00:00", "2025-01-01 10:02:00"], "url": [501, 502]}).to_parquet(tmp_path / "page_visit.parquet", index=False)
    pd.DataFrame({"client_id": [1], "timestamp": ["2025-01-01 10:03:00"], "sku": [99]}).to_parquet(tmp_path / "add_to_cart.parquet", index=False)
    pd.DataFrame({"client_id": [1], "timestamp": ["2025-01-01 10:05:00"], "sku": [99]}).to_parquet(tmp_path / "product_buy.parquet", index=False)
    pd.DataFrame({"sku": [99], "category": [7], "price": [3]}).to_parquet(tmp_path / "product_properties.parquet", index=False)

    canon = harmonize_synerise_tables(tmp_path)
    assert len(canon) == 4
    assert list(canon["event_type"]) == ["view", "view", "cart", "purchase"]
    assert int(canon.loc[canon["event_type"] == "purchase", "category"].iloc[0]) == 7


def test_real_phase9_outputs_exist() -> None:
    res_dir = PROJECT_ROOT / "results"
    for fname in ("final_model_comparison.csv", "statistical_significance.json", "ablation_and_robustness.json", "cross_dataset_evaluation.json", "evaluation_report.md"):
        assert (res_dir / fname).exists(), f"Missing {fname}"
    for vname in ("pr_curves.png", "roc_curves.png", "early_prediction_curves.png", "confusion_matrices_top4.png"):
        assert (PROJECT_ROOT / "visualizations" / vname).exists(), f"Missing {vname}"
