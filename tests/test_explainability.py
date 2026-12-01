"""Unit and integration tests for Phase 8 Explainable AI outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.explainability.shap_explainer import classify_purchase_tier, format_local_shap_explanation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_local_shap_formatting() -> None:
    exp = format_local_shap_explanation(
        prob=0.72,
        threshold=0.50,
        x_row=np.array([1.0, 0.0, 5.0]),
        shap_row=np.array([0.45, -0.12, 0.08]),
        feature_names=["n_carts", "missing_cat_ratio", "n_views"],
        top_k=3,
    )
    assert exp["prediction_category"] == "High Purchase Likelihood"
    assert exp["positive_contributions"][0]["feature"] == "n_carts"
    assert exp["negative_contributions"][0]["feature"] == "missing_cat_ratio"
    assert "causal" in exp["limitations"].lower()


def test_real_explainability_outputs_exist() -> None:
    p = PROJECT_ROOT / "results" / "explainability_summary.json"
    assert p.exists(), "Run Phase 8 global_explainer first."
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["global_shap_lightgbm_top20"]) == 20
    assert len(data["local_examples"]) == 6
    assert (PROJECT_ROOT / "visualizations" / "explainability" / "global_shap_lightgbm.png").exists()
    assert (PROJECT_ROOT / "visualizations" / "explainability" / "easp_gate_by_completion.png").exists()
