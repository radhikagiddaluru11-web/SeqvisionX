"""End-to-end deliverable, artifact consistency, and CPU latency verification."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_all_research_artifacts_and_checkpoints_present() -> None:
    required_files = [
        "results/stage1_dataset_profile.json",
        "results/stage1_dataset_compatibility_report.md",
        "results/literature_review.md",
        "results/research_comparison.csv",
        "results/research_gap_analysis.md",
        "results/data_quality_report.json",
        "results/sequence_statistics.json",
        "results/feature_validation_stats.json",
        "results/baseline_results.json",
        "results/proposed_results.json",
        "results/explainability_summary.json",
        "results/final_model_comparison.csv",
        "results/final_model_comparison.json",
        "results/statistical_significance.json",
        "results/ablation_and_robustness.json",
        "results/cross_dataset_evaluation.json",
        "results/evaluation_report.md",
        "checkpoints/vocab/sequence_vocabs.json",
        "checkpoints/scalers/tabular_scaler.joblib",
        "checkpoints/scalers/feature_schema.json",
        "checkpoints/proposed/easp_net.pt",
        "checkpoints/proposed/seqdt.joblib",
        "checkpoints/baselines/lightgbm.joblib",
        "visualizations/pr_curves.png",
        "visualizations/roc_curves.png",
        "visualizations/early_prediction_curves.png",
        "visualizations/confusion_matrices_top4.png",
        "frontend/dist/index.html",
    ]
    missing = [rel for rel in required_files if not (PROJECT_ROOT / rel).exists()]
    assert not missing, f"Missing required deliverables: {missing}"


def test_api_cpu_inference_and_comparison_latency() -> None:
    events = [
        {
            "event_time": "2019-11-05 10:00:00 UTC",
            "event_type": "view",
            "product_id": 1004237,
            "category_id": 2053013555631,
            "category_code": "electronics.smartphone",
            "brand": "apple",
            "price": 1081.98,
        },
        {
            "event_time": "2019-11-05 10:01:20 UTC",
            "event_type": "cart",
            "product_id": 1004237,
            "category_id": 2053013555631,
            "category_code": "electronics.smartphone",
            "brand": "apple",
            "price": 1081.98,
        },
    ]
    all_models = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "lightgbm",
        "seqdt",
        "gru",
        "lstm",
        "transformer",
        "easp_net",
    ]
    with TestClient(app) as client:
        t0 = time.perf_counter()
        for m in all_models:
            rp = client.post(
                "/api/predict",
                json={"session_id": "e2e_s1", "model_name": m, "events": events},
            )
            assert rp.status_code == 200, rp.text
            d = rp.json()
            assert d["model_used"] == m
            assert 0.0 <= d["predicted_probability"] <= 1.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 5000.0, f"All-10-model inference exceeded 5s budget: {elapsed_ms:.1f}ms"

        re_ = client.post(
            "/api/explain",
            json={"session_id": "e2e_s1", "model_name": "easp_net", "events": events, "include_counterfactual": True},
        )
        assert re_.status_code == 200, re_.text
        assert len(re_.json()["event_contributions"]) == 2
