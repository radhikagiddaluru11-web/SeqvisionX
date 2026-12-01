"""Experimental metrics, model metadata, and health routes."""

from __future__ import annotations

import os
import time
from typing import Any

import psutil
from fastapi import APIRouter

from api.services.model_registry import registry


router = APIRouter(tags=["Evaluation & System"])
START_TIME = time.time()


@router.get("/health")
def health() -> dict[str, Any]:
    registry.load_all()
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    return {
        "status": "ok",
        "models_loaded": sorted(list(registry.sklearn_models.keys()) + list(registry.torch_models.keys())),
        "num_features": len(registry.feature_cols),
        "process_rss_mb": rss_mb,
        "uptime_seconds": round(time.time() - START_TIME, 1),
    }


@router.get("/model-metrics")
def model_metrics() -> dict[str, Any]:
    registry.load_all()
    return {
        "data_mode": "actual_experimental_results",
        "evaluation_split": "test_clean (320,000 customer-disjoint prefixes; 10.51% positive rate)",
        "models": registry.metrics_cache["final_comparison"]["models"],
        "statistical_significance": registry.metrics_cache["statistical_significance"],
        "ablation_and_robustness": registry.metrics_cache["ablation_and_robustness"],
        "cross_dataset": registry.metrics_cache["cross_dataset"],
        "explainability": {
            "consistency_metrics": registry.metrics_cache["explainability"]["consistency_metrics"],
            "global_shap_lightgbm_top20": registry.metrics_cache["explainability"]["global_shap_lightgbm_top20"],
            "global_shap_seqdt_top20": registry.metrics_cache["explainability"]["global_shap_seqdt_top20"],
            "permutation_importance_lightgbm_top15": registry.metrics_cache["explainability"]["permutation_importance_lightgbm_top15"],
            "easp_gate_by_completion": registry.metrics_cache["explainability"]["easp_gate_by_completion"],
        },
    }


@router.get("/model-information")
def model_information() -> dict[str, Any]:
    registry.load_all()
    return {
        "platform": "SeqVisionX",
        "research_objective": "Explainable Early Purchase Prediction Using Customer Behavioural Sequences",
        "recommended_models": {
            "primary_early_hybrid": {
                "name": "easp_net",
                "display_name": "EASP-Net (Explainable Adaptive Sequence Prediction Network)",
                "role": "Best at 20% early completion (PR-AUC 0.1764) and highest overall F1 (0.3296) & ROC-AUC (0.7131).",
                "threshold": registry.thresholds.get("easp_net"),
            },
            "primary_tabular_ranking": {
                "name": "lightgbm",
                "display_name": "LightGBM",
                "role": "Best overall PR-AUC (0.2688) and 60–80% ranking with exact polynomial-time TreeSHAP.",
                "threshold": registry.thresholds.get("lightgbm"),
            },
            "interpretable_single_tree": {
                "name": "seqdt",
                "display_name": "SeqDT (Decision Tree for Sequences)",
                "role": "Single human-readable decision-path tree with microsecond CPU inference (0.368 ms/1k).",
                "threshold": registry.thresholds.get("seqdt"),
            },
        },
        "feature_count": len(registry.feature_cols),
        "feature_names": registry.feature_cols,
        "vocab_sizes": registry.vocab_sizes,
        "thresholds": registry.thresholds,
    }
