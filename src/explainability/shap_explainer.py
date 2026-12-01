"""Phase 8.1: TreeSHAP, Permutation Feature Importance, and Structured Local/Global Explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from sklearn.metrics import average_precision_score


EXPLANATION_LIMITATION_NOTE = (
    "Feature attributions reflect statistical association learned from historical REES46 clickstreams, "
    "not direct causal proof; unobserved external factors (discounts, stock, offline intent) may also drive purchases."
)


def classify_purchase_tier(prob: float, threshold: float) -> tuple[str, str]:
    """Map calibrated probability & model threshold to human-readable category & confidence."""
    if prob >= max(0.70, threshold + 0.15):
        cat = "High Purchase Likelihood"
    elif prob >= threshold:
        cat = "Moderate-High Purchase Likelihood"
    elif prob >= threshold * 0.65:
        cat = "Uncertain / Moderate Likelihood"
    else:
        cat = "Low Purchase Likelihood"

    margin = abs(prob - threshold)
    if margin >= 0.25:
        conf = "High"
    elif margin >= 0.10:
        conf = "Moderate"
    else:
        conf = "Low (Near Decision Boundary)"
    return cat, conf


def compute_tree_shap_values(model: Any, X: np.ndarray) -> np.ndarray:
    """Compute exact polynomial-time TreeSHAP values for positive class (class 1)."""
    # Handle SeqDT wrapper cleanly by extracting underlying sklearn DecisionTreeClassifier
    raw_model = model.tree if hasattr(model, "tree") else model
    explainer = shap.TreeExplainer(raw_model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        arr = np.asarray(sv[1], dtype=np.float64)
    else:
        arr = np.asarray(sv, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] == 2:
            arr = arr[:, :, 1]
    return arr


def format_local_shap_explanation(
    prob: float,
    threshold: float,
    x_row: np.ndarray,
    shap_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 6,
) -> dict[str, Any]:
    """Produce a structured local explanation from actual TreeSHAP contributions."""
    cat, conf = classify_purchase_tier(prob, threshold)
    pairs = [
        {
            "feature": feature_names[i],
            "value": round(float(x_row[i]), 4),
            "shap_value": round(float(shap_row[i]), 5),
        }
        for i in range(len(feature_names))
    ]
    pos = sorted([p for p in pairs if p["shap_value"] > 0], key=lambda d: d["shap_value"], reverse=True)[:top_k]
    neg = sorted([p for p in pairs if p["shap_value"] < 0], key=lambda d: d["shap_value"])[:top_k]
    top_all = sorted(pairs, key=lambda d: abs(d["shap_value"]), reverse=True)[:top_k]

    return {
        "predicted_probability": round(float(prob), 5),
        "decision_threshold": round(float(threshold), 5),
        "prediction_category": cat,
        "prediction_confidence": conf,
        "top_influential_features": top_all,
        "positive_contributions": pos,
        "negative_contributions": neg,
        "limitations": EXPLANATION_LIMITATION_NOTE,
    }


def compute_permutation_importance_pr_auc(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Model-agnostic permutation importance measured directly via PR-AUC drop."""
    rng = np.random.default_rng(seed)
    base_prob = model.predict_proba(X)[:, 1]
    base_pr = float(average_precision_score(y, base_prob))
    X_work = X.copy()
    results = []
    for j, fname in enumerate(feature_names):
        drops = []
        orig_col = X_work[:, j].copy()
        for _ in range(n_repeats):
            X_work[:, j] = rng.permutation(orig_col)
            p = model.predict_proba(X_work)[:, 1]
            drops.append(base_pr - float(average_precision_score(y, p)))
        X_work[:, j] = orig_col
        results.append({
            "feature": fname,
            "mean_pr_auc_drop": round(float(np.mean(drops)), 6),
            "std_pr_auc_drop": round(float(np.std(drops)), 6),
        })
    results.sort(key=lambda d: d["mean_pr_auc_drop"], reverse=True)
    return results
