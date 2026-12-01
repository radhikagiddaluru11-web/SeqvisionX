"""Imbalance-aware classification metrics and validation threshold calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select decision threshold maximizing F1 strictly on validation predictions."""
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    if len(thresh) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresh[best_idx])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute full suite of imbalanced classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.0

    return {
        "n_samples": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "positive_rate": round(float(y_true.mean()), 6),
        "threshold": round(float(threshold), 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "brier_score": round(float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0))), 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_by_completion_ratio(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ratios: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Evaluate metrics separately at 20%, 40%, 60%, and 80% sequence completion."""
    out: dict[str, dict[str, Any]] = {}
    for r in sorted(np.unique(ratios).tolist()):
        mask = ratios == r
        out[f"{int(round(r * 100))}%"] = compute_classification_metrics(
            y_true[mask], y_prob[mask], threshold
        )
    return out
