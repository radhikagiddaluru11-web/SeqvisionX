"""Phase 9.1: Consolidate all 10 models and generate ROC, PR, early-stage, and confusion matrix plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_SPECS = [
    ("logistic_regression", "baselines", "Logistic Regression"),
    ("decision_tree", "baselines", "Decision Tree"),
    ("random_forest", "baselines", "Random Forest"),
    ("xgboost", "baselines", "XGBoost"),
    ("lightgbm", "baselines", "LightGBM"),
    ("seqdt", "proposed", "SeqDT (Proposed)"),
    ("gru", "proposed", "GRU"),
    ("lstm", "proposed", "LSTM"),
    ("transformer", "proposed", "Transformer"),
    ("easp_net", "proposed", "EASP-Net (Proposed)"),
]


def run_model_comparison() -> dict[str, Any]:
    res_dir = PROJECT_ROOT / "results"
    viz_dir = PROJECT_ROOT / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    base_csv = pd.read_csv(res_dir / "baseline_results.csv")
    prop_csv = pd.read_csv(res_dir / "proposed_results.csv")
    combined_df = pd.concat([base_csv, prop_csv], ignore_index=True)
    combined_df.to_csv(res_dir / "final_model_comparison.csv", index=False)

    base_json = json.loads((res_dir / "baseline_results.json").read_text(encoding="utf-8"))
    prop_json = json.loads((res_dir / "proposed_results.json").read_text(encoding="utf-8"))

    all_models_meta: dict[str, Any] = {}
    all_models_meta.update(base_json["models"])
    all_models_meta.update(prop_json["models"])

    # Load test_clean predictions for ROC, PR, and confusion matrix plots
    preds_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mkey, folder, _ in MODEL_SPECS:
        p = res_dir / "predictions" / folder / f"{mkey}_test_clean.parquet"
        dfp = pd.read_parquet(p, columns=["target", "prob", "pred", "completion_ratio", "prefix_len"])
        preds_cache[mkey] = (
            dfp["target"].to_numpy(dtype=int),
            dfp["prob"].to_numpy(dtype=float),
            dfp["pred"].to_numpy(dtype=int),
        )

    # 1. Precision-Recall Curves (key models)
    focus_models = [
        ("lightgbm", "LightGBM", "#38bdf8"),
        ("xgboost", "XGBoost", "#818cf8"),
        ("gru", "GRU", "#a855f7"),
        ("transformer", "Transformer", "#f59e0b"),
        ("easp_net", "EASP-Net (Proposed)", "#10b981"),
        ("seqdt", "SeqDT (Proposed)", "#ec4899"),
        ("decision_tree", "Decision Tree", "#64748b"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 5.5), dpi=150)
    for mkey, label, color in focus_models:
        y_t, y_p, _ = preds_cache[mkey]
        prec, rec, _ = precision_recall_curve(y_t, y_p)
        ap = average_precision_score(y_t, y_p)
        ax.plot(rec, prec, label=f"{label} (PR-AUC={ap:.4f})", color=color, linewidth=1.8)
    ax.axhline(float(preds_cache["lightgbm"][0].mean()), color="#94a3b8", linestyle="--", linewidth=1.0, label="Random Baseline (0.1051)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves on Customer-Disjoint Test Set (`test_clean`)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(viz_dir / "pr_curves.png")
    plt.close(fig)

    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(8.0, 5.5), dpi=150)
    for mkey, label, color in focus_models:
        y_t, y_p, _ = preds_cache[mkey]
        fpr, tpr, _ = roc_curve(y_t, y_p)
        auc = roc_auc_score(y_t, y_p)
        ax.plot(fpr, tpr, label=f"{label} (ROC-AUC={auc:.4f})", color=color, linewidth=1.8)
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Customer-Disjoint Test Set (`test_clean`)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(viz_dir / "roc_curves.png")
    plt.close(fig)

    # 3. Early Prediction Curves across 20%, 40%, 60%, 80%
    stages = ["20%", "40%", "60%", "80%"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=150)
    for mkey, label, color in focus_models:
        by_c = all_models_meta[mkey]["test_clean_by_completion"]
        ax1.plot(stages, [by_c[s]["pr_auc"] for s in stages], marker="o", label=label, color=color, linewidth=1.8)
        ax2.plot(stages, [by_c[s]["f1"] for s in stages], marker="s", label=label, color=color, linewidth=1.8)
    ax1.set_title("PR-AUC Across Sequence Completion Stages")
    ax1.set_xlabel("Observed Prefix Ratio")
    ax1.set_ylabel("PR-AUC")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)
    ax2.set_title("F1-Score Across Sequence Completion Stages")
    ax2.set_xlabel("Observed Prefix Ratio")
    ax2.set_ylabel("F1-Score")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(viz_dir / "early_prediction_curves.png")
    plt.close(fig)

    # 4. Confusion Matrices for Top 4 Diverse Models
    cm_models = [
        ("lightgbm", "LightGBM"),
        ("easp_net", "EASP-Net (Proposed)"),
        ("gru", "GRU"),
        ("seqdt", "SeqDT (Proposed)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.0), dpi=150)
    for ax, (mkey, title) in zip(axes.ravel(), cm_models):
        y_t, _, y_hat = preds_cache[mkey]
        cm = confusion_matrix(y_t, y_hat, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(viz_dir / "confusion_matrices_top4.png")
    plt.close(fig)

    summary = {"models": all_models_meta}
    (res_dir / "final_model_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_model_comparison()
