"""Phase 9.2: Early prediction statistical significance tests (bootstrap CIs & McNemar)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% bootstrap confidence intervals for PR-AUC and ROC-AUC."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    prs, rocs = [], []
    for _ in range(n_boot):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yt = y_true[idx]
        yp = y_prob[idx]
        prs.append(float(average_precision_score(yt, yp)))
        rocs.append(float(roc_auc_score(yt, yp)))
    return {
        "pr_auc_mean": round(float(np.mean(prs)), 5),
        "pr_auc_ci95": [round(float(np.percentile(prs, 2.5)), 5), round(float(np.percentile(prs, 97.5)), 5)],
        "roc_auc_mean": round(float(np.mean(rocs)), 5),
        "roc_auc_ci95": [round(float(np.percentile(rocs, 2.5)), 5), round(float(np.percentile(rocs, 97.5)), 5)],
    }


def paired_significance_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    pred_a: np.ndarray,
    prob_b: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired McNemar exact test on classification errors + paired bootstrap on delta PR-AUC & F1."""
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    n10 = int(np.sum(corr_a & (~corr_b)))  # A right, B wrong
    n01 = int(np.sum((~corr_a) & corr_b))  # A wrong, B right
    mcnemar_p = float(binomtest(min(n10, n01), n=max(1, n10 + n01), p=0.5).pvalue)

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    d_pr, d_f1, d_roc = [], [], []
    for _ in range(n_boot):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yt = y_true[idx]
        d_pr.append(float(average_precision_score(yt, prob_a[idx]) - average_precision_score(yt, prob_b[idx])))
        d_roc.append(float(roc_auc_score(yt, prob_a[idx]) - roc_auc_score(yt, prob_b[idx])))
        d_f1.append(float(f1_score(yt, pred_a[idx], zero_division=0) - f1_score(yt, pred_b[idx], zero_division=0)))

    def _p_two_sided(arr: list[float]) -> float:
        a = np.asarray(arr)
        p_pos = float(np.mean(a <= 0.0))
        p_neg = float(np.mean(a >= 0.0))
        return round(min(1.0, 2.0 * min(p_pos, p_neg)), 5)

    return {
        "delta_pr_auc_mean": round(float(np.mean(d_pr)), 5),
        "delta_pr_auc_p": _p_two_sided(d_pr),
        "delta_roc_auc_mean": round(float(np.mean(d_roc)), 5),
        "delta_roc_auc_p": _p_two_sided(d_roc),
        "delta_f1_mean": round(float(np.mean(d_f1)), 5),
        "delta_f1_p": _p_two_sided(d_f1),
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": round(mcnemar_p, 6),
    }


def run_early_and_significance_analysis() -> dict[str, Any]:
    pred_dir = PROJECT_ROOT / "results" / "predictions"
    models_map = {
        "lightgbm": pred_dir / "baselines" / "lightgbm_test_clean.parquet",
        "xgboost": pred_dir / "baselines" / "xgboost_test_clean.parquet",
        "decision_tree": pred_dir / "baselines" / "decision_tree_test_clean.parquet",
        "gru": pred_dir / "proposed" / "gru_test_clean.parquet",
        "transformer": pred_dir / "proposed" / "transformer_test_clean.parquet",
        "seqdt": pred_dir / "proposed" / "seqdt_test_clean.parquet",
        "easp_net": pred_dir / "proposed" / "easp_net_test_clean.parquet",
    }
    loaded = {k: pd.read_parquet(v) for k, v in models_map.items()}
    y_all = loaded["lightgbm"]["target"].to_numpy(dtype=int)
    ratios = loaded["lightgbm"]["completion_ratio"].to_numpy(dtype=float)

    print("Computing stratified bootstrap 95% CIs (overall & 20% early stage)...", flush=True)
    cis: dict[str, Any] = {}
    m20 = ratios == 0.2
    for mname, dfm in loaded.items():
        yt = dfm["target"].to_numpy(dtype=int)
        yp = dfm["prob"].to_numpy(dtype=float)
        cis[mname] = {
            "overall": stratified_bootstrap_ci(yt, yp, n_boot=300, seed=42),
            "stage_20pct": stratified_bootstrap_ci(yt[m20], yp[m20], n_boot=300, seed=42),
        }

    print("Running paired significance tests...", flush=True)
    pairs = [
        ("easp_net_vs_lightgbm_overall", "easp_net", "lightgbm", None),
        ("easp_net_vs_lightgbm_20pct", "easp_net", "lightgbm", m20),
        ("easp_net_vs_gru_overall", "easp_net", "gru", None),
        ("easp_net_vs_gru_20pct", "easp_net", "gru", m20),
        ("easp_net_vs_transformer_20pct", "easp_net", "transformer", m20),
        ("seqdt_vs_decision_tree_overall", "seqdt", "decision_tree", None),
    ]
    sig_tests: dict[str, Any] = {}
    for label, ma, mb, mask in pairs:
        da, db = loaded[ma], loaded[mb]
        if mask is None:
            mask = np.ones(len(y_all), dtype=bool)
        sig_tests[label] = paired_significance_test(
            y_all[mask],
            da["prob"].to_numpy(dtype=float)[mask],
            da["pred"].to_numpy(dtype=int)[mask],
            db["prob"].to_numpy(dtype=float)[mask],
            db["pred"].to_numpy(dtype=int)[mask],
            n_boot=300,
            seed=42,
        )

    out = {"bootstrap_ci95": cis, "paired_significance": sig_tests}
    (PROJECT_ROOT / "results" / "statistical_significance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_early_and_significance_analysis()
