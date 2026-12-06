"""Phase 14 Statistical Tests: Fast DeLong ROC-AUC, Paired Bootstrap, McNemar & Holm Correction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, chi2, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.evaluation.cross_dataset.cross_domain_trainer import _load_rr_tensors
from src.optimization.common import compute_ece, evaluate_val_comprehensive, predict_model_probs


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = t
    return out


def delong_paired_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, float]:
    """Exact fast DeLong (1988 / Sun & Xu 2014) paired two-sided test comparing ROC-AUC(A) - ROC-AUC(B)."""
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(p_a, dtype=np.float64)
    pb = np.asarray(p_b, dtype=np.float64)

    pos_mask = y == 1
    neg_mask = y == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong test requires at least 2 positive and 2 negative samples.")

    # Order positives first so X = preds[:, :m], Y = preds[:, m:]
    preds = np.vstack([
        np.concatenate([pa[pos_mask], pa[neg_mask]]),
        np.concatenate([pb[pos_mask], pb[neg_mask]]),
    ])
    tx = np.vstack([_compute_midrank(preds[k, :m]) for k in range(2)])
    ty = np.vstack([_compute_midrank(preds[k, m:]) for k in range(2)])
    tz = np.vstack([_compute_midrank(preds[k]) for k in range(2)])

    aucs = (tz[:, :m].sum(axis=1) - 0.5 * m * (m + 1)) / (m * n)
    v01 = (tz[:, :m] - tx) / float(n)
    v10 = 1.0 - (tz[:, m:] - ty) / float(m)

    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / float(m) + sy / float(n)
    var_diff = max(0.0, float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]))
    diff = float(aucs[0] - aucs[1])
    se = float(np.sqrt(var_diff))
    if se <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / se
        p_val = float(2.0 * norm.sf(abs(z_stat)))

    return {
        "auc_a": round(float(aucs[0]), 6),
        "auc_b": round(float(aucs[1]), 6),
        "delta_roc_auc": round(diff, 6),
        "se_diff": round(se, 6),
        "ci95_low": round(diff - 1.959964 * se, 6),
        "ci95_high": round(diff + 1.959964 * se, 6),
        "z_stat": round(float(z_stat), 4),
        "p_value": float(p_val),
    }


def mcnemar_paired_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Continuity-corrected McNemar test on paired binary predictions at a shared threshold."""
    y = np.asarray(y_true, dtype=int)
    c_a = (np.asarray(p_a) >= threshold).astype(int) == y
    c_b = (np.asarray(p_b) >= threshold).astype(int) == y
    n10 = int((c_a & (~c_b)).sum())
    n01 = int(((~c_a) & c_b).sum())
    denom = n10 + n01
    if denom == 0:
        stat, pval = 0.0, 1.0
    else:
        stat = ((abs(n10 - n01) - 1.0) ** 2) / float(denom) if abs(n10 - n01) >= 1 else 0.0
        pval = float(chi2.sf(stat, df=1))
    return {
        "threshold": float(threshold),
        "a_correct_b_wrong_n10": n10,
        "a_wrong_b_correct_n01": n01,
        "chi2_stat": round(float(stat), 4),
        "p_value": float(pval),
    }


def adjust_holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, pv) in enumerate(indexed):
        cand = min(1.0, float(pv) * float(m - rank))
        running_max = max(running_max, cand)
        adj[orig_i] = float(running_max)
    return adj


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
    th_f1: float | None = None,
) -> dict[str, Any]:
    """Stratified paired bootstrap comparing PR-AUC, ROC-AUC, Brier, and F1 on identical samples."""
    y = np.asarray(y_true, dtype=int)
    pa = np.clip(np.asarray(p_a, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pb = np.clip(np.asarray(p_b, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    rng = np.random.default_rng(seed)

    if th_f1 is None:
        th_a = evaluate_val_comprehensive(y, pa)["val_f1_opt_th"]
        th_b = evaluate_val_comprehensive(y, pb)["val_f1_opt_th"]
    else:
        th_a = th_b = float(th_f1)

    d_pr, d_roc, d_bri, d_f1 = [], [], [], []
    for _ in range(n_boot):
        ip = rng.integers(0, n_pos, size=n_pos)
        ine = rng.integers(0, n_neg, size=n_neg)
        idx = np.concatenate([pos_idx[ip], neg_idx[ine]])
        yb, pba, pbb = y[idx], pa[idx], pb[idx]
        d_pr.append(float(average_precision_score(yb, pba) - average_precision_score(yb, pbb)))
        d_roc.append(float(roc_auc_score(yb, pba) - roc_auc_score(yb, pbb)))
        d_bri.append(float(brier_score_loss(yb, pba) - brier_score_loss(yb, pbb)))
        d_f1.append(float(
            f1_score(yb, (pba >= th_a).astype(int), zero_division=0)
            - f1_score(yb, (pbb >= th_b).astype(int), zero_division=0)
        ))

    def _summarize(deltas: list[float], obs: float) -> dict[str, Any]:
        arr = np.asarray(deltas, dtype=np.float64)
        p_neg = float(np.mean(arr <= 0.0))
        p_pos = float(np.mean(arr >= 0.0))
        p_two = min(1.0, 2.0 * min(p_neg, p_pos))
        # Clamp strictly non-zero minimum resolvable Monte Carlo p-value at 1/(n_boot+1) for conservative Holm adjustment
        p_conserv = max(p_two, 1.0 / float(n_boot + 1))
        return {
            "point_delta": round(float(obs), 6),
            "boot_mean": round(float(arr.mean()), 6),
            "ci95_low": round(float(np.quantile(arr, 0.025)), 6),
            "ci95_high": round(float(np.quantile(arr, 0.975)), 6),
            "p_value": round(float(p_two), 6),
            "p_value_conservative": round(float(p_conserv), 6),
        }

    obs_pr = average_precision_score(y, pa) - average_precision_score(y, pb)
    obs_roc = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    obs_bri = brier_score_loss(y, pa) - brier_score_loss(y, pb)
    obs_f1 = f1_score(y, (pa >= th_a).astype(int), zero_division=0) - f1_score(y, (pb >= th_b).astype(int), zero_division=0)

    # Wilcoxon test on per-sample squared Brier error differences (subsampled if >50k for speed)
    se_diff = (pa - y) ** 2 - (pb - y) ** 2
    if len(se_diff) > 40000:
        sub_i = np.linspace(0, len(se_diff) - 1, 40000, dtype=int)
        se_w = se_diff[sub_i]
    else:
        se_w = se_diff
    nz = se_w[np.abs(se_w) > 1e-12]
    if len(nz) >= 20:
        w_stat, w_p = wilcoxon(nz, zero_method="wilcox")
    else:
        w_stat, w_p = 0.0, 1.0

    delong = delong_paired_test(y, pa, pb)
    mcnemar = mcnemar_paired_test(y, pa, pb, threshold=0.5)
    return {
        "n_samples": int(len(y)),
        "n_boot": int(n_boot),
        "pr_auc_diff": _summarize(d_pr, obs_pr),
        "roc_auc_diff": _summarize(d_roc, obs_roc),
        "brier_diff": _summarize(d_bri, obs_bri),
        "f1_diff": _summarize(d_f1, obs_f1),
        "delong_roc_test": delong,
        "mcnemar_th05": mcnemar,
        "wilcoxon_brier_sq_err": {"stat": round(float(w_stat), 2), "p_value": float(w_p)},
    }


def evaluate_full_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Comprehensive threshold-free & thresholded metrics on validation data."""
    m = evaluate_val_comprehensive(y_true, y_prob)
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred_f1 = (p >= m["val_f1_opt_th"]).astype(int)
    m["val_f1_opt_prec"] = round(float(precision_score(y, pred_f1, zero_division=0)), 6)
    m["val_f1_opt_rec"] = round(float(recall_score(y, pred_f1, zero_division=0)), 6)
    return m


def _get_retailrocket_val_predictions(
    rr_proc_dir: Path = RR_PROC_DIR,
    ckpt_dir: Path = RR_CKPT_DIR,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    import joblib
    import torch
    from scipy.special import logit

    schema = json.loads((rr_proc_dir / "rr_feature_schema.json").read_text(encoding="utf-8"))
    native_cols = schema["rr_native_cols"]
    rr_va = pd.read_parquet(rr_proc_dir / "val_rr_features.parquet")
    rr_va_sc = pd.read_parquet(rr_proc_dir / "val_rr_features_scaled.parquet", columns=native_cols)

    y_va = rr_va["target"].to_numpy(dtype=int)
    r_va = rr_va["completion_ratio"].to_numpy(dtype=float)
    X_va = rr_va[native_cols].to_numpy(dtype=np.float32)
    X_va_sc = rr_va_sc.to_numpy(dtype=np.float32)

    rr_lr = joblib.load(ckpt_dir / "rr_logreg.joblib")
    rr_lgb = joblib.load(ckpt_dir / "rr_lgbm_v3.joblib")
    rr_xgb = joblib.load(ckpt_dir / "rr_xgb_v3.joblib")
    pref_models = joblib.load(ckpt_dir / "rr_prefix_lgbm_v3.joblib")
    rr_meta_lr = joblib.load(ckpt_dir / "rr_meta_stacker_lr.joblib")

    p_lr = rr_lr.predict_proba(X_va_sc)[:, 1]
    p_lgb = rr_lgb.predict_proba(X_va)[:, 1]
    p_xgb = rr_xgb.predict_proba(X_va)[:, 1]
    p_pref = np.zeros_like(p_lgb)
    for r in (0.2, 0.4, 0.6, 0.8):
        m = np.isclose(r_va, r)
        p_pref[m] = pref_models[f"{int(round(r*100))}%" ].predict_proba(X_va[m])[:, 1]

    from src.optimization.optimized_models import EASPNetV2
    ckpt = torch.load(ckpt_dir / "rr_easp_net_v3.pt", map_location="cpu", weights_only=False)
    easp = EASPNetV2(
        vocab_sizes=ckpt["vocab_sizes"],
        tabular_dim=len(native_cols),
        d_model=64, hidden_dim=64, num_layers=1, dropout=0.20,
        max_seq_len=50, bottleneck_dim=24, num_trees=4, tree_depth=3,
        use_tree_head=True, tree_residual_weight=0.5,
    )
    easp.load_state_dict(ckpt["state_dict"])
    va_t, _ = _load_rr_tensors("val", rr_proc_dir, native_cols, max_seq_len=50)
    p_easp = predict_model_probs(easp, va_t, batch_size=2048, tau=float(ckpt["best_tau"]), pass_tau=True)

    p_ens = 0.20 * p_easp + 0.40 * p_lgb + 0.40 * p_xgb
    X_meta = np.column_stack([
        logit(np.clip(p_lgb, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(p_xgb, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(p_pref, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(p_easp, 1e-6, 1.0 - 1e-6)),
        np.log1p(rr_va["prefix_len"].to_numpy(dtype=np.float32)),
    ]).astype(np.float32)
    p_stack = rr_meta_lr.predict_proba(X_meta)[:, 1]

    preds = {
        "rr_logreg": p_lr,
        "rr_easp_net": p_easp,
        "rr_lgbm": p_lgb,
        "rr_xgb": p_xgb,
        "rr_prefix_lgbm": p_pref,
        "rr_ens_easp_lgb_xgb": p_ens,
        "rr_stack_oof_lr": p_stack,
    }
    return y_va, r_va, preds


def run_phase14_statistical_tests(
    p10_dir: Path = P10_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = P14_OUT_DIR,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired statistical comparisons strictly on REES46 & Retailrocket validation splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rees_df = pd.read_parquet(p10_dir / "val_predictions_phase10.parquet")
    y_rees = rees_df["target"].to_numpy(dtype=int)

    rees_pairs = [
        ("stack_oof_lr_vs_lgbm_v3", "stack_oof_lr", "lgbm_v3"),
        ("stack_oof_lr_vs_xgb_v3", "stack_oof_lr", "xgb_v3"),
        ("stack_oof_lr_vs_prefix_lgb_v3", "stack_oof_lr", "prefix_lgb_v3"),
        ("stack_oof_lr_vs_easp_v3", "stack_oof_lr", "easp_v3"),
        ("stack_oof_lr_vs_ens_easp_lgb_xgb", "stack_oof_lr", "ens_easp_lgb_xgb"),
        ("stack_oof_lr_vs_stack_oof_lgb", "stack_oof_lr", "stack_oof_lgb"),
        ("ens_easp_lgb_xgb_vs_lgbm_v3", "ens_easp_lgb_xgb", "lgbm_v3"),
        ("lgbm_v3_vs_easp_v3", "lgbm_v3", "easp_v3"),
        ("easp_v3_vs_gru_v3", "easp_v3", "gru_v3"),
    ]
    rees_comps: list[dict[str, Any]] = []
    for idx_p, (label, ma, mb) in enumerate(rees_pairs):
        res = paired_bootstrap_comparison(
            y_rees,
            rees_df[ma].to_numpy(dtype=np.float64),
            rees_df[mb].to_numpy(dtype=np.float64),
            n_boot=n_boot,
            seed=seed + idx_p,
        )
        res["comparison"] = label
        res["model_a"] = ma
        res["model_b"] = mb
        rees_comps.append(res)

    adj_delong = adjust_holm_bonferroni([c["delong_roc_test"]["p_value"] for c in rees_comps])
    adj_pr = adjust_holm_bonferroni([c["pr_auc_diff"]["p_value_conservative"] for c in rees_comps])
    for i, c in enumerate(rees_comps):
        c["delong_roc_test"]["p_adjusted_holm"] = float(adj_delong[i])
        c["pr_auc_diff"]["p_adjusted_holm"] = float(adj_pr[i])

    # Retailrocket validation comparisons
    y_rr, _, rr_preds = _get_retailrocket_val_predictions(rr_proc_dir, ckpt_dir)
    rr_pairs = [
        ("rr_stack_oof_lr_vs_rr_lgbm", "rr_stack_oof_lr", "rr_lgbm"),
        ("rr_stack_oof_lr_vs_rr_xgb", "rr_stack_oof_lr", "rr_xgb"),
        ("rr_stack_oof_lr_vs_rr_prefix_lgbm", "rr_stack_oof_lr", "rr_prefix_lgbm"),
        ("rr_stack_oof_lr_vs_rr_easp_net", "rr_stack_oof_lr", "rr_easp_net"),
        ("rr_stack_oof_lr_vs_rr_ens", "rr_stack_oof_lr", "rr_ens_easp_lgb_xgb"),
        ("rr_stack_oof_lr_vs_rr_logreg", "rr_stack_oof_lr", "rr_logreg"),
        ("rr_lgbm_vs_rr_easp_net", "rr_lgbm", "rr_easp_net"),
    ]
    rr_comps: list[dict[str, Any]] = []
    for idx_p, (label, ma, mb) in enumerate(rr_pairs):
        res = paired_bootstrap_comparison(
            y_rr, rr_preds[ma], rr_preds[mb], n_boot=n_boot, seed=seed + 100 + idx_p
        )
        res["comparison"] = label
        res["model_a"] = ma
        res["model_b"] = mb
        rr_comps.append(res)

    adj_rr_delong = adjust_holm_bonferroni([c["delong_roc_test"]["p_value"] for c in rr_comps])
    adj_rr_pr = adjust_holm_bonferroni([c["pr_auc_diff"]["p_value_conservative"] for c in rr_comps])
    for i, c in enumerate(rr_comps):
        c["delong_roc_test"]["p_adjusted_holm"] = float(adj_rr_delong[i])
        c["pr_auc_diff"]["p_adjusted_holm"] = float(adj_rr_pr[i])

    out = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "n_rees46_val": int(len(y_rees)),
        "n_retailrocket_val": int(len(y_rr)),
        "n_bootstrap_resamples": int(n_boot),
        "multiple_comparison_method": "Holm-Bonferroni",
        "rees46_validation_comparisons": rees_comps,
        "retailrocket_validation_comparisons": rr_comps,
    }
    (out_dir / "statistical_significance_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
