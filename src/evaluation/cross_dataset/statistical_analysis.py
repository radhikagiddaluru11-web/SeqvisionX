"""Phase 13 Step 13.9: Statistical Rigor (Bootstrap CIs, Calibration Curves & Subgroup Analysis)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

from src.optimization.common import compute_ece


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    th_acc: float,
    th_f1: float,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    rng = np.random.default_rng(seed)

    pr_s, roc_s, bri_s, acc05_s, accopt_s, f1_s = [], [], [], [], [], []
    for _ in range(n_boot):
        ip = rng.integers(0, n_pos, size=n_pos)
        ine = rng.integers(0, n_neg, size=n_neg)
        idx = np.concatenate([pos_idx[ip], neg_idx[ine]])
        yb = y[idx]
        pb = p[idx]
        pr_s.append(float(average_precision_score(yb, pb)))
        roc_s.append(float(roc_auc_score(yb, pb)))
        bri_s.append(float(brier_score_loss(yb, pb)))
        acc05_s.append(float(accuracy_score(yb, (pb >= 0.5).astype(int))))
        accopt_s.append(float(accuracy_score(yb, (pb >= th_acc).astype(int))))
        f1_s.append(float(f1_score(yb, (pb >= th_f1).astype(int), zero_division=0)))

    def _ci(vals: list[float], point: float) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "point": round(float(point), 6),
            "ci_low": round(float(np.quantile(arr, 0.025)), 6),
            "ci_high": round(float(np.quantile(arr, 0.975)), 6),
            "std": round(float(arr.std()), 6),
        }

    return {
        "pr_auc": _ci(pr_s, average_precision_score(y, p)),
        "roc_auc": _ci(roc_s, roc_auc_score(y, p)),
        "brier": _ci(bri_s, brier_score_loss(y, p)),
        "acc_at_05": _ci(acc05_s, accuracy_score(y, (p >= 0.5).astype(int))),
        "acc_at_val_opt": _ci(accopt_s, accuracy_score(y, (p >= th_acc).astype(int))),
        "f1_at_val_opt": _ci(f1_s, f1_score(y, (p >= th_f1).astype(int), zero_division=0)),
    }


def compute_calibration_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_preds, frac_pos, counts = [], [], []
    mce = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(m.sum())
        counts.append(cnt)
        if cnt > 0:
            mp = float(p[m].mean())
            fp = float(y[m].mean())
            mean_preds.append(round(mp, 6))
            frac_pos.append(round(fp, 6))
            mce = max(mce, abs(fp - mp))
        else:
            mean_preds.append(None)
            frac_pos.append(None)
    return {
        "ece": compute_ece(y, p, n_bins=n_bins),
        "mce": round(float(mce), 6),
        "brier": round(float(brier_score_loss(y, p)), 6),
        "bin_edges": [round(float(e), 2) for e in edges],
        "mean_pred": mean_preds,
        "frac_pos": frac_pos,
        "counts": counts,
    }


def run_statistical_analysis(
    ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = CROSS_OUT_DIR,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cd = json.loads((out_dir / "cross_domain_results.json").read_text(encoding="utf-8"))
    npz = np.load(ckpt_dir / "rr_test_predictions.npz")
    y = npz["y_test"].astype(int)
    ratios = npz["ratios"].astype(float)
    plen = npz["prefix_len"].astype(int)
    has_cart = npz["has_cart_flag"].astype(int)

    model_specs: list[tuple[str, np.ndarray, float, float]] = []
    b1_r2r = cd["experiment_b1_bidirectional_common_subspace"]["rees46_to_retailrocket_zeroshot"]
    model_specs.append((
        "b1_rees2rr_logreg",
        npz["p_b1_rees2rr_lr"],
        b1_r2r["logreg"]["source_val"]["val_acc_opt_th"],
        b1_r2r["logreg"]["source_val"]["val_f1_opt_th"],
    ))
    model_specs.append((
        "b1_rees2rr_lgbm",
        npz["p_b1_rees2rr_lgb"],
        b1_r2r["lgbm"]["source_val"]["val_acc_opt_th"],
        b1_r2r["lgbm"]["source_val"]["val_f1_opt_th"],
    ))

    b2_models = cd["experiment_b2_retailrocket_native_replication"]["models"]
    npz_map = {
        "rr_logreg": "p_rr_logreg",
        "rr_lgbm": "p_rr_lgbm",
        "rr_xgb": "p_rr_xgb",
        "rr_prefix_lgbm": "p_rr_prefix_lgbm",
        "rr_easp_net": "p_rr_easp_net",
        "rr_ens_easp_lgb_xgb": "p_rr_ens",
        "rr_stack_oof_lr": "p_rr_stack_oof_lr",
    }
    for mname, arr_key in npz_map.items():
        vm = b2_models[mname]["val_metrics"]
        model_specs.append((mname, npz[arr_key], vm["val_acc_opt_th"], vm["val_f1_opt_th"]))

    boot_cis = {}
    calibration = {}
    subgroups = {}
    for idx_m, (mname, probs, th_acc, th_f1) in enumerate(model_specs):
        boot_cis[mname] = stratified_bootstrap_ci(y, probs, th_acc, th_f1, n_boot=n_boot, seed=seed + idx_m)
        calibration[mname] = compute_calibration_curve(y, probs, n_bins=10)

        sg: dict[str, Any] = {}
        masks = {
            "short_prefix_le8": plen <= 8,
            "long_prefix_gt8": plen > 8,
            "has_cart_0": has_cart == 0,
            "has_cart_1": has_cart == 1,
        }
        for r in (0.2, 0.4, 0.6, 0.8):
            masks[f"stage_{int(round(r*100))}pct"] = np.isclose(ratios, r)
        for sname, m in masks.items():
            if m.sum() > 0 and y[m].sum() > 0 and (1 - y[m]).sum() > 0:
                p_sub = np.clip(probs[m], 1e-6, 1.0 - 1e-6)
                y_sub = y[m]
                sg[sname] = {
                    "n": int(m.sum()),
                    "pos_rate": round(float(y_sub.mean()), 6),
                    "pr_auc": round(float(average_precision_score(y_sub, p_sub)), 6),
                    "roc_auc": round(float(roc_auc_score(y_sub, p_sub)), 6),
                    "brier": round(float(brier_score_loss(y_sub, p_sub)), 6),
                    "acc_at_05": round(float(accuracy_score(y_sub, (p_sub >= 0.5).astype(int))), 6),
                    "f1_at_val_f1_th": round(float(f1_score(y_sub, (p_sub >= th_f1).astype(int), zero_division=0)), 6),
                }
        subgroups[mname] = sg

    pos_rate = float(y.mean())
    out = {
        "n_test_prefixes": int(len(y)),
        "test_positive_rate_no_skill_pr_auc": round(pos_rate, 6),
        "test_majority_class_accuracy": round(1.0 - pos_rate, 6),
        "n_bootstrap_resamples": int(n_boot),
        "bootstrap_95_cis": boot_cis,
        "calibration_reliability": calibration,
        "subgroup_evaluations": subgroups,
    }
    (out_dir / "statistical_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
