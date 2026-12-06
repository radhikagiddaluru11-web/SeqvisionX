"""Phase 1: Rigorous Baseline, Leakage, Calibration & Split Integrity Audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from src.feature_engineering.feature_validation import ALL_FEATURE_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPT_RESULTS_DIR = PROJECT_ROOT / "results" / "optimization"


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return round(float(ece), 6)


def _precision_accuracy_profile_on_val(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, Any]:
    """Inspect whether Precision > 0.50 is achievable on validation probabilities."""
    maj_acc = float(max(y_val.mean(), 1.0 - y_val.mean()))
    prec, rec, thresh = precision_recall_curve(y_val, p_val)
    # Remove trailing sentinel
    prec_t = prec[:-1]
    rec_t = rec[:-1]
    f1_t = 2.0 * prec_t * rec_t / np.maximum(prec_t + rec_t, 1e-12)
    best_f1_idx = int(np.argmax(f1_t))

    # Grid search accuracy over quantiles/candidate thresholds on val strictly
    cand = np.unique(np.concatenate([thresh[::max(1, len(thresh) // 400)], np.linspace(0.1, 0.99, 180)]))
    cand = cand[(cand >= 0.0) & (cand <= 1.0)]
    best_acc = maj_acc
    best_acc_th = 1.0
    best_acc_prec = 0.0
    best_acc_rec = 0.0
    for th in cand:
        pred = (p_val >= th).astype(int)
        acc = float(accuracy_score(y_val, pred))
        tp = int(((pred == 1) & (y_val == 1)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        if tp > 0 and acc > best_acc:
            best_acc = acc
            best_acc_th = float(th)
            best_acc_prec = float(tp / max(1, tp + fp))
            best_acc_rec = float(tp / max(1, int(y_val.sum())))

    mask_gt50 = prec_t >= 0.50
    max_rec_at_p50 = float(rec_t[mask_gt50].max()) if mask_gt50.any() else 0.0
    mask_gt55 = prec_t >= 0.55
    max_rec_at_p55 = float(rec_t[mask_gt55].max()) if mask_gt55.any() else 0.0

    return {
        "val_majority_acc": round(maj_acc, 6),
        "val_mean_pred_prob": round(float(p_val.mean()), 6),
        "val_true_pos_rate": round(float(y_val.mean()), 6),
        "val_ece_10bin": _expected_calibration_error(y_val, p_val),
        "val_brier": round(float(brier_score_loss(y_val, np.clip(p_val, 0.0, 1.0))), 6),
        "val_logloss": round(float(log_loss(y_val, np.clip(p_val, 1e-6, 1.0 - 1e-6))), 6),
        "val_pr_auc": round(float(average_precision_score(y_val, p_val)), 6),
        "val_roc_auc": round(float(roc_auc_score(y_val, p_val)), 6),
        "val_f1_opt_threshold": round(float(thresh[best_f1_idx]), 6),
        "val_f1_opt_f1": round(float(f1_t[best_f1_idx]), 6),
        "val_f1_opt_acc": round(float(accuracy_score(y_val, (p_val >= thresh[best_f1_idx]).astype(int))), 6),
        "val_max_recall_at_prec_50": round(max_rec_at_p50, 6),
        "val_max_recall_at_prec_55": round(max_rec_at_p55, 6),
        "val_best_nontrivial_acc": round(best_acc, 6),
        "val_best_acc_threshold": round(best_acc_th, 6),
        "val_best_acc_delta_vs_maj": round(best_acc - maj_acc, 6),
        "val_best_acc_prec": round(best_acc_prec, 6),
        "val_best_acc_rec": round(best_acc_rec, 6),
    }


def run_phase1_audit() -> dict[str, Any]:
    OPT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seq_dir = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
    feat_dir = PROJECT_ROOT / "datasets" / "processed" / "features"
    pred_dir = PROJECT_ROOT / "results" / "predictions"

    splits = {}
    users_by_split: dict[str, set[int]] = {}
    sessions_by_split: dict[str, set[str]] = {}

    for sname in ("train", "val", "test_clean", "test_outage"):
        pdf = pd.read_parquet(
            seq_dir / f"{sname}_prefixes.parquet",
            columns=[
                "session_id", "user_id", "target", "completion_ratio", "prefix_len",
                "prediction_ts_epoch", "time_to_purchase_sec", "seq_event_ids",
            ],
        )
        fdf = pd.read_parquet(feat_dir / f"{sname}_features.parquet", columns=["target", *ALL_FEATURE_COLS])
        assert len(pdf) == len(fdf), f"Row mismatch on {sname}"
        assert "completion_ratio" not in ALL_FEATURE_COLS

        # Anti-leakage sequence checks
        purchase_toks = int(sum(int((np.asarray(arr) == 3).sum()) for arr in pdf["seq_event_ids"]))
        pos_df = pdf[pdf["target"] == 1]
        # Verify positive targets strictly have future time_to_purchase_sec in (0, 86400]
        time_leak = int(((pos_df["time_to_purchase_sec"] <= 0) | (pos_df["time_to_purchase_sec"] > 86400)).sum()) if len(pos_df) else 0
        nan_cnt = int(fdf[ALL_FEATURE_COLS].isna().sum().sum())

        u_set = set(pdf["user_id"].astype(int).tolist())
        s_set = set(pdf["session_id"].astype(str).tolist())
        users_by_split[sname] = u_set
        sessions_by_split[sname] = s_set

        splits[sname] = {
            "n_rows": int(len(pdf)),
            "n_sessions": int(len(s_set)),
            "n_users": int(len(u_set)),
            "positive_rate": round(float(pdf["target"].mean()), 6),
            "majority_class_accuracy": round(float(1.0 - pdf["target"].mean()), 6),
            "min_ts": str(pd.to_datetime(int(pdf["prediction_ts_epoch"].min()), unit="s", utc=True)),
            "max_ts": str(pd.to_datetime(int(pdf["prediction_ts_epoch"].max()), unit="s", utc=True)),
            "purchase_tokens_in_inputs": purchase_toks,
            "temporal_target_leak_rows": time_leak,
            "feature_nan_count": nan_cnt,
            "stage_pos_rates": {
                f"{int(round(r*100))}%": round(float(pdf.loc[pdf["completion_ratio"] == r, "target"].mean()), 6)
                for r in sorted(pdf["completion_ratio"].unique().tolist())
            },
        }

    overlaps = {
        "users_train_val": len(users_by_split["train"] & users_by_split["val"]),
        "users_train_test_clean": len(users_by_split["train"] & users_by_split["test_clean"]),
        "users_val_test_clean": len(users_by_split["val"] & users_by_split["test_clean"]),
        "sessions_train_val": len(sessions_by_split["train"] & sessions_by_split["val"]),
        "sessions_train_test_clean": len(sessions_by_split["train"] & sessions_by_split["test_clean"]),
        "sessions_val_test_clean": len(sessions_by_split["val"] & sessions_by_split["test_clean"]),
    }

    # Audit existing saved val predictions & calibration profiles (strictly val split, no test touching!)
    val_profiles: dict[str, Any] = {}
    for sub, mlist in [
        ("baselines", ["logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm"]),
        ("proposed", ["seqdt", "gru", "lstm", "transformer", "easp_net"]),
    ]:
        for m in mlist:
            vp = pred_dir / sub / f"{m}_val.parquet"
            if vp.exists():
                vdf = pd.read_parquet(vp)
                val_profiles[m] = _precision_accuracy_profile_on_val(
                    vdf["target"].to_numpy(dtype=int),
                    vdf["prob"].to_numpy(dtype=float),
                )

    # Compare saved test_clean metrics against final_model_comparison.json (read-only audit)
    base_cmp = json.loads((PROJECT_ROOT / "results" / "final_model_comparison.json").read_text(encoding="utf-8"))

    report = {
        "split_integrity": splits,
        "cross_split_overlaps": overlaps,
        "n_input_features": len(ALL_FEATURE_COLS),
        "completion_ratio_excluded_from_features": "completion_ratio" not in ALL_FEATURE_COLS,
        "val_calibration_and_accuracy_profiles": val_profiles,
        "recorded_test_clean_benchmarks": {
            m: info.get("test_clean_metrics", {}) for m, info in base_cmp["models"].items()
        },
    }
    (OPT_RESULTS_DIR / "phase1_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PHASE 1 BASELINE & LEAKAGE AUDIT ===")
    print("Overlaps:", overlaps)
    print("\nSplit Integrity:")
    for k, v in splits.items():
        print(
            f"  {k:12s} | rows={v['n_rows']:7d} | pos={v['positive_rate']*100:5.2f}% | "
            f"maj_acc={v['majority_class_accuracy']*100:5.2f}% | leak_toks={v['purchase_tokens_in_inputs']} | "
            f"time_leak={v['temporal_target_leak_rows']} | {v['min_ts'][:10]}..{v['max_ts'][:10]}"
        )
    print("\nValidation Calibration & High-Precision Accuracy Potential (STRICTLY VAL):")
    for m, vp in val_profiles.items():
        print(
            f"  {m:20s} | ECE={vp['val_ece_10bin']:.4f} | Brier={vp['val_brier']:.4f} | "
            f"PR-AUC={vp['val_pr_auc']:.4f} | Rec@P50={vp['val_max_recall_at_prec_50']*100:5.2f}% | "
            f"BestValAcc={vp['val_best_nontrivial_acc']*100:6.3f}% (Δ={vp['val_best_acc_delta_vs_maj']*100:+.3f}%, "
            f"P={vp['val_best_acc_prec']*100:5.1f}%, R={vp['val_best_acc_rec']*100:5.2f}%)"
        )
    return report


if __name__ == "__main__":
    run_phase1_audit()
