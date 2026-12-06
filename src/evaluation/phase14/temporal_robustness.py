"""Phase 14 Section 9: Chronological Temporal Robustness Analysis (Train & Val Windows Only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.cross_dataset.domain_shift import compute_psi_and_jsd
from src.evaluation.phase14.statistical_tests import _get_retailrocket_val_predictions, evaluate_full_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def run_temporal_robustness(
    p10_dir: Path = P10_DIR,
    rees_v3_dir: Path = REES_V3_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    rr_ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = P14_OUT_DIR,
) -> dict[str, Any]:
    """Evaluate chronological periods (train -> val_early -> val_late) strictly without touching test sets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 14 SECTION 9: CHRONOLOGICAL TEMPORAL ROBUSTNESS (VAL ONLY) ===", flush=True)

    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols = list(schema["v3_pruned_cols"])
    key_behav_cols = [
        "log_prefix_len", "cart_share", "cart_to_view_ratio", "mean_inter_event_sec",
        "prefix_duration_sec", "max_product_repeat_count", "last_cart_rel_pos",
        "u_prior_7d_sessions", "u_prior_7d_purch_rate", "mean_nonzero_price",
    ]

    # 1. REES46 Chronological Periods: train (Oct 1-24) -> val_early (first 50% val ts) -> val_late (second 50% val ts)
    rees_tr = pd.read_parquet(rees_v3_dir / "train_features_v3.parquet", columns=["prediction_ts_epoch", "target", *key_behav_cols])
    rees_va = pd.read_parquet(rees_v3_dir / "val_features_v3.parquet", columns=["prediction_ts_epoch", "target", *key_behav_cols])
    rees_vp = pd.read_parquet(p10_dir / "val_predictions_phase10.parquet")
    assert len(rees_va) == len(rees_vp)

    val_ts = rees_va["prediction_ts_epoch"].to_numpy(dtype=np.float64)
    val_split_ts = float(np.median(val_ts))
    m_early = val_ts <= val_split_ts
    m_late = val_ts > val_split_ts

    rees_eval_models = ["lgbm_v3", "easp_v3", "ens_easp_lgb_xgb", "stack_oof_lr", "stack_oof_lgb"]
    rees_windows = {}
    for wname, mask in [("val_early", m_early), ("val_late", m_late)]:
        ys = rees_vp.loc[mask, "target"].to_numpy(dtype=int)
        ts_sub = val_ts[mask]
        shift_vs_train = {}
        for kc in key_behav_cols:
            psi, jsd = compute_psi_and_jsd(rees_tr[kc].to_numpy(), rees_va.loc[mask, kc].to_numpy())
            shift_vs_train[kc] = {"psi": psi, "jsd": jsd}
        mean_psi = round(float(np.mean([v["psi"] for v in shift_vs_train.values()])), 5)
        rees_windows[wname] = {
            "n_prefixes": int(mask.sum()),
            "positive_rate": round(float(ys.mean()), 6),
            "ts_min_epoch": float(ts_sub.min()),
            "ts_max_epoch": float(ts_sub.max()),
            "mean_cart_share": round(float(rees_va.loc[mask, "cart_share"].mean()), 5),
            "median_prefix_len": round(float(np.expm1(rees_va.loc[mask, "log_prefix_len"]).median()), 2),
            "mean_psi_vs_train": mean_psi,
            "feature_psi_vs_train": shift_vs_train,
            "models": {
                m: evaluate_full_metrics(ys, rees_vp.loc[mask, m].to_numpy(dtype=float))
                for m in rees_eval_models
            },
        }
        print(f"  [REES {wname:9s}] n={mask.sum():,} pos={ys.mean()*100:.2f}% mean_PSI={mean_psi:.4f} stack_PR={rees_windows[wname]['models']['stack_oof_lr']['val_pr_auc']:.5f} stack_ROC={rees_windows[wname]['models']['stack_oof_lr']['val_roc_auc']:.5f}", flush=True)

    # 2. Retailrocket Chronological Windows (rr_train -> rr_val_early -> rr_val_late)
    rr_tr = pd.read_parquet(rr_proc_dir / "train_rr_features.parquet", columns=["session_id", "target", "log_prefix_len", "cart_share", "cart_to_view_ratio", "mean_inter_event_sec", "prefix_duration_sec", "max_product_repeat_count", "last_cart_rel_pos", "u_prior_7d_sessions", "u_prior_7d_purch_rate"])
    rr_va = pd.read_parquet(rr_proc_dir / "val_rr_features.parquet", columns=["session_id", "target", "log_prefix_len", "cart_share", "cart_to_view_ratio", "mean_inter_event_sec", "prefix_duration_sec", "max_product_repeat_count", "last_cart_rel_pos", "u_prior_7d_sessions", "u_prior_7d_purch_rate"])
    sess_meta = pd.read_parquet(rr_proc_dir / "eligible_sessions.parquet", columns=["session_id", "session_start_ts"])
    ts_map = dict(zip(sess_meta["session_id"].astype(str), sess_meta["session_start_ts"].astype(float)))
    rr_va_ts = rr_va["session_id"].astype(str).map(ts_map).to_numpy(dtype=np.float64)
    rr_med_ts = float(np.median(rr_va_ts))
    rr_m_early = rr_va_ts <= rr_med_ts
    rr_m_late = rr_va_ts > rr_med_ts

    y_rr_va, _, rr_preds = _get_retailrocket_val_predictions(rr_proc_dir, rr_ckpt_dir)
    rr_behav_cols = [c for c in key_behav_cols if c != "mean_nonzero_price"]
    rr_windows = {}
    for wname, mask in [("rr_val_early", rr_m_early), ("rr_val_late", rr_m_late)]:
        ys = y_rr_va[mask]
        ts_sub = rr_va_ts[mask]
        shift_vs_train = {}
        for kc in rr_behav_cols:
            psi, jsd = compute_psi_and_jsd(rr_tr[kc].to_numpy(), rr_va.loc[mask, kc].to_numpy())
            shift_vs_train[kc] = {"psi": psi, "jsd": jsd}
        mean_psi = round(float(np.mean([v["psi"] for v in shift_vs_train.values()])), 5)
        rr_windows[wname] = {
            "n_prefixes": int(mask.sum()),
            "positive_rate": round(float(ys.mean()), 6),
            "ts_min_epoch": float(ts_sub.min()),
            "ts_max_epoch": float(ts_sub.max()),
            "mean_cart_share": round(float(rr_va.loc[mask, "cart_share"].mean()), 5),
            "mean_psi_vs_train": mean_psi,
            "feature_psi_vs_train": shift_vs_train,
            "models": {
                m: evaluate_full_metrics(ys, rr_preds[m][mask])
                for m in ["rr_logreg", "rr_easp_net", "rr_lgbm", "rr_xgb", "rr_ens_easp_lgb_xgb", "rr_stack_oof_lr"]
            },
        }
        print(f"  [RR   {wname:12s}] n={mask.sum():,} pos={ys.mean()*100:.2f}% mean_PSI={mean_psi:.4f} stack_PR={rr_windows[wname]['models']['rr_stack_oof_lr']['val_pr_auc']:.5f} stack_ROC={rr_windows[wname]['models']['rr_stack_oof_lr']['val_roc_auc']:.5f}", flush=True)

    out = {
        "evaluation_scope": "strict_chronological_train_vs_val_early_vs_val_late_zero_test_access",
        "rees46": {
            "train_period": {
                "n_prefixes": int(len(rees_tr)),
                "positive_rate": round(float(rees_tr["target"].mean()), 6),
                "ts_min_epoch": float(rees_tr["prediction_ts_epoch"].min()),
                "ts_max_epoch": float(rees_tr["prediction_ts_epoch"].max()),
                "mean_cart_share": round(float(rees_tr["cart_share"].mean()), 5),
            },
            "val_median_split_epoch": val_split_ts,
            "windows": rees_windows,
        },
        "retailrocket": {
            "train_period": {
                "n_prefixes": int(len(rr_tr)),
                "positive_rate": round(float(rr_tr["target"].mean()), 6),
                "mean_cart_share": round(float(rr_tr["cart_share"].mean()), 5),
            },
            "val_median_split_epoch": rr_med_ts,
            "windows": rr_windows,
        },
    }
    (out_dir / "temporal_robustness_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
