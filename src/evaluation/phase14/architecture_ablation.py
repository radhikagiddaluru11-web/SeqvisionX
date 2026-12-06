"""Phase 14 Ablation Experiment B: Model Architecture Comparison (REES46 & Retailrocket Val)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluation.phase14.stacking_ablation import run_stacking_ablation
from src.evaluation.phase14.statistical_tests import (
    _get_retailrocket_val_predictions,
    evaluate_full_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def _load_phase10_fit_times(p10_dir: Path) -> dict[str, float]:
    times: dict[str, float] = {}
    reg_p = p10_dir / "phase10_experiment_registry.csv"
    if reg_p.exists():
        with reg_p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                fam = row.get("model_family", "")
                try:
                    times[fam] = float(row.get("fit_seconds", 0.0) or 0.0)
                except ValueError:
                    pass
    return times


def run_architecture_ablation(
    p10_dir: Path = P10_DIR,
    rees_v3_dir: Path = REES_V3_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    rr_ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = P14_OUT_DIR,
) -> dict[str, Any]:
    """Compare all 8 core architectures cleanly on identical validation splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 14 ABLATION B: ARCHITECTURE COMPARISON (VAL ONLY) ===", flush=True)

    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols = list(schema["v3_pruned_cols"])

    # Clean Logistic Regression baseline on REES46 train_features_v3_scaled -> val_features_v3_scaled
    t0 = time.perf_counter()
    tr_sc = pd.read_parquet(rees_v3_dir / "train_features_v3_scaled.parquet", columns=["target", *feat_cols])
    va_sc = pd.read_parquet(rees_v3_dir / "val_features_v3_scaled.parquet", columns=["target", *feat_cols])
    X_tr_lr = np.clip(tr_sc[feat_cols].to_numpy(dtype=np.float32), -20.0, 20.0)
    y_tr_lr = tr_sc["target"].to_numpy(dtype=int)
    X_va_lr = np.clip(va_sc[feat_cols].to_numpy(dtype=np.float32), -20.0, 20.0)
    rees_lr = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    rees_lr.fit(X_tr_lr, y_tr_lr)
    p_va_lr = rees_lr.predict_proba(X_va_lr)[:, 1]
    fit_rees_lr = round(time.perf_counter() - t0, 2)
    del tr_sc, va_sc, X_tr_lr, X_va_lr

    val_preds = pd.read_parquet(p10_dir / "val_predictions_phase10.parquet")
    y_rees_va = val_preds["target"].to_numpy(dtype=int)
    p10_times = _load_phase10_fit_times(p10_dir)

    rees_arch_map = [
        ("logreg_v3", "Linear Baseline", "tabular_scaled", p_va_lr, fit_rees_lr),
        ("gru_v3", "OptGRU Neural Sequence", "sequence+tabular_scaled", val_preds["gru_v3"].to_numpy(), p10_times.get("opt_gru_v3", 0.0)),
        ("trf_v3", "LightTransformer Fusion", "sequence+tabular_scaled", val_preds["trf_v3"].to_numpy(), p10_times.get("light_transformer_v3", 0.0)),
        ("easp_v3", "EASP-Net Hybrid Sequence+Tree", "sequence+tabular_scaled", val_preds["easp_v3"].to_numpy(), p10_times.get("easp_net_v3", 0.0)),
        ("hgb_v3", "HistGradientBoosting", "tabular_unscaled", val_preds["hgb_v3"].to_numpy(), p10_times.get("hist_gbdt_v3", 0.0)),
        ("lgbm_v3", "LightGBM", "tabular_unscaled", val_preds["lgbm_v3"].to_numpy(), p10_times.get("lightgbm_v3", 0.0)),
        ("xgb_v3", "XGBoost", "tabular_unscaled", val_preds["xgb_v3"].to_numpy(), p10_times.get("xgboost_v3", 0.0)),
        ("prefix_lgb_v3", "Prefix-Specific LightGBM", "tabular_unscaled_per_stage", val_preds["prefix_lgb_v3"].to_numpy(), 0.0),
        ("ens_easp_lgb_xgb", "Weighted Ensemble (0.2/0.4/0.4)", "prob_fusion", val_preds["ens_easp_lgb_xgb"].to_numpy(), 0.5),
        ("stack_oof_lr", "Stacking Logistic Regression (5-fold OOF)", "oof_meta_logits", val_preds["stack_oof_lr"].to_numpy(), p10_times.get("stack_oof_lr", 0.5)),
        ("stack_oof_lgb", "Stacking LightGBM (5-fold OOF)", "oof_meta_logits", val_preds["stack_oof_lgb"].to_numpy(), p10_times.get("stack_oof_lgb", 0.5)),
    ]

    rees_rows = []
    for mid, family, inp_req, vp, fit_s in rees_arch_map:
        m = evaluate_full_metrics(y_rees_va, vp)
        rees_rows.append({"model_id": mid, "architecture": family, "input_requirements": inp_req, "fit_seconds": fit_s, "metrics": m})
        print(f"  [REES {mid:18s}] PR={m['val_pr_auc']:.5f} ROC={m['val_roc_auc']:.5f} F1={m['val_f1_opt']:.4f} ECE={m['val_ece']:.4f}", flush=True)

    # Retailrocket Validation Architecture Comparison (ensures rr_val_extra_preds.npz exists via stacking_ablation if needed)
    extra_p = out_dir / "rr_val_extra_preds.npz"
    if not extra_p.exists():
        run_stacking_ablation(p10_dir, rees_v3_dir, rr_proc_dir, rr_ckpt_dir, out_dir)
    p_rr_stack_lgb = np.load(extra_p)["p_rr_stack_oof_lgb"]

    cross_res = json.loads((PROJECT_ROOT / "results" / "cross_dataset" / "cross_domain_results.json").read_text(encoding="utf-8"))
    b2_meta = cross_res["experiment_b2_retailrocket_native_replication"]["models"]
    y_rr_va, _, rr_preds = _get_retailrocket_val_predictions(rr_proc_dir, rr_ckpt_dir)

    rr_arch_map = [
        ("rr_logreg", "Linear Baseline", "tabular_scaled", rr_preds["rr_logreg"], b2_meta["rr_logreg"]["fit_seconds"]),
        ("rr_easp_net", "EASP-Net Hybrid Sequence+Tree", "sequence+tabular_scaled", rr_preds["rr_easp_net"], b2_meta["rr_easp_net"]["fit_seconds"]),
        ("rr_lgbm", "LightGBM", "tabular_unscaled", rr_preds["rr_lgbm"], b2_meta["rr_lgbm"]["fit_seconds"]),
        ("rr_xgb", "XGBoost", "tabular_unscaled", rr_preds["rr_xgb"], b2_meta["rr_xgb"]["fit_seconds"]),
        ("rr_prefix_lgbm", "Prefix-Specific LightGBM", "tabular_unscaled_per_stage", rr_preds["rr_prefix_lgbm"], b2_meta["rr_prefix_lgbm"]["fit_seconds"]),
        ("rr_ens_easp_lgb_xgb", "Weighted Ensemble (0.2/0.4/0.4)", "prob_fusion", rr_preds["rr_ens_easp_lgb_xgb"], 0.1),
        ("rr_stack_oof_lr", "Stacking Logistic Regression (5-fold OOF)", "oof_meta_logits", rr_preds["rr_stack_oof_lr"], b2_meta["rr_stack_oof_lr"]["fit_seconds"]),
        ("rr_stack_oof_lgb", "Stacking LightGBM (5-fold OOF)", "oof_meta_logits", p_rr_stack_lgb, 0.5),
    ]
    rr_rows = []
    for mid, family, inp_req, vp, fit_s in rr_arch_map:
        m = evaluate_full_metrics(y_rr_va, vp)
        rr_rows.append({"model_id": mid, "architecture": family, "input_requirements": inp_req, "fit_seconds": fit_s, "metrics": m})
        print(f"  [RR   {mid:18s}] PR={m['val_pr_auc']:.5f} ROC={m['val_roc_auc']:.5f} F1={m['val_f1_opt']:.4f} ECE={m['val_ece']:.4f}", flush=True)

    out = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "rees46_architecture_comparison": rees_rows,
        "retailrocket_architecture_comparison": rr_rows,
    }
    (out_dir / "architecture_ablation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
