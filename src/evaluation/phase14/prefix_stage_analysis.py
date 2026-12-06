"""Phase 14 Section 10: Prefix-Stage Analysis (20%, 40%, 60%, 80% on REES46 & Retailrocket Val)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluation.phase14.statistical_tests import (
    _get_retailrocket_val_predictions,
    adjust_holm_bonferroni,
    evaluate_full_metrics,
    paired_bootstrap_comparison,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def run_prefix_stage_analysis(
    p10_dir: Path = P10_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    rr_ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = P14_OUT_DIR,
) -> dict[str, Any]:
    """Evaluate all key architectures per prefix completion stage (20/40/60/80%) strictly on val."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 14 SECTION 10: PREFIX-STAGE EVALUATION (20/40/60/80% VAL ONLY) ===", flush=True)

    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols = list(schema["v3_pruned_cols"])
    tr_sc = pd.read_parquet(REES_V3_DIR / "train_features_v3_scaled.parquet", columns=["target", *feat_cols])
    va_sc = pd.read_parquet(REES_V3_DIR / "val_features_v3_scaled.parquet", columns=["target", *feat_cols])
    lr_rees = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    lr_rees.fit(np.clip(tr_sc[feat_cols].to_numpy(dtype=np.float32), -20.0, 20.0), tr_sc["target"].to_numpy(dtype=int))
    p_rees_lr = lr_rees.predict_proba(np.clip(va_sc[feat_cols].to_numpy(dtype=np.float32), -20.0, 20.0))[:, 1]
    del tr_sc, va_sc

    rees_df = pd.read_parquet(p10_dir / "val_predictions_phase10.parquet")
    rees_df["logreg_v3"] = p_rees_lr
    y_rees = rees_df["target"].to_numpy(dtype=int)
    r_rees = rees_df["completion_ratio"].to_numpy(dtype=float)

    rees_models = ["logreg_v3", "easp_v3", "gru_v3", "lgbm_v3", "xgb_v3", "prefix_lgb_v3", "ens_easp_lgb_xgb", "stack_oof_lr", "stack_oof_lgb"]
    rees_stages: dict[str, Any] = {}
    rees_early_tests: list[dict[str, Any]] = []

    for r in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(r * 100))}%"
        m = np.isclose(r_rees, r)
        ys = y_rees[m]
        stage_dict: dict[str, Any] = {
            "n_samples": int(m.sum()),
            "n_positives": int(ys.sum()),
            "positive_rate": round(float(ys.mean()), 6),
            "models": {},
        }
        for mod in rees_models:
            stage_dict["models"][mod] = evaluate_full_metrics(ys, rees_df.loc[m, mod].to_numpy(dtype=float))
        rees_stages[lbl] = stage_dict

        # Paired tests at each stage: stack_oof_lr vs lgbm_v3 and easp_v3 vs lgbm_v3
        t_st = paired_bootstrap_comparison(ys, rees_df.loc[m, "stack_oof_lr"].to_numpy(), rees_df.loc[m, "lgbm_v3"].to_numpy(), n_boot=250, seed=42)
        t_ea = paired_bootstrap_comparison(ys, rees_df.loc[m, "easp_v3"].to_numpy(), rees_df.loc[m, "lgbm_v3"].to_numpy(), n_boot=250, seed=43)
        rees_early_tests.append({"stage": lbl, "comparison": "stack_oof_lr_vs_lgbm_v3", **t_st})
        rees_early_tests.append({"stage": lbl, "comparison": "easp_v3_vs_lgbm_v3", **t_ea})

    adj_p = adjust_holm_bonferroni([t["pr_auc_diff"]["p_value_conservative"] for t in rees_early_tests])
    for i, t in enumerate(rees_early_tests):
        t["pr_auc_diff"]["p_adjusted_holm"] = float(adj_p[i])

    # Retailrocket validation stages
    y_rr, r_rr, rr_preds = _get_retailrocket_val_predictions(rr_proc_dir, rr_ckpt_dir)
    rr_models = ["rr_logreg", "rr_easp_net", "rr_lgbm", "rr_xgb", "rr_prefix_lgbm", "rr_ens_easp_lgb_xgb", "rr_stack_oof_lr"]
    rr_stages: dict[str, Any] = {}
    rr_early_tests: list[dict[str, Any]] = []

    for r in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(r * 100))}%"
        m = np.isclose(r_rr, r)
        ys = y_rr[m]
        stage_dict = {
            "n_samples": int(m.sum()),
            "n_positives": int(ys.sum()),
            "positive_rate": round(float(ys.mean()), 6),
            "models": {},
        }
        for mod in rr_models:
            stage_dict["models"][mod] = evaluate_full_metrics(ys, rr_preds[mod][m])
        rr_stages[lbl] = stage_dict

        t_st = paired_bootstrap_comparison(ys, rr_preds["rr_stack_oof_lr"][m], rr_preds["rr_lgbm"][m], n_boot=250, seed=52)
        t_ea = paired_bootstrap_comparison(ys, rr_preds["rr_easp_net"][m], rr_preds["rr_lgbm"][m], n_boot=250, seed=53)
        rr_early_tests.append({"stage": lbl, "comparison": "rr_stack_oof_lr_vs_rr_lgbm", **t_st})
        rr_early_tests.append({"stage": lbl, "comparison": "rr_easp_net_vs_rr_lgbm", **t_ea})

    adj_rr_p = adjust_holm_bonferroni([t["pr_auc_diff"]["p_value_conservative"] for t in rr_early_tests])
    for i, t in enumerate(rr_early_tests):
        t["pr_auc_diff"]["p_adjusted_holm"] = float(adj_rr_p[i])

    out = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "rees46_by_stage": rees_stages,
        "rees46_stage_paired_tests": rees_early_tests,
        "retailrocket_by_stage": rr_stages,
        "retailrocket_stage_paired_tests": rr_early_tests,
    }
    (out_dir / "prefix_stage_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
