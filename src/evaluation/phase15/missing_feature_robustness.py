"""Phase 15 Section 9: Domain Shift & Controlled Missing-Feature Robustness (Val Only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.phase14.statistical_tests import evaluate_full_metrics
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS, build_canonical_feature_specs


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def run_missing_feature_robustness(
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate controlled behavioural/catalogue missingness strictly on validation sets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 15 SECTION 9: MISSING-FEATURE & SUBGROUP ROBUSTNESS (VAL ONLY) ===", flush=True)

    canon_cols = list(CANONICAL_83_COLS)
    specs = build_canonical_feature_specs()
    group_map: dict[str, list[str]] = {}
    for s in specs:
        group_map.setdefault(s.behavioural_group, []).append(s.name)

    ad_j = joblib.load(ckpt_dir / "joint_canonical83_adapter.joblib")
    lgb_j = joblib.load(ckpt_dir / "joint_di_lgbm.joblib")
    lr_j = joblib.load(ckpt_dir / "joint_di_logreg.joblib")

    rees_va = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", "prefix_len", *canon_cols])
    rr_va = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["target", "prefix_len", *canon_cols])

    def _stress_domain(df_va: pd.DataFrame, dname: str) -> dict[str, Any]:
        y = df_va["target"].to_numpy(dtype=int)
        base_lgb = evaluate_full_metrics(y, lgb_j.predict_proba(ad_j.extract_X(df_va))[:, 1])
        base_lr = evaluate_full_metrics(y, lr_j.predict_proba(ad_j.transform_scaled(df_va))[:, 1])

        res: dict[str, Any] = {
            "baseline_intact_83_lgbm": base_lgb,
            "baseline_intact_83_logreg": base_lr,
            "controlled_missingness_lgbm": {},
            "controlled_missingness_logreg": {},
            "subgroups_lgbm": {},
        }

        rng = np.random.default_rng(seed)
        scenarios: list[tuple[str, list[str]]] = [
            ("mcar_10pct_cols", rng.choice(canon_cols, size=8, replace=False).tolist()),
            ("mcar_25pct_cols", rng.choice(canon_cols, size=21, replace=False).tolist()),
            ("mcar_50pct_cols", rng.choice(canon_cols, size=42, replace=False).tolist()),
            ("missing_customer_history_19", group_map["customer_history"]),
            ("missing_temporal_cadence_24", group_map["temporal_cadence"]),
            ("missing_cart_progression_14_and_trans_7", group_map["cart_progression"] + group_map["transitions"]),
            ("missing_clock_shortcuts_5", group_map["calendar_clock"]),
        ]

        for sname, drop_cols in scenarios:
            df_masked = df_va.drop(columns=drop_cols)
            X_raw_m = ad_j.extract_X(df_masked, allow_partial_missing=True, fill_missing_with_train_median=True)
            X_sc_m = ad_j.transform_scaled(df_masked, allow_partial_missing=True, fill_missing_with_train_median=True)
            m_l = evaluate_full_metrics(y, lgb_j.predict_proba(X_raw_m)[:, 1])
            m_r = evaluate_full_metrics(y, lr_j.predict_proba(X_sc_m)[:, 1])
            m_l["delta_pr_auc_vs_intact"] = round(float(m_l["val_pr_auc"] - base_lgb["val_pr_auc"]), 6)
            m_r["delta_pr_auc_vs_intact"] = round(float(m_r["val_pr_auc"] - base_lr["val_pr_auc"]), 6)
            res["controlled_missingness_lgbm"][sname] = m_l
            res["controlled_missingness_logreg"][sname] = m_r

        # Session-length & event-frequency subgroups
        p_intact = lgb_j.predict_proba(ad_j.extract_X(df_va))[:, 1]
        plen = df_va["prefix_len"].to_numpy(dtype=int)
        freq = df_va["browsing_freq_per_min"].to_numpy(dtype=float)
        freq_med = float(np.median(freq))
        for sg_name, mask in [
            ("short_prefix_le8", plen <= 8),
            ("long_prefix_gt8", plen > 8),
            ("low_event_freq_le_med", freq <= freq_med),
            ("high_event_freq_gt_med", freq > freq_med),
        ]:
            if mask.sum() > 20 and y[mask].sum() > 5:
                res["subgroups_lgbm"][sg_name] = evaluate_full_metrics(y[mask], p_intact[mask])

        print(
            f"  [{dname:12s}] intact PR={base_lgb['val_pr_auc']:.5f} | -history={res['controlled_missingness_lgbm']['missing_customer_history_19']['val_pr_auc']:.5f} | -cart_prog={res['controlled_missingness_lgbm']['missing_cart_progression_14_and_trans_7']['val_pr_auc']:.5f} | mcar50%={res['controlled_missingness_lgbm']['mcar_50pct_cols']['val_pr_auc']:.5f}",
            flush=True,
        )
        return res

    out = {
        "evaluation_scope": "controlled_validation_missingness_zero_test_access",
        "rees46_robustness": _stress_domain(rees_va, "REES46"),
        "retailrocket_robustness": _stress_domain(rr_va, "Retailrocket"),
    }
    (out_dir / "missing_feature_robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
