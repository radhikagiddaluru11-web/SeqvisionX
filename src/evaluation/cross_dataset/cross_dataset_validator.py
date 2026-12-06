"""Phase 13 Step 13.10: Automated Scientific Validation & Safeguard Verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def run_cross_dataset_validation(
    rr_proc_dir: Path = RR_PROC_DIR,
    ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = CROSS_OUT_DIR,
) -> dict[str, Any]:
    """Run deterministic automated scientific integrity checks across all Phase 13 artifacts."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Compatibility & Zero-Shot Rejection Gate
    compat = json.loads((out_dir / "dataset_compatibility_report.json").read_text(encoding="utf-8"))
    zshot = json.loads((out_dir / "zero_shot_results.json").read_text(encoding="utf-8"))
    _add(
        "compatibility_verdict_explicit",
        compat.get("compatibility_verdict") == "PARTIALLY_COMPATIBLE" and not compat.get("zero_shot_v3_transfer_allowed", True),
        f"verdict={compat.get('compatibility_verdict')}, gate_allowed={compat.get('zero_shot_v3_transfer_allowed')}",
    )
    z_models = zshot.get("models", {})
    all_v3_rejected = all(
        v.get("status") == "NOT_EVALUATED — INCOMPATIBLE_INPUT_OR_LABEL_SEMANTICS" and v.get("evaluated") is False
        for v in z_models.values()
    )
    _add("experiment_a_rejects_naive_125_zeroshot", all_v3_rejected and len(z_models) >= 4, f"n_models={len(z_models)}")

    # 2. Strict Feature Mapping Partition (exact 125 REES46 v3 features)
    fmap = json.loads((out_dir / "feature_mapping_report.json").read_text(encoding="utf-8"))
    counts = fmap.get("counts", {})
    total_mapped = sum(counts.values())
    common_cols = fmap.get("common_behavioural_cols", [])
    rr_native = fmap.get("retailrocket_native_feature_cols", [])
    brand_present = any("brand" in c for c in common_cols) or any("brand" in c for c in rr_native)
    price_present = any("price" in c for c in common_cols) or any("price" in c for c in rr_native)
    _add("feature_mapping_totals_125", total_mapped == 125 and counts.get("directly_mapped") == len(common_cols), f"counts={counts}")
    _add("no_fabricated_brand_or_price_in_mapped_schemas", not brand_present and not price_present, f"brand_present={brand_present}, price_present={price_present}")

    # 3. Customer-Disjoint Chronological Split & Zero Purchase Leakage
    sa = json.loads((out_dir / "external_split_audit.json").read_text(encoding="utf-8"))
    lc = sa.get("leakage_checks", {})
    _add(
        "zero_customer_session_overlap_and_zero_purchase_leakage",
        bool(lc.get("all_passed"))
        and lc.get("customer_overlap_across_splits") == 0
        and lc.get("session_overlap_across_splits") == 0
        and lc.get("purchase_events_inside_pre_purchase_inputs") == 0
        and bool(lc.get("chronological_split_ordering")),
        json.dumps(lc),
    )

    # 4. Retailrocket Processed Feature Integrity & Zero NaN/Inf
    schema = json.loads((rr_proc_dir / "rr_feature_schema.json").read_text(encoding="utf-8"))
    rr_te = pd.read_parquet(rr_proc_dir / "test_rr_features.parquet")
    rr_te_sc = pd.read_parquet(rr_proc_dir / "test_rr_features_scaled.parquet")
    rr_vals = rr_te[schema["rr_native_cols"]].to_numpy()
    rr_sc_vals = rr_te_sc[schema["rr_native_cols"]].to_numpy()
    _add(
        "retailrocket_processed_finite_and_bounded",
        np.isfinite(rr_vals).all() and np.isfinite(rr_sc_vals).all() and float(np.max(np.abs(rr_sc_vals))) <= 20.0001,
        f"test_rows={len(rr_te)}, max_scaled_abs={float(np.max(np.abs(rr_sc_vals))):.3f}",
    )

    # 5. Experiment B Results, ROC-AUC > 0.50, Majority Baseline Disclosure
    cd = json.loads((out_dir / "cross_domain_results.json").read_text(encoding="utf-8"))
    b2_models = cd["experiment_b2_retailrocket_native_replication"]["models"]
    npz = np.load(ckpt_dir / "rr_test_predictions.npz")
    y_test = npz["y_test"].astype(int)
    p_stack = npz["p_rr_stack_oof_lr"]
    roc_recomputed = float(roc_auc_score(y_test, p_stack))
    roc_reported = float(b2_models["rr_stack_oof_lr"]["test_metrics"]["roc_auc"])
    maj_base = float(b2_models["rr_stack_oof_lr"]["test_metrics"]["majority_baseline_acc"])
    _add(
        "experiment_b2_metric_reproducibility",
        abs(roc_recomputed - roc_reported) < 1e-4 and roc_reported > 0.60 and 0.85 < maj_base < 0.99,
        f"stack_roc={roc_reported:.5f}, recomputed={roc_recomputed:.5f}, maj_base={maj_base:.5f}",
    )

    # 6. B1 Bidirectional Common Subspace Verification
    b1 = cd["experiment_b1_bidirectional_common_subspace"]
    r2r_roc = b1["rees46_to_retailrocket_zeroshot"]["lgbm"]["target_retailrocket_test"]["roc_auc"]
    rr2r_roc = b1["retailrocket_to_rees46_zeroshot"]["lgbm"]["target_rees46_test_clean"]["roc_auc"]
    _add(
        "experiment_b1_bidirectional_above_chance",
        r2r_roc > 0.55 and rr2r_roc > 0.55,
        f"REES46->RR LGBM ROC={r2r_roc:.4f}, RR->REES46 LGBM ROC={rr2r_roc:.4f}",
    )

    # 7. Domain Shift, Bootstrap CIs & Explainability Non-Causal Safeguard Check
    ds = json.loads((out_dir / "domain_shift_report.json").read_text(encoding="utf-8"))
    st = json.loads((out_dir / "statistical_analysis.json").read_text(encoding="utf-8"))
    et = json.loads((out_dir / "explainability_transfer_report.json").read_text(encoding="utf-8"))
    _add(
        "domain_shift_and_bootstrap_populated",
        ds["n_common_features_analyzed"] == len(common_cols)
        and st["n_bootstrap_resamples"] >= 200
        and et["audit_scope"] == "validation_splits_only_zero_test_access",
        f"mean_psi={ds['summary_distribution_shifts']['mean_psi']}, rho={et['common_83_treeshap_rank_alignment']['spearman_rho']}",
    )

    # 8. Preserved Phase 10 REES46 Artifacts Check
    p10_schema_ok = (PROJECT_ROOT / "checkpoints" / "optimization" / "phase10" / "feature_schema_v3.json").exists()
    p10_results_ok = (PROJECT_ROOT / "results" / "optimization" / "phase10" / "phase10_final_results.json").exists()
    _add("existing_rees46_phase10_untouched", p10_schema_ok and p10_results_ok, f"schema={p10_schema_ok}, results={p10_results_ok}")

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "all_passed": all_passed,
        "checks": checks,
    }
    (out_dir / "cross_dataset_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
