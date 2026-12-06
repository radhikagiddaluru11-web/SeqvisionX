"""Phase 14 Module 10: Automated Scientific Validation & Experimental Protection Auditor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def run_phase14_validation(out_dir: Path = P14_OUT_DIR) -> dict[str, Any]:
    """Verify scientific integrity, leakage guards, Holm adjustments, and preservation rules across Phase 14."""
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Feature Ablation Partition Integrity (125 unique cols across 8 groups, val only)
    fa = json.loads((out_dir / "feature_ablation_results.json").read_text(encoding="utf-8"))
    fg = fa["feature_groups_125"]
    all_c = [c for g in fg.values() for c in g["features"]]
    _add(
        "feature_ablation_125_partition_exact",
        len(fg) == 8 and len(all_c) == 125 and len(set(all_c)) == 125 and "val" in fa["evaluation_scope"],
        f"groups={len(fg)}, total_cols={len(all_c)}, unique={len(set(all_c))}",
    )

    # 2. Architecture Ablation Coverage & Strict Validation Scope
    aa = json.loads((out_dir / "architecture_ablation_results.json").read_text(encoding="utf-8"))
    rees_ids = {r["model_id"] for r in aa["rees46_architecture_comparison"]}
    rr_ids = {r["model_id"] for r in aa["retailrocket_architecture_comparison"]}
    req_rees = {"logreg_v3", "lgbm_v3", "xgb_v3", "easp_v3", "prefix_lgb_v3", "ens_easp_lgb_xgb", "stack_oof_lr", "stack_oof_lgb"}
    req_rr = {"rr_logreg", "rr_lgbm", "rr_xgb", "rr_easp_net", "rr_prefix_lgbm", "rr_ens_easp_lgb_xgb", "rr_stack_oof_lr", "rr_stack_oof_lgb"}
    _add(
        "architecture_ablation_all_families_covered",
        req_rees.issubset(rees_ids) and req_rr.issubset(rr_ids) and aa["evaluation_scope"] == "validation_splits_only_zero_test_access",
        f"rees_count={len(rees_ids)}, rr_count={len(rr_ids)}",
    )

    # 3. Sequence Ablation Shuffle Invariance & Completeness
    sa = json.loads((out_dir / "sequence_ablation_results.json").read_text(encoding="utf-8"))
    inv = sa["multievent_prefix_shuffle_experiment"]["invariance_checks"]
    _add(
        "sequence_shuffle_preserves_labels_and_counts",
        inv["labels_preserved"] is True and inv["max_abs_cart_share_diff"] < 1e-5 and len(sa["controlled_easp_stream_ablations"]) >= 6,
        json.dumps(inv),
    )

    # 4. Stacking OOF Isolation (zero customer overlap per fold on both datasets)
    st = json.loads((out_dir / "stacking_ablation_results.json").read_text(encoding="utf-8"))
    oof = st["oof_integrity"]
    _add(
        "stacking_oof_customer_disjoint_zero_leakage",
        oof["rees46_fold_user_overlap"] == 0 and oof["rees46_zero_val_labels_in_oof"] is True and oof["retailrocket_oof_audit"]["max_user_overlap_across_folds"] == 0,
        json.dumps(oof),
    )

    # 5. Multi-Seed Stability (5 independent seeds)
    ss = json.loads((out_dir / "seed_stability_results.json").read_text(encoding="utf-8"))
    _add(
        "multi_seed_five_seeds_recorded",
        len(ss["seeds"]) == 5 and all(len(v) == 5 for v in ss["rees46_seed_runs"].values()) and all(len(v) == 5 for v in ss["retailrocket_seed_runs"].values()),
        f"seeds={ss['seeds']}",
    )

    # 6. Temporal Chronological Ordering & Zero Test Leakage
    tr_res = json.loads((out_dir / "temporal_robustness_results.json").read_text(encoding="utf-8"))
    r_tr_max = tr_res["rees46"]["train_period"]["ts_max_epoch"]
    r_ve_min = tr_res["rees46"]["windows"]["val_early"]["ts_min_epoch"]
    r_ve_max = tr_res["rees46"]["windows"]["val_early"]["ts_max_epoch"]
    r_vl_min = tr_res["rees46"]["windows"]["val_late"]["ts_min_epoch"]
    _add(
        "temporal_windows_strictly_chronological_no_test",
        r_tr_max <= r_ve_min and r_ve_max <= r_vl_min and tr_res["evaluation_scope"].endswith("zero_test_access"),
        f"train_max={r_tr_max}, val_early=[{r_ve_min},{r_ve_max}], val_late_min={r_vl_min}",
    )

    # 7. Prefix Stage Coverage (20/40/60/80% on validation sample sizes ONLY)
    ps = json.loads((out_dir / "prefix_stage_results.json").read_text(encoding="utf-8"))
    r_st_n = sum(ps["rees46_by_stage"][s]["n_samples"] for s in ("20%", "40%", "60%", "80%"))
    rr_st_n = sum(ps["retailrocket_by_stage"][s]["n_samples"] for s in ("20%", "40%", "60%", "80%"))
    _add(
        "prefix_stage_validation_sizes_match_val_only",
        r_st_n == 160000 and rr_st_n == 33872,
        f"rees_sum={r_st_n} (expected 160000 val), rr_sum={rr_st_n} (expected 33872 val)",
    )

    # 8. Statistical Significance & Holm Correction Validity
    sig = json.loads((out_dir / "statistical_significance_results.json").read_text(encoding="utf-8"))
    holm_ok = (
        sig["n_rees46_val"] == 160000
        and sig["n_retailrocket_val"] == 33872
        and all(
            0.0 <= c["delong_roc_test"]["p_value"] <= c["delong_roc_test"]["p_adjusted_holm"] <= 1.0
            and 0.0 <= c["pr_auc_diff"]["p_value_conservative"] <= c["pr_auc_diff"]["p_adjusted_holm"] <= 1.0
            for c in sig["rees46_validation_comparisons"] + sig["retailrocket_validation_comparisons"]
        )
    )
    _add(
        "statistical_tests_holm_and_val_counts_valid",
        holm_ok,
        f"rees_pairs={len(sig['rees46_validation_comparisons'])}, rr_pairs={len(sig['retailrocket_validation_comparisons'])}",
    )

    # 9. Explainability Stability & Non-Causal Safeguard
    ex = json.loads((out_dir / "explainability_stability_results.json").read_text(encoding="utf-8"))
    _add(
        "explainability_validation_only_and_non_causal_disclaimer",
        ex["evaluation_scope"] == "validation_splits_only_zero_test_access" and "not causal" in ex.get("causal_disclaimer", "").lower(),
        ex.get("causal_disclaimer", ""),
    )

    # 10. Prior Phases Preservation Check
    p10_ok = (P10_CKPT_DIR / "feature_schema_v3.json").exists() and (P10_DIR / "phase10_final_results.json").exists()
    p13_ok = (CROSS_OUT_DIR / "cross_dataset_validation.json").exists() and (CROSS_OUT_DIR / "final_cross_dataset_report.md").exists()
    _add("prior_phase10_and_phase13_artifacts_preserved", p10_ok and p13_ok, f"p10={p10_ok}, p13={p13_ok}")

    summary = {
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    (out_dir / "phase14_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
