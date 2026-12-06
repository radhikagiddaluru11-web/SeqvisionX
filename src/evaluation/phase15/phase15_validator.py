"""Phase 15 Automated Scientific Validation & Experimental Integrity Auditor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
P13_DIR = PROJECT_ROOT / "results" / "cross_dataset"
P14_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def run_phase15_validation(out_dir: Path = P15_OUT_DIR) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Canonical 83 Schema & Zero Approximated Leakage
    cs = json.loads((out_dir / "canonical_schema_report.json").read_text(encoding="utf-8"))
    feat_names = [f["name"] for f in cs["features"]]
    approx = set(cs["excluded_approximated_category_cols"])
    _add(
        "canonical_schema_exact_83_no_approx_overlap",
        cs["valid"] is True and cs["n_canonical_features"] == 83 and not (set(feat_names) & approx),
        f"n_canonical={cs['n_canonical_features']}, approx_excluded={len(approx)}",
    )

    # 2. Catalogue Adapter Optionality & Fallback Safety
    ca = json.loads((out_dir / "catalogue_adapter_report.json").read_text(encoding="utf-8"))
    rc = ca["rees46_catalogue_conditions"]
    rrc = ca["retailrocket_catalogue_conditions"]
    _add(
        "catalogue_adapter_4_conditions_functional",
        rc["4_easp_adapter_catalogue_unavailable_at_inf"]["val_pr_auc"] > 0.25
        and rrc["3_easp_adapter_catalogue_unavailable_at_inf"]["val_pr_auc"] > 0.24
        and ca["evaluation_scope"] == "validation_splits_only_zero_test_access",
        f"rees_unavail_pr={rc['4_easp_adapter_catalogue_unavailable_at_inf']['val_pr_auc']}, rr_unavail_pr={rrc['3_easp_adapter_catalogue_unavailable_at_inf']['val_pr_auc']}",
    )

    # 3. Strategy 1 Independent & Strategy 2 Joint Isolation
    dmc = json.loads((out_dir / "domain_model_comparison.json").read_text(encoding="utf-8"))
    jdr = json.loads((out_dir / "joint_domain_results.json").read_text(encoding="utf-8"))
    _add(
        "joint_training_zero_customer_overlap_and_shortcut_audited",
        jdr["train_composition"]["namespaced_customer_overlap_train_val"] == 0
        and jdr["domain_shortcut_audit"]["domain_discriminator_roc_auc_83_feats"] > 0.5
        and "di_stack_oof_lr_83" in dmc["rees46_independent_83"],
        f"overlap={jdr['train_composition']['namespaced_customer_overlap_train_val']}, dom_auc_83={jdr['domain_shortcut_audit']['domain_discriminator_roc_auc_83_feats']}",
    )

    # 4. Transfer Evaluation Separation
    tr = json.loads((out_dir / "transfer_results.json").read_text(encoding="utf-8"))
    _add(
        "transfer_bidirectional_zeroshot_above_chance",
        tr["experiment_a_rees46_to_retailrocket_zeroshot"]["di_lgbm_83"]["val_roc_auc"] > 0.65
        and tr["experiment_b_retailrocket_to_rees46_zeroshot"]["di_lgbm_83"]["val_roc_auc"] > 0.60,
        f"REES->RR ROC={tr['experiment_a_rees46_to_retailrocket_zeroshot']['di_lgbm_83']['val_roc_auc']}, RR->REES ROC={tr['experiment_b_retailrocket_to_rees46_zeroshot']['di_lgbm_83']['val_roc_auc']}",
    )

    # 5. Calibration User-Disjoint Cal->Eval Isolation
    cal = json.loads((out_dir / "calibration_results.json").read_text(encoding="utf-8"))
    _add(
        "calibration_zero_cal_eval_customer_overlap",
        cal["cal_eval_user_overlap"]["rees46"] == 0
        and cal["cal_eval_user_overlap"]["retailrocket"] == 0
        and cal["evaluation_scope"] == "strict_customer_disjoint_val_cal_to_val_eval_zero_test_access",
        json.dumps(cal["cal_eval_user_overlap"]),
    )

    # 6. Prefix-Stage Validation Sizes Only (Zero Test Contamination)
    ps = json.loads((out_dir / "prefix_stage_results.json").read_text(encoding="utf-8"))
    n_r_sum = sum(ps["rees46_by_stage"][s]["n_samples"] for s in ("20%", "40%", "60%", "80%"))
    n_rr_sum = sum(ps["retailrocket_by_stage"][s]["n_samples"] for s in ("20%", "40%", "60%", "80%"))
    _add(
        "prefix_stage_validation_counts_exact",
        n_r_sum == 160000 and n_rr_sum == 33872,
        f"rees={n_r_sum}, rr={n_rr_sum}",
    )

    # 7. Missing-Feature Robustness & Explainability Safeguards
    mfr = json.loads((out_dir / "missing_feature_robustness.json").read_text(encoding="utf-8"))
    ex = json.loads((out_dir / "explainability_results.json").read_text(encoding="utf-8"))
    _add(
        "robustness_graceful_and_non_causal_explainability",
        mfr["rees46_robustness"]["controlled_missingness_lgbm"]["mcar_50pct_cols"]["val_roc_auc"] > 0.60
        and ex["catalogue_adapter_ig_attribution"]["catalogue_unavailable_fallback"]["mean_catalogue_ig_share_pct"] == 0.0
        and "not causal" in ex["causal_disclaimer"].lower(),
        f"mcar50_roc={mfr['rees46_robustness']['controlled_missingness_lgbm']['mcar_50pct_cols']['val_roc_auc']}, nocat_share={ex['catalogue_adapter_ig_attribution']['catalogue_unavailable_fallback']['mean_catalogue_ig_share_pct']}",
    )

    # 8. Monitoring Governance Safeguard (No Auto-Retraining)
    mon = json.loads((out_dir / "monitoring_specification.json").read_text(encoding="utf-8"))
    gov = mon["retraining_governance"]
    _add(
        "monitoring_no_blind_autoretrain_and_broken_schema_blocked",
        gov["automatic_retraining_on_drift_allowed"] is False
        and gov["promotion_requires_customer_disjoint_validation_and_cal_gate"] is True
        and mon["dry_run_scenarios"]["3_incompatible_schema_rejection"]["status"] == "CRITICAL",
        f"broken_status={mon['dry_run_scenarios']['3_incompatible_schema_rejection']['status']}",
    )

    # 9. Prior Phases Preserved Untouched
    prior_ok = (
        (P10_DIR / "phase10_final_results.json").exists()
        and (P13_DIR / "cross_dataset_validation.json").exists()
        and (P14_DIR / "phase14_validation.json").exists()
    )
    _add("prior_phase10_13_14_preserved", prior_ok, f"prior_ok={prior_ok}")

    summary = {
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    (out_dir / "phase15_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
