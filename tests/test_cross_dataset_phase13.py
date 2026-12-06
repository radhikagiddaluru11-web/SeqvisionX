"""Phase 13 Cross-Dataset Generalisation & External Validation Test Suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.evaluation.cross_dataset.cross_domain_trainer import eval_at_threshold
from src.evaluation.cross_dataset.domain_shift import compute_psi_and_jsd
from src.evaluation.cross_dataset.feature_mapper import build_feature_mapping
from src.evaluation.cross_dataset.statistical_analysis import (
    compute_calibration_curve,
    stratified_bootstrap_ci,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def test_feature_mapping_strict_partition_no_fabricated_brand_or_price() -> None:
    fmap = build_feature_mapping(out_dir=None)
    counts = fmap["counts"]
    assert sum(counts.values()) == 125
    common = fmap["common_behavioural_cols"]
    rr_native = fmap["retailrocket_native_feature_cols"]
    approx_cols = fmap["retailrocket_local_extra_cols"]
    unavail_cols = [d["feature"] for d in fmap["unavailable"]]
    assert len(common) == counts["directly_mapped"]
    assert len(approx_cols) == counts["approximated_domain_local"]
    assert len(unavail_cols) == counts["unavailable_or_incompatible"]
    assert len(set(common) & set(approx_cols)) == 0
    assert len(set(common) & set(unavail_cols)) == 0
    assert not any("brand" in c or "price" in c for c in common)
    assert not any("brand" in c or "price" in c for c in rr_native)


def test_domain_shift_psi_jsd_properties() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, size=5000)
    same = rng.normal(0.0, 1.0, size=5000)
    shifted = rng.normal(2.5, 1.0, size=5000)
    psi_same, jsd_same = compute_psi_and_jsd(ref, same, n_bins=10)
    psi_shift, jsd_shift = compute_psi_and_jsd(ref, shifted, n_bins=10)
    assert 0.0 <= psi_same < 0.05
    assert psi_shift > 0.50
    assert 0.0 <= jsd_same <= 1.0
    assert jsd_shift > jsd_same


def test_statistical_bootstrap_ci_and_calibration_bounds() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=400)
    p = np.clip(0.2 + 0.6 * y + rng.normal(0.0, 0.15, size=400), 0.01, 0.99)
    ci = stratified_bootstrap_ci(y, p, th_acc=0.5, th_f1=0.45, n_boot=80, seed=7)
    for k in ("pr_auc", "roc_auc", "brier", "acc_at_05"):
        assert ci[k]["ci_low"] <= ci[k]["point"] <= ci[k]["ci_high"]
    cal = compute_calibration_curve(y, p, n_bins=10)
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["mce"] <= 1.0
    ev = eval_at_threshold(y, p, 0.5)
    assert ev["tp"] + ev["fp"] + ev["fn"] + ev["tn"] == 400


def test_phase13_artifacts_leakage_and_validation_complete() -> None:
    compat = json.loads((CROSS_OUT_DIR / "dataset_compatibility_report.json").read_text(encoding="utf-8"))
    assert compat["compatibility_verdict"] == "PARTIALLY_COMPATIBLE"
    assert compat["zero_shot_v3_transfer_allowed"] is False

    zshot = json.loads((CROSS_OUT_DIR / "zero_shot_results.json").read_text(encoding="utf-8"))
    for mv in zshot["models"].values():
        assert mv["status"] == "NOT_EVALUATED — INCOMPATIBLE_INPUT_OR_LABEL_SEMANTICS"
        assert mv["evaluated"] is False

    split_audit = json.loads((CROSS_OUT_DIR / "external_split_audit.json").read_text(encoding="utf-8"))
    lc = split_audit["leakage_checks"]
    assert lc["all_passed"] is True
    assert lc["customer_overlap_across_splits"] == 0
    assert lc["session_overlap_across_splits"] == 0
    assert lc["purchase_events_inside_pre_purchase_inputs"] == 0
    assert lc["chronological_split_ordering"] is True

    cross_res = json.loads((CROSS_OUT_DIR / "cross_domain_results.json").read_text(encoding="utf-8"))
    b1 = cross_res["experiment_b1_bidirectional_common_subspace"]
    assert b1["rees46_to_retailrocket_zeroshot"]["lgbm"]["target_retailrocket_test"]["roc_auc"] > 0.55
    assert b1["retailrocket_to_rees46_zeroshot"]["lgbm"]["target_rees46_test_clean"]["roc_auc"] > 0.55

    b2 = cross_res["experiment_b2_retailrocket_native_replication"]["models"]
    assert b2["rr_stack_oof_lr"]["test_metrics"]["roc_auc"] > 0.65
    assert b2["rr_stack_oof_lr"]["test_metrics"]["pr_auc"] > b2["rr_stack_oof_lr"]["test_metrics"]["positive_rate"]

    expl = json.loads((CROSS_OUT_DIR / "explainability_transfer_report.json").read_text(encoding="utf-8"))
    assert expl["audit_scope"] == "validation_splits_only_zero_test_access"
    assert -1.0 <= expl["common_83_treeshap_rank_alignment"]["spearman_rho"] <= 1.0

    val_sum = json.loads((CROSS_OUT_DIR / "cross_dataset_validation.json").read_text(encoding="utf-8"))
    assert val_sum["all_passed"] is True
    assert val_sum["failed_checks"] == 0

    for fname in (
        "final_cross_dataset_report.md",
        "dataset_comparison.png",
        "feature_distribution_shifts.png",
        "model_performance_comparison.png",
        "prefix_stage_performance.png",
        "calibration_reliability_diagram.png",
        "explainability_ranking_stability.png",
    ):
        assert (CROSS_OUT_DIR / fname).exists(), f"Missing deliverable {fname}"
