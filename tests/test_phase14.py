"""Phase 14 Unit & Integration Tests: Ablations, Statistical Tests, Shuffling, OOF, & Validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.evaluation.phase14.feature_ablation import partition_v3_features
from src.evaluation.phase14.sequence_ablation import shuffle_sequence_tensors
from src.evaluation.phase14.statistical_tests import (
    adjust_holm_bonferroni,
    delong_paired_test,
    mcnemar_paired_test,
    paired_bootstrap_comparison,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def test_feature_group_partition_and_removal() -> None:
    groups = partition_v3_features()
    assert len(groups) == 8
    all_cols = [c for cs in groups.values() for c in cs]
    assert len(all_cols) == 125
    assert len(set(all_cols)) == 125
    without_hist = [c for c in all_cols if c not in groups["7_customer_history"]]
    assert len(without_hist) == 125 - len(groups["7_customer_history"])


def test_sequence_order_shuffle_preserves_labels_and_counts() -> None:
    tensors = {
        "event_ids": torch.tensor([[1, 2, 1, 2, 0], [1, 1, 2, 0, 0]], dtype=torch.long),
        "cat1_ids": torch.tensor([[3, 4, 5, 6, 0], [2, 3, 4, 0, 0]], dtype=torch.long),
        "cat2_ids": torch.tensor([[10, 11, 12, 13, 0], [5, 6, 7, 0, 0]], dtype=torch.long),
        "brand_ids": torch.tensor([[20, 21, 22, 23, 0], [8, 9, 10, 0, 0]], dtype=torch.long),
        "cont_feats": torch.arange(40, dtype=torch.float32).reshape(2, 5, 4),
        "mask": torch.tensor([[True, True, True, True, False], [True, True, True, False, False]]),
        "tabular": torch.ones((2, 125), dtype=torch.float32),
        "prefix_len": torch.tensor([4.0, 3.0], dtype=torch.float32),
        "target": torch.tensor([1.0, 0.0], dtype=torch.float32),
    }
    shuf = shuffle_sequence_tensors(tensors, seed=17)
    assert torch.equal(shuf["target"], tensors["target"])
    assert torch.equal(shuf["mask"], tensors["mask"])
    assert torch.equal(shuf["event_ids"][:, 4], tensors["event_ids"][:, 4])
    assert int((shuf["event_ids"][0] == 2).sum()) == int((tensors["event_ids"][0] == 2).sum())
    assert int((shuf["event_ids"][1] == 1).sum()) == int((tensors["event_ids"][1] == 1).sum())
    # Reproducibility check
    shuf2 = shuffle_sequence_tensors(tensors, seed=17)
    assert torch.equal(shuf["event_ids"], shuf2["event_ids"])


def test_statistical_delong_bootstrap_mcnemar_and_holm() -> None:
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=800)
    p_good = np.clip(0.2 + 0.65 * y + rng.normal(0.0, 0.12, size=800), 0.01, 0.99)
    p_weak = np.clip(0.35 + 0.25 * y + rng.normal(0.0, 0.20, size=800), 0.01, 0.99)

    dl = delong_paired_test(y, p_good, p_weak)
    assert dl["auc_a"] > dl["auc_b"]
    assert dl["delta_roc_auc"] > 0.0
    assert dl["ci95_low"] <= dl["delta_roc_auc"] <= dl["ci95_high"]
    assert 0.0 <= dl["p_value"] < 0.01

    mc = mcnemar_paired_test(y, p_good, p_weak, threshold=0.5)
    assert mc["a_correct_b_wrong_n10"] > mc["a_wrong_b_correct_n01"]
    assert 0.0 <= mc["p_value"] <= 1.0

    pb = paired_bootstrap_comparison(y, p_good, p_weak, n_boot=80, seed=123)
    assert pb["pr_auc_diff"]["ci95_low"] <= pb["pr_auc_diff"]["point_delta"] <= pb["pr_auc_diff"]["ci95_high"]

    raw_p = [0.001, 0.04, 0.03, 0.20]
    adj_p = adjust_holm_bonferroni(raw_p)
    assert len(adj_p) == len(raw_p)
    assert all(adj >= raw and 0.0 <= adj <= 1.0 for raw, adj in zip(raw_p, adj_p))
    assert adj_p[0] == 0.004


def test_phase14_artifacts_validation_and_deliverables() -> None:
    val_sum = json.loads((P14_OUT_DIR / "phase14_validation.json").read_text(encoding="utf-8"))
    assert val_sum["all_passed"] is True
    assert val_sum["failed_checks"] == 0

    sel = json.loads((P14_OUT_DIR / "final_model_selection.json").read_text(encoding="utf-8"))
    assert sel["rees46_champion"]["selection_basis"] == "validation_evidence_only"
    assert sel["retailrocket_champion"]["selection_basis"] == "validation_evidence_only"

    for fname in (
        "feature_ablation_results.json",
        "architecture_ablation_results.json",
        "sequence_ablation_results.json",
        "stacking_ablation_results.json",
        "seed_stability_results.json",
        "temporal_robustness_results.json",
        "prefix_stage_results.json",
        "statistical_significance_results.json",
        "explainability_stability_results.json",
        "final_model_selection.json",
        "phase14_validation.json",
        "final_phase14_report.md",
        "chart_feature_ablation.png",
        "chart_architecture_comparison.png",
        "chart_sequence_ablation.png",
        "chart_stacking_ablation.png",
        "chart_seed_stability.png",
        "chart_temporal_robustness.png",
        "chart_prefix_stage_performance.png",
        "chart_statistical_confidence_intervals.png",
        "chart_explainability_stability.png",
    ):
        assert (P14_OUT_DIR / fname).exists(), f"Missing Phase 14 deliverable: {fname}"
