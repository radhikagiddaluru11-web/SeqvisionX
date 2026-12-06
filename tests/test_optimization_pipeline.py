"""Verification tests for SeqVisionX Phases 1-8 optimization pipeline & artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from src.optimization.optimized_models import EASPNetV2, LightTransformerFusion, OptGRU, OptLSTM


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_optimization_deliverables_and_reports_exist() -> None:
    opt_res = PROJECT_ROOT / "results" / "optimization"
    required_reports = [
        "phase1_audit.json",
        "experiment_registry.csv",
        "feature_ablation_report.md",
        "training_optimization_report.md",
        "architecture_comparison.md",
        "threshold_analysis.md",
        "final_optimization_report.md",
        "final_optimization_results.json",
    ]
    for fname in required_reports:
        assert (opt_res / fname).exists(), f"Missing report: {fname}"

    opt_ckpt = PROJECT_ROOT / "checkpoints" / "optimization"
    for cname in [
        "feature_schema_v2.json",
        "tabular_scaler_v2.joblib",
        "train_categorical_priors.joblib",
        "opt_easp_net_v2.pt",
        "opt_gru.pt",
        "opt_lightgbm_v2.joblib",
        "opt_xgboost_v2.joblib",
        "opt_seqdt_v2.joblib",
    ]:
        assert (opt_ckpt / cname).exists(), f"Missing optimization checkpoint: {cname}"


def test_optimization_zero_leakage_and_majority_accuracy_beat() -> None:
    audit = json.loads((PROJECT_ROOT / "results" / "optimization" / "phase1_audit.json").read_text(encoding="utf-8"))
    overlaps = audit["cross_split_overlaps"]
    assert all(v == 0 for v in overlaps.values()), f"Cross-split overlap detected: {overlaps}"

    schema = json.loads((PROJECT_ROOT / "checkpoints" / "optimization" / "feature_schema_v2.json").read_text(encoding="utf-8"))
    sel_cols = schema["selected_feature_cols"]
    assert "completion_ratio" not in sel_cols
    assert len(sel_cols) == 89

    res = json.loads((PROJECT_ROOT / "results" / "optimization" / "final_optimization_results.json").read_text(encoding="utf-8"))
    tc = res["test_clean"]
    maj = 0.894925
    for m in ("opt_easp_net_v2", "opt_lightgbm_v2", "opt_xgboost_v2", "hybrid_easp_lgbm"):
        assert tc[m]["op_th_acc_val"]["accuracy"] > maj, f"{m} did not beat majority baseline"
        assert tc[m]["op_th_acc_val"]["precision"] > 0.50, f"{m} precision <= 0.50"
        assert tc[m]["op_th_acc_val"]["tp"] > tc[m]["op_th_acc_val"]["fp"]


def test_optimized_easp_net_v2_checkpoint_loads_and_runs() -> None:
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}
    ckpt = torch.load(PROJECT_ROOT / "checkpoints" / "optimization" / "opt_easp_net_v2.pt", map_location="cpu", weights_only=True)
    feat_cols = ckpt["feat_cols"]

    model = EASPNetV2(
        vocab_sizes=vocab_sizes,
        tabular_dim=len(feat_cols),
        d_model=64,
        hidden_dim=64,
        num_layers=1,
        dropout=0.20,
        max_seq_len=50,
        bottleneck_dim=24,
        num_trees=4,
        tree_depth=3,
        use_tree_head=True,
        tree_residual_weight=0.5,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    B, L = 4, 6
    out = model(
        torch.randint(1, 3, (B, L)),
        torch.randint(1, 10, (B, L)),
        torch.randint(1, 20, (B, L)),
        torch.randint(1, 50, (B, L)),
        torch.rand(B, L, 4),
        torch.ones(B, L, dtype=torch.bool),
        torch.randn(B, len(feat_cols)),
        torch.full((B,), float(L)),
        tau=float(ckpt["best_tau"]),
    )
    probs = torch.sigmoid(out["logits"])
    assert probs.shape == (B,)
    assert torch.all((probs > 0.0) & (probs < 1.0))
    assert out["alpha"].shape == (B, L)
    assert out["leaf_probs"].shape == (B, 4, 8)


def test_phase10_deliverables_checkpoints_and_metrics() -> None:
    p10_dir = PROJECT_ROOT / "results" / "optimization" / "phase10"
    for fname in (
        "phase10_experiment_registry.csv",
        "advanced_feature_report.md",
        "prefix_model_comparison.md",
        "architecture_comparison.md",
        "ensemble_optimization.md",
        "error_analysis.md",
        "outage_robustness.md",
        "statistical_validation.md",
        "phase10_final_report.md",
        "phase10_final_results.json",
    ):
        assert (p10_dir / fname).exists(), f"Missing Phase 10 deliverable: {fname}"

    p10_ckpt = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
    for cname in (
        "feature_schema_v3.json",
        "tabular_scaler_v3.joblib",
        "p10_lgbm_v3.joblib",
        "p10_xgb_v3.joblib",
        "p10_easp_net_v3.pt",
        "p10_meta_stacker_lr.joblib",
        "p10_meta_stacker_lgb.joblib",
    ):
        assert (p10_ckpt / cname).exists(), f"Missing Phase 10 checkpoint: {cname}"

    schema_v3 = json.loads((p10_ckpt / "feature_schema_v3.json").read_text(encoding="utf-8"))
    assert "completion_ratio" not in schema_v3["v3_pruned_cols"]
    assert len(schema_v3["v3_pruned_cols"]) == 125

    res10 = json.loads((p10_dir / "phase10_final_results.json").read_text(encoding="utf-8"))
    st_lr = res10["test_clean"]["stack_oof_lr"]
    assert st_lr["op_th_acc_val"]["accuracy"] > 0.8970
    assert st_lr["op_th_acc_val"]["precision"] > 0.50
    assert st_lr["op_th_f1_val"]["pr_auc"] > 0.34
    assert st_lr["op_th_f1_val"]["f1"] > 0.38
