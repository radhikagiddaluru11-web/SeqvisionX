"""Unit and integration tests for Phase 8 Explainable AI outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.explainability.shap_explainer import classify_purchase_tier, format_local_shap_explanation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_local_shap_formatting() -> None:
    exp = format_local_shap_explanation(
        prob=0.72,
        threshold=0.50,
        x_row=np.array([1.0, 0.0, 5.0]),
        shap_row=np.array([0.45, -0.12, 0.08]),
        feature_names=["n_carts", "missing_cat_ratio", "n_views"],
        top_k=3,
    )
    assert exp["prediction_category"] == "High Purchase Likelihood"
    assert exp["positive_contributions"][0]["feature"] == "n_carts"
    assert exp["negative_contributions"][0]["feature"] == "missing_cat_ratio"
    assert "causal" in exp["limitations"].lower()


def test_real_explainability_outputs_exist() -> None:
    p = PROJECT_ROOT / "results" / "explainability_summary.json"
    assert p.exists(), "Run Phase 8 global_explainer first."
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["global_shap_lightgbm_top20"]) == 20
    assert len(data["local_examples"]) == 6
    assert (PROJECT_ROOT / "visualizations" / "explainability" / "global_shap_lightgbm.png").exists()
    assert (PROJECT_ROOT / "visualizations" / "explainability" / "easp_gate_by_completion.png").exists()


def test_standalone_shap_v2_validation_and_local_output() -> None:
    import pandas as pd

    from src.explainability.explanation_validator import validate_shap_pipeline
    from src.explainability.local_explainer import explain_local_prediction
    from src.explainability.shap_explainer import StandaloneTreeSHAPExplainer

    rep = validate_shap_pipeline(n_samples=50)
    assert rep["all_checks_passed"] is True
    assert rep["max_margin_additivity_error"] < 1e-9
    assert rep["max_prob_additivity_error"] < 1e-9
    assert rep["shuffled_column_alignment_diff"] < 1e-12
    assert rep["determinism_repeat_diff"] == 0.0
    assert rep["completion_ratio_excluded"] is True

    exp = StandaloneTreeSHAPExplainer()
    assert exp.model_identifier == "opt_lightgbm_v2"
    assert exp.n_features == 89

    va = pd.read_parquet(
        PROJECT_ROOT / "datasets" / "processed" / "features_v2" / "val_features_v2.parquet",
        columns=exp.feature_names,
    ).head(1)
    loc = explain_local_prediction(exp, va, decision_threshold=0.4610, top_k=5)
    assert loc["model_identifier"] == "opt_lightgbm_v2"
    assert "LightGBM-component" in loc["explanation_scope"]
    assert 0.0 <= loc["predicted_purchase_probability"] <= 1.0
    assert isinstance(loc["shap_base_value"], float)
    assert len(loc["top_five_positive_contributors"]) <= 5
    assert len(loc["top_five_negative_contributors"]) <= 5
    assert len(loc["feature_values"]) == 89
    assert len(loc["contribution_values"]) == 89


def test_configurable_future_checkpoint_support_and_deliverables() -> None:
    import pandas as pd

    from src.explainability.shap_explainer import StandaloneTreeSHAPExplainer

    # Verify configurable checkpoint switching works cleanly on a 125-feature v3 checkpoint
    v3_ckpt = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10" / "p10_lgbm_v3.joblib"
    v3_schema = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10" / "feature_schema_v3.json"
    if v3_ckpt.exists() and v3_schema.exists():
        exp3 = StandaloneTreeSHAPExplainer(checkpoint_path=v3_ckpt, schema_path=v3_schema, model_identifier="p10_lgbm_v3")
        assert exp3.n_features == 125
        va3 = pd.read_parquet(
            PROJECT_ROOT / "datasets" / "processed" / "features_v3" / "val_features_v3.parquet",
            columns=exp3.feature_names,
        ).head(5)
        b3 = exp3.explain_batch(va3)
        assert b3["max_margin_additivity_error"] < 1e-9

    out_dir = PROJECT_ROOT / "results" / "explainability"
    for fname in (
        "opt_lightgbm_v2_shap_report.md",
        "opt_lightgbm_v2_shap_summary.json",
        "shap_summary_bar_opt_lightgbm_v2.png",
        "shap_summary_beeswarm_opt_lightgbm_v2.png",
        "shap_waterfall_opt_lightgbm_v2_high_confidence_buyer.png",
        "shap_waterfall_opt_lightgbm_v2_near_threshold_session.png",
        "shap_waterfall_opt_lightgbm_v2_low_likelihood_browser.png",
        "validation_report.md",
        "validation_report.json",
    ):
        assert (out_dir / fname).exists(), f"Missing explainability deliverable: {fname}"


def _make_synthetic_easp_sample(
    n_features: int,
    k_eff: int = 5,
    max_len: int = 50,
    seed: int = 123,
) -> dict:
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)
    event_ids = torch.zeros(max_len, dtype=torch.long)
    cat1_ids = torch.zeros(max_len, dtype=torch.long)
    cat2_ids = torch.zeros(max_len, dtype=torch.long)
    brand_ids = torch.zeros(max_len, dtype=torch.long)
    cont_feats = torch.zeros((max_len, 4), dtype=torch.float32)
    mask = torch.zeros(max_len, dtype=torch.bool)

    event_ids[:k_eff] = torch.tensor([1, 1, 2, 1, 2][:k_eff] + [1] * max(0, k_eff - 5), dtype=torch.long)
    cat1_ids[:k_eff] = 2
    cat2_ids[:k_eff] = 4
    brand_ids[:k_eff] = 10
    cont_feats[:k_eff, 0] = 4.5
    cont_feats[:k_eff, 2] = 2.0
    cont_feats[:k_eff, 3] = 0.7
    mask[:k_eff] = True

    tabular = torch.tensor(rng.normal(0.0, 0.5, size=(n_features,)), dtype=torch.float32)
    return {
        "event_ids": event_ids,
        "cat1_ids": cat1_ids,
        "cat2_ids": cat2_ids,
        "brand_ids": brand_ids,
        "cont_feats": cont_feats,
        "mask": mask,
        "tabular": tabular,
        "prefix_len": torch.tensor(k_eff, dtype=torch.long),
    }


def test_easp_ig_completeness_determinism_padding_and_validation(tmp_path: Path) -> None:
    import numpy as np
    import pytest
    import torch

    from src.explainability.integrated_gradients import IntegratedGradientsEASPExplainer
    from src.explainability.sequence_explainer import explain_sequence_events_ig

    ckpt_v2 = PROJECT_ROOT / "checkpoints" / "optimization" / "opt_easp_net_v2.pt"
    synth_stats = {
        "tabular_mean": np.zeros(89, dtype=np.float32),
        "tabular_median": np.zeros(89, dtype=np.float32),
        "cont_median": np.array([4.5, 0.0, 2.0, 0.7], dtype=np.float32),
    }
    exp = IntegratedGradientsEASPExplainer(
        checkpoint_path=ckpt_v2,
        train_stats=synth_stats,
        model_identifier="opt_easp_net_v2",
    )
    assert len(exp.feature_names) == 89

    sample = _make_synthetic_easp_sample(89, k_eff=6, seed=7)
    r50 = exp.attribute(sample, n_steps=50, baseline_type="train_reference", target_space="logit")
    r100 = exp.attribute(sample, n_steps=100, baseline_type="train_reference", target_space="logit")
    r100_rep = exp.attribute(sample, n_steps=100, baseline_type="train_reference", target_space="logit")
    r_med = exp.attribute(sample, n_steps=100, baseline_type="padding_aware_median", target_space="logit")

    # Completeness: primary train_reference avoids the <PAD>=0 / ReLU kink
    assert r50["completeness_abs_error"] < 2e-3
    assert r100["completeness_abs_error"] < 1e-3
    assert r_med["completeness_abs_error"] < 5e-2
    assert r100["event_total_attributions"].shape == (50,)
    assert r100["tabular_attributions"].shape == (89,)

    # Repeat-run determinism
    assert np.allclose(r100["event_total_attributions"], r100_rep["event_total_attributions"], atol=1e-7)
    assert np.allclose(r100["tabular_attributions"], r100_rep["tabular_attributions"], atol=1e-7)

    # Padding corruption invariance & mask boundary
    corrupted = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}
    corrupted["event_ids"][6:] = 2
    corrupted["cont_feats"][6:] = 5.0
    r_corr = exp.attribute(corrupted, n_steps=50, baseline_type="train_reference", target_space="logit")
    assert float(np.max(np.abs(r_corr["event_total_attributions"][6:]))) == 0.0
    assert np.allclose(r50["event_total_attributions"][:6], r_corr["event_total_attributions"][:6], atol=1e-6)

    # Event-level explainer prefix boundary & honest scope labeling
    ev_res = explain_sequence_events_ig(exp, sample, n_steps=50, baseline_type="train_reference")
    assert ev_res["prefix_length"] == 6
    assert len(ev_res["events"]) == 6
    assert "not hybrid" in ev_res["explanation_scope"].lower()
    assert "causal" in ev_res["limitations"].lower()

    # Invalid inputs and corrupt checkpoint safety
    bad_missing = dict(sample)
    bad_missing.pop("cont_feats")
    with pytest.raises(ValueError, match="cont_feats"):
        exp.attribute(bad_missing)

    bad_dim = dict(sample)
    bad_dim["tabular"] = torch.zeros(12, dtype=torch.float32)
    with pytest.raises(ValueError, match="dimension mismatch"):
        exp.attribute(bad_dim)

    bad_nan = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}
    bad_nan["tabular"][0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        exp.attribute(bad_nan)

    empty_ckpt = tmp_path / "empty.pt"
    empty_ckpt.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        IntegratedGradientsEASPExplainer(checkpoint_path=empty_ckpt)

    part_ckpt = tmp_path / "model.pt.part"
    part_ckpt.write_bytes(b"abc")
    with pytest.raises(ValueError, match="partial/temporary"):
        IntegratedGradientsEASPExplainer(checkpoint_path=part_ckpt)


def test_easp_ig_legacy_checkpoint_and_deliverables() -> None:
    import json

    from src.explainability.integrated_gradients import IntegratedGradientsEASPExplainer

    legacy_ckpt = PROJECT_ROOT / "checkpoints" / "proposed" / "easp_net.pt"
    if legacy_ckpt.exists():
        exp_v1 = IntegratedGradientsEASPExplainer(checkpoint_path=legacy_ckpt, model_identifier="easp_net_v1")
        assert len(exp_v1.feature_names) == 62
        s1 = _make_synthetic_easp_sample(62, k_eff=4, seed=11)
        out1 = exp_v1.attribute(s1, n_steps=50, baseline_type="padding_aware_median", target_space="logit")
        assert out1["completeness_abs_error"] < 5e-2
        assert out1["k_eff"] == 4

    ig_dir = PROJECT_ROOT / "results" / "explainability" / "easp_net"
    for fname in (
        "phase1_architecture_inspection.md",
        "baseline_comparison.md",
        "prefix_comparison_report.md",
        "prefix_comparison_summary.json",
        "ig_validation_report.md",
        "ig_validation_report.json",
        "individual_sequence_report.md",
        "event_attribution_timeline.png",
        "event_pos_vs_neg_contributions.png",
        "prefix_progression_ig_comparison.png",
        "feature_level_ig_attributions.png",
    ):
        assert (ig_dir / fname).exists(), f"Missing EASP-Net IG deliverable: {fname}"

    val_data = json.loads((ig_dir / "ig_validation_report.json").read_text(encoding="utf-8"))
    assert val_data["all_checks_passed"] is True
    assert val_data["validation_split_only"] is True
    by_step = {int(row["steps"]): row for row in val_data["step_completeness_table"]}
    assert by_step[50]["mean_completeness_abs_error"] < 1e-3
    assert by_step[100]["mean_completeness_abs_error"] < 1e-3
    assert by_step[200]["mean_completeness_abs_error"] < 1e-3


def test_hybrid_explainer_fusion_completeness_prefix_and_validation(tmp_path: Path) -> None:
    import json
    import numpy as np
    import pandas as pd
    import pytest
    import torch
    from scipy.special import expit, logit

    from src.explainability.hybrid_explainer import (
        HybridEASP_LGBMExplainer,
        analyze_hybrid_prefix_progression,
        explain_hybrid_prediction,
    )

    synth_stats = {
        "tabular_mean": np.zeros(89, dtype=np.float32),
        "tabular_median": np.zeros(89, dtype=np.float32),
        "cont_median": np.array([4.5, 0.0, 2.0, 0.7], dtype=np.float32),
    }
    eng = HybridEASP_LGBMExplainer(train_stats=synth_stats)
    assert eng.n_features == 89
    assert abs(eng.w_easp - 0.15) < 1e-9
    assert abs(eng.w_lgbm - 0.85) < 1e-9

    rng = np.random.default_rng(19)
    x_raw = rng.normal(0.0, 1.0, size=(1, 89)).astype(np.float32)
    sample = _make_synthetic_easp_sample(89, k_eff=6, seed=19)
    sample.pop("tabular")  # Test exact scaler pipeline raw -> scaled conversion

    r50 = explain_hybrid_prediction(
        sequence_sample=sample,
        prefix_len=6,
        tabular_unscaled=x_raw,
        explainer=eng,
        n_steps=50,
        baseline_type="train_reference",
    )
    r100 = eng.explain_hybrid_prediction(
        sequence_sample=sample,
        prefix_len=6,
        tabular_unscaled=x_raw,
        n_steps=100,
        baseline_type="train_reference",
    )
    r100_rep = eng.explain_hybrid_prediction(
        sequence_sample=sample,
        prefix_len=6,
        tabular_unscaled=x_raw,
        n_steps=100,
        baseline_type="train_reference",
    )

    # 1. Exact log-odds fusion formula verification
    p_e = r50["easp_net_probability"]
    p_l = r50["lightgbm_probability"]
    expected_hyb = float(expit(0.15 * logit(np.clip(p_e, 1e-6, 1 - 1e-6)) + 0.85 * logit(np.clip(p_l, 1e-6, 1 - 1e-6))))
    assert abs(r50["hybrid_probability"] - expected_hyb) < 2e-6

    # 2. Completeness & 2-player probability Shapley identity
    assert r50["completeness"]["hybrid_logit_completeness_abs_error"] < 1e-3
    assert r100["completeness"]["hybrid_logit_completeness_abs_error"] < 5e-4
    cc = r100["component_contributions"]
    p_delta = r100["hybrid_probability"] - r100["baselines"]["hybrid_baseline_probability"]
    assert abs((cc["easp_net_prob_shapley"] + cc["lightgbm_prob_shapley"]) - p_delta) < 1e-5

    # 3. Feature & event consistency (exact 89 schema order & component sum)
    assert len(r100["all_feature_attributions"]) == 89
    assert [d["feature"] for d in r100["all_feature_attributions"]] == eng.feature_names
    for d in r100["all_feature_attributions"]:
        assert abs((d["easp_component_attribution"] + d["lgbm_component_attribution"]) - d["hybrid_attribution"]) < 2e-6
    assert len(r100["events"]) == 6
    assert r100["prefix_length"] == 6

    # 4. Determinism & permuted DataFrame invariance
    assert np.allclose(r100["raw_vectors"]["hybrid_event_attributions"], r100_rep["raw_vectors"]["hybrid_event_attributions"], atol=1e-7)
    assert np.allclose(r100["raw_vectors"]["hybrid_feature_attributions"], r100_rep["raw_vectors"]["hybrid_feature_attributions"], atol=1e-7)
    df_rev = pd.DataFrame(x_raw, columns=eng.feature_names)[list(reversed(eng.feature_names))]
    r_df = eng.explain_hybrid_prediction(sample, prefix_len=6, tabular_unscaled=df_rev, n_steps=100, baseline_type="train_reference")
    assert np.allclose(r100["raw_vectors"]["hybrid_feature_attributions"], r_df["raw_vectors"]["hybrid_feature_attributions"], atol=1e-6)

    # 5. Padding invariance & future-event isolation when truncated via prefix_len
    sample_future = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}
    sample_future["event_ids"][4:6] = 2
    sample_future["cont_feats"][4:6] = 8.0
    r_cut_orig = eng.explain_hybrid_prediction(sample, prefix_len=4, tabular_unscaled=x_raw, n_steps=50)
    r_cut_mut = eng.explain_hybrid_prediction(sample_future, prefix_len=4, tabular_unscaled=x_raw, n_steps=50)
    assert abs(r_cut_orig["hybrid_probability"] - r_cut_mut["hybrid_probability"]) < 1e-9
    assert np.allclose(r_cut_orig["raw_vectors"]["hybrid_event_attributions"], r_cut_mut["raw_vectors"]["hybrid_event_attributions"], atol=1e-7)

    # 6. Prefix progression across stages
    stage_inputs = {
        0.2: (sample, x_raw),
        0.8: (sample, x_raw),
    }
    # Use prefix_len 2 and 6 explicitly
    s_20 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}
    s_20["mask"][2:] = False
    s_20["prefix_len"] = torch.tensor(2, dtype=torch.long)
    s_80 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}
    s_80["prefix_len"] = torch.tensor(6, dtype=torch.long)
    prog = analyze_hybrid_prefix_progression(eng, {0.2: (s_20, x_raw), 0.8: (s_80, x_raw)}, session_id="synth_1", true_target=1, n_steps=50)
    assert len(prog["stages"]) == 2
    assert prog["stages"][0]["prefix_length"] == 2
    assert prog["stages"][1]["prefix_length"] == 6

    # 7. Invalid inputs & checkpoint integrity
    with pytest.raises(ValueError, match="Fusion weight"):
        HybridEASP_LGBMExplainer(w_easp=1.2, train_stats=synth_stats)

    with pytest.raises(ValueError, match="prefix_len"):
        eng.explain_hybrid_prediction(sample, prefix_len=0, tabular_unscaled=x_raw)

    bad_seq = dict(sample)
    bad_seq.pop("brand_ids")
    with pytest.raises(ValueError, match="brand_ids"):
        eng.explain_hybrid_prediction(bad_seq, prefix_len=4, tabular_unscaled=x_raw)

    bad_x = x_raw.copy()
    bad_x[0, 3] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        eng.explain_hybrid_prediction(sample, prefix_len=4, tabular_unscaled=bad_x)

    part_ckpt = tmp_path / "lgbm.joblib.part"
    part_ckpt.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="partial"):
        HybridEASP_LGBMExplainer(lgbm_checkpoint_path=part_ckpt, train_stats=synth_stats)

    # 8. Verify all Hybrid Phase 1-7 deliverables and passing validation JSON
    hyb_dir = PROJECT_ROOT / "results" / "explainability" / "hybrid"
    for fname in (
        "hybrid_architecture_inspection.md",
        "hybrid_validation_report.md",
        "hybrid_validation_report.json",
        "global_hybrid_report.md",
        "global_hybrid_summary.json",
        "hybrid_prefix_progression_report.md",
        "hybrid_prefix_progression_summary.json",
        "individual_hybrid_report.md",
        "individual_hybrid_explanation.json",
        "hybrid_explanation_architecture.png",
        "global_hybrid_feature_importance.png",
        "hybrid_prediction_waterfall.png",
        "hybrid_event_attribution_timeline.png",
        "easp_vs_lgbm_contribution_comparison.png",
        "hybrid_prefix_progression_explanation.png",
        "hybrid_pos_vs_neg_contributions.png",
    ):
        assert (hyb_dir / fname).exists(), f"Missing hybrid deliverable: {fname}"

    val_rep = json.loads((hyb_dir / "hybrid_validation_report.json").read_text(encoding="utf-8"))
    assert val_rep["all_checks_passed"] is True
    assert val_rep["validation_split_only"] is True
    assert val_rep["max_prediction_reconstruction_error"] < 1e-6


def test_phase11_baseline_compatibility_shapley_and_deliverables() -> None:
    import json
    import numpy as np
    import torch

    from src.explainability.baseline_compatibility import (
        compute_batched_hybrid_attributions,
        cosine_sim,
        safe_spearman,
    )
    from src.explainability.global_stability import _compare_rankings, _global_ranking
    from src.explainability.hybrid_explainer import HybridEASP_LGBMExplainer
    from src.explainability.robustness_validator import validate_probability_shapley_decomposition

    # 1. Stability metric math correctness
    v = np.array([1.0, -2.0, 3.0, 0.5], dtype=np.float64)
    assert abs(cosine_sim(v, 2.0 * v) - 1.0) < 1e-12
    assert abs(cosine_sim(v, -v) + 1.0) < 1e-12
    assert abs(safe_spearman(v, 3.0 * v + 1.0) - 1.0) < 1e-12

    fnames = ["f0", "f1", "f2", "f3", "f4"]
    r1 = _global_ranking(np.array([[5.0, 4.0, 3.0, 2.0, 1.0]]), fnames)
    r2 = _global_ranking(np.array([[5.0, 4.0, 3.0, 2.0, 1.0]]), fnames)
    cmp_eq = _compare_rankings(r1, r2, fnames)
    assert cmp_eq["top5_overlap_count"] == 5
    assert abs(cmp_eq["spearman_rank_corr"] - 1.0) < 1e-12

    # 2. Batched vs Single-Sample Consistency, Determinism, & Shared Reference Validity
    synth_stats = {
        "tabular_mean": np.zeros(89, dtype=np.float32),
        "tabular_median": np.zeros(89, dtype=np.float32),
        "cont_median": np.array([4.5, 0.0, 2.0, 0.7], dtype=np.float32),
    }
    eng = HybridEASP_LGBMExplainer(train_stats=synth_stats)

    s1 = _make_synthetic_easp_sample(89, k_eff=5, seed=31)
    s2 = _make_synthetic_easp_sample(89, k_eff=3, seed=32)
    rng = np.random.default_rng(31)
    X_raw_2 = rng.normal(0.0, 0.8, size=(2, 89)).astype(np.float32)

    # Convert X_raw_2 into exact scaled tensors matching HybridEASP_LGBMExplainer
    _, sc0 = eng._prepare_tabular_pair(X_raw_2[0:1], None)
    _, sc1 = eng._prepare_tabular_pair(X_raw_2[1:2], None)
    s1["tabular"] = torch.from_numpy(sc0[0])
    s2["tabular"] = torch.from_numpy(sc1[0])

    batch_ten = {
        k: torch.stack([s1[k], s2[k]], dim=0)
        for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask", "tabular", "prefix_len")
    }
    b_res = compute_batched_hybrid_attributions(eng, batch_ten, X_raw_2, n_steps=50, baseline_type="train_reference")
    b_rep = compute_batched_hybrid_attributions(eng, batch_ten, X_raw_2, n_steps=50, baseline_type="train_reference")
    assert np.allclose(b_res["hybrid_feature_attributions"], b_rep["hybrid_feature_attributions"], atol=1e-7)
    assert float(np.max(b_res["completeness_logit_errors"])) < 1e-3

    # Compare against single-sample engine
    single_0 = eng.explain_hybrid_prediction(s1, prefix_len=5, tabular_unscaled=X_raw_2[0:1], n_steps=50, baseline_type="train_reference")
    assert abs(float(b_res["p_hyb"][0]) - single_0["hybrid_probability"]) < 2e-6
    assert np.allclose(b_res["hybrid_feature_attributions"][0], single_0["raw_vectors"]["hybrid_feature_attributions"], atol=1e-5)
    assert np.allclose(b_res["hybrid_event_attributions"][0, :5], single_0["raw_vectors"]["hybrid_event_attributions"], atol=1e-5)
    assert float(np.max(np.abs(b_res["hybrid_event_attributions"][0, 5:]))) == 0.0

    # Shared customer reference test
    shared_ref_synth = {"sequence_sample": s2, "tabular_unscaled": X_raw_2[1:2]}
    b_shared = compute_batched_hybrid_attributions(
        eng, batch_ten, X_raw_2, n_steps=50, baseline_type="shared_customer_ref", shared_ref=shared_ref_synth
    )
    assert float(np.max(b_shared["completeness_logit_errors"])) < 1e-3
    assert abs(float(b_shared["p_hyb"][1]) - float(b_shared["p0_hyb"][1])) < 1e-6  # ref explaining itself -> 0 delta

    # 3. Two-player Probability Shapley Validator + Clipped Edge Cases
    shap_chk = validate_probability_shapley_decomposition(
        w_easp=eng.w_easp,
        w_lgbm=eng.w_lgbm,
        l_easp_arr=b_res["l_easp"],
        l_lgb_arr=b_res["l_lgb"],
        b_easp_arr=b_res["b_easp_logit"],
        phi0_lgb=float(b_res["phi0_lgb"]),
        p_hyb_ref=b_res["p_hyb"],
    )
    assert shap_chk["max_additivity_error"] < 1e-12
    assert shap_chk["all_edge_cases_valid"] is True

    # 4. Verify all 14 Phase 11 deliverables exist on disk
    rob_dir = PROJECT_ROOT / "results" / "explainability" / "robustness"
    for fname in (
        "baseline_compatibility_report.md",
        "baseline_compatibility_summary.json",
        "explanation_robustness_report.md",
        "explanation_robustness_summary.json",
        "global_stability_report.md",
        "prefix_stability_report.md",
        "hybrid_robustness_validation.json",
        "baseline_comparison.png",
        "attribution_stability_by_steps.png",
        "attribution_stability_by_baseline.png",
        "global_feature_rank_stability.png",
        "prefix_explanation_stability.png",
        "event_attribution_stability.png",
        "hybrid_prediction_reconstruction.png",
    ):
        assert (rob_dir / fname).exists(), f"Missing Phase 11 robustness deliverable: {fname}"


def test_phase12_phase10_explainability_stacker_ensemble_and_deliverables(tmp_path: Path) -> None:
    import json
    import numpy as np
    import pandas as pd
    import pytest
    import torch

    from src.explainability.phase10.architecture_inspector import inspect_phase10_architectures
    from src.explainability.phase10.champion_selector import evaluate_and_select_champions
    from src.explainability.phase10.ensemble_explainer import Phase10EnsembleExplainer
    from src.explainability.phase10.phase10_explainer import (
        Phase10ArtifactBundle,
        align_and_validate_v3_features,
    )
    from src.explainability.phase10.stacking_explainer import Phase10StackingExplainer
    from src.explainability.shap_explainer import load_checkpoint_safely

    # 1. Champion Selector & Architecture Inspector Verification
    champ = evaluate_and_select_champions(out_dir=None)
    assert champ["primary_explainability_champion"] == "stack_oof_lr"
    assert champ["co_champion_ensemble"] == "ens_easp_lgb_xgb"
    arch = inspect_phase10_architectures(out_dir=None)
    assert arch["schema_v3"]["n_features"] == 125

    # 2. Strict 125-feature v3 validation (rejects v2 89-dim, extra, missing, NaN, Inf, partial)
    rng = np.random.default_rng(77)
    X_125 = rng.normal(0.0, 0.7, size=(2, 125)).astype(np.float32)

    synth_stats_125 = {
        "tabular_mean": np.zeros(125, dtype=np.float32),
        "tabular_median": np.zeros(125, dtype=np.float32),
        "cont_median": np.array([4.5, 0.0, 2.0, 0.7], dtype=np.float32),
    }
    bundle = Phase10ArtifactBundle(train_stats=synth_stats_125, prob_bg_X=X_125, train_mean_log1p_k=1.8)
    fnames = bundle.feature_names
    assert len(fnames) == 125

    with pytest.raises(ValueError, match="125"):
        align_and_validate_v3_features(np.zeros((1, 89), dtype=np.float32), fnames)

    bad_dict = {c: 0.0 for c in fnames[:-1]}
    with pytest.raises(ValueError, match="Missing required v3 features"):
        align_and_validate_v3_features(bad_dict, fnames)

    extra_df = pd.DataFrame(X_125, columns=fnames)
    extra_df["completion_ratio"] = 0.4
    with pytest.raises(ValueError, match="Unexpected"):
        align_and_validate_v3_features(extra_df, fnames, reject_unexpected_cols=True)

    nan_X = X_125.copy()
    nan_X[0, 5] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        align_and_validate_v3_features(nan_X, fnames)

    part_p = tmp_path / "p10_tmp.joblib.part"
    part_p.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="partial"):
        load_checkpoint_safely(part_p, expected_n_features=125)

    # 3. Stacking & Ensemble Completeness, Fusion, Determinism, Padding & Truncation Isolation
    stack_exp = Phase10StackingExplainer(bundle)
    ens_exp = Phase10EnsembleExplainer(bundle)

    s1 = _make_synthetic_easp_sample(125, k_eff=6, seed=71)
    s2 = _make_synthetic_easp_sample(125, k_eff=3, seed=72)
    b_seq = {
        k: torch.stack([s1[k], s2[k]], dim=0)
        for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask")
    }

    sr1 = stack_exp.explain_batch(b_seq, X_125, stages=["60%", "20%"], n_steps=50)
    sr2 = stack_exp.explain_batch(b_seq, X_125, stages=["60%", "20%"], n_steps=50)
    assert np.allclose(sr1["feature_attributions"], sr2["feature_attributions"], atol=1e-7)
    assert float(np.max(sr1["completeness_logit_errors"])) < 5e-4
    meta_err = float(np.max(np.abs((sr1["l0_stack"] + sr1["meta_contributions"].sum(axis=1)) - sr1["l_stack_lr"])))
    assert meta_err < 1e-12

    er1 = ens_exp.explain_batch(b_seq, X_125, n_steps=50)
    assert float(np.max(er1["prob_completeness_errors"])) < 1e-3
    cp = er1["component_probs"]
    assert np.allclose(er1["p_ens"], 0.20 * cp["easp_v3"] + 0.40 * cp["lgbm_v3"] + 0.40 * cp["xgb_v3"], atol=1e-12)

    # Padding & future-event truncation check
    b_future = {k: v.clone() for k, v in b_seq.items()}
    b_future["event_ids"][0, 4:] = 2
    b_future["cont_feats"][0, 4:, :] = 9.0
    t_a = stack_exp.explain_batch(b_seq, X_125, stages=["60%", "20%"], prefix_lens=np.array([4, 3]), n_steps=50)
    t_b = stack_exp.explain_batch(b_future, X_125, stages=["60%", "20%"], prefix_lens=np.array([4, 3]), n_steps=50)
    assert np.allclose(t_a["event_attributions"], t_b["event_attributions"], atol=1e-7)
    assert float(np.max(np.abs(t_a["event_attributions"][0, 4:]))) == 0.0

    # Local structured formatting
    loc_s = stack_exp.explain_local(
        {k: b_seq[k][0:1] for k in b_seq}, X_125[0:1], stage="60%", session_id="synth_p10", n_steps=50
    )
    assert loc_s["model_identifier"] == "stack_oof_lr"
    assert loc_s["observed_events_count"] == 6
    assert len(loc_s["top_five_positive_contributors"]) <= 5

    # 4. Verify all Phase 12 deliverables & validation status
    p10_dir = PROJECT_ROOT / "results" / "explainability" / "phase10"
    for fname in (
        "champion_selection_report.md",
        "architecture_inspection.md",
        "phase10_local_explanations.json",
        "phase10_global_explanations.json",
        "phase10_prefix_analysis.json",
        "phase10_validation_report.md",
        "phase10_validation_summary.json",
        "champion_model_comparison.png",
        "global_feature_importance.png",
        "local_prediction_waterfall.png",
        "event_attribution_timeline.png",
        "prefix_progression_explanation.png",
        "ensemble_component_contributions.png",
        "stacking_meta_learner_explanation.png",
        "attribution_stability.png",
    ):
        assert (p10_dir / fname).exists(), f"Missing Phase 12 deliverable: {fname}"

    vsum = json.loads((p10_dir / "phase10_validation_summary.json").read_text(encoding="utf-8"))
    assert vsum["has_failures"] is False
