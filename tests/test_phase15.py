"""Phase 15 Unit & Integration Tests: Canonical Schema, Catalogue Adapter, Calibration, Monitoring & Deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.phase15.production_monitoring import MerchantOnboardingMonitor
from src.models.domain_invariant.catalogue_adapter import ALL_CATALOGUE_COLS, OptionalCatalogueAdapter
from src.models.domain_invariant.domain_calibrator import (
    DomainCalibrator,
    apply_prior_odds_shift,
    compute_calibration_metrics,
)
from src.models.domain_invariant.domain_invariant_model import DomainInvariantEASPNet
from src.models.domain_invariant.domain_trainer import assign_namespaced_user_folds
from src.models.domain_invariant.feature_adapter import DomainInvariantFeatureAdapter
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS, validate_canonical_schema


PROJECT_ROOT = Path(__file__).resolve().parents[1]
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def test_canonical_schema_83_and_no_approx_or_leakage() -> None:
    s = validate_canonical_schema()
    assert s["valid"] is True
    assert s["n_canonical_features"] == 83
    assert s["n_pure_behaviour_no_clock_features"] == 78
    assert s["n_excluded_approx_category"] == 11
    assert s["n_excluded_merchant_specific"] == 31


def test_feature_adapter_ordering_and_missing_rejection() -> None:
    rng = np.random.default_rng(1)
    df = pd.DataFrame({c: rng.normal(size=20).astype(np.float32) for c in CANONICAL_83_COLS})
    ad = DomainInvariantFeatureAdapter(include_clock_shortcuts=True).fit_scaler(df)
    X_raw = ad.extract_X(df[list(reversed(CANONICAL_83_COLS))])
    assert X_raw.shape == (20, 83)
    assert np.allclose(X_raw[:, 0], df[CANONICAL_83_COLS[0]].to_numpy(dtype=np.float32))

    df_bad = df.drop(columns=[CANONICAL_83_COLS[0]])
    with pytest.raises(ValueError):
        ad.extract_X(df_bad, allow_partial_missing=False)

    X_part = ad.extract_X(df_bad, allow_partial_missing=True, fill_missing_with_train_median=True)
    assert np.isfinite(X_part).all()


def test_catalogue_adapter_optionality_and_zero_gate_invariance() -> None:
    rng = np.random.default_rng(2)
    df = pd.DataFrame({c: rng.normal(size=10).astype(np.float32) for c in ALL_CATALOGUE_COLS})
    ca = OptionalCatalogueAdapter().fit(df)
    C_full, av_full = ca.transform(df, mode="full_catalogue", scaled=True)
    C_part, av_part = ca.transform(df, mode="category_only", scaled=True)
    C_unav, av_unav = ca.transform(df, mode="catalogue_unavailable", scaled=True)
    assert av_full[0, :3].tolist() == [1.0, 1.0, 1.0]
    assert av_part[0, :3].tolist() == [1.0, 0.0, 0.0]
    assert av_unav[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert np.all(C_unav == 0.0)

    # Neural invariance: when cat_avail_flags[:, :3] == 0, arbitrary values in cat_tabular must produce IDENTICAL logits
    torch.manual_seed(42)
    mod = DomainInvariantEASPNet(behav_dim=83, cat_dim=42, use_catalogue_adapter=True)
    mod.eval()
    ev = torch.tensor([[1, 2, 1, 0], [1, 1, 0, 0]], dtype=torch.long)
    cseq = torch.ones((2, 4, 2), dtype=torch.float32)
    msk = torch.tensor([[True, True, True, False], [True, True, False, False]])
    btab = torch.randn((2, 83))
    plen = torch.tensor([3.0, 2.0])
    zero_av = torch.zeros((2, 4))
    out1 = mod(ev, cseq, msk, btab, plen, torch.zeros((2, 42)), zero_av)
    out2 = mod(ev, cseq, msk, btab, plen, torch.randn((2, 42)) * 99.0, zero_av)
    assert torch.allclose(out1["logits"], out2["logits"], atol=1e-6)


def test_calibrator_isolation_and_prior_odds_shift() -> None:
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.06, size=1000)
    p_biased = np.clip(0.15 + 0.35 * y + rng.uniform(0.0, 0.1, size=1000), 0.01, 0.99)
    cal_m = np.arange(1000) < 500
    ev_m = ~cal_m
    pl = DomainCalibrator("platt").fit(p_biased[cal_m], y[cal_m])
    m_uncal = compute_calibration_metrics(y[ev_m], p_biased[ev_m])
    m_platt = compute_calibration_metrics(y[ev_m], pl.transform(p_biased[ev_m]))
    assert m_platt["ece"] < m_uncal["ece"]

    p_shifted = apply_prior_odds_shift(p_biased[ev_m], pi_source=0.20, pi_target=0.06)
    assert float(p_shifted.mean()) < float(p_biased[ev_m].mean())


def test_namespaced_user_folds_and_monitoring_alerts() -> None:
    folds = assign_namespaced_user_folds(["rees", "rr", "rees", "rr"], np.array([101, 101, 202, 202]), n_folds=5)
    assert len(folds) == 4
    # Same numeric user_id in different domains should not be forced into same bucket deterministically by naive mod
    rng = np.random.default_rng(5)
    df_ref = pd.DataFrame({c: rng.normal(size=200).astype(np.float32) for c in CANONICAL_83_COLS})
    p_ref = np.clip(rng.uniform(0.02, 0.25, size=200), 0.01, 0.99)
    mon = MerchantOnboardingMonitor("v15", df_ref, p_ref, ref_prevalence=float(p_ref.mean()))
    rep_ok = mon.evaluate_batch("clean_m", df_ref, p_pred=p_ref, y_true=rng.binomial(1, p_ref))
    assert rep_ok["governance_action"] == "SERVING_NOMINAL" or rep_ok["status"] in ("HEALTHY", "WARNING")
    rep_bad = mon.evaluate_batch("broken_m", df_ref.drop(columns=[CANONICAL_83_COLS[0]]))
    assert rep_bad["status"] == "CRITICAL"
    assert rep_bad["schema_compatible"] is False


def test_phase15_artifacts_and_validation_complete() -> None:
    val_sum = json.loads((P15_OUT_DIR / "phase15_validation.json").read_text(encoding="utf-8"))
    assert val_sum["all_passed"] is True
    assert val_sum["failed_checks"] == 0

    for fname in (
        "canonical_schema_report.json",
        "catalogue_adapter_report.json",
        "domain_model_comparison.json",
        "transfer_results.json",
        "joint_domain_results.json",
        "calibration_results.json",
        "missing_feature_robustness.json",
        "prefix_stage_results.json",
        "explainability_results.json",
        "monitoring_specification.json",
        "phase15_validation.json",
        "final_phase15_report.md",
        "chart_p15_independent_vs_joint_vs_transfer.png",
        "chart_p15_catalogue_adapter_impact.png",
        "chart_p15_calibration_domains.png",
        "chart_p15_missing_feature_robustness.png",
        "chart_p15_prefix_stage_retention.png",
        "chart_p15_explainability_and_shortcuts.png",
    ):
        assert (P15_OUT_DIR / fname).exists(), f"Missing Phase 15 artifact: {fname}"
