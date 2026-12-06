"""Phase 11.7: Independent Probability Shapley Verification & Scientific Audit Verdict."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logit

from src.explainability.baseline_compatibility import ROBUST_OUT_DIR
from src.explainability.hybrid_explainer import compute_two_player_prob_shapley


def validate_probability_shapley_decomposition(
    w_easp: float,
    w_lgbm: float,
    l_easp_arr: np.ndarray,
    l_lgb_arr: np.ndarray,
    b_easp_arr: np.ndarray,
    phi0_lgb: float,
    p_hyb_ref: np.ndarray,
) -> dict[str, Any]:
    """Independently verify 2-player probability Shapley additivity across N samples + extreme edge cases."""
    n = len(p_hyb_ref)
    additivity_errs = np.zeros(n, dtype=np.float64)
    recon_errs = np.zeros(n, dtype=np.float64)
    p_shap_easp = np.zeros(n, dtype=np.float64)
    p_shap_lgbm = np.zeros(n, dtype=np.float64)

    for i in range(n):
        pe_clip = float(np.clip(expit(l_easp_arr[i]), 1e-6, 1.0 - 1e-6))
        pl_clip = float(np.clip(expit(l_lgb_arr[i]), 1e-6, 1.0 - 1e-6))
        le_c = float(logit(pe_clip))
        ll_c = float(logit(pl_clip))

        be_clip = float(np.clip(expit(b_easp_arr[i]), 1e-6, 1.0 - 1e-6))
        bl_clip = float(np.clip(expit(phi0_lgb), 1e-6, 1.0 - 1e-6))
        be_c = float(logit(be_clip))
        bl_c = float(logit(bl_clip))

        p00 = float(expit(w_easp * be_c + w_lgbm * bl_c))
        p10 = float(expit(w_easp * le_c + w_lgbm * bl_c))
        p01 = float(expit(w_easp * be_c + w_lgbm * ll_c))
        p11 = float(expit(w_easp * le_c + w_lgbm * ll_c))

        se, sl = compute_two_player_prob_shapley(w_easp, w_lgbm, le_c, ll_c, be_c, bl_c)
        p_shap_easp[i] = se
        p_shap_lgbm[i] = sl
        additivity_errs[i] = abs((se + sl) - (p11 - p00))
        recon_errs[i] = abs(p11 - float(p_hyb_ref[i]))

    # Explicit clipping & boundary edge cases
    edge_pairs = [
        ("near_zero_both", 1e-12, 1e-12),
        ("near_one_both", 1.0 - 1e-12, 1.0 - 1e-12),
        ("disagreement_low_high", 1e-9, 1.0 - 1e-4),
        ("disagreement_high_low", 1.0 - 1e-4, 1e-9),
        ("exact_boundary_clip", 1e-6, 1.0 - 1e-6),
        ("balanced_05", 0.5, 0.5),
    ]
    edge_results: list[dict[str, Any]] = []
    for name, pe_raw, pl_raw in edge_pairs:
        pe_c = float(np.clip(pe_raw, 1e-6, 1.0 - 1e-6))
        pl_c = float(np.clip(pl_raw, 1e-6, 1.0 - 1e-6))
        le_c, ll_c = float(logit(pe_c)), float(logit(pl_c))
        b_e, b_l = -2.9, float(phi0_lgb)
        p00 = float(expit(w_easp * b_e + w_lgbm * b_l))
        p11 = float(expit(w_easp * le_c + w_lgbm * ll_c))
        se, sl = compute_two_player_prob_shapley(w_easp, w_lgbm, le_c, ll_c, b_e, b_l)
        err = abs((se + sl) - (p11 - p00))
        edge_results.append({
            "case": name,
            "raw_probs": [pe_raw, pl_raw],
            "clipped_probs": [pe_c, pl_c],
            "p_hybrid": round(p11, 8),
            "shapley_easp": round(se, 8),
            "shapley_lgbm": round(sl, 8),
            "additivity_error": float(err),
            "finite": bool(np.isfinite(se) and np.isfinite(sl) and np.isfinite(p11)),
        })

    return {
        "n_samples_verified": n,
        "weights_verified": {"w_easp": w_easp, "w_lgbm": w_lgbm, "sum": float(w_easp + w_lgbm)},
        "max_additivity_error": float(np.max(additivity_errs)),
        "mean_additivity_error": float(np.mean(additivity_errs)),
        "max_prob_reconstruction_error": float(np.max(recon_errs)),
        "mean_abs_easp_prob_shapley": float(np.mean(np.abs(p_shap_easp))),
        "mean_abs_lgbm_prob_shapley": float(np.mean(np.abs(p_shap_lgbm))),
        "edge_cases": edge_results,
        "all_edge_cases_valid": bool(all(r["finite"] and r["additivity_error"] < 1e-12 for r in edge_results)),
    }


def compile_phase11_validation_verdict(
    baseline_summary: dict[str, Any],
    robust_summary: dict[str, Any],
    prefix_summary: dict[str, Any],
    global_summary: dict[str, Any],
    shapley_summary: dict[str, Any],
    out_dir: Path | str = ROBUST_OUT_DIR,
) -> dict[str, Any]:
    """Assemble explicit PASS / WARNING / FAIL / NOT EVALUATED scientific audit matrix."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sm_map = {m["steps"]: m for m in robust_summary["step_metrics"]}
    st50 = robust_summary["step_stability"]["50_vs_200"]
    st100 = robust_summary["step_stability"]["100_vs_200"]
    sh_base = robust_summary["baseline_stability"]["shared_customer_ref_vs_train_reference"]
    zero_base = robust_summary["baseline_stability"]["zero_vs_train_reference"]

    easp_gap = baseline_summary["native_baseline_gap"]["easp_train_ref_vs_empirical_logit_gap"]
    hyb_gap = baseline_summary["native_baseline_gap"]["weighted_hybrid_intercept_gap_vs_empirical"]
    sh_cos = baseline_summary["shared_customer_reference"]["feature_cos_vs_native_mean"]

    findings: dict[str, dict[str, Any]] = {}

    findings["prediction_reconstruction"] = {
        "status": "PASS" if (
            shapley_summary["max_prob_reconstruction_error"] < 1e-6
            and sm_map[100]["prob_reconstruction_error"]["max"] < 5e-5
            and sm_map[200]["prob_reconstruction_error"]["max"] < 1e-5
        ) else "FAIL",
        "evidence": (
            f"direct fusion max err = {shapley_summary['max_prob_reconstruction_error']:.3e}; "
            f"attribution prob recon @100 mean/max = {sm_map[100]['prob_reconstruction_error']['mean']:.3e}/{sm_map[100]['prob_reconstruction_error']['max']:.3e}; "
            f"@200 max = {sm_map[200]['prob_reconstruction_error']['max']:.3e}"
        ),
    }
    findings["attribution_completeness_1000_samples"] = {
        "status": "PASS" if (sm_map[50]["completeness_logit_error"]["mean"] < 1e-3 and sm_map[100]["completeness_logit_error"]["mean"] < 5e-4) else "FAIL",
        "evidence": (
            f"mean/max logit err: 50={sm_map[50]['completeness_logit_error']['mean']:.2e}/{sm_map[50]['completeness_logit_error']['max']:.2e}; "
            f"100={sm_map[100]['completeness_logit_error']['mean']:.2e}/{sm_map[100]['completeness_logit_error']['max']:.2e}; "
            f"200={sm_map[200]['completeness_logit_error']['mean']:.2e}/{sm_map[200]['completeness_logit_error']['max']:.2e}"
        ),
    }
    findings["determinism"] = {
        "status": "PASS" if robust_summary["determinism_max_diff_n64"] < 1e-7 else "FAIL",
        "evidence": f"repeat-run max diff (n=64) = {robust_summary['determinism_max_diff_n64']:.3e}",
    }
    findings["step_convergence_stability"] = {
        "status": "PASS" if (st100["feature_cosine"]["mean"] > 0.999 and st100["event_cosine"]["mean"] > 0.995) else "WARNING",
        "evidence": (
            f"100 vs 200 mean/min: feat cos={st100['feature_cosine']['mean']:.6f} ({st100['feature_cosine']['min']:.4f}), "
            f"event cos={st100['event_cosine']['mean']:.6f} ({st100['event_cosine']['min']:.4f})"
        ),
    }
    # Native baseline intercept differs on EASP-Net (point train_reference vs population expectation), though LightGBM weight=0.85 keeps net hybrid gap modest -> WARNING
    findings["native_baseline_comparability"] = {
        "status": "WARNING" if easp_gap > 0.15 else "PASS",
        "evidence": (
            f"EASP-Net point train_reference differs from empirical train logit mean by {easp_gap:.3f} logits "
            f"(net weighted hybrid intercept gap = {hyb_gap:.3f} logits); shared-customer reference gives mean feat cos = {sh_cos:.4f}"
        ),
    }
    findings["baseline_sensitivity_shared_ref"] = {
        "status": "PASS" if sh_base["feature_cosine"]["mean"] >= 0.90 else ("WARNING" if sh_base["feature_cosine"]["mean"] >= 0.70 else "FAIL"),
        "evidence": (
            f"shared_customer_ref vs native: feat cos mean={sh_base['feature_cosine']['mean']:.4f} "
            f"(min={sh_base['feature_cosine']['min']:.4f}), event cos mean={sh_base['event_cosine']['mean']:.4f}; "
            f"zero vs native: feat cos mean={zero_base['feature_cosine']['mean']:.4f}"
        ),
    }
    findings["prefix_truncation_no_future_leakage"] = {
        "status": "PASS" if prefix_summary["max_truncation_future_leakage_diff"] < 1e-7 else "FAIL",
        "evidence": f"max event diff under truncated 80%->20% futures = {prefix_summary['max_truncation_future_leakage_diff']:.3e}",
    }
    sh_rho = global_summary["comparisons"]["split_half_A_vs_B"]["spearman_rank_corr"]
    st20_80 = global_summary["comparisons"]["stage_20_vs_80"]["spearman_rank_corr"]
    findings["global_rank_stability"] = {
        "status": "PASS" if sh_rho >= 0.90 else "WARNING",
        "evidence": f"split-half rho={sh_rho:.4f}; baseline-sensitive features identified={len(global_summary['baseline_sensitive'])}; stage 20% vs 80% rho={st20_80:.4f}",
    }
    findings["two_player_prob_shapley"] = {
        "status": "PASS" if (shapley_summary["max_additivity_error"] < 1e-12 and shapley_summary["all_edge_cases_valid"]) else "FAIL",
        "evidence": f"max additivity err={shapley_summary['max_additivity_error']:.3e} (n={shapley_summary['n_samples_verified']}), edge cases valid={shapley_summary['all_edge_cases_valid']}",
    }

    has_fail = any(v["status"] == "FAIL" for v in findings.values())
    verdict = {
        "phase": "Phase 11: Unified Baseline Compatibility & Explanation Robustness Audit",
        "overall_status": "FAIL" if has_fail else "PASS_WITH_SCIENTIFIC_CAVEATS",
        "has_failures": has_fail,
        "findings": findings,
        "shapley_validation": shapley_summary,
    }
    (out_path / "hybrid_robustness_validation.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict
