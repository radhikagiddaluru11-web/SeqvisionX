"""Phase 7: Scientific Validation Suite for Unified Hybrid `hybrid_easp_lgbm` Explainability."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

from src.explainability.hybrid_explainer import HybridEASP_LGBMExplainer
from src.optimization.common import OPT_FEAT_DIR, SEQ_DIR, load_v2_sequence_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 1.0 if na < 1e-12 and nb < 1e-12 else 0.0
    return float(np.dot(a, b) / (na * nb))


def load_validation_paired_samples(
    feat_cols: list[str],
    n_samples: int = 8,
    seed: int = 42,
    min_k: int = 4,
) -> list[dict[str, Any]]:
    """Load matched val sequence tensors + unscaled v2 tabular vectors (ZERO test data touched)."""
    tensors, meta = load_v2_sequence_tensors("val", feat_cols, max_seq_len=50, subsample_n=None, seed=seed)
    unscaled_df = pd.read_parquet(OPT_FEAT_DIR / "val_features_v2.parquet", columns=feat_cols)
    assert len(unscaled_df) == len(meta)

    lens = meta["prefix_len"].to_numpy(dtype=int)
    ratios = meta["completion_ratio"].to_numpy(dtype=float)
    targets = meta["target"].to_numpy(dtype=int)

    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for tgt in (1, 0):
        for r_target in (0.2, 0.4, 0.6, 0.8):
            pool = np.where((targets == tgt) & (np.abs(ratios - r_target) < 0.05) & (lens >= min_k))[0]
            if len(pool) > 0:
                picked.append(int(rng.choice(pool)))

    if len(picked) < n_samples:
        extra = np.where(lens >= min_k)[0]
        for idx in rng.choice(extra, size=n_samples - len(picked), replace=False):
            if int(idx) not in picked:
                picked.append(int(idx))

    picked = picked[:n_samples]
    samples: list[dict[str, Any]] = []
    X_unscaled_all = unscaled_df[feat_cols].to_numpy(dtype=np.float32)

    for idx in picked:
        seq_s = {
            k: tensors[k][idx].clone()
            for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask", "tabular", "prefix_len")
        }
        r_val = float(ratios[idx])
        samples.append({
            "val_row_index": int(idx),
            "session_id": str(meta["session_id"].iloc[idx]),
            "target": int(targets[idx]),
            "completion_ratio": r_val,
            "stage": f"{int(round(r_val * 100))}%",
            "prefix_len": int(lens[idx]),
            "sequence_sample": seq_s,
            "tabular_unscaled": X_unscaled_all[idx : idx + 1].copy(),
        })
    return samples


def validate_hybrid_explainer(
    explainer: HybridEASP_LGBMExplainer | None = None,
    out_dir: Path | str = PROJECT_ROOT / "results" / "explainability" / "hybrid",
    n_samples: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute 11 scientific validation checks including 50/100/200-step convergence & stability."""
    eng = explainer if explainer is not None else HybridEASP_LGBMExplainer()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    samples = load_validation_paired_samples(eng.feature_names, n_samples=n_samples, seed=seed, min_k=4)

    # 1. Hybrid Prediction Reconstruction & Fusion-Weight Consistency Check
    max_pred_recon_err = 0.0
    max_shapley_prob_err = 0.0
    max_comp_logit_sum_err = 0.0
    for item in samples:
        s = item["sequence_sample"]
        xr = item["tabular_unscaled"]
        pred = eng.predict_hybrid(s, tabular_unscaled=xr)

        # Independent forward pass check
        s_valid = eng.easp_explainer._validate_sample(pred["causal_sample"])
        with torch.no_grad():
            o = eng.easp_explainer.model(
                s_valid["event_ids"], s_valid["cat1_ids"], s_valid["cat2_ids"],
                s_valid["brand_ids"], s_valid["cont_feats"], s_valid["mask"],
                s_valid["tabular"], s_valid["prefix_len"].float(),
                tau=eng.easp_explainer.best_tau,
            )
            p_e = float(torch.sigmoid(o["logits"][0]).item())
        p_l = float(eng.lgbm_explainer.model.predict_proba(xr)[0, 1])
        p_ref = float(expit(eng.w_easp * logit(np.clip(p_e, 1e-6, 1 - 1e-6)) + eng.w_lgbm * logit(np.clip(p_l, 1e-6, 1 - 1e-6))))
        max_pred_recon_err = max(max_pred_recon_err, abs(pred["hybrid_probability"] - p_ref))

        exp50 = eng.explain_hybrid_prediction(s, tabular_unscaled=xr, n_steps=50, baseline_type="train_reference")
        cc = exp50["component_contributions"]
        delta_p_true = exp50["hybrid_probability"] - exp50["baselines"]["hybrid_baseline_probability"]
        max_shapley_prob_err = max(
            max_shapley_prob_err,
            abs((cc["easp_net_prob_shapley"] + cc["lightgbm_prob_shapley"]) - delta_p_true),
        )
        rv = exp50["raw_vectors"]
        w_sum_check = abs(float(np.sum(rv["hybrid_event_attributions"])) - eng.w_easp * float(np.sum(rv["easp_raw_event_attributions"])))
        f_sum_check = abs(
            float(np.sum(rv["hybrid_feature_attributions"]))
            - (eng.w_easp * float(np.sum(rv["easp_raw_feature_attributions"])) + eng.w_lgbm * float(np.sum(rv["lgbm_raw_shap_values"])))
        )
        max_comp_logit_sum_err = max(max_comp_logit_sum_err, w_sum_check, f_sum_check)

    # 2. Attribution Completeness & Stability at 50, 100, 200 Steps
    step_rows: list[dict[str, Any]] = []
    vecs_by_step: dict[int, list[np.ndarray]] = {}
    for steps in (50, 100, 200):
        abs_errs, rel_errs, prob_errs, lats = [], [], [], []
        step_vecs: list[np.ndarray] = []
        for item in samples:
            t0 = time.perf_counter()
            r = eng.explain_hybrid_prediction(
                item["sequence_sample"],
                tabular_unscaled=item["tabular_unscaled"],
                n_steps=steps,
                baseline_type="train_reference",
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            c = r["completeness"]
            abs_errs.append(float(c["hybrid_logit_completeness_abs_error"]))
            rel_errs.append(float(c["hybrid_logit_completeness_rel_error"]))
            prob_errs.append(float(c["hybrid_prob_reconstruction_error"]))
            rv = r["raw_vectors"]
            step_vecs.append(np.concatenate([rv["hybrid_event_attributions"], rv["hybrid_feature_attributions"]]))

        vecs_by_step[steps] = step_vecs
        step_rows.append({
            "steps": steps,
            "mean_completeness_error_logit": float(np.mean(abs_errs)),
            "max_completeness_error_logit": float(np.max(abs_errs)),
            "mean_relative_error": float(np.mean(rel_errs)),
            "max_prob_reconstruction_error": float(np.max(prob_errs)),
            "mean_prob_reconstruction_error": float(np.mean(prob_errs)),
            "mean_cpu_ms_per_sample": round(float(np.mean(lats)), 1),
        })

    stab_50_200 = float(np.mean([_cosine(a, b) for a, b in zip(vecs_by_step[50], vecs_by_step[200])]))
    stab_100_200 = float(np.mean([_cosine(a, b) for a, b in zip(vecs_by_step[100], vecs_by_step[200])]))

    # 3. Repeat-Run Determinism
    anchor = samples[0]
    a_seq, a_raw = anchor["sequence_sample"], anchor["tabular_unscaled"]
    r1 = eng.explain_hybrid_prediction(a_seq, tabular_unscaled=a_raw, n_steps=50, baseline_type="train_reference")
    r2 = eng.explain_hybrid_prediction(a_seq, tabular_unscaled=a_raw, n_steps=50, baseline_type="train_reference")
    det_diff = float(
        max(
            np.max(np.abs(r1["raw_vectors"]["hybrid_event_attributions"] - r2["raw_vectors"]["hybrid_event_attributions"])),
            np.max(np.abs(r1["raw_vectors"]["hybrid_feature_attributions"] - r2["raw_vectors"]["hybrid_feature_attributions"])),
        )
    )

    # 4. Feature-Order Preservation & No Forbidden Leakage Features
    schema_ordered = eng.feature_names == eng.easp_explainer.feature_names == eng.lgbm_explainer.feature_names
    no_completion_ratio = "completion_ratio" not in eng.feature_names
    df_perm = pd.DataFrame(a_raw, columns=eng.feature_names)[list(reversed(eng.feature_names))]
    r_perm = eng.explain_hybrid_prediction(a_seq, tabular_unscaled=df_perm, n_steps=50, baseline_type="train_reference")
    perm_align_diff = float(
        np.max(np.abs(r1["raw_vectors"]["hybrid_feature_attributions"] - r_perm["raw_vectors"]["hybrid_feature_attributions"]))
    )

    # 5. Padding Invariance, Attention Mask Correctness & No Future-Event Leakage
    k_eff = int(anchor["prefix_len"])
    corr_seq = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in a_seq.items()}
    if k_eff < 50:
        corr_seq["event_ids"][k_eff:] = 2
        corr_seq["cat1_ids"][k_eff:] = 4
        corr_seq["brand_ids"][k_eff:] = 15
        corr_seq["cont_feats"][k_eff:, :] = 7.5
    raw_ig_corr = eng.easp_explainer.attribute(corr_seq, n_steps=50, baseline_type="train_reference", target_space="logit")
    padded_tail_attr = float(np.max(np.abs(raw_ig_corr["event_total_attributions"][k_eff:]))) if k_eff < 50 else 0.0
    padded_attn_sum = float(np.sum(np.abs(raw_ig_corr["attention_weights"][k_eff:]))) if k_eff < 50 else 0.0
    r_corr = eng.explain_hybrid_prediction(corr_seq, tabular_unscaled=a_raw, n_steps=50, baseline_type="train_reference")
    valid_prefix_diff = float(
        np.max(np.abs(r1["raw_vectors"]["hybrid_event_attributions"][:k_eff] - r_corr["raw_vectors"]["hybrid_event_attributions"][:k_eff]))
    )

    # Strict prefix_len truncation check (simulating longer buffer masked down to k_trunc)
    k_trunc = max(1, k_eff - 1)
    future_buf = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in a_seq.items()}
    future_buf["event_ids"][k_trunc] = 2
    future_buf["cont_feats"][k_trunc, :] = 9.0
    r_trunc_a = eng.explain_hybrid_prediction(a_seq, prefix_len=k_trunc, tabular_unscaled=a_raw, n_steps=50, baseline_type="train_reference")
    r_trunc_b = eng.explain_hybrid_prediction(future_buf, prefix_len=k_trunc, tabular_unscaled=a_raw, n_steps=50, baseline_type="train_reference")
    future_leak_diff = float(
        max(
            np.max(np.abs(r_trunc_a["raw_vectors"]["hybrid_event_attributions"] - r_trunc_b["raw_vectors"]["hybrid_event_attributions"])),
            abs(r_trunc_a["hybrid_probability"] - r_trunc_b["hybrid_probability"]),
        )
    )

    # 6. Baseline Sensitivity (train_reference vs padding_aware_median vs zero)
    base_sens: dict[str, Any] = {}
    base_vecs: dict[str, np.ndarray] = {}
    for btype in ("train_reference", "padding_aware_median", "zero"):
        rb = eng.explain_hybrid_prediction(a_seq, tabular_unscaled=a_raw, n_steps=100, baseline_type=btype)
        base_sens[f"{btype}_completeness_abs"] = float(rb["completeness"]["hybrid_logit_completeness_abs_error"])
        base_sens[f"{btype}_baseline_prob"] = float(rb["baselines"]["hybrid_baseline_probability"])
        base_vecs[btype] = np.concatenate([rb["raw_vectors"]["hybrid_event_attributions"], rb["raw_vectors"]["hybrid_feature_attributions"]])
    base_sens["cosine_train_ref_vs_padding_aware"] = round(_cosine(base_vecs["train_reference"], base_vecs["padding_aware_median"]), 4)
    base_sens["cosine_zero_vs_padding_aware"] = round(_cosine(base_vecs["zero"], base_vecs["padding_aware_median"]), 4)

    # 7. Numerical Stability Check (extreme tabular outliers clipped to [-20, 20] + finite outputs)
    extreme_raw = a_raw.copy() * 1e4
    r_ext = eng.explain_hybrid_prediction(a_seq, tabular_unscaled=extreme_raw, n_steps=50, baseline_type="train_reference")
    numerical_stable = bool(
        np.isfinite(r_ext["hybrid_probability"])
        and np.all(np.isfinite(r_ext["raw_vectors"]["hybrid_event_attributions"]))
        and np.all(np.isfinite(r_ext["raw_vectors"]["hybrid_feature_attributions"]))
    )

    by_step = {row["steps"]: row for row in step_rows}
    checks = {
        "hybrid_prediction_reconstruction": bool(max_pred_recon_err < 1e-5),
        "attribution_completeness_50_100_200": bool(
            by_step[50]["mean_completeness_error_logit"] < 1e-3
            and by_step[100]["mean_completeness_error_logit"] < 5e-4
            and by_step[200]["mean_completeness_error_logit"] < 5e-4
        ),
        "component_output_consistency": bool(max_shapley_prob_err < 1e-4),
        "fusion_weight_consistency": bool(
            abs((eng.w_easp + eng.w_lgbm) - 1.0) < 1e-9 and max_comp_logit_sum_err < 1e-9
        ),
        "repeat_run_determinism": bool(det_diff < 1e-7),
        "feature_order_preservation": bool(schema_ordered and no_completion_ratio and perm_align_diff < 1e-7),
        "padding_invariance": bool(padded_tail_attr == 0.0 and valid_prefix_diff < 1e-7),
        "attention_mask_correctness": bool(padded_attn_sum == 0.0),
        "no_future_event_leakage": bool(future_leak_diff < 1e-7 and len(r1["events"]) == k_eff),
        "baseline_sensitivity_evaluated": bool(np.isfinite(base_sens["cosine_train_ref_vs_padding_aware"])),
        "numerical_stability": bool(numerical_stable),
        "attribution_stability": bool(stab_100_200 > 0.99),
    }
    all_passed = bool(all(checks.values()))

    report = {
        "model_identifier": eng.model_identifier,
        "fusion_weights": {"w_easp_net": eng.w_easp, "w_lightgbm": eng.w_lgbm},
        "validation_split_only": True,
        "n_validation_samples_tested": len(samples),
        "step_completeness_table": step_rows,
        "attribution_stability_cosine": {
            "steps_50_vs_200": round(stab_50_200, 6),
            "steps_100_vs_200": round(stab_100_200, 6),
        },
        "max_prediction_reconstruction_error": max_pred_recon_err,
        "max_two_player_shapley_prob_error": max_shapley_prob_err,
        "max_component_logit_sum_error": max_comp_logit_sum_err,
        "determinism_max_diff": det_diff,
        "permuted_df_alignment_diff": perm_align_diff,
        "padding_tail_attribution": padded_tail_attr,
        "padding_corruption_invariance_diff": valid_prefix_diff,
        "attention_mask_padded_weight_sum": padded_attn_sum,
        "future_prefix_leakage_diff": future_leak_diff,
        "baseline_sensitivity": base_sens,
        "numerical_stability": numerical_stable,
        "checks": checks,
        "all_checks_passed": all_passed,
    }

    (out_path / "hybrid_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# Phase 7: Hybrid Scientific Validation Report — `{eng.model_identifier}`",
        "",
        f"**Fusion Weights:** `w_easp_net = {eng.w_easp}`, `w_lightgbm = {eng.w_lgbm}` (linear logit fusion)",
        f"**Dataset Split:** Strictly `val` (`n={len(samples)}` stratified prefixes, **zero test data used**); `train_reference` computed strictly on `train`.",
        "",
        "## 1. Hybrid Completeness & Convergence (`50 / 100 / 200` Steps)",
        "",
        "| Integration Steps | Mean Completeness Err (Logit) | Max Completeness Err (Logit) | Mean Relative Err | Mean Prob Recon Err | Max Prob Recon Err | CPU Latency (ms/sample) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in step_rows:
        md.append(
            f"| {r['steps']} | {r['mean_completeness_error_logit']:.3e} | {r['max_completeness_error_logit']:.3e} "
            f"| {r['mean_relative_error']:.3e} | {r['mean_prob_reconstruction_error']:.3e} "
            f"| {r['max_prob_reconstruction_error']:.3e} | {r['mean_cpu_ms_per_sample']:.1f} |"
        )
    md.extend([
        "",
        f"**Attribution Stability (Cosine Similarity across all events + features):** `50 vs 200 = {stab_50_200:.6f}`, `100 vs 200 = {stab_100_200:.6f}`",
        "",
        "## 2. Diagnostic Checklist",
        "",
    ])
    for cname, passed in checks.items():
        md.append(f"- **`{cname}`:** {'PASS' if passed else 'FAIL'}")

    md.extend([
        "",
        "## 3. Exact Quantitative Diagnostics",
        f"- **Hybrid Prediction Reconstruction Max Diff:** `{max_pred_recon_err:.3e}`",
        f"- **Two-Player Probability Shapley Additivity Max Err:** `{max_shapley_prob_err:.3e}`",
        f"- **Fusion-Weight Logit Sum Consistency Max Err:** `{max_comp_logit_sum_err:.3e}`",
        f"- **Repeat-Run Determinism Max Diff:** `{det_diff:.3e}`",
        f"- **Permuted-Columns DataFrame Alignment Diff:** `{perm_align_diff:.3e}`",
        f"- **Padding Tail Max Attribution (`t >= k_eff`):** `{padded_tail_attr:.3e}` (valid-prefix diff: `{valid_prefix_diff:.3e}`)",
        f"- **Masked Attention Weight Sum (`~mask`):** `{padded_attn_sum:.3e}`",
        f"- **Future-Event Truncation Leakage Diff:** `{future_leak_diff:.3e}`",
        f"- **Baseline Sensitivity (`100` steps):** `train_reference={base_sens['train_reference_completeness_abs']:.3e}`, `padding_aware_median={base_sens['padding_aware_median_completeness_abs']:.3e}`, `zero={base_sens['zero_completeness_abs']:.3e}`; Cosine(`train_reference`, `padding_aware_median`) = `{base_sens['cosine_train_ref_vs_padding_aware']:.4f}`",
        f"- **Numerical Stability under Extreme Outliers:** `{'PASS' if numerical_stable else 'FAIL'}`",
        "",
        f"**Overall Status:** `{'ALL 12 VALIDATION CHECKS PASSED' if all_passed else 'VALIDATION HAD FAILURES'}`",
    ])
    (out_path / "hybrid_validation_report.md").write_text("\n".join(md), encoding="utf-8")
    return report
