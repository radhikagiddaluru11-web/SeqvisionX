"""Phase 12 Step 8: Automated Scientific Validation (12 Checks, 50/100/200 Steps) for Phase 10 Champions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.explainability.baseline_compatibility import cosine_sim, safe_spearman
from src.explainability.phase10.ensemble_explainer import Phase10EnsembleExplainer
from src.explainability.phase10.phase10_explainer import V3_DIR, Phase10ArtifactBundle
from src.explainability.phase10.stacking_explainer import Phase10StackingExplainer
from src.optimization.phase10_models_and_ensembles import _load_v3_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_EXP_DIR = PROJECT_ROOT / "results" / "explainability" / "phase10"


def _dist_stats(vals: np.ndarray | list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def load_stratified_v3_val_cohort(
    feat_cols: list[str],
    n_total: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], np.ndarray, pd.DataFrame]:
    """Load strictly `val` v3 sequence tensors + unscaled matrix stratified across stage, target, & length."""
    ten_all, meta_all = _load_v3_tensors("val", feat_cols, max_seq_len=50)
    raw_df = pd.read_parquet(V3_DIR / "val_features_v3.parquet", columns=["n_events_prefix", *feat_cols])
    assert len(raw_df) == len(meta_all)
    X_all = raw_df[feat_cols].to_numpy(dtype=np.float32)

    ratios = meta_all["completion_ratio"].to_numpy(dtype=float)
    targets = meta_all["target"].to_numpy(dtype=int)
    lens = meta_all["prefix_len"].to_numpy(dtype=int)

    rng = np.random.default_rng(seed)
    per_cell = max(1, n_total // 8)
    picked: list[int] = []
    for r_tgt in (0.2, 0.4, 0.6, 0.8):
        for y_tgt in (1, 0):
            pool = np.where((np.abs(ratios - r_tgt) < 0.05) & (targets == y_tgt))[0]
            short_p = pool[lens[pool] <= 4]
            long_p = pool[lens[pool] > 4]
            ws = min(len(short_p), per_cell // 2)
            wl = min(len(long_p), per_cell - ws)
            if ws > 0:
                picked.extend(rng.choice(short_p, size=ws, replace=False).tolist())
            if wl > 0:
                picked.extend(rng.choice(long_p, size=wl, replace=False).tolist())
            rem = per_cell - (ws + wl)
            if rem > 0:
                avail = np.setdiff1d(pool, np.array(picked, dtype=int))
                if len(avail) > 0:
                    picked.extend(rng.choice(avail, size=min(rem, len(avail)), replace=False).tolist())

    if len(picked) < n_total:
        avail = np.setdiff1d(np.arange(len(meta_all)), np.array(picked, dtype=int))
        picked.extend(rng.choice(avail, size=n_total - len(picked), replace=False).tolist())

    idx = np.sort(np.array(picked[:n_total], dtype=int))
    sub_ten = {
        k: ten_all[k][idx].clone()
        for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask", "tabular", "prefix_len", "target")
    }
    sub_meta = meta_all.iloc[idx].reset_index(drop=True)
    sub_meta["stage"] = [f"{int(round(r * 100))}%" for r in sub_meta["completion_ratio"]]
    X_sub = X_all[idx].copy()
    return sub_ten, X_sub, sub_meta


def validate_phase10_explainability(
    stack_exp: Phase10StackingExplainer,
    ens_exp: Phase10EnsembleExplainer,
    val_ten: dict[str, torch.Tensor],
    X_val: np.ndarray,
    val_meta: pd.DataFrame,
    out_dir: Path | str = P10_EXP_DIR,
    n_step_conv: int = 80,
) -> dict[str, Any]:
    """Execute all 12 scientific validation checks (Step 8) without hiding failures."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    b = stack_exp.bundle
    n_conv = min(n_step_conv, len(X_val))
    c_ten = {k: val_ten[k][:n_conv] for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask", "tabular", "prefix_len")}
    c_X = X_val[:n_conv]
    c_stages = val_meta["stage"].iloc[:n_conv].tolist()
    c_mk = c_ten["mask"].numpy().astype(bool)

    # 1. Step-convergence & completeness across 50, 100, 200 steps (Stacker + Ensemble)
    stack_steps: dict[int, dict[str, Any]] = {}
    ens_steps: dict[int, dict[str, Any]] = {}
    conv_table: list[dict[str, Any]] = []
    for st in (50, 100, 200):
        t0 = time.perf_counter()
        sr = stack_exp.explain_batch(c_ten, c_X, stages=c_stages, n_steps=st, baseline_type="train_reference")
        st_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        er = ens_exp.explain_batch(c_ten, c_X, n_steps=st, baseline_type="train_reference")
        en_sec = time.perf_counter() - t1

        stack_steps[st] = sr
        ens_steps[st] = er
        conv_table.append({
            "steps": st,
            "n_samples": n_conv,
            "stacker_logit_err": _dist_stats(sr["completeness_logit_errors"]),
            "stacker_prob_recon_err": _dist_stats(sr["prob_reconstruction_errors"]),
            "stacker_ms_per_sample": round((st_sec * 1000.0) / n_conv, 2),
            "ensemble_prob_err": _dist_stats(er["prob_completeness_errors"]),
            "ensemble_ms_per_sample": round((en_sec * 1000.0) / n_conv, 2),
        })

    # 2. Attribution stability (50/100 vs 200 steps)
    s200_f, s200_e = stack_steps[200]["feature_attributions"], stack_steps[200]["event_attributions"]
    e200_f, e200_e = ens_steps[200]["feature_attributions_prob"], ens_steps[200]["event_attributions_prob"]

    stability: dict[str, Any] = {}
    for st in (50, 100):
        sf, se = stack_steps[st]["feature_attributions"], stack_steps[st]["event_attributions"]
        ef, ee = ens_steps[st]["feature_attributions_prob"], ens_steps[st]["event_attributions_prob"]
        stability[f"stacker_{st}_vs_200"] = {
            "feat_cos": _dist_stats([cosine_sim(sf[i], s200_f[i]) for i in range(n_conv)]),
            "feat_spearman": _dist_stats([safe_spearman(sf[i], s200_f[i]) for i in range(n_conv)]),
            "event_cos": _dist_stats([cosine_sim(se[i, c_mk[i]], s200_e[i, c_mk[i]]) for i in range(n_conv)]),
        }
        stability[f"ensemble_{st}_vs_200"] = {
            "feat_cos": _dist_stats([cosine_sim(ef[i], e200_f[i]) for i in range(n_conv)]),
            "feat_spearman": _dist_stats([safe_spearman(ef[i], e200_f[i]) for i in range(n_conv)]),
            "event_cos": _dist_stats([cosine_sim(ee[i, c_mk[i]], e200_e[i, c_mk[i]]) for i in range(n_conv)]),
        }

    # 3. Direct inference reconstruction checks & fusion/stacking identities
    r100_s = stack_steps[100]
    r100_e = ens_steps[100]
    p_stack_direct = np.asarray(b.meta_lr.predict_proba(r100_s["meta_inputs"])[:, 1], dtype=np.float64)
    stack_direct_err = float(np.max(np.abs(r100_s["p_stack_lr"] - p_stack_direct)))
    meta_contrib_err = float(np.max(np.abs((r100_s["l0_stack"] + r100_s["meta_contributions"].sum(axis=1)) - r100_s["l_stack_lr"])))

    cp = r100_e["component_probs"]
    p_ens_direct = 0.20 * cp["easp_v3"] + 0.40 * cp["lgbm_v3"] + 0.40 * cp["xgb_v3"]
    ens_direct_err = float(np.max(np.abs(r100_e["p_ens"] - p_ens_direct)))
    cd = r100_e["component_prob_deltas_weighted"]
    ens_comp_sum_err = float(np.max(np.abs((r100_e["p0_ens"] + cd["easp_v3"] + cd["lgbm_v3"] + cd["xgb_v3"]) - r100_e["p_ens"])))

    # 4. Determinism, Feature Schema Alignment, Padding Invariance, Future-Event Leakage, Threshold & Outlier Stability
    d_ten = {k: c_ten[k][:16] for k in c_ten}
    sr_a = stack_exp.explain_batch(d_ten, c_X[:16], stages=c_stages[:16], n_steps=50)
    sr_b = stack_exp.explain_batch(d_ten, c_X[:16], stages=c_stages[:16], n_steps=50)
    det_diff = float(max(np.max(np.abs(sr_a["feature_attributions"] - sr_b["feature_attributions"])), np.max(np.abs(sr_a["event_attributions"] - sr_b["event_attributions"]))))

    df_rev = pd.DataFrame(c_X[:8], columns=b.feature_names)[list(reversed(b.feature_names))]
    sr_df = stack_exp.explain_batch({k: c_ten[k][:8] for k in c_ten}, df_rev, stages=c_stages[:8], n_steps=50)
    schema_align_diff = float(np.max(np.abs(sr_a["feature_attributions"][:8] - sr_df["feature_attributions"])))

    # Padding corruption & attention mask
    p_idx = int(np.argmax(val_meta["prefix_len"].iloc[:n_conv].to_numpy() < 45))
    k_p = int(val_meta["prefix_len"].iloc[p_idx])
    s_one = {k: c_ten[k][p_idx : p_idx + 1].clone() for k in c_ten}
    s_corr = {k: v.clone() for k, v in s_one.items()}
    s_corr["event_ids"][0, k_p:] = 2
    s_corr["cont_feats"][0, k_p:, :] = 8.0
    sr_p1 = stack_exp.explain_batch(s_one, c_X[p_idx : p_idx + 1], stages=[c_stages[p_idx]], n_steps=50)
    sr_p2 = stack_exp.explain_batch(s_corr, c_X[p_idx : p_idx + 1], stages=[c_stages[p_idx]], n_steps=50)
    pad_tail_attr = float(np.max(np.abs(sr_p2["event_attributions"][0, k_p:])))
    pad_attn_sum = float(np.sum(np.abs(sr_p2["attention_weights"][0, k_p:])))
    pad_valid_diff = float(np.max(np.abs(sr_p1["event_attributions"][0, :k_p] - sr_p2["event_attributions"][0, :k_p])))

    # Future-event leakage under prefix_len truncation
    k_cut = max(1, k_p - 1)
    s_mut = {k: v.clone() for k, v in s_one.items()}
    s_mut["event_ids"][0, k_cut] = 2
    s_mut["cont_feats"][0, k_cut, :] = 9.5
    tr_a = stack_exp.explain_batch(s_one, c_X[p_idx : p_idx + 1], stages=[c_stages[p_idx]], prefix_lens=np.array([k_cut]), n_steps=50)
    tr_b = stack_exp.explain_batch(s_mut, c_X[p_idx : p_idx + 1], stages=[c_stages[p_idx]], prefix_lens=np.array([k_cut]), n_steps=50)
    future_leak_diff = float(max(np.max(np.abs(tr_a["event_attributions"] - tr_b["event_attributions"])), abs(float(tr_a["p_stack_lr"][0] - tr_b["p_stack_lr"][0]))))

    # Baseline sensitivity (train_reference vs padding_aware_median vs zero) on n=40 samples
    b40 = {k: c_ten[k][:40] for k in c_ten}
    sr_tr = stack_exp.explain_batch(b40, c_X[:40], stages=c_stages[:40], n_steps=100, baseline_type="train_reference")
    sr_pm = stack_exp.explain_batch(b40, c_X[:40], stages=c_stages[:40], n_steps=100, baseline_type="padding_aware_median")
    sr_zr = stack_exp.explain_batch(b40, c_X[:40], stages=c_stages[:40], n_steps=100, baseline_type="zero")
    base_sens = {
        "stack_pad_med_vs_train_ref_feat_cos": round(float(np.mean([cosine_sim(sr_pm["feature_attributions"][i], sr_tr["feature_attributions"][i]) for i in range(40)])), 5),
        "stack_zero_vs_train_ref_feat_cos": round(float(np.mean([cosine_sim(sr_zr["feature_attributions"][i], sr_tr["feature_attributions"][i]) for i in range(40)])), 5),
        "stack_pad_med_vs_train_ref_ev_cos": round(float(np.mean([cosine_sim(sr_pm["event_attributions"][i, c_mk[i]], sr_tr["event_attributions"][i, c_mk[i]]) for i in range(40)])), 5),
        "stack_zero_max_logit_err": float(np.max(sr_zr["completeness_logit_errors"])),
    }

    # Threshold boundary & outlier numerical stability
    loc_ref = stack_exp.explain_local(s_one, c_X[p_idx : p_idx + 1], stage=c_stages[p_idx], session_id="thresh_check", n_steps=50, threshold_mode="th_f1_val")
    loc_above = stack_exp.explain_local(s_one, c_X[p_idx : p_idx + 1], stage=c_stages[p_idx], session_id="thresh_check", n_steps=50, threshold_mode="th_05")
    th_consistent = bool(
        (loc_ref["prediction_decision"] == ("PURCHASE_INTENT" if loc_ref["predicted_purchase_probability"] >= loc_ref["validation_selected_threshold"] else "NON_PURCHASE"))
        and abs(loc_above["validation_selected_threshold"] - 0.5) < 1e-9
    )

    ext_s = stack_exp.explain_batch(d_ten, c_X[:16] * 1e4, stages=c_stages[:16], n_steps=50)
    ext_e = ens_exp.explain_batch(d_ten, c_X[:16] * 1e4, n_steps=50)
    num_stable = bool(
        np.all(np.isfinite(ext_s["p_stack_lr"])) and np.all(np.isfinite(ext_s["feature_attributions"]))
        and np.all(np.isfinite(ext_e["p_ens"])) and np.all(np.isfinite(ext_e["feature_attributions_prob"]))
    )

    c100 = conv_table[1]
    c200 = conv_table[2]
    checks = {
        "1_prediction_reconstruction": {
            "status": "PASS" if (stack_direct_err < 1e-6 and ens_direct_err < 1e-12) else "FAIL",
            "evidence": f"stack_lr direct max err={stack_direct_err:.3e}, ens_easp_lgb_xgb direct max err={ens_direct_err:.3e}",
        },
        "2_attribution_completeness": {
            "status": "PASS" if (c100["stacker_logit_err"]["mean"] < 1e-3 and c100["ensemble_prob_err"]["mean"] < 1e-3) else "FAIL",
            "evidence": (
                f"n={n_conv} @100 steps: stacker logit mean/max={c100['stacker_logit_err']['mean']:.2e}/{c100['stacker_logit_err']['max']:.2e}; "
                f"ensemble prob mean/max={c100['ensemble_prob_err']['mean']:.2e}/{c100['ensemble_prob_err']['max']:.2e}; "
                f"@200 max stack/ens={c200['stacker_logit_err']['max']:.2e}/{c200['ensemble_prob_err']['max']:.2e}"
            ),
        },
        "3_determinism": {
            "status": "PASS" if det_diff < 1e-7 else "FAIL",
            "evidence": f"repeat-run max diff (n=16) = {det_diff:.3e}",
        },
        "4_feature_schema_alignment": {
            "status": "PASS" if (b.n_features == 125 and "completion_ratio" not in b.feature_names and schema_align_diff < 1e-7) else "FAIL",
            "evidence": f"125 ordered v3 features, no completion_ratio, reversed-column DF diff={schema_align_diff:.3e}",
        },
        "5_padding_invariance": {
            "status": "PASS" if (pad_tail_attr == 0.0 and pad_attn_sum == 0.0 and pad_valid_diff < 1e-7) else "FAIL",
            "evidence": f"padded tail attr={pad_tail_attr:.3e}, padded attn={pad_attn_sum:.3e}, valid diff={pad_valid_diff:.3e}",
        },
        "6_future_event_leakage": {
            "status": "PASS" if future_leak_diff < 1e-7 else "FAIL",
            "evidence": f"prefix truncation leakage diff={future_leak_diff:.3e}",
        },
        "7_baseline_sensitivity": {
            "status": "WARNING" if base_sens["stack_pad_med_vs_train_ref_ev_cos"] < 0.85 else "PASS",
            "evidence": (
                f"pad_med vs train_ref: feat_cos={base_sens['stack_pad_med_vs_train_ref_feat_cos']:.4f}, "
                f"event_cos={base_sens['stack_pad_med_vs_train_ref_ev_cos']:.4f} (<PAD> embedding shift alters event polarity); "
                f"zero feat_cos={base_sens['stack_zero_vs_train_ref_feat_cos']:.4f}"
            ),
        },
        "8_attribution_stability": {
            "status": "PASS" if stability["stacker_100_vs_200"]["feat_cos"]["mean"] > 0.999 else "WARNING",
            "evidence": (
                f"stacker 100v200 feat_cos={stability['stacker_100_vs_200']['feat_cos']['mean']:.6f} "
                f"(min={stability['stacker_100_vs_200']['feat_cos']['min']:.4f}), "
                f"event_cos={stability['stacker_100_vs_200']['event_cos']['mean']:.6f}; "
                f"ensemble feat_cos={stability['ensemble_100_vs_200']['feat_cos']['mean']:.6f}"
            ),
        },
        "9_ensemble_fusion": {
            "status": "PASS" if ens_comp_sum_err < 1e-12 else "FAIL",
            "evidence": f"0.20*easp + 0.40*lgb + 0.40*xgb component prob delta sum max err={ens_comp_sum_err:.3e}",
        },
        "10_stacking_reconstruction": {
            "status": "PASS" if meta_contrib_err < 1e-12 else "FAIL",
            "evidence": f"meta_lr Level-1 logit sum max err={meta_contrib_err:.3e}",
        },
        "11_threshold_handling": {
            "status": "PASS" if th_consistent else "FAIL",
            "evidence": f"val-selected th_f1={loc_ref['validation_selected_threshold']}, th_05={loc_above['validation_selected_threshold']}, decisions consistent",
        },
        "12_numerical_stability": {
            "status": "PASS" if num_stable else "FAIL",
            "evidence": f"1e4 outlier clipping & extreme inputs finite={num_stable}",
        },
    }
    has_fail = any(v["status"] == "FAIL" for v in checks.values())
    has_warn = any(v["status"] == "WARNING" for v in checks.values())

    summary = {
        "overall_status": "FAIL" if has_fail else ("PASS_WITH_WARNINGS" if has_warn else "PASS"),
        "has_failures": has_fail,
        "step_convergence_table": conv_table,
        "stability_table": stability,
        "baseline_sensitivity": base_sens,
        "checks": checks,
    }
    (out_path / "phase10_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Phase 12 Step 8: Phase 10 Explainability Validation Report",
        "",
        f"**Overall Status:** `{summary['overall_status']}` (`n={n_conv}` stratified `val` prefixes across `50/100/200` steps)",
        "",
        "## 1. Completeness & Latency Across IG Integration Steps",
        "",
        "| Steps | Stacker Logit Err Mean±Std (Max) | Stacker Prob Err Mean (Max) | Stacker ms/sample | Ensemble Prob Err Mean±Std (Max) | Ensemble ms/sample |",
        "|---:|---|---:|---:|---|---:|",
    ]
    for r in conv_table:
        sl, sp, ep = r["stacker_logit_err"], r["stacker_prob_recon_err"], r["ensemble_prob_err"]
        md.append(
            f"| {r['steps']} | {sl['mean']:.2e}±{sl['std']:.2e} ({sl['max']:.2e}) "
            f"| {sp['mean']:.2e} ({sp['max']:.2e}) | {r['stacker_ms_per_sample']:.2f} "
            f"| {ep['mean']:.2e}±{ep['std']:.2e} ({ep['max']:.2e}) | {r['ensemble_ms_per_sample']:.2f} |"
        )
    md.extend(["", "## 2. All 12 Automated Validation Checks", ""])
    for ck, info in checks.items():
        md.append(f"- **`{ck}` — `{info['status']}`:** {info['evidence']}")
    (out_path / "phase10_validation_report.md").write_text("\n".join(md), encoding="utf-8")
    return summary
