"""Phase 11 Orchestrator: Run N=1,000 Baseline Compatibility, Robustness, Prefix, Global & Shapley Audits + 7 Plots."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.explainability.baseline_compatibility import (
    ROBUST_OUT_DIR,
    cosine_sim,
    run_baseline_compatibility_audit,
)
from src.explainability.global_stability import run_global_stability_analysis
from src.explainability.hybrid_explainer import HybridEASP_LGBMExplainer
from src.explainability.robustness_analyzer import (
    load_stratified_validation_cohort,
    run_explanation_robustness_analysis,
    run_prefix_robustness_analysis,
)
from src.explainability.robustness_validator import (
    compile_phase11_validation_verdict,
    validate_probability_shapley_decomposition,
)


def _plot_baseline_comparison(out_path: Path, base_summary: dict[str, Any]) -> None:
    cfgs = base_summary["configurations"]
    names = [c["config"] for c in cfgs]
    p_lgb = [c["lgbm_baseline_prob"] * 100.0 for c in cfgs]
    p_easp = [c["easp_baseline_prob_mean"] * 100.0 for c in cfgs]
    p_hyb = [c["hybrid_baseline_prob_mean"] * 100.0 for c in cfgs]
    c_errs = [max(1e-8, c["mean_completeness_err_logit"]) for c in cfgs]

    emp_e = base_summary["empirical_train_expectations_n4000"]["easp_mean_prob"] * 100.0
    emp_l = base_summary["empirical_train_expectations_n4000"]["lgbm_mean_prob"] * 100.0

    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    w = 0.25
    ax1.bar(x - w, p_easp, width=w, color="#2563eb", label="EASP-Net Base Prob (%)")
    ax1.bar(x, p_lgb, width=w, color="#059669", label="LightGBM Base Prob (%)")
    ax1.bar(x + w, p_hyb, width=w, color="#111827", label="Hybrid Base Prob (%)")
    ax1.axhline(emp_e, color="#60a5fa", linestyle="--", linewidth=1.2, label=f"Emp Train EASP Mean ({emp_e:.2f}%)")
    ax1.axhline(emp_l, color="#34d399", linestyle=":", linewidth=1.4, label=f"Emp Train LGBM Mean ({emp_l:.2f}%)")
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=14, fontsize=8.8)
    ax1.set_ylabel("Baseline Purchase Probability (%)", fontsize=9.8)
    ax1.set_title("Native vs Alternative vs Shared-Ref Baseline Intercepts", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(x, c_errs, color=["#2563eb", "#f59e0b", "#ef4444", "#0d9488"], alpha=0.88)
    ax2.set_yscale("log")
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=14, fontsize=8.8)
    ax2.set_ylabel("Mean Logit Completeness Error (log scale)", fontsize=9.8)
    ax2.set_title("Hybrid Completeness Error by Baseline (100 IG Steps)", fontsize=11, fontweight="bold")
    for i, v in enumerate(c_errs):
        ax2.text(i, v * 1.18, f"{v:.2e}", ha="center", va="bottom", fontsize=8.2)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_stability_by_steps(out_path: Path, rob_summary: dict[str, Any], step_runs: dict[int, dict[str, Any]], mask: np.ndarray) -> None:
    steps_list = [50, 100, 200]
    err_data = [np.log10(np.maximum(1e-10, step_runs[s]["completeness_logit_errors"])) for s in steps_list]

    f200 = step_runs[200]["hybrid_feature_attributions"]
    e200 = step_runs[200]["hybrid_event_attributions"]
    n = len(f200)
    cos_f_50 = [cosine_sim(step_runs[50]["hybrid_feature_attributions"][i], f200[i]) for i in range(n)]
    cos_f_100 = [cosine_sim(step_runs[100]["hybrid_feature_attributions"][i], f200[i]) for i in range(n)]
    cos_e_50 = [cosine_sim(step_runs[50]["hybrid_event_attributions"][i, mask[i]], e200[i, mask[i]]) for i in range(n)]
    cos_e_100 = [cosine_sim(step_runs[100]["hybrid_event_attributions"][i, mask[i]], e200[i, mask[i]]) for i in range(n)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    bp = ax1.boxplot(err_data, tick_labels=["50 Steps", "100 Steps", "200 Steps"], patch_artist=True)
    for patch, col in zip(bp["boxes"], ("#93c5fd", "#60a5fa", "#2563eb")):
        patch.set_facecolor(col)
    ax1.set_ylabel("log10(Hybrid Logit Completeness Error)", fontsize=10)
    ax1.set_title(f"Completeness Error Convergence (N={n} Val Prefixes)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    bp2 = ax2.boxplot([cos_f_50, cos_f_100, cos_e_50, cos_e_100], tick_labels=["Feat 50v200", "Feat 100v200", "Ev 50v200", "Ev 100v200"], patch_artist=True)
    for patch, col in zip(bp2["boxes"], ("#34d399", "#059669", "#fbbf24", "#d97706")):
        patch.set_facecolor(col)
    ax2.set_ylabel("Cosine Similarity vs 200-Step Reference", fontsize=10)
    ax2.set_title("Step-Convergence Stability Across Features & Events", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_stability_by_baseline(out_path: Path, baseline_runs: dict[str, dict[str, Any]], mask_cmp: np.ndarray) -> None:
    ref_f = baseline_runs["train_reference"]["hybrid_feature_attributions"]
    n_cmp = len(ref_f)
    alt_names = ["padding_aware_median", "zero", "shared_customer_ref"]
    labels = ["Padding-Aware\nvs Native", "Zero IG\nvs Native", "Shared Customer\nRef vs Native"]

    cos_lists, ev_cos_lists = [], []
    for cfg in alt_names:
        af = baseline_runs[cfg]["hybrid_feature_attributions"]
        ae = baseline_runs[cfg]["hybrid_event_attributions"]
        re = baseline_runs["train_reference"]["hybrid_event_attributions"]
        cos_lists.append([cosine_sim(af[i], ref_f[i]) for i in range(n_cmp)])
        ev_cos_lists.append([cosine_sim(ae[i, mask_cmp[i]], re[i, mask_cmp[i]]) for i in range(n_cmp)])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9))
    bp1 = ax1.boxplot(cos_lists, tick_labels=labels, patch_artist=True)
    for p, c in zip(bp1["boxes"], ("#fbbf24", "#f87171", "#2dd4bf")):
        p.set_facecolor(c)
    ax1.set_ylabel("Feature Attribution Cosine Similarity", fontsize=10)
    ax1.set_title(f"Feature Stability Across Baselines (n={n_cmp} Val)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    bp2 = ax2.boxplot(ev_cos_lists, tick_labels=labels, patch_artist=True)
    for p, c in zip(bp2["boxes"], ("#fcd34d", "#fca5a5", "#5eead4")):
        p.set_facecolor(c)
    ax2.set_ylabel("Event Attribution Cosine Similarity", fontsize=10)
    ax2.set_title(f"Event Stability Across Baselines (n={n_cmp} Val)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_global_rank_stability(out_path: Path, glob_summary: dict[str, Any]) -> None:
    top15 = glob_summary["feature_stability_rows"][:15]
    names = [r["feature"] for r in top15]
    mat = np.array(
        [[r["native_rank_n300"], r["shared_ref_rank_n300"], r["zero_rank_n300"], r["stage_20_rank"], r["stage_80_rank"]] for r in top15],
        dtype=float,
    )
    cols = ["Native\n(n=300)", "Shared Ref\n(n=300)", "Zero IG\n(n=300)", "20% Prefix\nStage", "80% Prefix\nStage"]

    cmps = glob_summary["comparisons"]
    cmp_keys = [
        ("split_half_A_vs_B", "Split Half A/B"),
        ("short_k_le_4_vs_long_k_gt_4", "Short vs Long"),
        ("stage_20_vs_80", "20% vs 80%"),
        ("baseline_padding_aware_vs_native", "PadMed vs Nat"),
        ("baseline_zero_vs_native", "Zero vs Nat"),
        ("baseline_shared_ref_vs_native", "SharedRef vs Nat"),
    ]
    rhos = [cmps[k]["spearman_rank_corr"] for k, _ in cmp_keys]
    clbls = [lbl for _, lbl in cmp_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    im = ax1.imshow(mat, cmap="YlGnBu_r", aspect="auto", vmin=1, vmax=30)
    ax1.set_xticks(np.arange(len(cols))); ax1.set_xticklabels(cols, fontsize=8.8)
    ax1.set_yticks(np.arange(len(names))); ax1.set_yticklabels(names, fontsize=8.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = int(mat[i, j])
            ax1.text(j, i, f"#{val}", ha="center", va="center", fontsize=8, color="white" if val <= 10 else "#0f172a")
    ax1.set_title("Top-15 Feature Rank Stability Across Configs & Stages", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax1, shrink=0.8, label="Feature Importance Rank (lower = more dominant)")

    y = np.arange(len(clbls))
    ax2.barh(y, rhos, color="#0284c7", alpha=0.88)
    ax2.set_xlim(0.0, 1.08)
    ax2.set_yticks(y); ax2.set_yticklabels(clbls, fontsize=9)
    for i, r in enumerate(rhos):
        ax2.text(r + 0.015, i, f"{r:.4f}", va="center", fontsize=8.5)
    ax2.set_xlabel("Spearman Rank Correlation (89 Features)", fontsize=9.8)
    ax2.set_title("Global Rank Correlation Summary", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_prefix_stability(out_path: Path, prefix_summary: dict[str, Any]) -> None:
    tkeys = list(prefix_summary["transitions"].keys())
    ts = prefix_summary["transitions"]
    x = np.arange(len(tkeys))

    feat_cos = [ts[k]["feat_cosine"]["mean"] for k in tkeys]
    ev_cos = [ts[k]["shared_event_cosine"]["mean"] for k in tkeys]
    top5 = [ts[k]["top5_feat_overlap"]["mean"] for k in tkeys]
    new_ev = [ts[k]["new_event_became_top1_rate"] for k in tkeys]
    dp = [ts[k]["abs_delta_p_hyb"]["mean"] * 100.0 for k in tkeys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    w = 0.25
    ax1.bar(x - w, feat_cos, width=w, color="#2563eb", label="Feature Cosine")
    ax1.bar(x, ev_cos, width=w, color="#059669", label="Shared-Prefix Event Cosine")
    ax1.bar(x + w, top5, width=w, color="#7c3aed", label="Top-5 Feature Overlap")
    ax1.set_ylim(0, 1.1)
    ax1.set_xticks(x); ax1.set_xticklabels(tkeys, fontsize=9.5)
    ax1.set_ylabel("Similarity / Overlap Ratio", fontsize=10)
    ax1.set_title(f"Prefix Attribution Continuity (n={prefix_summary['n_sessions']} Val Sessions)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    ax2.bar(x - 0.16, dp, width=0.32, color="#f59e0b", label="Mean |Delta p_hyb| (% pts)")
    ax2_r.plot(x + 0.16, [v * 100.0 for v in new_ev], marker="o", linewidth=2.2, color="#dc2626", label="New Event Becomes #1 Driver (%)")
    ax2.set_xticks(x); ax2.set_xticklabels(tkeys, fontsize=9.5)
    ax2.set_ylabel("Mean Prediction Shift |Delta p| (% pts)", fontsize=9.8)
    ax2_r.set_ylabel("New-Event Top-1 Rate (%)", fontsize=9.8, color="#dc2626")
    ax2.set_title("Probability Updates vs Newly Influential Events", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_event_stability(out_path: Path, step_runs: dict[int, dict[str, Any]], baseline_runs: dict[str, dict[str, Any]], mask: np.ndarray) -> None:
    n = len(mask)
    e200 = step_runs[200]["hybrid_event_attributions"]
    c50 = [cosine_sim(step_runs[50]["hybrid_event_attributions"][i, mask[i]], e200[i, mask[i]]) for i in range(n)]
    c100 = [cosine_sim(step_runs[100]["hybrid_event_attributions"][i, mask[i]], e200[i, mask[i]]) for i in range(n)]

    n_cmp = len(baseline_runs["train_reference"]["p_hyb"])
    re = baseline_runs["train_reference"]["hybrid_event_attributions"]
    c_sh = [cosine_sim(baseline_runs["shared_customer_ref"]["hybrid_event_attributions"][i, mask[i]], re[i, mask[i]]) for i in range(n_cmp)]
    c_pm = [cosine_sim(baseline_runs["padding_aware_median"]["hybrid_event_attributions"][i, mask[i]], re[i, mask[i]]) for i in range(n_cmp)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    ax1.hist(c50, bins=25, alpha=0.55, color="#f59e0b", label=f"50 vs 200 steps (mean={np.mean(c50):.4f})")
    ax1.hist(c100, bins=25, alpha=0.65, color="#2563eb", label=f"100 vs 200 steps (mean={np.mean(c100):.4f})")
    ax1.set_xlabel("Per-Sequence Event Attribution Cosine Similarity", fontsize=9.8)
    ax1.set_ylabel("Validation Sequence Count", fontsize=9.8)
    ax1.set_title(f"Event-Level Step Stability (N={n})", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.hist(c_sh, bins=22, alpha=0.65, color="#0d9488", label=f"Shared Ref vs Native (mean={np.mean(c_sh):.4f})")
    ax2.hist(c_pm, bins=22, alpha=0.55, color="#ef4444", label=f"Pad-Median vs Native (mean={np.mean(c_pm):.4f})")
    ax2.set_xlabel("Per-Sequence Event Attribution Cosine Similarity", fontsize=9.8)
    ax2.set_ylabel("Validation Sequence Count", fontsize=9.8)
    ax2.set_title(f"Event-Level Baseline Sensitivity (n={n_cmp})", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_prediction_reconstruction(out_path: Path, step_runs: dict[int, dict[str, Any]]) -> None:
    r100 = step_runs[100]
    p_true = r100["p_hyb"]
    p_rec = np.clip(
        1.0 / (1.0 + np.exp(-(r100["l0_hyb"] + r100["hybrid_event_attributions"].sum(1) + r100["hybrid_feature_attributions"].sum(1)))),
        0.0,
        1.0,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax1.scatter(p_true, p_rec, s=10, alpha=0.55, color="#2563eb", label=f"N={len(p_true)} Val Prefixes")
    ax1.plot([0, 1], [0, 1], color="#111827", linestyle="--", linewidth=1.3, label="Identity (y = x)")
    ax1.set_xlabel("True Hybrid Prediction Probability (p_hyb)", fontsize=9.8)
    ax1.set_ylabel("Attribution-Reconstructed Probability", fontsize=9.8)
    ax1.set_title(f"Exact Reconstruction (Max Prob Err = {np.max(np.abs(p_true - p_rec)):.2e})", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    for st, col in ((50, "#f59e0b"), (100, "#2563eb"), (200, "#059669")):
        errs = np.log10(np.maximum(1e-9, step_runs[st]["prob_reconstruction_errors"]))
        ax2.hist(errs, bins=30, alpha=0.45, color=col, label=f"{st} steps (max={np.max(step_runs[st]['prob_reconstruction_errors']):.2e})")
    ax2.set_xlabel("log10(|p_reconstructed - p_hyb|)", fontsize=9.8)
    ax2.set_ylabel("Validation Prefixes", fontsize=9.8)
    ax2.set_title("Probability Reconstruction Error Distribution", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.3)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase11_robustness_audit(n_total: int = 1000, n_compare: int = 300, n_prefix_sessions: int = 80) -> dict[str, Any]:
    t0 = time.perf_counter()
    ROBUST_OUT_DIR.mkdir(parents=True, exist_ok=True)

    eng = HybridEASP_LGBMExplainer()
    val_ten, X_val, val_meta = load_stratified_validation_cohort(eng.feature_names, n_total=n_total, seed=42)

    base_out = run_baseline_compatibility_audit(
        eng, val_ten, X_val, val_meta, out_dir=ROBUST_OUT_DIR, n_compare=n_compare, seed=42
    )
    rob_out = run_explanation_robustness_analysis(
        eng, val_ten, X_val, val_meta, baseline_runs=base_out["runs"], out_dir=ROBUST_OUT_DIR
    )
    pref_out = run_prefix_robustness_analysis(
        eng, out_dir=ROBUST_OUT_DIR, n_sessions=n_prefix_sessions, seed=42
    )
    glob_out = run_global_stability_analysis(
        eng.feature_names, val_meta, full_run_100=rob_out["step_runs"][100], baseline_runs=base_out["runs"], out_dir=ROBUST_OUT_DIR
    )

    r100 = rob_out["step_runs"][100]
    shapley_out = validate_probability_shapley_decomposition(
        w_easp=eng.w_easp,
        w_lgbm=eng.w_lgbm,
        l_easp_arr=r100["l_easp"],
        l_lgb_arr=r100["l_lgb"],
        b_easp_arr=r100["b_easp_logit"],
        phi0_lgb=float(r100["phi0_lgb"]),
        p_hyb_ref=r100["p_hyb"],
    )
    verdict = compile_phase11_validation_verdict(
        baseline_summary=base_out["summary"],
        robust_summary=rob_out["summary"],
        prefix_summary=pref_out,
        global_summary=glob_out,
        shapley_summary=shapley_out,
        out_dir=ROBUST_OUT_DIR,
    )

    mk = val_ten["mask"].numpy().astype(bool)
    _plot_baseline_comparison(ROBUST_OUT_DIR / "baseline_comparison.png", base_out["summary"])
    _plot_stability_by_steps(ROBUST_OUT_DIR / "attribution_stability_by_steps.png", rob_out["summary"], rob_out["step_runs"], mk)
    _plot_stability_by_baseline(ROBUST_OUT_DIR / "attribution_stability_by_baseline.png", base_out["runs"], mk[:n_compare])
    _plot_global_rank_stability(ROBUST_OUT_DIR / "global_feature_rank_stability.png", glob_out)
    _plot_prefix_stability(ROBUST_OUT_DIR / "prefix_explanation_stability.png", pref_out)
    _plot_event_stability(ROBUST_OUT_DIR / "event_attribution_stability.png", rob_out["step_runs"], base_out["runs"], mk)
    _plot_prediction_reconstruction(ROBUST_OUT_DIR / "hybrid_prediction_reconstruction.png", rob_out["step_runs"])

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"Phase 11 Audit complete in {elapsed:.1f}s | n_val={n_total} | overall_status={verdict['overall_status']}")
    return verdict


if __name__ == "__main__":
    run_phase11_robustness_audit()
