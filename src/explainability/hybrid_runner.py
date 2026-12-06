"""Phases 4–7 Runner: Global, Prefix, Individual Hybrid Reports & All 7 Visualizations (`results/explainability/hybrid/`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from src.explainability.hybrid_explainer import (
    HYBRID_LIMITATION_NOTE,
    HYBRID_SCOPE_LABEL,
    HybridEASP_LGBMExplainer,
    analyze_global_hybrid_explanations,
    analyze_hybrid_prefix_progression,
)
from src.explainability.hybrid_validator import (
    load_validation_paired_samples,
    validate_hybrid_explainer,
)
from src.optimization.common import OPT_FEAT_DIR, load_v2_sequence_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HYBRID_OUT_DIR = PROJECT_ROOT / "results" / "explainability" / "hybrid"


def _pick_val_multistage_session(
    feat_cols: list[str],
    tensors: dict[str, Any],
    meta: pd.DataFrame,
    X_unscaled_all: np.ndarray,
    preferred_session_id: str | None = None,
) -> tuple[str, int, dict[float, tuple[dict[str, Any], np.ndarray]]]:
    """Select a validation session having all 4 prefix stages (20/40/60/80%) with rich event dynamics."""
    # Prefer positive buyer with >= 6 events and mixed view/cart sequence on val
    chosen_sid = preferred_session_id
    if chosen_sid is None:
        vc = meta.groupby("session_id")["completion_ratio"].nunique()
        full4 = vc[vc == 4].index
        sub = meta[meta["session_id"].isin(full4)]
        pos = sub[(sub["target"] == 1) & (sub["completion_ratio"] >= 0.79) & (sub["prefix_len"] >= 6) & (sub["prefix_len"] <= 14)]
        for row_idx in pos.index[:150]:
            ev_seq = tensors["event_ids"][row_idx][: int(meta.loc[row_idx, "prefix_len"])].numpy()
            if (ev_seq == 2).sum() >= 1 and (ev_seq == 1).sum() >= 3:
                chosen_sid = str(meta.loc[row_idx, "session_id"])
                break
        if chosen_sid is None:
            chosen_sid = str(pos.iloc[0]["session_id"])

    rows = meta[meta["session_id"] == chosen_sid].sort_values("completion_ratio")
    stage_inputs: dict[float, tuple[dict[str, Any], np.ndarray]] = {}
    true_target = int(rows["target"].iloc[0])
    for ridx, rrow in rows.iterrows():
        ratio = round(float(rrow["completion_ratio"]), 2)
        seq_s = {
            k: tensors[k][ridx].clone()
            for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask", "tabular", "prefix_len")
        }
        stage_inputs[ratio] = (seq_s, X_unscaled_all[ridx : ridx + 1].copy())
    return chosen_sid, true_target, stage_inputs


def _plot_architecture_diagram(out_path: Path, eng: HybridEASP_LGBMExplainer) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8.5, color="#374151")

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "") -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#334155"))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.16, lbl, ha="center", va="center", fontsize=8.2, color="#1e293b", fontweight="bold")

    ax.text(6.25, 5.85, "SeqVisionX Unified Hybrid Explainability Architecture (`hybrid_easp_lgbm`)", ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a")

    # Left: Inputs
    box(0.3, 3.6, 2.7, 1.5, "Observed Sequence Prefix", "0 <= t < k_eff (mask=1)\nevent, cat1, cat2, brand,\n[price, zero, dt, cum_freq]", "#eff6ff", "#2563eb")
    box(0.3, 1.1, 2.7, 1.5, "Causal Tabular Features (89)", "feature_schema_v2.json\nNo completion_ratio\nUnscaled & RobustScaled", "#f0fdf4", "#16a34a")

    # Middle: Base Models + Native Explainers
    box(3.8, 3.55, 3.2, 1.65, "EASP-Net v2 + IG (50-200 steps)", "GRU + Masked Attn + DiffTree\ntrain_reference baseline\nOutputs l_easp, psi_ev, psi_tab", "#dbeafe", "#1d4ed8")
    box(3.8, 1.05, 3.2, 1.65, "OptLightGBM_v2 + TreeSHAP", "Exact TreeExplainer margins\nEmpirical train expectation\nOutputs l_lgb, phi0, phi_lgb", "#dcfce7", "#15803d")

    arrow(3.05, 4.35, 3.75, 4.35)
    arrow(3.05, 2.15, 3.75, 3.95, "scaled [-20,20]")
    arrow(3.05, 1.85, 3.75, 1.85, "unscaled f32")

    # Right: Exact Logit Fusion
    box(7.8, 2.2, 4.35, 2.1, "Exact Log-Odds Hybrid Fusion", f"w_easp = {eng.w_easp:.2f}, w_lgbm = {eng.w_lgbm:.2f}\nl_hyb = w_easp * l_easp + w_lgbm * l_lgb\nPhi_ev = w_easp * psi_ev\nPhi_feat = w_easp * psi_tab + w_lgbm * phi_lgb", "#fef3c7", "#d97706")
    arrow(7.05, 4.2, 7.75, 3.55, f"x {eng.w_easp:.2f}")
    arrow(7.05, 2.0, 7.75, 2.95, f"x {eng.w_lgbm:.2f}")

    # Bottom Right: Verified Outputs
    box(7.8, 0.35, 4.35, 1.35, "Unified Output & Completeness", "p_hyb = sigmoid(l_hyb)\nEvent + Feature + Component Shapley\nCompleteness check (~1e-5 logit err)", "#fce7f3", "#be185d")
    arrow(9.95, 2.15, 9.95, 1.75)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_global_feature_importance(out_path: Path, global_res: dict[str, Any]) -> None:
    top = global_res["top_global_features"][:15][::-1]
    names = [d["feature"] for d in top]
    e_vals = [d["mean_abs_easp_weighted"] for d in top]
    l_vals = [d["mean_abs_lgbm_weighted"] for d in top]

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.barh(y, l_vals, color="#059669", label=f"LightGBM Weighted (w={global_res['component_contribution_patterns']['configured_fusion_weights']['lightgbm']:.2f})")
    ax.barh(y, e_vals, left=l_vals, color="#2563eb", label=f"EASP-Net Weighted (w={global_res['component_contribution_patterns']['configured_fusion_weights']['easp_net']:.2f})")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Mean |Hybrid Logit Attribution| (val n=" + str(global_res["n_validation_samples"]) + ")", fontsize=10)
    ax.set_title("Global Hybrid Feature Importance (EASP-Net + LightGBM Log-Odds Decomposition)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_hybrid_waterfall(out_path: Path, exp: dict[str, Any], sid: str) -> None:
    base = float(exp["baselines"]["hybrid_baseline_logit"])
    ev_sum = float(exp["component_contributions"]["hybrid_event_stream_logit_sum"])
    feats = sorted(exp["all_feature_attributions"], key=lambda d: abs(d["hybrid_attribution"]), reverse=True)
    top_f = feats[:10]
    rest_sum = sum(d["hybrid_attribution"] for d in feats[10:])

    labels = [f"Event Sequence ({exp['prefix_length']} steps)"] + [f"{d['feature']} ({d['actual_value']:.2g})" for d in top_f] + [f"Other {len(feats) - 10} Features"]
    vals = [ev_sum] + [d["hybrid_attribution"] for d in top_f] + [rest_sum]

    # Order bottom-to-top for horizontal waterfall
    labels_rev = ["Hybrid Baseline Logit"] + labels + ["Final Hybrid Logit"]
    starts, widths, colors = [], [], []
    cur = base
    starts.append(0.0); widths.append(base); colors.append("#64748b")
    for v in vals:
        starts.append(cur if v >= 0 else cur + v)
        widths.append(abs(v))
        colors.append("#dc2626" if v >= 0 else "#2563eb")
        cur += v
    starts.append(0.0); widths.append(cur); colors.append("#0f172a")

    y = np.arange(len(labels_rev))
    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    for i in range(len(labels_rev)):
        if i in (0, len(labels_rev) - 1):
            ax.barh(y[i], widths[i], left=0.0, color=colors[i], height=0.62)
            ax.text(widths[i] + (0.04 if widths[i] >= 0 else -0.04), y[i], f"{widths[i]:+.3f} (p={float(1/(1+np.exp(-widths[i])))*100:.1f}%)", va="center", ha="left" if widths[i] >= 0 else "right", fontsize=8.5, fontweight="bold")
        else:
            v = vals[i - 1]
            ax.barh(y[i], widths[i], left=starts[i], color=colors[i], height=0.62)
            end_x = starts[i] + widths[i] if v >= 0 else starts[i]
            ax.text(end_x + (0.03 if v >= 0 else -0.03), y[i], f"{v:+.4f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.2)

    ax.axvline(base, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax.axvline(cur, color="#0f172a", linestyle=":", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_rev, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Hybrid Log-Odds Score (l_hyb)", fontsize=10)
    ax.set_title(f"Hybrid Waterfall — Val Session {sid} (p_hyb={exp['hybrid_probability']:.4f}, p_easp={exp['easp_net_probability']:.4f}, p_lgb={exp['lightgbm_probability']:.4f})", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_event_timeline(out_path: Path, exp: dict[str, Any], sid: str) -> None:
    evs = exp["events"]
    pos = np.arange(len(evs))
    x_lbls = [f"#{e['event_position']}\n{e['event_type']}\n({e['category_l2'][:9]})" for e in evs]
    h_attr = np.array([e["hybrid_attribution"] for e in evs])
    attn = np.array([e["attention_weight"] for e in evs])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    cols = ["#dc2626" if v >= 0 else "#2563eb" for v in h_attr]
    ax1.bar(pos, h_attr, color=cols, alpha=0.88, width=0.58)
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    for i, v in enumerate(h_attr):
        ax1.text(i, v + (0.0015 if v >= 0 else -0.0025), f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2)
    ax1.set_ylabel("Hybrid Event Attr (w_easp * IG)", fontsize=10)
    ax1.set_title(f"Hybrid Event-Level Attribution Timeline — Val Session {sid} (Sequence: {exp['observed_sequence_pattern']})", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    ax2.plot(pos, attn, marker="o", color="#7c3aed", linewidth=2.0, label="EASP-Net Temporal Attention alpha_t")
    ax2.fill_between(pos, 0, attn, color="#7c3aed", alpha=0.14)
    ax2.set_xticks(pos)
    ax2.set_xticklabels(x_lbls, fontsize=8.5)
    ax2.set_ylabel("Attention Weight", fontsize=9.5)
    ax2.legend(loc="upper left")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_easp_vs_lgbm_comparison(out_path: Path, samples_exp: list[dict[str, Any]], prog: dict[str, Any]) -> None:
    stages = prog["stages"]
    st_lbls = [s["stage"] + f" (k={s['prefix_length']})" for s in stages]
    x = np.arange(len(stages))
    e_logit = [s["easp_net_logit_delta_weighted"] for s in stages]
    l_logit = [s["lightgbm_logit_delta_weighted"] for s in stages]
    e_prob = [s["easp_net_prob_shapley"] * 100.0 for s in stages]
    l_prob = [s["lightgbm_prob_shapley"] * 100.0 for s in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    w = 0.34
    ax1.bar(x - w / 2, e_logit, width=w, color="#2563eb", label="EASP-Net Weighted Logit Delta (0.15)")
    ax1.bar(x + w / 2, l_logit, width=w, color="#059669", label="LightGBM Weighted Logit Delta (0.85)")
    ax1.axhline(0.0, color="#334155", linewidth=0.9)
    ax1.set_xticks(x); ax1.set_xticklabels(st_lbls, fontsize=9)
    ax1.set_ylabel("Weighted Log-Odds Shift vs Baseline", fontsize=10)
    ax1.set_title("Component Logit Contributions Across Prefixes", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(x - w / 2, e_prob, width=w, color="#60a5fa", label="EASP-Net 2-Player Shapley Delta Prob (%)")
    ax2.bar(x + w / 2, l_prob, width=w, color="#34d399", label="LightGBM 2-Player Shapley Delta Prob (%)")
    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.set_xticks(x); ax2.set_xticklabels(st_lbls, fontsize=9)
    ax2.set_ylabel("Probability Contribution (percentage pts)", fontsize=10)
    ax2.set_title(f"Component Probability Shapley (Global Val Avg: EASP={samples_exp[0]['component_patterns']['easp']:.1%}, LGB={samples_exp[0]['component_patterns']['lgbm']:.1%})", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_prefix_progression(out_path: Path, prog: dict[str, Any]) -> None:
    stages = prog["stages"]
    x = np.arange(len(stages))
    lbls = [f"{s['stage']}\n(k={s['prefix_length']})" for s in stages]
    p_hyb = [s["hybrid_probability"] * 100.0 for s in stages]
    p_easp = [s["easp_net_probability"] * 100.0 for s in stages]
    p_lgb = [s["lightgbm_probability"] * 100.0 for s in stages]
    ev_pos = [s["positive_event_sum"] for s in stages]
    ev_neg = [s["negative_event_sum"] for s in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax1.plot(x, p_hyb, marker="o", linewidth=2.4, color="#111827", label="Hybrid (`hybrid_easp_lgbm`)")
    ax1.plot(x, p_easp, marker="s", linewidth=1.8, linestyle="--", color="#2563eb", label="EASP-Net v2")
    ax1.plot(x, p_lgb, marker="^", linewidth=1.8, linestyle="-.", color="#059669", label="OptLightGBM_v2")
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=9)
    ax1.set_ylabel("Predicted Purchase Probability (%)", fontsize=10)
    ax1.set_title(f"Prefix Probability Evolution — Val Session {prog['session_id']}", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.8)
    ax1.grid(alpha=0.25)

    ax2.bar(x - 0.17, ev_pos, width=0.34, color="#dc2626", label="Positive Event Logit Sum")
    ax2.bar(x + 0.17, ev_neg, width=0.34, color="#2563eb", label="Negative Event Logit Sum")
    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=9)
    ax2.set_ylabel("Hybrid Event Attribution Sum", fontsize=10)
    ax2.set_title("Prefix Event Polarity Evolution Across Completion", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.8)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_pos_vs_neg_contributions(out_path: Path, exp: dict[str, Any], sid: str) -> None:
    top_pos = exp["top_positive_features"][:7]
    top_neg = exp["top_negative_features"][:7]
    items = [(f"+ {d['feature']}", d["hybrid_attribution"], "#dc2626") for d in reversed(top_pos)] + [
        (f"- {d['feature']}", d["hybrid_attribution"], "#2563eb") for d in reversed(top_neg)
    ]
    names = [it[0] for it in items]
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh(y, vals, color=cols, alpha=0.88, height=0.65)
    ax.axvline(0.0, color="#1e293b", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Hybrid Log-Odds Feature Attribution", fontsize=10)
    ax.set_title(f"Top Positive vs Negative Hybrid Feature Contributions — Session {sid}", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_hybrid_explainability_suite() -> dict[str, Any]:
    t_start = time.perf_counter()
    HYBRID_OUT_DIR.mkdir(parents=True, exist_ok=True)

    eng = HybridEASP_LGBMExplainer()

    # Phase 7: Scientific validation on n=8 validation samples at 50/100/200 steps
    val_report = validate_hybrid_explainer(eng, out_dir=HYBRID_OUT_DIR, n_samples=8, seed=42)

    # Phase 5: Global hybrid analysis across n=24 stratified val samples (both targets x 4 stages)
    global_samples = load_validation_paired_samples(eng.feature_names, n_samples=24, seed=99, min_k=2)
    global_res = analyze_global_hybrid_explanations(eng, global_samples, n_steps=50, baseline_type="train_reference")
    (HYBRID_OUT_DIR / "global_hybrid_summary.json").write_text(json.dumps(global_res, indent=2), encoding="utf-8")

    g_lines = [
        "# Phase 5: Global Hybrid Explainability Report (`hybrid_easp_lgbm`)",
        "",
        f"**Scope:** {HYBRID_SCOPE_LABEL}",
        f"**Dataset Split:** Strictly `val` (`n={global_res['n_validation_samples']}` stratified sequences across `20/40/60/80%`, **zero test data touched**).",
        "",
        "## 1. Component & Stream Balance",
        f"- **Mean Hybrid Event-Stream Share (`|Sum Events|` / total):** `{global_res['sequence_vs_tabular_balance']['mean_hybrid_event_stream_abs_share']:.2%}`",
        f"- **Mean Hybrid Tabular-Stream Share (`|Sum Tabular|` / total):** `{global_res['sequence_vs_tabular_balance']['mean_hybrid_tabular_stream_abs_share']:.2%}`",
        f"- **EASP-Net Internal Adaptive Gate Sequence Weight (mean):** `{global_res['sequence_vs_tabular_balance']['mean_easp_internal_gate_seq_weight']:.2%}`",
        f"- **Component Logit Delta Share:** EASP-Net = `{global_res['component_contribution_patterns']['mean_easp_component_logit_delta_abs_share']:.2%}`, LightGBM = `{global_res['component_contribution_patterns']['mean_lgbm_component_logit_delta_abs_share']:.2%}`",
        "",
        "## 2. Top 15 Global Features (`mean |Phi_feat|`)",
        "",
        "| Rank | Feature | Mean `|Hybrid|` | EASP Weighted (0.15) | LightGBM Weighted (0.85) | Mean Signed |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for rk, row in enumerate(global_res["top_global_features"][:15], start=1):
        g_lines.append(
            f"| {rk} | `{row['feature']}` | {row['mean_abs_hybrid_attr']:.5f} | {row['mean_abs_easp_weighted']:.5f} | {row['mean_abs_lgbm_weighted']:.5f} | {row['mean_signed_hybrid_attr']:+.5f} |"
        )
    g_lines.extend([
        "",
        "## 3. Event-Type Hybrid Attribution Summary",
        "",
        "| Event Type | Count | Mean Signed Hybrid Attr | Mean `|Hybrid Attr|` | Positive Share |",
        "|---|---:|---:|---:|---:|",
    ])
    for ev in global_res["event_type_summary"]:
        g_lines.append(
            f"| `{ev['event_type']}` | {ev['count']} | {ev['mean_signed_hybrid_attr']:+.6f} | {ev['mean_abs_hybrid_attr']:.6f} | {ev['positive_fraction']:.1%} |"
        )
    g_lines.extend(["", "## 4. Prefix Stage Breakdown", "", "| Stage | Count | Mean Hybrid Prob | Mean EASP Prob | Mean LGBM Prob | Seq Stream Share | EASP Comp Share |", "|---|---:|---:|---:|---:|---:|---:|"])
    for st, sr in global_res["stage_stability"].items():
        g_lines.append(
            f"| {st} | {sr['count']} | {sr['mean_hybrid_prob']:.4f} | {sr['mean_easp_prob']:.4f} | {sr['mean_lgbm_prob']:.4f} | {sr['mean_seq_stream_abs_share']:.1%} | {sr['mean_easp_component_logit_share']:.1%} |"
        )
    (HYBRID_OUT_DIR / "global_hybrid_report.md").write_text("\n".join(g_lines), encoding="utf-8")

    # Phase 4: Multi-stage Prefix Progression & Detailed Individual Prediction on a Validation Buyer Session
    tensors, meta = load_v2_sequence_tensors("val", eng.feature_names, max_seq_len=50, subsample_n=None, seed=42)
    X_unscaled_all = pd.read_parquet(OPT_FEAT_DIR / "val_features_v2.parquet", columns=eng.feature_names)[eng.feature_names].to_numpy(dtype=np.float32)

    sid, tgt, stage_inputs = _pick_val_multistage_session(eng.feature_names, tensors, meta, X_unscaled_all)
    prog = analyze_hybrid_prefix_progression(eng, stage_inputs, session_id=sid, true_target=tgt, n_steps=100)
    (HYBRID_OUT_DIR / "hybrid_prefix_progression_summary.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")

    p_lines = [
        f"# Phase 4: Hybrid Prefix Progression Report — Session `{sid}` (`val`, target=`{tgt}`)",
        "",
        "| Stage | Prefix (`k`) | Observed Sequence | Hybrid Prob | EASP Prob | LGBM Prob | EASP Delta (Logit) | LGBM Delta (Logit) | Event Cos vs Prev | Feat Cos vs Prev | Completeness Err |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in prog["stages"]:
        evc = "—" if s["shared_prefix_event_cosine_vs_prev"] is None else f"{s['shared_prefix_event_cosine_vs_prev']:.3f}"
        ftc = "—" if s["feature_attribution_cosine_vs_prev"] is None else f"{s['feature_attribution_cosine_vs_prev']:.3f}"
        p_lines.append(
            f"| {s['stage']} | {s['prefix_length']} | `{s['observed_sequence_pattern']}` | {s['hybrid_probability']:.4f} | {s['easp_net_probability']:.4f} | {s['lightgbm_probability']:.4f} "
            f"| {s['easp_net_logit_delta_weighted']:+.4f} | {s['lightgbm_logit_delta_weighted']:+.4f} | {evc} | {ftc} | {s['completeness_logit_error']:.3e} |"
        )
    (HYBRID_OUT_DIR / "hybrid_prefix_progression_report.md").write_text("\n".join(p_lines), encoding="utf-8")

    # Individual detailed report on 80% prefix
    seq80, raw80 = stage_inputs[max(stage_inputs.keys())]
    ind_exp = eng.explain_hybrid_prediction(seq80, tabular_unscaled=raw80, n_steps=100, baseline_type="train_reference", top_k=10)
    ind_serializable = {k: v for k, v in ind_exp.items() if k != "raw_vectors"}
    (HYBRID_OUT_DIR / "individual_hybrid_explanation.json").write_text(json.dumps(ind_serializable, indent=2), encoding="utf-8")

    i_lines = [
        f"# Individual Hybrid Explanation Report — Val Session `{sid}` (80% Prefix, `k={ind_exp['prefix_length']}`)",
        "",
        f"**Scope:** {ind_exp['explanation_scope']}",
        f"**Observed Sequence:** `{ind_exp['observed_sequence_pattern']}`",
        f"**Predictions:** Hybrid = `{ind_exp['hybrid_probability']:.4f}` (`logit={ind_exp['hybrid_logit']:.4f}`) | EASP-Net = `{ind_exp['easp_net_probability']:.4f}` | LightGBM = `{ind_exp['lightgbm_probability']:.4f}`",
        f"**Prediction Tier (`th_acc={ind_exp['decision_threshold_acc']}`):** `{ind_exp['prediction_category']}` ({ind_exp['prediction_confidence']})",
        f"**Component Logit Shifts (Weighted):** EASP-Net = `{ind_exp['component_contributions']['easp_net_logit_delta_weighted']:+.4f}`, LightGBM = `{ind_exp['component_contributions']['lightgbm_logit_delta_weighted']:+.4f}`",
        f"**Two-Player Prob Shapley Shifts (vs `p0={ind_exp['baselines']['hybrid_baseline_probability']:.4f}`):** EASP-Net = `{ind_exp['component_contributions']['easp_net_prob_shapley']:+.4f}`, LightGBM = `{ind_exp['component_contributions']['lightgbm_prob_shapley']:+.4f}`",
        f"**Completeness (`100` steps):** Logit err = `{ind_exp['completeness']['hybrid_logit_completeness_abs_error']:.3e}`, Prob recon err = `{ind_exp['completeness']['hybrid_prob_reconstruction_error']:.3e}`",
        "",
        "## Observed Events (`1..k`)",
        "",
        "| Pos | Event | Cat L2 | Brand | Price | Attention | Hybrid Attr | Pos | Neg | Rel Importance |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ev in ind_exp["events"]:
        i_lines.append(
            f"| {ev['event_position']} | `{ev['event_type']}` | {ev['category_l2']} | {ev['brand']} | {ev['price']:.2f} | {ev['attention_weight']:.4f} | {ev['hybrid_attribution']:+.5f} | {ev['positive_contribution']:+.5f} | {ev['negative_contribution']:+.5f} | {ev['relative_importance']:+.1%} |"
        )
    i_lines.extend(["", "## Top Positive Hybrid Features", ""])
    for f in ind_exp["top_positive_features"][:5]:
        i_lines.append(f"- **`{f['feature']}`** (`val={f['actual_value']:.4g}`): `{f['hybrid_attribution']:+.5f}` (EASP=`{f['easp_component_attribution']:+.5f}`, LGBM=`{f['lgbm_component_attribution']:+.5f}`)")
    i_lines.extend(["", "## Top Negative Hybrid Features", ""])
    for f in ind_exp["top_negative_features"][:5]:
        i_lines.append(f"- **`{f['feature']}`** (`val={f['actual_value']:.4g}`): `{f['hybrid_attribution']:+.5f}` (EASP=`{f['easp_component_attribution']:+.5f}`, LGBM=`{f['lgbm_component_attribution']:+.5f}`)")
    i_lines.extend(["", f"> **Limitations:** {HYBRID_LIMITATION_NOTE}"])
    (HYBRID_OUT_DIR / "individual_hybrid_report.md").write_text("\n".join(i_lines), encoding="utf-8")

    # Phase 6: Generate all 7 required visualizations strictly from real computed outputs
    _plot_architecture_diagram(HYBRID_OUT_DIR / "hybrid_explanation_architecture.png", eng)
    _plot_global_feature_importance(HYBRID_OUT_DIR / "global_hybrid_feature_importance.png", global_res)
    _plot_hybrid_waterfall(HYBRID_OUT_DIR / "hybrid_prediction_waterfall.png", ind_exp, sid)
    _plot_event_timeline(HYBRID_OUT_DIR / "hybrid_event_attribution_timeline.png", ind_exp, sid)
    _plot_easp_vs_lgbm_comparison(
        HYBRID_OUT_DIR / "easp_vs_lgbm_contribution_comparison.png",
        [{"component_patterns": {
            "easp": global_res["component_contribution_patterns"]["mean_easp_component_logit_delta_abs_share"],
            "lgbm": global_res["component_contribution_patterns"]["mean_lgbm_component_logit_delta_abs_share"],
        }}],
        prog,
    )
    _plot_prefix_progression(HYBRID_OUT_DIR / "hybrid_prefix_progression_explanation.png", prog)
    _plot_pos_vs_neg_contributions(HYBRID_OUT_DIR / "hybrid_pos_vs_neg_contributions.png", ind_exp, sid)

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "session_id": sid,
        "true_target": tgt,
        "elapsed_sec": elapsed,
        "all_validation_checks_passed": val_report["all_checks_passed"],
    }
    print(f"Hybrid Explainability Suite complete in {elapsed:.1f}s | session={sid} (true={tgt}) | validation_passed={val_report['all_checks_passed']}")
    return summary


if __name__ == "__main__":
    run_hybrid_explainability_suite()
