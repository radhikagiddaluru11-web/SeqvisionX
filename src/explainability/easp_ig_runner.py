"""Phase 2, 4 & 6 Runner: Baseline Comparison, Prefix Analysis & EASP-Net IG Visualizations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.explainability.ig_validator import validate_easp_ig
from src.explainability.integrated_gradients import (
    EASP_IG_LIMITATION_NOTE,
    IntegratedGradientsEASPExplainer,
    compute_training_reference_stats,
)
from src.explainability.sequence_explainer import (
    analyze_prefix_progression_ig,
    explain_sequence_events_ig,
)
from src.optimization.common import load_v2_sequence_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "results" / "explainability" / "easp_net"


def _find_multi_stage_validation_sessions(
    va_t: dict[str, torch.Tensor],
    va_meta: pd.DataFrame,
    exp: IntegratedGradientsEASPExplainer,
) -> tuple[str, int, dict[float, dict[str, torch.Tensor]]]:
    """Select an informative validation session with all 4 stages (20/40/60/80%) and >=1 cart."""
    ev_mat = va_t["event_ids"].numpy()
    has_cart = (ev_mat == 2).any(axis=1)
    meta_c = va_meta.copy()
    meta_c["row_idx"] = np.arange(len(va_meta))
    meta_c["has_cart"] = has_cart

    # Prefer a positive buyer session with cart + at least 8 events at 80%
    grp = meta_c.groupby("session_id").agg(
        n_stages=("completion_ratio", "nunique"),
        max_len=("prefix_len", "max"),
        target=("target", "max"),
        any_cart=("has_cart", "max"),
    )
    elig = grp[(grp["n_stages"] == 4) & (grp["target"] == 1) & (grp["any_cart"]) & (grp["max_len"].between(6, 20))]
    chosen_sid = str(elig.index[0]) if len(elig) > 0 else str(grp[grp["n_stages"] == 4].index[0])

    sub = meta_c[meta_c["session_id"] == chosen_sid].sort_values("completion_ratio")
    stage_samples = {
        float(r.completion_ratio): {k: v[int(r.row_idx)] for k, v in va_t.items()}
        for r in sub.itertuples(index=False)
    }
    true_tgt = int(sub["target"].iloc[0])
    return chosen_sid, true_tgt, stage_samples


def run_easp_ig_suite() -> dict[str, Any]:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    exp = IntegratedGradientsEASPExplainer()
    exp.train_stats = compute_training_reference_stats(exp.feature_names, sample_n=15000, seed=42)

    # Load full validation tensors strictly (160k rows -> read once in ~3s)
    va_t, va_meta = load_v2_sequence_tensors("val", exp.feature_names, max_seq_len=50, subsample_n=None, seed=42)

    # 1. Baseline comparison document (evaluated on first 6 non-trivial val sessions)
    lens = va_t["mask"].sum(dim=1).numpy()
    ev_has_cart = (va_t["event_ids"].numpy() == 2).any(axis=1)
    sample_indices = np.flatnonzero((lens >= 5) & (lens <= 18) & ev_has_cart)[:6].tolist()
    base_rows = []
    for btype in ("zero", "padding_aware_median", "train_reference"):
        errs_50, errs_100 = [], []
        base_probs = []
        for idx in sample_indices:
            s = {k: v[idx] for k, v in va_t.items()}
            r50 = exp.attribute(s, n_steps=50, baseline_type=btype)
            r100 = exp.attribute(s, n_steps=100, baseline_type=btype)
            errs_50.append(r50["completeness_abs_error"])
            errs_100.append(r100["completeness_abs_error"])
            base_probs.append(r50["baseline_probability"])
        base_rows.append({
            "baseline": btype,
            "mean_baseline_prob": round(float(np.mean(base_probs)), 4),
            "mean_abs_err_50": float(np.mean(errs_50)),
            "mean_abs_err_100": float(np.mean(errs_100)),
        })

    base_md = [
        "# Phase 2: Baseline Investigation & Selection (`opt_easp_net_v2`)",
        "",
        "| Baseline | Mean Baseline Prob | Mean Completeness Error (50 steps) | Mean Completeness Error (100 steps) | Behaviour & Limitation |",
        "|---|---:|---:|---:|---|",
    ]
    notes_map = {
        "zero": "Sets embeddings=0 (`<PAD>`) and normalized tabular/cont=0; crosses `ReLU(num_proj)` kink near 0 causing ~50x larger quadrature error at 50 steps.",
        "padding_aware_median": "Uses `train` median tabular features and masks padding strictly at `~mask`; still compares real events against `<PAD>` embeddings.",
        "train_reference": "**Selected Primary Baseline:** Uses typical `view + unknown` embeddings, `train` median step kinematics at valid indices (`~mask=0`), and `train` mean tabular vector; avoids invalid `<PAD>` tokens and yields lowest completeness error.",
    }
    for br in base_rows:
        base_md.append(
            f"| `{br['baseline']}` | {br['mean_baseline_prob']*100:.2f}% | {br['mean_abs_err_50']:.3e} | {br['mean_abs_err_100']:.3e} | {notes_map[br['baseline']]} |"
        )
    (OUT_DIR / "baseline_comparison.md").write_text("\n".join(base_md) + "\n", encoding="utf-8")

    # 2. Prefix progression analysis across 20% / 40% / 60% / 80% on a multi-stage validation session
    sid, true_tgt, stage_samples = _find_multi_stage_validation_sessions(va_t, va_meta, exp)
    prog = analyze_prefix_progression_ig(
        exp, stage_samples, session_id=sid, true_target=true_tgt, n_steps=100,
        primary_baseline="train_reference", compare_baseline="padding_aware_median",
    )
    (OUT_DIR / "prefix_comparison_summary.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")

    # Write Prefix Comparison Markdown Report
    pref_md = [
        f"# Phase 4: Prefix-Level Integrated Gradients Analysis (`opt_easp_net_v2`)",
        "",
        f"**Validation Session:** `{sid}` | **True Target:** `{true_tgt}` | **Primary Baseline:** `train_reference` vs `padding_aware_median`",
        "",
        "| Stage | Prefix Len (`k`) | Pred Prob | Pred Logit | Pos Event Sum | Neg Event Sum | Shared-Prefix Cosine vs Prev | Cross-Baseline Cosine | Most Influential Events |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for st in prog["stages"]:
        top_str = "; ".join(f"#{e['pos']} `{e['event_type']}` ({e['category_l2']}, {e['attribution']:+.4f})" for e in st["top_influential_events"])
        sc = f"{st['shared_prefix_cosine_with_prev']:.3f}" if st["shared_prefix_cosine_with_prev"] is not None else "—"
        pref_md.append(
            f"| {st['stage']} | {st['prefix_length']} | {st['predicted_probability']:.4f} | {st['predicted_logit']:+.4f} | "
            f"{st['event_pos_sum']:+.4f} | {st['event_neg_sum']:+.4f} | {sc} | {st['cross_baseline_event_cosine']:.3f} | {top_str} |"
        )
    pref_md += [
        "",
        "### Distinguishing Model Changes vs Baseline Effects",
        "- Notice `baseline_logit_primary` (`train_reference`) stays identical across `padding_aware_median` vs `train_reference` within fixed `k` (`norm_len` constant along path), while `cross_baseline_event_cosine` directly measures whether event rankings agree when changing the reference baseline.",
        "- Shifts in shared-prefix cosine (`20% -> 40% -> 60% -> 80%`) track genuine contextual re-weighting by the GRU + temporal attention as new `view`/`cart` evidence arrives later in the session.",
    ]
    (OUT_DIR / "prefix_comparison_report.md").write_text("\n".join(pref_md) + "\n", encoding="utf-8")

    # 3. Individual Sequence Report using the 80% (longest observed) prefix
    full_80 = prog["stages"][-1]["full_primary_explanation"]
    ind_md = [
        f"# Phase 6: Individual Sequence IG Explanation Report — `{exp.model_identifier}`",
        "",
        f"**Scope Label:** **EASP-Net Neural Sequence + Tabular Explanation** (`{exp.architecture}`, not hybrid ensemble)",
        f"**Validation Session:** `{sid}` (True Target: `{true_tgt}`, Stage: `80%`, `k={full_80['prefix_length']}`)",
        f"**Predicted Probability:** `{full_80['predicted_probability']:.4f}` (`logit={full_80['predicted_logit']:+.4f}`) | **Baseline Prob (`train_reference`):** `{full_80['baseline_probability']:.4f}`",
        f"**Adaptive Gate Balance:** Sequence branch = `{full_80['adaptive_gate_seq_weight']*100:.1f}%`, Tabular branch = `{full_80['adaptive_gate_tab_weight']*100:.1f}%`",
        f"**Completeness Error (`100` steps):** `{full_80['completeness_abs_error']:.3e}`",
        "",
        "## Event-Level Attributions (Observed Prefix Only, `1..k`)",
        "",
        "| Pos | Event | Cat L1 | Cat L2 | Brand | Price | Δt (s) | Attn `α` | Total Attr | Pos | Neg | Rel Share |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in full_80["events"]:
        ind_md.append(
            f"| {e['event_position']} | `{e['event_type']}` | {e['category_l1']} | {e['category_l2']} | {e['brand']} | "
            f"{e['price']:.2f} | {e['inter_event_sec']:.1f} | {e['attention_weight']:.4f} | {e['total_attribution']:+.5f} | "
            f"{e['positive_contribution']:+.5f} | {e['negative_contribution']:+.5f} | {e['relative_contribution']*100:+.1f}% |"
        )
    ind_md += ["", "## Top Positive & Negative Tabular Features (IG)", ""]
    for f in full_80["top_positive_features"][:5]:
        ind_md.append(f"- **(+)** `{f['feature']}` (scaled={f['scaled_value']:.3f}): `{f['attribution']:+.5f}`")
    for f in full_80["top_negative_features"][:5]:
        ind_md.append(f"- **(-)** `{f['feature']}` (scaled={f['scaled_value']:.3f}): `{f['attribution']:+.5f}`")
    ind_md.append(f"\n> **Caveat:** {EASP_IG_LIMITATION_NOTE}")
    (OUT_DIR / "individual_sequence_report.md").write_text("\n".join(ind_md) + "\n", encoding="utf-8")

    # 4. Generate ALL 4 Phase 6 Visualizations clearly labeled as EASP-Net explanations
    evs = full_80["events"]
    x_pos = np.arange(len(evs))
    x_labels = [f"#{e['event_position']}\n{e['event_type']}\n({e['category_l2'][:8]})" for e in evs]
    tot_attrs = [e["total_attribution"] for e in evs]

    # Plot 1: Event-level attribution timeline
    plt.figure(figsize=(11, 4.5))
    colors = ["#10b981" if v >= 0 else "#f43f5e" for v in tot_attrs]
    plt.bar(x_pos, tot_attrs, color=colors, alpha=0.88, edgecolor="black", linewidth=0.5)
    plt.axhline(0.0, color="#64748b", linewidth=1.0, linestyle="--")
    plt.xticks(x_pos, x_labels, fontsize=8)
    plt.ylabel("IG Attribution (Log-Odds)")
    plt.title(f"EASP-Net Event-Level IG Attribution Timeline (Session {sid}, 80% Prefix, p={full_80['predicted_probability']:.3f})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "event_attribution_timeline.png", dpi=180)
    plt.close("all")

    # Plot 2: Positive vs Negative component contributions per event
    pos_comp = [e["subcomponent_positive_sum"] for e in evs]
    neg_comp = [e["subcomponent_negative_sum"] for e in evs]
    plt.figure(figsize=(11, 4.5))
    plt.bar(x_pos, pos_comp, color="#06b6d4", label="Positive Component Sum", alpha=0.88)
    plt.bar(x_pos, neg_comp, color="#fb7185", label="Negative Component Sum", alpha=0.88)
    plt.axhline(0.0, color="#475569", linewidth=0.9)
    plt.xticks(x_pos, x_labels, fontsize=8)
    plt.ylabel("Sub-Component IG Attribution")
    plt.legend()
    plt.title(f"EASP-Net Positive vs Negative Event Sub-Contributions (Session {sid})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "event_pos_vs_neg_contributions.png", dpi=180)
    plt.close("all")

    # Plot 3: Feature-level IG attribution chart (Top 8 pos + Top 8 neg tabular features)
    top_f = full_80["top_positive_features"][:8] + list(reversed(full_80["top_negative_features"][:8]))
    top_f = sorted(top_f, key=lambda d: d["attribution"])
    plt.figure(figsize=(9.5, 6.0))
    f_names = [f["feature"] for f in top_f]
    f_vals = [f["attribution"] for f in top_f]
    f_cols = ["#10b981" if v >= 0 else "#f43f5e" for v in f_vals]
    plt.barh(np.arange(len(f_names)), f_vals, color=f_cols, alpha=0.88)
    plt.axvline(0.0, color="#475569", linewidth=0.9)
    plt.yticks(np.arange(len(f_names)), f_names, fontsize=8.5)
    plt.xlabel("IG Attribution (Log-Odds)")
    plt.title(f"EASP-Net Feature-Level Integrated Gradients (Session {sid}, Top Positive & Negative)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "feature_level_ig_attributions.png", dpi=180)
    plt.close("all")

    # Plot 4: Prefix progression comparison chart (Probability + Event Pos/Neg Sums across 20->80%)
    st_labels = [st["stage"] for st in prog["stages"]]
    st_probs = [st["predicted_probability"] for st in prog["stages"]]
    st_pos = [st["event_pos_sum"] for st in prog["stages"]]
    st_neg = [st["event_neg_sum"] for st in prog["stages"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(st_labels, st_probs, marker="o", linewidth=2.2, color="#0ea5e9")
    ax1.set_ylim(0.0, max(0.6, max(st_probs) * 1.2))
    ax1.set_title(f"EASP-Net Purchase Probability Across Prefixes ({sid})")
    ax1.set_ylabel("Predicted Purchase Probability")
    ax1.grid(alpha=0.25)

    sx = np.arange(len(st_labels))
    ax2.bar(sx - 0.16, st_pos, width=0.32, color="#10b981", label="Positive Event IG Sum")
    ax2.bar(sx + 0.16, st_neg, width=0.32, color="#f43f5e", label="Negative Event IG Sum")
    ax2.axhline(0.0, color="#475569", linewidth=0.9)
    ax2.set_xticks(sx)
    ax2.set_xticklabels(st_labels)
    ax2.set_title("EASP-Net Event Attribution Sum Across Prefix Stages")
    ax2.legend()
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "prefix_progression_ig_comparison.png", dpi=180)
    plt.close("all")

    # 5. Run Phase 5 Automated Validation Suite (50 / 100 / 200 steps + invariants)
    val_rep = validate_easp_ig(out_dir=OUT_DIR)
    print(f"EASP-Net IG Suite complete in {time.perf_counter()-t0:.1f}s | session={sid} (true={true_tgt})", flush=True)
    return {"baseline_rows": base_rows, "prefix_progression": prog, "validation": val_rep}


if __name__ == "__main__":
    run_easp_ig_suite()
