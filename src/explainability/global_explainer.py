"""Phase 8.3: Global XAI orchestration, explanation consistency & faithfulness audits, and plots."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from scipy.stats import spearmanr

from src.explainability.sequence_explainer import (
    explain_easp_sequence_instance,
    generate_behavioural_counterfactual,
)
from src.explainability.shap_explainer import (
    compute_permutation_importance_pr_auc,
    compute_tree_shap_values,
    format_local_shap_explanation,
)
from src.feature_engineering.feature_validation import ALL_FEATURE_COLS
from src.models.easp_net import EASPNet
from src.models.seq_backbone import load_sequence_split_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_explainability_suite() -> dict[str, Any]:
    t0 = time.perf_counter()
    viz_dir = PROJECT_ROOT / "visualizations" / "explainability"
    viz_dir.mkdir(parents=True, exist_ok=True)
    res_dir = PROJECT_ROOT / "results"

    base_res = json.loads((res_dir / "baseline_results.json").read_text(encoding="utf-8"))
    prop_res = json.loads((res_dir / "proposed_results.json").read_text(encoding="utf-8"))

    lgb_model = joblib.load(PROJECT_ROOT / "checkpoints" / "baselines" / "lightgbm.joblib")
    xgb_model = joblib.load(PROJECT_ROOT / "checkpoints" / "baselines" / "xgboost.joblib")
    seqdt_model = joblib.load(PROJECT_ROOT / "checkpoints" / "proposed" / "seqdt.joblib")

    lgb_thresh = float(base_res["models"]["lightgbm"]["val_metrics"]["threshold"])
    seqdt_thresh = float(prop_res["models"]["seqdt"]["val_metrics"]["threshold"])
    easp_thresh = float(prop_res["models"]["easp_net"]["val_metrics"]["threshold"])

    df_te = pd.read_parquet(PROJECT_ROOT / "datasets" / "processed" / "features" / "test_clean_features.parquet")
    X_te = df_te[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_te = df_te["target"].to_numpy(dtype=int)
    ratios_te = df_te["completion_ratio"].to_numpy(dtype=float)

    # 1. Stratified 2,000-sample subset (500 per completion ratio) for global TreeSHAP & consistency
    rng = np.random.default_rng(42)
    sample_indices = []
    for r in (0.2, 0.4, 0.6, 0.8):
        pool = np.where(ratios_te == r)[0]
        chosen = rng.choice(pool, size=min(500, len(pool)), replace=False)
        sample_indices.append(chosen)
    idx_global = np.concatenate(sample_indices)
    X_sub = X_te[idx_global]
    y_sub = y_te[idx_global]
    ratios_sub = ratios_te[idx_global]

    print("Computing TreeSHAP for LightGBM, XGBoost, and SeqDT (2,000 test prefixes)...", flush=True)
    sv_lgb = compute_tree_shap_values(lgb_model, X_sub)
    sv_xgb = compute_tree_shap_values(xgb_model, X_sub)
    sv_seqdt = compute_tree_shap_values(seqdt_model, X_sub)

    def _global_ranking(sv: np.ndarray) -> list[dict[str, Any]]:
        imp = np.mean(np.abs(sv), axis=0)
        mean_signed = np.mean(sv, axis=0)
        order = np.argsort(imp)[::-1]
        return [
            {
                "feature": ALL_FEATURE_COLS[j],
                "mean_abs_shap": round(float(imp[j]), 5),
                "mean_signed_shap": round(float(mean_signed[j]), 5),
            }
            for j in order
        ]

    g_lgb = _global_ranking(sv_lgb)
    g_xgb = _global_ranking(sv_xgb)
    g_seqdt = _global_ranking(sv_seqdt)

    # Global rank consistency across models (Spearman between mean |SHAP| vectors)
    imp_lgb_vec = np.mean(np.abs(sv_lgb), axis=0)
    imp_xgb_vec = np.mean(np.abs(sv_xgb), axis=0)
    imp_sdt_vec = np.mean(np.abs(sv_seqdt), axis=0)
    cons_lgb_xgb = round(float(spearmanr(imp_lgb_vec, imp_xgb_vec).statistic), 4)
    cons_lgb_sdt = round(float(spearmanr(imp_lgb_vec, imp_sdt_vec).statistic), 4)

    # Cross-prefix consistency within LightGBM (20% vs 80% global |SHAP| rank correlation)
    imp_20 = np.mean(np.abs(sv_lgb[ratios_sub == 0.2]), axis=0)
    imp_80 = np.mean(np.abs(sv_lgb[ratios_sub == 0.8]), axis=0)
    cons_20_80 = round(float(spearmanr(imp_20, imp_80).statistic), 4)

    # 2. Permutation Feature Importance on 20,000 test_clean samples for LightGBM
    print("Computing Permutation Feature Importance (PR-AUC drop on 20k test_clean)...", flush=True)
    idx_perm = rng.choice(len(X_te), size=min(20000, len(X_te)), replace=False)
    perm_lgb = compute_permutation_importance_pr_auc(lgb_model, X_te[idx_perm], y_te[idx_perm], ALL_FEATURE_COLS, n_repeats=3, seed=42)

    # 3. EASP-Net Sequence Attention, Gate Weighting & Faithfulness Audit
    print("Loading EASP-Net checkpoint & running sequence-event perturbation audit...", flush=True)
    ckpt = torch.load(PROJECT_ROOT / "checkpoints" / "proposed" / "easp_net.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    ncfg = cfg["neural"]
    ecfg = cfg["easp_net"]
    easp = EASPNet(
        ckpt["vocab_sizes"], tabular_dim=ckpt["tabular_dim"],
        d_model=int(ncfg["d_model"]), hidden_dim=int(ncfg["hidden_dim"]),
        num_layers=int(ncfg["num_layers"]), dropout=float(ncfg["dropout"]),
        max_seq_len=int(ncfg["max_seq_len"]), bottleneck_dim=int(ecfg["bottleneck_dim"]),
        num_trees=int(ecfg["num_trees"]), tree_depth=int(ecfg["tree_depth"]),
        backbone_type="gru",
    )
    easp.load_state_dict(ckpt["state_dict"])
    easp.eval()
    best_tau = float(ckpt["train_info"]["best_tau"])

    seq_dir = Path(cfg["sequences_dir"])
    feat_dir = Path(cfg["features_dir"])
    te_t, _ = load_sequence_split_tensors(
        seq_dir / "test_clean_prefixes.parquet",
        feat_dir / "test_clean_features_scaled.parquet",
        ALL_FEATURE_COLS,
        int(ncfg["max_seq_len"]),
    )

    # Gate weight across completion stages (2,000 samples per ratio)
    gate_by_stage: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for r in (0.2, 0.4, 0.6, 0.8):
            pool = np.where(ratios_te == r)[0]
            sel = torch.from_numpy(rng.choice(pool, size=min(2000, len(pool)), replace=False))
            out_g = easp(
                te_t["event_ids"][sel], te_t["cat1_ids"][sel], te_t["cat2_ids"][sel],
                te_t["brand_ids"][sel], te_t["cont_feats"][sel], te_t["mask"][sel],
                te_t["tabular"][sel], te_t["prefix_len"][sel], tau=best_tau,
            )
            g_mean = float(out_g["gate"].mean().item())
            lp = out_g["leaf_probs"].numpy()
            avg_ent = float((-lp * np.log(np.clip(lp, 1e-9, 1.0))).sum(axis=-1).mean())
            gate_by_stage[f"{int(r*100)}%"] = {
                "sequence_gate_weight": round(g_mean, 4),
                "tabular_gate_weight": round(1.0 - g_mean, 4),
                "mean_tree_routing_entropy": round(avg_ent, 4),
            }

    # Select 6 concrete local examples (3 positive, 3 negative across different completion ratios)
    pos_indices = np.where((y_te == 1) & (df_te["prefix_len"].to_numpy() >= 3))[0]
    neg_indices = np.where((y_te == 0) & (df_te["prefix_len"].to_numpy() >= 3))[0]
    chosen_local = [int(pos_indices[0]), int(pos_indices[min(100, len(pos_indices)-1)]), int(pos_indices[min(500, len(pos_indices)-1)]),
                    int(neg_indices[0]), int(neg_indices[min(100, len(neg_indices)-1)]), int(neg_indices[min(500, len(neg_indices)-1)])]

    # Also compute faithfulness correlation across 120 EASP-Net prefixes with k >= 3
    faith_pool = np.where(df_te["prefix_len"].to_numpy() >= 3)[0]
    faith_sel = rng.choice(faith_pool, size=min(120, len(faith_pool)), replace=False)
    faith_corrs = []
    for idx_f in faith_sel:
        samp = {k: v[int(idx_f)] for k, v in te_t.items()}
        exp_f = explain_easp_sequence_instance(easp, samp, ALL_FEATURE_COLS, X_te[int(idx_f)], easp_thresh, tau=best_tau)
        faith_corrs.append(exp_f["attention_perturbation_spearman"])

    local_examples: list[dict[str, Any]] = []
    for idx_ex in chosen_local:
        x_row = X_te[idx_ex]
        p_lgb = float(lgb_model.predict_proba(x_row.reshape(1, -1))[0, 1])
        sv_row = compute_tree_shap_values(lgb_model, x_row.reshape(1, -1))[0]
        lgb_exp = format_local_shap_explanation(p_lgb, lgb_thresh, x_row, sv_row, ALL_FEATURE_COLS)
        seqdt_path = seqdt_model.explain_decision_path(x_row)
        samp = {k: v[idx_ex] for k, v in te_t.items()}
        easp_exp = explain_easp_sequence_instance(easp, samp, ALL_FEATURE_COLS, x_row, easp_thresh, tau=best_tau)
        cf_lgb = generate_behavioural_counterfactual(lgb_model, x_row, ALL_FEATURE_COLS, lgb_thresh)

        local_examples.append({
            "session_id": str(df_te.iloc[idx_ex]["session_id"]),
            "true_target": int(y_te[idx_ex]),
            "completion_ratio": float(ratios_te[idx_ex]),
            "prefix_len": int(df_te.iloc[idx_ex]["prefix_len"]),
            "lightgbm_shap_explanation": lgb_exp,
            "seqdt_decision_path": seqdt_path,
            "easp_net_explanation": easp_exp,
            "lightgbm_counterfactual": cf_lgb,
        })

    # 4. Generate Explainability Visualizations
    _plot_top_shap(g_lgb[:15], "LightGBM Global Feature Importance (Mean |TreeSHAP|)", viz_dir / "global_shap_lightgbm.png", "#38bdf8")
    _plot_top_shap(g_seqdt[:15], "SeqDT Global Feature Importance (Mean |TreeSHAP|)", viz_dir / "global_shap_seqdt.png", "#a78bfa")
    _plot_gate_by_stage(gate_by_stage, viz_dir / "easp_gate_by_completion.png")
    _plot_local_example(local_examples[0], viz_dir / "local_explanation_example.png")

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "process_rss_mb": round(rss_mb, 2),
        "consistency_metrics": {
            "spearman_lgb_vs_xgb_global_shap": cons_lgb_xgb,
            "spearman_lgb_vs_seqdt_global_shap": cons_lgb_sdt,
            "spearman_lgb_20pct_vs_80pct": cons_20_80,
            "mean_easp_attention_vs_perturbation_spearman": round(float(np.mean(faith_corrs)), 4),
        },
        "global_shap_lightgbm_top20": g_lgb[:20],
        "global_shap_xgboost_top20": g_xgb[:20],
        "global_shap_seqdt_top20": g_seqdt[:20],
        "permutation_importance_lightgbm_top15": perm_lgb[:15],
        "easp_gate_by_completion": gate_by_stage,
        "local_examples": local_examples,
    }
    (res_dir / "explainability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_explainability_report(summary, res_dir / "explainability_report.md")
    print(f"Phase 8 XAI complete in {summary['runtime_seconds']}s | RSS={rss_mb:.1f} MB", flush=True)
    return summary


def _plot_top_shap(items: list[dict[str, Any]], title: str, out_path: Path, color: str) -> None:
    feats = [d["feature"] for d in reversed(items)]
    vals = [d["mean_abs_shap"] for d in reversed(items)]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    ax.barh(feats, vals, color=color, edgecolor="none")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_gate_by_stage(gate_by_stage: dict[str, dict[str, float]], out_path: Path) -> None:
    stages = list(gate_by_stage.keys())
    seq_w = [gate_by_stage[s]["sequence_gate_weight"] for s in stages]
    tab_w = [gate_by_stage[s]["tabular_gate_weight"] for s in stages]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    x = np.arange(len(stages))
    ax.bar(x - 0.18, seq_w, width=0.35, label="Sequence Branch Gate (g)", color="#38bdf8")
    ax.bar(x + 0.18, tab_w, width=0.35, label="Behavioural Summary Gate (1-g)", color="#818cf8")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean Adaptive Gate Weight")
    ax.set_title("EASP-Net Adaptive Branch Weighting Across Completion Stages")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_local_example(example: dict[str, Any], out_path: Path) -> None:
    ev_rows = example["easp_net_explanation"]["event_contributions"]
    steps = [f"{r['step']}:{r['event_type']}" for r in ev_rows]
    attns = [r["attention_weight"] for r in ev_rows]
    perts = [r["leave_one_out_prob_delta"] for r in ev_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    ax1.bar(steps, attns, color="#22d3ee")
    ax1.set_title(f"EASP-Net Event Attention (p={example['easp_net_explanation']['predicted_probability']:.3f})")
    ax1.set_ylabel("Attention Weight α_t")
    ax1.tick_params(axis="x", rotation=40)

    colors = ["#10b981" if v >= 0 else "#f43f5e" for v in perts]
    ax2.bar(steps, perts, color=colors)
    ax2.axhline(0.0, color="#94a3b8", linewidth=0.8)
    ax2.set_title("Leave-One-Event-Out ΔProb (Perturbation)")
    ax2.set_ylabel("Δ P(purchase)")
    ax2.tick_params(axis="x", rotation=40)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _write_explainability_report(summary: dict[str, Any], out_md: Path) -> None:
    cm = summary["consistency_metrics"]
    lines = [
        "# Phase 8: Explainable AI (XAI) Analysis Report",
        "",
        f"**Generated:** {summary['generated_at']}  ",
        f"**Runtime:** {summary['runtime_seconds']}s | **Peak RSS:** {summary['process_rss_mb']} MB",
        "",
        "## 1. Explanation Consistency & Faithfulness Metrics",
        f"- **Global TreeSHAP Spearman Rank Consistency (`LightGBM` vs `XGBoost`):** `{cm['spearman_lgb_vs_xgb_global_shap']}`",
        f"- **Global TreeSHAP Spearman Rank Consistency (`LightGBM` vs `SeqDT`):** `{cm['spearman_lgb_vs_seqdt_global_shap']}`",
        f"- **Cross-Stage Consistency (`LightGBM` 20% vs 80% global |SHAP|):** `{cm['spearman_lgb_20pct_vs_80pct']}`",
        f"- **EASP-Net Attention vs. Leave-One-Event-Out Perturbation Faithfulness (Spearman ρ, n=120):** `{cm['mean_easp_attention_vs_perturbation_spearman']}`",
        "",
        "## 2. Top 12 Global Behavioural Drivers (LightGBM TreeSHAP & Permutation Importance)",
        "",
        "| Rank | Feature (TreeSHAP) | Mean |SHAP| | Mean Signed SHAP | Top Permutation Feature | PR-AUC Drop |",
        "|---:|---|---:|---:|---|---:|",
    ]
    for i in range(12):
        g = summary["global_shap_lightgbm_top20"][i]
        p = summary["permutation_importance_lightgbm_top15"][i]
        lines.append(
            f"| {i+1} | `{g['feature']}` | {g['mean_abs_shap']:.5f} | {g['mean_signed_shap']:+.5f} | "
            f"`{p['feature']}` | {p['mean_pr_auc_drop']:.5f} |"
        )
    lines.extend([
        "",
        "## 3. EASP-Net Adaptive Gate & Tree Entropy Across Completion Stages",
        "",
        "| Stage | Sequence Gate `g` | Behavioural Summary Gate `1-g` | Mean Tree Routing Entropy |",
        "|---|---:|---:|---:|",
    ])
    for stg, vals in summary["easp_gate_by_completion"].items():
        lines.append(
            f"| {stg} | {vals['sequence_gate_weight']:.4f} | {vals['tabular_gate_weight']:.4f} | {vals['mean_tree_routing_entropy']:.4f} |"
        )
    lines.extend([
        "",
        "## 4. Local Explanation & Counterfactual Sample Summary",
    ])
    for ex in summary["local_examples"][:3]:
        lg = ex["lightgbm_shap_explanation"]
        ea = ex["easp_net_explanation"]
        cf = ex["lightgbm_counterfactual"]
        top_pos = ", ".join(f"`{d['feature']}` (+{d['shap_value']:.3f})" for d in lg["positive_contributions"][:3])
        lines.append(
            f"- **Session `{ex['session_id']}` (true={ex['true_target']}, ratio={ex['completion_ratio']}, k={ex['prefix_len']}):** "
            f"LightGBM `p={lg['predicted_probability']:.3f}` ({lg['prediction_category']}); "
            f"EASP-Net `p={ea['predicted_probability']:.3f}` (`g_seq={ea['mean_adaptive_gate_seq_weight']:.2f}`); "
            f"Top drivers: {top_pos or 'none'}."
        )
        if cf:
            lines.append(
                f"  - *Verified Counterfactual:* {'; '.join(cf['proposed_behavioural_changes'])} → "
                f"`p: {cf['original_probability']:.3f} -> {cf['counterfactual_probability']:.3f}` (crosses threshold={cf['crosses_threshold']})."
            )
    lines.append(
        "\n> **Causation Caveat:** All SHAP, permutation, and perturbation scores measure model sensitivity to observed features and do not prove real-world causal purchase drivers."
    )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def generate_standalone_lgbm_shap_deliverables(
    checkpoint_path: Path | str | None = None,
    schema_path: Path | str | None = None,
    val_features_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    n_global_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate global & local SHAP reports and plots for opt_lightgbm_v2 strictly on validation data."""
    import shap
    from src.explainability.local_explainer import explain_local_prediction
    from src.explainability.shap_explainer import (
        COMPONENT_SCOPE_LABEL,
        DEFAULT_OPT_LGBM_CKPT,
        DEFAULT_OPT_SCHEMA_V2,
        EXPLANATION_LIMITATION_NOTE,
        StandaloneTreeSHAPExplainer,
    )

    t0 = time.perf_counter()
    ckpt = Path(checkpoint_path) if checkpoint_path else DEFAULT_OPT_LGBM_CKPT
    schema = Path(schema_path) if schema_path else DEFAULT_OPT_SCHEMA_V2
    val_p = Path(val_features_path) if val_features_path else (PROJECT_ROOT / "datasets" / "processed" / "features_v2" / "val_features_v2.parquet")
    res_dir = Path(out_dir) if out_dir else (PROJECT_ROOT / "results" / "explainability")
    res_dir.mkdir(parents=True, exist_ok=True)

    explainer = StandaloneTreeSHAPExplainer(checkpoint_path=ckpt, schema_path=schema, model_identifier=ckpt.stem)
    fnames = explainer.feature_names

    # Load STRICTLY validation data (zero test set access!)
    df_va = pd.read_parquet(val_p, columns=["target", "completion_ratio", *fnames])
    rng = np.random.default_rng(seed)
    idx_parts = []
    ratios_all = df_va["completion_ratio"].to_numpy(dtype=float)
    per_stage = max(50, n_global_samples // 4)
    for r in (0.2, 0.4, 0.6, 0.8):
        pool = np.flatnonzero(ratios_all == r)
        idx_parts.append(rng.choice(pool, size=min(per_stage, len(pool)), replace=False))
    idx_sub = np.concatenate(idx_parts)

    df_sub = df_va.iloc[idx_sub].reset_index(drop=True)
    batch = explainer.explain_batch(df_sub)
    sv = batch["shap_values"]
    X_sub = batch["X"]
    probs_sub = batch["predicted_probabilities"]
    ratios_sub = df_sub["completion_ratio"].to_numpy(dtype=float)

    mean_abs = np.mean(np.abs(sv), axis=0)
    mean_signed = np.mean(sv, axis=0)
    pos_rate = np.mean(sv > 0, axis=0)
    order = np.argsort(mean_abs)[::-1]

    global_ranking = [
        {
            "rank": rank + 1,
            "feature": fnames[j],
            "mean_abs_shap": round(float(mean_abs[j]), 6),
            "mean_signed_shap": round(float(mean_signed[j]), 6),
            "positive_impact_fraction": round(float(pos_rate[j]), 4),
        }
        for rank, j in enumerate(order)
    ]

    # Stage-wise top-10 global stability (strictly on validation)
    stage_top: dict[str, list[dict[str, Any]]] = {}
    for r in (0.2, 0.4, 0.6, 0.8):
        m = ratios_sub == r
        imp_r = np.mean(np.abs(sv[m]), axis=0)
        ord_r = np.argsort(imp_r)[::-1][:10]
        stage_top[f"{int(r*100)}%"] = [
            {"feature": fnames[j], "mean_abs_shap": round(float(imp_r[j]), 6)} for j in ord_r
        ]

    # 1. SHAP Summary Beeswarm Plot
    exp_all = shap.Explanation(values=sv, base_values=np.full(len(sv), batch["base_value"]), data=X_sub, feature_names=fnames)
    beeswarm_path = res_dir / f"shap_summary_beeswarm_{explainer.model_identifier}.png"
    plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(exp_all, max_display=20, show=False)
    plt.title(f"{explainer.model_identifier} Global SHAP Beeswarm (Val n={len(sv)}, LightGBM Component)", fontsize=11)
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=180, bbox_inches="tight")
    plt.close("all")

    # 2. SHAP Global Bar Plot
    bar_path = res_dir / f"shap_summary_bar_{explainer.model_identifier}.png"
    plt.figure(figsize=(10, 7))
    shap.plots.bar(exp_all, max_display=20, show=False)
    plt.title(f"{explainer.model_identifier} Global Mean |SHAP| Top 20 (Val n={len(sv)}, LightGBM Component)", fontsize=11)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=180, bbox_inches="tight")
    plt.close("all")

    # 3. Representative Local Explanations + Waterfall Plots (strictly from validation rows)
    y_sub = df_sub["target"].to_numpy(dtype=int)
    idx_high_pos = int(np.argmax(np.where(y_sub == 1, probs_sub, -1.0)))
    idx_border = int(np.argmin(np.abs(probs_sub - 0.50)))
    idx_low_neg = int(np.argmin(np.where(y_sub == 0, probs_sub, 2.0)))

    local_examples = []
    for tag, ridx, th_val in [
        ("high_confidence_buyer", idx_high_pos, 0.4610),
        ("near_threshold_session", idx_border, 0.4610),
        ("low_likelihood_browser", idx_low_neg, 0.4610),
    ]:
        wf_path = res_dir / f"shap_waterfall_{explainer.model_identifier}_{tag}.png"
        loc = explain_local_prediction(
            explainer=explainer,
            x_input=df_sub.iloc[[ridx]][fnames],
            decision_threshold=th_val,
            top_k=5,
            waterfall_path=wf_path,
            title=f"{explainer.model_identifier} Waterfall [{tag}] (true={int(y_sub[ridx])}, stage={int(ratios_sub[ridx]*100)}%)",
        )
        loc["sample_role"] = tag
        loc["true_target"] = int(y_sub[ridx])
        loc["completion_stage"] = f"{int(ratios_sub[ridx]*100)}%"
        local_examples.append(loc)

    summary = {
        "model_identifier": explainer.model_identifier,
        "explanation_scope": "LightGBM-component explanation (not a complete hybrid EASP-Net or ensemble explanation)",
        "explanation_scope_detail": COMPONENT_SCOPE_LABEL,
        "checkpoint_path": str(ckpt),
        "schema_path": str(schema),
        "data_split_used": "val (strictly zero test data)",
        "n_features": len(fnames),
        "n_validation_samples": int(len(df_sub)),
        "shap_output_space": "log_odds_margin",
        "shap_base_value": round(batch["base_value"], 6),
        "shap_base_probability": round(batch["base_probability"], 6),
        "max_margin_additivity_error": batch["max_margin_additivity_error"],
        "max_prob_additivity_error": batch["max_prob_additivity_error"],
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "global_feature_importance": global_ranking,
        "stage_top10_importance": stage_top,
        "local_examples": local_examples,
        "plots": {
            "beeswarm": str(beeswarm_path),
            "bar": str(bar_path),
            "waterfalls": [ex["waterfall_plot_path"] for ex in local_examples],
        },
        "limitations": EXPLANATION_LIMITATION_NOTE,
    }
    (res_dir / f"{explainer.model_identifier}_shap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Standalone SHAP Explainability Report — `{explainer.model_identifier}`",
        "",
        f"**Model Identifier:** `{explainer.model_identifier}` | **Features:** `{len(fnames)}` (`feature_schema_v2.json`)",
        f"**Scope Notice:** **LightGBM-component explanation only** (exact TreeSHAP over standalone `{explainer.model_identifier}`, not a complete hybrid EASP-Net or multi-model ensemble explanation).",
        f"**Validation Split Used:** `val` (`n={len(df_sub)}` balanced across `20%/40%/60%/80%`, **zero test data accessed**)",
        f"**Output Space & Base Value:** Log-odds (`margin`) space | Base value = `{batch['base_value']:.6f}` (prior probability = `{batch['base_probability']*100:.2f}%`)",
        f"**Additivity Error (Max |`base + sum(SHAP) - margin`|):** `{batch['max_margin_additivity_error']:.3e}` | Probability error: `{batch['max_prob_additivity_error']:.3e}`",
        "",
        "## 1. Top 20 Global Features by Mean |SHAP| (`val`)",
        "",
        "| Rank | Feature | Mean |SHAP| | Mean Signed SHAP | Positive Share |",
        "|---:|---|---:|---:|---:|",
    ]
    for r in global_ranking[:20]:
        lines.append(
            f"| {r['rank']} | `{r['feature']}` | {r['mean_abs_shap']:.5f} | {r['mean_signed_shap']:+.5f} | {r['positive_impact_fraction']*100:.1f}% |"
        )
    lines += [
        "",
        "## 2. Top-5 Global Drivers Across Early Completion Stages (`20% / 40% / 60% / 80%`)",
        "",
    ]
    for st, items in stage_top.items():
        top5_str = ", ".join(f"`{x['feature']}` ({x['mean_abs_shap']:.4f})" for x in items[:5])
        lines.append(f"- **{st} Completion:** {top5_str}")
    lines += ["", "## 3. Local Validation Prediction Explanations & Waterfalls", ""]
    for ex in local_examples:
        pos_s = ", ".join(f"`{d['feature']}`={d['feature_value']} (`{d['contribution_value']:+.4f}`)" for d in ex["top_five_positive_contributors"])
        neg_s = ", ".join(f"`{d['feature']}`={d['feature_value']} (`{d['contribution_value']:+.4f}`)" for d in ex["top_five_negative_contributors"])
        lines += [
            f"### {ex['sample_role']} (true={ex['true_target']}, stage={ex['completion_stage']})",
            f"- **Model:** `{ex['model_identifier']}` ({ex['explanation_scope']})",
            f"- **Predicted Purchase Probability:** `{ex['predicted_purchase_probability']:.4f}` (`{ex['prediction_category']}`) | **SHAP Base Value:** `{ex['shap_base_value']:.4f}`",
            f"- **Top 5 Positive Contributors:** {pos_s or 'None'}",
            f"- **Top 5 Negative Contributors:** {neg_s or 'None'}",
            "",
        ]
    lines.append(f"> **Caveat:** {EXPLANATION_LIMITATION_NOTE}")
    (res_dir / f"{explainer.model_identifier}_shap_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SeqVisionX Global SHAP Runner")
    parser.add_argument("--standalone", action="store_true", help="Run standalone SHAP analysis on opt_lightgbm_v2 (val split)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path")
    parser.add_argument("--schema", type=str, default=None, help="Optional schema JSON path")
    args = parser.parse_args()
    if args.standalone:
        res = generate_standalone_lgbm_shap_deliverables(checkpoint_path=args.checkpoint, schema_path=args.schema)
        print(
            f"Standalone SHAP complete for {res['model_identifier']} ({res['runtime_seconds']}s) | "
            f"max_margin_err={res['max_margin_additivity_error']:.3e}",
            flush=True,
        )
    else:
        run_explainability_suite()
