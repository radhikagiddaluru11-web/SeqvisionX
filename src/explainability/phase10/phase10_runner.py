"""Phase 12 Orchestrator: Complete Explanations, Validation & 8 Charts for Phase 10 Champions."""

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

from src.explainability.baseline_compatibility import cosine_sim, safe_spearman
from src.explainability.phase10.architecture_inspector import inspect_phase10_architectures
from src.explainability.phase10.champion_selector import evaluate_and_select_champions
from src.explainability.phase10.ensemble_explainer import Phase10EnsembleExplainer
from src.explainability.phase10.phase10_explainer import P10_RESULTS_DIR, V3_DIR, Phase10ArtifactBundle
from src.explainability.phase10.phase10_validator import (
    P10_EXP_DIR,
    load_stratified_v3_val_cohort,
    validate_phase10_explainability,
)
from src.explainability.phase10.stacking_explainer import Phase10StackingExplainer
from src.optimization.phase10_models_and_ensembles import _load_v3_tensors


def _pick_representative_local_indices(
    stack_exp: Phase10StackingExplainer,
    val_ten: dict[str, torch.Tensor],
    X_val: np.ndarray,
    val_meta: pd.DataFrame,
    p_stack_all: np.ndarray,
) -> list[tuple[str, int]]:
    lens = val_meta["prefix_len"].to_numpy(dtype=int)
    targets = val_meta["target"].to_numpy(dtype=int)
    th_f1 = stack_exp.thresholds["th_f1_val"]

    hi_pool = np.where((targets == 1) & (lens >= 5) & (p_stack_all >= 0.30))[0]
    hi_idx = int(hi_pool[np.argmax(p_stack_all[hi_pool])]) if len(hi_pool) else int(np.argmax(p_stack_all))

    near_pool = np.where(lens >= 5)[0]
    near_idx = int(near_pool[np.argmin(np.abs(p_stack_all[near_pool] - th_f1))])

    lo_pool = np.where((targets == 0) & (lens >= 4) & (p_stack_all <= 0.08))[0]
    lo_idx = int(lo_pool[0]) if len(lo_pool) else int(np.argmin(p_stack_all))

    return [
        ("high_intent_buyer", hi_idx),
        ("near_threshold_session", near_idx),
        ("low_likelihood_browser", lo_idx),
    ]


def _run_prefix_progression_analysis(
    stack_exp: Phase10StackingExplainer,
    ens_exp: Phase10EnsembleExplainer,
    n_sessions: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    b = stack_exp.bundle
    ten_all, meta_all = _load_v3_tensors("val", b.feature_names, max_seq_len=50)
    raw_all = pd.read_parquet(V3_DIR / "val_features_v3.parquet", columns=b.feature_names)[b.feature_names].to_numpy(dtype=np.float32)

    vc = meta_all.groupby("session_id")["completion_ratio"].nunique()
    full4 = vc[vc == 4].index
    m4 = meta_all[meta_all["session_id"].isin(full4)]

    rng = np.random.default_rng(seed)
    pos_sids = m4[m4["target"] == 1]["session_id"].unique()
    neg_sids = m4[m4["target"] == 0]["session_id"].unique()
    p_pick = rng.choice(pos_sids, size=min(n_sessions // 2, len(pos_sids)), replace=False)
    n_pick = rng.choice(neg_sids, size=min(n_sessions - len(p_pick), len(neg_sids)), replace=False)
    sids = list(p_pick) + list(n_pick)

    sel = m4[m4["session_id"].isin(sids)].sort_values(["session_id", "completion_ratio"])
    r_idx = sel.index.to_numpy()
    sub_t = {k: ten_all[k][r_idx].clone() for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask", "tabular", "prefix_len")}
    sub_X = raw_all[r_idx].copy()
    stages = [f"{int(round(r * 100))}%" for r in sel["completion_ratio"]]

    sr = stack_exp.explain_batch(sub_t, sub_X, stages=stages, n_steps=50)
    er = ens_exp.explain_batch(sub_t, sub_X, n_steps=50)

    sel_r = sel.reset_index(drop=True)
    transitions = [("20%->40%", 0, 1), ("40%->60%", 1, 2), ("60%->80%", 2, 3)]
    buckets: dict[str, list[dict[str, float]]] = {t[0]: [] for t in transitions}

    featured_sid: str | None = None
    for sid, grp in sel_r.groupby("session_id"):
        gs = grp.sort_values("completion_ratio")
        idxs = gs.index.to_numpy()
        if len(idxs) != 4:
            continue
        if featured_sid is None and int(gs["target"].iloc[0]) == 1 and int(gs["prefix_len"].iloc[-1]) >= 6:
            ev80 = sub_t["event_ids"][idxs[-1]][: int(gs["prefix_len"].iloc[-1])].numpy()
            if (ev80 == 2).sum() >= 1:
                featured_sid = str(sid)
        for tname, ia, ib in transitions:
            ra, rb = int(idxs[ia]), int(idxs[ib])
            ka, kb = int(gs["prefix_len"].iloc[ia]), int(gs["prefix_len"].iloc[ib])
            km = min(ka, kb)
            fa, fb = sr["feature_attributions"][ra], sr["feature_attributions"][rb]
            ea, eb = sr["event_attributions"][ra, :km], sr["event_attributions"][rb, :km]
            eb_full = sr["event_attributions"][rb, :kb]
            t5a = set(np.argsort(np.abs(fa))[::-1][:5].tolist())
            t5b = set(np.argsort(np.abs(fb))[::-1][:5].tolist())
            buckets[tname].append({
                "abs_dp_stack": abs(float(sr["p_stack_lr"][rb] - sr["p_stack_lr"][ra])),
                "abs_dp_ens": abs(float(er["p_ens"][rb] - er["p_ens"][ra])),
                "feat_cosine": cosine_sim(fa, fb),
                "feat_spearman": safe_spearman(fa, fb),
                "top5_overlap": len(t5a & t5b) / 5.0,
                "shared_event_cosine": cosine_sim(ea, eb),
                "new_event_top1": float(int(np.argmax(np.abs(eb_full))) >= ka),
            })

    if featured_sid is None:
        featured_sid = str(sids[0])

    # Detailed 4-stage trace for featured buyer session
    f_grp = sel_r[sel_r["session_id"] == featured_sid].sort_values("completion_ratio")
    featured_stages = []
    for row_i, row_m in f_grp.iterrows():
        st_lbl = f"{int(round(float(row_m['completion_ratio']) * 100))}%"
        loc_s = stack_exp.explain_local(
            {k: sub_t[k][row_i : row_i + 1] for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask")},
            sub_X[row_i : row_i + 1],
            stage=st_lbl,
            session_id=featured_sid,
            n_steps=100,
        )
        loc_e = ens_exp.explain_local(
            {k: sub_t[k][row_i : row_i + 1] for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask")},
            sub_X[row_i : row_i + 1],
            stage=st_lbl,
            session_id=featured_sid,
            n_steps=100,
        )
        featured_stages.append({
            "stage": st_lbl,
            "prefix_len": loc_s["observed_events_count"],
            "sequence": loc_s["observed_sequence_pattern"],
            "stack_lr_prob": loc_s["predicted_purchase_probability"],
            "ens_prob": loc_e["predicted_purchase_probability"],
            "base_probs": loc_s["base_model_probabilities"],
            "meta_contributions": loc_s["meta_learner_contributions"],
            "ens_component_contribs": loc_e["component_prob_contributions"],
            "top_events_stacker": loc_s["influential_observed_events"][:3],
            "top_pos_features": loc_s["top_five_positive_contributors"],
        })

    trans_agg = {
        k: {
            "n_sessions": len(rows),
            "mean_abs_dp_stack": round(float(np.mean([r["abs_dp_stack"] for r in rows])), 5),
            "mean_abs_dp_ens": round(float(np.mean([r["abs_dp_ens"] for r in rows])), 5),
            "mean_feat_cosine": round(float(np.mean([r["feat_cosine"] for r in rows])), 4),
            "mean_feat_spearman": round(float(np.mean([r["feat_spearman"] for r in rows])), 4),
            "mean_top5_overlap": round(float(np.mean([r["top5_overlap"] for r in rows])), 4),
            "mean_shared_event_cosine": round(float(np.mean([r["shared_event_cosine"] for r in rows])), 4),
            "new_event_top1_rate": round(float(np.mean([r["new_event_top1"] for r in rows])), 4),
        }
        for k, rows in buckets.items()
    }
    return {
        "n_sessions": len(sids),
        "n_prefixes": int(len(r_idx)),
        "transitions": trans_agg,
        "featured_session": {"session_id": featured_sid, "stages": featured_stages},
    }


def _plot_all_8_charts(
    out_dir: Path,
    champ_info: dict[str, Any],
    glob_summary: dict[str, Any],
    local_exps: dict[str, Any],
    prefix_summary: dict[str, Any],
    val_summary: dict[str, Any],
) -> None:
    # 1. champion_model_comparison.png
    tbl = champ_info["verified_model_table"][:8][::-1]
    mnames = [r["model"] for r in tbl]
    prs = [r["test_pr_auc"] for r in tbl]
    f1s = [r["f1_th_f1_val"] for r in tbl]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    y = np.arange(len(mnames))
    cols1 = ["#dc2626" if m == "stack_oof_lr" else ("#2563eb" if m == "ens_easp_lgb_xgb" else "#64748b") for m in mnames]
    ax1.barh(y, prs, color=cols1, alpha=0.9)
    for i, v in enumerate(prs):
        ax1.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=8.5)
    ax1.set_xlim(0.32, 0.352)
    ax1.set_yticks(y); ax1.set_yticklabels(mnames, fontsize=9)
    ax1.set_xlabel("Test PR-AUC (n=320,000)")
    ax1.set_title("Phase 10 Models: Test PR-AUC Comparison", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y, f1s, color=cols1, alpha=0.9)
    for i, v in enumerate(f1s):
        ax2.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=8.5)
    ax2.set_xlim(0.365, 0.388)
    ax2.set_yticks(y); ax2.set_yticklabels(mnames, fontsize=9)
    ax2.set_xlabel("Test F1 at Validation-Selected Threshold")
    ax2.set_title("Phase 10 Models: F1 Comparison (Red=stack_oof_lr, Blue=ens_easp_lgb_xgb)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "champion_model_comparison.png", dpi=180)
    plt.close(fig)

    # 2. global_feature_importance.png
    top18 = glob_summary["stack_oof_lr"]["top20_features"][:18][::-1]
    fn = [r["feature"] for r in top18]
    ma = [r["mean_abs_attr"] for r in top18]
    ms = [r["mean_signed_attr"] for r in top18]
    fig, ax = plt.subplots(figsize=(10.6, 6.6))
    cols2 = ["#dc2626" if s >= 0 else "#2563eb" for s in ms]
    ax.barh(np.arange(len(fn)), ma, color=cols2, alpha=0.88)
    ax.set_yticks(np.arange(len(fn))); ax.set_yticklabels(fn, fontsize=8.8)
    ax.set_xlabel(f"Mean |Stacker Logit Attribution| (N={glob_summary['n_validation_samples']} Val Prefixes)")
    ax.set_title("Global 125-Feature Importance — `stack_oof_lr` (Color=Mean Sign: Red +, Blue -)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "global_feature_importance.png", dpi=180)
    plt.close(fig)

    # 3. local_prediction_waterfall.png (for high_intent_buyer stack_oof_lr)
    buyer_s = local_exps["cases"]["high_intent_buyer"]["stack_oof_lr"]
    base_l = buyer_s["baseline_logit"]
    pos_f = buyer_s["top_five_positive_contributors"]
    neg_f = buyer_s["top_five_negative_contributors"]
    ev_sum = sum(e["stacker_logit_attribution"] for e in buyer_s["all_observed_events"])
    other_f = (buyer_s["predicted_logit"] - base_l) - ev_sum - sum(x["attribution"] for x in pos_f) - sum(x["attribution"] for x in neg_f) - buyer_s["length_meta_attribution"]
    steps_w = [("Baseline Stacker Logit", base_l, "#64748b")] + [
        (f"Observed Events ({buyer_s['observed_events_count']} steps)", ev_sum, "#7c3aed"),
        ("log1p(prefix_len) Context", buyer_s["length_meta_attribution"], "#0ea5e9"),
    ] + [(f"+ {d['feature']} ({d['value']:.3g})", d["attribution"], "#dc2626") for d in pos_f] + [
        (f"- {d['feature']} ({d['value']:.3g})", d["attribution"], "#2563eb") for d in neg_f
    ] + [("Remaining 115 Features", other_f, "#94a3b8")]

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    cur = base_l
    y_lbls = [s[0] for s in steps_w] + ["Final Stacker Logit"]
    for i, (lbl, val, col) in enumerate(steps_w):
        if i == 0:
            ax.barh(i, val, left=0.0, color=col, height=0.62)
            ax.text(val + (0.04 if val >= 0 else -0.04), i, f"{val:+.3f} (p={buyer_s['baseline_probability']*100:.1f}%)", va="center", ha="left" if val >= 0 else "right", fontsize=8.3, fontweight="bold")
        else:
            left = cur if val >= 0 else cur + val
            ax.barh(i, abs(val), left=left, color=col, height=0.62)
            cur += val
            end_x = cur if val >= 0 else cur
            ax.text(end_x + (0.04 if val >= 0 else -0.04), i, f"{val:+.4f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.1)
    i_end = len(steps_w)
    ax.barh(i_end, buyer_s["predicted_logit"], left=0.0, color="#0f172a", height=0.62)
    ax.text(buyer_s["predicted_logit"] + 0.04, i_end, f"{buyer_s['predicted_logit']:+.3f} (p={buyer_s['predicted_purchase_probability']*100:.1f}%)", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(len(y_lbls))); ax.set_yticklabels(y_lbls, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlabel("Stacker Log-Odds Score (`stack_oof_lr`)")
    ax.set_title(f"Local Waterfall (`stack_oof_lr`) — Session {buyer_s['session_id']} ({buyer_s['observation_percentage']}, k={buyer_s['observed_events_count']})", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "local_prediction_waterfall.png", dpi=180)
    plt.close(fig)

    # 4. event_attribution_timeline.png
    evs = buyer_s["all_observed_events"]
    pos = np.arange(len(evs))
    vals_e = [e["stacker_logit_attribution"] for e in evs]
    attns = [e["attention_weight"] for e in evs]
    xl = [f"#{e['event_position']}\n{e['event_type']}\n({e['category_l2'][:9]})" for e in evs]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.bar(pos, vals_e, color=["#dc2626" if v >= 0 else "#2563eb" for v in vals_e], alpha=0.88, width=0.58)
    ax1.axhline(0.0, color="#334155", linewidth=0.9)
    for i, v in enumerate(vals_e):
        ax1.text(i, v + (0.002 if v >= 0 else -0.003), f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0)
    ax1.set_ylabel("Unrolled Stacker Event Logit Attr (beta_3 * IG)")
    ax1.set_title(f"Event Attribution Timeline — Session {buyer_s['session_id']} (`{buyer_s['observed_sequence_pattern']}`)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax2.plot(pos, attns, marker="o", color="#7c3aed", linewidth=2.0, label="EASPNetV3 Attention Weight alpha_t")
    ax2.fill_between(pos, 0, attns, color="#7c3aed", alpha=0.14)
    ax2.set_xticks(pos); ax2.set_xticklabels(xl, fontsize=8.4)
    ax2.set_ylabel("Attention alpha_t"); ax2.legend(loc="upper left"); ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "event_attribution_timeline.png", dpi=180)
    plt.close(fig)

    # 5. prefix_progression_explanation.png
    f_st = prefix_summary["featured_session"]["stages"]
    tr = prefix_summary["transitions"]
    x_s = np.arange(len(f_st))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    ax1.plot(x_s, [s["stack_lr_prob"] * 100.0 for s in f_st], marker="o", linewidth=2.3, color="#dc2626", label="stack_oof_lr")
    ax1.plot(x_s, [s["ens_prob"] * 100.0 for s in f_st], marker="s", linewidth=2.1, color="#2563eb", label="ens_easp_lgb_xgb")
    ax1.plot(x_s, [s["base_probs"]["easp_v3"] * 100.0 for s in f_st], marker="^", linestyle="--", color="#7c3aed", label="easp_v3")
    ax1.plot(x_s, [s["base_probs"]["prefix_lgb_v3"] * 100.0 for s in f_st], marker="d", linestyle=":", color="#059669", label="prefix_lgb_v3")
    ax1.set_xticks(x_s); ax1.set_xticklabels([f"{s['stage']}\n(k={s['prefix_len']})" for s in f_st])
    ax1.set_ylabel("Predicted Purchase Probability (%)")
    ax1.set_title(f"Prefix Probability Evolution — Val Session {prefix_summary['featured_session']['session_id']}", fontsize=10.8, fontweight="bold")
    ax1.legend(fontsize=8.2); ax1.grid(alpha=0.25)

    tkeys = list(tr.keys())
    xt = np.arange(len(tkeys))
    ax2.bar(xt - 0.2, [tr[k]["mean_feat_cosine"] for k in tkeys], width=0.26, color="#2563eb", label="Feature Cosine")
    ax2.bar(xt + 0.06, [tr[k]["mean_top5_overlap"] for k in tkeys], width=0.26, color="#7c3aed", label="Top-5 Overlap")
    ax2.bar(xt + 0.32, [tr[k]["mean_shared_event_cosine"] for k in tkeys], width=0.26, color="#059669", label="Event Cosine")
    ax2.set_ylim(0, 1.1)
    ax2.set_xticks(xt + 0.06); ax2.set_xticklabels(tkeys)
    ax2.set_ylabel("Mean Stability Ratio (n=40 Val Sessions)")
    ax2.set_title("Prefix Transition Attribution Continuity", fontsize=10.8, fontweight="bold")
    ax2.legend(fontsize=8.2); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "prefix_progression_explanation.png", dpi=180)
    plt.close(fig)

    # 6. ensemble_component_contributions.png (ens_easp_lgb_xgb across 3 local customers + global avg)
    cnames = ["high_intent_buyer", "near_threshold_session", "low_likelihood_browser"]
    ce = [local_exps["cases"][c]["ens_easp_lgb_xgb"]["component_prob_contributions"]["easp_v3"] * 100.0 for c in cnames]
    cl = [local_exps["cases"][c]["ens_easp_lgb_xgb"]["component_prob_contributions"]["lgbm_v3"] * 100.0 for c in cnames]
    cx = [local_exps["cases"][c]["ens_easp_lgb_xgb"]["component_prob_contributions"]["xgb_v3"] * 100.0 for c in cnames]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    xc = np.arange(len(cnames))
    w = 0.25
    ax.bar(xc - w, ce, width=w, color="#2563eb", label="easp_v3 (w=0.20)")
    ax.bar(xc, cl, width=w, color="#059669", label="lgbm_v3 (w=0.40)")
    ax.bar(xc + w, cx, width=w, color="#d97706", label="xgb_v3 (w=0.40)")
    ax.axhline(0.0, color="#1e293b", linewidth=0.9)
    ax.set_xticks(xc); ax.set_xticklabels(["High-Intent\nBuyer", "Near-Threshold\nSession", "Low-Likelihood\nBrowser"])
    ax.set_ylabel("Probability Shift Contribution (% pts vs Ensemble Baseline)")
    ax.set_title("Co-Champion Ensemble (`ens_easp_lgb_xgb`) Component Probability Contributions", fontsize=11.5, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "ensemble_component_contributions.png", dpi=180)
    plt.close(fig)

    # 7. stacking_meta_learner_explanation.png (`stack_oof_lr` meta-weights + Level-1 contributions across 3 cases)
    mlbls = ["lgbm_v3\nlogit", "xgb_v3\nlogit", "prefix_lgb\nlogit", "easp_v3\nlogit", "log1p(k)\ncontext"]
    m_keys = ["lgbm_v3_logit", "xgb_v3_logit", "prefix_lgb_v3_logit", "easp_v3_logit", "log1p_prefix_len"]
    w_vals = [buyer_s["meta_learner_weights"][k] for k in m_keys]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    ax1.bar(np.arange(len(mlbls)), w_vals, color=["#059669", "#d97706", "#0284c7", "#7c3aed", "#64748b"])
    for i, v in enumerate(w_vals):
        ax1.text(i, v + 0.01, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(np.arange(len(mlbls))); ax1.set_xticklabels(mlbls, fontsize=8.8)
    ax1.set_ylabel("Meta-Learner Coefficient (beta)")
    ax1.set_title("`stack_oof_lr` Fitted Meta-Learner Weights", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    xm = np.arange(len(cnames))
    cols_m = ["#059669", "#d97706", "#0284c7", "#7c3aed", "#64748b"]
    wm = 0.15
    for j, (mk_j, col_j) in enumerate(zip(m_keys, cols_m)):
        vals_j = [local_exps["cases"][c]["stack_oof_lr"]["meta_learner_contributions"][mk_j] for c in cnames]
        ax2.bar(xm + (j - 2) * wm, vals_j, width=wm, color=col_j, label=mk_j.replace("_logit", ""))
    ax2.axhline(0.0, color="#1e293b", linewidth=0.9)
    ax2.set_xticks(xm); ax2.set_xticklabels(["High-Intent\nBuyer", "Near-Threshold\nSession", "Low-Likelihood\nBrowser"])
    ax2.set_ylabel("Level-1 Meta Log-Odds Shift vs Baseline")
    ax2.set_title("Level-1 Meta-Feature Contributions by Customer", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=7.8); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "stacking_meta_learner_explanation.png", dpi=180)
    plt.close(fig)

    # 8. attribution_stability.png
    ctbl = val_summary["step_convergence_table"]
    steps = [r["steps"] for r in ctbl]
    s_mean = [r["stacker_logit_err"]["mean"] for r in ctbl]
    e_mean = [r["ensemble_prob_err"]["mean"] for r in ctbl]
    st_tab = val_summary["stability_table"]
    lbls_st = ["Stacker\n50v200 Feat", "Stacker\n100v200 Feat", "Stacker\n100v200 Ev", "Ens Prob\n100v200 Feat", "Ens Prob\n100v200 Ev"]
    cos_vals = [
        st_tab["stacker_50_vs_200"]["feat_cos"]["mean"],
        st_tab["stacker_100_vs_200"]["feat_cos"]["mean"],
        st_tab["stacker_100_vs_200"]["event_cos"]["mean"],
        st_tab["ensemble_100_vs_200"]["feat_cos"]["mean"],
        st_tab["ensemble_100_vs_200"]["event_cos"]["mean"],
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ax1.plot(steps, s_mean, marker="o", linewidth=2.2, color="#dc2626", label="Stacker Logit Mean Err")
    ax1.plot(steps, e_mean, marker="s", linewidth=2.2, color="#2563eb", label="Ensemble Prob Mean Err")
    ax1.set_yscale("log"); ax1.set_xticks(steps)
    ax1.set_xlabel("IG Integration Steps"); ax1.set_ylabel("Mean Completeness Error (log)")
    ax1.set_title("IG Step Convergence (n=80 ValCohort)", fontsize=11, fontweight="bold")
    ax1.legend(); ax1.grid(alpha=0.25)

    ax2.bar(np.arange(len(lbls_st)), cos_vals, color=["#f87171", "#dc2626", "#7c3aed", "#2563eb", "#0d9488"])
    ax2.set_ylim(0.98, 1.002)
    for i, v in enumerate(cos_vals):
        ax2.text(i, v + 0.0003, f"{v:.5f}", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(np.arange(len(lbls_st))); ax2.set_xticklabels(lbls_st, fontsize=8.3)
    ax2.set_ylabel("Mean Cosine Similarity vs 200-Step Reference")
    ax2.set_title("Attribution Stability Across Steps", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "attribution_stability.png", dpi=180)
    plt.close(fig)


def run_phase12_complete_suite(n_global: int = 1000, n_step_conv: int = 80, n_prefix_sessions: int = 40) -> dict[str, Any]:
    t0 = time.perf_counter()
    P10_EXP_DIR.mkdir(parents=True, exist_ok=True)

    # Steps 1-3: Champion Verification & Architecture Inspection
    champ_info = evaluate_and_select_champions(out_dir=P10_EXP_DIR)
    arch_info = inspect_phase10_architectures(out_dir=P10_EXP_DIR)

    # Step 4: Initialize Unified Phase 10 Explainers
    bundle = Phase10ArtifactBundle()
    stack_exp = Phase10StackingExplainer(bundle)
    ens_exp = Phase10EnsembleExplainer(bundle)

    # Load N=1,000 Stratified Validation Prefixes (ZERO test data!)
    val_ten, X_val, val_meta = load_stratified_v3_val_cohort(bundle.feature_names, n_total=n_global, seed=42)
    stages_val = val_meta["stage"].tolist()
    mk_val = val_ten["mask"].numpy().astype(bool)

    # Step 6: Global Explanations across N=1,000 validation examples (50 IG steps for full N=1,000 tractability)
    tg0 = time.perf_counter()
    glob_s = stack_exp.explain_batch(val_ten, X_val, stages=stages_val, n_steps=50)
    glob_e = ens_exp.explain_batch(val_ten, X_val, n_steps=50)
    global_elapsed = round(time.perf_counter() - tg0, 2)

    def _summarize_global(fmat: np.ndarray, emat: np.ndarray) -> dict[str, Any]:
        ma = np.mean(np.abs(fmat), axis=0)
        ms = np.mean(fmat, axis=0)
        rows = sorted(
            [{"feature": bundle.feature_names[j], "mean_abs_attr": round(float(ma[j]), 6), "mean_signed_attr": round(float(ms[j]), 6)} for j in range(bundle.n_features)],
            key=lambda d: d["mean_abs_attr"],
            reverse=True,
        )
        # Split-half stability + short/long + per-stage top-5
        r_a = np.mean(np.abs(fmat[0::2]), axis=0)
        r_b = np.mean(np.abs(fmat[1::2]), axis=0)
        lens = val_meta["prefix_len"].to_numpy(dtype=int)
        st_arr = val_meta["stage"].to_numpy()
        stage_top5 = {}
        for st in ("20%", "40%", "60%", "80%"):
            mst = st_arr == st
            sm = np.mean(np.abs(fmat[mst]), axis=0)
            top5_i = np.argsort(sm)[::-1][:5]
            stage_top5[st] = [{"feature": bundle.feature_names[int(j)], "mean_abs": round(float(sm[int(j)]), 6)} for j in top5_i]

        ev_ids = val_ten["event_ids"].numpy()
        ev_stats: dict[str, list[float]] = {}
        for i in range(len(X_val)):
            for t in np.flatnonzero(mk_val[i]):
                et = bundle.easp_ig.inv_vocabs["event_type"].get(int(ev_ids[i, t]), "view")
                ev_stats.setdefault(et, []).append(float(emat[i, t]))

        return {
            "top20_features": rows[:20],
            "split_half_spearman_rho": round(safe_spearman(r_a, r_b), 5),
            "short_vs_long_spearman_rho": round(safe_spearman(np.mean(np.abs(fmat[lens <= 4]), axis=0), np.mean(np.abs(fmat[lens > 4]), axis=0)), 5),
            "stage_top5_features": stage_top5,
            "event_type_contributions": {
                k: {"count": len(v), "mean_signed": round(float(np.mean(v)), 6), "mean_abs": round(float(np.mean(np.abs(v))), 6)}
                for k, v in sorted(ev_stats.items())
            },
        }

    glob_summary = {
        "validation_split_only": True,
        "n_validation_samples": n_global,
        "global_runtime_sec": global_elapsed,
        "cohort_counts": {
            "positives": int((val_meta["target"] == 1).sum()),
            "negatives": int((val_meta["target"] == 0).sum()),
            "short_k_le_4": int((val_meta["prefix_len"] <= 4).sum()),
            "long_k_gt_4": int((val_meta["prefix_len"] > 4).sum()),
        },
        "stack_oof_lr": _summarize_global(glob_s["feature_attributions"], glob_s["event_attributions"]),
        "ens_easp_lgb_xgb": _summarize_global(glob_e["feature_attributions_prob"], glob_e["event_attributions_prob"]),
    }
    (P10_EXP_DIR / "phase10_global_explanations.json").write_text(json.dumps(glob_summary, indent=2), encoding="utf-8")

    # Step 5: Local Customer Explanations across 3 representative val profiles
    picks = _pick_representative_local_indices(stack_exp, val_ten, X_val, val_meta, glob_s["p_stack_lr"])
    local_cases: dict[str, Any] = {}
    for label, idx in picks:
        s_one = {k: val_ten[k][idx : idx + 1] for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask")}
        xr_one = X_val[idx : idx + 1]
        st_one = str(val_meta["stage"].iloc[idx])
        sid_one = str(val_meta["session_id"].iloc[idx])
        local_cases[label] = {
            "true_target": int(val_meta["target"].iloc[idx]),
            "stack_oof_lr": stack_exp.explain_local(s_one, xr_one, stage=st_one, session_id=sid_one, n_steps=100),
            "ens_easp_lgb_xgb": ens_exp.explain_local(s_one, xr_one, stage=st_one, session_id=sid_one, n_steps=100),
        }
    local_payload = {"validation_split_only": True, "cases": local_cases}
    (P10_EXP_DIR / "phase10_local_explanations.json").write_text(json.dumps(local_payload, indent=2), encoding="utf-8")

    # Step 7: Prefix Progression Analysis
    prefix_summary = _run_prefix_progression_analysis(stack_exp, ens_exp, n_sessions=n_prefix_sessions, seed=42)
    (P10_EXP_DIR / "phase10_prefix_analysis.json").write_text(json.dumps(prefix_summary, indent=2), encoding="utf-8")

    # Step 8: Complete 12-Check Validation Suite (50 / 100 / 200 IG steps)
    val_summary = validate_phase10_explainability(stack_exp, ens_exp, val_ten, X_val, val_meta, out_dir=P10_EXP_DIR, n_step_conv=n_step_conv)

    # Step 11: Visualizations
    _plot_all_8_charts(P10_EXP_DIR, champ_info, glob_summary, local_payload, prefix_summary, val_summary)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"Phase 12 Complete in {elapsed:.1f}s | n_val={n_global} | validation_status={val_summary['overall_status']}")
    return {"elapsed_sec": elapsed, "validation_status": val_summary["overall_status"]}


if __name__ == "__main__":
    run_phase12_complete_suite()
