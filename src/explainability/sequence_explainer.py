"""Phase 8.2: Sequence-event perturbation (TimeSHAP-style), EASP-Net gate/tree-path traces,
faithfulness verification, and model-evaluated counterfactuals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from src.explainability.shap_explainer import EXPLANATION_LIMITATION_NOTE, classify_purchase_tier


INV_EVENT = {0: "PAD", 1: "view", 2: "cart"}


@torch.no_grad()
def explain_easp_sequence_instance(
    model: torch.nn.Module,
    sample: dict[str, torch.Tensor],
    feature_names: list[str],
    raw_tabular_row: np.ndarray,
    threshold: float,
    tau: float = 0.35,
) -> dict[str, Any]:
    """Generate native EASP-Net explanations:
    1) Event attention weights + TimeSHAP-style leave-one-event-out perturbation drops.
    2) Adaptive gate balance (sequence vs behavioural branch).
    3) Dominant differentiable decision-tree path & routing entropy.
    4) Input-gradient * input feature attribution over tabular branch.
    """
    model.eval()
    ev = sample["event_ids"].unsqueeze(0)
    c1 = sample["cat1_ids"].unsqueeze(0)
    c2 = sample["cat2_ids"].unsqueeze(0)
    br = sample["brand_ids"].unsqueeze(0)
    cont = sample["cont_feats"].unsqueeze(0)
    mask = sample["mask"].unsqueeze(0)
    tab = sample["tabular"].unsqueeze(0)
    plen = sample["prefix_len"].unsqueeze(0)

    out = model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
    base_prob = float(torch.sigmoid(out["logits"]).item())
    k_eff = int(mask.sum().item())

    alpha = out["alpha"][0, :k_eff].cpu().numpy()
    gate = out["gate"][0].cpu().numpy()
    leaf_probs = out["leaf_probs"][0].cpu().numpy()  # [M, num_leaves]

    # Leave-one-event-out perturbation sensitivity (TimeSHAP-style event importance)
    event_rows: list[dict[str, Any]] = []
    pert_drops: list[float] = []
    for t in range(k_eff):
        m_pert = mask.clone()
        if k_eff > 1:
            m_pert[0, t] = False
        out_p = model(ev, c1, c2, br, cont, m_pert, tab, plen, tau=tau)
        p_pert = float(torch.sigmoid(out_p["logits"]).item())
        delta = base_prob - p_pert
        pert_drops.append(delta)
        ev_tok = INV_EVENT.get(int(ev[0, t].item()), "view")
        price_val = float(np.expm1(cont[0, t, 0].item()))
        dt_val = float(np.expm1(cont[0, t, 2].item()))
        event_rows.append({
            "step": t + 1,
            "event_type": ev_tok,
            "price": round(price_val, 2),
            "inter_event_sec": round(dt_val, 1),
            "attention_weight": round(float(alpha[t]), 5),
            "leave_one_out_prob_delta": round(delta, 5),
        })

    # Dominant decision tree paths across the M trees
    tree_paths = []
    for m_idx in range(leaf_probs.shape[0]):
        lp = leaf_probs[m_idx]
        best_leaf = int(np.argmax(lp))
        leaf_logit = float(model.tree_head.leaf_logits[m_idx, best_leaf].item())
        ent = float(-np.sum(lp * np.log(np.clip(lp, 1e-9, 1.0))))
        tree_paths.append({
            "tree_id": m_idx,
            "dominant_leaf": best_leaf,
            "leaf_route_prob": round(float(lp[best_leaf]), 4),
            "leaf_log_odds": round(leaf_logit, 4),
            "routing_entropy": round(ent, 4),
        })

    # Tabular feature gradient * input attribution (exact local sensitivity)
    tab_grad = tab.clone().detach().requires_grad_(True)
    with torch.enable_grad():
        out_g = model(ev, c1, c2, br, cont, mask, tab_grad, plen, tau=tau)
        out_g["logits"].sum().backward()
    attr = (tab_grad.grad[0] * tab[0]).detach().cpu().numpy()

    feat_pairs = [
        {
            "feature": feature_names[i],
            "value": round(float(raw_tabular_row[i]), 4),
            "attribution": round(float(attr[i]), 5),
        }
        for i in range(len(feature_names))
    ]
    pos_feats = sorted([f for f in feat_pairs if f["attribution"] > 0], key=lambda d: d["attribution"], reverse=True)[:5]
    neg_feats = sorted([f for f in feat_pairs if f["attribution"] < 0], key=lambda d: d["attribution"])[:5]

    cat, conf = classify_purchase_tier(base_prob, threshold)
    rho = float(spearmanr(alpha, np.abs(pert_drops)).statistic) if k_eff >= 3 and np.std(pert_drops) > 1e-8 else 0.0
    if np.isnan(rho):
        rho = 0.0

    return {
        "predicted_probability": round(base_prob, 5),
        "decision_threshold": round(float(threshold), 5),
        "prediction_category": cat,
        "prediction_confidence": conf,
        "mean_adaptive_gate_seq_weight": round(float(np.mean(gate)), 4),
        "mean_adaptive_gate_tab_weight": round(float(1.0 - np.mean(gate)), 4),
        "attention_perturbation_spearman": round(rho, 4),
        "event_contributions": event_rows,
        "tree_routing_paths": tree_paths,
        "positive_contributions": pos_feats,
        "negative_contributions": neg_feats,
        "limitations": EXPLANATION_LIMITATION_NOTE,
    }


def generate_behavioural_counterfactual(
    model: Any,
    x_raw: np.ndarray,
    feature_names: list[str],
    threshold: float,
) -> dict[str, Any] | None:
    """Compute a realistic, model-verified counterfactual intervention for low-intent sessions.
    Never invents outcomes: directly re-evaluates the trained model on perturbed valid feature states.
    """
    idx = {f: i for i, f in enumerate(feature_names)}
    x_cf = x_raw.copy().astype(np.float32)
    base_prob = float(model.predict_proba(x_cf.reshape(1, -1))[0, 1])
    if base_prob >= threshold:
        return None

    # Realistic action 1: Customer adds focal product to cart right now
    edits: list[str] = []
    if "n_carts" in idx and x_cf[idx["n_carts"]] == 0:
        x_cf[idx["n_carts"]] = 1.0
        x_cf[idx["has_cart_flag"]] = 1.0
        n_v = max(1.0, x_cf[idx["n_views"]])
        x_cf[idx["cart_to_view_ratio"]] = 1.0 / (n_v + 1.0)
        x_cf[idx["cart_share"]] = 1.0 / max(1.0, x_cf[idx["n_events_prefix"]] + 1.0)
        x_cf[idx["trans_v_to_c"]] += 1.0
        x_cf[idx["same_prod_v_to_c"]] += 1.0
        x_cf[idx["same_cat_v_to_c"]] += 1.0
        x_cf[idx["cart_decay_60s"]] = 1.0
        x_cf[idx["cart_decay_300s"]] = 1.0
        x_cf[idx["cart_decay_1800s"]] = 1.0
        x_cf[idx["time_since_last_cart_sec"]] = 0.0
        x_cf[idx["last_event_is_cart"]] = 1.0
        x_cf[idx["last2_cart_count"]] = max(1.0, x_cf[idx["last2_cart_count"]] + 1.0)
        x_cf[idx["longest_cart_streak"]] = max(1.0, x_cf[idx["longest_cart_streak"]])
        edits.append("Observe 1 focal-product add-to-cart action (view -> cart)")

    prob_after_cart = float(model.predict_proba(x_cf.reshape(1, -1))[0, 1])

    # Action 2 if still below threshold: customer revisits focal product once more
    if prob_after_cart < threshold and "last_prod_repeat_count" in idx:
        x_cf[idx["last_prod_repeat_count"]] += 1.0
        x_cf[idx["repeated_product_views"]] += 1.0
        x_cf[idx["max_product_repeat_count"]] = max(x_cf[idx["max_product_repeat_count"]], x_cf[idx["last_prod_repeat_count"]])
        edits.append("Repeat focal product view (+1 product revisit)")

    final_prob = float(model.predict_proba(x_cf.reshape(1, -1))[0, 1])
    return {
        "original_probability": round(base_prob, 5),
        "counterfactual_probability": round(final_prob, 5),
        "decision_threshold": round(float(threshold), 5),
        "crosses_threshold": bool(final_prob >= threshold),
        "proposed_behavioural_changes": edits,
    }


def explain_sequence_events_ig(
    ig_explainer: Any,
    sample: dict[str, torch.Tensor],
    n_steps: int = 50,
    baseline_type: str = "train_reference",
    target_space: str = "logit",
    top_k_features: int = 10,
) -> dict[str, Any]:
    """Phase 3: Produce strictly causal event-level + feature-level IG explanations for 1 prefix."""
    res = ig_explainer.attribute(
        sample=sample,
        n_steps=n_steps,
        baseline_type=baseline_type,
        target_space=target_space,
    )
    k_eff = int(res["k_eff"])
    inv_v = ig_explainer.inv_vocabs
    toks = res["tokens"]
    comps = res["event_component_attributions"]
    ev_tot = res["event_total_attributions"][:k_eff]
    alpha_attn = res["attention_weights"][:k_eff] if res["attention_weights"] is not None else np.zeros(k_eff)

    abs_total_events = float(np.sum(np.abs(ev_tot)))
    abs_denom = max(1e-12, abs_total_events)

    # Strict prefix boundary: loop ONLY over observed events 0 <= t < k_eff (never future steps!)
    event_explanations: list[dict[str, Any]] = []
    for t in range(k_eff):
        ev_name = inv_v["event_type"].get(int(toks["event_ids"][t]), "view")
        c1_name = inv_v["category_l1"].get(int(toks["cat1_ids"][t]), "unknown")
        c2_name = inv_v["category_l2"].get(int(toks["cat2_ids"][t]), "unknown")
        br_name = inv_v["brand"].get(int(toks["brand_ids"][t]), "unknown")
        price_val = float(np.expm1(max(0.0, float(toks["cont_feats"][t, 0]))))
        dt_val = float(np.expm1(max(0.0, float(toks["cont_feats"][t, 2]))))

        sub_vals = np.array(
            [
                float(comps["event_type"][t]),
                float(comps["category_l1"][t]),
                float(comps["category_l2"][t]),
                float(comps["brand"][t]),
                float(comps["continuous"][t]),
            ],
            dtype=np.float64,
        )
        tot_t = float(ev_tot[t])
        pos_comp = float(sub_vals[sub_vals > 0.0].sum())
        neg_comp = float(sub_vals[sub_vals < 0.0].sum())
        rel_signed = tot_t / abs_denom if abs_total_events > 1e-12 else 0.0

        event_explanations.append({
            "event_position": t + 1,
            "event_type": ev_name,
            "category_l1": c1_name,
            "category_l2": c2_name,
            "brand": br_name,
            "price": round(price_val, 2),
            "inter_event_sec": round(dt_val, 1),
            "attention_weight": round(float(alpha_attn[t]), 5),
            "total_attribution": round(tot_t, 6),
            "positive_contribution": round(max(0.0, tot_t), 6),
            "negative_contribution": round(min(0.0, tot_t), 6),
            "subcomponent_positive_sum": round(pos_comp, 6),
            "subcomponent_negative_sum": round(neg_comp, 6),
            "relative_contribution": round(rel_signed, 6),
            "component_breakdown": {
                "event_type": round(float(sub_vals[0]), 6),
                "category_l1": round(float(sub_vals[1]), 6),
                "category_l2": round(float(sub_vals[2]), 6),
                "brand": round(float(sub_vals[3]), 6),
                "continuous": round(float(sub_vals[4]), 6),
            },
        })

    # Feature-level attributions across the tabular branch
    fnames = ig_explainer.feature_names
    tab_attr = res["tabular_attributions"]
    tab_vals = res["tabular_input_values"]
    feat_rows = [
        {
            "feature": fnames[j],
            "scaled_value": round(float(tab_vals[j]), 5),
            "attribution": round(float(tab_attr[j]), 6),
        }
        for j in range(len(fnames))
    ]
    top_pos_feats = sorted([f for f in feat_rows if f["attribution"] > 0], key=lambda d: d["attribution"], reverse=True)[:top_k_features]
    top_neg_feats = sorted([f for f in feat_rows if f["attribution"] < 0], key=lambda d: d["attribution"])[:top_k_features]

    gate_mean = float(np.mean(res["adaptive_gate_weights"])) if res["adaptive_gate_weights"] is not None else 0.5
    return {
        "model_identifier": res["model_identifier"],
        "architecture": res["architecture"],
        "explanation_scope": res["explanation_scope"],
        "baseline_type": baseline_type,
        "target_space": target_space,
        "n_steps": int(n_steps),
        "prefix_length": k_eff,
        "predicted_probability": res["predicted_probability"],
        "predicted_logit": res["predicted_logit"],
        "baseline_probability": res["baseline_probability"],
        "baseline_logit": res["baseline_logit"],
        "completeness_abs_error": res["completeness_abs_error"],
        "completeness_rel_error": res["completeness_rel_error"],
        "total_event_attribution_sum": round(float(ev_tot.sum()), 6),
        "total_tabular_attribution_sum": round(float(tab_attr.sum()), 6),
        "adaptive_gate_seq_weight": round(gate_mean, 4),
        "adaptive_gate_tab_weight": round(1.0 - gate_mean, 4),
        "events": event_explanations,
        "top_positive_features": top_pos_feats,
        "top_negative_features": top_neg_feats,
        "limitations": res["limitations"],
    }


def analyze_prefix_progression_ig(
    ig_explainer: Any,
    stage_samples: dict[float, dict[str, torch.Tensor]],
    session_id: str,
    true_target: int,
    n_steps: int = 100,
    primary_baseline: str = "train_reference",
    compare_baseline: str = "padding_aware_median",
) -> dict[str, Any]:
    """Phase 4: Compare EASP-Net IG attributions across 20%/40%/60%/80% prefixes of a session,
    separating genuine model attribution shifts from baseline-reference shifts.
    """
    sorted_ratios = sorted(stage_samples.keys())
    stage_records: list[dict[str, Any]] = []
    prev_vec: np.ndarray | None = None

    for r in sorted_ratios:
        label = f"{int(round(r * 100))}%"
        s = stage_samples[r]
        exp_primary = explain_sequence_events_ig(
            ig_explainer, s, n_steps=n_steps, baseline_type=primary_baseline, target_space="logit"
        )
        exp_alt = explain_sequence_events_ig(
            ig_explainer, s, n_steps=n_steps, baseline_type=compare_baseline, target_space="logit"
        )
        ev_arr = np.array([e["total_attribution"] for e in exp_primary["events"]], dtype=np.float64)
        k_now = len(ev_arr)

        # Shared-prefix attribution stability relative to previous shorter prefix
        shared_cosine = None
        if prev_vec is not None and len(prev_vec) <= k_now:
            k_prev = len(prev_vec)
            a = prev_vec
            b = ev_arr[:k_prev]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            shared_cosine = round(float(np.dot(a, b) / denom), 4) if denom > 1e-12 else 0.0
        prev_vec = ev_arr

        # Baseline-sensitivity comparison on shared stage
        alt_arr = np.array([e["total_attribution"] for e in exp_alt["events"]], dtype=np.float64)
        base_denom = float(np.linalg.norm(ev_arr) * np.linalg.norm(alt_arr))
        baseline_cosine = round(float(np.dot(ev_arr, alt_arr) / base_denom), 4) if base_denom > 1e-12 else 0.0

        top_ev = sorted(exp_primary["events"], key=lambda e: abs(e["total_attribution"]), reverse=True)[:3]
        stage_records.append({
            "stage": label,
            "completion_ratio": r,
            "prefix_length": k_now,
            "predicted_probability": exp_primary["predicted_probability"],
            "predicted_logit": exp_primary["predicted_logit"],
            "baseline_logit_primary": exp_primary["baseline_logit"],
            "baseline_logit_compare": exp_alt["baseline_logit"],
            "event_pos_sum": round(float(sum(e["positive_contribution"] for e in exp_primary["events"])), 5),
            "event_neg_sum": round(float(sum(e["negative_contribution"] for e in exp_primary["events"])), 5),
            "total_event_attr_sum": exp_primary["total_event_attribution_sum"],
            "total_tabular_attr_sum": exp_primary["total_tabular_attribution_sum"],
            "shared_prefix_cosine_with_prev": shared_cosine,
            "cross_baseline_event_cosine": baseline_cosine,
            "top_influential_events": [
                {
                    "pos": e["event_position"],
                    "event_type": e["event_type"],
                    "category_l2": e["category_l2"],
                    "brand": e["brand"],
                    "attribution": e["total_attribution"],
                }
                for e in top_ev
            ],
            "full_primary_explanation": exp_primary,
        })

    return {
        "session_id": session_id,
        "true_target": int(true_target),
        "primary_baseline": primary_baseline,
        "compare_baseline": compare_baseline,
        "stages": stage_records,
    }
