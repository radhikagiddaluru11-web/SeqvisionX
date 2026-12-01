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
