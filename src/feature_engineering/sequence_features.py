"""Phase 5.3: Causal sequential order, transition motif, and exponential recency features."""

from __future__ import annotations

import numpy as np


def compute_sequence_features(
    ev_types: np.ndarray,
    prod_ids: np.ndarray,
    cat_ids: np.ndarray,
    ts_epochs: np.ndarray,
) -> dict[str, float]:
    """Compute ordered transitions, entity-matched motifs, streaks, and multi-scale time decays."""
    k = len(ev_types)
    t_now = float(ts_epochs[-1])
    elapsed = np.maximum(0.0, t_now - ts_epochs.astype(float))

    is_view = ev_types == "view"
    is_cart = ev_types == "cart"

    # Multi-scale exponential recency accumulators (used natively by SeqDT & baselines)
    cart_decay_60s = float(np.exp(-elapsed[is_cart] / 60.0).sum()) if is_cart.any() else 0.0
    cart_decay_300s = float(np.exp(-elapsed[is_cart] / 300.0).sum()) if is_cart.any() else 0.0
    cart_decay_1800s = float(np.exp(-elapsed[is_cart] / 1800.0).sum()) if is_cart.any() else 0.0
    view_decay_60s = float(np.exp(-elapsed[is_view] / 60.0).sum()) if is_view.any() else 0.0
    view_decay_300s = float(np.exp(-elapsed[is_view] / 300.0).sum()) if is_view.any() else 0.0

    # Immediate & short-window ordered transitions
    vv = vc = cv = cc = 0
    same_prod_vc = same_prod_vv = same_cat_vc = 0
    if k >= 2:
        prev_e = ev_types[:-1]
        next_e = ev_types[1:]
        same_p = prod_ids[:-1] == prod_ids[1:]
        same_c = cat_ids[:-1] == cat_ids[1:]

        vv = int(((prev_e == "view") & (next_e == "view")).sum())
        vc = int(((prev_e == "view") & (next_e == "cart")).sum())
        cv = int(((prev_e == "cart") & (next_e == "view")).sum())
        cc = int(((prev_e == "cart") & (next_e == "cart")).sum())

        same_prod_vc = int(((prev_e == "view") & (next_e == "cart") & same_p).sum())
        same_prod_vv = int(((prev_e == "view") & (next_e == "view") & same_p).sum())
        same_cat_vc = int(((prev_e == "view") & (next_e == "cart") & same_c).sum())

    denom = float(max(1, k - 1))

    # Streaks & position indicators
    max_view_streak = cur_v = 0
    max_cart_streak = cur_c = 0
    for e in ev_types:
        if e == "view":
            cur_v += 1
            cur_c = 0
            if cur_v > max_view_streak:
                max_view_streak = cur_v
        else:
            cur_c += 1
            cur_v = 0
            if cur_c > max_cart_streak:
                max_cart_streak = cur_c

    # Late-prefix revisitation ratio (fraction of second-half events whose product appeared in first half)
    if k >= 2:
        mid = k // 2
        early_set = set(prod_ids[:mid].tolist())
        late_revisit = float(sum(1 for p in prod_ids[mid:].tolist() if p in early_set)) / float(k - mid)
    else:
        late_revisit = 0.0

    last_ev_cart = float(1 if ev_types[-1] == "cart" else 0)
    first_ev_cart = float(1 if ev_types[0] == "cart" else 0)
    last2_cart_cnt = float(sum(1 for e in ev_types[-2:] if e == "cart"))
    last_prod_repeat = float((prod_ids == prod_ids[-1]).sum())

    return {
        "trans_v_to_v": float(vv),
        "trans_v_to_c": float(vc),
        "trans_c_to_v": float(cv),
        "trans_c_to_c": float(cc),
        "trans_v_to_v_rate": float(vv / denom),
        "trans_v_to_c_rate": float(vc / denom),
        "trans_c_to_v_rate": float(cv / denom),
        "same_prod_v_to_c": float(same_prod_vc),
        "same_prod_v_to_v": float(same_prod_vv),
        "same_cat_v_to_c": float(same_cat_vc),
        "cart_decay_60s": cart_decay_60s,
        "cart_decay_300s": cart_decay_300s,
        "cart_decay_1800s": cart_decay_1800s,
        "view_decay_60s": view_decay_60s,
        "view_decay_300s": view_decay_300s,
        "longest_view_streak": float(max_view_streak),
        "longest_cart_streak": float(max_cart_streak),
        "late_prod_revisit_ratio": late_revisit,
        "last_event_is_cart": last_ev_cart,
        "first_event_is_cart": first_ev_cart,
        "last2_cart_count": last2_cart_cnt,
        "last_prod_repeat_count": last_prod_repeat,
    }
