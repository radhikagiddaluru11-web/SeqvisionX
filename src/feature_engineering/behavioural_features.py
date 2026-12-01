"""Phase 5.1: Causal behavioural and price features computed strictly from events [0:k]."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_behavioural_and_price_features(
    ev_types: np.ndarray,
    prod_ids: np.ndarray,
    cat_ids: np.ndarray,
    brands: np.ndarray,
    prices: np.ndarray,
    zero_flags: np.ndarray,
    has_cat_flags: np.ndarray,
    has_brand_flags: np.ndarray,
) -> dict[str, float]:
    """Compute prefix-only behavioural and price statistics over slices [0:k]."""
    k = len(ev_types)
    if k == 0:
        raise ValueError("Prefix must have at least 1 observed event.")

    is_view = ev_types == "view"
    is_cart = ev_types == "cart"
    n_views = int(is_view.sum())
    n_carts = int(is_cart.sum())

    uniq_prods, prod_counts = np.unique(prod_ids, return_counts=True)
    n_uniq_prods = int(len(uniq_prods))
    n_uniq_cats = int(len(np.unique(cat_ids)))
    n_uniq_brands = int(len(np.unique(brands)))

    # Repeated product views specifically
    if n_views > 0:
        uniq_viewed = int(len(np.unique(prod_ids[is_view])))
        repeated_product_views = max(0, n_views - uniq_viewed)
    else:
        repeated_product_views = 0

    max_prod_repeat = int(prod_counts.max())
    repeated_events_total = max(0, k - n_uniq_prods)

    # Category exploration Shannon entropy
    _, cat_counts = np.unique(cat_ids, return_counts=True)
    probs = cat_counts / float(k)
    cat_entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))

    # Price features (treating price == 0.0 as unpriced/zero-price via mask)
    nz_mask = (~zero_flags.astype(bool)) & (prices > 0.0)
    nz_prices = prices[nz_mask]
    zero_cnt = int((~nz_mask).sum())
    if len(nz_prices) > 0:
        mean_p = float(nz_prices.mean())
        min_p = float(nz_prices.min())
        max_p = float(nz_prices.max())
        std_p = float(nz_prices.std()) if len(nz_prices) > 1 else 0.0
    else:
        mean_p = min_p = max_p = std_p = 0.0

    last_p = float(prices[-1]) if nz_mask[-1] else mean_p
    last_vs_mean = float(last_p / (mean_p + 1.0)) if mean_p > 0.0 else 1.0

    # Early vs late price trend
    if k >= 2:
        mid = k // 2
        early_nz = prices[:mid][nz_mask[:mid]]
        late_nz = prices[mid:][nz_mask[mid:]]
        early_mean = float(early_nz.mean()) if len(early_nz) > 0 else mean_p
        late_mean = float(late_nz.mean()) if len(late_nz) > 0 else mean_p
        price_trend = late_mean - early_mean
        early_std = float(early_nz.std()) if len(early_nz) > 1 else 0.0
        late_std = float(late_nz.std()) if len(late_nz) > 1 else 0.0
        price_focus_shift = late_std - early_std
    else:
        price_trend = 0.0
        price_focus_shift = 0.0

    return {
        "n_events_prefix": float(k),
        "log_prefix_len": float(math.log1p(k)),
        "n_views": float(n_views),
        "n_carts": float(n_carts),
        "has_cart_flag": float(1 if n_carts > 0 else 0),
        "cart_to_view_ratio": float(n_carts / (n_views + 1.0)),
        "cart_share": float(n_carts / float(k)),
        "n_unique_products": float(n_uniq_prods),
        "n_unique_categories": float(n_uniq_cats),
        "n_unique_brands": float(n_uniq_brands),
        "repeated_product_views": float(repeated_product_views),
        "repeated_events_total": float(repeated_events_total),
        "max_product_repeat_count": float(max_prod_repeat),
        "product_exploration_diversity": float(n_uniq_prods / float(k)),
        "category_diversity": float(n_uniq_cats / float(k)),
        "category_entropy": cat_entropy,
        "missing_cat_ratio": float(1.0 - np.mean(has_cat_flags.astype(float))),
        "missing_brand_ratio": float(1.0 - np.mean(has_brand_flags.astype(float))),
        "mean_nonzero_price": mean_p,
        "min_nonzero_price": min_p,
        "max_nonzero_price": max_p,
        "std_nonzero_price": std_p,
        "zero_price_count": float(zero_cnt),
        "zero_price_ratio": float(zero_cnt / float(k)),
        "last_price": last_p,
        "last_price_vs_mean_ratio": last_vs_mean,
        "price_trend_late_minus_early": price_trend,
        "price_focus_shift_std": price_focus_shift,
    }
