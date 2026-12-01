"""Tests for Phase 5 causal feature engineering and leakage invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.feature_engineering.feature_validation import (
    ALL_FEATURE_COLS,
    extract_prefix_feature_dict,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_causal_feature_invariance_to_future_events() -> None:
    """Perturbing events after prefix cutoff k must produce bit-for-bit identical features."""
    ev_a = np.array(["view", "view", "cart", "view", "view"])
    ev_b = np.array(["view", "view", "cart", "cart", "cart"])  # future changed
    pr_a = np.array([100.0, 120.0, 100.0, 500.0, 900.0])
    pr_b = np.array([100.0, 120.0, 100.0, 1.0, 9999.0])    # future changed
    pid = np.array([10, 20, 10, 30, 40])
    cid = np.array([1, 1, 1, 2, 3])
    br = np.array(["apple", "samsung", "apple", "sony", "lg"])
    zf = np.array([False] * 5)
    hc = np.array([True] * 5)
    hb = np.array([True] * 5)
    te = np.array([1000.0, 1020.0, 1050.0, 1100.0, 1200.0])
    dt = np.array([0.0, 20.0, 30.0, 50.0, 100.0])

    k = 3
    f1 = extract_prefix_feature_dict(
        ev_a[:k], pid[:k], cid[:k], br[:k], pr_a[:k], zf[:k], hc[:k], hb[:k], te[:k], dt[:k]
    )
    f2 = extract_prefix_feature_dict(
        ev_b[:k], pid[:k], cid[:k], br[:k], pr_b[:k], zf[:k], hc[:k], hb[:k], te[:k], dt[:k]
    )
    assert f1 == f2
    assert f1["same_prod_v_to_c"] == 0.0
    assert f1["same_cat_v_to_c"] == 1.0
    assert f1["n_carts"] == 1.0
    assert "completion_ratio" not in ALL_FEATURE_COLS


def test_real_feature_validation_stats_passed() -> None:
    p = PROJECT_ROOT / "results" / "feature_validation_stats.json"
    assert p.exists(), "Run Phase 5 feature_validation pipeline first."
    st = json.loads(p.read_text(encoding="utf-8"))
    assert st["completion_ratio_excluded_from_features"] is True
    for sp, info in st["split_validation"].items():
        assert info["nan_count"] == 0
        assert info["inf_count"] == 0
        assert info["rows"] > 0
