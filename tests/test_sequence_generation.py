"""Tests for Phase 4 sequence and prefix generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.sequence_generation.prefix_generator import compute_prefix_len, encode_prefix_slice


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_prefix_rounding_and_no_future_leak() -> None:
    assert compute_prefix_len(5, 0.2) == 1
    assert compute_prefix_len(5, 0.4) == 2
    assert compute_prefix_len(5, 0.6) == 3
    assert compute_prefix_len(5, 0.8) == 4
    assert compute_prefix_len(10, 0.2) == 2

    vocabs = {
        "event_type": {"<PAD>": 0, "view": 1, "cart": 2},
        "category_l1": {"<PAD>": 0, "unknown": 1, "electronics": 2},
        "category_l2": {"<PAD>": 0, "unknown": 1, "smartphone": 2},
        "brand": {"<PAD>": 0, "unknown": 1, "apple": 2},
    }
    enc = encode_prefix_slice(
        ev_types=np.array(["view", "view", "cart", "view", "view"]),
        cat_l1=np.array(["electronics"] * 5),
        cat_l2=np.array(["smartphone"] * 5),
        brands=np.array(["apple", "unknown", "apple", "samsung", "apple"]),
        prices=np.array([100.0, 200.0, 100.0, 999.0, 888.0]),
        zero_flags=np.array([False] * 5),
        inter_secs=np.array([0.0, 12.0, 8.0, 50.0, 60.0]),
        prod_ids=np.array([10, 20, 10, 30, 40]),
        ts_epochs=np.array([1000.0, 1012.0, 1020.0, 1070.0, 1130.0]),
        k=3,
        max_seq_len=50,
        vocabs=vocabs,
    )
    assert enc["seq_event_ids"] == [1, 1, 2]
    assert enc["seq_prices"] == [100.0, 200.0, 100.0]
    assert enc["seq_prod_cum_freq"] == [1, 1, 2]
    assert enc["prediction_ts_epoch"] == 1020.0
    assert 999.0 not in enc["seq_prices"]


def test_real_sequence_statistics_valid() -> None:
    p = PROJECT_ROOT / "results" / "sequence_statistics.json"
    assert p.exists(), "Run Phase 4 sequence generation pipeline first."
    st = json.loads(p.read_text(encoding="utf-8"))
    assert st["all_sequence_checks_passed"] is True
    lc = st["leakage_checks"]
    assert lc["purchase_events_in_inputs"] == 0
    assert lc["post_purchase_ts_events"] == 0
    assert lc["customer_overlap_train_val"] == 0
    assert lc["customer_overlap_train_test"] == 0
    assert lc["customer_overlap_val_test"] == 0
