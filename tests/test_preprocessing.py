"""Unit and integration tests for Phase 3 preprocessing and session reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest
import yaml

from src.preprocessing.clean_events import clean_shard
from src.preprocessing.session_reconstruction import reconstruct_shard


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_clean_and_reconstruct_synthetic_edge_cases(tmp_path: Path) -> None:
    """Verify dedup, zero-price flagging, bot detection, 30-min split, outage & leakage isolation."""
    cfg = {
        "duckdb": {"memory_limit": "512MB", "threads": 2, "temp_directory": (tmp_path / "tmp").as_posix()},
        "cleaning": {
            "min_timestamp": "2019-10-01 00:00:00",
            "max_timestamp": "2019-11-30 23:59:59",
            "outage_start_utc": "2019-11-14 19:00:00",
            "outage_end_utc": "2019-11-16 08:00:00",
            "bot_rules": {"max_user_total_events": 1000, "max_events_per_minute": 5},
        },
        "session_reconstruction": {"inactivity_timeout_seconds": 1800, "prediction_horizon_seconds": 86400},
        "splits": {
            "train_start": "2019-10-01 00:00:00",
            "train_end": "2019-10-24 23:59:59",
            "val_start": "2019-10-25 00:00:00",
            "val_end": "2019-10-31 23:59:59",
            "test_start": "2019-11-01 00:00:00",
            "test_end": "2019-11-30 23:59:59",
        },
    }

    con = duckdb.connect(":memory:")
    raw_p = tmp_path / "raw.parquet"
    # User 1: train session with exact duplicate + zero-price view + reused UUID split by >30m gap
    # User 2: val session + returning test session (test must be excluded_returning_user!)
    # User 3: clean test session in Nov 5
    # User 4: outage session in Nov 15
    # User 5: bot (>5 events in 1 minute)
    rows = [
        ("2019-10-10 10:00:00", "view", 101, 10, "electronics.phone", "apple", 0.0, 1, "uuid-1"),
        ("2019-10-10 10:00:00", "view", 101, 10, "electronics.phone", "apple", 0.0, 1, "uuid-1"),  # exact dup
        ("2019-10-10 10:05:00", "cart", 101, 10, None, None, 500.0, 1, None),  # null session recovered
        ("2019-10-10 10:10:00", "purchase", 101, 10, "electronics.phone", "apple", 500.0, 1, "uuid-1"),
        ("2019-10-20 12:00:00", "view", 102, 10, "electronics.phone", "samsung", 300.0, 1, "uuid-1"),  # reused uuid -> new session!
        ("2019-10-26 09:00:00", "view", 201, 20, "apparel.shoes", "nike", 80.0, 2, "uuid-2"),
        ("2019-11-05 09:00:00", "view", 202, 20, "apparel.shoes", "nike", 90.0, 2, "uuid-2b"),  # returning user -> excluded
        ("2019-11-05 14:00:00", "view", 301, 30, "home.sofa", None, 400.0, 3, "uuid-3"),
        ("2019-11-15 10:00:00", "view", 401, 40, "home.bed", None, 200.0, 4, "uuid-4"),
    ]
    for idx in range(6):  # User 5: 6 events in same minute -> bot (>5/min)
        rows.append((f"2019-10-05 01:00:0{idx}", "view", 500 + idx, 50, None, None, 10.0, 5, "uuid-bot"))

    con.execute("""
        CREATE TABLE tmp_raw (
            ts TIMESTAMP, event_type VARCHAR, product_id BIGINT, category_id BIGINT,
            raw_category_code VARCHAR, raw_brand VARCHAR, price DOUBLE, user_id BIGINT, raw_user_session VARCHAR
        );
    """)
    con.executemany("INSERT INTO tmp_raw VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(f"COPY tmp_raw TO '{raw_p.as_posix()}' (FORMAT PARQUET);")

    cleaned_p = tmp_path / "cleaned.parquet"
    ev_p = tmp_path / "events.parquet"
    sess_p = tmp_path / "sessions.parquet"

    st_clean = clean_shard(con, raw_p.as_posix(), cleaned_p, cfg)
    assert st_clean["duplicates_removed"] == 1
    assert st_clean["bot_users"] == 1

    st_recon = reconstruct_shard(con, cleaned_p, ev_p, sess_p, cfg)
    assert st_recon["uuids_split_by_30m_gap"] == 1

    sess_rows = con.execute(
        f"SELECT user_id, split_name, n_events, pre_purchase_len, is_purchase_session FROM read_parquet('{sess_p.as_posix()}') ORDER BY user_id, session_start_ts"
    ).fetchall()

    by_user = {}
    for uid, sp, nev, pre_len, is_p in sess_rows:
        by_user.setdefault(uid, []).append((sp, nev, pre_len, is_p))

    assert len(by_user[1]) == 2  # reused uuid split into 2 sessions
    assert by_user[1][0] == ("train", 3, 2, True)  # view + cart before purchase -> pre_purchase_len == 2!
    assert by_user[1][1] == ("train", 1, 1, False)
    assert by_user[2][0][0] == "val"
    assert by_user[2][1][0] == "excluded_returning_user"
    assert by_user[3][0][0] == "test_clean"
    assert by_user[4][0][0] == "test_outage"
    assert by_user[5][0][0] == "excluded_bot"
    con.close()


def test_real_data_quality_report_if_generated() -> None:
    """Verify full-scale REES46 Phase 3 output passes all anti-leakage and quality invariants."""
    dq_path = PROJECT_ROOT / "results" / "data_quality_report.json"
    assert dq_path.exists(), "Run Phase 3 preprocessing pipeline before running validation tests."
    rep = json.loads(dq_path.read_text(encoding="utf-8"))
    assert rep["all_validation_checks_passed"] is True
    chk = rep["validation_checks"]
    for zero_key in (
        "bad_ts", "bad_event_type", "bad_ids", "bad_price", "null_imputed_cols",
        "non_monotonic_ts", "broken_event_pos", "invalid_inter_event_gap",
        "remaining_exact_duplicates", "customer_overlap_train_val",
        "customer_overlap_train_test", "customer_overlap_val_test",
    ):
        assert chk[zero_key] == 0, f"Expected {zero_key} == 0, got {chk[zero_key]}"
    assert chk["clean_sessions_non_bot"] > 15_000_000
    splits = {s["split_name"]: s for s in rep["split_summary"]}
    assert splits["train"]["len_ge_5_sessions"] > 1_000_000
    assert splits["val"]["len_ge_5_sessions"] > 100_000
    assert splits["test_clean"]["len_ge_5_sessions"] > 1_000_000
