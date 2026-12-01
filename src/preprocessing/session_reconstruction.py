"""Phase 3.2: 30-minute inactivity session reconstruction and leakage-safe split assignment.

Processes cleaned user-hash shards independently in DuckDB, ensuring:
1. Strict chronological sorting per user_id with deterministic same-second funnel tie-breaking.
2. Session splitting on >1800s (30-min) inactivity gaps, resolving reused/60-day UUIDs and null sessions.
3. Explicit outage overlap detection against the 37h Nov 14-16 purchase-logging outage.
4. Customer-disjoint chronological split assignment (train / val / test_clean / test_outage).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import psutil

from src.preprocessing.clean_events import DEFAULT_CONFIG, connect_duckdb, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def reconstruct_shard(
    con: duckdb.DuckDBPyConnection,
    cleaned_parquet: Path,
    out_events_parquet: Path,
    out_sessions_parquet: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Reconstruct 30-min inactivity sessions and build session metadata for one shard."""
    out_events_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_sessions_parquet.parent.mkdir(parents=True, exist_ok=True)

    timeout_sec = int(cfg["session_reconstruction"]["inactivity_timeout_seconds"])
    horizon_sec = int(cfg["session_reconstruction"]["prediction_horizon_seconds"])
    out_start = cfg["cleaning"]["outage_start_utc"]
    out_end = cfg["cleaning"]["outage_end_utc"]
    sp = cfg["splits"]

    # Step 1: Chronological sort & 30-min gap sessionization for non-bot users (keep bot flag in stats)
    # Deterministic same-second ordering: view(1) < cart(2) < purchase(3), then product_id, raw_user_session
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE e_ordered AS
        WITH base AS (
            SELECT
                ts,
                user_id,
                event_type,
                product_id,
                category_id,
                category_code,
                category_l1,
                category_l2,
                has_category_code,
                brand,
                has_brand,
                price,
                is_zero_price,
                raw_user_session,
                had_null_raw_session,
                in_outage_window,
                is_bot_user,
                LAG(ts) OVER (
                    PARTITION BY user_id
                    ORDER BY ts,
                             CASE event_type WHEN 'view' THEN 1 WHEN 'cart' THEN 2 ELSE 3 END,
                             product_id,
                             COALESCE(raw_user_session, '')
                ) AS prev_ts
            FROM read_parquet('{cleaned_parquet.as_posix()}')
        ),
        flagged AS (
            SELECT
                *,
                CASE
                    WHEN prev_ts IS NULL THEN 1
                    WHEN (EPOCH(ts) - EPOCH(prev_ts)) > {timeout_sec} THEN 1
                    ELSE 0
                END AS is_new_sess,
                CASE
                    WHEN prev_ts IS NULL THEN 0.0
                    ELSE CAST(EPOCH(ts) - EPOCH(prev_ts) AS DOUBLE)
                END AS gap_from_prev_user_event_sec
            FROM base
        ),
        numbered AS (
            SELECT
                *,
                SUM(is_new_sess) OVER (
                    PARTITION BY user_id
                    ORDER BY ts,
                             CASE event_type WHEN 'view' THEN 1 WHEN 'cart' THEN 2 ELSE 3 END,
                             product_id,
                             COALESCE(raw_user_session, '')
                    ROWS UNBOUNDED PRECEDING
                ) AS user_sess_idx
            FROM flagged
        )
        SELECT
            CAST(user_id AS VARCHAR) || '_' || CAST(user_sess_idx AS VARCHAR) AS session_id,
            ROW_NUMBER() OVER (
                PARTITION BY user_id, user_sess_idx
                ORDER BY ts,
                         CASE event_type WHEN 'view' THEN 1 WHEN 'cart' THEN 2 ELSE 3 END,
                         product_id,
                         COALESCE(raw_user_session, '')
            ) AS event_pos,
            CASE
                WHEN is_new_sess = 1 THEN 0.0
                ELSE gap_from_prev_user_event_sec
            END AS inter_event_sec,
            ts,
            user_id,
            event_type,
            product_id,
            category_id,
            category_code,
            category_l1,
            category_l2,
            has_category_code,
            brand,
            has_brand,
            price,
            is_zero_price,
            raw_user_session,
            had_null_raw_session,
            in_outage_window,
            is_bot_user
        FROM numbered;
        """
    )

    # Write sessionized events (excluding bot users from modeling event store to keep clean & compact,
    # while recording exact bot counts in session/cleaning reports)
    con.execute(
        f"""
        COPY (
            SELECT * FROM e_ordered WHERE NOT is_bot_user
        )
        TO '{out_events_parquet.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    # Step 2: Build session summary table + customer-disjoint chronological splits + 24h cross-session purchase check
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE s_summary AS
        WITH sess_agg AS (
            SELECT
                session_id,
                ANY_VALUE(user_id) AS user_id,
                ANY_VALUE(is_bot_user) AS is_bot_user,
                MIN(ts) AS session_start_ts,
                MAX(ts) AS session_end_ts,
                CAST(EPOCH(MAX(ts)) - EPOCH(MIN(ts)) AS DOUBLE) AS duration_sec,
                COUNT(*) AS n_events,
                SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS n_views,
                SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS n_carts,
                SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS n_purchases,
                MIN(CASE WHEN event_type = 'purchase' THEN event_pos ELSE NULL END) AS first_purchase_pos,
                MIN(CASE WHEN event_type = 'purchase' THEN ts ELSE NULL END) AS first_purchase_ts,
                COUNT(DISTINCT raw_user_session) AS n_raw_uuids,
                BOOL_OR(in_outage_window) AS has_event_in_outage
            FROM e_ordered
            GROUP BY session_id
        ),
        user_purch_events AS (
            SELECT user_id, ts AS purch_ts
            FROM e_ordered
            WHERE event_type = 'purchase'
        ),
        with_next_purch AS (
            SELECT
                s.*,
                -- Earliest customer purchase strictly after session_end_ts (for negative-label horizon verification)
                MIN(CASE WHEN p.purch_ts > s.session_end_ts THEN p.purch_ts ELSE NULL END) AS next_user_purch_after_sess_ts
            FROM sess_agg s
            LEFT JOIN user_purch_events p
              ON s.user_id = p.user_id
             AND p.purch_ts > s.session_end_ts
             AND p.purch_ts <= s.session_end_ts + INTERVAL '{horizon_sec} seconds'
            GROUP BY
                s.session_id, s.user_id, s.is_bot_user, s.session_start_ts, s.session_end_ts,
                s.duration_sec, s.n_events, s.n_views, s.n_carts, s.n_purchases,
                s.first_purchase_pos, s.first_purchase_ts, s.n_raw_uuids, s.has_event_in_outage
        ),
        user_periods AS (
            SELECT
                user_id,
                BOOL_OR(session_start_ts <= TIMESTAMP '{sp["train_end"]}') AS seen_in_train_period,
                BOOL_OR(session_start_ts >= TIMESTAMP '{sp["val_start"]}' AND session_start_ts <= TIMESTAMP '{sp["val_end"]}') AS seen_in_val_period,
                BOOL_OR(session_start_ts >= TIMESTAMP '{sp["test_start"]}') AS seen_in_test_period
            FROM sess_agg
            WHERE NOT is_bot_user
            GROUP BY user_id
        )
        SELECT
            w.session_id,
            w.user_id,
            w.is_bot_user,
            w.session_start_ts,
            w.session_end_ts,
            w.duration_sec,
            w.n_events,
            w.n_views,
            w.n_carts,
            w.n_purchases,
            w.first_purchase_pos,
            w.first_purchase_ts,
            CASE
                WHEN w.first_purchase_pos IS NOT NULL THEN w.first_purchase_pos - 1
                ELSE w.n_events
            END AS pre_purchase_len,
            (w.n_purchases > 0) AS is_purchase_session,
            (w.next_user_purch_after_sess_ts IS NOT NULL) AS has_future_user_purch_24h,
            -- Outage overlap: session itself or its +24h verification horizon overlaps the 37h zero-purchase outage
            (
                w.has_event_in_outage
                OR (
                    w.session_end_ts + INTERVAL '{horizon_sec} seconds' > TIMESTAMP '{out_start}'
                    AND w.session_start_ts < TIMESTAMP '{out_end}'
                )
            ) AS outage_horizon_overlap,
            w.n_raw_uuids,
            CASE
                WHEN w.is_bot_user THEN 'excluded_bot'
                WHEN w.session_start_ts <= TIMESTAMP '{sp["train_end"]}'
                     AND w.session_end_ts <= TIMESTAMP '{sp["train_end"]}' THEN 'train'
                WHEN w.session_start_ts >= TIMESTAMP '{sp["val_start"]}'
                     AND w.session_end_ts <= TIMESTAMP '{sp["val_end"]}'
                     AND NOT u.seen_in_train_period THEN 'val'
                WHEN w.session_start_ts >= TIMESTAMP '{sp["test_start"]}'
                     AND NOT u.seen_in_train_period
                     AND NOT u.seen_in_val_period THEN
                     CASE
                         WHEN (
                             w.has_event_in_outage
                             OR (
                                 w.session_end_ts + INTERVAL '{horizon_sec} seconds' > TIMESTAMP '{out_start}'
                                 AND w.session_start_ts < TIMESTAMP '{out_end}'
                             )
                         ) THEN 'test_outage'
                         ELSE 'test_clean'
                     END
                WHEN (w.session_start_ts <= TIMESTAMP '{sp["train_end"]}' AND w.session_end_ts > TIMESTAMP '{sp["train_end"]}')
                  OR (w.session_start_ts <= TIMESTAMP '{sp["val_end"]}' AND w.session_end_ts > TIMESTAMP '{sp["val_end"]}')
                  THEN 'excluded_boundary_span'
                WHEN w.session_start_ts >= TIMESTAMP '{sp["val_start"]}'
                     AND (u.seen_in_train_period OR u.seen_in_val_period) THEN 'excluded_returning_user'
                ELSE 'excluded_other'
            END AS split_name
        FROM with_next_purch w
        LEFT JOIN user_periods u USING (user_id);
        """
    )

    con.execute(
        f"""
        COPY (SELECT * FROM s_summary)
        TO '{out_sessions_parquet.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    # Reused raw UUID splits diagnostic
    uuid_splits = con.execute(
        """
        WITH raw_u AS (
            SELECT raw_user_session,
                   COUNT(DISTINCT session_id) AS n_reconstructed,
                   EPOCH(MAX(ts)) - EPOCH(MIN(ts)) AS raw_span_sec
            FROM e_ordered
            WHERE raw_user_session IS NOT NULL AND NOT is_bot_user
            GROUP BY raw_user_session
        )
        SELECT
            COUNT(*) AS total_raw_uuids,
            SUM(CASE WHEN n_reconstructed > 1 THEN 1 ELSE 0 END) AS uuids_split_by_30m_gap,
            MAX(raw_span_sec) AS max_raw_uuid_span_sec
        FROM raw_u;
        """
    ).fetchone()

    split_rows = con.execute(
        """
        SELECT
            split_name,
            COUNT(*) AS n_sessions,
            SUM(CASE WHEN is_purchase_session THEN 1 ELSE 0 END) AS n_purchase_sessions,
            SUM(CASE WHEN pre_purchase_len >= 5 THEN 1 ELSE 0 END) AS n_len_ge_5,
            SUM(CASE WHEN pre_purchase_len >= 5 AND is_purchase_session THEN 1 ELSE 0 END) AS n_len_ge_5_purch,
            MAX(duration_sec) AS max_duration_sec
        FROM s_summary
        GROUP BY split_name;
        """
    ).fetchall()

    return {
        "total_raw_uuids": int(uuid_splits[0] or 0),
        "uuids_split_by_30m_gap": int(uuid_splits[1] or 0),
        "max_raw_uuid_span_sec": float(uuid_splits[2] or 0.0),
        "splits": {
            r[0]: {
                "n_sessions": int(r[1]),
                "n_purchase_sessions": int(r[2]),
                "n_len_ge_5": int(r[3]),
                "n_len_ge_5_purch": int(r[4]),
                "max_duration_sec": float(r[5] or 0.0),
            }
            for r in split_rows
        },
    }


def run_session_reconstruction(config_path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_config(config_path)
    t0 = time.perf_counter()
    proc_dir = Path(cfg["processed_dir"])
    clean_dir = proc_dir / "cleaned_events"
    ev_dir = proc_dir / "sessionized_events"
    sess_dir = proc_dir / "reconstructed_sessions"
    for d in (ev_dir, sess_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    con = connect_duckdb(cfg)
    n_shards = int(cfg["num_user_shards"])
    proc = psutil.Process(os.getpid())
    peak_rss_mb = 0.0

    agg_splits: dict[str, dict[str, float | int]] = {}
    total_raw_uuids = 0
    total_split_uuids = 0
    max_raw_span = 0.0

    for s in range(n_shards):
        in_p = clean_dir / f"shard={s}" / "cleaned.parquet"
        out_ev = ev_dir / f"shard={s}" / "events.parquet"
        out_sess = sess_dir / f"shard={s}" / "sessions.parquet"
        st = reconstruct_shard(con, in_p, out_ev, out_sess, cfg)
        total_raw_uuids += st["total_raw_uuids"]
        total_split_uuids += st["uuids_split_by_30m_gap"]
        max_raw_span = max(max_raw_span, st["max_raw_uuid_span_sec"])

        for sp_name, vals in st["splits"].items():
            cur = agg_splits.setdefault(
                sp_name,
                {"n_sessions": 0, "n_purchase_sessions": 0, "n_len_ge_5": 0, "n_len_ge_5_purch": 0, "max_duration_sec": 0.0},
            )
            cur["n_sessions"] += vals["n_sessions"]
            cur["n_purchase_sessions"] += vals["n_purchase_sessions"]
            cur["n_len_ge_5"] += vals["n_len_ge_5"]
            cur["n_len_ge_5_purch"] += vals["n_len_ge_5_purch"]
            cur["max_duration_sec"] = max(float(cur["max_duration_sec"]), vals["max_duration_sec"])

        rss_mb = proc.memory_info().rss / (1024**2)
        peak_rss_mb = max(peak_rss_mb, rss_mb)
        print(f"  Reconstructed shard {s:2d}/{n_shards} | RSS={rss_mb:.1f} MB", flush=True)

    con.close()
    # Remove intermediate cleaned_events shards once sessionized_events is safely written to save disk
    if clean_dir.exists():
        shutil.rmtree(clean_dir, ignore_errors=True)
    temp_dir = Path(cfg["duckdb"]["temp_directory"])
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)

    summary = {
        "reconstruction_seconds": round(time.perf_counter() - t0, 2),
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "raw_uuid_diagnostics": {
            "total_raw_uuids_non_bot": total_raw_uuids,
            "uuids_split_by_30m_inactivity": total_split_uuids,
            "max_raw_uuid_span_sec": max_raw_span,
        },
        "splits": agg_splits,
    }
    out_json = PROJECT_ROOT / "results" / "session_reconstruction_stats.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_session_reconstruction()
