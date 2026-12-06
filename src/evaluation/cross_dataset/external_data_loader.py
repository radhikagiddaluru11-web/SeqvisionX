"""Phase 13 Step 13.3: Memory-Efficient Retailrocket Loader & 30-Min Session Reconstructor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_RR_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket"
PROC_RR_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def build_category_lookup(rr_dir: Path | str = RAW_RR_DIR) -> dict[int, tuple[int, int]]:
    """Map itemid -> (root_cat_l1_int, leaf_cat_l2_int) using category_tree.csv & item_properties."""
    rdir = Path(rr_dir)
    tree_df = pd.read_csv(rdir / "category_tree.csv")
    parent_map: dict[int, int | None] = {}
    for _, row in tree_df.iterrows():
        cid = int(row["categoryid"])
        pid = None if pd.isna(row["parentid"]) else int(row["parentid"])
        parent_map[cid] = pid

    root_cache: dict[int, int] = {}

    def _find_root(cid: int) -> int:
        if cid in root_cache:
            return root_cache[cid]
        cur = cid
        seen = set()
        while parent_map.get(cur) is not None and cur not in seen:
            seen.add(cur)
            cur = int(parent_map[cur])  # type: ignore[arg-type]
        root_cache[cid] = cur
        return cur

    # Normalize category IDs cleanly to 1-indexed compact integers (0 = pad, 1 = unknown)
    l1_roots = sorted({_find_root(int(c)) for c in parent_map.keys()})
    l1_vocab = {c: i + 2 for i, c in enumerate(l1_roots)}
    l2_vocab = {int(c): i + 2 for i, c in enumerate(sorted(parent_map.keys()))}

    con = duckdb.connect(database=":memory:")
    ip_glob = str(rdir / "item_properties_part*.csv").replace("\\", "/")
    rows = con.execute(
        f"""
        SELECT CAST(itemid AS BIGINT) AS itemid,
               ARG_MAX(TRY_CAST(value AS BIGINT), timestamp) AS cat_id
        FROM read_csv_auto('{ip_glob}')
        WHERE property = 'categoryid' AND TRY_CAST(value AS BIGINT) IS NOT NULL
        GROUP BY itemid
        """
    ).fetchall()
    con.close()

    item_cat_map: dict[int, tuple[int, int]] = {}
    for iid, cid in rows:
        cid_i = int(cid)
        r_cid = _find_root(cid_i)
        item_cat_map[int(iid)] = (l1_vocab.get(r_cid, 1), l2_vocab.get(cid_i, 1))
    return item_cat_map


def prepare_retailrocket_sessions(
    rr_dir: Path | str = RAW_RR_DIR,
    proc_dir: Path | str = PROC_RR_DIR,
    out_dir: Path | str = CROSS_OUT_DIR,
    session_timeout_ms: int = 1_800_000,
    min_pre_len: int = 5,
    max_sessions_per_visitor: int = 100,
) -> dict[str, Any]:
    """Reconstruct 30-min inactivity sessions, filter anomalies, and materialize clean session/event Parquets."""
    rdir = Path(rr_dir)
    pdir = Path(proc_dir)
    pdir.mkdir(parents=True, exist_ok=True)

    ev_path = str(rdir / "events.csv").replace("\\", "/")
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='4GB'; SET threads=4;")

    # 1. Deduplicate exact (visitorid, timestamp, event, itemid), map event names, reconstruct 30-min sessions
    events_df = con.execute(
        f"""
        WITH dedup AS (
            SELECT DISTINCT
                CAST(visitorid AS BIGINT) AS user_id,
                CAST(timestamp AS BIGINT) AS ts_ms,
                CASE event
                    WHEN 'view' THEN 'view'
                    WHEN 'addtocart' THEN 'cart'
                    WHEN 'transaction' THEN 'purchase'
                END AS event_type,
                CAST(itemid AS BIGINT) AS product_id
            FROM read_csv_auto('{ev_path}')
            WHERE visitorid IS NOT NULL AND timestamp IS NOT NULL AND itemid IS NOT NULL
        ),
        lagged AS (
            SELECT *,
                   LAG(ts_ms) OVER (PARTITION BY user_id ORDER BY ts_ms, event_type, product_id) AS prev_ts
            FROM dedup
        ),
        sess AS (
            SELECT *,
                   SUM(CASE WHEN prev_ts IS NULL OR (ts_ms - prev_ts) > {int(session_timeout_ms)} THEN 1 ELSE 0 END)
                     OVER (PARTITION BY user_id ORDER BY ts_ms, event_type, product_id) AS sess_num
            FROM lagged
        )
        SELECT
            CAST(user_id AS VARCHAR) || '_' || CAST(sess_num AS VARCHAR) AS session_id,
            user_id,
            sess_num,
            ts_ms,
            CAST(ts_ms AS DOUBLE) / 1000.0 AS ts_sec,
            event_type,
            product_id
        FROM sess
        ORDER BY user_id, ts_ms, event_type, product_id
        """
    ).fetch_df()
    con.close()

    raw_n_events = len(events_df)
    sess_per_user = events_df.groupby("user_id")["sess_num"].nunique()
    bot_users = set(sess_per_user[sess_per_user > max_sessions_per_visitor].index.tolist())
    if bot_users:
        events_df = events_df[~events_df["user_id"].isin(bot_users)].reset_index(drop=True)

    # Attach Retailrocket hierarchical category IDs (1 = unknown if unmapped)
    item_cat_map = build_category_lookup(rdir)
    pids = events_df["product_id"].to_numpy(dtype="int64")
    c1_arr = [item_cat_map.get(int(p), (1, 1))[0] for p in pids]
    c2_arr = [item_cat_map.get(int(p), (1, 1))[1] for p in pids]
    events_df["cat_l1_id"] = pd.Series(c1_arr, dtype="int32")
    events_df["cat_l2_id"] = pd.Series(c2_arr, dtype="int32")

    # Save ALL sessions metadata (needed for strict causal 7-day prior history across earlier user sessions)
    events_df["_is_view"] = (events_df["event_type"] == "view").astype("int32")
    events_df["_is_cart"] = (events_df["event_type"] == "cart").astype("int32")
    events_df["_is_purch"] = (events_df["event_type"] == "purchase").astype("int32")
    sess_summary = (
        events_df.groupby(["session_id", "user_id"], sort=False)
        .agg(
            session_start_ts=("ts_sec", "min"),
            session_end_ts=("ts_sec", "max"),
            n_events=("event_type", "size"),
            n_views=("_is_view", "sum"),
            n_carts=("_is_cart", "sum"),
            n_purchases=("_is_purch", "sum"),
        )
        .reset_index()
    )
    events_df.drop(columns=["_is_view", "_is_cart", "_is_purch"], inplace=True)
    sess_summary["duration_sec"] = (sess_summary["session_end_ts"] - sess_summary["session_start_ts"]).clip(lower=0.0)
    sess_summary["is_purchase_session"] = (sess_summary["n_purchases"] > 0).astype("int8")

    # Find first purchase timestamp per session to extract leakage-free pre-purchase sequences
    buy_first = (
        events_df[events_df["event_type"] == "purchase"]
        .groupby("session_id")["ts_ms"]
        .min()
        .rename("first_buy_ts_ms")
    )
    ev_with_buy = events_df.merge(buy_first, on="session_id", how="left")
    pre_mask = (ev_with_buy["event_type"] != "purchase") & (
        ev_with_buy["first_buy_ts_ms"].isna() | (ev_with_buy["ts_ms"] < ev_with_buy["first_buy_ts_ms"])
    )
    pre_events = ev_with_buy.loc[pre_mask].drop(columns=["first_buy_ts_ms"]).copy()
    pre_events["event_pos"] = pre_events.groupby("session_id", sort=False).cumcount()

    pre_lens = pre_events.groupby("session_id")["event_type"].size().rename("pre_len")
    sess_summary = sess_summary.merge(pre_lens, on="session_id", how="left")
    sess_summary["pre_len"] = sess_summary["pre_len"].fillna(0).astype("int32")

    eligible_sids = set(sess_summary.loc[sess_summary["pre_len"] >= min_pre_len, "session_id"])
    eligible_pre_events = pre_events[pre_events["session_id"].isin(eligible_sids)].reset_index(drop=True)
    eligible_sessions = sess_summary[sess_summary["session_id"].isin(eligible_sids)].reset_index(drop=True)

    sess_summary.to_parquet(pdir / "all_sessions.parquet", index=False)
    events_df.to_parquet(pdir / "all_clean_events.parquet", index=False)
    eligible_sessions.to_parquet(pdir / "eligible_sessions.parquet", index=False)
    eligible_pre_events.to_parquet(pdir / "eligible_pre_events.parquet", index=False)

    profile = {
        "dataset": "Retailrocket Recommender System Dataset",
        "dedup_events": int(raw_n_events),
        "bot_users_filtered_gt100_sess": int(len(bot_users)),
        "clean_events": int(len(events_df)),
        "total_sessions": int(len(sess_summary)),
        "total_purchase_sessions": int(sess_summary["is_purchase_session"].sum()),
        "overall_session_positive_rate": round(float(sess_summary["is_purchase_session"].mean()), 6),
        "min_pre_purchase_len_filter": int(min_pre_len),
        "eligible_sessions_count": int(len(eligible_sessions)),
        "eligible_purchase_sessions": int(eligible_sessions["is_purchase_session"].sum()),
        "eligible_positive_rate": round(float(eligible_sessions["is_purchase_session"].mean()), 6),
        "eligible_unique_visitors": int(eligible_sessions["user_id"].nunique()),
        "missing_category_event_rate": round(float((events_df["cat_l1_id"] == 1).mean()), 4),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "external_dataset_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
