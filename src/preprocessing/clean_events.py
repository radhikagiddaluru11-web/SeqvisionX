"""Phase 3.1: Out-of-core event cleaning and sharding for REES46 clickstream logs.

Uses DuckDB + Parquet user-hash sharding so 109.95M raw events are cleaned,
deduplicated, standardized, and bot-flagged within <2.5 GB RAM.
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
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocessing.yaml"


def load_config(config_path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def connect_duckdb(cfg: dict[str, Any], db_path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    duck_cfg = cfg["duckdb"]
    temp_dir = Path(duck_cfg["temp_directory"])
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=db_path)
    con.execute(f"SET memory_limit='{duck_cfg['memory_limit']}';")
    con.execute(f"SET threads={int(duck_cfg['threads'])};")
    con.execute(f"SET temp_directory='{temp_dir.as_posix()}';")
    con.execute("SET preserve_insertion_order=false;")
    return con


def shard_raw_csvs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Stream raw CSV files once and partition by user_id % num_shards into Parquet."""
    t0 = time.perf_counter()
    n_shards = int(cfg["num_user_shards"])
    proc_dir = Path(cfg["processed_dir"])
    raw_shard_dir = proc_dir / "_raw_sharded"
    if raw_shard_dir.exists():
        shutil.rmtree(raw_shard_dir)
    raw_shard_dir.mkdir(parents=True, exist_ok=True)

    cols = (
        "{'event_time':'VARCHAR','event_type':'VARCHAR','product_id':'BIGINT',"
        "'category_id':'BIGINT','category_code':'VARCHAR','brand':'VARCHAR',"
        "'price':'DOUBLE','user_id':'BIGINT','user_session':'VARCHAR'}"
    )
    quoted_files = ", ".join(f"'{Path(p).as_posix()}'" for p in cfg["raw_files"])

    con = connect_duckdb(cfg)
    raw_count = con.execute(
        f"SELECT COUNT(*) FROM read_csv([{quoted_files}], header=true, delim=',', quote='\"', columns={cols});"
    ).fetchone()[0]

    con.execute(
        f"""
        COPY (
            SELECT
                CAST(ABS(user_id) % {n_shards} AS INTEGER) AS shard,
                TRY_STRPTIME(replace(event_time, ' UTC', ''), '%Y-%m-%d %H:%M:%S') AS ts,
                LOWER(TRIM(event_type)) AS event_type,
                product_id,
                category_id,
                NULLIF(TRIM(category_code), '') AS raw_category_code,
                NULLIF(LOWER(TRIM(brand)), '') AS raw_brand,
                price,
                user_id,
                NULLIF(TRIM(user_session), '') AS raw_user_session
            FROM read_csv([{quoted_files}], header=true, delim=',', quote='\"', columns={cols})
        )
        TO '{raw_shard_dir.as_posix()}'
        (FORMAT PARQUET, PARTITION_BY (shard), COMPRESSION ZSTD, OVERWRITE_OR_IGNORE true);
        """
    )
    con.close()
    elapsed = round(time.perf_counter() - t0, 2)
    return {"raw_row_count": int(raw_count), "num_shards": n_shards, "shard_seconds": elapsed}


def clean_shard(
    con: duckdb.DuckDBPyConnection,
    raw_parquet_glob: str,
    out_parquet_path: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Clean one user-hash shard: validate, deduplicate, impute missingness, and flag bots/anomalies."""
    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    clean_cfg = cfg["cleaning"]
    min_ts = clean_cfg["min_timestamp"]
    max_ts = clean_cfg["max_timestamp"]
    out_start = clean_cfg["outage_start_utc"]
    out_end = clean_cfg["outage_end_utc"]
    max_user_ev = int(clean_cfg["bot_rules"]["max_user_total_events"])
    max_ev_min = int(clean_cfg["bot_rules"]["max_events_per_minute"])

    con.execute(f"CREATE OR REPLACE TEMP TABLE s_raw AS SELECT * FROM read_parquet('{raw_parquet_glob}');")

    stats_before = con.execute(
        f"""
        SELECT
            COUNT(*) AS n_raw,
            SUM(CASE WHEN ts IS NULL OR ts < TIMESTAMP '{min_ts}' OR ts > TIMESTAMP '{max_ts}' THEN 1 ELSE 0 END) AS bad_ts,
            SUM(CASE WHEN event_type NOT IN ('view','cart','purchase') OR event_type IS NULL THEN 1 ELSE 0 END) AS bad_evt,
            SUM(CASE WHEN product_id IS NULL OR product_id <= 0 THEN 1 ELSE 0 END) AS bad_prod,
            SUM(CASE WHEN category_id IS NULL OR category_id <= 0 THEN 1 ELSE 0 END) AS bad_cat,
            SUM(CASE WHEN user_id IS NULL OR user_id <= 0 THEN 1 ELSE 0 END) AS bad_user,
            SUM(CASE WHEN price IS NULL OR price < 0 THEN 1 ELSE 0 END) AS bad_price,
            SUM(CASE WHEN price = 0 THEN 1 ELSE 0 END) AS zero_price_raw,
            SUM(CASE WHEN raw_user_session IS NULL THEN 1 ELSE 0 END) AS null_session_raw,
            SUM(CASE WHEN raw_category_code IS NULL THEN 1 ELSE 0 END) AS null_cat_code_raw,
            SUM(CASE WHEN raw_brand IS NULL THEN 1 ELSE 0 END) AS null_brand_raw
        FROM s_raw;
        """
    ).fetchone()

    # Exact full-row deduplication + valid record filtering
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE s_dedup AS
        SELECT DISTINCT
            ts,
            event_type,
            product_id,
            category_id,
            raw_category_code,
            raw_brand,
            price,
            user_id,
            raw_user_session
        FROM s_raw
        WHERE ts IS NOT NULL
          AND ts >= TIMESTAMP '{min_ts}'
          AND ts <= TIMESTAMP '{max_ts}'
          AND event_type IN ('view', 'cart', 'purchase')
          AND product_id > 0
          AND category_id > 0
          AND user_id > 0
          AND price IS NOT NULL
          AND price >= 0.0;
        """
    )

    n_dedup = con.execute("SELECT COUNT(*) FROM s_dedup;").fetchone()[0]

    # Bot detection per user_id using documented rules
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE s_bots AS
        WITH per_min AS (
            SELECT user_id, DATE_TRUNC('minute', ts) AS min_bucket, COUNT(*) AS ev_per_min
            FROM s_dedup
            GROUP BY user_id, min_bucket
        ),
        user_max_min AS (
            SELECT user_id, MAX(ev_per_min) AS peak_ev_per_min
            FROM per_min
            GROUP BY user_id
        ),
        user_tot AS (
            SELECT user_id, COUNT(*) AS total_ev
            FROM s_dedup
            GROUP BY user_id
        )
        SELECT
            t.user_id,
            t.total_ev,
            m.peak_ev_per_min,
            (t.total_ev > {max_user_ev} OR m.peak_ev_per_min > {max_ev_min}) AS is_bot_user
        FROM user_tot t
        JOIN user_max_min m USING (user_id);
        """
    )

    bot_summary = con.execute(
        """
        SELECT
            COUNT(*) AS unique_users,
            SUM(CASE WHEN is_bot_user THEN 1 ELSE 0 END) AS bot_users,
            SUM(CASE WHEN is_bot_user THEN total_ev ELSE 0 END) AS bot_events
        FROM s_bots;
        """
    ).fetchone()

    # Standardize columns, encode missingness indicators, flag outage & zero-price
    con.execute(
        f"""
        COPY (
            SELECT
                d.ts,
                d.user_id,
                d.event_type,
                d.product_id,
                d.category_id,
                COALESCE(d.raw_category_code, 'unknown') AS category_code,
                COALESCE(NULLIF(SPLIT_PART(COALESCE(d.raw_category_code, 'unknown'), '.', 1), ''), 'unknown') AS category_l1,
                COALESCE(NULLIF(SPLIT_PART(COALESCE(d.raw_category_code, 'unknown'), '.', 2), ''), 'unknown') AS category_l2,
                (d.raw_category_code IS NOT NULL) AS has_category_code,
                COALESCE(d.raw_brand, 'unknown') AS brand,
                (d.raw_brand IS NOT NULL) AS has_brand,
                d.price,
                (d.price = 0.0) AS is_zero_price,
                d.raw_user_session,
                (d.raw_user_session IS NULL) AS had_null_raw_session,
                (d.ts >= TIMESTAMP '{out_start}' AND d.ts < TIMESTAMP '{out_end}') AS in_outage_window,
                b.is_bot_user
            FROM s_dedup d
            JOIN s_bots b USING (user_id)
        )
        TO '{out_parquet_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    return {
        "n_raw": int(stats_before[0]),
        "bad_ts": int(stats_before[1]),
        "bad_evt": int(stats_before[2]),
        "bad_prod": int(stats_before[3]),
        "bad_cat": int(stats_before[4]),
        "bad_user": int(stats_before[5]),
        "bad_price": int(stats_before[6]),
        "zero_price_raw": int(stats_before[7]),
        "null_session_raw": int(stats_before[8]),
        "null_cat_code_raw": int(stats_before[9]),
        "null_brand_raw": int(stats_before[10]),
        "n_after_dedup": int(n_dedup),
        "duplicates_removed": int(stats_before[0]) - int(n_dedup),
        "unique_users": int(bot_summary[0]),
        "bot_users": int(bot_summary[1]),
        "bot_events": int(bot_summary[2]),
    }


def run_cleaning(config_path: Path | str = DEFAULT_CONFIG, keep_raw_shards: bool = False) -> dict[str, Any]:
    cfg = load_config(config_path)
    t0 = time.perf_counter()
    proc_dir = Path(cfg["processed_dir"])
    clean_dir = proc_dir / "cleaned_events"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)

    print("Step 3.1a: Sharding raw CSV files by user_id hash...", flush=True)
    shard_stats = shard_raw_csvs(cfg)
    print(f"  Sharded {shard_stats['raw_row_count']:,} rows in {shard_stats['shard_seconds']}s.", flush=True)

    n_shards = int(cfg["num_user_shards"])
    raw_shard_dir = proc_dir / "_raw_sharded"
    con = connect_duckdb(cfg)

    totals = {
        "n_raw": 0, "bad_ts": 0, "bad_evt": 0, "bad_prod": 0, "bad_cat": 0,
        "bad_user": 0, "bad_price": 0, "zero_price_raw": 0, "null_session_raw": 0,
        "null_cat_code_raw": 0, "null_brand_raw": 0, "n_after_dedup": 0,
        "duplicates_removed": 0, "unique_users": 0, "bot_users": 0, "bot_events": 0,
    }
    peak_rss_mb = 0.0
    proc = psutil.Process(os.getpid())

    for s in range(n_shards):
        raw_glob = (raw_shard_dir / f"shard={s}" / "*.parquet").as_posix()
        out_p = clean_dir / f"shard={s}" / "cleaned.parquet"
        st = clean_shard(con, raw_glob, out_p, cfg)
        for k in totals:
            totals[k] += st[k]
        rss_mb = proc.memory_info().rss / (1024**2)
        peak_rss_mb = max(peak_rss_mb, rss_mb)
        print(
            f"  Cleaned shard {s:2d}/{n_shards}: {st['n_raw']:,} -> {st['n_after_dedup']:,} "
            f"(dups={st['duplicates_removed']:,}, bots={st['bot_users']:,}) | RSS={rss_mb:.1f} MB",
            flush=True,
        )

    con.close()
    if not keep_raw_shards and raw_shard_dir.exists():
        shutil.rmtree(raw_shard_dir, ignore_errors=True)

    total_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "cleaning_seconds": total_sec,
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "shard_stats": shard_stats,
        "totals": totals,
    }
    out_json = PROJECT_ROOT / "results" / "cleaning_stats.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_cleaning()
