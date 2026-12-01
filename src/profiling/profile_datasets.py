"""Stage 1: Out-of-core dataset profiling for SeqVisionX using DuckDB.

Ingests large CSV files in a single streaming pass into a disk-backed DuckDB
table (with bounded RAM) and computes exact per-file and combined profiling
statistics without loading the dataset into memory.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "datasets.json"
RESULTS_DIR = PROJECT_ROOT / "results"


def _connect_duckdb(cfg: dict[str, Any], db_path: Path) -> duckdb.DuckDBPyConnection:
    """Create a memory-bounded, disk-backed DuckDB connection."""
    duck_cfg = cfg["duckdb_settings"]
    temp_dir = Path(duck_cfg["temp_directory"])
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=str(db_path))
    con.execute(f"SET memory_limit='{duck_cfg['memory_limit']}';")
    con.execute(f"SET threads={int(duck_cfg['threads'])};")
    con.execute(f"SET temp_directory='{temp_dir.as_posix()}';")
    con.execute("SET preserve_insertion_order=false;")
    return con


def _ingest_rees46_once(
    con: duckdb.DuckDBPyConnection, oct_path: str, nov_path: str
) -> float:
    """Ingest 2019-Oct and 2019-Nov in a single streaming pass into a DuckDB table."""
    t0 = time.perf_counter()
    cols = (
        "{'event_time':'VARCHAR','event_type':'VARCHAR','product_id':'BIGINT',"
        "'category_id':'BIGINT','category_code':'VARCHAR','brand':'VARCHAR',"
        "'price':'DOUBLE','user_id':'BIGINT','user_session':'VARCHAR'}"
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE rees46_events AS
        SELECT
            '2019-10' AS source_month,
            event_time,
            TRY_STRPTIME(replace(event_time, ' UTC', ''), '%Y-%m-%d %H:%M:%S') AS ts,
            event_type,
            product_id,
            category_id,
            category_code,
            brand,
            price,
            user_id,
            user_session
        FROM read_csv('{Path(oct_path).as_posix()}', header=true, delim=',', quote='"', columns={cols})
        UNION ALL
        SELECT
            '2019-11' AS source_month,
            event_time,
            TRY_STRPTIME(replace(event_time, ' UTC', ''), '%Y-%m-%d %H:%M:%S') AS ts,
            event_type,
            product_id,
            category_id,
            category_code,
            brand,
            price,
            user_id,
            user_session
        FROM read_csv('{Path(nov_path).as_posix()}', header=true, delim=',', quote='"', columns={cols});
        """
    )
    return round(time.perf_counter() - t0, 2)


def profile_subset(
    con: duckdb.DuckDBPyConnection,
    label: str,
    file_paths: list[str],
    where_clause: str,
) -> dict[str, Any]:
    """Compute exact profiling metrics over a filtered view of rees46_events."""
    t0 = time.perf_counter()
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW raw_events AS SELECT * FROM rees46_events WHERE {where_clause};"
    )

    file_info = [
        {
            "path": p,
            "size_bytes": Path(p).stat().st_size,
            "size_gb": round(Path(p).stat().st_size / (1024**3), 4),
        }
        for p in file_paths
    ]

    schema_rows = con.execute(
        "DESCRIBE SELECT event_time, event_type, product_id, category_id, category_code, brand, price, user_id, user_session FROM raw_events;"
    ).fetchall()
    schema = [{"column": r[0], "dtype": r[1]} for r in schema_rows]

    print(f"  [{label}] Computing counts & missingness...", flush=True)
    counts_row = con.execute(
        """
        SELECT
            COUNT(*) AS total_records,
            COUNT(DISTINCT user_id) AS num_customers,
            COUNT(DISTINCT user_session) AS num_sessions,
            COUNT(DISTINCT product_id) AS num_products,
            COUNT(DISTINCT category_id) AS num_categories,
            COUNT(DISTINCT category_code) AS num_category_codes,
            COUNT(DISTINCT brand) AS num_brands,
            COUNT(*) - COUNT(event_time) AS missing_event_time,
            COUNT(*) - COUNT(event_type) AS missing_event_type,
            COUNT(*) - COUNT(product_id) AS missing_product_id,
            COUNT(*) - COUNT(category_id) AS missing_category_id,
            COUNT(*) - COUNT(category_code) AS missing_category_code,
            COUNT(*) - COUNT(brand) AS missing_brand,
            COUNT(*) - COUNT(price) AS missing_price,
            COUNT(*) - COUNT(user_id) AS missing_user_id,
            COUNT(*) - COUNT(user_session) AS missing_user_session,
            SUM(CASE WHEN price <= 0 THEN 1 ELSE 0 END) AS non_positive_price,
            SUM(CASE WHEN price < 0 THEN 1 ELSE 0 END) AS negative_price,
            MIN(price) AS min_price,
            MAX(price) AS max_price,
            AVG(price) AS mean_price,
            MEDIAN(price) AS median_price
        FROM raw_events;
        """
    ).fetchone()

    keys = [
        "total_records", "num_customers", "num_sessions", "num_products",
        "num_categories", "num_category_codes", "num_brands",
        "missing_event_time", "missing_event_type", "missing_product_id",
        "missing_category_id", "missing_category_code", "missing_brand",
        "missing_price", "missing_user_id", "missing_user_session",
        "non_positive_price", "negative_price",
        "min_price", "max_price", "mean_price", "median_price",
    ]
    summary = dict(zip(keys, counts_row))
    total = summary["total_records"]
    missing_values = {
        col.replace("missing_", ""): {
            "count": int(summary[col]),
            "pct": round(100.0 * summary[col] / total, 4) if total else 0.0,
        }
        for col in keys
        if col.startswith("missing_")
    }

    print(f"  [{label}] Computing event & timestamp distributions...", flush=True)
    event_rows = con.execute(
        """
        SELECT event_type, COUNT(*) AS cnt
        FROM raw_events
        GROUP BY event_type
        ORDER BY cnt DESC;
        """
    ).fetchall()
    event_distribution = [
        {
            "event_type": r[0],
            "count": int(r[1]),
            "pct": round(100.0 * r[1] / total, 4) if total else 0.0,
        }
        for r in event_rows
    ]

    ts_bounds = con.execute(
        """
        SELECT
            MIN(ts)::VARCHAR AS min_ts,
            MAX(ts)::VARCHAR AS max_ts,
            COUNT(*) - COUNT(ts) AS unparseable_ts
        FROM raw_events;
        """
    ).fetchone()

    daily_rows = con.execute(
        """
        SELECT
            CAST(ts AS DATE)::VARCHAR AS day,
            COUNT(*) AS total_events,
            SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
            SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
            SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases
        FROM raw_events
        GROUP BY CAST(ts AS DATE)
        ORDER BY day;
        """
    ).fetchall()
    daily_distribution = [
        {
            "date": r[0],
            "total_events": int(r[1]),
            "views": int(r[2]),
            "carts": int(r[3]),
            "purchases": int(r[4]),
        }
        for r in daily_rows
    ]

    print(f"  [{label}] Computing exact duplicate rows...", flush=True)
    dup_row = con.execute(
        """
        SELECT
            COALESCE(SUM(cnt - 1), 0) AS exact_duplicate_rows,
            COUNT(*) AS duplicate_distinct_groups
        FROM (
            SELECT COUNT(*) AS cnt
            FROM raw_events
            GROUP BY
                event_time, event_type, product_id, category_id,
                category_code, brand, price, user_id, user_session
            HAVING COUNT(*) > 1
        );
        """
    ).fetchone()

    print(f"  [{label}] Computing session & customer distributions...", flush=True)
    sess_stats = con.execute(
        """
        WITH sess AS (
            SELECT
                user_session,
                COUNT(*) AS seq_len,
                SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS num_purchases,
                SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS num_carts,
                SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS num_views,
                EPOCH(MAX(ts)) - EPOCH(MIN(ts)) AS duration_sec
            FROM raw_events
            WHERE user_session IS NOT NULL
            GROUP BY user_session
        )
        SELECT
            COUNT(*) AS total_non_null_sessions,
            SUM(CASE WHEN num_purchases > 0 THEN 1 ELSE 0 END) AS purchase_sessions,
            SUM(CASE WHEN num_purchases = 0 THEN 1 ELSE 0 END) AS non_purchase_sessions,
            SUM(CASE WHEN num_carts > 0 THEN 1 ELSE 0 END) AS cart_sessions,
            SUM(CASE WHEN seq_len = 1 THEN 1 ELSE 0 END) AS len_1_sessions,
            SUM(CASE WHEN seq_len >= 2 THEN 1 ELSE 0 END) AS len_ge_2_sessions,
            SUM(CASE WHEN seq_len >= 5 THEN 1 ELSE 0 END) AS len_ge_5_sessions,
            SUM(CASE WHEN seq_len >= 5 AND num_purchases > 0 THEN 1 ELSE 0 END) AS len_ge_5_purchase_sessions,
            MIN(seq_len) AS min_len,
            QUANTILE_CONT(seq_len, 0.10) AS p10_len,
            QUANTILE_CONT(seq_len, 0.25) AS p25_len,
            QUANTILE_CONT(seq_len, 0.50) AS p50_len,
            AVG(seq_len) AS mean_len,
            QUANTILE_CONT(seq_len, 0.75) AS p75_len,
            QUANTILE_CONT(seq_len, 0.90) AS p90_len,
            QUANTILE_CONT(seq_len, 0.95) AS p95_len,
            QUANTILE_CONT(seq_len, 0.99) AS p99_len,
            MAX(seq_len) AS max_len,
            AVG(duration_sec) AS mean_duration_sec,
            QUANTILE_CONT(duration_sec, 0.50) AS median_duration_sec,
            QUANTILE_CONT(duration_sec, 0.90) AS p90_duration_sec,
            MAX(duration_sec) AS max_duration_sec
        FROM sess;
        """
    ).fetchone()

    sess_keys = [
        "total_non_null_sessions", "purchase_sessions", "non_purchase_sessions",
        "cart_sessions", "len_1_sessions", "len_ge_2_sessions", "len_ge_5_sessions",
        "len_ge_5_purchase_sessions",
        "min_len", "p10_len", "p25_len", "p50_len", "mean_len",
        "p75_len", "p90_len", "p95_len", "p99_len", "max_len",
        "mean_duration_sec", "median_duration_sec", "p90_duration_sec", "max_duration_sec",
    ]
    sess_summary = dict(zip(sess_keys, sess_stats))

    cust_stats = con.execute(
        """
        WITH cust AS (
            SELECT
                user_id,
                COUNT(*) AS total_events,
                COUNT(DISTINCT user_session) AS num_sessions,
                SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS num_purchases
            FROM raw_events
            WHERE user_id IS NOT NULL
            GROUP BY user_id
        )
        SELECT
            COUNT(*) AS total_customers,
            SUM(CASE WHEN num_purchases > 0 THEN 1 ELSE 0 END) AS purchasing_customers,
            SUM(CASE WHEN num_sessions >= 2 THEN 1 ELSE 0 END) AS multi_session_customers,
            AVG(num_sessions) AS mean_sessions_per_customer,
            QUANTILE_CONT(num_sessions, 0.50) AS median_sessions_per_customer,
            QUANTILE_CONT(num_sessions, 0.90) AS p90_sessions_per_customer,
            MAX(num_sessions) AS max_sessions_per_customer,
            AVG(total_events) AS mean_events_per_customer,
            QUANTILE_CONT(total_events, 0.50) AS median_events_per_customer
        FROM cust;
        """
    ).fetchone()

    cust_keys = [
        "total_customers", "purchasing_customers", "multi_session_customers",
        "mean_sessions_per_customer", "median_sessions_per_customer",
        "p90_sessions_per_customer", "max_sessions_per_customer",
        "mean_events_per_customer", "median_events_per_customer",
    ]
    cust_summary = dict(zip(cust_keys, cust_stats))

    n_sess = sess_summary["total_non_null_sessions"] or 1
    n_pos_sess = sess_summary["purchase_sessions"] or 0
    n_neg_sess = sess_summary["non_purchase_sessions"] or 0
    n_cust = cust_summary["total_customers"] or 1
    n_pos_cust = cust_summary["purchasing_customers"] or 0

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "label": label,
        "elapsed_seconds": elapsed,
        "files": file_info,
        "schema": schema,
        "counts": {
            "total_records": int(summary["total_records"]),
            "num_customers": int(summary["num_customers"]),
            "num_sessions": int(summary["num_sessions"]),
            "num_products": int(summary["num_products"]),
            "num_categories": int(summary["num_categories"]),
            "num_category_codes": int(summary["num_category_codes"]),
            "num_brands": int(summary["num_brands"]),
        },
        "price_stats": {
            "non_positive_price_count": int(summary["non_positive_price"] or 0),
            "negative_price_count": int(summary["negative_price"] or 0),
            "min": float(summary["min_price"]) if summary["min_price"] is not None else None,
            "max": float(summary["max_price"]) if summary["max_price"] is not None else None,
            "mean": round(float(summary["mean_price"]), 4) if summary["mean_price"] is not None else None,
            "median": round(float(summary["median_price"]), 4) if summary["median_price"] is not None else None,
        },
        "missing_values": missing_values,
        "duplicates": {
            "exact_duplicate_rows": int(dup_row[0]),
            "exact_duplicate_pct": round(100.0 * dup_row[0] / total, 4) if total else 0.0,
            "duplicate_distinct_groups": int(dup_row[1]),
        },
        "event_distribution": event_distribution,
        "timestamp_distribution": {
            "min_timestamp": ts_bounds[0],
            "max_timestamp": ts_bounds[1],
            "unparseable_count": int(ts_bounds[2]),
            "num_days": len(daily_distribution),
            "daily_summary": daily_distribution,
        },
        "session_statistics": {
            k: (round(float(v), 4) if isinstance(v, float) else int(v) if v is not None else None)
            for k, v in sess_summary.items()
        },
        "customer_statistics": {
            k: (round(float(v), 4) if isinstance(v, float) else int(v) if v is not None else None)
            for k, v in cust_summary.items()
        },
        "class_imbalance": {
            "session_positive_rate_pct": round(100.0 * n_pos_sess / n_sess, 4),
            "session_imbalance_ratio_neg_to_pos": round(n_neg_sess / n_pos_sess, 2) if n_pos_sess else None,
            "session_len_ge_5_positive_rate_pct": round(
                100.0 * (sess_summary["len_ge_5_purchase_sessions"] or 0) / (sess_summary["len_ge_5_sessions"] or 1), 4
            ),
            "customer_positive_rate_pct": round(100.0 * n_pos_cust / n_cust, 4),
        },
    }


def check_cross_month_overlap(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Check user_id and user_session overlap between 2019-10 and 2019-11."""
    row = con.execute(
        """
        WITH oct_u AS (SELECT DISTINCT user_id FROM rees46_events WHERE source_month = '2019-10'),
             nov_u AS (SELECT DISTINCT user_id FROM rees46_events WHERE source_month = '2019-11'),
             oct_s AS (SELECT DISTINCT user_session FROM rees46_events WHERE source_month = '2019-10' AND user_session IS NOT NULL),
             nov_s AS (SELECT DISTINCT user_session FROM rees46_events WHERE source_month = '2019-11' AND user_session IS NOT NULL)
        SELECT
            (SELECT COUNT(*) FROM oct_u INNER JOIN nov_u USING (user_id)) AS shared_users,
            (SELECT COUNT(*) FROM oct_s INNER JOIN nov_s USING (user_session)) AS shared_sessions;
        """
    ).fetchone()
    return {"shared_users_oct_nov": int(row[0]), "shared_sessions_oct_nov": int(row[1])}


def inspect_secondary_and_other(cfg: dict[str, Any]) -> dict[str, Any]:
    """Inspect secondary dataset availability and any other candidate files."""
    sec = cfg["secondary_dataset"]
    sec_dir = Path(sec["expected_local_dir"])
    sec_files = list(sec_dir.rglob("*")) if sec_dir.exists() else []

    other_info = []
    for cand in cfg.get("other_local_candidates_checked", []):
        p = Path(cand)
        if p.exists() and p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                names = z.namelist()
                sample_lines = []
                if names:
                    with z.open(names[0]) as f:
                        for _ in range(6):
                            sample_lines.append(f.readline().decode("utf-8", "replace").rstrip("\r\n"))
                other_info.append({
                    "path": str(p),
                    "entries": [{"name": i.filename, "size_bytes": i.file_size} for i in z.infolist()],
                    "sample_lines": sample_lines,
                })

    return {
        "secondary_dataset": {
            "name": sec["name"],
            "expected_local_dir": str(sec_dir),
            "present_locally": len(sec_files) > 0,
            "files_found": [str(f) for f in sec_files],
        },
        "other_candidates": other_info,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    temp_dir = Path(cfg["duckdb_settings"]["temp_directory"])
    temp_dir.mkdir(parents=True, exist_ok=True)
    db_path = temp_dir / "stage1_profile.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = _connect_duckdb(cfg, db_path)
    oct_path, nov_path = cfg["primary_dataset"]["files"]

    print("Ingesting REES46 CSVs once into disk-backed DuckDB...", flush=True)
    ingest_sec = _ingest_rees46_once(con, oct_path, nov_path)
    print(f"Ingestion complete in {ingest_sec}s.", flush=True)

    print("Profiling 2019-Oct...", flush=True)
    oct_profile = profile_subset(con, "REES46_2019_Oct", [oct_path], "source_month = '2019-10'")

    print("Profiling 2019-Nov...", flush=True)
    nov_profile = profile_subset(con, "REES46_2019_Nov", [nov_path], "source_month = '2019-11'")

    print("Profiling combined REES46 (Oct + Nov)...", flush=True)
    combined_profile = profile_subset(con, "REES46_Combined_Oct_Nov", [oct_path, nov_path], "1 = 1")

    print("Checking cross-month overlap...", flush=True)
    overlap = check_cross_month_overlap(con, )
    print(f"Cross-month overlap: {overlap}", flush=True)

    sec_info = inspect_secondary_and_other(cfg)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ingest_seconds": ingest_sec,
        "primary_dataset": {
            "name": cfg["primary_dataset"]["name"],
            "october": oct_profile,
            "november": nov_profile,
            "combined": combined_profile,
            "cross_month_overlap": overlap,
        },
        "secondary_and_other": sec_info,
    }

    out_json = RESULTS_DIR / "stage1_dataset_profile.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved JSON report to {out_json}", flush=True)

    con.close()
    # Clean up temporary DuckDB database to avoid leaving ~10GB temp file on disk
    shutil.rmtree(temp_dir, ignore_errors=True)
    print("Cleaned up temporary DuckDB directory.", flush=True)


if __name__ == "__main__":
    main()
