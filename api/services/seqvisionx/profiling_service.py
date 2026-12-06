"""Phase 16 DuckDB Out-of-Core Dataset Profiling Service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from api.services.seqvisionx.dataset_service import load_dataset_meta, update_dataset_meta


def _find_first_col(cols: set[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _rel_sql(file_path: Path, fmt: str) -> str:
    p_sql = file_path.as_posix().replace("'", "''")
    if fmt == "parquet":
        return f"read_parquet('{p_sql}')"
    return f"read_csv_auto('{p_sql}', HEADER=TRUE)"


def profile_dataset(dataset_id: str) -> dict[str, Any]:
    """Profile uploaded CSV/Parquet cleanly via DuckDB without loading into full RAM or fabricating counts."""
    meta = load_dataset_meta(dataset_id)
    src = Path(meta["source_path"])
    fmt = meta["file_format"]
    cols: list[str] = meta["columns"]
    col_set = set(cols)
    rel = _rel_sql(src, fmt)

    cust_col = _find_first_col(col_set, ("user_id", "visitorid", "visitor_id", "customer_id"))
    sess_col = _find_first_col(col_set, ("user_session", "session_id", "reconstructed_session_id"))
    prod_col = _find_first_col(col_set, ("product_id", "itemid", "item_id"))
    ev_col = _find_first_col(col_set, ("event_type", "event"))
    ts_col = _find_first_col(col_set, ("event_time", "ts", "timestamp", "ts_sec", "prediction_ts_epoch"))

    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=2;")
    warnings: list[str] = []
    try:
        row_count = int(con.execute(f"SELECT COUNT(*) FROM {rel}").fetchone()[0])
        distinct_count = int(con.execute(f"SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {rel})").fetchone()[0])
        dup_rows = max(0, row_count - distinct_count)

        # Per-column null rates via single pass
        null_exprs = [f'AVG(CASE WHEN "{c}" IS NULL THEN 1.0 ELSE 0.0 END) * 100.0' for c in cols]
        null_row = con.execute(f"SELECT {', '.join(null_exprs)} FROM {rel}").fetchone()
        missing_pcts = {cols[i]: round(float(null_row[i] or 0.0), 4) for i in range(len(cols))}

        unique_customers = (
            int(con.execute(f'SELECT COUNT(DISTINCT "{cust_col}") FROM {rel} WHERE "{cust_col}" IS NOT NULL').fetchone()[0])
            if cust_col
            else None
        )
        if cust_col is None:
            warnings.append("No customer identifier column detected; unique_customers set to null (not fabricated).")

        unique_sessions = (
            int(con.execute(f'SELECT COUNT(DISTINCT "{sess_col}") FROM {rel} WHERE "{sess_col}" IS NOT NULL').fetchone()[0])
            if sess_col
            else None
        )
        if sess_col is None:
            warnings.append("No explicit session column detected; unique_sessions and session_statistics set to null.")

        unique_products = (
            int(con.execute(f'SELECT COUNT(DISTINCT "{prod_col}") FROM {rel} WHERE "{prod_col}" IS NOT NULL').fetchone()[0])
            if prod_col
            else None
        )

        event_distribution: dict[str, int] | None = None
        purchase_avail: bool | None = None
        if ev_col:
            ev_rows = con.execute(
                f'SELECT LOWER(TRIM(CAST("{ev_col}" AS VARCHAR))) AS ev, COUNT(*) FROM {rel} '
                f'WHERE "{ev_col}" IS NOT NULL GROUP BY ev ORDER BY COUNT(*) DESC LIMIT 20'
            ).fetchall()
            event_distribution = {str(r[0]): int(r[1]) for r in ev_rows}
            purchase_avail = any(k in ("purchase", "transaction") for k in event_distribution)
            if not purchase_avail:
                warnings.append("No purchase/transaction events found in event column.")
        elif "target" in col_set:
            t_rows = con.execute(f'SELECT "target", COUNT(*) FROM {rel} GROUP BY "target"').fetchall()
            if t_rows:
                event_distribution = {f"target_{int(r[0])}": int(r[1]) for r in t_rows if r[0] is not None}
                purchase_avail = any(int(r[0]) == 1 for r in t_rows if r[0] is not None)

        ts_coverage: dict[str, str | int | None] | None = None
        if ts_col:
            try:
                ts_row = con.execute(
                    f"""
                    SELECT
                        MIN(TRY_CAST(REPLACE(CAST("{ts_col}" AS VARCHAR), ' UTC', '') AS TIMESTAMP)),
                        MAX(TRY_CAST(REPLACE(CAST("{ts_col}" AS VARCHAR), ' UTC', '') AS TIMESTAMP)),
                        SUM(CASE WHEN TRY_CAST(REPLACE(CAST("{ts_col}" AS VARCHAR), ' UTC', '') AS TIMESTAMP) IS NULL AND "{ts_col}" IS NOT NULL THEN 1 ELSE 0 END)
                    FROM {rel}
                    """
                ).fetchone()
                min_ts, max_ts, unparseable = ts_row
                ts_coverage = {
                    "timestamp_column": ts_col,
                    "min_timestamp": str(min_ts) if min_ts is not None else None,
                    "max_timestamp": str(max_ts) if max_ts is not None else None,
                    "unparseable_count": int(unparseable or 0),
                }
                if int(unparseable or 0) > 0:
                    warnings.append(f"{int(unparseable)} non-null values in '{ts_col}' failed timestamp parsing.")
            except Exception:
                ts_coverage = {"timestamp_column": ts_col, "min_timestamp": None, "max_timestamp": None, "unparseable_count": None}
        else:
            warnings.append("No timestamp column detected; timestamp_coverage set to null.")

        session_stats: dict[str, float | int | None] | None = None
        if sess_col and ev_col:
            s_row = con.execute(
                f"""
                WITH sess_cnts AS (
                    SELECT "{sess_col}" AS sid, COUNT(*) AS n_ev
                    FROM {rel}
                    WHERE "{sess_col}" IS NOT NULL
                    GROUP BY "{sess_col}"
                )
                SELECT COUNT(*), AVG(n_ev), MIN(n_ev), MAX(n_ev), MEDIAN(n_ev)
                FROM sess_cnts
                """
            ).fetchone()
            session_stats = {
                "n_sessions": int(s_row[0] or 0),
                "mean_events_per_session": round(float(s_row[1]), 4) if s_row[1] is not None else None,
                "min_events_per_session": int(s_row[2]) if s_row[2] is not None else None,
                "max_events_per_session": int(s_row[3]) if s_row[3] is not None else None,
                "median_events_per_session": round(float(s_row[4]), 4) if s_row[4] is not None else None,
            }

        if meta.get("status") == "uploaded":
            update_dataset_meta(dataset_id, {"status": "profiled"})

        return {
            "dataset_id": dataset_id,
            "row_count": row_count,
            "column_count": len(cols),
            "unique_customers": unique_customers,
            "unique_sessions": unique_sessions,
            "unique_products": unique_products,
            "event_distribution": event_distribution,
            "timestamp_coverage": ts_coverage,
            "missing_value_percentages": missing_pcts,
            "duplicate_rows": dup_rows,
            "purchase_event_available": purchase_avail,
            "session_statistics": session_stats,
            "data_quality_warnings": warnings,
        }
    finally:
        con.close()
