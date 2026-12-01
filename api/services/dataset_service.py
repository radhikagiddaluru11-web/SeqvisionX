"""Dataset upload validation, profiling, and lightweight preprocessing service."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from api.services.model_registry import PROJECT_ROOT


UPLOAD_DIR = PROJECT_ROOT / "datasets" / "uploads"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safe limit
REQUIRED_COLUMNS = {"event_time", "event_type", "product_id", "price", "user_id"}


def sanitize_filename(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
    return clean or "uploaded.csv"


def process_uploaded_csv(filename: str, content: bytes) -> dict[str, Any]:
    if len(content) == 0:
        raise ValueError("Uploaded CSV file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024*1024)} MB.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".csv"):
        raise ValueError("Only .csv files are accepted.")

    save_path = UPLOAD_DIR / f"{dataset_id}_{safe_name}"
    save_path.write_bytes(content)

    try:
        df = pd.read_csv(save_path)
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        raise ValueError(f"Invalid CSV syntax: {exc}") from exc

    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        save_path.unlink(missing_ok=True)
        raise ValueError(f"Missing required columns: {missing_cols}. Required: {sorted(REQUIRED_COLUMNS)}")

    if len(df) == 0:
        save_path.unlink(missing_ok=True)
        raise ValueError("CSV contains headers only and 0 records.")

    # Compute exact dataset summary
    df["event_type_norm"] = df["event_type"].astype(str).str.lower().str.strip()
    ts_parsed = pd.to_datetime(df["event_time"].astype(str).str.replace(" UTC", "", regex=False), errors="coerce")
    n_bad_ts = int(ts_parsed.isna().sum())
    n_dups = int(df.duplicated().sum())
    miss_report = {col: int(df[col].isna().sum()) for col in df.columns if col != "event_type_norm"}
    evt_dist = df["event_type_norm"].value_counts().to_dict()

    sess_col = "user_session" if "user_session" in df.columns else None
    n_sessions = int(df[sess_col].nunique()) if sess_col else 0

    meta = {
        "dataset_id": dataset_id,
        "filename": safe_name,
        "file_size_bytes": len(content),
        "total_records": int(len(df)),
        "unique_users": int(df["user_id"].nunique()),
        "unique_sessions": n_sessions,
        "unique_products": int(df["product_id"].nunique()),
        "event_distribution": {str(k): int(v) for k, v in evt_dist.items()},
        "missing_values": miss_report,
        "duplicate_rows": n_dups,
        "unparseable_timestamps": n_bad_ts,
        "min_timestamp": str(ts_parsed.min()) if ts_parsed.notna().any() else None,
        "max_timestamp": str(ts_parsed.max()) if ts_parsed.notna().any() else None,
        "mean_price": round(float(pd.to_numeric(df["price"], errors="coerce").mean()), 4),
        "data_mode": "user_uploaded_dataset",
    }
    (UPLOAD_DIR / f"{dataset_id}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def preprocess_uploaded_dataset(dataset_id: str | None, timeout_sec: int = 1800) -> dict[str, Any]:
    if not dataset_id:
        # Return verified REES46 preprocessing & sequence summary
        dq = json.loads((PROJECT_ROOT / "results" / "data_quality_report.json").read_text(encoding="utf-8"))
        sq = json.loads((PROJECT_ROOT / "results" / "sequence_statistics.json").read_text(encoding="utf-8"))
        return {
            "status": "completed",
            "data_mode": "rees46_verified_pipeline",
            "clean_events": dq["validation_checks"]["total_clean_events_non_bot"],
            "reconstructed_sessions": dq["validation_checks"]["clean_sessions_non_bot"],
            "duplicates_removed": dq["cleaning_summary"]["totals"]["duplicates_removed"],
            "sample_sequences": sq["sample_inspection_sequences"][:5],
        }

    meta_p = UPLOAD_DIR / f"{dataset_id}_meta.json"
    if not meta_p.exists():
        raise FileNotFoundError(f"Uploaded dataset '{dataset_id}' not found.")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    csv_matches = list(UPLOAD_DIR.glob(f"{dataset_id}_*.csv"))
    if not csv_matches:
        raise FileNotFoundError(f"CSV file for '{dataset_id}' not found.")

    df = pd.read_csv(csv_matches[0])
    n_before = len(df)
    df = df.drop_duplicates().copy()
    df["event_type"] = df["event_type"].astype(str).str.lower().str.strip()
    df["ts"] = pd.to_datetime(df["event_time"].astype(str).str.replace(" UTC", "", regex=False), errors="coerce")
    df = df.dropna(subset=["ts", "user_id", "product_id", "price"])
    df = df[df["event_type"].isin(["view", "cart", "purchase"])].sort_values(["user_id", "ts"]).reset_index(drop=True)

    # 30-min inactivity session reconstruction
    dt = df.groupby("user_id")["ts"].diff().dt.total_seconds().fillna(0.0)
    new_sess = (dt > timeout_sec) | (df.groupby("user_id").cumcount() == 0)
    sess_num = new_sess.groupby(df["user_id"]).cumsum()
    df["reconstructed_session_id"] = df["user_id"].astype(str) + "_" + sess_num.astype(str)

    # Extract top sample journeys for immediate UI visualization
    sample_journeys = []
    for sid, grp in df.groupby("reconstructed_session_id"):
        if len(grp) >= 2:
            ev_list = []
            prev_t = None
            for r in grp.itertuples(index=False):
                gap = 0.0 if prev_t is None else float((r.ts - prev_t).total_seconds())
                prev_t = r.ts
                ev_list.append({
                    "event_time": r.ts.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "event_type": r.event_type,
                    "product_id": int(r.product_id),
                    "category_id": int(getattr(r, "category_id", 1)) if pd.notna(getattr(r, "category_id", 1)) else 1,
                    "category_code": str(getattr(r, "category_code", "unknown")) if pd.notna(getattr(r, "category_code", None)) else "unknown",
                    "brand": str(getattr(r, "brand", "unknown")) if pd.notna(getattr(r, "brand", None)) else "unknown",
                    "price": float(r.price),
                    "inter_event_sec": gap,
                })
            sample_journeys.append({
                "session_id": str(sid),
                "n_events": len(ev_list),
                "has_purchase": any(x["event_type"] == "purchase" for x in ev_list),
                "events": ev_list[:50],
            })
        if len(sample_journeys) >= 8:
            break

    return {
        "status": "completed",
        "dataset_id": dataset_id,
        "data_mode": "user_uploaded_dataset",
        "rows_before": n_before,
        "rows_after_cleaning": int(len(df)),
        "duplicates_removed": n_before - int(len(df)),
        "reconstructed_sessions": int(df["reconstructed_session_id"].nunique()),
        "inactivity_timeout_seconds": timeout_sec,
        "sample_sequences": sample_journeys,
    }


def get_primary_dataset_summary() -> dict[str, Any]:
    prof = json.loads((PROJECT_ROOT / "results" / "stage1_dataset_profile.json").read_text(encoding="utf-8"))
    dq = json.loads((PROJECT_ROOT / "results" / "data_quality_report.json").read_text(encoding="utf-8"))
    sq = json.loads((PROJECT_ROOT / "results" / "sequence_statistics.json").read_text(encoding="utf-8"))
    return {
        "data_mode": "experimental_rees46_dataset",
        "dataset_name": prof["primary_dataset"]["name"],
        "raw_profile": {
            "total_records": prof["primary_dataset"]["combined"]["counts"]["total_records"],
            "num_customers": prof["primary_dataset"]["combined"]["counts"]["num_customers"],
            "num_sessions_raw": prof["primary_dataset"]["combined"]["counts"]["num_sessions"],
            "num_products": prof["primary_dataset"]["combined"]["counts"]["num_products"],
            "num_categories": prof["primary_dataset"]["combined"]["counts"]["num_categories"],
            "num_brands": prof["primary_dataset"]["combined"]["counts"]["num_brands"],
            "event_distribution": prof["primary_dataset"]["combined"]["event_distribution"],
            "missing_values": prof["primary_dataset"]["combined"]["missing_values"],
            "exact_duplicates": prof["primary_dataset"]["combined"]["duplicates"]["exact_duplicate_rows"],
            "session_positive_rate_pct": prof["primary_dataset"]["combined"]["class_imbalance"]["session_positive_rate_pct"],
            "daily_summary": prof["primary_dataset"]["combined"]["timestamp_distribution"]["daily_summary"],
        },
        "cleaned_and_sessionized": {
            "clean_events_non_bot": dq["validation_checks"]["total_clean_events_non_bot"],
            "clean_users_non_bot": dq["validation_checks"]["clean_users_non_bot"],
            "reconstructed_sessions": dq["validation_checks"]["clean_sessions_non_bot"],
            "uuids_split_by_30m_gap": dq["session_reconstruction_summary"]["raw_uuid_diagnostics"]["uuids_split_by_30m_inactivity"],
            "bot_users_filtered": dq["cleaning_summary"]["totals"]["bot_users"],
            "zero_price_events_flagged": dq["cleaning_summary"]["totals"]["zero_price_raw"],
            "all_validation_checks_passed": dq["all_validation_checks_passed"],
            "splits": dq["split_summary"],
        },
        "sequence_benchmark": {
            "sampled_sessions": sq["build_stats"]["sampled_sessions"]["split_stats"],
            "total_prefixes": sq["prefix_stats"]["total_prefixes"],
            "vocab_sizes": sq["build_stats"]["vocabularies"]["vocab_sizes"],
        },
    }
