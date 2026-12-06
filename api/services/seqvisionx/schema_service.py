"""Phase 16 Semantic Feature-Schema Detection Service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from api.services.seqvisionx.dataset_service import load_dataset_meta, update_dataset_meta
from api.services.seqvisionx.model_registry import phase16_registry
from src.models.domain_invariant.catalogue_adapter import (
    CATALOGUE_BRAND_COLS,
    CATALOGUE_CATEGORY_COLS,
    CATALOGUE_PRICE_COLS,
)
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS, CANONICAL_BEHAVIOUR_NO_CLOCK_78_COLS


RATIO_0_1_COLS = ("cart_share", "zero_price_ratio", "missing_cat_ratio", "missing_brand_ratio", "late_prod_revisit_ratio", "tail3_cart_ratio")
NON_NEG_COUNT_OR_DUR_COLS = ("n_events_prefix", "n_views", "n_carts", "prefix_duration_sec", "mean_inter_event_sec", "last_price", "mean_nonzero_price")
VALID_EVENT_VERBS = {"view", "cart", "purchase", "addtocart", "transaction", "remove_from_cart"}


def _validate_engineered_semantics(rel: str, cols: set[str]) -> list[str]:
    issues: list[str] = []
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=2;")
    try:
        sample_df = con.execute(f"SELECT * FROM {rel} LIMIT 5000").fetch_df()
        for c in RATIO_0_1_COLS:
            if c in sample_df.columns:
                vals = sample_df[c].dropna().to_numpy(dtype=np.float64, copy=False)
                if len(vals) > 0 and (np.nanmin(vals) < -1e-6 or np.nanmax(vals) > 1.0 + 1e-6):
                    issues.append(f"Semantic range violation: '{c}' expects proportion in [0, 1], observed [{np.nanmin(vals):.4f}, {np.nanmax(vals):.4f}].")
        for c in NON_NEG_COUNT_OR_DUR_COLS:
            if c in sample_df.columns:
                vals = sample_df[c].dropna().to_numpy(dtype=np.float64, copy=False)
                if len(vals) > 0 and np.nanmin(vals) < -1e-6:
                    issues.append(f"Semantic unit violation: '{c}' must be non-negative, observed min={np.nanmin(vals):.4f}.")
        for c in ("hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos"):
            if c in sample_df.columns:
                vals = sample_df[c].dropna().to_numpy(dtype=np.float64, copy=False)
                if len(vals) > 0 and (np.nanmin(vals) < -1.01 or np.nanmax(vals) > 1.01):
                    issues.append(f"Unit violation: cyclical encoding '{c}' must lie in [-1, 1].")
        # Reject datasets containing constant/non-numeric features on numeric canonical columns
        checked_num = [c for c in CANONICAL_83_COLS if c in sample_df.columns][:20]
        for c in checked_num:
            if sample_df[c].dtype == object:
                issues.append(f"Dtype incompatibility: feature '{c}' has non-numeric/string dtype.")
                break
    except Exception as exc:
        issues.append(f"Semantic validation query failed: {exc}")
    finally:
        con.close()
    return issues


def _validate_raw_event_semantics(rel: str, cols: set[str]) -> tuple[list[str], dict[str, Any]]:
    issues: list[str] = []
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=2;")
    try:
        ev_col = "event_type" if "event_type" in cols else ("event" if "event" in cols else None)
        ts_col = next((c for c in ("event_time", "ts", "timestamp") if c in cols), None)
        if ts_col:
            unp = int(
                con.execute(
                    f"""
                    SELECT SUM(CASE WHEN TRY_CAST(REPLACE(CAST("{ts_col}" AS VARCHAR), ' UTC', '') AS TIMESTAMP) IS NULL THEN 1 ELSE 0 END)
                    FROM (SELECT "{ts_col}" FROM {rel} WHERE "{ts_col}" IS NOT NULL LIMIT 5000)
                    """
                ).fetchone()[0] or 0
            )
            if unp > 0:
                issues.append(f"Timestamp semantic failure: {unp} values in '{ts_col}' are not parseable UTC/ISO timestamps.")

        if ev_col:
            evs = {
                str(r[0]).lower().strip()
                for r in con.execute(f'SELECT DISTINCT "{ev_col}" FROM {rel} WHERE "{ev_col}" IS NOT NULL LIMIT 50').fetchall()
            }
            if not (evs & VALID_EVENT_VERBS):
                issues.append(f"Event-vocabulary semantic mismatch: observed {sorted(evs)[:5]} has no recognized e-commerce events ({sorted(VALID_EVENT_VERBS)}).")

        cat_avail = "category_code" in cols or "category_id" in cols or "categoryid" in cols
        brand_avail = "brand" in cols
        price_avail = False
        if "price" in cols:
            pr_stats = con.execute("SELECT MIN(TRY_CAST(price AS DOUBLE)), MAX(TRY_CAST(price AS DOUBLE)) FROM (SELECT price FROM " + rel + " WHERE price IS NOT NULL LIMIT 5000)").fetchone()
            if pr_stats[0] is not None:
                if float(pr_stats[0]) < 0.0:
                    issues.append(f"Price unit violation: negative prices detected (min={pr_stats[0]}).")
                else:
                    price_avail = float(pr_stats[1] or 0.0) > 0.0

        return issues, {
            "category_metadata": cat_avail,
            "brand_metadata": brand_avail,
            "price_metadata": price_avail,
            "note": "Unavailable catalogue dimensions will remain masked/zeroed cleanly during /prepare without fabrication.",
        }
    finally:
        con.close()


def detect_dataset_schema(
    dataset_id: str,
    target_merchant_domain: str | None = None,
    validate_semantic_units: bool = True,
) -> dict[str, Any]:
    """Identify compatible schemas (REES46_125, RETAILROCKET_101, CANONICAL_83, CLOCK_FREE_78, PARTIAL, UNSUPPORTED)."""
    phase16_registry.ensure_initialized()
    meta = load_dataset_meta(dataset_id)
    cols = list(meta["columns"])
    col_set = set(cols)
    src = Path(meta["source_path"])
    p_sql = src.as_posix().replace("'", "''")
    rel = f"read_parquet('{p_sql}')" if meta["file_format"] == "parquet" else f"read_csv_auto('{p_sql}', HEADER=TRUE)"

    spec_rees = phase16_registry.get_spec("stack_oof_lr").required_features
    spec_rr = phase16_registry.get_spec("rr_stack_oof_lr").required_features
    canon_83 = list(CANONICAL_83_COLS)
    no_clk_78 = list(CANONICAL_BEHAVIOUR_NO_CLOCK_78_COLS)

    # Check if this is an engineered feature table vs raw event stream
    overlap_83 = [c for c in canon_83 if c in col_set]
    has_raw_ev = ("event_type" in col_set or "event" in col_set) and ("product_id" in col_set or "itemid" in col_set) and (
        "event_time" in col_set or "ts" in col_set or "timestamp" in col_set
    )

    if len(overlap_83) >= 20:
        structure = "engineered_feature_table"
        semantic_issues = _validate_engineered_semantics(rel, col_set) if validate_semantic_units else []

        missing_rees = [c for c in spec_rees if c not in col_set]
        missing_rr = [c for c in spec_rr if c not in col_set]
        missing_83 = [c for c in canon_83 if c not in col_set]
        missing_78 = [c for c in no_clk_78 if c not in col_set]

        cat_avail = {
            "category_cols_present": sum(1 for c in CATALOGUE_CATEGORY_COLS if c in col_set),
            "brand_cols_present": sum(1 for c in CATALOGUE_BRAND_COLS if c in col_set),
            "price_cols_present": sum(1 for c in CATALOGUE_PRICE_COLS if c in col_set),
            "full_catalogue_42_complete": len(missing_83) == 0 and all(
                c in col_set for c in (*CATALOGUE_CATEGORY_COLS, *CATALOGUE_BRAND_COLS, *CATALOGUE_PRICE_COLS)
            ),
        }

        supported: list[str] = []
        if not missing_rees:
            supported.append("REES46_125")
        if not missing_rr:
            supported.append("RETAILROCKET_101")
        if not missing_83:
            supported.append("CANONICAL_83")
        if not missing_78:
            supported.append("CLOCK_FREE_78")
        if not supported and len(overlap_83) >= 20:
            supported.append("PARTIAL_BEHAVIOURAL")

        primary = supported[0] if supported else "UNSUPPORTED"
        if semantic_issues:
            verdict = "INCOMPATIBLE" if len(overlap_83) < 78 else "PARTIALLY_COMPATIBLE"
        elif primary in ("REES46_125", "RETAILROCKET_101", "CANONICAL_83"):
            verdict = "FULLY_COMPATIBLE"
        elif primary in ("CLOCK_FREE_78", "PARTIAL_BEHAVIOURAL"):
            verdict = "PARTIALLY_COMPATIBLE"
        else:
            verdict = "INCOMPATIBLE"

        rec_id, rec_why = phase16_registry.get_default_model_id(
            schema_family=primary, merchant_domain=target_merchant_domain
        )
        known_all = set(spec_rees) | set(spec_rr) | set(canon_83) | {"session_id", "user_id", "target", "completion_ratio", "prefix_len", "prefix_stage"}
        extra = [c for c in cols if c not in known_all]
        req_tx = [] if primary in ("REES46_125", "RETAILROCKET_101", "CANONICAL_83") else ["Provide missing canonical behavioural columns or upload raw event logs to run /prepare."]
        missing_map = {
            "REES46_125": missing_rees[:15],
            "RETAILROCKET_101": missing_rr[:15],
            "CANONICAL_83": missing_83[:15],
            "CLOCK_FREE_78": missing_78[:15],
        }
    elif has_raw_ev:
        structure = "raw_event_log"
        semantic_issues, cat_avail = _validate_raw_event_semantics(rel, col_set) if validate_semantic_units else ([], {})
        has_user = ("user_id" in col_set) or ("visitorid" in col_set) or ("visitor_id" in col_set)
        has_cat_brand_price = cat_avail.get("category_metadata", False) and cat_avail.get("brand_metadata", False) and cat_avail.get("price_metadata", False)

        if semantic_issues:
            supported = ["UNSUPPORTED"]
            primary = "UNSUPPORTED"
            verdict = "INCOMPATIBLE"
            rec_id, rec_why = "di_stack_oof_lr_83", "Raw event log failed semantic checks; fix timestamp/event/price issues first."
        else:
            supported = ["CANONICAL_83", "CLOCK_FREE_78"]
            if has_cat_brand_price and has_user and (target_merchant_domain or "").lower() in ("", "rees46"):
                supported.insert(0, "REES46_125")
                primary = "REES46_125" if target_merchant_domain == "rees46" else "CANONICAL_83"
            elif has_user and (target_merchant_domain or "").lower() == "retailrocket":
                supported.insert(0, "RETAILROCKET_101")
                primary = "RETAILROCKET_101"
            else:
                primary = "CANONICAL_83"

            verdict = "FULLY_COMPATIBLE" if has_user else "PARTIALLY_COMPATIBLE"
            rec_id, rec_why = phase16_registry.get_default_model_id(
                schema_family=primary, merchant_domain=target_merchant_domain
            )
            if not has_user:
                semantic_issues.append("No customer identifier column (user_id/visitorid); user prior-history features will default cleanly to zero-prior history.")

        missing_map = {"raw_event_log_missing_optional": [c for c in ("user_id", "user_session", "category_code", "brand", "price") if c not in col_set]}
        overlap_83 = list(CANONICAL_83_COLS) if not semantic_issues else []
        extra = [c for c in cols if c not in {"event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price", "user_id", "user_session"}]
        req_tx = ["Run POST /api/v1/seqvisionx/datasets/{dataset_id}/prepare to extract causal prefix slices (20/40/60/80%) and canonical features into Parquet."]
    else:
        structure = "unsupported"
        primary = "UNSUPPORTED"
        supported = ["UNSUPPORTED"]
        verdict = "INCOMPATIBLE"
        semantic_issues = ["Neither recognized raw event-log columns nor engineered SeqVisionX features (>=20 canonical columns) found."]
        cat_avail = {"category_metadata": False, "brand_metadata": False, "price_metadata": False}
        missing_map = {"required_raw_columns": ["event_time", "event_type", "product_id"], "CANONICAL_83": canon_83[:15]}
        overlap_83 = []
        extra = cols[:25]
        rec_id, rec_why = "di_stack_oof_lr_83", "Dataset unsupported; upload valid e-commerce clickstream CSV/Parquet."
        req_tx = ["Upload CSV or Parquet containing event_time, event_type, product_id (or prepared canonical_83 features)."]

    rec_spec = phase16_registry.get_spec(rec_id)
    update_dataset_meta(
        dataset_id,
        {
            "status": "schema_detected" if not meta.get("prepared") else "prepared",
            "detected_schema_family": primary,
            "recommended_model_id": rec_id,
        },
    )
    return {
        "dataset_id": dataset_id,
        "detected_structure": structure,
        "detected_schema_family": primary,
        "supported_schemas": supported,
        "compatible_features": overlap_83,
        "missing_features": missing_map,
        "extra_features": extra,
        "semantic_incompatibilities": semantic_issues,
        "catalogue_availability": cat_avail,
        "required_transformations": req_tx,
        "recommended_model_family": rec_spec.model_family,
        "recommended_model_id": rec_id,
        "recommendation_rationale": rec_why,
        "compatibility_verdict": verdict,
    }
