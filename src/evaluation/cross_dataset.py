"""Phase 9.4: Cross-dataset schema harmonisation (Synerise RecSys 2025 adapter) and
within-REES46 cross-category domain generalisation evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_classification_metrics
from src.feature_engineering.feature_validation import ALL_FEATURE_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYNERISE_DIR = PROJECT_ROOT / "datasets" / "synerise_recsys_2025"


def harmonize_synerise_tables(synerise_dir: Path) -> pd.DataFrame:
    """Canonical schema adapter mapping Synerise RecSys 2025 Parquet tables
    (product_buy, add_to_cart, page_visit, search_query, product_properties)
    into the unified SeqVisionX canonical event format.
    """
    required = ["product_buy.parquet", "add_to_cart.parquet", "page_visit.parquet"]
    missing = [f for f in required if not (synerise_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Synerise tables missing: {missing}")

    frames = []
    for fname, canonical_evt in [
        ("page_visit.parquet", "view"),
        ("add_to_cart.parquet", "cart"),
        ("product_buy.parquet", "purchase"),
    ]:
        df = pd.read_parquet(synerise_dir / fname)
        item_col = "sku" if "sku" in df.columns else ("url" if "url" in df.columns else None)
        frames.append(pd.DataFrame({
            "user_id": df["client_id"].astype("int64"),
            "ts": pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None),
            "event_type": canonical_evt,
            "product_id": df[item_col].astype("int64") if item_col else -1,
        }))

    merged = pd.concat(frames, ignore_index=True).sort_values(["user_id", "ts"]).reset_index(drop=True)
    if (synerise_dir / "product_properties.parquet").exists():
        props = pd.read_parquet(synerise_dir / "product_properties.parquet")
        keep = [c for c in ("sku", "category", "price") if c in props.columns]
        merged = merged.merge(props[keep], left_on="product_id", right_on="sku", how="left")
    return merged


def run_cross_dataset_and_domain_eval() -> dict[str, Any]:
    """Verify Synerise availability; run adapter if present, otherwise report honest gap
    and run cross-category domain shift evaluation across REES46 product categories.
    """
    synerise_files = list(SYNERISE_DIR.glob("*.parquet")) if SYNERISE_DIR.exists() else []
    synerise_status: dict[str, Any] = {
        "dataset": "Synerise RecSys Challenge 2025",
        "expected_dir": str(SYNERISE_DIR),
        "available_locally": len(synerise_files) > 0,
        "files_found": [f.name for f in synerise_files],
        "status": "NOT_RUN_MISSING_LOCAL_FILES" if not synerise_files else "READY",
    }
    if synerise_files:
        try:
            canon = harmonize_synerise_tables(SYNERISE_DIR)
            synerise_status["harmonized_rows"] = len(canon)
        except Exception as e:
            synerise_status["status"] = f"SCHEMA_ERROR: {e}"

    # Cross-category domain generalisation check within REES46 test_clean
    # Compare model consistency across dominant top-level categories (electronics vs appliances vs apparel vs unknown)
    seq_df = pd.read_parquet(
        PROJECT_ROOT / "datasets" / "processed" / "sequences" / "sampled_pre_purchase_events.parquet",
        columns=["split_name", "session_id", "category_l1"],
    )
    te_cats = (
        seq_df[seq_df["split_name"] == "test_clean"]
        .groupby("session_id")["category_l1"]
        .agg(lambda s: s.mode().iloc[0] if len(s) else "unknown")
        .reset_index()
        .rename(columns={"category_l1": "dominant_cat_l1"})
    )

    pred_dir = PROJECT_ROOT / "results" / "predictions"
    lgb_df = pd.read_parquet(pred_dir / "baselines" / "lightgbm_test_clean.parquet").merge(te_cats, on="session_id", how="left")
    easp_df = pd.read_parquet(pred_dir / "proposed" / "easp_net_test_clean.parquet").merge(te_cats, on="session_id", how="left")

    base_res = json.loads((PROJECT_ROOT / "results" / "baseline_results.json").read_text(encoding="utf-8"))
    prop_res = json.loads((PROJECT_ROOT / "results" / "proposed_results.json").read_text(encoding="utf-8"))
    lgb_th = float(base_res["models"]["lightgbm"]["val_metrics"]["threshold"])
    easp_th = float(prop_res["models"]["easp_net"]["val_metrics"]["threshold"])

    top_cats = lgb_df["dominant_cat_l1"].value_counts().head(6).index.tolist()
    domain_metrics: dict[str, Any] = {}
    for cat in top_cats:
        ml = lgb_df["dominant_cat_l1"] == cat
        me = easp_df["dominant_cat_l1"] == cat
        domain_metrics[str(cat)] = {
            "lightgbm": compute_classification_metrics(lgb_df.loc[ml, "target"].to_numpy(int), lgb_df.loc[ml, "prob"].to_numpy(float), lgb_th),
            "easp_net": compute_classification_metrics(easp_df.loc[me, "target"].to_numpy(int), easp_df.loc[me, "prob"].to_numpy(float), easp_th),
        }

    out = {
        "synerise_cross_dataset": synerise_status,
        "rees46_cross_category_domain_generalisation": domain_metrics,
    }
    (PROJECT_ROOT / "results" / "cross_dataset_evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_cross_dataset_and_domain_eval()
