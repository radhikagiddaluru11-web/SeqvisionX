"""Phase 13 Step 5: Explicit Audit & Honest Feature Mapping from Retailrocket to REES46 125-Feature V3 Schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.explainability.phase10.phase10_explainer import load_v3_feature_schema


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


# Exact feature classification groups grounded in schema_v3 + Retailrocket properties
_UNAVAILABLE_BRAND_COLS = {
    "n_unique_brands",
    "missing_brand_ratio",
    "brand_switch_rate",
    "brand_hhi",
    "last_brand_id",
    "last_brand_is_unknown",
    "prior_brand_last",
    "last_brand_match_dom",
    "same_brand_v_to_v",
}

_UNVERIFIED_PRICE_COLS = {
    "mean_nonzero_price",
    "min_nonzero_price",
    "max_nonzero_price",
    "std_nonzero_price",
    "zero_price_count",
    "zero_price_ratio",
    "last_price",
    "last_price_vs_mean_ratio",
    "price_trend_late_minus_early",
    "price_focus_shift_std",
    "cart_mean_price",
    "price_cv",
    "last_price_zscore_in_prefix",
    "cart_vs_last_price_ratio",
    "price_step_abs_mean",
    "log_last_price",
}

_REES46_ID_AND_PRIOR_COLS = {
    "last_cat_l1_id",
    "last_cat_l2_id",
    "dom_cat_l1_id",
    "prior_cat_l1_last",
    "prior_cat_l1_dom",
    "prior_cat_l2_last",
    "prior_event_combo_last",
}

_APPROX_CATEGORY_STRUCTURAL_COLS = {
    "n_unique_categories",
    "category_diversity",
    "category_entropy",
    "missing_cat_ratio",
    "cat1_switch_count",
    "cat1_switch_rate",
    "cat2_switch_rate",
    "cat1_hhi",
    "last_cat_is_unknown",
    "last_cat_match_dom",
    "u_prior_cat_match_cnt",
}


def build_feature_mapping(v3_cols: list[str] | None = None, out_dir: Path | str | None = CROSS_OUT_DIR) -> dict[str, Any]:
    """Classify all 125 v3 features into DIRECTLY_MAPPED, APPROXIMATED_STRUCTURAL, or UNAVAILABLE."""
    cols = list(v3_cols) if v3_cols is not None else load_v3_feature_schema()
    if len(cols) != 125:
        raise ValueError(f"Expected 125 v3 features, got {len(cols)}.")

    directly_mapped: list[dict[str, str]] = []
    approximated: list[dict[str, str]] = []
    unavailable: list[dict[str, str]] = []

    for c in cols:
        if c in _UNAVAILABLE_BRAND_COLS:
            unavailable.append({
                "feature": c,
                "status": "UNAVAILABLE",
                "reason": "Retailrocket contains no brand column.",
            })
        elif c in _UNVERIFIED_PRICE_COLS:
            unavailable.append({
                "feature": c,
                "status": "UNAVAILABLE",
                "reason": "Retailrocket property 790 ('n...') uses undisclosed anonymized scaling/currency incompatible with REES46 USD.",
            })
        elif c in _REES46_ID_AND_PRIOR_COLS:
            unavailable.append({
                "feature": c,
                "status": "INCOMPATIBLE_ID_OR_PRIOR",
                "reason": "REES46 integer taxonomy IDs / REES46 target priors cannot transfer zero-shot to Retailrocket category IDs.",
            })
        elif c in _APPROX_CATEGORY_STRUCTURAL_COLS:
            approximated.append({
                "feature": c,
                "status": "APPROXIMATED_DOMAIN_LOCAL",
                "mapping": "Computed from Retailrocket category_tree.csv + property 'categoryid' (valid for within-Retailrocket modeling, not REES46 taxonomy ID transfer).",
            })
        else:
            directly_mapped.append({
                "feature": c,
                "status": "DIRECTLY_MAPPED",
                "mapping": "Equivalent semantics from view/addtocart/transaction events, visitorid, itemid, and UTC millisecond timestamps.",
            })

    report = {
        "source_schema_count": len(cols),
        "counts": {
            "directly_mapped": len(directly_mapped),
            "approximated_domain_local": len(approximated),
            "unavailable_or_incompatible": len(unavailable),
        },
        "common_behavioural_cols": [d["feature"] for d in directly_mapped],
        "retailrocket_local_extra_cols": [d["feature"] for d in approximated],
        "retailrocket_native_feature_cols": [c for c in cols if c in {d["feature"] for d in directly_mapped} or c in {d["feature"] for d in approximated} or c in {"prior_cat_l1_last", "prior_cat_l1_dom", "prior_cat_l2_last", "prior_event_combo_last", "last_cat_l1_id", "last_cat_l2_id", "dom_cat_l1_id"}],
        "directly_mapped": directly_mapped,
        "approximated": approximated,
        "unavailable": unavailable,
        "direct_125_v3_inference_allowed": False,
        "rejection_reason": (
            f"Only {len(directly_mapped)}/125 features map identically and {len(unavailable)}/125 are unavailable or semantically incompatible; "
            "refusing fabricated imputation for missing brand/price/REES46 priors."
        ),
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "feature_mapping_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def validate_mapped_features(df_cols: list[str], required_cols: list[str]) -> None:
    """Reject DataFrames missing mapped features or containing completion_ratio leakage."""
    if "completion_ratio" in df_cols:
        raise ValueError("Forbidden target-leakage column 'completion_ratio' present in feature columns.")
    missing = [c for c in required_cols if c not in df_cols]
    if missing:
        raise ValueError(f"Missing {len(missing)} required mapped features: {missing[:5]}")
