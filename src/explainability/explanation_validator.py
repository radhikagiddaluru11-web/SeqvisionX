"""Step 5: Automated Validation Suite for Standalone TreeSHAP Explainability."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.local_explainer import explain_local_prediction
from src.explainability.shap_explainer import (
    DEFAULT_OPT_LGBM_CKPT,
    DEFAULT_OPT_SCHEMA_V2,
    StandaloneTreeSHAPExplainer,
    load_checkpoint_safely,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VAL_FEATURES = PROJECT_ROOT / "datasets" / "processed" / "features_v2" / "val_features_v2.parquet"


def validate_shap_pipeline(
    checkpoint_path: Path | str = DEFAULT_OPT_LGBM_CKPT,
    schema_path: Path | str = DEFAULT_OPT_SCHEMA_V2,
    val_features_path: Path | str = DEFAULT_VAL_FEATURES,
    out_dir: Path | str | None = None,
    n_samples: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all Step 5 SHAP invariants on validation data and emit validation reports."""
    res_dir = Path(out_dir) if out_dir else (PROJECT_ROOT / "results" / "explainability")
    res_dir.mkdir(parents=True, exist_ok=True)

    explainer = StandaloneTreeSHAPExplainer(checkpoint_path=checkpoint_path, schema_path=schema_path)
    fnames = explainer.feature_names
    assert "completion_ratio" not in fnames, "Leakage column completion_ratio must be absent from schema"

    df_va = pd.read_parquet(val_features_path, columns=fnames)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df_va), size=min(n_samples, len(df_va)), replace=False)
    df_sub = df_va.iloc[idx].reset_index(drop=True)

    # 1. Additivity check in log-odds margin space & probability mapping
    b1 = explainer.explain_batch(df_sub)
    margin_err = float(b1["max_margin_additivity_error"])
    prob_err = float(b1["max_prob_additivity_error"])
    assert margin_err < 1e-9, f"Margin additivity failed: {margin_err}"
    assert prob_err < 1e-9, f"Probability additivity failed: {prob_err}"

    # 2. Feature ordering invariance check (shuffled DataFrame columns)
    shuffled_cols = list(fnames)
    rng.shuffle(shuffled_cols)
    b_shuf = explainer.explain_batch(df_sub[shuffled_cols])
    order_diff = float(np.max(np.abs(b1["shap_values"] - b_shuf["shap_values"])))
    assert order_diff < 1e-12, f"Feature order alignment failed: {order_diff}"

    # 3. Determinism check across independent explainer instances
    explainer2 = StandaloneTreeSHAPExplainer(checkpoint_path=checkpoint_path, schema_path=schema_path)
    b2 = explainer2.explain_batch(df_sub.iloc[:25])
    det_diff = float(np.max(np.abs(b1["shap_values"][:25] - b2["shap_values"])))
    assert det_diff == 0.0, f"Non-deterministic SHAP detected: {det_diff}"

    # 4. Local structure completeness check on 1 row
    loc = explain_local_prediction(explainer, df_sub.iloc[[0]], decision_threshold=0.4610, top_k=5)
    assert loc["model_identifier"] == explainer.model_identifier
    assert "LightGBM-component" in loc["explanation_scope"]
    assert len(loc["feature_values"]) == len(fnames)
    assert len(loc["contribution_values"]) == len(fnames)

    # 5. Negative tests: missing feature, NaN, Inf, wrong shape, partial checkpoint refusal
    neg_checks = {}
    try:
        explainer.explain_batch(df_sub.drop(columns=[fnames[0]]).iloc[:2])
        raise AssertionError("Expected missing-feature ValueError")
    except ValueError:
        neg_checks["missing_column_rejected"] = True

    df_nan = df_sub.iloc[:2].copy()
    df_nan.iloc[0, 0] = np.nan
    try:
        explainer.explain_batch(df_nan)
        raise AssertionError("Expected NaN ValueError")
    except ValueError:
        neg_checks["nan_rejected"] = True

    arr_bad_shape = np.zeros((2, len(fnames) - 1), dtype=np.float32)
    try:
        explainer.explain_batch(arr_bad_shape)
        raise AssertionError("Expected wrong-shape ValueError")
    except ValueError:
        neg_checks["wrong_shape_rejected"] = True

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_ckpt = Path(tmpd) / "partial_model.joblib.tmp"
        tmp_ckpt.write_bytes(b"incomplete")
        try:
            load_checkpoint_safely(tmp_ckpt)
            raise AssertionError("Expected partial checkpoint rejection")
        except ValueError:
            neg_checks["partial_tmp_checkpoint_rejected"] = True

        empty_ckpt = Path(tmpd) / "empty.joblib"
        empty_ckpt.write_bytes(b"")
        try:
            load_checkpoint_safely(empty_ckpt)
            raise AssertionError("Expected zero-byte checkpoint rejection")
        except ValueError:
            neg_checks["zero_byte_checkpoint_rejected"] = True

    report = {
        "model_identifier": explainer.model_identifier,
        "validation_split_only": True,
        "n_samples_tested": int(len(df_sub)),
        "n_features_schema": len(fnames),
        "completion_ratio_excluded": "completion_ratio" not in fnames,
        "output_space": "log_odds_margin",
        "max_margin_additivity_error": margin_err,
        "max_prob_additivity_error": prob_err,
        "shuffled_column_alignment_diff": order_diff,
        "determinism_repeat_diff": det_diff,
        "negative_guard_checks": neg_checks,
        "all_checks_passed": True,
    }
    (res_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# SHAP Explanation Validation Report — `{explainer.model_identifier}`",
        "",
        f"- **Validation Data:** Strictly `val` (`n={len(df_sub)}`, **zero test data used**)",
        f"- **Schema Alignment:** `{len(fnames)}` ordered features (`completion_ratio` excluded: `{report['completion_ratio_excluded']}`)",
        f"- **SHAP Additivity (`|base + sum(SHAP) - raw_margin|`):** `{margin_err:.3e}` (< `1e-9` PASS)",
        f"- **Probability Reconstruction (`|expit(base + sum(SHAP)) - predict_proba|`):** `{prob_err:.3e}` (< `1e-9` PASS)",
        f"- **Shuffled Column Alignment Max Diff:** `{order_diff:.3e}` (PASS)",
        f"- **Repeat Run Determinism Max Diff:** `{det_diff:.3e}` (PASS)",
        f"- **Invalid/Partial Guards Verified:** {', '.join(f'`{k}`' for k in neg_checks)}",
        "",
        "**Status:** ALL VALIDATION CHECKS PASSED",
    ]
    (res_dir / "validation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = validate_shap_pipeline()
    print(
        f"SHAP Validation PASSED | margin_err={rep['max_margin_additivity_error']:.3e} | "
        f"prob_err={rep['max_prob_additivity_error']:.3e} | det_diff={rep['determinism_repeat_diff']:.1e}",
        flush=True,
    )
