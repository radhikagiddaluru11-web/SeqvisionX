"""Standalone Local SHAP Explainer for Individual Session Prefixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.explainability.shap_explainer import (
    COMPONENT_SCOPE_LABEL,
    DEFAULT_OPT_LGBM_CKPT,
    DEFAULT_OPT_SCHEMA_V2,
    EXPLANATION_LIMITATION_NOTE,
    StandaloneTreeSHAPExplainer,
    classify_purchase_tier,
)


def explain_local_prediction(
    explainer: StandaloneTreeSHAPExplainer,
    x_input: pd.DataFrame | pd.Series | np.ndarray,
    decision_threshold: float = 0.50,
    top_k: int = 5,
    waterfall_path: Path | str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Generate structured local TreeSHAP explanation + optional waterfall plot for 1 sample."""
    if isinstance(x_input, pd.Series):
        df_in: pd.DataFrame | np.ndarray = x_input.to_frame().T
    else:
        df_in = x_input

    batch = explainer.explain_batch(df_in)
    if batch["X"].shape[0] != 1:
        raise ValueError(f"explain_local_prediction expects a single row, got {batch['X'].shape[0]}.")

    x_row = batch["X"][0]
    shap_row = batch["shap_values"][0]
    prob = float(batch["predicted_probabilities"][0])
    margin = float(batch["raw_margins"][0])
    base_val = float(batch["base_value"])
    base_prob = float(batch["base_probability"])
    recon_margin = float(batch["reconstructed_margins"][0])
    fnames = batch["feature_names"]

    items = [
        {
            "feature": fnames[i],
            "feature_value": round(float(x_row[i]), 6),
            "contribution_value": round(float(shap_row[i]), 6),
        }
        for i in range(len(fnames))
    ]
    top_pos = sorted([d for d in items if d["contribution_value"] > 0.0], key=lambda d: d["contribution_value"], reverse=True)[:top_k]
    top_neg = sorted([d for d in items if d["contribution_value"] < 0.0], key=lambda d: d["contribution_value"])[:top_k]

    cat, conf = classify_purchase_tier(prob, decision_threshold)
    wf_out_str: str | None = None
    if waterfall_path is not None:
        wf_p = Path(waterfall_path)
        wf_p.parent.mkdir(parents=True, exist_ok=True)
        exp_obj = shap.Explanation(
            values=shap_row,
            base_values=base_val,
            data=x_row,
            feature_names=fnames,
        )
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(exp_obj, max_display=12, show=False)
        plt.title(title or f"{explainer.model_identifier} Local SHAP (p={prob:.3f}, LightGBM Component)", fontsize=11)
        plt.tight_layout()
        plt.savefig(wf_p, dpi=180, bbox_inches="tight")
        plt.close("all")
        wf_out_str = str(wf_p)

    return {
        "model_identifier": explainer.model_identifier,
        "explanation_scope": "LightGBM-component explanation (not a complete hybrid EASP-Net or ensemble explanation)",
        "explanation_scope_detail": COMPONENT_SCOPE_LABEL,
        "output_space": "log_odds_margin",
        "predicted_purchase_probability": round(prob, 6),
        "raw_margin": round(margin, 6),
        "shap_base_value": round(base_val, 6),
        "shap_base_probability": round(base_prob, 6),
        "reconstructed_margin": round(recon_margin, 6),
        "additivity_abs_error": float(abs(recon_margin - margin)),
        "decision_threshold": round(float(decision_threshold), 6),
        "prediction_category": cat,
        "prediction_confidence": conf,
        "top_five_positive_contributors": top_pos,
        "top_five_negative_contributors": top_neg,
        "feature_values": {fnames[i]: round(float(x_row[i]), 6) for i in range(len(fnames))},
        "contribution_values": {fnames[i]: round(float(shap_row[i]), 6) for i in range(len(fnames))},
        "waterfall_plot_path": wf_out_str,
        "limitations": EXPLANATION_LIMITATION_NOTE,
    }


def explain_checkpoint_sample(
    x_input: pd.DataFrame | pd.Series | np.ndarray,
    checkpoint_path: Path | str = DEFAULT_OPT_LGBM_CKPT,
    schema_path: Path | str = DEFAULT_OPT_SCHEMA_V2,
    model_identifier: str | None = None,
    decision_threshold: float = 0.50,
    waterfall_path: Path | str | None = None,
) -> dict[str, Any]:
    """Convenience entrypoint supporting configurable model & schema checkpoints."""
    explainer = StandaloneTreeSHAPExplainer(
        checkpoint_path=checkpoint_path,
        schema_path=schema_path,
        model_identifier=model_identifier,
    )
    return explain_local_prediction(
        explainer=explainer,
        x_input=x_input,
        decision_threshold=decision_threshold,
        waterfall_path=waterfall_path,
    )
