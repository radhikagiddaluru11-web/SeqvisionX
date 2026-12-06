"""Phase 8.1: TreeSHAP, Permutation Feature Importance, and Structured Local/Global Explanations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPT_LGBM_CKPT = PROJECT_ROOT / "checkpoints" / "optimization" / "opt_lightgbm_v2.joblib"
DEFAULT_OPT_SCHEMA_V2 = PROJECT_ROOT / "checkpoints" / "optimization" / "feature_schema_v2.json"

COMPONENT_SCOPE_LABEL = (
    "LightGBM-component explanation (TreeSHAP attribution of standalone tree model; "
    "not a complete hybrid EASP-Net or multi-model ensemble explanation)"
)


EXPLANATION_LIMITATION_NOTE = (
    "Feature attributions reflect statistical association learned from historical REES46 clickstreams, "
    "not direct causal proof; unobserved external factors (discounts, stock, offline intent) may also drive purchases."
)


def classify_purchase_tier(prob: float, threshold: float) -> tuple[str, str]:
    """Map calibrated probability & model threshold to human-readable category & confidence."""
    if prob >= max(0.70, threshold + 0.15):
        cat = "High Purchase Likelihood"
    elif prob >= threshold:
        cat = "Moderate-High Purchase Likelihood"
    elif prob >= threshold * 0.65:
        cat = "Uncertain / Moderate Likelihood"
    else:
        cat = "Low Purchase Likelihood"

    margin = abs(prob - threshold)
    if margin >= 0.25:
        conf = "High"
    elif margin >= 0.10:
        conf = "Moderate"
    else:
        conf = "Low (Near Decision Boundary)"
    return cat, conf


def compute_tree_shap_values(model: Any, X: np.ndarray) -> np.ndarray:
    """Compute exact polynomial-time TreeSHAP values for positive class (class 1)."""
    # Handle SeqDT wrapper cleanly by extracting underlying sklearn DecisionTreeClassifier
    raw_model = model.tree if hasattr(model, "tree") else model
    explainer = shap.TreeExplainer(raw_model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        arr = np.asarray(sv[1], dtype=np.float64)
    else:
        arr = np.asarray(sv, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] == 2:
            arr = arr[:, :, 1]
    return arr


def format_local_shap_explanation(
    prob: float,
    threshold: float,
    x_row: np.ndarray,
    shap_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 6,
) -> dict[str, Any]:
    """Produce a structured local explanation from actual TreeSHAP contributions."""
    cat, conf = classify_purchase_tier(prob, threshold)
    pairs = [
        {
            "feature": feature_names[i],
            "value": round(float(x_row[i]), 4),
            "shap_value": round(float(shap_row[i]), 5),
        }
        for i in range(len(feature_names))
    ]
    pos = sorted([p for p in pairs if p["shap_value"] > 0], key=lambda d: d["shap_value"], reverse=True)[:top_k]
    neg = sorted([p for p in pairs if p["shap_value"] < 0], key=lambda d: d["shap_value"])[:top_k]
    top_all = sorted(pairs, key=lambda d: abs(d["shap_value"]), reverse=True)[:top_k]

    return {
        "predicted_probability": round(float(prob), 5),
        "decision_threshold": round(float(threshold), 5),
        "prediction_category": cat,
        "prediction_confidence": conf,
        "top_influential_features": top_all,
        "positive_contributions": pos,
        "negative_contributions": neg,
        "limitations": EXPLANATION_LIMITATION_NOTE,
    }


def compute_permutation_importance_pr_auc(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Model-agnostic permutation importance measured directly via PR-AUC drop."""
    rng = np.random.default_rng(seed)
    base_prob = model.predict_proba(X)[:, 1]
    base_pr = float(average_precision_score(y, base_prob))
    X_work = X.copy()
    results = []
    for j, fname in enumerate(feature_names):
        drops = []
        orig_col = X_work[:, j].copy()
        for _ in range(n_repeats):
            X_work[:, j] = rng.permutation(orig_col)
            p = model.predict_proba(X_work)[:, 1]
            drops.append(base_pr - float(average_precision_score(y, p)))
        X_work[:, j] = orig_col
        results.append({
            "feature": fname,
            "mean_pr_auc_drop": round(float(np.mean(drops)), 6),
            "std_pr_auc_drop": round(float(np.std(drops)), 6),
        })
    results.sort(key=lambda d: d["mean_pr_auc_drop"], reverse=True)
    return results


_PARTIAL_SUFFIXES = (".tmp", ".part", ".partial", ".lock", ".writing")


def load_feature_schema(schema_path: Path | str = DEFAULT_OPT_SCHEMA_V2) -> list[str]:
    """Load exact ordered causal feature names from a versioned JSON schema."""
    p = Path(schema_path)
    if not p.exists() or p.stat().st_size == 0:
        raise FileNotFoundError(f"Feature schema file missing or empty: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    for key in ("selected_feature_cols", "v3_pruned_cols", "feature_names", "all_features"):
        if key in raw and isinstance(raw[key], list) and len(raw[key]) > 0:
            cols = [str(c) for c in raw[key]]
            if "completion_ratio" in cols:
                raise ValueError("Forbidden target-leakage column 'completion_ratio' found in feature schema.")
            return cols
    raise ValueError(f"Unrecognized feature schema format in {p}")


def load_checkpoint_safely(
    checkpoint_path: Path | str,
    expected_n_features: int | None = None,
    min_age_seconds: float = 0.0,
) -> Any:
    """Load a finalized tree checkpoint, rejecting partial/tmp/incomplete files."""
    p = Path(checkpoint_path)
    name_lower = p.name.lower()
    if any(name_lower.endswith(suf) for suf in _PARTIAL_SUFFIXES) or name_lower.startswith("._"):
        raise ValueError(f"Refusing to load temporary or partially written checkpoint: {p}")
    if not p.exists():
        raise FileNotFoundError(f"Model checkpoint does not exist: {p}")
    size = p.stat().st_size
    if size <= 0:
        raise ValueError(f"Refusing to load zero-byte / incomplete checkpoint: {p}")
    if min_age_seconds > 0.0 and (time.time() - p.stat().st_mtime) < min_age_seconds:
        raise RuntimeError(f"Checkpoint file was modified too recently and may still be writing: {p}")

    # Re-check size stability over a brief pause before deserializing
    time.sleep(0.02)
    if p.stat().st_size != size:
        raise RuntimeError(f"Checkpoint size changed during load; refusing partially written file: {p}")

    obj = joblib.load(p)
    model = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"Loaded checkpoint object lacks predict_proba(): {type(model)}")
    n_in = getattr(model, "n_features_in_", None)
    if expected_n_features is not None and n_in is not None and int(n_in) != int(expected_n_features):
        raise ValueError(
            f"Feature count mismatch: checkpoint expects {n_in} features, schema has {expected_n_features}."
        )
    return model


class StandaloneTreeSHAPExplainer:
    """Reusable, checkpoint-configurable TreeSHAP explainer for LightGBM and tree models."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_OPT_LGBM_CKPT,
        schema_path: Path | str = DEFAULT_OPT_SCHEMA_V2,
        model_identifier: str | None = None,
        min_checkpoint_age_sec: float = 0.0,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.schema_path = Path(schema_path)
        self.feature_names = load_feature_schema(self.schema_path)
        self.n_features = len(self.feature_names)
        self.model = load_checkpoint_safely(
            self.checkpoint_path,
            expected_n_features=self.n_features,
            min_age_seconds=min_checkpoint_age_sec,
        )
        self.model_identifier = model_identifier or self.checkpoint_path.stem

        raw_tree = self.model.tree if hasattr(self.model, "tree") else self.model
        self.explainer = shap.TreeExplainer(raw_tree)
        ev = self.explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)):
            ev_arr = np.asarray(ev, dtype=np.float64).ravel()
            self.base_value = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
        else:
            self.base_value = float(ev)
        self.base_probability = float(expit(self.base_value))

    def align_and_validate_features(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Align DataFrame by exact feature schema order or validate array shape & finite values."""
        if isinstance(X, pd.DataFrame):
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                raise ValueError(f"Missing required features ({len(missing)}): {missing[:5]}")
            ordered = X[self.feature_names]
            arr = ordered.to_numpy(dtype=np.float32)
        else:
            arr = np.asarray(X, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2 or arr.shape[1] != self.n_features:
                raise ValueError(
                    f"Invalid feature shape {arr.shape}; expected (*, {self.n_features})."
                )
        if arr.shape[0] == 0:
            raise ValueError("Input batch must contain at least 1 sample.")
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Input features contain NaN or Inf values.")
        return arr

    def explain_batch(self, X: pd.DataFrame | np.ndarray) -> dict[str, Any]:
        """Compute calibrated probabilities, raw margins, and exact positive-class TreeSHAP matrix."""
        arr = self.align_and_validate_features(X)
        probs = np.asarray(self.model.predict_proba(arr)[:, 1], dtype=np.float64)
        try:
            margins = np.asarray(self.model.predict(arr, raw_score=True), dtype=np.float64)
        except TypeError:
            clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
            margins = np.log(clipped / (1.0 - clipped))

        sv = self.explainer.shap_values(arr)
        if isinstance(sv, list):
            sv_pos = np.asarray(sv[1], dtype=np.float64)
        else:
            sv_pos = np.asarray(sv, dtype=np.float64)
            if sv_pos.ndim == 3 and sv_pos.shape[-1] == 2:
                sv_pos = sv_pos[:, :, 1]

        reconstructed_margins = self.base_value + sv_pos.sum(axis=1)
        reconstructed_probs = expit(reconstructed_margins)
        return {
            "model_identifier": self.model_identifier,
            "explanation_scope_label": COMPONENT_SCOPE_LABEL,
            "output_space": "log_odds_margin",
            "feature_names": list(self.feature_names),
            "X": arr,
            "predicted_probabilities": probs,
            "raw_margins": margins,
            "base_value": self.base_value,
            "base_probability": self.base_probability,
            "shap_values": sv_pos,
            "reconstructed_margins": reconstructed_margins,
            "reconstructed_probabilities": reconstructed_probs,
            "max_margin_additivity_error": float(np.max(np.abs(reconstructed_margins - margins))),
            "max_prob_additivity_error": float(np.max(np.abs(reconstructed_probs - probs))),
        }
