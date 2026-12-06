"""Phase 15 Strict Canonical Feature Adapter & Controlled Missingness Simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.models.domain_invariant.feature_schema import (
    CANONICAL_83_COLS,
    FORBIDDEN_LEAKAGE_COLS,
    get_canonical_feature_names,
)


class DomainInvariantFeatureAdapter:
    """Validates, extracts, and scales canonical behavioural features without leakage or fabrication."""

    def __init__(
        self,
        include_clock_shortcuts: bool = True,
        clip_scaled: float = 20.0,
    ) -> None:
        self.include_clock_shortcuts = bool(include_clock_shortcuts)
        self.feature_cols = get_canonical_feature_names(include_clock_shortcuts=include_clock_shortcuts)
        self.clip_scaled = float(clip_scaled)
        self.scaler: RobustScaler | None = None
        self.train_medians_: np.ndarray | None = None

    def inspect_compatibility(self, df: pd.DataFrame) -> dict[str, Any]:
        """Audit DataFrame columns against canonical 83 schema without modifying raw data."""
        df_cols = set(df.columns)
        present = [c for c in self.feature_cols if c in df_cols]
        missing = [c for c in self.feature_cols if c not in df_cols]
        leakage = [c for c in FORBIDDEN_LEAKAGE_COLS if c in df_cols]
        na_rates = {
            c: round(float(df[c].isna().mean()), 6)
            for c in present
            if df[c].isna().any()
        }
        return {
            "expected_count": len(self.feature_cols),
            "present_count": len(present),
            "missing_count": len(missing),
            "missing_cols": missing,
            "coverage_ratio": round(float(len(present) / max(1, len(self.feature_cols))), 6),
            "columns_with_nulls": na_rates,
            "present_non_target_meta": [c for c in leakage if c in ("target", "completion_ratio")],
            "compatible": len(missing) == 0,
        }

    def extract_X(
        self,
        df: pd.DataFrame,
        allow_partial_missing: bool = False,
        fill_missing_with_train_median: bool = False,
    ) -> np.ndarray:
        """Return ordered float32 feature matrix strictly over self.feature_cols."""
        comp = self.inspect_compatibility(df)
        if not comp["compatible"] and not allow_partial_missing:
            raise ValueError(
                f"Missing required canonical features ({comp['missing_count']}): {comp['missing_cols'][:10]}"
            )
        if allow_partial_missing:
            out = np.zeros((len(df), len(self.feature_cols)), dtype=np.float32)
            for j, col in enumerate(self.feature_cols):
                if col in df.columns:
                    arr = df[col].to_numpy(dtype=np.float32)
                    bad = ~np.isfinite(arr)
                    if bad.any():
                        fill_v = float(self.train_medians_[j]) if (fill_missing_with_train_median and self.train_medians_ is not None) else 0.0
                        arr = arr.copy()
                        arr[bad] = fill_v
                    out[:, j] = arr
                elif fill_missing_with_train_median and self.train_medians_ is not None:
                    out[:, j] = float(self.train_medians_[j])
                else:
                    out[:, j] = 0.0
            return out

        X = df[self.feature_cols].to_numpy(dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("Non-finite NaN/Inf values present in canonical feature matrix.")
        return X

    def fit_scaler(self, df_train: pd.DataFrame) -> "DomainInvariantFeatureAdapter":
        """Fit RobustScaler & median reference strictly on training data."""
        X_tr = self.extract_X(df_train, allow_partial_missing=False)
        self.train_medians_ = np.nanmedian(X_tr, axis=0).astype(np.float32)
        self.scaler = RobustScaler().fit(X_tr)
        return self

    def transform_scaled(
        self,
        df: pd.DataFrame,
        allow_partial_missing: bool = False,
        fill_missing_with_train_median: bool = False,
    ) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("Scaler not fitted; call fit_scaler(df_train) first.")
        X = self.extract_X(
            df,
            allow_partial_missing=allow_partial_missing,
            fill_missing_with_train_median=fill_missing_with_train_median,
        )
        xs = self.scaler.transform(X)
        return np.clip(xs, -self.clip_scaled, self.clip_scaled).astype(np.float32)
