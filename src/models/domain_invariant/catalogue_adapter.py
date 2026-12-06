"""Phase 15 Optional Merchant Catalogue Adapter (Category, Brand, Price)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS


CATALOGUE_CATEGORY_COLS: tuple[str, ...] = (
    "n_unique_categories",
    "category_diversity",
    "category_entropy",
    "missing_cat_ratio",
    "cat1_switch_count",
    "cat1_switch_rate",
    "cat2_switch_rate",
    "cat1_hhi",
    "last_cat_l1_id",
    "last_cat_l2_id",
    "dom_cat_l1_id",
    "last_cat_is_unknown",
    "prior_cat_l1_last",
    "prior_cat_l1_dom",
    "prior_cat_l2_last",
    "prior_event_combo_last",
    "last_cat_match_dom",
    "u_prior_cat_match_cnt",
)

CATALOGUE_BRAND_COLS: tuple[str, ...] = (
    "n_unique_brands",
    "missing_brand_ratio",
    "brand_switch_rate",
    "brand_hhi",
    "last_brand_id",
    "last_brand_is_unknown",
    "prior_brand_last",
    "same_brand_v_to_v",
    "last_brand_match_dom",
)

CATALOGUE_PRICE_COLS: tuple[str, ...] = (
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
)

ALL_CATALOGUE_COLS: tuple[str, ...] = (
    *CATALOGUE_CATEGORY_COLS,
    *CATALOGUE_BRAND_COLS,
    *CATALOGUE_PRICE_COLS,
)


class OptionalCatalogueAdapter:
    """Separates optional merchant metadata from canonical behavioural core without fabrication.

    When a modality (e.g. brand or price) is unavailable or `mode='catalogue_unavailable'`,
    its explicit availability flag is 0.0 and its masked slot stays 0.0 rather than inventing values.
    """

    VALID_MODES = (
        "behavioural_only",
        "full_catalogue",
        "category_only",
        "catalogue_unavailable",
    )

    def __init__(self, clip_scaled: float = 20.0) -> None:
        self.clip_scaled = float(clip_scaled)
        self.catalogue_cols = list(ALL_CATALOGUE_COLS)
        self.scaler: RobustScaler | None = None
        self.available_cols_mask_: np.ndarray = np.zeros(len(self.catalogue_cols), dtype=bool)

    def fit(self, df_train: pd.DataFrame) -> "OptionalCatalogueAdapter":
        """Fit RobustScaler strictly over catalogue columns actually present in df_train."""
        X_raw = np.zeros((len(df_train), len(self.catalogue_cols)), dtype=np.float32)
        avail = np.zeros(len(self.catalogue_cols), dtype=bool)
        for j, col in enumerate(self.catalogue_cols):
            if col in df_train.columns:
                arr = df_train[col].to_numpy(dtype=np.float32)
                if np.isfinite(arr).all():
                    X_raw[:, j] = arr
                    avail[j] = True
        self.available_cols_mask_ = avail
        self.scaler = RobustScaler().fit(X_raw)
        return self

    def detect_modalities(self, df: pd.DataFrame) -> dict[str, bool]:
        cols = set(df.columns)
        return {
            "has_category": all(c in cols for c in CATALOGUE_CATEGORY_COLS),
            "has_brand": all(c in cols for c in CATALOGUE_BRAND_COLS),
            "has_price": all(c in cols for c in CATALOGUE_PRICE_COLS),
        }

    def transform(
        self,
        df: pd.DataFrame,
        mode: str = "full_catalogue",
        scaled: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(catalogue_matrix [N, 42], availability_indicators [N, 4])`.

        Availability indicators = `[has_category, has_brand, has_price, catalogue_coverage]`.
        """
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {self.VALID_MODES}.")

        n = len(df)
        dim = len(self.catalogue_cols)
        X_cat = np.zeros((n, dim), dtype=np.float32)
        avail_flags = np.zeros((n, 4), dtype=np.float32)
        if mode in ("behavioural_only", "catalogue_unavailable"):
            return X_cat, avail_flags

        mods = self.detect_modalities(df)
        allow_cat = mods["has_category"] and mode in ("full_catalogue", "category_only")
        allow_brand = mods["has_brand"] and mode == "full_catalogue"
        allow_price = mods["has_price"] and mode == "full_catalogue"

        active_j: list[int] = []
        for j, col in enumerate(self.catalogue_cols):
            if (col in CATALOGUE_CATEGORY_COLS and allow_cat) or (col in CATALOGUE_BRAND_COLS and allow_brand) or (col in CATALOGUE_PRICE_COLS and allow_price):
                X_cat[:, j] = df[col].to_numpy(dtype=np.float32)
                active_j.append(j)

        if scaled:
            if self.scaler is None:
                raise RuntimeError("OptionalCatalogueAdapter.scaler not fitted; call fit(df_train) first.")
            xs = np.clip(self.scaler.transform(X_cat), -self.clip_scaled, self.clip_scaled).astype(np.float32)
            masked = np.zeros_like(xs)
            if active_j:
                masked[:, active_j] = xs[:, active_j]
            X_cat = masked

        avail_flags[:, 0] = 1.0 if allow_cat else 0.0
        avail_flags[:, 1] = 1.0 if allow_brand else 0.0
        avail_flags[:, 2] = 1.0 if allow_price else 0.0
        avail_flags[:, 3] = float(len(active_j)) / float(dim)
        return X_cat, avail_flags

    @staticmethod
    def summarize_catalogue_dims() -> dict[str, int]:
        return {
            "canonical_behavioural": len(CANONICAL_83_COLS),
            "category_catalogue": len(CATALOGUE_CATEGORY_COLS),
            "brand_catalogue": len(CATALOGUE_BRAND_COLS),
            "price_catalogue": len(CATALOGUE_PRICE_COLS),
            "total_catalogue": len(ALL_CATALOGUE_COLS),
        }
