"""Phase 15 Unified Calibration Module (Uncalibrated, Platt, Isotonic, Prior-Odds Shift)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.optimization.common import compute_ece


def compute_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute Brier, ECE, MCE, logloss, calibration slope/intercept, and reliability bins."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos, counts = [], [], []
    mce = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(m.sum())
        counts.append(cnt)
        if cnt > 0:
            mp = float(p[m].mean())
            fp = float(y[m].mean())
            mean_pred.append(round(mp, 6))
            frac_pos.append(round(fp, 6))
            mce = max(mce, abs(fp - mp))
        else:
            mean_pred.append(None)
            frac_pos.append(None)

    # Calibration slope & intercept via logistic regression on predicted log-odds
    slope_lr = LogisticRegression(C=1e6, max_iter=300)
    slope_lr.fit(logit(p).reshape(-1, 1), y)

    return {
        "n_samples": int(len(y)),
        "observed_prevalence": round(float(y.mean()), 6),
        "mean_pred_prob": round(float(p.mean()), 6),
        "brier": round(float(brier_score_loss(y, p)), 6),
        "ece": compute_ece(y, p, n_bins=n_bins),
        "mce": round(float(mce), 6),
        "logloss": round(float(log_loss(y, p)), 6),
        "cal_slope": round(float(slope_lr.coef_[0][0]), 4),
        "cal_intercept": round(float(slope_lr.intercept_[0]), 4),
        "reliability_bins": {
            "bin_edges": [round(float(e), 2) for e in edges],
            "mean_pred": mean_pred,
            "frac_pos": frac_pos,
            "counts": counts,
        },
    }


def apply_prior_odds_shift(p_source: np.ndarray, pi_source: float, pi_target: float) -> np.ndarray:
    """Analytic Bayes prior-odds adjustment requiring ONLY target base-rate estimate (zero target labels per sample)."""
    p = np.clip(np.asarray(p_source, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    s_odds = np.clip(pi_source, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(pi_source, 1e-6, 1.0 - 1e-6))
    t_odds = np.clip(pi_target, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(pi_target, 1e-6, 1.0 - 1e-6))
    adj_logit = logit(p) + np.log(t_odds / s_odds)
    return np.clip(expit(adj_logit), 1e-6, 1.0 - 1e-6)


class DomainCalibrator:
    """Fits Platt scaling or Isotonic regression strictly on held-out calibration partitions."""

    def __init__(self, method: str = "platt") -> None:
        if method not in ("uncalibrated", "platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method = method
        self._platt: LogisticRegression | None = None
        self._iso: IsotonicRegression | None = None

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "DomainCalibrator":
        p = np.clip(np.asarray(p_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_cal, dtype=int)
        if self.method == "platt":
            self._platt = LogisticRegression(C=1.0, max_iter=300).fit(logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self._iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "uncalibrated":
            return p
        if self.method == "platt":
            assert self._platt is not None
            return np.clip(self._platt.predict_proba(logit(p).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
        assert self._iso is not None
        return np.clip(self._iso.transform(p), 1e-6, 1.0 - 1e-6)
