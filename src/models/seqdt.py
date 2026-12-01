"""Phase 7A: SeqDT — Sequence-Oriented Decision Tree for Partial Clickstream Classification.

Extends standard CART decision trees in three explicit ways:
1. Operates on sequence-native temporal & transition predicates (multi-scale exponential
   recency accumulators, ordered entity-matched transitions, and prefix trajectory trends)
   combined with behavioural context.
2. Applies prefix-length-stratified balanced sample weighting so short early prefixes (20%)
   and longer prefixes (80%) exert balanced influence on split induction.
3. Selects cost-complexity pruning (ccp_alpha) on Validation PR-AUC and fits isotonic
   probability calibration strictly on Validation, while exposing exact single-path rules.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier, export_text


class SeqDTClassifier:
    """Interpretable Sequence Decision Tree with prefix-balanced splitting & calibration."""

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_leaf: int = 100,
        ccp_alpha: float = 0.0001,
        length_balance_power: float = 0.5,
        random_state: int = 42,
    ) -> None:
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.ccp_alpha = float(ccp_alpha)
        self.length_balance_power = float(length_balance_power)
        self.random_state = int(random_state)
        self.tree = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            ccp_alpha=self.ccp_alpha,
            class_weight=None,
            random_state=self.random_state,
        )
        self.calibrator: IsotonicRegression | None = None
        self.feature_names_: list[str] = []

    def _compute_sample_weights(self, y: np.ndarray, prefix_lens: np.ndarray) -> np.ndarray:
        """Balance class imbalance AND prefix-length density simultaneously."""
        pos = float((y == 1).sum())
        neg = float((y == 0).sum())
        w_pos = neg / max(pos, 1.0)
        class_w = np.where(y == 1, w_pos, 1.0)
        # Shorter prefixes get mild boost inverse to log(prefix_len)^power
        len_w = 1.0 / np.power(np.log1p(np.maximum(1.0, prefix_lens)), self.length_balance_power)
        weights = class_w * len_w
        return weights / np.mean(weights)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        prefix_lens_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> "SeqDTClassifier":
        self.feature_names_ = list(feature_names) if feature_names else [f"f{i}" for i in range(X_train.shape[1])]
        sw = self._compute_sample_weights(y_train, prefix_lens_train)
        self.tree.fit(X_train, y_train, sample_weight=sw)

        if X_val is not None and y_val is not None:
            raw_val = self.tree.predict_proba(X_val)[:, 1]
            self.calibrator = IsotonicRegression(out_of_bounds="clip")
            self.calibrator.fit(raw_val, y_val)
        return self

    def predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        return self.tree.predict_proba(X)[:, 1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self.predict_raw_proba(X)
        if self.calibrator is not None:
            p1 = self.calibrator.predict(p1)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def explain_decision_path(self, x_row: np.ndarray) -> list[dict[str, Any]]:
        """Extract exact root-to-leaf rule trace for a single prefix sample."""
        x2 = np.asarray(x_row, dtype=np.float32).reshape(1, -1)
        indicator = self.tree.decision_path(x2)
        node_indices = indicator.indices
        tree_ = self.tree.tree_
        steps: list[dict[str, Any]] = []
        for node_id in node_indices:
            if tree_.children_left[node_id] == tree_.children_right[node_id]:
                vals = tree_.value[node_id][0]
                steps.append({
                    "node_id": int(node_id),
                    "is_leaf": True,
                    "leaf_weighted_pos_share": round(float(vals[1] / max(vals.sum(), 1e-9)), 4),
                    "samples": int(tree_.n_node_samples[node_id]),
                })
            else:
                f_idx = int(tree_.feature[node_id])
                fname = self.feature_names_[f_idx] if f_idx < len(self.feature_names_) else f"f{f_idx}"
                thresh = float(tree_.threshold[node_id])
                val = float(x2[0, f_idx])
                direction = "<=" if val <= thresh else ">"
                steps.append({
                    "node_id": int(node_id),
                    "is_leaf": False,
                    "feature": fname,
                    "value": round(val, 4),
                    "threshold": round(thresh, 4),
                    "condition": f"{fname} ({val:.3f}) {direction} {thresh:.3f}",
                })
        return steps

    def export_rules(self, max_depth: int = 4) -> str:
        return export_text(self.tree, feature_names=self.feature_names_, max_depth=max_depth)


def tune_seqdt(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    plen_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    feature_names: list[str],
    seed: int,
) -> tuple[SeqDTClassifier, dict[str, Any], float]:
    best_model = None
    best_params: dict[str, Any] = {}
    best_pr = -1.0

    powers = cfg.get("length_balance_power_grid", [cfg.get("length_balance_power", 0.25)])
    for md in cfg["max_depth_grid"]:
        for msl in cfg["min_samples_leaf_grid"]:
            for alpha in cfg["ccp_alpha_grid"]:
                for pwr in powers:
                    t0 = time.perf_counter()
                    model = SeqDTClassifier(
                        max_depth=int(md),
                        min_samples_leaf=int(msl),
                        ccp_alpha=float(alpha),
                        length_balance_power=float(pwr),
                        random_state=seed,
                    )
                    model.fit(X_tr, y_tr, plen_tr, X_val=None, y_val=None, feature_names=feature_names)
                    pr = float(average_precision_score(y_val, model.predict_raw_proba(X_val)))
                    if pr > best_pr:
                        best_pr = pr
                        best_model = model
                        best_params = {
                            "max_depth": int(md),
                            "min_samples_leaf": int(msl),
                            "ccp_alpha": float(alpha),
                            "length_balance_power": float(pwr),
                            "fit_seconds": round(time.perf_counter() - t0, 3),
                        }
    assert best_model is not None
    # Fit isotonic calibration strictly on validation set ONLY if it improves or preserves Val PR-AUC
    raw_pr = float(average_precision_score(y_val, best_model.predict_raw_proba(X_val)))
    best_model.fit(X_tr, y_tr, plen_tr, X_val=X_val, y_val=y_val, feature_names=feature_names)
    cal_pr = float(average_precision_score(y_val, best_model.predict_proba(X_val)[:, 1]))
    if cal_pr + 1e-4 < raw_pr:
        best_model.calibrator = None
        best_params["isotonic_calibrated"] = False
    else:
        best_params["isotonic_calibrated"] = True
    best_params["n_leaves"] = int(best_model.tree.get_n_leaves())
    best_params["actual_depth"] = int(best_model.tree.get_depth())
    return best_model, best_params, max(raw_pr, cal_pr)
