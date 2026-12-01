"""Model factory and hyperparameter search helpers for Phase 6 baseline models."""

from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier


def tune_logistic_regression(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[LogisticRegression, dict[str, Any], float]:
    best_model = None
    best_params: dict[str, Any] = {}
    best_pr = -1.0
    for c_val in cfg["C_grid"]:
        t0 = time.perf_counter()
        clf = LogisticRegression(
            C=float(c_val),
            class_weight="balanced",
            max_iter=int(cfg["max_iter"]),
            solver="lbfgs",
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        val_prob = clf.predict_proba(X_val)[:, 1]
        pr = float(average_precision_score(y_val, val_prob))
        if pr > best_pr:
            best_pr = pr
            best_model = clf
            best_params = {"C": float(c_val), "class_weight": "balanced", "fit_seconds": round(time.perf_counter() - t0, 3)}
    assert best_model is not None
    return best_model, best_params, best_pr


def tune_decision_tree(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[DecisionTreeClassifier, dict[str, Any], float]:
    best_model = None
    best_params: dict[str, Any] = {}
    best_pr = -1.0
    for md in cfg["max_depth_grid"]:
        for msl in cfg["min_samples_leaf_grid"]:
            t0 = time.perf_counter()
            clf = DecisionTreeClassifier(
                max_depth=int(md),
                min_samples_leaf=int(msl),
                class_weight="balanced",
                random_state=seed,
            )
            clf.fit(X_tr, y_tr)
            pr = float(average_precision_score(y_val, clf.predict_proba(X_val)[:, 1]))
            if pr > best_pr:
                best_pr = pr
                best_model = clf
                best_params = {
                    "max_depth": int(md),
                    "min_samples_leaf": int(msl),
                    "class_weight": "balanced",
                    "fit_seconds": round(time.perf_counter() - t0, 3),
                }
    assert best_model is not None
    return best_model, best_params, best_pr


def tune_random_forest(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[RandomForestClassifier, dict[str, Any], float]:
    best_model = None
    best_params: dict[str, Any] = {}
    best_pr = -1.0
    for md in cfg["max_depth_grid"]:
        for msl in cfg["min_samples_leaf_grid"]:
            t0 = time.perf_counter()
            clf = RandomForestClassifier(
                n_estimators=int(cfg["n_estimators"]),
                max_depth=int(md),
                min_samples_leaf=int(msl),
                class_weight="balanced_subsample",
                n_jobs=4,
                random_state=seed,
            )
            clf.fit(X_tr, y_tr)
            pr = float(average_precision_score(y_val, clf.predict_proba(X_val)[:, 1]))
            if pr > best_pr:
                best_pr = pr
                best_model = clf
                best_params = {
                    "n_estimators": int(cfg["n_estimators"]),
                    "max_depth": int(md),
                    "min_samples_leaf": int(msl),
                    "class_weight": "balanced_subsample",
                    "fit_seconds": round(time.perf_counter() - t0, 3),
                }
    assert best_model is not None
    return best_model, best_params, best_pr


def tune_xgboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[xgb.XGBClassifier, dict[str, Any], float]:
    pos_cnt = float(y_tr.sum())
    neg_cnt = float(len(y_tr) - pos_cnt)
    spw = neg_cnt / max(pos_cnt, 1.0)
    best_model = None
    best_params: dict[str, Any] = {}
    best_pr = -1.0

    for p in cfg["param_grid"]:
        t0 = time.perf_counter()
        clf = xgb.XGBClassifier(
            n_estimators=int(cfg["n_estimators"]),
            max_depth=int(p["max_depth"]),
            learning_rate=float(p["learning_rate"]),
            subsample=float(p["subsample"]),
            colsample_bytree=float(p["colsample_bytree"]),
            scale_pos_weight=spw,
            eval_metric="aucpr",
            early_stopping_rounds=int(cfg["early_stopping_rounds"]),
            tree_method="hist",
            n_jobs=4,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        pr = float(average_precision_score(y_val, clf.predict_proba(X_val)[:, 1]))
        if pr > best_pr:
            best_pr = pr
            best_model = clf
            best_params = {
                **p,
                "best_iteration": int(clf.best_iteration),
                "scale_pos_weight": round(spw, 3),
                "fit_seconds": round(time.perf_counter() - t0, 3),
            }
    assert best_model is not None
    return best_model, best_params, best_pr


def _lgb_pr_auc(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
    return ("pr_auc", float(average_precision_score(y_true, y_pred)), True)


def tune_lightgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[lgb.LGBMClassifier, dict[str, Any], float]:
    pos_cnt = float(y_tr.sum())
    neg_cnt = float(len(y_tr) - pos_cnt)
    spw = neg_cnt / max(pos_cnt, 1.0)
    best_model = None
    best_params: dict[str, Any] = {}
    best_pr = -1.0

    for p in cfg["param_grid"]:
        t0 = time.perf_counter()
        clf = lgb.LGBMClassifier(
            n_estimators=int(cfg["n_estimators"]),
            num_leaves=int(p["num_leaves"]),
            learning_rate=float(p["learning_rate"]),
            min_child_samples=int(p["min_child_samples"]),
            subsample=float(p["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(p["colsample_bytree"]),
            scale_pos_weight=spw,
            metric="None",
            n_jobs=4,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric=_lgb_pr_auc,
            callbacks=[lgb.early_stopping(int(cfg["early_stopping_rounds"]), first_metric_only=True, verbose=False)],
        )
        pr = float(average_precision_score(y_val, clf.predict_proba(X_val)[:, 1]))
        if pr > best_pr:
            best_pr = pr
            best_model = clf
            best_params = {
                **p,
                "best_iteration": int(clf.best_iteration_),
                "scale_pos_weight": round(spw, 3),
                "fit_seconds": round(time.perf_counter() - t0, 3),
            }
    assert best_model is not None
    return best_model, best_params, best_pr
