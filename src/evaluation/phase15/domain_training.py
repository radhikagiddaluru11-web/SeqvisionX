"""Phase 15 Experiments: Strategy 1 Independent Domain Training & Optional Catalogue Adapter Conditions."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.evaluation.phase14.statistical_tests import evaluate_full_metrics
from src.models.domain_invariant.catalogue_adapter import ALL_CATALOGUE_COLS, OptionalCatalogueAdapter
from src.models.domain_invariant.domain_trainer import (
    assign_namespaced_user_folds,
    fit_5fold_oof_stacker,
    fit_domain_easp,
    fit_tabular_models,
    load_domain_tensors,
    predict_domain_easp,
)
from src.models.domain_invariant.feature_adapter import DomainInvariantFeatureAdapter
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS, export_canonical_schema_report


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
REES_SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def _sample_user_disjoint_indices(user_ids: np.ndarray, target_n: int, seed: int = 42) -> np.ndarray:
    """Deterministic user-disjoint subset preserving customer separation."""
    if len(user_ids) <= target_n:
        return np.arange(len(user_ids), dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq_u = np.unique(user_ids)
    rng.shuffle(uniq_u)
    frac = float(target_n) / float(len(user_ids))
    keep_u = set(uniq_u[: max(1, int(round(len(uniq_u) * frac)))].tolist())
    return np.flatnonzero(np.isin(user_ids, list(keep_u)))


def run_independent_domain_and_catalogue_experiments(
    rees_easp_train_n: int = 165248,
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Strategy 1 (Independent 83-feature REES46 & Retailrocket) and 4 Catalogue Adapter conditions."""
    torch.set_num_threads(6)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    export_canonical_schema_report(out_dir=out_dir)
    canon_cols = list(CANONICAL_83_COLS)
    all_cat_cols = list(ALL_CATALOGUE_COLS)

    # =========================================================================
    # 1. REES46 INDEPENDENT DOMAIN TRAINING (83 CANONICAL) + CATALOGUE ADAPTER
    # =========================================================================
    print("=== PHASE 15 STRATEGY 1: REES46 INDEPENDENT (83 CANONICAL TRAIN -> VAL) ===", flush=True)
    rees_tr = pd.read_parquet(REES_V3_DIR / "train_features_v3.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols, *all_cat_cols])
    rees_va = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols, *all_cat_cols])

    adapter_r = DomainInvariantFeatureAdapter(include_clock_shortcuts=True).fit_scaler(rees_tr)
    X_r_tr_raw = adapter_r.extract_X(rees_tr)
    X_r_va_raw = adapter_r.extract_X(rees_va)
    X_r_tr_sc = adapter_r.transform_scaled(rees_tr)
    X_r_va_sc = adapter_r.transform_scaled(rees_va)
    y_r_tr = rees_tr["target"].to_numpy(dtype=int)
    y_r_va = rees_va["target"].to_numpy(dtype=int)
    joblib.dump(adapter_r, ckpt_dir / "rees_canonical83_adapter.joblib")

    tab_r = fit_tabular_models(
        X_r_tr_raw, X_r_tr_sc, y_r_tr, X_r_va_raw, X_r_va_sc, y_r_va,
        num_leaves=95, min_child_samples=180, max_depth_xgb=7, min_child_xgb=120, seed=42,
    )
    joblib.dump(tab_r["lr"]["model"], ckpt_dir / "rees_di_logreg.joblib")
    joblib.dump(tab_r["lgbm"]["model"], ckpt_dir / "rees_di_lgbm.joblib")
    joblib.dump(tab_r["xgb"]["model"], ckpt_dir / "rees_di_xgb.joblib")

    # Catalogue adapter matrices for REES46 (fit strictly on REES46 train)
    cat_ad_r = OptionalCatalogueAdapter().fit(rees_tr)
    C_r_tr_full_sc, Av_r_tr_full = cat_ad_r.transform(rees_tr, mode="full_catalogue", scaled=True)
    C_r_va_full_sc, Av_r_va_full = cat_ad_r.transform(rees_va, mode="full_catalogue", scaled=True)
    C_r_tr_part_raw, Av_r_tr_part = cat_ad_r.transform(rees_tr, mode="category_only", scaled=False)
    C_r_va_part_raw, Av_r_va_part = cat_ad_r.transform(rees_va, mode="category_only", scaled=False)
    C_r_tr_full_raw, _ = cat_ad_r.transform(rees_tr, mode="full_catalogue", scaled=False)
    C_r_va_full_raw, _ = cat_ad_r.transform(rees_va, mode="full_catalogue", scaled=False)
    C_r_zero = np.zeros_like(C_r_tr_full_sc)
    Av_r_zero = np.zeros_like(Av_r_tr_full)
    C_r_va_zero = np.zeros_like(C_r_va_full_sc)
    Av_r_va_zero = np.zeros_like(Av_r_va_full)

    # Subsample REES46 train user-disjointly for EASP & OOF neural stacking (matches Retailrocket 165k scale cleanly on CPU)
    sub_r_idx = _sample_user_disjoint_indices(rees_tr["user_id"].to_numpy(dtype=np.int64), rees_easp_train_n, seed=42)
    tr_t_r_behav = load_domain_tensors(
        REES_SEQ_DIR / "train_prefixes.parquet", rees_tr, X_r_tr_sc, C_r_zero, Av_r_zero, subsample_idx=sub_r_idx
    )
    va_t_r_behav = load_domain_tensors(
        REES_SEQ_DIR / "val_prefixes.parquet", rees_va, X_r_va_sc, C_r_va_zero, Av_r_va_zero
    )

    mod_e_r, p_va_easp_r, tau_e_r, fit_e_r = fit_domain_easp(
        tr_t_r_behav, va_t_r_behav, use_catalogue_adapter=False, max_epochs=5, batch_size=2048, seed=42, name="rees_di_easp_behav83"
    )
    torch.save({"state_dict": mod_e_r.state_dict(), "tau": tau_e_r, "behav_dim": 83}, ckpt_dir / "rees_di_easp.pt")

    p_va_ens_r = 0.20 * p_va_easp_r + 0.40 * tab_r["lgbm"]["p_va"] + 0.40 * tab_r["xgb"]["p_va"]
    u_r_sub = rees_tr.iloc[sub_r_idx]["user_id"].to_numpy(dtype=np.int64)
    folds_r_sub = assign_namespaced_user_folds(["rees"] * len(u_r_sub), u_r_sub, n_folds=5)
    stack_r = fit_5fold_oof_stacker(
        X_r_tr_raw[sub_r_idx],
        y_r_tr[sub_r_idx],
        folds_r_sub,
        tr_t_r_behav,
        tab_r["lgbm"]["p_va"],
        tab_r["xgb"]["p_va"],
        p_va_easp_r,
        rees_tr.iloc[sub_r_idx]["prefix_len"].to_numpy(dtype=np.float32),
        rees_va["prefix_len"].to_numpy(dtype=np.float32),
        lgb_best_it=int(tab_r["lgbm"]["model"].best_iteration_ or 200),
        xgb_best_it=int(tab_r["xgb"]["model"].best_iteration or 200),
        use_catalogue_adapter=False,
        num_leaves=95, min_child_samples=180, max_depth_xgb=7, min_child_xgb=120, seed=42,
    )
    joblib.dump(stack_r["meta_lr"], ckpt_dir / "rees_di_stacker_lr.joblib")

    # Catalogue Adapter 4-Condition Evaluation on REES46 (LightGBM & DomainInvariantEASPNet)
    def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    lgb_cat_full_r = lgb.LGBMClassifier(n_estimators=700, num_leaves=95, learning_rate=0.03, min_child_samples=180, subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=8.0, metric="None", n_jobs=6, random_state=42, verbose=-1)
    lgb_cat_full_r.fit(np.hstack([X_r_tr_raw, C_r_tr_full_raw]), y_r_tr, eval_set=[(np.hstack([X_r_va_raw, C_r_va_full_raw]), y_r_va)], eval_metric=_pr, callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
    p_lgb_r_fullcat = lgb_cat_full_r.predict_proba(np.hstack([X_r_va_raw, C_r_va_full_raw]))[:, 1]
    p_lgb_r_unavail_eval = lgb_cat_full_r.predict_proba(np.hstack([X_r_va_raw, C_r_va_zero]))[:, 1]

    cat_18_idx = [j for j, c in enumerate(all_cat_cols) if j < 18]
    lgb_cat_part_r = lgb.LGBMClassifier(n_estimators=700, num_leaves=95, learning_rate=0.03, min_child_samples=180, subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=8.0, metric="None", n_jobs=6, random_state=42, verbose=-1)
    lgb_cat_part_r.fit(np.hstack([X_r_tr_raw, C_r_tr_part_raw[:, cat_18_idx]]), y_r_tr, eval_set=[(np.hstack([X_r_va_raw, C_r_va_part_raw[:, cat_18_idx]]), y_r_va)], eval_metric=_pr, callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
    p_lgb_r_partcat = lgb_cat_part_r.predict_proba(np.hstack([X_r_va_raw, C_r_va_part_raw[:, cat_18_idx]]))[:, 1]

    # Neural DomainInvariantEASPNet WITH gated catalogue adapter
    tr_t_r_cat = load_domain_tensors(
        REES_SEQ_DIR / "train_prefixes.parquet", rees_tr, X_r_tr_sc, C_r_tr_full_sc, Av_r_tr_full, subsample_idx=sub_r_idx
    )
    va_t_r_cat = load_domain_tensors(
        REES_SEQ_DIR / "val_prefixes.parquet", rees_va, X_r_va_sc, C_r_va_full_sc, Av_r_va_full
    )
    mod_e_cat_r, p_easp_r_fullcat, tau_ec_r, _ = fit_domain_easp(
        tr_t_r_cat, va_t_r_cat, use_catalogue_adapter=True, max_epochs=5, batch_size=2048, seed=42, name="rees_di_easp_fullcat"
    )
    va_t_r_cat_unavail = dict(va_t_r_behav)  # same behav_tabular, zero catalogue + zero avail flags
    p_easp_r_cat_unavail = predict_domain_easp(mod_e_cat_r, va_t_r_cat_unavail, batch_size=4096, tau=tau_ec_r)
    C_r_va_part_sc, Av_r_va_part_sc = cat_ad_r.transform(rees_va, mode="category_only", scaled=True)
    va_t_r_cat_part = {**va_t_r_behav, "cat_tabular": torch.from_numpy(C_r_va_part_sc), "cat_avail_flags": torch.from_numpy(Av_r_va_part_sc)}
    p_easp_r_partcat = predict_domain_easp(mod_e_cat_r, va_t_r_cat_part, batch_size=4096, tau=tau_ec_r)
    torch.save({"state_dict": mod_e_cat_r.state_dict(), "tau": tau_ec_r, "behav_dim": 83, "cat_dim": 42}, ckpt_dir / "rees_di_easp_catalogue_adapter.pt")

    np.savez_compressed(
        ckpt_dir / "rees_indep_val_preds.npz",
        y_val=y_r_va,
        completion_ratio=rees_va["completion_ratio"].to_numpy(dtype=float),
        p_lr=tab_r["lr"]["p_va"],
        p_lgbm=tab_r["lgbm"]["p_va"],
        p_xgb=tab_r["xgb"]["p_va"],
        p_easp=p_va_easp_r,
        p_ens=p_va_ens_r,
        p_stack=stack_r["p_va_stack"],
        p_lgbm_fullcat=p_lgb_r_fullcat,
        p_lgbm_partcat=p_lgb_r_partcat,
        p_lgbm_cat_unavail=p_lgb_r_unavail_eval,
        p_easp_fullcat=p_easp_r_fullcat,
        p_easp_partcat=p_easp_r_partcat,
        p_easp_cat_unavail=p_easp_r_cat_unavail,
    )

    rees_indep_metrics = {
        "di_logreg_83": {"fit_seconds": tab_r["lr"]["fit_seconds"], **evaluate_full_metrics(y_r_va, tab_r["lr"]["p_va"])},
        "di_lgbm_83": {"fit_seconds": tab_r["lgbm"]["fit_seconds"], **evaluate_full_metrics(y_r_va, tab_r["lgbm"]["p_va"])},
        "di_xgb_83": {"fit_seconds": tab_r["xgb"]["fit_seconds"], **evaluate_full_metrics(y_r_va, tab_r["xgb"]["p_va"])},
        "di_easp_net_83": {"fit_seconds": fit_e_r, **evaluate_full_metrics(y_r_va, p_va_easp_r)},
        "di_ensemble_83": {"fit_seconds": 0.1, **evaluate_full_metrics(y_r_va, p_va_ens_r)},
        "di_stack_oof_lr_83": {"fit_seconds": stack_r["fit_seconds"], "meta_coef": stack_r["meta_coef"], **evaluate_full_metrics(y_r_va, stack_r["p_va_stack"])},
    }

    del rees_tr, rees_va, tr_t_r_behav, va_t_r_behav, tr_t_r_cat, va_t_r_cat

    # =========================================================================
    # 2. RETAILROCKET INDEPENDENT DOMAIN TRAINING (83 CANONICAL) + CATALOGUE
    # =========================================================================
    print("=== PHASE 15 STRATEGY 1: RETAILROCKET INDEPENDENT (83 CANONICAL TRAIN -> VAL) ===", flush=True)
    rr_cat_18 = list(ALL_CATALOGUE_COLS[:18])
    rr_tr = pd.read_parquet(RR_PROC_DIR / "train_rr_features.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols, *rr_cat_18])
    rr_va = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols, *rr_cat_18])

    adapter_rr = DomainInvariantFeatureAdapter(include_clock_shortcuts=True).fit_scaler(rr_tr)
    X_rr_tr_raw = adapter_rr.extract_X(rr_tr)
    X_rr_va_raw = adapter_rr.extract_X(rr_va)
    X_rr_tr_sc = adapter_rr.transform_scaled(rr_tr)
    X_rr_va_sc = adapter_rr.transform_scaled(rr_va)
    y_rr_tr = rr_tr["target"].to_numpy(dtype=int)
    y_rr_va = rr_va["target"].to_numpy(dtype=int)
    joblib.dump(adapter_rr, ckpt_dir / "rr_canonical83_adapter.joblib")

    tab_rr = fit_tabular_models(
        X_rr_tr_raw, X_rr_tr_sc, y_rr_tr, X_rr_va_raw, X_rr_va_sc, y_rr_va,
        num_leaves=63, min_child_samples=100, max_depth_xgb=6, min_child_xgb=80, seed=42,
    )
    joblib.dump(tab_rr["lr"]["model"], ckpt_dir / "rr_di_logreg.joblib")
    joblib.dump(tab_rr["lgbm"]["model"], ckpt_dir / "rr_di_lgbm.joblib")
    joblib.dump(tab_rr["xgb"]["model"], ckpt_dir / "rr_di_xgb.joblib")

    cat_ad_rr = OptionalCatalogueAdapter().fit(rr_tr)
    C_rr_tr_sc, Av_rr_tr = cat_ad_rr.transform(rr_tr, mode="category_only", scaled=True)
    C_rr_va_sc, Av_rr_va = cat_ad_rr.transform(rr_va, mode="category_only", scaled=True)
    C_rr_tr_raw, _ = cat_ad_rr.transform(rr_tr, mode="category_only", scaled=False)
    C_rr_va_raw, _ = cat_ad_rr.transform(rr_va, mode="category_only", scaled=False)
    C_rr_zero = np.zeros_like(C_rr_tr_sc)
    Av_rr_zero = np.zeros_like(Av_rr_tr)
    C_rr_va_zero = np.zeros_like(C_rr_va_sc)
    Av_rr_va_zero = np.zeros_like(Av_rr_va)

    tr_t_rr_behav = load_domain_tensors(RR_PROC_DIR / "train_rr_prefixes.parquet", rr_tr, X_rr_tr_sc, C_rr_zero, Av_rr_zero)
    va_t_rr_behav = load_domain_tensors(RR_PROC_DIR / "val_rr_prefixes.parquet", rr_va, X_rr_va_sc, C_rr_va_zero, Av_rr_va_zero)
    mod_e_rr, p_va_easp_rr, tau_e_rr, fit_e_rr = fit_domain_easp(
        tr_t_rr_behav, va_t_rr_behav, use_catalogue_adapter=False, max_epochs=6, batch_size=1024, seed=42, name="rr_di_easp_behav83"
    )
    torch.save({"state_dict": mod_e_rr.state_dict(), "tau": tau_e_rr, "behav_dim": 83}, ckpt_dir / "rr_di_easp.pt")

    p_va_ens_rr = 0.20 * p_va_easp_rr + 0.40 * tab_rr["lgbm"]["p_va"] + 0.40 * tab_rr["xgb"]["p_va"]
    u_rr = rr_tr["user_id"].to_numpy(dtype=np.int64)
    folds_rr = assign_namespaced_user_folds(["rr"] * len(u_rr), u_rr, n_folds=5)
    stack_rr = fit_5fold_oof_stacker(
        X_rr_tr_raw,
        y_rr_tr,
        folds_rr,
        tr_t_rr_behav,
        tab_rr["lgbm"]["p_va"],
        tab_rr["xgb"]["p_va"],
        p_va_easp_rr,
        rr_tr["prefix_len"].to_numpy(dtype=np.float32),
        rr_va["prefix_len"].to_numpy(dtype=np.float32),
        lgb_best_it=int(tab_rr["lgbm"]["model"].best_iteration_ or 150),
        xgb_best_it=int(tab_rr["xgb"]["model"].best_iteration or 150),
        use_catalogue_adapter=False,
        num_leaves=63, min_child_samples=100, max_depth_xgb=6, min_child_xgb=80, seed=42,
    )
    joblib.dump(stack_rr["meta_lr"], ckpt_dir / "rr_di_stacker_lr.joblib")

    # Catalogue adapter conditions on Retailrocket (category-only available; brand/price unfabricated)
    lgb_cat_rr = lgb.LGBMClassifier(n_estimators=700, num_leaves=63, learning_rate=0.03, min_child_samples=100, subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=1.5, reg_lambda=6.0, metric="None", n_jobs=6, random_state=42, verbose=-1)
    lgb_cat_rr.fit(np.hstack([X_rr_tr_raw, C_rr_tr_raw[:, cat_18_idx]]), y_rr_tr, eval_set=[(np.hstack([X_rr_va_raw, C_rr_va_raw[:, cat_18_idx]]), y_rr_va)], eval_metric=_pr, callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
    p_lgb_rr_cat = lgb_cat_rr.predict_proba(np.hstack([X_rr_va_raw, C_rr_va_raw[:, cat_18_idx]]))[:, 1]
    p_lgb_rr_unavail = lgb_cat_rr.predict_proba(np.hstack([X_rr_va_raw, np.zeros_like(C_rr_va_raw[:, cat_18_idx])]))[:, 1]

    tr_t_rr_cat = load_domain_tensors(RR_PROC_DIR / "train_rr_prefixes.parquet", rr_tr, X_rr_tr_sc, C_rr_tr_sc, Av_rr_tr)
    va_t_rr_cat = load_domain_tensors(RR_PROC_DIR / "val_rr_prefixes.parquet", rr_va, X_rr_va_sc, C_rr_va_sc, Av_rr_va)
    mod_ec_rr, p_easp_rr_cat, tau_ec_rr, _ = fit_domain_easp(
        tr_t_rr_cat, va_t_rr_cat, use_catalogue_adapter=True, max_epochs=6, batch_size=1024, seed=42, name="rr_di_easp_cat18"
    )
    p_easp_rr_unavail = predict_domain_easp(mod_ec_rr, va_t_rr_behav, batch_size=2048, tau=tau_ec_rr)

    np.savez_compressed(
        ckpt_dir / "rr_indep_val_preds.npz",
        y_val=y_rr_va,
        completion_ratio=rr_va["completion_ratio"].to_numpy(dtype=float),
        p_lr=tab_rr["lr"]["p_va"],
        p_lgbm=tab_rr["lgbm"]["p_va"],
        p_xgb=tab_rr["xgb"]["p_va"],
        p_easp=p_va_easp_rr,
        p_ens=p_va_ens_rr,
        p_stack=stack_rr["p_va_stack"],
        p_lgbm_cat=p_lgb_rr_cat,
        p_lgbm_cat_unavail=p_lgb_rr_unavail,
        p_easp_cat=p_easp_rr_cat,
        p_easp_cat_unavail=p_easp_rr_unavail,
    )

    rr_indep_metrics = {
        "di_logreg_83": {"fit_seconds": tab_rr["lr"]["fit_seconds"], **evaluate_full_metrics(y_rr_va, tab_rr["lr"]["p_va"])},
        "di_lgbm_83": {"fit_seconds": tab_rr["lgbm"]["fit_seconds"], **evaluate_full_metrics(y_rr_va, tab_rr["lgbm"]["p_va"])},
        "di_xgb_83": {"fit_seconds": tab_rr["xgb"]["fit_seconds"], **evaluate_full_metrics(y_rr_va, tab_rr["xgb"]["p_va"])},
        "di_easp_net_83": {"fit_seconds": fit_e_rr, **evaluate_full_metrics(y_rr_va, p_va_easp_rr)},
        "di_ensemble_83": {"fit_seconds": 0.1, **evaluate_full_metrics(y_rr_va, p_va_ens_rr)},
        "di_stack_oof_lr_83": {"fit_seconds": stack_rr["fit_seconds"], "meta_coef": stack_rr["meta_coef"], **evaluate_full_metrics(y_rr_va, stack_rr["p_va_stack"])},
    }

    catalogue_report = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "catalogue_dimensions": OptionalCatalogueAdapter.summarize_catalogue_dims(),
        "rees46_catalogue_conditions": {
            "1_behavioural_only_lgbm": evaluate_full_metrics(y_r_va, tab_r["lgbm"]["p_va"]),
            "2_behavioural_plus_full_catalogue_lgbm": evaluate_full_metrics(y_r_va, p_lgb_r_fullcat),
            "3_behavioural_plus_partial_category_lgbm": evaluate_full_metrics(y_r_va, p_lgb_r_partcat),
            "4_fullcat_lgbm_catalogue_unavailable_at_inf": evaluate_full_metrics(y_r_va, p_lgb_r_unavail_eval),
            "1_behavioural_only_easp": evaluate_full_metrics(y_r_va, p_va_easp_r),
            "2_behavioural_plus_full_catalogue_easp_adapter": evaluate_full_metrics(y_r_va, p_easp_r_fullcat),
            "3_behavioural_plus_partial_category_easp_adapter": evaluate_full_metrics(y_r_va, p_easp_r_partcat),
            "4_easp_adapter_catalogue_unavailable_at_inf": evaluate_full_metrics(y_r_va, p_easp_r_cat_unavail),
        },
        "retailrocket_catalogue_conditions": {
            "1_behavioural_only_lgbm": evaluate_full_metrics(y_rr_va, tab_rr["lgbm"]["p_va"]),
            "2_behavioural_plus_local_category_lgbm": evaluate_full_metrics(y_rr_va, p_lgb_rr_cat),
            "3_lgbm_catalogue_unavailable_at_inf": evaluate_full_metrics(y_rr_va, p_lgb_rr_unavail),
            "1_behavioural_only_easp": evaluate_full_metrics(y_rr_va, p_va_easp_rr),
            "2_behavioural_plus_local_category_easp_adapter": evaluate_full_metrics(y_rr_va, p_easp_rr_cat),
            "3_easp_adapter_catalogue_unavailable_at_inf": evaluate_full_metrics(y_rr_va, p_easp_rr_unavail),
        },
    }
    (out_dir / "catalogue_adapter_report.json").write_text(json.dumps(catalogue_report, indent=2), encoding="utf-8")

    # Compare directly against frozen Phase 10 / Phase 14 125-feature & Phase 13 101-feature validation references
    p14_arch = json.loads((PROJECT_ROOT / "results" / "evaluation" / "phase14" / "architecture_ablation_results.json").read_text(encoding="utf-8"))
    comp = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "training_strategy": "Strategy 1: Independent Domain Training on Canonical 83 Features",
        "rees46_independent_83": rees_indep_metrics,
        "retailrocket_independent_83": rr_indep_metrics,
        "phase14_full_schema_validation_reference": {
            "rees46_125": {r["model_id"]: r["metrics"] for r in p14_arch["rees46_architecture_comparison"]},
            "retailrocket_101": {r["model_id"]: r["metrics"] for r in p14_arch["retailrocket_architecture_comparison"]},
        },
    }
    (out_dir / "domain_model_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    return comp, catalogue_report
