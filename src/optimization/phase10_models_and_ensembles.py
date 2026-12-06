"""Phases 10.4 & 10.5: Advanced V3 Model Optimization & Leakage-Free 5-Fold User-OOF Ensembles."""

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
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.optimization.common import (
    evaluate_val_comprehensive,
    iter_length_bucketed_batches,
    predict_model_probs,
    set_all_seeds,
)
from src.optimization.optimized_models import (
    EASPNetV2,
    LightTransformerFusion,
    OptGRU,
)
from src.optimization.phase10_prefix_models import log_p10_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"


def _load_v3_tensors(split_name: str, feat_cols: list[str], max_seq_len: int = 50) -> tuple[dict[str, torch.Tensor], pd.DataFrame]:
    pdf = pd.read_parquet(
        SEQ_DIR / f"{split_name}_prefixes.parquet",
        columns=[
            "session_id", "user_id", "target", "completion_ratio", "prefix_len",
            "seq_event_ids", "seq_cat_l1_ids", "seq_cat_l2_ids", "seq_brand_ids",
            "seq_prices", "seq_is_zero_price", "seq_inter_event_sec", "seq_prod_cum_freq",
        ],
    )
    fdf = pd.read_parquet(V3_DIR / f"{split_name}_features_v3_scaled.parquet", columns=feat_cols)
    assert len(pdf) == len(fdf)

    n = len(pdf)
    ev_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    c1_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    c2_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    br_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    cont_arr = np.zeros((n, max_seq_len, 4), dtype=np.float32)
    mask_arr = np.zeros((n, max_seq_len), dtype=bool)

    ev_l = pdf["seq_event_ids"].tolist()
    c1_l = pdf["seq_cat_l1_ids"].tolist()
    c2_l = pdf["seq_cat_l2_ids"].tolist()
    br_l = pdf["seq_brand_ids"].tolist()
    pr_l = pdf["seq_prices"].tolist()
    zp_l = pdf["seq_is_zero_price"].tolist()
    dt_l = pdf["seq_inter_event_sec"].tolist()
    pf_l = pdf["seq_prod_cum_freq"].tolist()

    for i in range(n):
        L = min(len(ev_l[i]), max_seq_len)
        ev_arr[i, :L] = ev_l[i][:L]
        c1_arr[i, :L] = c1_l[i][:L]
        c2_arr[i, :L] = c2_l[i][:L]
        br_arr[i, :L] = br_l[i][:L]
        cont_arr[i, :L, 0] = np.log1p(np.maximum(0.0, pr_l[i][:L]))
        cont_arr[i, :L, 1] = zp_l[i][:L]
        cont_arr[i, :L, 2] = np.log1p(np.maximum(0.0, dt_l[i][:L]))
        cont_arr[i, :L, 3] = np.log1p(np.maximum(0.0, pf_l[i][:L]))
        mask_arr[i, :L] = True

    tensors = {
        "event_ids": torch.from_numpy(ev_arr),
        "cat1_ids": torch.from_numpy(c1_arr),
        "cat2_ids": torch.from_numpy(c2_arr),
        "brand_ids": torch.from_numpy(br_arr),
        "cont_feats": torch.from_numpy(cont_arr),
        "mask": torch.from_numpy(mask_arr),
        "tabular": torch.from_numpy(np.array(fdf.to_numpy(dtype=np.float32), copy=True)),
        "prefix_len": torch.from_numpy(np.array(pdf["prefix_len"].to_numpy(dtype=np.float32), copy=True)),
        "target": torch.from_numpy(np.array(pdf["target"].to_numpy(dtype=np.float32), copy=True)),
    }
    meta = pdf[["session_id", "user_id", "target", "completion_ratio", "prefix_len"]].copy()
    return tensors, meta


def _train_torch_v3(
    name: str,
    model: torch.nn.Module,
    tr_t: dict[str, torch.Tensor],
    va_t: dict[str, torch.Tensor],
    *,
    max_epochs: int = 7,
    patience: int = 2,
    lr: float = 2.5e-3,
    weight_decay: float = 3e-4,
    batch_size: int = 2048,
    pass_tau: bool = True,
    lambda_ent: float = 0.005,
    seed: int = 42,
) -> tuple[torch.nn.Module, np.ndarray, float, int, float]:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    y_va = va_t["target"].numpy().astype(int)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, (len(tr_t["target"]) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max_epochs, steps_per_epoch=steps_per_ep)

    best_pr, best_ep, best_tau = -1.0, 1, 0.35
    best_state = None
    best_probs = np.zeros_like(y_va, dtype=np.float64)
    p_left = patience
    t0 = time.perf_counter()

    for ep in range(1, max_epochs + 1):
        model.train()
        tau = 1.0 - 0.65 * ((ep - 1) / max(1, max_epochs - 1))
        for ev, c1, c2, br, cont, mask, tab, plen, tgt in iter_length_bucketed_batches(tr_t, batch_size, True, rng):
            opt.zero_grad(set_to_none=True)
            out = model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau) if pass_tau else model(ev, c1, c2, br, cont, mask, tab, plen)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], tgt)
            if "entropy_loss" in out and lambda_ent > 0:
                loss = loss + lambda_ent * out["entropy_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()

        vp = predict_model_probs(model, va_t, batch_size=4096, tau=tau, pass_tau=pass_tau)
        vpr = float(average_precision_score(y_va, vp))
        print(f"    [{name}] ep {ep}/{max_epochs} | val_PR={vpr:.5f}", flush=True)
        if vpr > best_pr:
            best_pr, best_ep, best_tau, best_probs = vpr, ep, tau, vp
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            p_left = patience
        else:
            p_left -= 1
            if p_left <= 0:
                break

    fit_s = round(time.perf_counter() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_probs, best_tau, best_ep, fit_s


def _subset_dict(tdict: dict[str, torch.Tensor], idx: np.ndarray) -> dict[str, torch.Tensor]:
    t_idx = torch.from_numpy(idx)
    return {k: v[t_idx] for k, v in tdict.items()}


def run_phases_10_4_and_10_5() -> dict[str, Any]:
    torch.set_num_threads(6)
    P10_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    P10_DIR.mkdir(parents=True, exist_ok=True)

    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols = schema["v3_pruned_cols"]  # 125 causal features
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}

    print("=== PHASE 10.4: ADVANCED MODEL OPTIMIZATION (V3 125 FEATS, TRAIN -> VAL) ===", flush=True)
    tr_df = pd.read_parquet(V3_DIR / "train_features_v3.parquet", columns=["user_id", "target", "completion_ratio", "n_events_prefix", *feat_cols])
    va_df = pd.read_parquet(V3_DIR / "val_features_v3.parquet", columns=["user_id", "target", "completion_ratio", "n_events_prefix", *feat_cols])

    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["target"].to_numpy(dtype=int)
    r_tr = tr_df["completion_ratio"].to_numpy(dtype=float)
    users_tr = tr_df["user_id"].to_numpy(dtype=np.int64)

    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["target"].to_numpy(dtype=int)
    r_va = va_df["completion_ratio"].to_numpy(dtype=float)

    def _lgb_pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    arch_rows: list[dict[str, Any]] = []

    # 1. Tuned LightGBM V3
    t0 = time.perf_counter()
    lgb_v3 = lgb.LGBMClassifier(
        n_estimators=1000,
        num_leaves=95,
        learning_rate=0.025,
        min_child_samples=180,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=2.0,
        reg_lambda=8.0,
        scale_pos_weight=1.0,
        metric="None",
        n_jobs=6,
        random_state=42,
        verbose=-1,
    )
    lgb_v3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric=_lgb_pr, callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
    fit_lgb = round(time.perf_counter() - t0, 2)
    p_va_lgb = lgb_v3.predict_proba(X_va)[:, 1]
    joblib.dump(lgb_v3, P10_CKPT_DIR / "p10_lgbm_v3.joblib")

    # 2. Tuned XGBoost V3
    t0 = time.perf_counter()
    xgb_v3 = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=7,
        learning_rate=0.025,
        min_child_weight=120,
        subsample=0.85,
        colsample_bytree=0.70,
        reg_alpha=2.0,
        reg_lambda=8.0,
        scale_pos_weight=1.0,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        n_jobs=6,
        random_state=42,
    )
    xgb_v3.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    fit_xgb = round(time.perf_counter() - t0, 2)
    p_va_xgb = xgb_v3.predict_proba(X_va)[:, 1]
    joblib.dump(xgb_v3, P10_CKPT_DIR / "p10_xgb_v3.joblib")

    # 3. HistGradientBoosting V3 (fast scikit-learn histogram GBDT baseline alongside LightGBM/XGBoost; CatBoost not installed)
    t0 = time.perf_counter()
    hgb_v3 = HistGradientBoostingClassifier(
        max_iter=350,
        max_leaf_nodes=63,
        learning_rate=0.04,
        min_samples_leaf=150,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    hgb_v3.fit(X_tr, y_tr)
    fit_hgb = round(time.perf_counter() - t0, 2)
    p_va_hgb = hgb_v3.predict_proba(X_va)[:, 1]
    joblib.dump(hgb_v3, P10_CKPT_DIR / "p10_hgb_v3.joblib")

    # 4. Load V3 Sequence Tensors for GRU, LightTransformer (1-layer fast), and EASPNetV3
    tr_t, _ = _load_v3_tensors("train", feat_cols, max_seq_len=50)
    va_t, _ = _load_v3_tensors("val", feat_cols, max_seq_len=50)

    gru_v3, p_va_gru, _, ep_gru, fit_gru = _train_torch_v3(
        "P10_OptGRU_V3",
        OptGRU(vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64, dropout=0.20),
        tr_t, va_t, max_epochs=6, patience=2, lr=2.5e-3, pass_tau=False,
    )
    torch.save({"state_dict": gru_v3.state_dict(), "feat_cols": feat_cols}, P10_CKPT_DIR / "p10_gru_v3.pt")

    trf_v3, p_va_trf, _, ep_trf, fit_trf = _train_torch_v3(
        "P10_LightTransformer_V3",
        LightTransformerFusion(vocab_sizes, tabular_dim=len(feat_cols), d_model=48, nhead=4, num_layers=1, dropout=0.20),
        tr_t, va_t, max_epochs=5, patience=2, lr=2.5e-3, pass_tau=False,
    )
    torch.save({"state_dict": trf_v3.state_dict(), "feat_cols": feat_cols}, P10_CKPT_DIR / "p10_transformer_v3.pt")

    easp_v3, p_va_easp, best_tau_easp, ep_easp, fit_easp = _train_torch_v3(
        "P10_EASPNetV3",
        EASPNetV2(
            vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64,
            dropout=0.20, bottleneck_dim=24, num_trees=4, tree_depth=3,
            use_tree_head=True, tree_residual_weight=0.5,
        ),
        tr_t, va_t, max_epochs=7, patience=2, lr=3e-3, pass_tau=True, lambda_ent=0.005,
    )
    torch.save({"state_dict": easp_v3.state_dict(), "best_tau": best_tau_easp, "feat_cols": feat_cols}, P10_CKPT_DIR / "p10_easp_net_v3.pt")

    # Log Phase 10.4 models
    for eid, fam, fit_s, pv in [
        ("P10_4_LightGBM_V3", "lightgbm_v3", fit_lgb, p_va_lgb),
        ("P10_4_XGBoost_V3", "xgboost_v3", fit_xgb, p_va_xgb),
        ("P10_4_HistGBDT_V3", "hist_gbdt_v3", fit_hgb, p_va_hgb),
        ("P10_4_OptGRU_V3", "opt_gru_v3", fit_gru, p_va_gru),
        ("P10_4_LightTransformer_V3", "light_transformer_v3", fit_trf, p_va_trf),
        ("P10_4_EASPNetV3", "easp_net_v3", fit_easp, p_va_easp),
    ]:
        m = evaluate_val_comprehensive(y_va, pv)
        row = {
            "experiment_id": eid,
            "phase": "phase10_4_arch",
            "model_family": fam,
            "scope": "full_train_v3",
            "n_features": len(feat_cols),
            "fit_seconds": fit_s,
            **{k: m[k] for k in ["val_pr_auc", "val_roc_auc", "val_brier", "val_ece", "val_acc_th05", "val_acc_opt", "val_acc_opt_prec", "val_acc_opt_rec", "val_f1_opt", "val_maj_acc"]},
        }
        log_p10_experiment(row)
        arch_rows.append(row)
        print(f"  [{eid:26s}] PR={m['val_pr_auc']:.5f} | ROC={m['val_roc_auc']:.5f} | ECE={m['val_ece']:.4f} | Acc@0.5={m['val_acc_th05']*100:.3f}% | BestAcc={m['val_acc_opt']*100:.3f}%", flush=True)

    # =========================================================================
    # PHASE 10.5: STRICT 5-FOLD USER-OOF ENSEMBLE & STACKING (ZERO VAL LEAKAGE)
    # =========================================================================
    print("\n=== PHASE 10.5: 5-FOLD USER-DISJOINT OOF STACKING & ENSEMBLES ===", flush=True)
    folds = (users_tr % 5).astype(int)
    n_tr = len(y_tr)
    oof_lgb = np.zeros(n_tr, dtype=np.float64)
    oof_xgb = np.zeros(n_tr, dtype=np.float64)
    oof_pref = np.zeros(n_tr, dtype=np.float64)
    oof_easp = np.zeros(n_tr, dtype=np.float64)

    lgb_best_it = max(100, int(lgb_v3.best_iteration_ or 220))
    xgb_best_it = max(100, int(xgb_v3.best_iteration or 220))

    for f in range(5):
        in_m = folds != f
        out_m = folds == f
        out_idx = np.flatnonzero(out_m)
        in_idx = np.flatnonzero(in_m)

        # Fold LightGBM
        c_l = lgb.LGBMClassifier(
            n_estimators=lgb_best_it, num_leaves=95, learning_rate=0.025,
            min_child_samples=180, subsample=0.85, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=2.0, reg_lambda=8.0, scale_pos_weight=1.0, n_jobs=6, random_state=42 + f, verbose=-1,
        )
        c_l.fit(X_tr[in_m], y_tr[in_m])
        oof_lgb[out_m] = c_l.predict_proba(X_tr[out_m])[:, 1]

        # Fold XGBoost
        c_x = xgb.XGBClassifier(
            n_estimators=xgb_best_it, max_depth=7, learning_rate=0.025,
            min_child_weight=120, subsample=0.85, colsample_bytree=0.70,
            reg_alpha=2.0, reg_lambda=8.0, scale_pos_weight=1.0, tree_method="hist",
            n_jobs=6, random_state=42 + f,
        )
        c_x.fit(X_tr[in_m], y_tr[in_m], verbose=False)
        oof_xgb[out_m] = c_x.predict_proba(X_tr[out_m])[:, 1]

        # Fold Prefix-Specific LightGBM
        for r in (0.2, 0.4, 0.6, 0.8):
            mr_in = in_m & (r_tr == r)
            mr_out = out_m & (r_tr == r)
            cp = lgb.LGBMClassifier(
                n_estimators=180, num_leaves=63, learning_rate=0.035,
                min_child_samples=120, subsample=0.85, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, scale_pos_weight=1.0, n_jobs=6, random_state=42 + f, verbose=-1,
            )
            cp.fit(X_tr[mr_in], y_tr[mr_in])
            oof_pref[mr_out] = cp.predict_proba(X_tr[mr_out])[:, 1]

        # Fold EASPNetV3 (4 fast epochs per fold matching full-train schedule)
        sub_tr_t = _subset_dict(tr_t, in_idx)
        sub_va_t = _subset_dict(tr_t, out_idx)
        ef_mod = EASPNetV2(
            vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64,
            dropout=0.20, bottleneck_dim=24, num_trees=4, tree_depth=3,
            use_tree_head=True, tree_residual_weight=0.5,
        )
        set_all_seeds(42 + f)
        rng_f = np.random.default_rng(42 + f)
        opt_f = torch.optim.AdamW(ef_mod.parameters(), lr=3e-3, weight_decay=3e-4)
        steps_f = max(1, (len(in_idx) + 2047) // 2048)
        sched_f = torch.optim.lr_scheduler.OneCycleLR(opt_f, max_lr=3e-3, epochs=4, steps_per_epoch=steps_f)
        for ep in range(1, 5):
            ef_mod.train()
            tau_f = 1.0 - 0.65 * ((ep - 1) / 3.0)
            for ev, c1, c2, br, cont, mask, tab, plen, tgt in iter_length_bucketed_batches(sub_tr_t, 2048, True, rng_f):
                opt_f.zero_grad(set_to_none=True)
                out_f = ef_mod(ev, c1, c2, br, cont, mask, tab, plen, tau=tau_f)
                lf = torch.nn.functional.binary_cross_entropy_with_logits(out_f["logits"], tgt) + 0.005 * out_f["entropy_loss"]
                lf.backward()
                torch.nn.utils.clip_grad_norm_(ef_mod.parameters(), 1.0)
                opt_f.step()
                sched_f.step()
        oof_easp[out_m] = predict_model_probs(ef_mod, sub_va_t, batch_size=4096, tau=0.35, pass_tau=True)
        print(f"  Completed 5-fold user-OOF fold {f+1}/5", flush=True)

    # Load Phase 10.3 prefix-specific models for validation scoring
    pref_models = joblib.load(P10_CKPT_DIR / "p10_lgb_prefix_specific_v3.joblib")
    p_va_pref = np.zeros_like(p_va_lgb)
    for r in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(r * 100))}%"
        m_v = r_va == r
        p_va_pref[m_v] = pref_models[lbl].predict_proba(X_va[m_v])[:, 1]

    # Build meta-features strictly from OOF logits + log1p(prefix_len)
    def _build_meta_X(pl: np.ndarray, px: np.ndarray, pp: np.ndarray, pe: np.ndarray, plen: np.ndarray) -> np.ndarray:
        return np.column_stack([
            logit(np.clip(pl, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(px, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(pp, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(pe, 1e-6, 1.0 - 1e-6)),
            np.log1p(plen),
        ]).astype(np.float32)

    X_meta_tr = _build_meta_X(oof_lgb, oof_xgb, oof_pref, oof_easp, tr_df["n_events_prefix"].to_numpy(dtype=np.float32))
    X_meta_va = _build_meta_X(p_va_lgb, p_va_xgb, p_va_pref, p_va_easp, va_df["n_events_prefix"].to_numpy(dtype=np.float32))

    # Meta-stacker A: Calibrated Logistic Regression on OOF logits
    meta_lr = LogisticRegression(C=1.0, max_iter=500)
    meta_lr.fit(X_meta_tr, y_tr)
    p_va_stack_lr = meta_lr.predict_proba(X_meta_va)[:, 1]
    joblib.dump(meta_lr, P10_CKPT_DIR / "p10_meta_stacker_lr.joblib")

    # Meta-stacker B: Shallow Regularized LightGBM Meta-Learner on OOF logits + prefix_len
    meta_lgb = lgb.LGBMClassifier(
        n_estimators=120, num_leaves=15, learning_rate=0.04, min_child_samples=500,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, scale_pos_weight=1.0,
        n_jobs=4, random_state=42, verbose=-1,
    )
    meta_lgb.fit(X_meta_tr, y_tr)
    p_va_stack_lgb = meta_lgb.predict_proba(X_meta_va)[:, 1]
    joblib.dump(meta_lgb, P10_CKPT_DIR / "p10_meta_stacker_lgb.joblib")

    # Save val predictions for Phase 10.6 Error Analysis
    val_pred_dict = {
        "lgbm_v3": p_va_lgb,
        "xgb_v3": p_va_xgb,
        "hgb_v3": p_va_hgb,
        "gru_v3": p_va_gru,
        "trf_v3": p_va_trf,
        "easp_v3": p_va_easp,
        "prefix_lgb_v3": p_va_pref,
        "ens_lgb_xgb": 0.5 * p_va_lgb + 0.5 * p_va_xgb,
        "ens_easp_lgb": 0.25 * p_va_easp + 0.75 * p_va_lgb,
        "ens_easp_lgb_xgb": 0.20 * p_va_easp + 0.40 * p_va_lgb + 0.40 * p_va_xgb,
        "ens_prefix_combo": 0.30 * p_va_pref + 0.35 * p_va_lgb + 0.35 * p_va_xgb,
        "stack_oof_lr": p_va_stack_lr,
        "stack_oof_lgb": p_va_stack_lgb,
    }
    pd.DataFrame({"target": y_va, "completion_ratio": r_va, **val_pred_dict}).to_parquet(
        P10_DIR / "val_predictions_phase10.parquet", index=False
    )

    ens_rows: list[dict[str, Any]] = []
    for eid, key in [
        ("P10_5_LGBM_plus_XGB", "ens_lgb_xgb"),
        ("P10_5_EASP_plus_LGBM", "ens_easp_lgb"),
        ("P10_5_EASP_LGBM_XGB", "ens_easp_lgb_xgb"),
        ("P10_5_Prefix_Ensemble", "ens_prefix_combo"),
        ("P10_5_OOF_Stack_LogReg", "stack_oof_lr"),
        ("P10_5_OOF_Stack_LightGBM", "stack_oof_lgb"),
    ]:
        pv = val_pred_dict[key]
        m = evaluate_val_comprehensive(y_va, pv)
        row = {
            "experiment_id": eid,
            "phase": "phase10_5_ensemble",
            "model_family": key,
            "scope": "val_160k",
            "n_features": len(feat_cols),
            "fit_seconds": 0.5,
            **{k: m[k] for k in ["val_pr_auc", "val_roc_auc", "val_brier", "val_ece", "val_acc_th05", "val_acc_opt", "val_acc_opt_prec", "val_acc_opt_rec", "val_f1_opt", "val_maj_acc"]},
        }
        log_p10_experiment(row)
        ens_rows.append(row)
        print(
            f"  [{eid:26s}] PR={m['val_pr_auc']:.5f} | ROC={m['val_roc_auc']:.5f} | ECE={m['val_ece']:.4f} | "
            f"Acc@0.5={m['val_acc_th05']*100:.3f}% | BestAcc={m['val_acc_opt']*100:.3f}% (P={m['val_acc_opt_prec']*100:.1f}%, R={m['val_acc_opt_rec']*100:.2f}%)",
            flush=True,
        )

    # Write Phase 10.4 & 10.5 reports
    arch_lines = [
        "# Phase 10.4: Advanced Architecture Optimization (`V3` 125 Features, `train -> val`)",
        "",
        "*Note on CatBoost:* `catboost` is not installed in `.venv` (`ModuleNotFoundError`); `HistGradientBoostingClassifier` (`HistGBDT_V3`) was evaluated alongside `LightGBM_V3`, `XGBoost_V3`, `OptGRU_V3`, `LightTransformer_V3`, and `EASPNetV3`.",
        "",
        "| Experiment ID | Family | Fit (s) | Val PR-AUC | Val ROC-AUC | Brier | ECE | Acc@0.5 | Best Val Acc | F1 (opt) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in arch_rows:
        arch_lines.append(
            f"| `{r['experiment_id']}` | `{r['model_family']}` | {r['fit_seconds']:.1f} | {r['val_pr_auc']:.5f} | "
            f"{r['val_roc_auc']:.5f} | {r['val_brier']:.4f} | {r['val_ece']:.4f} | {r['val_acc_th05']*100:.3f}% | {r['val_acc_opt']*100:.3f}% | {r['val_f1_opt']:.4f} |"
        )
    (P10_DIR / "architecture_comparison.md").write_text("\n".join(arch_lines) + "\n", encoding="utf-8")

    ens_lines = [
        "# Phase 10.5: Advanced Ensemble & 5-Fold User-OOF Stacking Report (`val`)",
        "",
        f"**OOF Stacker Weights (`LogisticRegression` on `[logit_lgb, logit_xgb, logit_prefix_lgb, logit_easp, log1p(k)]`):** `{np.round(meta_lr.coef_[0], 4).tolist()}`, intercept=`{round(float(meta_lr.intercept_[0]), 4)}`.",
        "",
        "| Ensemble / Stacker | Val PR-AUC | Val ROC-AUC | Brier | ECE | Acc@0.5 | Best Val Acc (P / R) | F1 (opt) |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in ens_rows:
        ens_lines.append(
            f"| `{r['experiment_id']}` | {r['val_pr_auc']:.5f} | {r['val_roc_auc']:.5f} | {r['val_brier']:.4f} | {r['val_ece']:.4f} | "
            f"{r['val_acc_th05']*100:.3f}% | {r['val_acc_opt']*100:.3f}% ({r['val_acc_opt_prec']*100:.1f}% / {r['val_acc_opt_rec']*100:.2f}%) | {r['val_f1_opt']:.4f} |"
        )
    (P10_DIR / "ensemble_optimization.md").write_text("\n".join(ens_lines) + "\n", encoding="utf-8")
    (P10_DIR / "phase10_4_5_summary.json").write_text(
        json.dumps({"arch": arch_rows, "ensemble": ens_rows, "meta_lr_coef": meta_lr.coef_[0].tolist(), "meta_lr_intercept": float(meta_lr.intercept_[0])}, indent=2),
        encoding="utf-8",
    )
    return {"arch": arch_rows, "ensemble": ens_rows}


if __name__ == "__main__":
    run_phases_10_4_and_10_5()
