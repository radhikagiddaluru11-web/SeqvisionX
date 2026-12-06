"""Phase 13 Experiment B: Bidirectional Common-Subspace Zero-Shot Transfer & Retailrocket Native Replication."""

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
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler

from src.optimization.common import (
    compute_ece,
    evaluate_val_comprehensive,
    iter_length_bucketed_batches,
    predict_model_probs,
    set_all_seeds,
)
from src.optimization.optimized_models import EASPNetV2


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, th: float) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    pred = (p >= float(th)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    maj = float(max(y.mean(), 1.0 - y.mean()))
    acc = float(accuracy_score(y, pred))
    return {
        "threshold": round(float(th), 6),
        "accuracy": round(acc, 6),
        "majority_baseline": round(maj, 6),
        "acc_gain_vs_majority": round(acc - maj, 6),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 6),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "predicted_positive_rate": round(float(pred.mean()), 6),
    }


def eval_test_suite(
    y_test: np.ndarray,
    p_test: np.ndarray,
    val_metrics: dict[str, Any],
    ratios: np.ndarray | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_test, dtype=int)
    p = np.clip(np.asarray(p_test, dtype=float), 1e-6, 1.0 - 1e-6)
    maj = float(max(y.mean(), 1.0 - y.mean()))
    res = {
        "n_samples": int(len(y)),
        "positive_rate": round(float(y.mean()), 6),
        "majority_baseline_acc": round(maj, 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "pr_auc_lift": round(float(average_precision_score(y, p) / max(y.mean(), 1e-9)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "brier": round(float(brier_score_loss(y, p)), 6),
        "ece": compute_ece(y, p),
        "logloss": round(float(log_loss(y, p)), 6),
        "mean_pred_prob": round(float(p.mean()), 6),
        "at_th_05": eval_at_threshold(y, p, 0.5),
        "at_val_acc_opt_th": eval_at_threshold(y, p, val_metrics["val_acc_opt_th"]),
        "at_val_f1_opt_th": eval_at_threshold(y, p, val_metrics["val_f1_opt_th"]),
    }
    if ratios is not None:
        by_stage: dict[str, Any] = {}
        for r in (0.2, 0.4, 0.6, 0.8):
            m = np.isclose(ratios, r)
            if m.sum() > 0 and y[m].sum() > 0:
                lbl = f"{int(round(r * 100))}%"
                by_stage[lbl] = {
                    "n": int(m.sum()),
                    "pos_rate": round(float(y[m].mean()), 6),
                    "pr_auc": round(float(average_precision_score(y[m], p[m])), 6),
                    "roc_auc": round(float(roc_auc_score(y[m], p[m])), 6),
                    "brier": round(float(brier_score_loss(y[m], p[m])), 6),
                    "f1_at_val_f1_th": eval_at_threshold(y[m], p[m], val_metrics["val_f1_opt_th"])["f1"],
                    "acc_at_val_acc_th": eval_at_threshold(y[m], p[m], val_metrics["val_acc_opt_th"])["accuracy"],
                }
        res["by_prefix_stage"] = by_stage
    return res


def _load_rr_tensors(
    split_name: str,
    rr_dir: Path,
    feat_cols: list[str],
    max_seq_len: int = 50,
) -> tuple[dict[str, torch.Tensor], pd.DataFrame]:
    pdf = pd.read_parquet(
        rr_dir / f"{split_name}_rr_prefixes.parquet",
        columns=[
            "session_id", "user_id", "target", "completion_ratio", "prefix_len",
            "seq_event_ids", "seq_cat_l1_ids", "seq_cat_l2_ids",
            "seq_inter_event_sec", "seq_prod_cum_freq",
        ],
    )
    fdf = pd.read_parquet(rr_dir / f"{split_name}_rr_features_scaled.parquet", columns=feat_cols)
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
    dt_l = pdf["seq_inter_event_sec"].tolist()
    pf_l = pdf["seq_prod_cum_freq"].tolist()

    for i in range(n):
        L = min(len(ev_l[i]), max_seq_len)
        ev_arr[i, :L] = ev_l[i][:L]
        c1_arr[i, :L] = c1_l[i][:L]
        c2_arr[i, :L] = c2_l[i][:L]
        # brand absent & price unverified: cont channels 0,1 fixed to [0.0, 1.0] (zero price indicator)
        cont_arr[i, :L, 0] = 0.0
        cont_arr[i, :L, 1] = 1.0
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


def _train_easp_rr(
    vocab_sizes: dict[str, int],
    tabular_dim: int,
    tr_t: dict[str, torch.Tensor],
    va_t: dict[str, torch.Tensor],
    *,
    max_epochs: int = 8,
    patience: int = 2,
    lr: float = 2.5e-3,
    batch_size: int = 1024,
    seed: int = 42,
    name: str = "rr_easp",
) -> tuple[EASPNetV2, np.ndarray, float, int, float]:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    y_va = va_t["target"].numpy().astype(int)
    model = EASPNetV2(
        vocab_sizes=vocab_sizes,
        tabular_dim=tabular_dim,
        d_model=64,
        hidden_dim=64,
        num_layers=1,
        dropout=0.20,
        max_seq_len=50,
        bottleneck_dim=24,
        num_trees=4,
        tree_depth=3,
        use_tree_head=True,
        tree_residual_weight=0.5,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    steps = max(1, (len(tr_t["target"]) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max_epochs, steps_per_epoch=steps)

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
            out = model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], tgt) + 0.005 * out["entropy_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        vp = predict_model_probs(model, va_t, batch_size=2048, tau=tau, pass_tau=True)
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


def _fit_lgb_subspace(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, seed: int = 42) -> lgb.LGBMClassifier:
    def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    clf = lgb.LGBMClassifier(
        n_estimators=800,
        num_leaves=63,
        learning_rate=0.03,
        min_child_samples=150,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.5,
        reg_lambda=6.0,
        scale_pos_weight=1.0,
        metric="None",
        n_jobs=6,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric=_pr, callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
    return clf


def run_cross_domain_experiments(
    rr_proc_dir: Path = RR_PROC_DIR,
    rees_v3_dir: Path = REES_V3_DIR,
    ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = CROSS_OUT_DIR,
) -> dict[str, Any]:
    torch.set_num_threads(6)
    set_all_seeds(42)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    schema = json.loads((rr_proc_dir / "rr_feature_schema.json").read_text(encoding="utf-8"))
    common_cols: list[str] = schema["common_cols"]
    rr_native_cols: list[str] = schema["rr_native_cols"]

    # Load REES46 common subspace splits
    print("=== PHASE 13 EXPERIMENT B1: BIDIRECTIONAL COMMON-SUBSPACE TRANSFER ===", flush=True)
    rees_tr = pd.read_parquet(rees_v3_dir / "train_features_v3.parquet", columns=["target", "completion_ratio", *common_cols])
    rees_va = pd.read_parquet(rees_v3_dir / "val_features_v3.parquet", columns=["target", "completion_ratio", *common_cols])
    rees_te = pd.read_parquet(rees_v3_dir / "test_clean_features_v3.parquet", columns=["target", "completion_ratio", *common_cols])

    # Load Retailrocket unscaled features (train/val/test)
    rr_tr = pd.read_parquet(rr_proc_dir / "train_rr_features.parquet")
    rr_va = pd.read_parquet(rr_proc_dir / "val_rr_features.parquet")
    rr_te = pd.read_parquet(rr_proc_dir / "test_rr_features.parquet")

    X_rees_tr_c = rees_tr[common_cols].to_numpy(dtype=np.float32)
    y_rees_tr = rees_tr["target"].to_numpy(dtype=int)
    X_rees_va_c = rees_va[common_cols].to_numpy(dtype=np.float32)
    y_rees_va = rees_va["target"].to_numpy(dtype=int)
    X_rees_te_c = rees_te[common_cols].to_numpy(dtype=np.float32)
    y_rees_te = rees_te["target"].to_numpy(dtype=int)
    r_rees_te = rees_te["completion_ratio"].to_numpy(dtype=float)

    X_rr_tr_c = rr_tr[common_cols].to_numpy(dtype=np.float32)
    y_rr_tr = rr_tr["target"].to_numpy(dtype=int)
    X_rr_va_c = rr_va[common_cols].to_numpy(dtype=np.float32)
    y_rr_va = rr_va["target"].to_numpy(dtype=int)
    X_rr_te_c = rr_te[common_cols].to_numpy(dtype=np.float32)
    y_rr_te = rr_te["target"].to_numpy(dtype=int)
    r_rr_te = rr_te["completion_ratio"].to_numpy(dtype=float)

    # B1a: REES46 train -> val (83 common cols) => zero-shot on Retailrocket test
    sc_rees_c = RobustScaler().fit(X_rees_tr_c)
    lr_rees_c = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    lr_rees_c.fit(np.clip(sc_rees_c.transform(X_rees_tr_c), -20.0, 20.0), y_rees_tr)
    p_rees_va_lr = lr_rees_c.predict_proba(np.clip(sc_rees_c.transform(X_rees_va_c), -20.0, 20.0))[:, 1]
    vm_rees_lr = evaluate_val_comprehensive(y_rees_va, p_rees_va_lr)

    lgb_rees_c = _fit_lgb_subspace(X_rees_tr_c, y_rees_tr, X_rees_va_c, y_rees_va, seed=42)
    p_rees_va_lgb = lgb_rees_c.predict_proba(X_rees_va_c)[:, 1]
    vm_rees_lgb = evaluate_val_comprehensive(y_rees_va, p_rees_va_lgb)
    joblib.dump(lgb_rees_c, ckpt_dir / "b1_rees_common83_lgbm.joblib")
    joblib.dump({"scaler": sc_rees_c, "lr": lr_rees_c}, ckpt_dir / "b1_rees_common83_lr.joblib")

    p_b1_rees2rr_lr = lr_rees_c.predict_proba(np.clip(sc_rees_c.transform(X_rr_te_c), -20.0, 20.0))[:, 1]
    p_b1_rees2rr_lgb = lgb_rees_c.predict_proba(X_rr_te_c)[:, 1]
    p_b1_rees_in_lr = lr_rees_c.predict_proba(np.clip(sc_rees_c.transform(X_rees_te_c), -20.0, 20.0))[:, 1]
    p_b1_rees_in_lgb = lgb_rees_c.predict_proba(X_rees_te_c)[:, 1]

    # B1b: Retailrocket train -> val (83 common cols) => zero-shot on REES46 test_clean
    sc_rr_c = RobustScaler().fit(X_rr_tr_c)
    lr_rr_c = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    lr_rr_c.fit(np.clip(sc_rr_c.transform(X_rr_tr_c), -20.0, 20.0), y_rr_tr)
    p_rr_va_lr_c = lr_rr_c.predict_proba(np.clip(sc_rr_c.transform(X_rr_va_c), -20.0, 20.0))[:, 1]
    vm_rr_lr_c = evaluate_val_comprehensive(y_rr_va, p_rr_va_lr_c)

    lgb_rr_c = _fit_lgb_subspace(X_rr_tr_c, y_rr_tr, X_rr_va_c, y_rr_va, seed=42)
    p_rr_va_lgb_c = lgb_rr_c.predict_proba(X_rr_va_c)[:, 1]
    vm_rr_lgb_c = evaluate_val_comprehensive(y_rr_va, p_rr_va_lgb_c)
    joblib.dump(lgb_rr_c, ckpt_dir / "b1_rr_common83_lgbm.joblib")
    joblib.dump({"scaler": sc_rr_c, "lr": lr_rr_c}, ckpt_dir / "b1_rr_common83_lr.joblib")

    p_b1_rr2rees_lr = lr_rr_c.predict_proba(np.clip(sc_rr_c.transform(X_rees_te_c), -20.0, 20.0))[:, 1]
    p_b1_rr2rees_lgb = lgb_rr_c.predict_proba(X_rees_te_c)[:, 1]
    p_b1_rr_in_lr = lr_rr_c.predict_proba(np.clip(sc_rr_c.transform(X_rr_te_c), -20.0, 20.0))[:, 1]
    p_b1_rr_in_lgb = lgb_rr_c.predict_proba(X_rr_te_c)[:, 1]

    b1_results = {
        "n_common_features": len(common_cols),
        "rees46_to_retailrocket_zeroshot": {
            "logreg": {
                "source_val": vm_rees_lr,
                "source_test_clean": eval_test_suite(y_rees_te, p_b1_rees_in_lr, vm_rees_lr, r_rees_te),
                "target_retailrocket_test": eval_test_suite(y_rr_te, p_b1_rees2rr_lr, vm_rees_lr, r_rr_te),
            },
            "lgbm": {
                "source_val": vm_rees_lgb,
                "source_test_clean": eval_test_suite(y_rees_te, p_b1_rees_in_lgb, vm_rees_lgb, r_rees_te),
                "target_retailrocket_test": eval_test_suite(y_rr_te, p_b1_rees2rr_lgb, vm_rees_lgb, r_rr_te),
            },
        },
        "retailrocket_to_rees46_zeroshot": {
            "logreg": {
                "source_val": vm_rr_lr_c,
                "source_retailrocket_test": eval_test_suite(y_rr_te, p_b1_rr_in_lr, vm_rr_lr_c, r_rr_te),
                "target_rees46_test_clean": eval_test_suite(y_rees_te, p_b1_rr2rees_lr, vm_rr_lr_c, r_rees_te),
            },
            "lgbm": {
                "source_val": vm_rr_lgb_c,
                "source_retailrocket_test": eval_test_suite(y_rr_te, p_b1_rr_in_lgb, vm_rr_lgb_c, r_rr_te),
                "target_rees46_test_clean": eval_test_suite(y_rees_te, p_b1_rr2rees_lgb, vm_rr_lgb_c, r_rees_te),
            },
        },
    }

    del rees_tr, rees_va, rees_te, X_rees_tr_c, X_rees_va_c, X_rees_te_c

    # =========================================================================
    # EXPERIMENT B2: EXTERNAL-DOMAIN ARCHITECTURE REPLICATION (101 NATIVE FEATS)
    # =========================================================================
    print("=== PHASE 13 EXPERIMENT B2: RETAILROCKET NATIVE ARCHITECTURE REPLICATION ===", flush=True)
    X_tr_n = rr_tr[rr_native_cols].to_numpy(dtype=np.float32)
    X_va_n = rr_va[rr_native_cols].to_numpy(dtype=np.float32)
    X_te_n = rr_te[rr_native_cols].to_numpy(dtype=np.float32)
    r_rr_tr = rr_tr["completion_ratio"].to_numpy(dtype=float)
    r_rr_va = rr_va["completion_ratio"].to_numpy(dtype=float)
    u_rr_tr = rr_tr["user_id"].to_numpy(dtype=np.int64)

    # Scaled features (fit strictly on RR train inside external_preprocessor)
    rr_tr_sc = pd.read_parquet(rr_proc_dir / "train_rr_features_scaled.parquet", columns=rr_native_cols).to_numpy(dtype=np.float32)
    rr_va_sc = pd.read_parquet(rr_proc_dir / "val_rr_features_scaled.parquet", columns=rr_native_cols).to_numpy(dtype=np.float32)
    rr_te_sc = pd.read_parquet(rr_proc_dir / "test_rr_features_scaled.parquet", columns=rr_native_cols).to_numpy(dtype=np.float32)

    # 1. Logistic Regression (Native Scaled)
    t0 = time.perf_counter()
    rr_lr = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    rr_lr.fit(rr_tr_sc, y_rr_tr)
    fit_lr = round(time.perf_counter() - t0, 2)
    p_va_lr = rr_lr.predict_proba(rr_va_sc)[:, 1]
    p_te_lr = rr_lr.predict_proba(rr_te_sc)[:, 1]
    vm_lr = evaluate_val_comprehensive(y_rr_va, p_va_lr)
    joblib.dump(rr_lr, ckpt_dir / "rr_logreg.joblib")

    # 2. LightGBM (Native Unscaled)
    def _pr_eval(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    t0 = time.perf_counter()
    rr_lgb = lgb.LGBMClassifier(
        n_estimators=1000,
        num_leaves=63,
        learning_rate=0.03,
        min_child_samples=100,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=1.5,
        reg_lambda=6.0,
        scale_pos_weight=1.0,
        metric="None",
        n_jobs=6,
        random_state=42,
        verbose=-1,
    )
    rr_lgb.fit(X_tr_n, y_rr_tr, eval_set=[(X_va_n, y_rr_va)], eval_metric=_pr_eval, callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
    fit_lgb = round(time.perf_counter() - t0, 2)
    p_va_lgb = rr_lgb.predict_proba(X_va_n)[:, 1]
    p_te_lgb = rr_lgb.predict_proba(X_te_n)[:, 1]
    vm_lgb = evaluate_val_comprehensive(y_rr_va, p_va_lgb)
    joblib.dump(rr_lgb, ckpt_dir / "rr_lgbm_v3.joblib")

    # 3. XGBoost (Native Unscaled)
    t0 = time.perf_counter()
    rr_xgb = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.03,
        min_child_weight=80,
        subsample=0.85,
        colsample_bytree=0.70,
        reg_alpha=1.5,
        reg_lambda=6.0,
        scale_pos_weight=1.0,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        n_jobs=6,
        random_state=42,
    )
    rr_xgb.fit(X_tr_n, y_rr_tr, eval_set=[(X_va_n, y_rr_va)], verbose=False)
    fit_xgb = round(time.perf_counter() - t0, 2)
    p_va_xgb = rr_xgb.predict_proba(X_va_n)[:, 1]
    p_te_xgb = rr_xgb.predict_proba(X_te_n)[:, 1]
    vm_xgb = evaluate_val_comprehensive(y_rr_va, p_va_xgb)
    joblib.dump(rr_xgb, ckpt_dir / "rr_xgb_v3.joblib")

    # 4. Prefix-Specific LightGBM (20/40/60/80%)
    t0 = time.perf_counter()
    pref_models: dict[str, lgb.LGBMClassifier] = {}
    p_va_pref = np.zeros_like(p_va_lgb)
    p_te_pref = np.zeros_like(p_te_lgb)
    for r in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(r * 100))}%"
        m_tr = np.isclose(r_rr_tr, r)
        m_va = np.isclose(r_rr_va, r)
        m_te = np.isclose(r_rr_te, r)
        cp = lgb.LGBMClassifier(
            n_estimators=600,
            num_leaves=47,
            learning_rate=0.035,
            min_child_samples=80,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            scale_pos_weight=1.0,
            metric="None",
            n_jobs=6,
            random_state=42,
            verbose=-1,
        )
        cp.fit(X_tr_n[m_tr], y_rr_tr[m_tr], eval_set=[(X_va_n[m_va], y_rr_va[m_va])], eval_metric=_pr_eval, callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
        pref_models[lbl] = cp
        p_va_pref[m_va] = cp.predict_proba(X_va_n[m_va])[:, 1]
        p_te_pref[m_te] = cp.predict_proba(X_te_n[m_te])[:, 1]
    fit_pref = round(time.perf_counter() - t0, 2)
    vm_pref = evaluate_val_comprehensive(y_rr_va, p_va_pref)
    joblib.dump(pref_models, ckpt_dir / "rr_prefix_lgbm_v3.joblib")

    # 5. EASPNetV2 Native Replication
    tr_t, _ = _load_rr_tensors("train", rr_proc_dir, rr_native_cols, max_seq_len=50)
    va_t, _ = _load_rr_tensors("val", rr_proc_dir, rr_native_cols, max_seq_len=50)
    te_t, _ = _load_rr_tensors("test", rr_proc_dir, rr_native_cols, max_seq_len=50)

    max_c1 = int(max(tr_t["cat1_ids"].max(), va_t["cat1_ids"].max(), te_t["cat1_ids"].max())) + 1
    max_c2 = int(max(tr_t["cat2_ids"].max(), va_t["cat2_ids"].max(), te_t["cat2_ids"].max())) + 1
    vocab_sizes = {"event_type": 4, "category_l1": max(max_c1, 4), "category_l2": max(max_c2, 4), "brand": 2}

    rr_easp, p_va_easp, best_tau_easp, best_ep_easp, fit_easp = _train_easp_rr(
        vocab_sizes, len(rr_native_cols), tr_t, va_t, max_epochs=8, patience=2, lr=2.5e-3, batch_size=1024, seed=42, name="rr_easp_v3"
    )
    p_te_easp = predict_model_probs(rr_easp, te_t, batch_size=2048, tau=best_tau_easp, pass_tau=True)
    vm_easp = evaluate_val_comprehensive(y_rr_va, p_va_easp)
    torch.save(
        {
            "state_dict": rr_easp.state_dict(),
            "best_tau": best_tau_easp,
            "best_epoch": best_ep_easp,
            "vocab_sizes": vocab_sizes,
            "feat_cols": rr_native_cols,
        },
        ckpt_dir / "rr_easp_net_v3.pt",
    )

    # 6. Probability-space Ensemble (Phase 10 weights: 0.20*EASP + 0.40*LGB + 0.40*XGB)
    p_va_ens = 0.20 * p_va_easp + 0.40 * p_va_lgb + 0.40 * p_va_xgb
    p_te_ens = 0.20 * p_te_easp + 0.40 * p_te_lgb + 0.40 * p_te_xgb
    vm_ens = evaluate_val_comprehensive(y_rr_va, p_va_ens)

    # 7. 5-Fold Visitor-Disjoint OOF Stacker LR (Phase 10 architecture)
    print("  Training 5-fold visitor-disjoint OOF meta-stacker on Retailrocket train...", flush=True)
    t0 = time.perf_counter()
    folds = (u_rr_tr % 5).astype(int)
    n_tr = len(y_rr_tr)
    oof_lgb = np.zeros(n_tr, dtype=np.float64)
    oof_xgb = np.zeros(n_tr, dtype=np.float64)
    oof_pref = np.zeros(n_tr, dtype=np.float64)
    oof_easp = np.zeros(n_tr, dtype=np.float64)

    lgb_it = max(50, int(rr_lgb.best_iteration_ or 150))
    xgb_it = max(50, int(rr_xgb.best_iteration or 150))

    for f in range(5):
        in_m = folds != f
        out_m = folds == f
        in_idx = np.flatnonzero(in_m)
        out_idx = np.flatnonzero(out_m)

        fl = lgb.LGBMClassifier(
            n_estimators=lgb_it, num_leaves=63, learning_rate=0.03,
            min_child_samples=100, subsample=0.85, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.5, reg_lambda=6.0, scale_pos_weight=1.0, n_jobs=6, random_state=42 + f, verbose=-1,
        )
        fl.fit(X_tr_n[in_m], y_rr_tr[in_m])
        oof_lgb[out_m] = fl.predict_proba(X_tr_n[out_m])[:, 1]

        fx = xgb.XGBClassifier(
            n_estimators=xgb_it, max_depth=6, learning_rate=0.03,
            min_child_weight=80, subsample=0.85, colsample_bytree=0.70,
            reg_alpha=1.5, reg_lambda=6.0, scale_pos_weight=1.0, tree_method="hist",
            n_jobs=6, random_state=42 + f,
        )
        fx.fit(X_tr_n[in_m], y_rr_tr[in_m], verbose=False)
        oof_xgb[out_m] = fx.predict_proba(X_tr_n[out_m])[:, 1]

        for r in (0.2, 0.4, 0.6, 0.8):
            mr_in = in_m & np.isclose(r_rr_tr, r)
            mr_out = out_m & np.isclose(r_rr_tr, r)
            fp = lgb.LGBMClassifier(
                n_estimators=120, num_leaves=47, learning_rate=0.035,
                min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, scale_pos_weight=1.0, n_jobs=6, random_state=42 + f, verbose=-1,
            )
            fp.fit(X_tr_n[mr_in], y_rr_tr[mr_in])
            oof_pref[mr_out] = fp.predict_proba(X_tr_n[mr_out])[:, 1]

        sub_tr_t = _subset_dict(tr_t, in_idx)
        sub_va_t = _subset_dict(tr_t, out_idx)
        ef_mod = EASPNetV2(
            vocab_sizes=vocab_sizes, tabular_dim=len(rr_native_cols), d_model=64, hidden_dim=64,
            dropout=0.20, bottleneck_dim=24, num_trees=4, tree_depth=3, use_tree_head=True, tree_residual_weight=0.5,
        )
        set_all_seeds(42 + f)
        rng_f = np.random.default_rng(42 + f)
        opt_f = torch.optim.AdamW(ef_mod.parameters(), lr=2.5e-3, weight_decay=3e-4)
        steps_f = max(1, (len(in_idx) + 1023) // 1024)
        sched_f = torch.optim.lr_scheduler.OneCycleLR(opt_f, max_lr=2.5e-3, epochs=4, steps_per_epoch=steps_f)
        for ep in range(1, 5):
            ef_mod.train()
            tau_f = 1.0 - 0.65 * ((ep - 1) / 3.0)
            for ev, c1, c2, br, cont, mask, tab, plen, tgt in iter_length_bucketed_batches(sub_tr_t, 1024, True, rng_f):
                opt_f.zero_grad(set_to_none=True)
                out_f = ef_mod(ev, c1, c2, br, cont, mask, tab, plen, tau=tau_f)
                lf = torch.nn.functional.binary_cross_entropy_with_logits(out_f["logits"], tgt) + 0.005 * out_f["entropy_loss"]
                lf.backward()
                torch.nn.utils.clip_grad_norm_(ef_mod.parameters(), 1.0)
                opt_f.step()
                sched_f.step()
        oof_easp[out_m] = predict_model_probs(ef_mod, sub_va_t, batch_size=2048, tau=0.35, pass_tau=True)
        print(f"    Fold {f+1}/5 complete.", flush=True)

    def _meta_X(pl: np.ndarray, px: np.ndarray, pp: np.ndarray, pe: np.ndarray, plen: np.ndarray) -> np.ndarray:
        return np.column_stack([
            logit(np.clip(pl, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(px, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(pp, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(pe, 1e-6, 1.0 - 1e-6)),
            np.log1p(plen),
        ]).astype(np.float32)

    X_meta_tr = _meta_X(oof_lgb, oof_xgb, oof_pref, oof_easp, rr_tr["prefix_len"].to_numpy(dtype=np.float32))
    X_meta_va = _meta_X(p_va_lgb, p_va_xgb, p_va_pref, p_va_easp, rr_va["prefix_len"].to_numpy(dtype=np.float32))
    X_meta_te = _meta_X(p_te_lgb, p_te_xgb, p_te_pref, p_te_easp, rr_te["prefix_len"].to_numpy(dtype=np.float32))

    rr_meta_lr = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    rr_meta_lr.fit(X_meta_tr, y_rr_tr)
    p_va_stack = rr_meta_lr.predict_proba(X_meta_va)[:, 1]
    p_te_stack = rr_meta_lr.predict_proba(X_meta_te)[:, 1]
    fit_stack = round(time.perf_counter() - t0, 2)
    vm_stack = evaluate_val_comprehensive(y_rr_va, p_va_stack)
    joblib.dump(rr_meta_lr, ckpt_dir / "rr_meta_stacker_lr.joblib")

    # Save predictions cleanly for downstream statistical, calibration, & plot scripts
    np.savez_compressed(
        ckpt_dir / "rr_test_predictions.npz",
        y_test=y_rr_te,
        ratios=r_rr_te,
        prefix_len=rr_te["prefix_len"].to_numpy(dtype=np.int32),
        n_events_prefix=rr_te["prefix_len"].to_numpy(dtype=np.float32),
        has_cart_flag=(rr_te["cart_share"].to_numpy() > 0).astype(np.int32),
        p_b1_rees2rr_lr=p_b1_rees2rr_lr,
        p_b1_rees2rr_lgb=p_b1_rees2rr_lgb,
        p_rr_logreg=p_te_lr,
        p_rr_lgbm=p_te_lgb,
        p_rr_xgb=p_te_xgb,
        p_rr_prefix_lgbm=p_te_pref,
        p_rr_easp_net=p_te_easp,
        p_rr_ens=p_te_ens,
        p_rr_stack_oof_lr=p_te_stack,
    )

    models_b2 = {}
    for key, fit_s, vm, p_te in [
        ("rr_logreg", fit_lr, vm_lr, p_te_lr),
        ("rr_lgbm", fit_lgb, vm_lgb, p_te_lgb),
        ("rr_xgb", fit_xgb, vm_xgb, p_te_xgb),
        ("rr_prefix_lgbm", fit_pref, vm_pref, p_te_pref),
        ("rr_easp_net", fit_easp, vm_easp, p_te_easp),
        ("rr_ens_easp_lgb_xgb", 0.0, vm_ens, p_te_ens),
        ("rr_stack_oof_lr", fit_stack, vm_stack, p_te_stack),
    ]:
        models_b2[key] = {
            "fit_seconds": fit_s,
            "val_metrics": vm,
            "test_metrics": eval_test_suite(y_rr_te, p_te, vm, r_rr_te),
        }

    # Include REES46 Phase 10 verified reference metrics from saved Phase 10 evaluation report
    rees_p10_ref: dict[str, Any] = {}
    p10_eval_path = PROJECT_ROOT / "results" / "optimization" / "phase10" / "phase10_final_results.json"
    if p10_eval_path.exists():
        p10_eval = json.loads(p10_eval_path.read_text(encoding="utf-8"))
        for mname, mvals in p10_eval.get("test_clean", {}).items():
            op05 = mvals.get("op_th_05", {})
            op_acc = mvals.get("op_th_acc_val", {})
            op_f1 = mvals.get("op_th_f1_val", {})
            rees_p10_ref[mname] = {
                "pr_auc": op05.get("pr_auc"),
                "roc_auc": op05.get("roc_auc"),
                "brier": op05.get("brier"),
                "ece": op05.get("ece"),
                "accuracy_at_05": op05.get("accuracy"),
                "accuracy_at_val_acc_th": op_acc.get("accuracy"),
                "f1_at_val_f1_th": op_f1.get("f1"),
                "positive_rate": op05.get("positive_rate"),
                "majority_baseline_acc": 1.0 - float(op05.get("positive_rate", 0.105075)),
            }

    out = {
        "experiment_b1_bidirectional_common_subspace": b1_results,
        "experiment_b2_retailrocket_native_replication": {
            "n_native_features": len(rr_native_cols),
            "vocab_sizes": vocab_sizes,
            "easp_best_epoch": best_ep_easp,
            "easp_best_tau": round(float(best_tau_easp), 4),
            "stacker_meta_coef": [round(float(c), 5) for c in rr_meta_lr.coef_[0]],
            "stacker_meta_intercept": round(float(rr_meta_lr.intercept_[0]), 5),
            "models": models_b2,
        },
        "rees46_phase10_reference": rees_p10_ref,
    }
    (out_dir / "cross_domain_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
