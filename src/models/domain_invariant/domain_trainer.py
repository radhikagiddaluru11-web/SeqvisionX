"""Phase 15 Reusable Training & OOF Stacking Utilities for Domain-Invariant Models."""

from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.models.domain_invariant.catalogue_adapter import OptionalCatalogueAdapter
from src.models.domain_invariant.domain_invariant_model import DomainInvariantEASPNet
from src.models.domain_invariant.feature_adapter import DomainInvariantFeatureAdapter
from src.optimization.common import set_all_seeds


def load_domain_tensors(
    seq_parquet_path: Path,
    df_feat: pd.DataFrame,
    behav_scaled: np.ndarray,
    cat_scaled: np.ndarray,
    cat_avail: np.ndarray,
    max_seq_len: int = 50,
    subsample_idx: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Build domain-invariant sequence + behavioural + optional catalogue PyTorch tensors."""
    pdf = pd.read_parquet(
        seq_parquet_path,
        columns=["prefix_len", "target", "seq_event_ids", "seq_inter_event_sec", "seq_prod_cum_freq"],
    )
    if subsample_idx is not None:
        pdf = pdf.iloc[subsample_idx].reset_index(drop=True)
        if len(behav_scaled) != len(pdf):
            behav_scaled = behav_scaled[subsample_idx]
            cat_scaled = cat_scaled[subsample_idx]
            cat_avail = cat_avail[subsample_idx]
    assert len(pdf) == len(df_feat) == len(behav_scaled) if len(df_feat) == len(pdf) else len(pdf) == len(behav_scaled)

    n = len(pdf)
    ev_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    cont_arr = np.zeros((n, max_seq_len, 2), dtype=np.float32)
    mask_arr = np.zeros((n, max_seq_len), dtype=bool)

    ev_l = pdf["seq_event_ids"].tolist()
    dt_l = pdf["seq_inter_event_sec"].tolist()
    pf_l = pdf["seq_prod_cum_freq"].tolist()

    for i in range(n):
        L = min(len(ev_l[i]), max_seq_len)
        ev_arr[i, :L] = ev_l[i][:L]
        cont_arr[i, :L, 0] = np.log1p(np.maximum(0.0, dt_l[i][:L]))
        cont_arr[i, :L, 1] = np.log1p(np.maximum(0.0, pf_l[i][:L]))
        mask_arr[i, :L] = True

    return {
        "event_ids": torch.from_numpy(ev_arr),
        "cont_seq_feats": torch.from_numpy(cont_arr),
        "mask": torch.from_numpy(mask_arr),
        "behav_tabular": torch.from_numpy(np.array(behav_scaled, dtype=np.float32, copy=True)),
        "cat_tabular": torch.from_numpy(np.array(cat_scaled, dtype=np.float32, copy=True)),
        "cat_avail_flags": torch.from_numpy(np.array(cat_avail, dtype=np.float32, copy=True)),
        "prefix_len": torch.from_numpy(np.array(pdf["prefix_len"].to_numpy(dtype=np.float32), copy=True)),
        "target": torch.from_numpy(np.array(pdf["target"].to_numpy(dtype=np.float32), copy=True)),
    }


def concat_tensor_dicts(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: torch.cat([a[k], b[k]], dim=0) for k in a.keys()}


def iter_domain_batches(
    tensors: dict[str, torch.Tensor],
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator | None = None,
):
    n = len(tensors["target"])
    lens = tensors["mask"].sum(dim=1).numpy().astype(np.float32)
    if shuffle:
        assert rng is not None
        keys = lens + rng.uniform(0.0, 2.5, size=n).astype(np.float32)
        order = np.argsort(keys, kind="mergesort")
        starts = np.arange(0, n, batch_size)
        rng.shuffle(starts)
        batches = [torch.from_numpy(order[s : min(s + batch_size, n)]) for s in starts]
    else:
        batches = [torch.arange(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]

    for bi in batches:
        yield (
            tensors["event_ids"][bi],
            tensors["cont_seq_feats"][bi],
            tensors["mask"][bi],
            tensors["behav_tabular"][bi],
            tensors["prefix_len"][bi],
            tensors["cat_tabular"][bi],
            tensors["cat_avail_flags"][bi],
            tensors["target"][bi],
        )


@torch.no_grad()
def predict_domain_easp(
    model: DomainInvariantEASPNet,
    tensors: dict[str, torch.Tensor],
    batch_size: int = 4096,
    tau: float = 0.35,
) -> np.ndarray:
    model.eval()
    probs = []
    for ev, cseq, msk, btab, plen, ctab, cav, _ in iter_domain_batches(tensors, batch_size, shuffle=False):
        out = model(ev, cseq, msk, btab, plen, ctab, cav, tau=tau)
        probs.append(torch.sigmoid(out["logits"]).cpu().numpy())
    return np.concatenate(probs, axis=0).astype(np.float64)


def fit_domain_easp(
    tr_t: dict[str, torch.Tensor],
    va_t: dict[str, torch.Tensor],
    *,
    use_catalogue_adapter: bool = False,
    max_epochs: int = 6,
    patience: int = 2,
    lr: float = 2.5e-3,
    batch_size: int = 1024,
    seed: int = 42,
    name: str = "di_easp",
) -> tuple[DomainInvariantEASPNet, np.ndarray, float, float]:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    behav_dim = int(tr_t["behav_tabular"].size(1))
    cat_dim = int(tr_t["cat_tabular"].size(1))
    model = DomainInvariantEASPNet(
        behav_dim=behav_dim,
        cat_dim=cat_dim,
        d_model=64,
        hidden_dim=64,
        dropout=0.20,
        max_seq_len=50,
        bottleneck_dim=24,
        num_trees=4,
        tree_depth=3,
        use_catalogue_adapter=use_catalogue_adapter,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    steps = max(1, (len(tr_t["target"]) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max_epochs, steps_per_epoch=steps)
    y_va = va_t["target"].numpy().astype(int)

    best_pr, best_tau = -1.0, 0.35
    best_state = None
    best_probs = np.zeros_like(y_va, dtype=np.float64)
    p_left = patience
    t0 = time.perf_counter()

    for ep in range(1, max_epochs + 1):
        model.train()
        tau = 1.0 - 0.65 * ((ep - 1) / max(1, max_epochs - 1))
        for ev, cseq, msk, btab, plen, ctab, cav, tgt in iter_domain_batches(tr_t, batch_size, True, rng):
            opt.zero_grad(set_to_none=True)
            out = model(ev, cseq, msk, btab, plen, ctab, cav, tau=tau)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], tgt) + 0.005 * out["entropy_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        vp = predict_domain_easp(model, va_t, batch_size=2048, tau=tau)
        vpr = float(average_precision_score(y_va, vp))
        if vpr > best_pr:
            best_pr, best_tau, best_probs = vpr, tau, vp
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            p_left = patience
        else:
            p_left -= 1
            if p_left <= 0:
                break

    fit_s = round(time.perf_counter() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    print(f"    [{name:28s}] val_PR={best_pr:.5f} ({fit_s:.1f}s)", flush=True)
    return model, best_probs, best_tau, fit_s


def assign_namespaced_user_folds(domain_labels: list[str] | np.ndarray, user_ids: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Assign customer-disjoint folds keyed by `(domain, user_id)` so cross-merchant IDs never collide."""
    folds = np.empty(len(user_ids), dtype=int)
    for i, (dom, uid) in enumerate(zip(domain_labels, user_ids)):
        h = zlib.crc32(f"{dom}:{int(uid)}".encode("utf-8"))
        folds[i] = int(h % n_folds)
    return folds


def fit_tabular_models(
    X_tr_raw: np.ndarray,
    X_tr_sc: np.ndarray,
    y_tr: np.ndarray,
    X_va_raw: np.ndarray,
    X_va_sc: np.ndarray,
    y_va: np.ndarray,
    *,
    num_leaves: int = 63,
    min_child_samples: int = 120,
    max_depth_xgb: int = 6,
    min_child_xgb: int = 90,
    seed: int = 42,
    sample_weight_tr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train LogReg, LightGBM, and XGBoost cleanly on identical train -> val data."""
    def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    t0 = time.perf_counter()
    lr = LogisticRegression(C=0.2, max_iter=500, random_state=seed)
    lr.fit(X_tr_sc, y_tr, sample_weight=sample_weight_tr)
    p_va_lr = lr.predict_proba(X_va_sc)[:, 1]
    fit_lr = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=900,
        num_leaves=num_leaves,
        learning_rate=0.03,
        min_child_samples=min_child_samples,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=1.5,
        reg_lambda=6.0,
        scale_pos_weight=1.0,
        metric="None",
        n_jobs=6,
        random_state=seed,
        verbose=-1,
    )
    lgb_clf.fit(
        X_tr_raw, y_tr,
        sample_weight=sample_weight_tr,
        eval_set=[(X_va_raw, y_va)],
        eval_metric=_pr,
        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
    )
    p_va_lgb = lgb_clf.predict_proba(X_va_raw)[:, 1]
    fit_lgb = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=900,
        max_depth=max_depth_xgb,
        learning_rate=0.03,
        min_child_weight=min_child_xgb,
        subsample=0.85,
        colsample_bytree=0.70,
        reg_alpha=1.5,
        reg_lambda=6.0,
        scale_pos_weight=1.0,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        n_jobs=6,
        random_state=seed,
    )
    xgb_clf.fit(X_tr_raw, y_tr, sample_weight=sample_weight_tr, eval_set=[(X_va_raw, y_va)], verbose=False)
    p_va_xgb = xgb_clf.predict_proba(X_va_raw)[:, 1]
    fit_xgb = round(time.perf_counter() - t0, 2)

    return {
        "lr": {"model": lr, "p_va": p_va_lr, "fit_seconds": fit_lr},
        "lgbm": {"model": lgb_clf, "p_va": p_va_lgb, "fit_seconds": fit_lgb},
        "xgb": {"model": xgb_clf, "p_va": p_va_xgb, "fit_seconds": fit_xgb},
    }


def fit_5fold_oof_stacker(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    tr_t: dict[str, torch.Tensor],
    p_va_lgb: np.ndarray,
    p_va_xgb: np.ndarray,
    p_va_easp: np.ndarray,
    plen_tr: np.ndarray,
    plen_va: np.ndarray,
    *,
    lgb_best_it: int,
    xgb_best_it: int,
    use_catalogue_adapter: bool = False,
    num_leaves: int = 63,
    min_child_samples: int = 120,
    max_depth_xgb: int = 6,
    min_child_xgb: int = 90,
    seed: int = 42,
    sample_weight_tr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly customer-disjoint 5-fold OOF meta-stacker over `[LGBM, XGB, EASP, log1p(k)]`."""
    t0 = time.perf_counter()
    n_tr = len(y_tr)
    oof_lgb = np.zeros(n_tr, dtype=np.float64)
    oof_xgb = np.zeros(n_tr, dtype=np.float64)
    oof_easp = np.zeros(n_tr, dtype=np.float64)

    behav_dim = int(tr_t["behav_tabular"].size(1))
    cat_dim = int(tr_t["cat_tabular"].size(1))

    for f in range(5):
        in_m = folds_tr != f
        out_m = folds_tr == f
        sw_in = sample_weight_tr[in_m] if sample_weight_tr is not None else None

        fl = lgb.LGBMClassifier(
            n_estimators=max(60, lgb_best_it), num_leaves=num_leaves, learning_rate=0.03,
            min_child_samples=min_child_samples, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.70, reg_alpha=1.5, reg_lambda=6.0, scale_pos_weight=1.0,
            n_jobs=6, random_state=seed + f, verbose=-1,
        )
        fl.fit(X_tr_raw[in_m], y_tr[in_m], sample_weight=sw_in)
        oof_lgb[out_m] = fl.predict_proba(X_tr_raw[out_m])[:, 1]

        fx = xgb.XGBClassifier(
            n_estimators=max(60, xgb_best_it), max_depth=max_depth_xgb, learning_rate=0.03,
            min_child_weight=min_child_xgb, subsample=0.85, colsample_bytree=0.70,
            reg_alpha=1.5, reg_lambda=6.0, scale_pos_weight=1.0, tree_method="hist",
            n_jobs=6, random_state=seed + f,
        )
        fx.fit(X_tr_raw[in_m], y_tr[in_m], sample_weight=sw_in, verbose=False)
        oof_xgb[out_m] = fx.predict_proba(X_tr_raw[out_m])[:, 1]

        in_idx = torch.from_numpy(np.flatnonzero(in_m))
        out_idx = torch.from_numpy(np.flatnonzero(out_m))
        sub_tr = {k: v[in_idx] for k, v in tr_t.items()}
        sub_va = {k: v[out_idx] for k, v in tr_t.items()}

        set_all_seeds(seed + f)
        rng_f = np.random.default_rng(seed + f)
        ef = DomainInvariantEASPNet(
            behav_dim=behav_dim, cat_dim=cat_dim, d_model=64, hidden_dim=64,
            dropout=0.20, max_seq_len=50, bottleneck_dim=24, num_trees=4, tree_depth=3,
            use_catalogue_adapter=use_catalogue_adapter,
        )
        opt = torch.optim.AdamW(ef.parameters(), lr=2.5e-3, weight_decay=3e-4)
        steps = max(1, (len(in_idx) + 1023) // 1024)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, epochs=4, steps_per_epoch=steps)
        for ep in range(1, 5):
            ef.train()
            tau_f = 1.0 - 0.65 * ((ep - 1) / 3.0)
            for ev, cseq, msk, btab, plen, ctab, cav, tgt in iter_domain_batches(sub_tr, 1024, True, rng_f):
                opt.zero_grad(set_to_none=True)
                out_f = ef(ev, cseq, msk, btab, plen, ctab, cav, tau=tau_f)
                lf = torch.nn.functional.binary_cross_entropy_with_logits(out_f["logits"], tgt) + 0.005 * out_f["entropy_loss"]
                lf.backward()
                torch.nn.utils.clip_grad_norm_(ef.parameters(), 1.0)
                opt.step()
                sched.step()
        oof_easp[out_m] = predict_domain_easp(ef, sub_va, batch_size=2048, tau=0.35)

    def _meta(pl: np.ndarray, px: np.ndarray, pe: np.ndarray, plen: np.ndarray) -> np.ndarray:
        return np.column_stack([
            logit(np.clip(pl, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(px, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(pe, 1e-6, 1.0 - 1e-6)),
            np.log1p(plen),
        ]).astype(np.float32)

    X_meta_tr = _meta(oof_lgb, oof_xgb, oof_easp, plen_tr)
    X_meta_va = _meta(p_va_lgb, p_va_xgb, p_va_easp, plen_va)

    meta_lr = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    meta_lr.fit(X_meta_tr, y_tr)
    p_va_stack = meta_lr.predict_proba(X_meta_va)[:, 1]
    fit_s = round(time.perf_counter() - t0, 2)

    return {
        "meta_lr": meta_lr,
        "p_va_stack": p_va_stack,
        "fit_seconds": fit_s,
        "oof_pr_auc": {
            "lgbm": round(float(average_precision_score(y_tr, oof_lgb)), 5),
            "xgb": round(float(average_precision_score(y_tr, oof_xgb)), 5),
            "easp": round(float(average_precision_score(y_tr, oof_easp)), 5),
        },
        "meta_coef": [round(float(c), 5) for c in meta_lr.coef_[0]],
        "meta_intercept": round(float(meta_lr.intercept_[0]), 5),
    }
