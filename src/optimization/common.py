"""Shared data loading, calibration metrics, registry logging, and CPU training utilities."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
OPT_FEAT_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v2"
OPT_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization"
OPT_RESULTS_DIR = PROJECT_ROOT / "results" / "optimization"
REGISTRY_PATH = OPT_RESULTS_DIR / "experiment_registry.csv"


REGISTRY_FIELDS = [
    "experiment_id",
    "phase",
    "model_family",
    "feature_set",
    "n_features",
    "loss_config",
    "hyperparams",
    "fit_seconds",
    "best_epoch",
    "val_pr_auc",
    "val_roc_auc",
    "val_brier",
    "val_ece",
    "val_logloss",
    "val_f1_opt",
    "val_f1_opt_acc",
    "val_acc_th05",
    "val_acc_opt",
    "val_acc_opt_th",
    "val_acc_opt_prec",
    "val_acc_opt_rec",
    "val_maj_acc",
    "val_acc_gain_vs_maj",
]


def set_all_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return round(float(ece), 6)


def evaluate_val_comprehensive(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, Any]:
    """Evaluate discrimination, calibration, F1-opt, th=0.5, and Accuracy-opt strictly on val."""
    y_val = np.asarray(y_val, dtype=int)
    p_val = np.clip(np.asarray(p_val, dtype=float), 1e-6, 1.0 - 1e-6)
    maj_acc = float(max(y_val.mean(), 1.0 - y_val.mean()))

    prec, rec, thresh = precision_recall_curve(y_val, p_val)
    pt, rt = prec[:-1], rec[:-1]
    f1s = 2.0 * pt * rt / np.maximum(pt + rt, 1e-12)
    best_f1_i = int(np.argmax(f1s))
    th_f1 = float(thresh[best_f1_i]) if len(thresh) else 0.5
    pred_f1 = (p_val >= th_f1).astype(int)

    # Search accuracy-maximizing threshold with non-trivial TP > 0
    cand = np.unique(np.concatenate([
        thresh[::max(1, len(thresh) // 400)] if len(thresh) else np.array([0.5]),
        np.linspace(0.30, 0.90, 241),
        np.linspace(0.45, 0.70, 251),
    ]))
    cand = cand[(cand > 0.01) & (cand < 0.999)]

    best_acc = maj_acc
    best_acc_th = 0.999
    best_acc_prec = 0.0
    best_acc_rec = 0.0
    for th in cand:
        pred = (p_val >= th).astype(int)
        tp = int(((pred == 1) & (y_val == 1)).sum())
        if tp == 0:
            continue
        acc = float(accuracy_score(y_val, pred))
        if acc > best_acc or (acc == best_acc and tp > 0 and best_acc_prec == 0.0):
            fp = int(((pred == 1) & (y_val == 0)).sum())
            best_acc = acc
            best_acc_th = float(th)
            best_acc_prec = float(tp / max(1, tp + fp))
            best_acc_rec = float(tp / max(1, int(y_val.sum())))

    acc_05 = float(accuracy_score(y_val, (p_val >= 0.5).astype(int)))
    return {
        "val_pr_auc": round(float(average_precision_score(y_val, p_val)), 6),
        "val_roc_auc": round(float(roc_auc_score(y_val, p_val)), 6),
        "val_brier": round(float(brier_score_loss(y_val, p_val)), 6),
        "val_ece": compute_ece(y_val, p_val),
        "val_logloss": round(float(log_loss(y_val, p_val)), 6),
        "val_f1_opt": round(float(f1s[best_f1_i]) if len(f1s) else 0.0, 6),
        "val_f1_opt_th": round(th_f1, 6),
        "val_f1_opt_acc": round(float(accuracy_score(y_val, pred_f1)), 6),
        "val_acc_th05": round(acc_05, 6),
        "val_acc_opt": round(best_acc, 6),
        "val_acc_opt_th": round(best_acc_th, 6),
        "val_acc_opt_prec": round(best_acc_prec, 6),
        "val_acc_opt_rec": round(best_acc_rec, 6),
        "val_maj_acc": round(maj_acc, 6),
        "val_acc_gain_vs_maj": round(best_acc - maj_acc, 6),
    }


def append_experiment_registry(row: dict[str, Any]) -> None:
    OPT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if REGISTRY_PATH.exists():
        with REGISTRY_PATH.open("r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    existing = [r for r in existing if r.get("experiment_id") != row.get("experiment_id")]
    clean_row = {k: row.get(k, "") for k in REGISTRY_FIELDS}
    existing.append(clean_row)
    with REGISTRY_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        w.writeheader()
        w.writerows(existing)


def load_v2_sequence_tensors(
    split_name: str,
    feature_cols: list[str],
    max_seq_len: int = 50,
    subsample_n: int | None = None,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], pd.DataFrame]:
    """Load pre-padded sequence tensors + scaled v2 tabular features aligned 1-to-1."""
    pdf = pd.read_parquet(
        SEQ_DIR / f"{split_name}_prefixes.parquet",
        columns=[
            "session_id", "user_id", "target", "completion_ratio", "prefix_len",
            "seq_event_ids", "seq_cat_l1_ids", "seq_cat_l2_ids", "seq_brand_ids",
            "seq_prices", "seq_is_zero_price", "seq_inter_event_sec", "seq_prod_cum_freq",
        ],
    )
    fdf = pd.read_parquet(OPT_FEAT_DIR / f"{split_name}_features_v2_scaled.parquet", columns=feature_cols)
    assert len(pdf) == len(fdf)

    if subsample_n is not None and subsample_n < len(pdf):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(pdf), size=subsample_n, replace=False))
        pdf = pdf.iloc[idx].reset_index(drop=True)
        fdf = fdf.iloc[idx].reset_index(drop=True)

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


def iter_length_bucketed_batches(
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
        batch_indices = [torch.from_numpy(order[s : min(s + batch_size, n)]) for s in starts]
    else:
        batch_indices = [torch.arange(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]

    for idx in batch_indices:
        m_sub = tensors["mask"][idx]
        l_max = max(1, int(m_sub.sum(dim=1).max().item()))
        yield (
            tensors["event_ids"][idx, :l_max],
            tensors["cat1_ids"][idx, :l_max],
            tensors["cat2_ids"][idx, :l_max],
            tensors["brand_ids"][idx, :l_max],
            tensors["cont_feats"][idx, :l_max],
            m_sub[:, :l_max],
            tensors["tabular"][idx],
            tensors["prefix_len"][idx],
            tensors["target"][idx],
        )


@torch.no_grad()
def predict_model_probs(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    batch_size: int = 4096,
    tau: float = 0.35,
    pass_tau: bool = True,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    for ev, c1, c2, br, cont, mask, tab, plen, _ in iter_length_bucketed_batches(
        tensors, batch_size=batch_size, shuffle=False
    ):
        if pass_tau:
            out = model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
        else:
            out = model(ev, c1, c2, br, cont, mask, tab, plen)
        probs.append(torch.sigmoid(out["logits"]).cpu().numpy())
    return np.concatenate(probs, axis=0)


def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 1.0,
    gamma: float = 0.0,
) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if gamma > 0.0:
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        bce = ((1.0 - pt).pow(gamma)) * bce
    if abs(pos_weight - 1.0) > 1e-6:
        weights = torch.where(targets > 0.5, pos_weight, 1.0)
        bce = weights * bce
    return bce.mean()


def run_torch_training_experiment(
    exp_id: str,
    phase: str,
    model_family: str,
    feature_set: str,
    model: nn.Module,
    tr_tensors: dict[str, torch.Tensor],
    va_tensors: dict[str, torch.Tensor],
    *,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 2048,
    max_epochs: int = 8,
    patience: int = 3,
    pos_weight: float = 1.0,
    focal_gamma: float = 0.0,
    scheduler_type: str = "cosine",
    lambda_entropy: float = 0.005,
    lambda_balance: float = 0.002,
    lambda_l1: float = 1e-4,
    tau_start: float = 1.0,
    tau_end: float = 0.35,
    pass_tau: bool = True,
    seed: int = 42,
) -> tuple[nn.Module, np.ndarray, dict[str, Any]]:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    y_va = va_tensors["target"].numpy().astype(int)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(tr_tensors["target"]) + batch_size - 1) // batch_size)
    if scheduler_type == "onecycle":
        scheduler: Any = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, epochs=max_epochs, steps_per_epoch=steps_per_epoch
        )
    elif scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=1
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_pr = -1.0
    best_state = None
    best_epoch = 0
    best_tau = tau_end
    best_probs = np.zeros_like(y_va, dtype=np.float64)
    patience_left = patience
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        tau = tau_start - (tau_start - tau_end) * ((epoch - 1) / max(1, max_epochs - 1))
        for ev, c1, c2, br, cont, mask, tab, plen, tgt in iter_length_bucketed_batches(
            tr_tensors, batch_size=batch_size, shuffle=True, rng=rng
        ):
            optimizer.zero_grad(set_to_none=True)
            out = (
                model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
                if pass_tau
                else model(ev, c1, c2, br, cont, mask, tab, plen)
            )
            loss = binary_focal_loss_with_logits(
                out["logits"], tgt, pos_weight=pos_weight, gamma=focal_gamma
            )
            if "entropy_loss" in out and lambda_entropy > 0:
                loss = loss + lambda_entropy * out["entropy_loss"]
            if "balance_loss" in out and lambda_balance > 0:
                loss = loss + lambda_balance * out["balance_loss"]
            if "l1_norm" in out and lambda_l1 > 0:
                loss = loss + lambda_l1 * out["l1_norm"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler_type == "onecycle":
                scheduler.step()

        va_p = predict_model_probs(model, va_tensors, batch_size=4096, tau=tau, pass_tau=pass_tau)
        va_pr = float(average_precision_score(y_va, va_p))
        va_br = float(brier_score_loss(y_va, np.clip(va_p, 1e-6, 1.0 - 1e-6)))
        print(f"    [{exp_id}] ep {epoch}/{max_epochs} | val_PR={va_pr:.5f} | val_Brier={va_br:.4f}", flush=True)
        if scheduler_type == "plateau":
            scheduler.step(va_pr)
        elif scheduler_type == "cosine":
            scheduler.step()

        if va_pr > best_pr:
            best_pr = va_pr
            best_epoch = epoch
            best_tau = tau
            best_probs = va_p
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    fit_sec = round(time.perf_counter() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    metrics = evaluate_val_comprehensive(y_va, best_probs)
    row = {
        "experiment_id": exp_id,
        "phase": phase,
        "model_family": model_family,
        "feature_set": feature_set,
        "n_features": int(tr_tensors["tabular"].shape[1]),
        "loss_config": f"posw={pos_weight},focal_g={focal_gamma},ent={lambda_entropy},bal={lambda_balance}",
        "hyperparams": f"lr={lr},bs={batch_size},wd={weight_decay},sched={scheduler_type}",
        "fit_seconds": fit_sec,
        "best_epoch": best_epoch,
        **metrics,
    }
    append_experiment_registry(row)
    print(
        f"  [{exp_id:28s}] ep={best_epoch:2d} ({fit_sec:5.1f}s) | PR={metrics['val_pr_auc']:.5f} | "
        f"ROC={metrics['val_roc_auc']:.5f} | ECE={metrics['val_ece']:.4f} | Brier={metrics['val_brier']:.4f} | "
        f"Acc@0.5={metrics['val_acc_th05']*100:.3f}% | BestAcc={metrics['val_acc_opt']*100:.3f}% (Δ={metrics['val_acc_gain_vs_maj']*100:+.3f}%)",
        flush=True,
    )
    return model, best_probs, {"best_tau": best_tau, "metrics": metrics, "row": row}
