"""Phase 7: Train, validate, checkpoint, and benchmark SeqDT, GRU, LSTM, Transformer, and EASP-Net."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.evaluation.metrics import (
    compute_by_completion_ratio,
    compute_classification_metrics,
    find_optimal_f1_threshold,
)
from src.feature_engineering.feature_validation import ALL_FEATURE_COLS
from src.models.easp_net import EASPNet, focal_bce_with_logits
from src.models.gru_model import GRUSequenceClassifier
from src.models.lstm_model import LSTMSequenceClassifier
from src.models.seq_backbone import PrefixSequenceDataset, load_sequence_split_tensors
from src.models.seqdt import tune_seqdt
from src.models.transformer_model import TransformerSequenceClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG = PROJECT_ROOT / "configs" / "model_configs.yaml"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _iter_length_bucketed_batches(
    tensors: dict[str, torch.Tensor],
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator | None = None,
):
    """Yield vectorized, batch-trimmed tensor slices without DataLoader overhead."""
    n = len(tensors["target"])
    lens = tensors["mask"].sum(dim=1).numpy().astype(np.float32)
    if shuffle:
        assert rng is not None
        # Add small noise so similar lengths group together while batch membership varies each epoch
        keys = lens + rng.uniform(0.0, 2.5, size=n).astype(np.float32)
        order = np.argsort(keys, kind="mergesort")
        starts = np.arange(0, n, batch_size)
        rng.shuffle(starts)
        batch_indices = [torch.from_numpy(order[s : min(s + batch_size, n)]) for s in starts]
    else:
        batch_indices = [torch.arange(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]

    for idx in batch_indices:
        m_sub = tensors["mask"][idx]
        L_max = max(1, int(m_sub.sum(dim=1).max().item()))
        yield (
            tensors["event_ids"][idx, :L_max],
            tensors["cat1_ids"][idx, :L_max],
            tensors["cat2_ids"][idx, :L_max],
            tensors["brand_ids"][idx, :L_max],
            tensors["cont_feats"][idx, :L_max],
            m_sub[:, :L_max],
            tensors["tabular"][idx],
            tensors["prefix_len"][idx],
            tensors["target"][idx],
        )


@torch.no_grad()
def predict_torch_model(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    batch_size: int = 4096,
    tau: float = 0.35,
    is_easp: bool = False,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    for ev, c1, c2, br, cont, mask, tab, plen, _ in _iter_length_bucketed_batches(
        tensors, batch_size=batch_size, shuffle=False
    ):
        if is_easp:
            out = model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
        else:
            out = model(ev, c1, c2, br, cont, mask, tab, plen)
        probs.append(torch.sigmoid(out["logits"]).cpu().numpy())
    return np.concatenate(probs, axis=0)


def train_torch_model(
    name: str,
    model: nn.Module,
    tr_tensors: dict[str, torch.Tensor],
    va_tensors: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    seed: int,
    is_easp: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    ncfg = cfg["neural"]
    ecfg = cfg["easp_net"]
    y_tr = tr_tensors["target"].numpy()
    y_va = va_tensors["target"].numpy()

    pos_cnt = float((y_tr > 0.5).sum())
    neg_cnt = float(len(y_tr) - pos_cnt)
    pos_weight_val = neg_cnt / max(pos_cnt, 1.0)
    bce_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(ncfg["lr"]),
        weight_decay=float(ncfg["weight_decay"]),
    )
    max_epochs = int(ncfg["max_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    batch_size = int(ncfg["batch_size"])

    best_val_pr = -1.0
    best_state = None
    best_epoch = 0
    best_tau = float(ecfg["tau_end"])
    patience_left = int(ncfg["patience"])
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tau = float(ecfg["tau_start"]) - (float(ecfg["tau_start"]) - float(ecfg["tau_end"])) * ((epoch - 1) / max(1, max_epochs - 1))
        total_loss = 0.0
        n_batches = 0

        for ev, c1, c2, br, cont, mask, tab, plen, tgt in _iter_length_bucketed_batches(
            tr_tensors, batch_size=batch_size, shuffle=True, rng=rng
        ):
            optimizer.zero_grad(set_to_none=True)
            if is_easp:
                out = model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
                cls_loss = focal_bce_with_logits(
                    out["logits"], tgt, pos_weight=pos_weight_val, gamma=float(ecfg["focal_gamma"])
                )
                loss = (
                    cls_loss
                    + float(ecfg["lambda_entropy"]) * out["entropy_loss"]
                    + float(ecfg["lambda_balance"]) * out["balance_loss"]
                    + float(ecfg["lambda_l1"]) * out["l1_norm"]
                )
            else:
                out = model(ev, c1, c2, br, cont, mask)
                loss = bce_criterion(out["logits"], tgt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = total_loss / max(1, n_batches)

        # Validation evaluation
        val_prob = predict_torch_model(
            model, va_tensors, batch_size=int(ncfg["eval_batch_size"]), tau=tau, is_easp=is_easp
        )
        val_bce = float(
            nn.functional.binary_cross_entropy(
                torch.from_numpy(np.clip(val_prob, 1e-6, 1.0 - 1e-6)).float(),
                torch.from_numpy(y_va).float(),
            ).item()
        )
        val_pr = float(average_precision_score(y_va, val_prob))
        ep_sec = round(time.perf_counter() - ep_t0, 1)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_bce": round(val_bce, 5),
            "val_pr_auc": round(val_pr, 5),
            "tau": round(tau, 3),
            "epoch_sec": ep_sec,
        })
        print(
            f"    [{name}] epoch {epoch:2d}/{max_epochs} ({ep_sec}s) | train_loss={train_loss:.4f} | "
            f"val_bce={val_bce:.4f} | val_pr_auc={val_pr:.4f}",
            flush=True,
        )

        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_epoch = epoch
            best_tau = tau
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = int(ncfg["patience"])
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"    [{name}] Early stopping at epoch {epoch} (best={best_epoch}).", flush=True)
                break

    fit_sec = round(time.perf_counter() - t0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return model, {
        "fit_seconds": fit_sec,
        "best_epoch": best_epoch,
        "best_tau": round(best_tau, 4),
        "num_parameters": int(n_params),
        "history": history,
    }


def train_and_evaluate_proposed(cfg_path: Path | str = DEFAULT_CFG) -> dict[str, Any]:
    t0_all = time.perf_counter()
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    seed = int(cfg["random_seed"])
    set_seed(seed)
    torch.set_num_threads(int(cfg["neural"]["num_torch_threads"]))

    feat_dir = Path(cfg["features_dir"])
    seq_dir = Path(cfg["sequences_dir"])
    ckpt_dir = Path(cfg["checkpoints_dir"])
    pred_dir = Path(cfg["predictions_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    vocabs = json.loads(Path(cfg["vocab_path"]).read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}
    proc = psutil.Process(os.getpid())

    # ------------------------------------------------------------------
    # Part A: SeqDT (unscaled interpretable features + length balancing)
    # ------------------------------------------------------------------
    print("Phase 7A: Tuning & training SeqDT...", flush=True)
    df_tr_u = pd.read_parquet(feat_dir / "train_features.parquet")
    df_va_u = pd.read_parquet(feat_dir / "val_features.parquet")
    df_te_u = pd.read_parquet(feat_dir / "test_clean_features.parquet")
    df_to_u = pd.read_parquet(feat_dir / "test_outage_features.parquet")

    X_tr = df_tr_u[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_tr = df_tr_u["target"].to_numpy(dtype=int)
    plen_tr = df_tr_u["prefix_len"].to_numpy(dtype=np.float32)

    X_va = df_va_u[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_va = df_va_u["target"].to_numpy(dtype=int)

    X_te = df_te_u[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_te = df_te_u["target"].to_numpy(dtype=int)
    r_te = df_te_u["completion_ratio"].to_numpy(dtype=float)

    X_to = df_to_u[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_to = df_to_u["target"].to_numpy(dtype=int)

    t_seqdt = time.perf_counter()
    seqdt_model, seqdt_params, _ = tune_seqdt(
        X_tr, y_tr, plen_tr, X_va, y_va, cfg["seqdt"], ALL_FEATURE_COLS, seed
    )
    seqdt_hpo_sec = round(time.perf_counter() - t_seqdt, 3)
    joblib.dump(seqdt_model, ckpt_dir / "seqdt.joblib")

    va_prob_dt = seqdt_model.predict_proba(X_va)[:, 1]
    opt_thresh_dt = find_optimal_f1_threshold(y_va, va_prob_dt)
    t_inf = time.perf_counter()
    te_prob_dt = seqdt_model.predict_proba(X_te)[:, 1]
    inf_ms_dt = round(1000.0 * (time.perf_counter() - t_inf) / (len(X_te) / 1000.0), 4)
    to_prob_dt = seqdt_model.predict_proba(X_to)[:, 1]

    results_models: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    def _record_model(
        mname: str,
        train_info: dict[str, Any],
        va_p: np.ndarray,
        te_p: np.ndarray,
        to_p: np.ndarray,
        thresh: float,
        inf_ms: float,
        m_va: pd.DataFrame,
        m_te: pd.DataFrame,
        m_to: pd.DataFrame,
        extra: dict[str, Any] | None = None,
    ) -> None:
        for sp_name, mdf, prob_arr in [("val", m_va, va_p), ("test_clean", m_te, te_p), ("test_outage", m_to, to_p)]:
            od = mdf.copy()
            od["prob"] = prob_arr.astype(np.float32)
            od["pred"] = (prob_arr >= thresh).astype(int)
            od.to_parquet(pred_dir / f"{mname}_{sp_name}.parquet", index=False, compression="zstd")

        val_m = compute_classification_metrics(m_va["target"].to_numpy(dtype=int), va_p, thresh)
        te_m = compute_classification_metrics(m_te["target"].to_numpy(dtype=int), te_p, thresh)
        to_m = compute_classification_metrics(m_to["target"].to_numpy(dtype=int), to_p, thresh)
        te_by = compute_by_completion_ratio(
            m_te["target"].to_numpy(dtype=int), te_p, m_te["completion_ratio"].to_numpy(dtype=float), thresh
        )
        results_models[mname] = {
            **train_info,
            **(extra or {}),
            "inference_ms_per_1k_prefixes": inf_ms,
            "val_metrics": val_m,
            "test_clean_metrics": te_m,
            "test_outage_metrics": to_m,
            "test_clean_by_completion": te_by,
        }
        fit_s = train_info.get("fit_seconds", 0.0)
        csv_rows.append({"model": mname, "split": "test_clean", "stage": "overall", "train_fit_sec": fit_s, "inf_ms_per_1k": inf_ms, **te_m})
        for stg, sm in te_by.items():
            csv_rows.append({"model": mname, "split": "test_clean", "stage": stg, "train_fit_sec": fit_s, "inf_ms_per_1k": inf_ms, **sm})
        csv_rows.append({"model": mname, "split": "test_outage", "stage": "overall", "train_fit_sec": fit_s, "inf_ms_per_1k": inf_ms, **to_m})
        print(
            f"  {mname:16s} | val PR-AUC={val_m['pr_auc']:.4f} | "
            f"test_clean PR-AUC={te_m['pr_auc']:.4f}, F1={te_m['f1']:.4f}, ROC-AUC={te_m['roc_auc']:.4f} | "
            f"inf={inf_ms} ms/1k",
            flush=True,
        )

    meta_cols = ["session_id", "user_id", "target", "completion_ratio", "prefix_len"]
    _record_model(
        "seqdt",
        {"best_params": seqdt_params, "hpo_total_seconds": seqdt_hpo_sec, "fit_seconds": seqdt_params["fit_seconds"]},
        va_prob_dt, te_prob_dt, to_prob_dt, opt_thresh_dt, inf_ms_dt,
        df_va_u[meta_cols], df_te_u[meta_cols], df_to_u[meta_cols],
        extra={"sample_rules_preview": seqdt_model.export_rules(max_depth=3)},
    )
    del df_tr_u, df_va_u, df_te_u, df_to_u, X_tr, X_va, X_te, X_to

    # ------------------------------------------------------------------
    # Part B: PyTorch Sequence Models (GRU, LSTM, Transformer) & EASP-Net
    # ------------------------------------------------------------------
    print("Phase 7B: Loading pre-padded sequence tensors into memory...", flush=True)
    max_len = int(cfg["neural"]["max_seq_len"])
    tr_t, _ = load_sequence_split_tensors(seq_dir / "train_prefixes.parquet", feat_dir / "train_features_scaled.parquet", ALL_FEATURE_COLS, max_len)
    va_t, m_va = load_sequence_split_tensors(seq_dir / "val_prefixes.parquet", feat_dir / "val_features_scaled.parquet", ALL_FEATURE_COLS, max_len)
    te_t, m_te = load_sequence_split_tensors(seq_dir / "test_clean_prefixes.parquet", feat_dir / "test_clean_features_scaled.parquet", ALL_FEATURE_COLS, max_len)
    to_t, m_to = load_sequence_split_tensors(seq_dir / "test_outage_prefixes.parquet", feat_dir / "test_outage_features_scaled.parquet", ALL_FEATURE_COLS, max_len)
    rss_after_load = proc.memory_info().rss / (1024**2)
    print(f"  Sequence tensors loaded | RSS={rss_after_load:.1f} MB", flush=True)

    ncfg = cfg["neural"]
    ecfg = cfg["easp_net"]
    neural_specs = [
        (
            "gru",
            False,
            lambda: GRUSequenceClassifier(
                vocab_sizes, d_model=int(ncfg["d_model"]), hidden_dim=int(ncfg["hidden_dim"]),
                num_layers=int(ncfg["num_layers"]), dropout=float(ncfg["dropout"]),
            ),
        ),
        (
            "lstm",
            False,
            lambda: LSTMSequenceClassifier(
                vocab_sizes, d_model=int(ncfg["d_model"]), hidden_dim=int(ncfg["hidden_dim"]),
                num_layers=int(ncfg["num_layers"]), dropout=float(ncfg["dropout"]),
            ),
        ),
        (
            "transformer",
            False,
            lambda: TransformerSequenceClassifier(
                vocab_sizes, max_seq_len=max_len, d_model=int(ncfg["d_model"]),
                nhead=int(ncfg["nhead"]), num_layers=int(ncfg["num_layers"]), dropout=float(ncfg["dropout"]),
            ),
        ),
        (
            "easp_net",
            True,
            lambda: EASPNet(
                vocab_sizes, tabular_dim=len(ALL_FEATURE_COLS),
                d_model=int(ncfg["d_model"]), hidden_dim=int(ncfg["hidden_dim"]),
                num_layers=int(ncfg["num_layers"]), dropout=float(ncfg["dropout"]),
                max_seq_len=max_len, bottleneck_dim=int(ecfg["bottleneck_dim"]),
                num_trees=int(ecfg["num_trees"]), tree_depth=int(ecfg["tree_depth"]),
                backbone_type="gru",
            ),
        ),
    ]

    peak_rss_mb = rss_after_load
    for mname, is_easp, builder in neural_specs:
        print(f"Training {mname}...", flush=True)
        model = builder()
        model, tr_info = train_torch_model(mname, model, tr_t, va_t, cfg, seed, is_easp=is_easp)

        best_tau = float(tr_info.get("best_tau", 0.35))
        torch.save(
            {
                "model_name": mname,
                "state_dict": model.state_dict(),
                "vocab_sizes": vocab_sizes,
                "tabular_dim": len(ALL_FEATURE_COLS),
                "config": cfg,
                "train_info": tr_info,
            },
            ckpt_dir / f"{mname}.pt",
        )

        va_p = predict_torch_model(model, va_t, batch_size=int(ncfg["eval_batch_size"]), tau=best_tau, is_easp=is_easp)
        opt_thresh = find_optimal_f1_threshold(m_va["target"].to_numpy(dtype=int), va_p)

        t_inf = time.perf_counter()
        te_p = predict_torch_model(model, te_t, batch_size=int(ncfg["eval_batch_size"]), tau=best_tau, is_easp=is_easp)
        inf_ms = round(1000.0 * (time.perf_counter() - t_inf) / (len(m_te) / 1000.0), 4)
        to_p = predict_torch_model(model, to_t, batch_size=int(ncfg["eval_batch_size"]), tau=best_tau, is_easp=is_easp)

        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024**2))
        _record_model(mname, tr_info, va_p, te_p, to_p, opt_thresh, inf_ms, m_va, m_te, m_to)

    res_dir = PROJECT_ROOT / "results"
    pd.DataFrame(csv_rows).to_csv(res_dir / "proposed_results.csv", index=False)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_seconds": round(time.perf_counter() - t0_all, 2),
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "models": results_models,
    }
    (res_dir / "proposed_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_proposed_report(summary, res_dir / "proposed_model_report.md")
    return summary


def _write_proposed_report(summary: dict[str, Any], out_md: Path) -> None:
    base = json.loads((PROJECT_ROOT / "results" / "baseline_results.json").read_text(encoding="utf-8"))
    dt_base = base["models"]["decision_tree"]["test_clean_metrics"]
    lgb_base = base["models"]["lightgbm"]["test_clean_metrics"]

    lines = [
        "# Phase 7: Sequence Models, SeqDT & EASP-Net Experimental Report",
        "",
        f"**Generated:** {summary['generated_at']}  ",
        f"**Total Runtime:** {summary['total_seconds']}s | **Peak RSS:** {summary['peak_process_rss_mb']} MB  ",
        "",
        "## 1. Overall `test_clean` Performance (320,000 Prefixes, 10.51% Positives)",
        "",
        "| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Brier | Fit (s) | Inf (ms/1k) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| *Baseline Decision Tree* | {dt_base['pr_auc']:.4f} | {dt_base['roc_auc']:.4f} | {dt_base['f1']:.4f} | {dt_base['precision']:.4f} | {dt_base['recall']:.4f} | {dt_base['brier_score']:.4f} | {base['models']['decision_tree']['fit_seconds']:.2f} | {base['models']['decision_tree']['inference_ms_per_1k_prefixes']:.3f} |",
        f"| *Baseline LightGBM* | {lgb_base['pr_auc']:.4f} | {lgb_base['roc_auc']:.4f} | {lgb_base['f1']:.4f} | {lgb_base['precision']:.4f} | {lgb_base['recall']:.4f} | {lgb_base['brier_score']:.4f} | {base['models']['lightgbm']['fit_seconds']:.2f} | {base['models']['lightgbm']['inference_ms_per_1k_prefixes']:.3f} |",
    ]
    for mname, info in summary["models"].items():
        m = info["test_clean_metrics"]
        lines.append(
            f"| **`{mname}`** | **{m['pr_auc']:.4f}** | {m['roc_auc']:.4f} | **{m['f1']:.4f}** | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['brier_score']:.4f} | "
            f"{info['fit_seconds']:.2f} | {info['inference_ms_per_1k_prefixes']:.3f} |"
        )
    lines.extend([
        "",
        "## 2. Early Completion Performance (`test_clean` PR-AUC / F1)",
        "",
        "| Model | 20% PR-AUC (F1) | 40% PR-AUC (F1) | 60% PR-AUC (F1) | 80% PR-AUC (F1) |",
        "|---|---:|---:|---:|---:|",
    ])
    for mname, info in summary["models"].items():
        bc = info["test_clean_by_completion"]
        cells = [f"{bc[s]['pr_auc']:.4f} ({bc[s]['f1']:.4f})" for s in ("20%", "40%", "60%", "80%")]
        lines.append(f"| `{mname}` | " + " | ".join(cells) + " |")
    out_md.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    train_and_evaluate_proposed()
