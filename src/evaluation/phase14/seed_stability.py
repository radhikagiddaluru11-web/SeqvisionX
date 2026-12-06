"""Phase 14 Section 8: Multi-Seed Stability Validation (Seeds 17, 42, 73, 101, 2026; Val Only)."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src.evaluation.cross_dataset.cross_domain_trainer import _load_rr_tensors, _train_easp_rr
from src.evaluation.phase14.sequence_ablation import _stratified_indices
from src.evaluation.phase14.statistical_tests import evaluate_full_metrics
from src.optimization.common import iter_length_bucketed_batches, predict_model_probs, set_all_seeds
from src.optimization.optimized_models import EASPNetV2
from src.optimization.phase10_models_and_ensembles import _load_v3_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"
SEEDS = [17, 42, 73, 101, 2026]


def _aggregate_seed_stats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    t_crit_4 = 2.776445  # two-sided 95% t-quantile for df = n - 1 = 4
    keys = ["val_pr_auc", "val_roc_auc", "val_f1_opt", "val_brier", "val_ece", "fit_seconds", "peak_mem_mb"]
    for k in keys:
        vals = np.array([float(r[k]) for r in runs], dtype=np.float64)
        mean_v = float(vals.mean())
        std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        half_w = t_crit_4 * std_v / np.sqrt(max(1, len(vals))) if len(vals) == 5 else 1.96 * std_v / np.sqrt(max(1, len(vals)))
        out[k] = {
            "mean": round(mean_v, 6),
            "std": round(std_v, 6),
            "min": round(float(vals.min()), 6),
            "max": round(float(vals.max()), 6),
            "ci95_low": round(mean_v - half_w, 6),
            "ci95_high": round(mean_v + half_w, 6),
        }
    return out


def run_seed_stability(
    seeds: list[int] = SEEDS,
    rees_easp_train_n: int = 150000,
    out_dir: Path = P14_OUT_DIR,
) -> dict[str, Any]:
    """Evaluate 5 independent random seeds strictly on train -> val for REES46 & Retailrocket."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    print(f"=== PHASE 14 SECTION 8: MULTI-SEED STABILITY ({seeds}) ===", flush=True)

    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols = list(schema["v3_pruned_cols"])
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}

    # 1. REES46 Multi-Seed
    tr_df = pd.read_parquet(REES_V3_DIR / "train_features_v3.parquet", columns=["target", *feat_cols])
    va_df = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", *feat_cols])
    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["target"].to_numpy(dtype=int)
    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["target"].to_numpy(dtype=int)
    del tr_df, va_df

    tr_t_all, _ = _load_v3_tensors("train", feat_cols, max_seq_len=50)
    va_t_full, _ = _load_v3_tensors("val", feat_cols, max_seq_len=50)
    sub_idx = _stratified_indices(tr_t_all["target"].numpy().astype(int), rees_easp_train_n, seed=42)
    tr_t_sub = {k: v[torch.from_numpy(sub_idx)] for k, v in tr_t_all.items()}
    del tr_t_all

    def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    rees_runs: dict[str, list[dict[str, Any]]] = {"lgbm_v3": [], "xgb_v3": [], "easp_v3_reduced_train": [], "ens_v3": []}
    for sd in seeds:
        # LightGBM
        tracemalloc.start()
        t0 = time.perf_counter()
        clf_l = lgb.LGBMClassifier(
            n_estimators=1000, num_leaves=95, learning_rate=0.025, min_child_samples=180,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=8.0,
            scale_pos_weight=1.0, metric="None", n_jobs=6, random_state=sd, verbose=-1,
        )
        clf_l.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric=_pr, callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        p_l = clf_l.predict_proba(X_va)[:, 1]
        fit_l = round(time.perf_counter() - t0, 2)
        _, peak_l = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rees_runs["lgbm_v3"].append({"seed": sd, "fit_seconds": fit_l, "peak_mem_mb": round(peak_l / 1048576.0, 2), **evaluate_full_metrics(y_va, p_l)})

        # XGBoost
        tracemalloc.start()
        t0 = time.perf_counter()
        clf_x = xgb.XGBClassifier(
            n_estimators=1000, max_depth=7, learning_rate=0.025, min_child_weight=120,
            subsample=0.85, colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=8.0,
            scale_pos_weight=1.0, eval_metric="aucpr", early_stopping_rounds=50,
            tree_method="hist", n_jobs=6, random_state=sd,
        )
        clf_x.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p_x = clf_x.predict_proba(X_va)[:, 1]
        fit_x = round(time.perf_counter() - t0, 2)
        _, peak_x = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rees_runs["xgb_v3"].append({"seed": sd, "fit_seconds": fit_x, "peak_mem_mb": round(peak_x / 1048576.0, 2), **evaluate_full_metrics(y_va, p_x)})

        # EASPNetV2 (documented stratified 150k train -> full 160k val)
        tracemalloc.start()
        t0 = time.perf_counter()
        set_all_seeds(sd)
        rng_e = np.random.default_rng(sd)
        mod_e = EASPNetV2(
            vocab_sizes=vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64,
            dropout=0.20, bottleneck_dim=24, num_trees=4, tree_depth=3, use_tree_head=True, tree_residual_weight=0.5,
        )
        opt = torch.optim.AdamW(mod_e.parameters(), lr=2.5e-3, weight_decay=3e-4)
        steps = max(1, (len(tr_t_sub["target"]) + 2047) // 2048)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, epochs=5, steps_per_epoch=steps)
        best_pr_e, best_p_e = -1.0, np.zeros_like(y_va, dtype=np.float64)
        for ep in range(1, 6):
            mod_e.train()
            tau = 1.0 - 0.65 * ((ep - 1) / 4.0)
            for ev, c1, c2, br, cont, mask, tab, plen, tgt in iter_length_bucketed_batches(tr_t_sub, 2048, True, rng_e):
                opt.zero_grad(set_to_none=True)
                out_e = mod_e(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out_e["logits"], tgt) + 0.005 * out_e["entropy_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod_e.parameters(), 1.0)
                opt.step()
                sched.step()
            vp = predict_model_probs(mod_e, va_t_full, batch_size=4096, tau=tau, pass_tau=True)
            vpr = float(average_precision_score(y_va, vp))
            if vpr > best_pr_e:
                best_pr_e, best_p_e = vpr, vp
        fit_e = round(time.perf_counter() - t0, 2)
        _, peak_e = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rees_runs["easp_v3_reduced_train"].append({"seed": sd, "fit_seconds": fit_e, "peak_mem_mb": round(peak_e / 1048576.0, 2), **evaluate_full_metrics(y_va, best_p_e)})

        p_ens = 0.20 * best_p_e + 0.40 * p_l + 0.40 * p_x
        rees_runs["ens_v3"].append({"seed": sd, "fit_seconds": round(fit_l + fit_x + fit_e, 2), "peak_mem_mb": round(max(peak_l, peak_x, peak_e) / 1048576.0, 2), **evaluate_full_metrics(y_va, p_ens)})
        print(f"  [REES seed={sd}] LGB_PR={rees_runs['lgbm_v3'][-1]['val_pr_auc']:.5f} XGB_PR={rees_runs['xgb_v3'][-1]['val_pr_auc']:.5f} EASP_PR={rees_runs['easp_v3_reduced_train'][-1]['val_pr_auc']:.5f} ENS_PR={rees_runs['ens_v3'][-1]['val_pr_auc']:.5f}", flush=True)

    del X_tr, X_va, tr_t_sub, va_t_full

    # 2. Retailrocket Full-Data Multi-Seed Stability (165k train -> 33.8k val)
    rr_schema = json.loads((RR_PROC_DIR / "rr_feature_schema.json").read_text(encoding="utf-8"))
    rr_cols = list(rr_schema["rr_native_cols"])
    rr_tr = pd.read_parquet(RR_PROC_DIR / "train_rr_features.parquet", columns=["target", *rr_cols])
    rr_va = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["target", *rr_cols])
    X_rr_tr = rr_tr[rr_cols].to_numpy(dtype=np.float32)
    y_rr_tr = rr_tr["target"].to_numpy(dtype=int)
    X_rr_va = rr_va[rr_cols].to_numpy(dtype=np.float32)
    y_rr_va = rr_va["target"].to_numpy(dtype=int)

    tr_rr_t, _ = _load_rr_tensors("train", RR_PROC_DIR, rr_cols, max_seq_len=50)
    va_rr_t, _ = _load_rr_tensors("val", RR_PROC_DIR, rr_cols, max_seq_len=50)
    rr_ckpt_e = torch.load(PROJECT_ROOT / "checkpoints" / "external" / "retailrocket" / "rr_easp_net_v3.pt", map_location="cpu", weights_only=False)
    rr_vocab = rr_ckpt_e["vocab_sizes"]

    rr_runs: dict[str, list[dict[str, Any]]] = {"rr_lgbm": [], "rr_xgb": [], "rr_easp_net": [], "rr_ens": []}
    for sd in seeds:
        tracemalloc.start()
        t0 = time.perf_counter()
        rl = lgb.LGBMClassifier(
            n_estimators=1000, num_leaves=63, learning_rate=0.03, min_child_samples=100,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=1.5, reg_lambda=6.0,
            scale_pos_weight=1.0, metric="None", n_jobs=6, random_state=sd, verbose=-1,
        )
        rl.fit(X_rr_tr, y_rr_tr, eval_set=[(X_rr_va, y_rr_va)], eval_metric=_pr, callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        pl = rl.predict_proba(X_rr_va)[:, 1]
        fit_rl = round(time.perf_counter() - t0, 2)
        _, mem_rl = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rr_runs["rr_lgbm"].append({"seed": sd, "fit_seconds": fit_rl, "peak_mem_mb": round(mem_rl / 1048576.0, 2), **evaluate_full_metrics(y_rr_va, pl)})

        tracemalloc.start()
        t0 = time.perf_counter()
        rx = xgb.XGBClassifier(
            n_estimators=1000, max_depth=6, learning_rate=0.03, min_child_weight=80,
            subsample=0.85, colsample_bytree=0.70, reg_alpha=1.5, reg_lambda=6.0,
            scale_pos_weight=1.0, eval_metric="aucpr", early_stopping_rounds=50,
            tree_method="hist", n_jobs=6, random_state=sd,
        )
        rx.fit(X_rr_tr, y_rr_tr, eval_set=[(X_rr_va, y_rr_va)], verbose=False)
        px = rx.predict_proba(X_rr_va)[:, 1]
        fit_rx = round(time.perf_counter() - t0, 2)
        _, mem_rx = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rr_runs["rr_xgb"].append({"seed": sd, "fit_seconds": fit_rx, "peak_mem_mb": round(mem_rx / 1048576.0, 2), **evaluate_full_metrics(y_rr_va, px)})

        tracemalloc.start()
        _, p_re, _, _, fit_re = _train_easp_rr(rr_vocab, len(rr_cols), tr_rr_t, va_rr_t, max_epochs=6, patience=2, lr=2.5e-3, batch_size=1024, seed=sd, name=f"rr_easp_sd{sd}")
        _, mem_re = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rr_runs["rr_easp_net"].append({"seed": sd, "fit_seconds": fit_re, "peak_mem_mb": round(mem_re / 1048576.0, 2), **evaluate_full_metrics(y_rr_va, p_re)})

        p_rens = 0.20 * p_re + 0.40 * pl + 0.40 * px
        rr_runs["rr_ens"].append({"seed": sd, "fit_seconds": round(fit_rl + fit_rx + fit_re, 2), "peak_mem_mb": round(max(mem_rl, mem_rx, mem_re) / 1048576.0, 2), **evaluate_full_metrics(y_rr_va, p_rens)})
        print(f"  [RR   seed={sd}] LGB_PR={rr_runs['rr_lgbm'][-1]['val_pr_auc']:.5f} XGB_PR={rr_runs['rr_xgb'][-1]['val_pr_auc']:.5f} EASP_PR={rr_runs['rr_easp_net'][-1]['val_pr_auc']:.5f} ENS_PR={rr_runs['rr_ens'][-1]['val_pr_auc']:.5f}", flush=True)

    out = {
        "evaluation_scope": "train_to_val_only_zero_test_access",
        "seeds": seeds,
        "cpu_resource_note": f"REES46 GBDTs use full 480k train -> 160k val; EASPNetV2 uses documented {rees_easp_train_n:,} stratified train -> full 160k val (5 epochs) across 5 seeds; Retailrocket uses full 165k train across all 5 seeds.",
        "rees46_seed_runs": rees_runs,
        "rees46_seed_summary": {m: _aggregate_seed_stats(r) for m, r in rees_runs.items()},
        "retailrocket_seed_runs": rr_runs,
        "retailrocket_seed_summary": {m: _aggregate_seed_stats(r) for m, r in rr_runs.items()},
    }
    (out_dir / "seed_stability_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
