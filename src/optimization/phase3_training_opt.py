"""Phase 3: Loss Function, Regularization, LR Scheduling & Calibration Optimization (Train + Val ONLY)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.optimization.common import (
    OPT_CKPT_DIR,
    OPT_RESULTS_DIR,
    load_v2_sequence_tensors,
    run_torch_training_experiment,
)
from src.optimization.optimized_models import EASPNetV2


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Observed earlier on EASP-Net v1 (200k train -> 160k val) demonstrating why v1 tree bottleneck collapses under unweighted BCE:
V1_BASELINE_FINDINGS = [
    {"exp_id": "P3_V1_T0_orig_posw_focal1", "val_pr_auc": 0.24255, "val_roc_auc": 0.69618, "val_ece": 0.4055, "val_brier": 0.2486, "note": "Original weighted focal BCE keeps leaves active but severely distorts calibration (ECE=0.4055)"},
    {"exp_id": "P3_V1_T1_unweighted_bce", "val_pr_auc": 0.09582, "val_roc_auc": 0.51274, "val_ece": 0.3474, "val_brier": 0.2049, "note": "EASPNet v1 tree bottleneck collapses without pos_weight"},
    {"exp_id": "P3_V1_T2_mild_posw2_bce", "val_pr_auc": 0.09920, "val_roc_auc": 0.52404, "val_ece": 0.3476, "val_brier": 0.2051, "note": "EASPNet v1 tree bottleneck still collapses at pos_weight=2.0"},
    {"exp_id": "P3_V1_T3_focal_g15_unweighted", "val_pr_auc": 0.09516, "val_roc_auc": 0.50877, "val_ece": 0.3486, "val_brier": 0.2057, "note": "EASPNet v1 collapses under unweighted focal loss"},
]


def run_phase3_training_optimization() -> dict[str, Any]:
    torch.set_num_threads(6)
    schema = json.loads((OPT_CKPT_DIR / "feature_schema_v2.json").read_text(encoding="utf-8"))
    feat_cols = schema["selected_feature_cols"]  # F3_expanded_nonredundant (89 features)
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}

    print("=== PHASE 3: TRAINING, LOSS & CALIBRATION OPTIMIZATION (EASPNetV2, 200k TRAIN -> 160k VAL) ===", flush=True)
    tr_sub, _ = load_v2_sequence_tensors("train", feat_cols, max_seq_len=50, subsample_n=200000, seed=42)
    va_full, _ = load_v2_sequence_tensors("val", feat_cols, max_seq_len=50, subsample_n=None, seed=42)

    y_tr = tr_sub["target"].numpy()
    pos_cnt = float((y_tr > 0.5).sum())
    orig_pos_w = round((len(y_tr) - pos_cnt) / max(pos_cnt, 1.0), 3)

    configs = [
        dict(
            exp_id="P3_V2_T0_orig_posw_focal1",
            lr=2e-3, weight_decay=1e-4, batch_size=2048, dropout=0.15,
            pos_weight=orig_pos_w, focal_gamma=1.0, scheduler_type="cosine",
            lambda_entropy=0.005, lambda_balance=0.0,
        ),
        dict(
            exp_id="P3_V2_T1_unweighted_bce",
            lr=2e-3, weight_decay=1e-4, batch_size=2048, dropout=0.15,
            pos_weight=1.0, focal_gamma=0.0, scheduler_type="cosine",
            lambda_entropy=0.005, lambda_balance=0.0,
        ),
        dict(
            exp_id="P3_V2_T2_mild_posw2_bce",
            lr=2e-3, weight_decay=1e-4, batch_size=2048, dropout=0.15,
            pos_weight=2.0, focal_gamma=0.0, scheduler_type="cosine",
            lambda_entropy=0.005, lambda_balance=0.0,
        ),
        dict(
            exp_id="P3_V2_T3_focal_g15_unweighted",
            lr=2e-3, weight_decay=1e-4, batch_size=2048, dropout=0.15,
            pos_weight=1.0, focal_gamma=1.5, scheduler_type="cosine",
            lambda_entropy=0.005, lambda_balance=0.0,
        ),
        dict(
            exp_id="P3_V2_T4_bce_lr1e3_bs1024_wd5e4",
            lr=1e-3, weight_decay=5e-4, batch_size=1024, dropout=0.20,
            pos_weight=1.0, focal_gamma=0.0, scheduler_type="cosine",
            lambda_entropy=0.005, lambda_balance=0.0,
        ),
        dict(
            exp_id="P3_V2_T5_bce_onecycle_lr3e3_d20",
            lr=3e-3, weight_decay=3e-4, batch_size=2048, dropout=0.20,
            pos_weight=1.0, focal_gamma=0.0, scheduler_type="onecycle",
            lambda_entropy=0.005, lambda_balance=0.0,
        ),
        dict(
            exp_id="P3_V2_T6_bce_plateau_d25_wd1e3",
            lr=2e-3, weight_decay=1e-3, batch_size=2048, dropout=0.25,
            pos_weight=1.0, focal_gamma=0.0, scheduler_type="plateau",
            lambda_entropy=0.005, lambda_balance=0.0,
        ),
    ]

    results = []
    for c in configs:
        model = EASPNetV2(
            vocab_sizes=vocab_sizes,
            tabular_dim=len(feat_cols),
            d_model=64,
            hidden_dim=64,
            num_layers=1,
            dropout=float(c["dropout"]),
            max_seq_len=50,
            bottleneck_dim=24,
            num_trees=4,
            tree_depth=3,
            use_tree_head=True,
            tree_residual_weight=0.5,
        )
        _, _, res = run_torch_training_experiment(
            exp_id=str(c["exp_id"]),
            phase="phase3_training",
            model_family="easp_net_v2",
            feature_set="F3_expanded_nonredundant",
            model=model,
            tr_tensors=tr_sub,
            va_tensors=va_full,
            lr=float(c["lr"]),
            weight_decay=float(c["weight_decay"]),
            batch_size=int(c["batch_size"]),
            max_epochs=6,
            patience=2,
            pos_weight=float(c["pos_weight"]),
            focal_gamma=float(c["focal_gamma"]),
            scheduler_type=str(c["scheduler_type"]),
            lambda_entropy=float(c["lambda_entropy"]),
            lambda_balance=float(c["lambda_balance"]),
        )
        results.append(res["row"])

    best_pr = max(results, key=lambda r: r["val_pr_auc"])
    best_cal = min(results, key=lambda r: r["val_brier"])

    lines = [
        "# Phase 3: Training, Loss Function & Calibration Optimization Report",
        "",
        "## 1. Key Diagnostic Discovery on Original `EASP-Net v1` Tree Bottleneck",
        "",
        "Testing original `EASP-Net v1` without `pos_weight=9.94` revealed that its pure `DifferentiableTreeHead` (`leaf_logits=0`, no residual linear skip) collapses to near-random predictions (`ROC-AUC ≈ 0.51`) unless forced with extreme `pos_weight=9.94`, which in turn severely distorts probability calibration (`ECE = 0.4055`, `Brier = 0.2486` on `val`).",
        "",
        "| `EASP-Net v1` Run | Val PR-AUC | Val ROC-AUC | Val ECE | Val Brier | Observation |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for v in V1_BASELINE_FINDINGS:
        lines.append(f"| `{v['exp_id']}` | {v['val_pr_auc']:.5f} | {v['val_roc_auc']:.5f} | {v['val_ece']:.4f} | {v['val_brier']:.4f} | {v['note']} |")

    lines += [
        "",
        "## 2. Controlled Loss, LR, Batch Size, Regularization & Scheduler Optimization (`EASPNetV2`, `200k train -> 160k val`)",
        "",
        f"- **Best Val PR-AUC:** `{best_pr['experiment_id']}` (`PR-AUC={best_pr['val_pr_auc']:.5f}`, `ROC-AUC={best_pr['val_roc_auc']:.5f}`, `Brier={best_pr['val_brier']:.5f}`, `ECE={best_pr['val_ece']:.5f}`)",
        f"- **Best Val Calibration (Brier):** `{best_cal['experiment_id']}` (`Brier={best_cal['val_brier']:.5f}`, `ECE={best_cal['val_ece']:.5f}`, `Acc@0.5={best_cal['val_acc_th05']*100:.3f}%`, `BestAcc={best_cal['val_acc_opt']*100:.3f}%`)",
        "",
        "| Experiment ID | Loss | Hyperparams | Ep | PR-AUC | ROC-AUC | Brier | ECE | Acc@0.5 | Best Val Acc (Gain) | F1 (opt) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['experiment_id']}` | `{r['loss_config']}` | `{r['hyperparams']}` | {r['best_epoch']} | "
            f"{r['val_pr_auc']:.5f} | {r['val_roc_auc']:.5f} | {r['val_brier']:.4f} | {r['val_ece']:.4f} | "
            f"{r['val_acc_th05']*100:.3f}% | {r['val_acc_opt']*100:.3f}% ({r['val_acc_gain_vs_maj']*100:+.3f}%) | {r['val_f1_opt']:.4f} |"
        )
    (OPT_RESULTS_DIR / "training_optimization_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OPT_RESULTS_DIR / "phase3_results.json").write_text(json.dumps({"v1_findings": V1_BASELINE_FINDINGS, "v2_results": results, "best_pr": best_pr, "best_cal": best_cal}, indent=2), encoding="utf-8")
    return {"results": results, "best_pr": best_pr, "best_cal": best_cal}


if __name__ == "__main__":
    run_phase3_training_optimization()
