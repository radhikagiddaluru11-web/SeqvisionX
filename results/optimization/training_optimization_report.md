# Phase 3: Training, Loss Function & Calibration Optimization Report

## 1. Key Diagnostic Discovery on Original `EASP-Net v1` Tree Bottleneck

Testing original `EASP-Net v1` without `pos_weight=9.94` revealed that its pure `DifferentiableTreeHead` (`leaf_logits=0`, no residual linear skip) collapses to near-random predictions (`ROC-AUC ≈ 0.51`) unless forced with extreme `pos_weight=9.94`, which in turn severely distorts probability calibration (`ECE = 0.4055`, `Brier = 0.2486` on `val`).

| `EASP-Net v1` Run | Val PR-AUC | Val ROC-AUC | Val ECE | Val Brier | Observation |
|---|---:|---:|---:|---:|---|
| `P3_V1_T0_orig_posw_focal1` | 0.24255 | 0.69618 | 0.4055 | 0.2486 | Original weighted focal BCE keeps leaves active but severely distorts calibration (ECE=0.4055) |
| `P3_V1_T1_unweighted_bce` | 0.09582 | 0.51274 | 0.3474 | 0.2049 | EASPNet v1 tree bottleneck collapses without pos_weight |
| `P3_V1_T2_mild_posw2_bce` | 0.09920 | 0.52404 | 0.3476 | 0.2051 | EASPNet v1 tree bottleneck still collapses at pos_weight=2.0 |
| `P3_V1_T3_focal_g15_unweighted` | 0.09516 | 0.50877 | 0.3486 | 0.2057 | EASPNet v1 collapses under unweighted focal loss |

## 2. Controlled Loss, LR, Batch Size, Regularization & Scheduler Optimization (`EASPNetV2`, `200k train -> 160k val`)

- **Best Val PR-AUC:** `P3_V2_T3_focal_g15_unweighted` (`PR-AUC=0.25633`, `ROC-AUC=0.71011`, `Brier=0.10267`, `ECE=0.15666`)
- **Best Val Calibration (Brier):** `P3_V2_T4_bce_lr1e3_bs1024_wd5e4` (`Brier=0.07738`, `ECE=0.00211`, `Acc@0.5=90.832%`, `BestAcc=90.841%`)

| Experiment ID | Loss | Hyperparams | Ep | PR-AUC | ROC-AUC | Brier | ECE | Acc@0.5 | Best Val Acc (Gain) | F1 (opt) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P3_V2_T0_orig_posw_focal1` | `posw=9.979,focal_g=1.0,ent=0.005,bal=0.0` | `lr=0.002,bs=2048,wd=0.0001,sched=cosine` | 3 | 0.25392 | 0.70727 | 0.2316 | 0.3888 | 61.799% | 90.858% (+0.143%) | 0.2991 |
| `P3_V2_T1_unweighted_bce` | `posw=1.0,focal_g=0.0,ent=0.005,bal=0.0` | `lr=0.002,bs=2048,wd=0.0001,sched=cosine` | 3 | 0.25542 | 0.70932 | 0.0775 | 0.0042 | 90.827% | 90.853% (+0.138%) | 0.2987 |
| `P3_V2_T2_mild_posw2_bce` | `posw=2.0,focal_g=0.0,ent=0.005,bal=0.0` | `lr=0.002,bs=2048,wd=0.0001,sched=cosine` | 6 | 0.25604 | 0.71100 | 0.0832 | 0.0665 | 90.576% | 90.856% (+0.141%) | 0.3002 |
| `P3_V2_T3_focal_g15_unweighted` | `posw=1.0,focal_g=1.5,ent=0.005,bal=0.0` | `lr=0.002,bs=2048,wd=0.0001,sched=cosine` | 6 | 0.25633 | 0.71011 | 0.1027 | 0.1567 | 90.818% | 90.871% (+0.156%) | 0.3001 |
| `P3_V2_T4_bce_lr1e3_bs1024_wd5e4` | `posw=1.0,focal_g=0.0,ent=0.005,bal=0.0` | `lr=0.001,bs=1024,wd=0.0005,sched=cosine` | 4 | 0.25575 | 0.71044 | 0.0774 | 0.0021 | 90.832% | 90.841% (+0.126%) | 0.2996 |
| `P3_V2_T5_bce_onecycle_lr3e3_d20` | `posw=1.0,focal_g=0.0,ent=0.005,bal=0.0` | `lr=0.003,bs=2048,wd=0.0003,sched=onecycle` | 5 | 0.25598 | 0.71042 | 0.0774 | 0.0022 | 90.835% | 90.843% (+0.128%) | 0.3003 |
| `P3_V2_T6_bce_plateau_d25_wd1e3` | `posw=1.0,focal_g=0.0,ent=0.005,bal=0.0` | `lr=0.002,bs=2048,wd=0.001,sched=plateau` | 3 | 0.25587 | 0.70840 | 0.0774 | 0.0040 | 90.831% | 90.858% (+0.143%) | 0.3004 |
