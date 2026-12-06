# Phase 6–8: Final Optimization Report on Untouched `test_clean` & `test_outage`

**Test Set (`test_clean`):** `320,000` prefixes (`33,624` positive = `10.5075%`, **Majority-Class Accuracy Baseline = `89.4925%`**)
**Outage Stress Set (`test_outage`):** `80,000` prefixes (`1,256` positive = `1.57%`)
**Hybrid Blend Weight (Selected on `val`):** `w_easp = 0.15`, `w_lgbm = 0.85`

## 1. Accuracy & High-Precision Operating Point (`test_clean`, `th` Selected Strictly on `val`)

| Model | Val-Selected Th | Accuracy | Δ vs Majority (89.49%) | Precision | Purchase Recall | FPR | PR-AUC | ROC-AUC | Confusion (`TN / FP / FN / TP`) | Inf (ms/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *Majority-Class Baseline* | — | **89.4925%** | +0.000% | 0.0% | 0.00% | 0.00% | — | 0.5000 | `286376 / 0 / 33624 / 0` | 0.000 |
| **`opt_easp_net_v2` (`th_acc_val`)** | 0.4990 | **89.519%** | +0.027% | 50.9% | 7.40% | 0.84% | 0.2758 | 0.7178 | `283975 / 2401 / 31137 / 2487` | 61.75 |
| `opt_easp_net_v2` (`th=0.50`) | 0.5000 | 89.518% | +0.025% | 50.8% | 7.32% | 0.83% | 0.2758 | 0.7178 | `283996 / 2380 / 31163 / 2461` | 61.75 |
| **`opt_gru` (`th_acc_val`)** | 0.4890 | **89.495%** | +0.003% | 50.1% | 5.99% | 0.70% | 0.2724 | 0.7165 | `284369 / 2007 / 31609 / 2015` | 57.24 |
| `opt_gru` (`th=0.50`) | 0.5000 | 89.505% | +0.012% | 50.6% | 5.14% | 0.59% | 0.2724 | 0.7165 | `284686 / 1690 / 31895 / 1729` | 57.24 |
| **`opt_lightgbm_v2` (`th_acc_val`)** | 0.4610 | **89.530%** | +0.038% | 51.2% | 7.74% | 0.87% | 0.2788 | 0.7213 | `283894 / 2482 / 31022 / 2602` | 4.17 |
| `opt_lightgbm_v2` (`th=0.50`) | 0.5000 | 89.547% | +0.055% | 52.8% | 4.90% | 0.51% | 0.2788 | 0.7213 | `284904 / 1472 / 31976 / 1648` | 4.17 |
| **`opt_xgboost_v2` (`th_acc_val`)** | 0.4910 | **89.532%** | +0.039% | 51.5% | 6.33% | 0.70% | 0.2786 | 0.7219 | `284372 / 2004 / 31495 / 2129` | 1.80 |
| `opt_xgboost_v2` (`th=0.50`) | 0.5000 | 89.540% | +0.047% | 52.0% | 5.77% | 0.63% | 0.2786 | 0.7219 | `284586 / 1790 / 31683 / 1941` | 1.80 |
| **`opt_seqdt_v2` (`th_acc_val`)** | 0.4780 | **89.495%** | +0.002% | 50.1% | 5.55% | 0.65% | 0.2518 | 0.6974 | `284516 / 1860 / 31757 / 1867` | 0.14 |
| `opt_seqdt_v2` (`th=0.50`) | 0.5000 | 89.495% | +0.002% | 50.1% | 5.55% | 0.65% | 0.2518 | 0.6974 | `284516 / 1860 / 31757 / 1867` | 0.14 |
| **`hybrid_easp_lgbm` (`th_acc_val`)** | 0.4680 | **89.538%** | +0.045% | 51.5% | 7.43% | 0.82% | 0.2802 | 0.7224 | `284023 / 2353 / 31127 / 2497` | 65.92 |
| `hybrid_easp_lgbm` (`th=0.50`) | 0.5000 | 89.558% | +0.065% | 53.2% | 5.10% | 0.53% | 0.2802 | 0.7224 | `284870 / 1506 / 31910 / 1714` | 65.92 |

## 2. F1-Optimized Operating Point Comparison vs Original Benchmarks (`test_clean`)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Orig Logistic Regression* | 0.2553 | 0.6987 | 0.3217 | 29.65% | 35.16% | 84.42% | 0.2305 | — |
| *Orig LightGBM* | 0.2688 | 0.7077 | 0.3226 | 27.62% | 38.78% | 82.89% | 0.2181 | — |
| *Orig SeqDT* | 0.2513 | 0.6900 | 0.3071 | 24.73% | 40.49% | 80.80% | 0.2288 | — |
| *Orig EASP-Net v1* | 0.2618 | 0.7131 | 0.3296 | 28.29% | 39.49% | 83.12% | 0.2298 | — |
| **`opt_seqdt_v2`** | **0.2518** | **0.6974** | **0.3144** | 25.97% | 39.84% | 81.74% | 0.0873 | 0.0078 |
| **`opt_gru`** | **0.2724** | **0.7165** | **0.3294** | 27.39% | 41.29% | 82.33% | 0.0860 | 0.0078 |
| **`opt_easp_net_v2`** | **0.2758** | **0.7178** | **0.3326** | 29.37% | 38.33% | 83.83% | 0.0858 | 0.0090 |
| **`opt_xgboost_v2`** | **0.2786** | **0.7219** | **0.3317** | 27.90% | 40.89% | 82.69% | 0.0856 | 0.0031 |
| **`opt_lightgbm_v2`** | **0.2788** | **0.7213** | **0.3320** | 27.02% | 43.06% | 81.79% | 0.0856 | 0.0033 |
| **`hybrid_easp_lgbm`** | **0.2802** | **0.7224** | **0.3343** | 28.34% | 40.77% | 82.94% | 0.0855 | 0.0037 |

## 3. Prefix-Level Breakdown (`test_clean` at `20% / 40% / 60% / 80%` Completion)

| Model | Stage | PR-AUC | ROC-AUC | Acc (`th_acc`) | Prec / Rec (`th_acc`) | F1 (`th_f1`) | Acc (`th_f1`) |
|---|---|---:|---:|---:|---|---:|---:|
| `opt_easp_net_v2` | 20% | 0.1790 | 0.6360 | 89.487% | 49.0% / 1.20% | 0.1885 | 85.53% |
| `opt_easp_net_v2` | 40% | 0.2533 | 0.6947 | 89.530% | 51.5% / 6.17% | 0.3009 | 84.20% |
| `opt_easp_net_v2` | 60% | 0.3049 | 0.7435 | 89.561% | 51.8% / 9.29% | 0.3718 | 83.41% |
| `opt_easp_net_v2` | 80% | 0.3450 | 0.7863 | 89.499% | 50.1% / 12.92% | 0.4074 | 82.19% |
| `opt_lightgbm_v2` | 20% | 0.1819 | 0.6400 | 89.480% | 47.5% / 1.12% | 0.2150 | 82.88% |
| `opt_lightgbm_v2` | 40% | 0.2556 | 0.6985 | 89.514% | 50.9% / 5.96% | 0.3067 | 82.67% |
| `opt_lightgbm_v2` | 60% | 0.3086 | 0.7468 | 89.590% | 52.4% / 10.18% | 0.3656 | 81.48% |
| `opt_lightgbm_v2` | 80% | 0.3474 | 0.7887 | 89.536% | 50.8% / 13.69% | 0.3987 | 80.14% |
| `hybrid_easp_lgbm` | 20% | 0.1824 | 0.6409 | 89.483% | 47.9% / 1.08% | 0.2023 | 84.35% |
| `hybrid_easp_lgbm` | 40% | 0.2569 | 0.6996 | 89.529% | 51.5% / 5.79% | 0.3066 | 83.68% |
| `hybrid_easp_lgbm` | 60% | 0.3101 | 0.7479 | 89.596% | 52.7% / 9.65% | 0.3698 | 82.48% |
| `hybrid_easp_lgbm` | 80% | 0.3496 | 0.7898 | 89.543% | 50.9% / 13.18% | 0.4060 | 81.27% |

## 4. Logging Outage Stress Split (`test_outage`, 80,000 Prefixes, 1.57% Positive Rate)

| Model | ROC-AUC (vs Orig) | PR-AUC | Accuracy (`th_acc_val`) | Accuracy (`th_f1_val`) |
|---|---:|---:|---:|---:|
| `opt_easp_net_v2` | 0.6564 (vs 0.6512) | 0.0291 | 94.50% | 83.27% |
| `opt_gru` | 0.6510 | 0.0294 | 95.52% | 81.79% |
| `opt_lightgbm_v2` | 0.6870 (vs 0.6490) | 0.0415 | 94.97% | 83.07% |
| `opt_xgboost_v2` | **0.6944** (vs 0.6514) | **0.0443** | 95.58% | 84.19% |
| `opt_seqdt_v2` | 0.6368 (vs 0.6350) | 0.0273 | 95.43% | 82.06% |
| `hybrid_easp_lgbm` | 0.6833 | 0.0395 | 95.02% | 83.67% |

## 5. Saved Optimization Artifacts & Leakage-Integrity Verification
- **Saved Separate Checkpoints (`checkpoints/optimization/`):** `opt_easp_net_v2.pt`, `opt_gru.pt`, `opt_lightgbm_v2.joblib`, `opt_xgboost_v2.joblib`, `opt_seqdt_v2.joblib`, `tabular_scaler_v2.joblib`, `train_categorical_priors.joblib`, `feature_schema_v2.json`.
- **Original Benchmarks & Checkpoints Preserved:** Zero files in `checkpoints/baselines/`, `checkpoints/proposed/`, or `results/final_model_comparison.*` were modified.
- **Anti-Leakage Audit:** `0` user/session overlaps across `train`/`val`/`test_clean`, `0` purchase tokens in inputs, `completion_ratio` excluded from all `89` selected features, and all categorical priors & thresholds computed strictly on `train` / `val`.
