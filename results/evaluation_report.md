# Phase 9: Comprehensive Model Evaluation, Ablations & Validation Report

**Generated:** 2026-12-01 21:43:12  
**Evaluation Runtime:** 1174.98s | **Process RSS:** 964.54 MB

## 1. Master 10-Model Comparison (`test_clean`: 320,000 Prefixes, 10.51% Positive Rate)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier | Fit (s) | Inf (ms/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | **0.2553** | 0.6987 | **0.3217** | 0.2965 | 0.3516 | 0.8442 | 0.2305 | 11.00 | 0.100 |
| Decision Tree | **0.2515** | 0.6921 | **0.3044** | 0.2391 | 0.4188 | 0.7989 | 0.2291 | 8.05 | 0.087 |
| Random Forest | **0.2664** | 0.7051 | **0.3196** | 0.2681 | 0.3958 | 0.8229 | 0.2121 | 72.04 | 5.278 |
| XGBoost | **0.2684** | 0.7078 | **0.3217** | 0.2703 | 0.3971 | 0.8240 | 0.2196 | 21.13 | 0.923 |
| LightGBM | **0.2688** | 0.7077 | **0.3226** | 0.2762 | 0.3878 | 0.8289 | 0.2181 | 21.24 | 4.069 |
| SeqDT (Proposed) | **0.2513** | 0.6900 | **0.3071** | 0.2473 | 0.4049 | 0.8080 | 0.2288 | 10.46 | 0.368 |
| GRU | **0.2636** | 0.7008 | **0.3208** | 0.2730 | 0.3890 | 0.8269 | 0.2241 | 238.80 | 94.943 |
| LSTM | **0.2633** | 0.7021 | **0.3189** | 0.2671 | 0.3956 | 0.8224 | 0.2229 | 331.42 | 57.485 |
| Transformer | **0.2621** | 0.7009 | **0.3221** | 0.2826 | 0.3744 | 0.8344 | 0.2128 | 669.20 | 166.193 |
| EASP-Net (Proposed) | **0.2618** | 0.7131 | **0.3296** | 0.2829 | 0.3949 | 0.8312 | 0.2298 | 382.16 | 54.877 |

## 2. Early Prediction Performance Across 20% / 40% / 60% / 80% Checkpoints (`test_clean`)

| Model | 20% PR-AUC (F1) | 40% PR-AUC (F1) | 60% PR-AUC (F1) | 80% PR-AUC (F1) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.1566 (0.1130) | 0.2315 (0.2917) | 0.2846 (0.3624) | 0.3230 (0.3951) |
| Decision Tree | 0.1532 (0.1923) | 0.2281 (0.2827) | 0.2824 (0.3359) | 0.3190 (0.3718) |
| Random Forest | 0.1612 (0.1780) | 0.2408 (0.2953) | 0.2984 (0.3558) | 0.3388 (0.3947) |
| XGBoost | 0.1651 (0.1648) | 0.2458 (0.2975) | 0.2990 (0.3564) | 0.3390 (0.3907) |
| LightGBM | 0.1647 (0.1525) | 0.2445 (0.2973) | 0.3007 (0.3589) | 0.3412 (0.3913) |
| SeqDT (Proposed) | 0.1524 (0.1892) | 0.2279 (0.2860) | 0.2824 (0.3399) | 0.3186 (0.3781) |
| GRU | 0.1664 (0.1800) | 0.2398 (0.2978) | 0.2951 (0.3558) | 0.3339 (0.3878) |
| LSTM | 0.1674 (0.1828) | 0.2395 (0.2947) | 0.2951 (0.3536) | 0.3325 (0.3839) |
| Transformer | 0.1682 (0.1775) | 0.2379 (0.2941) | 0.2923 (0.3604) | 0.3297 (0.3942) |
| EASP-Net (Proposed) | 0.1764 (0.1958) | 0.2411 (0.3028) | 0.2928 (0.3657) | 0.3233 (0.3976) |

## 3. Bootstrap 95% CIs & Paired Statistical Significance (`test_clean`)

| Comparison | ΔPR-AUC (p) | ΔROC-AUC (p) | ΔF1 (p) | McNemar (n10 / n01, p) |
|---|---:|---:|---:|---:|
| `easp_net_vs_lightgbm_overall` | -0.00700 (p=0.0) | +0.00541 (p=0.0) | +0.00716 (p=0.0) | 9699/8946 (p=0.0) |
| `easp_net_vs_lightgbm_20pct` | +0.01157 (p=0.0) | +0.02265 (p=0.0) | +0.04274 (p=0.0) | 2094/3383 (p=0.0) |
| `easp_net_vs_gru_overall` | -0.00181 (p=0.1) | +0.01229 (p=0.0) | +0.00892 (p=0.0) | 10195/8824 (p=0.0) |
| `easp_net_vs_gru_20pct` | +0.01008 (p=0.0) | +0.01926 (p=0.0) | +0.01521 (p=0.0) | 2345/2285 (p=0.385898) |
| `easp_net_vs_transformer_20pct` | +0.00834 (p=0.0) | +0.01769 (p=0.0) | +0.01769 (p=0.0) | 2206/2363 (p=0.020995) |
| `seqdt_vs_decision_tree_overall` | -0.00011 (p=0.73333) | -0.00204 (p=0.0) | +0.00276 (p=0.0) | 6159/3259 (p=0.0) |

## 4. Feature-Group Removal Ablations (LightGBM on Full `train`/`val`/`test_clean`)

| Feature Set | # Features | PR-AUC | ROC-AUC | F1 |
|---|---:|---:|---:|---:|
| `all_features_62` | 62 | 0.2688 | 0.7077 | 0.3226 |
| `without_sequential_40` | 40 | 0.2674 | 0.7072 | 0.3215 |
| `without_temporal_50` | 50 | 0.2587 | 0.6967 | 0.3139 |
| `without_behavioural_price_34` | 34 | 0.2553 | 0.6872 | 0.3173 |

## 5. EASP-Net Architectural Ablations (Controlled 120k Train / 40k Val / 80k Test Subset)

| Variant | Params | PR-AUC | ROC-AUC | F1 | Fit (s) |
|---|---:|---:|---:|---:|---:|
| `full_easp_net_gru_tree` | 39,812 | 0.2379 | 0.6755 | 0.3168 | 31.3 |
| `ablate_no_sequence_branch` | 6,892 | 0.2239 | 0.6690 | 0.3097 | 3.2 |
| `ablate_no_tabular_branch` | 29,540 | 0.1294 | 0.5593 | 0.1993 | 27.9 |
| `ablate_concat_no_gate` | 39,860 | 0.2485 | 0.6920 | 0.3159 | 29.3 |
| `ablate_linear_head_no_tree` | 39,321 | 0.2757 | 0.7167 | 0.3337 | 66.6 |
| `variant_transformer_backbone` | 47,060 | 0.1992 | 0.6462 | 0.2787 | 55.1 |

## 6. Robustness Experiments (`test_clean` Cohorts & Metadata Stress)

| Cohort / Stress Test | LightGBM PR-AUC (F1) | EASP-Net PR-AUC (F1) |
|---|---:|---:|
| `short_k_le_3` (n=142,154) | 0.2181 (0.2491) | 0.2254 (0.2705) |
| `medium_k_4_to_10` (n=141,200) | 0.3010 (0.3580) | 0.2848 (0.3639) |
| `long_k_gt_10` (n=36,646) | 0.3036 (0.3626) | 0.2892 (0.3591) |
| Missing `category_code`+`brand` stress (`LightGBM`) | Clean: 0.2688 → Masked: 0.2570 | — |

## 7. Cross-Dataset & Cross-Category Generalisation
- **Synerise RecSys Challenge 2025:** `NOT_RUN_MISSING_LOCAL_FILES` (expected at `C:\Users\radhi\final year project\SeqVisionX\datasets\synerise_recsys_2025`). Canonical adapter `harmonize_synerise_tables` is implemented and unit-tested, awaiting local Synerise Parquet files.
- **REES46 Cross-Category Domain Generalisation (`test_clean`):**

| Dominant `category_l1` | Samples (Pos Rate) | LightGBM PR-AUC (F1) | EASP-Net PR-AUC (F1) |
|---|---:|---:|---:|
| `electronics` | 122,688 (12.95%) | 0.3225 (0.3660) | 0.3186 (0.3726) |
| `unknown` | 100,088 (9.35%) | 0.2212 (0.2908) | 0.2099 (0.2887) |
| `appliances` | 39,140 (11.59%) | 0.2415 (0.2959) | 0.2314 (0.2990) |
| `computers` | 19,296 (6.74%) | 0.1942 (0.2694) | 0.1852 (0.2830) |
| `apparel` | 14,848 (5.85%) | 0.1667 (0.2369) | 0.1354 (0.2128) |
| `furniture` | 9,148 (5.29%) | 0.1617 (0.2403) | 0.1462 (0.2304) |

## 8. Final Model Selection Summary
- **Best Early-Stage & F1/ROC-AUC Hybrid (`EASP-Net`):** Achieves the highest 20% early PR-AUC (`0.1764` vs `0.1647` LightGBM), highest F1 across all four completion stages (`0.1958`→`0.3976`, overall `0.3296`), and highest overall ROC-AUC (`0.7131`), while exposing event-level attention, adaptive gate balance, and shallow tree paths.
- **Best Overall Ranking & CPU Latency (`LightGBM`):** Achieves the highest overall `test_clean` PR-AUC (`0.2688`) and `60%–80%` PR-AUC (`0.3007`→`0.3412`), with `4.07 ms/1k` inference and exact polynomial-time `TreeSHAP`.
- **SeqVisionX Production Strategy:** Serve **both** `EASP-Net` (recommended for early-stage/event-level explainability) and `LightGBM` (fast exact TreeSHAP tabular ranking baseline) via FastAPI so users and researchers can inspect both models honestly.