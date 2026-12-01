# Phase 6: Baseline Model Benchmark Report

**Generated:** 2026-12-01 20:25:22  
**Total Runtime:** 490.41s | **Peak RSS:** 1268.31 MB  
**Protocol:** Hyperparameters and F1 decision thresholds calibrated strictly on `val` (`Oct 25–31`); evaluated frozen on customer-disjoint `test_clean` (`Nov 1–30` non-outage) and `test_outage`.

## 1. Overall `test_clean` Performance (320,000 Prefixes, 10.51% Positive Rate)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier | Fit (s) | Inf (ms/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | **0.2553** | 0.6987 | **0.3217** | 0.2965 | 0.3516 | 0.8442 | 0.2305 | 11.00 | 0.100 |
| `decision_tree` | **0.2515** | 0.6921 | **0.3044** | 0.2391 | 0.4188 | 0.7989 | 0.2291 | 8.05 | 0.087 |
| `random_forest` | **0.2664** | 0.7051 | **0.3196** | 0.2681 | 0.3958 | 0.8229 | 0.2121 | 72.04 | 5.278 |
| `xgboost` | **0.2684** | 0.7078 | **0.3217** | 0.2703 | 0.3971 | 0.8240 | 0.2196 | 21.13 | 0.923 |
| `lightgbm` | **0.2688** | 0.7077 | **0.3226** | 0.2762 | 0.3878 | 0.8289 | 0.2181 | 21.24 | 4.069 |

## 2. Early Prediction Performance Across Completion Stages (`test_clean` PR-AUC / F1)

| Model | 20% PR-AUC (F1) | 40% PR-AUC (F1) | 60% PR-AUC (F1) | 80% PR-AUC (F1) |
|---|---:|---:|---:|---:|
| `logistic_regression` | 0.1566 (0.1130) | 0.2315 (0.2917) | 0.2846 (0.3624) | 0.3230 (0.3951) |
| `decision_tree` | 0.1532 (0.1923) | 0.2281 (0.2827) | 0.2824 (0.3359) | 0.3190 (0.3718) |
| `random_forest` | 0.1612 (0.1780) | 0.2408 (0.2953) | 0.2984 (0.3558) | 0.3388 (0.3947) |
| `xgboost` | 0.1651 (0.1648) | 0.2458 (0.2975) | 0.2990 (0.3564) | 0.3390 (0.3907) |
| `lightgbm` | 0.1647 (0.1525) | 0.2445 (0.2973) | 0.3007 (0.3589) | 0.3412 (0.3913) |

## 3. Outage Sensitivity (`test_outage`: 80,000 Prefixes, 1.57% Positive Rate)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.0266 | 0.6386 | 0.0509 | 0.0273 | 0.3766 |
| `decision_tree` | 0.0261 | 0.6335 | 0.0501 | 0.0265 | 0.4602 |
| `random_forest` | 0.0291 | 0.6435 | 0.0495 | 0.0263 | 0.4228 |
| `xgboost` | 0.0283 | 0.6514 | 0.0512 | 0.0273 | 0.4188 |
| `lightgbm` | 0.0289 | 0.6490 | 0.0502 | 0.0267 | 0.4124 |