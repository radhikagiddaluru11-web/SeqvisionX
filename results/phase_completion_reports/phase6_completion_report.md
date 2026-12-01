# Phase 6 Completion Report: Baseline Model Benchmarks

**Completed:** 2026-12-01  
**Status:** PASSED (`2 passed in 2.74s`; all 5 baselines tuned on `val` and evaluated frozen on `test_clean` and `test_outage`)

---

## 1. Files Created / Modified
- `configs/baseline_models.yaml`
- `src/evaluation/__init__.py`
- `src/evaluation/metrics.py`
- `src/models/__init__.py`
- `src/models/baselines/__init__.py`
- `src/models/baselines/baseline_wrappers.py`
- `src/training/__init__.py`
- `src/training/train_baselines.py`
- `tests/test_baselines.py`
- `checkpoints/baselines/{logistic_regression,decision_tree,random_forest,xgboost,lightgbm}.joblib`
- `results/predictions/baselines/{model}_{val,test_clean,test_outage}.parquet`
- `results/baseline_results.csv`, `results/baseline_results.json`, `results/baseline_report.md`

## 2. Experimental Results (`test_clean`: 320,000 Prefixes, 10.51% Positives)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy | Fit (s) | Inf (ms/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.2553 | 0.6987 | 0.3217 | 0.2965 | 0.3516 | 0.8442 | 11.00 | 0.100 |
| `decision_tree` | 0.2515 | 0.6921 | 0.3044 | 0.2391 | 0.4188 | 0.7989 | 8.05 | 0.087 |
| `random_forest` | 0.2664 | 0.7051 | 0.3196 | 0.2681 | 0.3958 | 0.8229 | 72.04 | 5.278 |
| `xgboost` | 0.2684 | 0.7078 | 0.3217 | 0.2703 | 0.3971 | 0.8240 | 21.13 | 0.923 |
| **`lightgbm`** | **0.2688** | 0.7077 | **0.3226** | 0.2762 | 0.3878 | 0.8289 | 21.24 | 4.069 |

- **Early Completion Progression (`lightgbm` PR-AUC):** `20% = 0.1647` → `40% = 0.2445` → `60% = 0.3007` → `80% = 0.3412`.
- **Issue Detected & Fixed:** Initial LightGBM run stopped at iteration 1 because `eval_metric="average_precision"` is not a built-in LightGBM metric string; replaced with an explicit custom `pr_auc` eval callback (`metric="None"`, `first_metric_only=True`), yielding `best_iteration=149` and `PR-AUC=0.2688`.
- **Hardware & Tests:** Peak RSS `1268.31 MB`; `pytest tests/test_baselines.py` `2 passed in 2.74s`.

## 3. Next Phase
Proceed to **Phase 7 — Proposed Model Development** (`SeqDT`, `GRU`, `LSTM`, `Transformer`, and `EASP-Net`).
