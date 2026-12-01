# Phase 7 Completion Report: Sequence Models, SeqDT & EASP-Net

**Completed:** 2026-12-01  
**Status:** PASSED (`3 passed in 7.73s`; all 5 models trained, checkpointed, and evaluated on identical splits)

---

## 1. Files Created / Modified
- `configs/model_configs.yaml`
- `src/models/seqdt.py`
- `src/models/seq_backbone.py`
- `src/models/gru_model.py`
- `src/models/lstm_model.py`
- `src/models/transformer_model.py`
- `src/models/easp_net.py`
- `src/training/train_proposed.py`
- `tests/test_proposed_models.py`
- `checkpoints/proposed/{seqdt.joblib,gru.pt,lstm.pt,transformer.pt,easp_net.pt}`
- `results/predictions/proposed/{model}_{val,test_clean,test_outage}.parquet`
- `results/proposed_results.csv`, `results/proposed_results.json`, `results/proposed_model_report.md`

## 2. Experimental Results (`test_clean`: 320,000 Prefixes, 10.51% Positives)

| Model | Overall PR-AUC | Overall ROC-AUC | Overall F1 | 20% PR-AUC (F1) | 40% PR-AUC (F1) | 60% PR-AUC (F1) | 80% PR-AUC (F1) | Fit (s) | Inf (ms/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `seqdt` | 0.2513 | 0.6900 | 0.3071 | 0.1524 (0.1892) | 0.2279 (0.2860) | 0.2824 (0.3399) | 0.3186 (0.3781) | 10.46 | 0.368 |
| `gru` | 0.2636 | 0.7008 | 0.3208 | 0.1664 (0.1800) | 0.2398 (0.2978) | 0.2951 (0.3558) | 0.3339 (0.3878) | 238.80 | 94.943 |
| `lstm` | 0.2633 | 0.7021 | 0.3189 | 0.1674 (0.1828) | 0.2395 (0.2947) | 0.2951 (0.3536) | 0.3325 (0.3839) | 331.42 | 57.485 |
| `transformer` | 0.2621 | 0.7009 | 0.3221 | 0.1682 (0.1775) | 0.2379 (0.2941) | 0.2923 (0.3604) | 0.3297 (0.3942) | 669.20 | 166.193 |
| **`easp_net`** | 0.2618 | **0.7131** | **0.3296** | **0.1764 (0.1958)** | 0.2411 (**0.3028**) | 0.2928 (**0.3657**) | 0.3233 (**0.3976**) | 382.16 | 54.877 |

## 3. Key Scientific Observations & Decisions
1. **Early Prediction Strength of `EASP-Net`:** At the earliest 20% prefix checkpoint, `EASP-Net` achieves the highest PR-AUC (`0.1764`, +7.1% relative over LightGBM's `0.1647` and +4.9% over Transformer's `0.1682`) and achieves the highest F1 across all four completion checkpoints (`20%–80%`), highest overall F1 (`0.3296`), and highest overall ROC-AUC (`0.7131`).
2. **Honest Trade-Off vs. GBDTs:** On overall `test_clean` PR-AUC, `LightGBM` (`0.2688`) and `XGBoost` (`0.2684`) still lead due to stronger ranking at `60%–80%` completion (`0.3412` vs `0.3233`), and train in `~21s` vs `382s`.
3. **`SeqDT` vs. Standard Decision Tree:** `SeqDT` outperforms baseline `DecisionTree` on F1 (`0.3071` vs `0.3044`) and Brier score (`0.2288` vs `0.2291`) with virtually identical PR-AUC (`0.2513` vs `0.2515`), confirming that single-tree axis-aligned partitioning cannot match multi-tree gradient boosting or continuous neural fusion on ranking PR-AUC.
4. **Hardware & Tests:** Peak RSS `2157.15 MB`; `pytest tests/test_proposed_models.py` `3 passed in 7.73s`.

## 4. Next Phase
Proceed to **Phase 8 — Explainable AI** (`src/explainability/`).
