# Phase 10.7: Outage Robustness Evaluation (`test_outage`, `80,000` Prefixes)

**Protocol:** Evaluated strictly separately from `test_clean` (`80,000` prefixes overlapping the Nov 14–16 37-hour purchase-logging outage; observed positive rate = `1.57%` vs `10.51%` on `test_clean`).
**Outage Diagnostic:** Because `test_outage` omits unlogged purchases during the outage window, calibrated `val` thresholds trigger higher apparent false-positive counts (`FP` where purchases went unlogged), depressing precision/accuracy relative to the `98.43%` unlogged negative base rate—demonstrating why outage intervals must never be pooled into clean evaluation metrics.

| Model | ROC-AUC | PR-AUC | Acc (`th_acc_val`) | Balanced Acc (`th_acc`) | Purchase Recall (`th_f1_val`) | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lgbm_v3` | 0.6708 | 0.0483 | 95.17% | 0.5544 | 49.76% | 0.0425 | 0.1158 |
| `xgb_v3` | 0.6807 | 0.0569 | 94.43% | 0.5694 | 49.52% | 0.0430 | 0.1172 |
| `easp_v3` | 0.6512 | 0.0384 | 93.69% | 0.5531 | 42.36% | 0.0492 | 0.1202 |
| `gru_v3` | 0.6523 | 0.0360 | 93.24% | 0.5571 | 46.42% | 0.0486 | 0.1234 |
| `ens_easp_lgb_xgb` | 0.6717 | 0.0495 | 95.28% | 0.5573 | 48.01% | 0.0435 | 0.1172 |
| `stack_oof_lr` | 0.6690 | 0.0465 | 93.92% | 0.5644 | 48.57% | 0.0450 | 0.1195 |
| `stack_oof_lgb` | 0.6699 | 0.0446 | 95.36% | 0.5584 | 49.44% | 0.0437 | 0.1188 |
