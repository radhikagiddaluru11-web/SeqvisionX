# Phase 12 Step 8: Phase 10 Explainability Validation Report

**Overall Status:** `PASS_WITH_WARNINGS` (`n=80` stratified `val` prefixes across `50/100/200` steps)

## 1. Completeness & Latency Across IG Integration Steps

| Steps | Stacker Logit Err Mean±Std (Max) | Stacker Prob Err Mean (Max) | Stacker ms/sample | Ensemble Prob Err Mean±Std (Max) | Ensemble ms/sample |
|---:|---|---:|---:|---|---:|
| 50 | 1.08e-05±1.29e-05 (5.87e-05) | 1.08e-06 (1.20e-05) | 22.48 | 2.00e-06±1.34e-05 (1.21e-04) | 60.55 |
| 100 | 4.85e-06±8.08e-06 (6.09e-05) | 5.29e-07 (1.37e-05) | 40.27 | 1.77e-06±1.34e-05 (1.21e-04) | 75.49 |
| 200 | 2.59e-06±3.81e-06 (2.60e-05) | 2.03e-07 (1.70e-06) | 69.74 | 1.63e-06±1.34e-05 (1.21e-04) | 104.81 |

## 2. All 12 Automated Validation Checks

- **`1_prediction_reconstruction` — `PASS`:** stack_lr direct max err=0.000e+00, ens_easp_lgb_xgb direct max err=0.000e+00
- **`2_attribution_completeness` — `PASS`:** n=80 @100 steps: stacker logit mean/max=4.85e-06/6.09e-05; ensemble prob mean/max=1.77e-06/1.21e-04; @200 max stack/ens=2.60e-05/1.21e-04
- **`3_determinism` — `PASS`:** repeat-run max diff (n=16) = 0.000e+00
- **`4_feature_schema_alignment` — `PASS`:** 125 ordered v3 features, no completion_ratio, reversed-column DF diff=2.818e-09
- **`5_padding_invariance` — `PASS`:** padded tail attr=0.000e+00, padded attn=0.000e+00, valid diff=0.000e+00
- **`6_future_event_leakage` — `PASS`:** prefix truncation leakage diff=0.000e+00
- **`7_baseline_sensitivity` — `WARNING`:** pad_med vs train_ref: feat_cos=0.9589, event_cos=0.1033 (<PAD> embedding shift alters event polarity); zero feat_cos=0.9581
- **`8_attribution_stability` — `PASS`:** stacker 100v200 feat_cos=1.000000 (min=1.0000), event_cos=1.000000; ensemble feat_cos=1.000000
- **`9_ensemble_fusion` — `PASS`:** 0.20*easp + 0.40*lgb + 0.40*xgb component prob delta sum max err=1.110e-16
- **`10_stacking_reconstruction` — `PASS`:** meta_lr Level-1 logit sum max err=4.441e-16
- **`11_threshold_handling` — `PASS`:** val-selected th_f1=0.155318, th_05=0.5, decisions consistent
- **`12_numerical_stability` — `PASS`:** 1e4 outlier clipping & extreme inputs finite=True