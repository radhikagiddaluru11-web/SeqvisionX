# Phase 7: Hybrid Scientific Validation Report — `hybrid_easp_lgbm`

**Fusion Weights:** `w_easp_net = 0.15`, `w_lightgbm = 0.85` (linear logit fusion)
**Dataset Split:** Strictly `val` (`n=8` stratified prefixes, **zero test data used**); `train_reference` computed strictly on `train`.

## 1. Hybrid Completeness & Convergence (`50 / 100 / 200` Steps)

| Integration Steps | Mean Completeness Err (Logit) | Max Completeness Err (Logit) | Mean Relative Err | Mean Prob Recon Err | Max Prob Recon Err | CPU Latency (ms/sample) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1.698e-05 | 3.186e-05 | 5.677e-05 | 1.645e-06 | 7.706e-06 | 537.8 |
| 100 | 3.625e-06 | 9.361e-06 | 1.896e-05 | 2.141e-07 | 6.495e-07 | 989.2 |
| 200 | 4.365e-06 | 1.787e-05 | 1.951e-05 | 4.006e-07 | 1.450e-06 | 2080.8 |

**Attribution Stability (Cosine Similarity across all events + features):** `50 vs 200 = 1.000000`, `100 vs 200 = 1.000000`

## 2. Diagnostic Checklist

- **`hybrid_prediction_reconstruction`:** PASS
- **`attribution_completeness_50_100_200`:** PASS
- **`component_output_consistency`:** PASS
- **`fusion_weight_consistency`:** PASS
- **`repeat_run_determinism`:** PASS
- **`feature_order_preservation`:** PASS
- **`padding_invariance`:** PASS
- **`attention_mask_correctness`:** PASS
- **`no_future_event_leakage`:** PASS
- **`baseline_sensitivity_evaluated`:** PASS
- **`numerical_stability`:** PASS
- **`attribution_stability`:** PASS

## 3. Exact Quantitative Diagnostics
- **Hybrid Prediction Reconstruction Max Diff:** `0.000e+00`
- **Two-Player Probability Shapley Additivity Max Err:** `1.000e-06`
- **Fusion-Weight Logit Sum Consistency Max Err:** `1.388e-16`
- **Repeat-Run Determinism Max Diff:** `0.000e+00`
- **Permuted-Columns DataFrame Alignment Diff:** `0.000e+00`
- **Padding Tail Max Attribution (`t >= k_eff`):** `0.000e+00` (valid-prefix diff: `0.000e+00`)
- **Masked Attention Weight Sum (`~mask`):** `0.000e+00`
- **Future-Event Truncation Leakage Diff:** `0.000e+00`
- **Baseline Sensitivity (`100` steps):** `train_reference=8.006e-06`, `padding_aware_median=9.640e-04`, `zero=9.464e-04`; Cosine(`train_reference`, `padding_aware_median`) = `0.9934`
- **Numerical Stability under Extreme Outliers:** `PASS`

**Overall Status:** `ALL 12 VALIDATION CHECKS PASSED`