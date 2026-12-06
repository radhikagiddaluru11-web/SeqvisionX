# Phase 11.4: Hybrid Explanation Robustness Report (`N=1,000` Validation Prefixes)

**Cohort Composition (`val` only):** `n=1000` (`positives=500`, `negatives=500`, `short k<=4: 496`, `long k>4: 504`)
**Repeat-Run Determinism (`n=64`):** max diff = `0.000e+00`

## 1. Completeness & Prediction Reconstruction Across Integration Steps

| Steps | Mean Compl Err (Std) | Median Compl Err | Worst-Case Max Compl Err | Mean Prob Recon Err | Max Prob Recon Err | CPU ms/sample |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 2.298e-05 (2.633e-05) | 1.476e-05 | 2.167e-04 | 1.944e-06 | 3.037e-05 | 16.39 |
| 100 | 1.237e-05 (1.550e-05) | 7.377e-06 | 1.531e-04 | 1.029e-06 | 1.217e-05 | 31.15 |
| 200 | 5.879e-06 (7.089e-06) | 3.625e-06 | 8.821e-05 | 4.926e-07 | 6.899e-06 | 60.93 |

### Worst-Case Completeness Sample (`200` Steps)
- Session `534765879_1` (`stage=60%`, `k=4`, `target=1`, `p_hyb=0.0855`): `logit_err=8.821e-05`, `prob_err=6.899e-06`.

## 2. Step-Convergence Stability (`50 / 100` vs `200` Steps Across All `N=1,000`)

| Comparison | Feat Cos Mean±Std (Min) | Feat Spearman Mean (Min) | Feat MAD Mean | Top-5 Sign Consist | Event Cos Mean±Std (Min) |
|---|---:|---:|---:|---:|---:|
| `50_vs_200` | 1.000000±0.0000 (1.0000) | 1.00000 (1.0000) | 1.601e-09 | 1.0000 | 0.999999±0.0000 (0.9998) |
| `100_vs_200` | 1.000000±0.0000 (1.0000) | 1.00000 (1.0000) | 4.685e-10 | 1.0000 | 1.000000±0.0000 (0.9999) |

## 3. Baseline Sensitivity (`n=300` Stratified `val` Samples)

| Baseline Comparison | Feat Cos Mean (Min) | Feat Spearman Mean (Min) | Feat MAD Mean | Top-5 Sign Consist | Event Cos Mean (Min) |
|---|---:|---:|---:|---:|---:|
| `padding_aware_median_vs_train_reference` | 0.9921 (0.9580) | 0.9568 (0.8691) | 0.00319 | 1.0000 | 0.5194 (-1.0000) |
| `zero_vs_train_reference` | 0.9919 (0.9574) | 0.9557 (0.8676) | 0.00322 | 1.0000 | 0.5151 (-1.0000) |
| `shared_customer_ref_vs_train_reference` | 0.7388 (-0.1053) | 0.4635 (-0.0311) | 0.01919 | 0.8280 | 0.4230 (-1.0000) |