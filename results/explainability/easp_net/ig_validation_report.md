# Phase 5: Integrated Gradients Validation Report — `opt_easp_net_v2`

**Model:** `opt_easp_net_v2` (`EASPNetV2`, `89` causal tabular features + 5-stream event inputs)
**Dataset Split:** Strictly `val` (`n=8` validation sequences, **zero test data used**) with `train_reference` computed strictly on `train`.

## 1. Completeness Error Across Integration Steps (`50 / 100 / 200`)

| Number of steps | Mean Completeness Error (Logit) | Max Completeness Error (Logit) | Mean Relative Error | Max Prob Recon Error | CPU Latency (ms/sample) |
|---:|---:|---:|---:|---:|---:|
| 50 | 1.898e-04 | 6.866e-04 | 3.469e-04 | 3.998e-05 | 329.5 |
| 100 | 9.942e-05 | 1.770e-04 | 2.458e-04 | 3.280e-05 | 589.3 |
| 200 | 6.565e-05 | 1.753e-04 | 1.537e-04 | 2.317e-05 | 1203.4 |

## 2. Invariance, Determinism & Safety Checks

- **Repeat-Run Determinism:** Max diff = `0.0e+00` (PASS)
- **Padding Invariance (corrupted padded tokens):** Padded tail attr = `0.0e+00`, valid-prefix diff = `0.000e+00` (PASS)
- **Attention Mask Verification:** Masked padded attention weight sum = `0.000e+00` (PASS)
- **Feature Ordering & Anti-Leakage:** Exact `feature_schema_v2.json` order preserved, `completion_ratio` excluded, `len(events) == k_eff` (PASS)

## 3. Baseline Sensitivity (`100` Steps on Validation Sample)

- `zero` completeness err: `1.616e-03`
- `padding_aware_median` completeness err: `1.616e-03`
- `train_reference` completeness err: `1.770e-04`
- Cosine similarity (`train_reference` vs `padding_aware_median`): `0.7321`
- Cosine similarity (`zero` vs `padding_aware_median`): `1.0`

**Status:** ALL 10 VALIDATION CHECKS PASSED
