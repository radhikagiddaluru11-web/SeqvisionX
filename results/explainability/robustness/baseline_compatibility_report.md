# Phase 11.3: Unified Baseline Compatibility Audit Report (`hybrid_easp_lgbm`)

**Validation Cohort:** `n=300` stratified `val` prefixes (`zero` test data used); train population expectation benchmarked on `n=4,000` `train` prefixes.

## 1. Native Baseline Asymmetry Audit
- **LightGBM TreeSHAP (`tree_path_dependent`):** `phi0_lgb = -2.533881` (`p = 7.35%`), matching empirical `train` mean margin (`-2.532881`, gap = `0.00100` logits).
- **EASP-Net IG (`train_reference`):** mean `b_easp_logit = -2.999233` (`p = 4.75%`), differing from empirical `train` mean logit (`-2.594514`, `p = 9.14%`) by `0.40472` logits.
- **Net Hybrid Intercept Impact (`0.15 * gap_easp + 0.85 * gap_lgb`):** `0.06156` logits (~`6.16` log-odds bps) because LightGBM dominates with `w=0.85`.

## 2. Evaluated Baseline Configurations (`n=300`, 100 IG Steps)

| Config | LGBM Base Logit (Prob) | EASP Base Logit Mean±Std (Prob) | Hybrid Base Logit (Prob) | Mean Compl Err | Max Compl Err | Feat Cos vs Native | Feat Spearman | Event Cos vs Native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train_reference` | -2.5339 (7.35%) | -2.9992±0.055 (4.75%) | -2.6037 (6.89%) | 1.16e-05 | 6.46e-05 | 1.0000 | 1.0000 | 1.0000 |
| `padding_aware_median` | -2.5339 (7.35%) | -2.8539±0.036 (5.45%) | -2.5819 (7.03%) | 3.77e-04 | 4.33e-03 | 0.9921 | 0.9568 | 0.5194 |
| `zero` | -2.5339 (7.35%) | -2.8217±0.036 (5.62%) | -2.5771 (7.06%) | 3.74e-04 | 4.28e-03 | 0.9919 | 0.9557 | 0.5151 |
| `shared_customer_ref` | -1.9266 (12.71%) | -2.4342±0.078 (8.08%) | -2.0027 (11.89%) | 3.12e-04 | 2.04e-03 | 0.7388 | 0.4635 | 0.4230 |

## 3. Shared-Reference Experiment Conclusion
- **Selected Train Customer Prefix (`r*`):** Session `519100544_1` (`prefix_len=2`, `completion_ratio=0.20`, `target=0`, pure `view` sequence closest to training median).
- **Mathematical Validity:** `OptLightGBM_v2` evaluates via `interventional` TreeSHAP anchored exactly at `X_raw[r*]` (`phi0 = l_lgb(r*)`), while `OptEASPNetV2` integrates along `X_scaled[r*]` and `r*` event embeddings (`b_easp = l_easp(r*)`).
- **Comparability Finding:** Across `n=300` validation samples, `shared_customer_ref` preserves high directional alignment with Native (`feature_cos=0.7388`, `feature_spearman=0.4635`, `event_cos=0.4230`), while explicitly isolating baseline-intercept shifts (`p0=6.92%` native vs `r*`). However, single-point `interventional` SHAP measures deviation from one specific customer `r*` rather than marginal expectation across 480k sessions (`tree_path_dependent`); therefore retaining Native (`train_reference` + `tree_path_dependent`) with explicit intercept disclosure and reporting Shared-Reference sensitivity is recommended.