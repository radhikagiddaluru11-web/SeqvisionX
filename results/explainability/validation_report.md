# SHAP Explanation Validation Report — `opt_lightgbm_v2`

- **Validation Data:** Strictly `val` (`n=50`, **zero test data used**)
- **Schema Alignment:** `89` ordered features (`completion_ratio` excluded: `True`)
- **SHAP Additivity (`|base + sum(SHAP) - raw_margin|`):** `4.885e-15` (< `1e-9` PASS)
- **Probability Reconstruction (`|expit(base + sum(SHAP)) - predict_proba|`):** `5.551e-16` (< `1e-9` PASS)
- **Shuffled Column Alignment Max Diff:** `0.000e+00` (PASS)
- **Repeat Run Determinism Max Diff:** `0.000e+00` (PASS)
- **Invalid/Partial Guards Verified:** `missing_column_rejected`, `nan_rejected`, `wrong_shape_rejected`, `partial_tmp_checkpoint_rejected`, `zero_byte_checkpoint_rejected`

**Status:** ALL VALIDATION CHECKS PASSED
