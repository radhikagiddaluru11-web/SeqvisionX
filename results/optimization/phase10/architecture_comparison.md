# Phase 10.4: Advanced Architecture Optimization (`V3` 125 Features, `train -> val`)

*Note on CatBoost:* `catboost` is not installed in `.venv` (`ModuleNotFoundError`); `HistGradientBoostingClassifier` (`HistGBDT_V3`) was evaluated alongside `LightGBM_V3`, `XGBoost_V3`, `OptGRU_V3`, `LightTransformer_V3`, and `EASPNetV3`.

| Experiment ID | Family | Fit (s) | Val PR-AUC | Val ROC-AUC | Brier | ECE | Acc@0.5 | Best Val Acc | F1 (opt) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P10_4_LightGBM_V3` | `lightgbm_v3` | 60.9 | 0.31051 | 0.74580 | 0.0747 | 0.0097 | 90.987% | 91.013% | 0.3443 |
| `P10_4_XGBoost_V3` | `xgboost_v3` | 82.4 | 0.31283 | 0.74704 | 0.0746 | 0.0090 | 90.996% | 91.028% | 0.3467 |
| `P10_4_HistGBDT_V3` | `hist_gbdt_v3` | 82.0 | 0.30620 | 0.74398 | 0.0749 | 0.0103 | 90.966% | 90.982% | 0.3433 |
| `P10_4_OptGRU_V3` | `opt_gru_v3` | 299.3 | 0.29918 | 0.73786 | 0.0751 | 0.0080 | 90.938% | 90.964% | 0.3394 |
| `P10_4_LightTransformer_V3` | `light_transformer_v3` | 343.1 | 0.29906 | 0.73871 | 0.0752 | 0.0110 | 90.927% | 90.969% | 0.3395 |
| `P10_4_EASPNetV3` | `easp_net_v3` | 313.1 | 0.30166 | 0.73829 | 0.0751 | 0.0113 | 90.979% | 90.998% | 0.3384 |
