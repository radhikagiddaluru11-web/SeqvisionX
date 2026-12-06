# Phase 16: Production API Integration Report (`/api/v1/seqvisionx/`)

- **Validation Status:** `8/8` checks passed (`all_passed=True`)
- **Versioned Endpoints Exposed:** `14` under `/api/v1/seqvisionx/*` (OpenAPI documented; legacy `/api/*` untouched)
- **Registered Models:** `19` total (`18` available with verified checkpoints; `['di_lgbm_78_no_clock_shortcuts']` explicitly marked unavailable without silent fallback/retraining)
- **Memory Usage (RSS):** `413.32 MB` after startup (lazy) -> `601.73 MB` after loading 10 models

## Real Smoke Inference & Latency Benchmark
| Model ID | Warm Single Latency (ms) | Cold Load+Infer (ms) | Batch 200 Latency (ms) | Calibrated Prob | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `di_stack_oof_lr_83` | 31.68 | 106.08 | 98.85 | 0.52797 | 0.15185 |
| `rr_di_stack_oof_lr_83` | 33.18 | 237.6 | - | 0.12402 | 0.20747 |
| `joint_stack_oof_lr_83` | 29.09 | 81.4 | - | 0.44657 | 0.14500 |
| `di_lgbm_83` | 21.06 | 37.71 | 49.53 | 0.50012 | 0.15130 |
| `di_easp_net_83` | 25.68 | 39.15 | - | 0.50910 | 0.13453 |
| `rees_di_easp_catalogue_adapter` | 29.29 | 38.49 | - | 0.33175 | 0.14800 |
| `stack_oof_lr` | 24.8 | 126.59 | 52.21 | 0.59858 | 0.15532 |
| `ens_easp_lgb_xgb` | 22.18 | 78.88 | - | 0.61076 | 0.15598 |
| `rr_stack_oof_lr` | 27.41 | 81.13 | - | 0.16295 | 0.17809 |
| `rr_lgbm_v3` | 18.72 | 27.06 | - | 0.11128 | 0.15747 |

## Explainability, Calibration & Monitoring Governance
- **XAI Reconstruction Error (Completeness):** `di_stack_oof_lr_83` = `0.001145`, `stack_oof_lr` = `0.002129`
- **Calibration Policy:** Pre-computed strictly offline on customer-disjoint `val_cal` partitions (`checkpoints/api/phase16_calibrators/approved_calibrators.json`); zero online fitting on incoming data.
- **Monitoring Policy:** `automatic_retraining_on_drift_allowed = false`; drift triggers `WARNING`/`CRITICAL` alerts and held-out recalibration workflows.