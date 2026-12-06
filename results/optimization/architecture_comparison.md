# Phase 4: Architecture Optimization & Comparison Report

**Selected Phase 3 Training Config:** `P3_V2_T5_bce_onecycle_lr3e3_d20` (`posw=1.0,focal_g=0.0,ent=0.005,bal=0.0`, `lr=0.003,bs=2048,wd=0.0003,sched=onecycle`)

| Architecture | Family | Fit (s) | PR-AUC | ROC-AUC | Brier | ECE | Acc@0.5 | Best Val Acc (Gain) | F1 (opt) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P4_A1_OptGRU` | `opt_gru` | 164.0 | 0.25348 | 0.70983 | 0.0775 | 0.0014 | 90.793% | 90.803% (+0.088%) | 0.3006 |
| `P4_A2_OptLSTM` | `opt_lstm` | 144.0 | 0.25329 | 0.70728 | 0.0776 | 0.0042 | 90.786% | 90.817% (+0.103%) | 0.3011 |
| `P4_A3_LightTransformer` | `light_transformer` | 606.4 | 0.25297 | 0.70818 | 0.0776 | 0.0038 | 90.785% | 90.831% (+0.116%) | 0.3003 |
| `P4_A4_EASPNetV2_TreeSkip` | `easp_net_v2` | 160.1 | 0.25570 | 0.71022 | 0.0774 | 0.0033 | 90.829% | 90.839% (+0.124%) | 0.3016 |
| `P4_A5_EASPNetV2_LinearGate` | `easp_net_v2_linear` | 131.9 | 0.25485 | 0.70913 | 0.0775 | 0.0032 | 90.814% | 90.851% (+0.136%) | 0.2998 |
| `P4_A6_OptLightGBM_Calibrated` | `lightgbm_v2` | 32.0 | 0.26929 | 0.72031 | 0.0768 | 0.0040 | 90.881% | 90.917% (+0.202%) | 0.3130 |
