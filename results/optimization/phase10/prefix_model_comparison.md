# Phase 10.3: Prefix-Specific Models vs Shared Model Comparison (`val`, 160k Prefixes)

- **Shared `LightGBM V3` (480k train):** `PR-AUC = 0.30987`, `ROC-AUC = 0.74543`, `Acc@th_acc = 91.022%`
- **Prefix-Specific `LightGBM V3` (4×120k specialized models):** `PR-AUC = 0.30785`, `ROC-AUC = 0.74608`, `Acc@th_acc = 90.988%`
- **Shared + Prefix-Specific (50/50 Blend):** `PR-AUC = 0.31128`, `ROC-AUC = 0.74790`, `Acc@th_acc = 91.015%`

| Stage | Shared PR-AUC | Prefix-Specific PR-AUC | 50/50 PR-AUC | Shared ROC-AUC | Spec ROC-AUC | Shared Acc | Spec Acc | Shared F1 | Spec F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% | 0.23783 | 0.23779 | 0.24033 | 0.69792 | 0.70081 | 90.858% | 90.843% | 0.2804 | 0.2812 |
| 40% | 0.29256 | 0.28838 | 0.29242 | 0.73033 | 0.72907 | 91.025% | 91.020% | 0.3263 | 0.3228 |
| 60% | 0.33228 | 0.32892 | 0.33259 | 0.76027 | 0.75925 | 91.095% | 91.017% | 0.3700 | 0.3736 |
| 80% | 0.36920 | 0.36610 | 0.37009 | 0.78841 | 0.78627 | 91.207% | 91.175% | 0.4078 | 0.4105 |
