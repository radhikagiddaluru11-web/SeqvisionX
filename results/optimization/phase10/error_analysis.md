# Phase 10.6: Error, Ambiguity & Calibration Analysis (`val`, `160,000` Prefixes)

**Analyzed Model:** `stack_oof_lr` (`th_acc = 0.4525`, `th_f1 = 0.1553`)
**Irreducible Ambiguity Finding:** `82.47%` of False Negatives (`FN`) exhibit **both zero cart events (`has_cart_flag = 0`) AND zero prior-7d purchases (`u_prior_7d_purchases = 0`)** at the prediction timestamp—making them behaviourally indistinguishable from standard window-shoppers until future events occur.

## 1. Error Cohort Behavioural Profiles

| Cohort | Count | % With Cart | Mean Carts | Mean Prefix Len | % Prior 7d Sess | % Prior 7d Purch | Mean Prod Repeat |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TP_caught_buyers` | 1661 | 76.22% | 1.496 | 5.64 | 52.08% | 39.19% | 3.54 |
| `FP_hard_nonbuyers` | 1178 | 79.88% | 1.57 | 6.15 | 42.61% | 28.1% | 3.69 |
| `FN_missed_buyers` | 13195 | 10.28% | 0.13 | 5.54 | 33.43% | 7.4% | 1.81 |
| `TN_quiet_nonbuyers` | 143966 | 2.08% | 0.025 | 5.26 | 26.02% | 1.85% | 1.49 |
| `hard_negatives_p_ge_040` | 1799 | 78.77% | 1.397 | 6.09 | 41.86% | 25.63% | 3.5 |
| `difficult_positives_p_lt_015` | 9249 | 0.74% | 0.009 | 5.17 | 26.68% | 1.82% | 1.48 |

## 2. Prefix-Stage Error Distribution (`th_acc`)

| Stage | TP | FP | FN | Acc (`th_acc`) | F1 (`th_f1`) |
|---|---:|---:|---:|---:|---:|
| 20% | 175 | 125 | 3539 | 90.840% | 0.2629 |
| 40% | 351 | 233 | 3363 | 91.010% | 0.3253 |
| 60% | 471 | 339 | 3243 | 91.045% | 0.3740 |
| 80% | 664 | 481 | 3050 | 91.172% | 0.4075 |

## 3. Probability Calibration Reliability Table (10 Bins)

| Prob Bin | Count | Mean Predicted Prob | Observed Positive Rate |
|---|---:|---:|---:|
| `[0.0, 0.1]` | 125137 | 0.0494 | 0.0542 |
| `[0.1, 0.2]` | 24009 | 0.1345 | 0.1586 |
| `[0.2, 0.3]` | 4141 | 0.2424 | 0.2596 |
| `[0.3, 0.4]` | 2704 | 0.3477 | 0.3632 |
| `[0.4, 0.5]` | 2103 | 0.4478 | 0.4855 |
| `[0.5, 0.6]` | 1160 | 0.5427 | 0.5672 |
| `[0.6, 0.7]` | 497 | 0.6410 | 0.6519 |
| `[0.7, 0.8]` | 175 | 0.7449 | 0.7943 |
| `[0.8, 0.9]` | 66 | 0.8412 | 0.9091 |
| `[0.9, 1.0]` | 8 | 0.9238 | 1.0000 |
