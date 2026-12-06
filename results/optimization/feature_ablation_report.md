# Phase 2: Feature Optimization & Controlled Ablation Report

**Runtime:** 357.48s | **Splits Used:** Strictly `train` + `val` (zero `test` peeking)
**Candidate Features Built:** 107 (`62` baseline + `40` causal sequence/timing/concentration + `5` 5-fold train-OOF Bayesian priors)
**Winning Feature Set (Val PR-AUC):** `F3_expanded_nonredundant` (`89` features, Val PR-AUC=`0.26854`, Val ROC-AUC=`0.72028`)

## 1. Controlled Feature-Set Ablation (`LightGBM`, `train -> val`)

| Feature Set | # Features | Val PR-AUC | Val ROC-AUC | Best Iter |
|---|---:|---:|---:|---:|
| `F0_original_62` | 62 | 0.24882 | 0.69608 | 119 |
| `F1_orig_pruned_collinear` | 51 | 0.24848 | 0.69618 | 107 |
| `F2_expanded_causal_all` | 107 | 0.26753 | 0.71938 | 152 |
| `F3_expanded_nonredundant` | 89 | 0.26854 | 0.72028 | 152 |
| `F4_val_selected_top` | 100 | 0.26824 | 0.72070 | 125 |

## 2. Top 20 Features by Validation Permutation PR-AUC Drop

| Rank | Feature | Val Perm PR Drop | LightGBM Gain | Train MI |
|---:|---|---:|---:|---:|
| 1 | `prior_brand_last` | 0.018630 | 23032.2 | 0.00856 |
| 2 | `hour_sin` | 0.012721 | 20302.1 | 0.00192 |
| 3 | `day_of_week_sin` | 0.009512 | 6334.9 | 0.00285 |
| 4 | `prior_cat_l2_last` | 0.007691 | 10114.6 | 0.00741 |
| 5 | `last_cart_rel_pos` | 0.007266 | 49302.2 | 0.02408 |
| 6 | `hour_cos` | 0.003108 | 13906.2 | 0.00088 |
| 7 | `mean_nonzero_price` | 0.002648 | 8503.9 | 0.00735 |
| 8 | `price_cv` | 0.002608 | 16539.9 | 0.00561 |
| 9 | `last_brand_id` | 0.002415 | 5605.6 | 0.00772 |
| 10 | `day_of_week_cos` | 0.002349 | 1596.2 | 0.00425 |
| 11 | `std_nonzero_price` | 0.002166 | 11124.2 | 0.00465 |
| 12 | `product_exploration_diversity` | 0.001521 | 1884.3 | 0.01390 |
| 13 | `min_nonzero_price` | 0.001355 | 6618.9 | 0.01568 |
| 14 | `cart_decay_300s` | 0.001324 | 11029.7 | 0.01245 |
| 15 | `first_inter_event_sec` | 0.001195 | 9157.0 | 0.00199 |
| 16 | `same_prod_v_to_v` | 0.001165 | 1286.1 | 0.00207 |
| 17 | `category_entropy` | 0.001009 | 7842.1 | 0.00165 |
| 18 | `cart_span_ratio` | 0.000990 | 671.8 | 0.00345 |
| 19 | `prior_cat_l1_dom` | 0.000923 | 3669.3 | 0.00367 |
| 20 | `prefix_duration_sec` | 0.000821 | 4395.8 | 0.00136 |

## 3. High-Collinearity Pairs (`|r| >= 0.94`, 28 pairs found)

- `n_events_prefix` ↔ `n_views` (`|r| = 0.9975`)
- `n_events_prefix` ↔ `trans_v_to_v` (`|r| = 0.9948`)
- `n_events_prefix` ↔ `longest_view_streak` (`|r| = 0.9877`)
- `n_events_prefix` ↔ `view_decay_1800s` (`|r| = 0.9437`)
- `n_views` ↔ `trans_v_to_v` (`|r| = 0.9992`)
- `n_views` ↔ `longest_view_streak` (`|r| = 0.994`)
- `n_views` ↔ `view_decay_1800s` (`|r| = 0.9468`)
- `n_carts` ↔ `cart_decay_1800s` (`|r| = 0.9805`)
- `has_cart_flag` ↔ `cart_vs_session_price_ratio` (`|r| = 0.9657`)
- `has_cart_flag` ↔ `first_cart_rel_pos` (`|r| = 0.9496`)
- `has_cart_flag` ↔ `last_cart_rel_pos` (`|r| = 0.9794`)
- `repeated_product_views` ↔ `repeated_events_total` (`|r| = 0.9905`)
- `max_product_repeat_count` ↔ `max_prod_cum_freq` (`|r| = 1.0`)
- `trans_v_to_v` ↔ `longest_view_streak` (`|r| = 0.9964`)
- `trans_v_to_v` ↔ `view_decay_1800s` (`|r| = 0.9462`)
- `trans_v_to_c` ↔ `same_prod_v_to_c` (`|r| = 0.9994`)
- `trans_v_to_c` ↔ `same_cat_v_to_c` (`|r| = 0.9999`)
- `same_prod_v_to_c` ↔ `same_cat_v_to_c` (`|r| = 0.9994`)
- `cart_decay_60s` ↔ `cart_decay_300s` (`|r| = 0.9406`)
- `cart_decay_300s` ↔ `cart_decay_1800s` (`|r| = 0.9491`)
