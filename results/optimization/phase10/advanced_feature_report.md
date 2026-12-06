# Phase 10.2: Advanced Causal Feature Discovery Report

**Runtime:** 318.79s | **Splits:** Strictly `train` + `val`
**Features Evaluated:** `89` (`V2`) + `16` causal trailing prior-session user features (`<=7d`) + `23` within-prefix hesitation/concentration/cross-session match features (pruned `3` collinear -> **`125` features**).

## 1. Controlled Feature Ablation (`LightGBM`, `train -> val`)

| Feature Set | # Features | Val PR-AUC | Val ROC-AUC | Val Acc@0.5 | Best Iter |
|---|---:|---:|---:|---:|---:|
| `V2_baseline_89` | 89 | 0.26929 | 0.72031 | 90.881% | 219 |
| `V3_within_prefix_ext` | 105 | 0.26978 | 0.72135 | 90.886% | 228 |
| `V3_with_prior_user_history` | 125 | 0.30907 | 0.74570 | 90.983% | 224 |

## 2. Top 25 Features by LightGBM Split Gain (`V3_with_prior_user_history`)

| Rank | Feature | LightGBM Gain |
|---:|---|---:|
| 1 | `u_prior_7d_purch_rate` | 116536.4 |
| 2 | `last_cart_rel_pos` | 74125.4 |
| 3 | `u_prior_7d_purchases` | 36618.4 |
| 4 | `prior_brand_last` | 34379.3 |
| 5 | `hour_sin` | 27422.9 |
| 6 | `cart_to_view_ratio` | 27124.3 |
| 7 | `cart_to_view_decay_60s` | 20277.4 |
| 8 | `u_hours_since_last_sess` | 19920.6 |
| 9 | `u_prior_7d_cart_to_view` | 15248.2 |
| 10 | `price_cv` | 14981.7 |
| 11 | `hour_cos` | 14664.2 |
| 12 | `cart_decay_60s` | 14445.7 |
| 13 | `category_entropy` | 14108.8 |
| 14 | `cart_share` | 13792.0 |
| 15 | `last_prod_repeat_count` | 13413.4 |
| 16 | `max_nonzero_price` | 12988.5 |
| 17 | `u_prior_revisited_prod_cnt` | 12951.2 |
| 18 | `prior_cat_l2_last` | 12683.6 |
| 19 | `u_mean_prior_sess_events` | 12201.2 |
| 20 | `u_prior_7d_views` | 12004.6 |
| 21 | `std_nonzero_price` | 11873.5 |
| 22 | `u_last_sess_duration_sec` | 11200.2 |
| 23 | `first_inter_event_sec` | 9391.8 |
| 24 | `price_step_abs_mean` | 9076.7 |
| 25 | `mean_nonzero_price` | 8560.2 |
