# Phase 5: Feature Engineering & Leakage Audit Report

**Generated:** 2026-12-01 20:14:40  
**Total Causal Features:** `62` (`28` Behavioural & Price + `12` Temporal + `22` Sequential)  
**Pipeline Runtime:** 284.86s | **Process RSS:** 921.85 MB

## 1. Anti-Leakage Design Decisions
- Every feature is computed strictly from observed prefix events `[0:k]` (`k = prefix_len`).
- **`completion_ratio` exclusion:** `completion_ratio` (`0.2/0.4/0.6/0.8`) is retained only as evaluation metadata and **excluded** from `ALL_FEATURE_COLS` because supplying both `k` and `k/L` would allow models to infer unknown future session length `L`.
- **Train-only scaling:** `RobustScaler` (with `[-20, 20]` outlier clipping) is fitted strictly on `train` unscaled features (`checkpoints/scalers/tabular_scaler.joblib`).

## 2. Split Feature Matrix Verification

| Split | Rows | Features | NaNs | Infs | Positive Rate |
|---|---:|---:|---:|---:|---:|
| `train` | 480,000 | 62 | 0 | 0 | 9.14% |
| `val` | 160,000 | 62 | 0 | 0 | 9.29% |
| `test_clean` | 320,000 | 62 | 0 | 0 | 10.51% |
| `test_outage` | 80,000 | 62 | 0 | 0 | 1.57% |

## 3. Top 20 Features by Train-Split Mutual Information

| Rank | Feature | Train MI | Train Pearson r | Mean (Pos) | Mean (Neg) |
|---:|---|---:|---:|---:|---:|
| 1 | `trans_v_to_v_rate` | 0.01615 | -0.0713 | 0.7497 | 0.8400 |
| 2 | `same_prod_v_to_c` | 0.01474 | +0.1950 | 0.2290 | 0.0376 |
| 3 | `trans_v_to_c` | 0.01413 | +0.1950 | 0.2293 | 0.0376 |
| 4 | `cart_decay_60s` | 0.01364 | +0.1813 | 0.1585 | 0.0205 |
| 5 | `time_since_last_cart_sec` | 0.01358 | -0.1226 | 1783.5824 | 2057.1737 |
| 6 | `trans_v_to_c_rate` | 0.01316 | +0.1817 | 0.0659 | 0.0102 |
| 7 | `longest_cart_streak` | 0.01303 | +0.1822 | 0.2549 | 0.0390 |
| 8 | `has_cart_flag` | 0.01292 | +0.2056 | 0.1816 | 0.0323 |
| 9 | `cart_decay_300s` | 0.01286 | +0.1886 | 0.2255 | 0.0305 |
| 10 | `cart_decay_1800s` | 0.01282 | +0.1867 | 0.2814 | 0.0400 |
| 11 | `cart_to_view_ratio` | 0.01281 | +0.1700 | 0.0751 | 0.0097 |
| 12 | `same_cat_v_to_c` | 0.01260 | +0.1951 | 0.2293 | 0.0376 |
| 13 | `max_nonzero_price` | 0.01230 | -0.0444 | 357.9197 | 431.0027 |
| 14 | `n_carts` | 0.01210 | +0.1801 | 0.3077 | 0.0450 |
| 15 | `cart_share` | 0.01162 | +0.2049 | 0.0569 | 0.0082 |
| 16 | `min_nonzero_price` | 0.01146 | +0.0192 | 214.9046 | 197.0558 |
| 17 | `product_exploration_diversity` | 0.01084 | -0.1159 | 0.6814 | 0.7770 |
| 18 | `last2_cart_count` | 0.00996 | +0.1913 | 0.1493 | 0.0200 |
| 19 | `last_price_vs_mean_ratio` | 0.00883 | -0.0095 | 0.9943 | 1.0107 |
| 20 | `last_prod_repeat_count` | 0.00822 | +0.1467 | 2.0543 | 1.4972 |