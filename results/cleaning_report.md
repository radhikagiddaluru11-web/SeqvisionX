# Phase 3: Data Cleaning & Session Reconstruction Report

**Generated:** 2026-12-01 19:08:42  
**Validation Status:** PASSED  

## 1. Cleaning & Anomaly Treatment Summary

| Metric | Observed Value | Treatment Rule |
|---|---:|---|
| Raw input rows | 109,950,743 | Streamed out-of-core across 16 user-hash shards |
| Exact duplicates removed | 130,739 | Removed via exact `SELECT DISTINCT` per shard |
| Clean deduplicated rows | 109,820,004 | Validated timestamps (`2019-10-01`..`2019-11-30`), IDs `>0`, `price>=0` |
| Invalid timestamps / IDs / events / negative prices | 0 / 0 / 0 / 0 | Verified 0 invalid records |
| Zero-price events (`price == 0.0`) | 256,761 | Preserved in browsing trajectories + flagged via `is_zero_price` (0 purchases had price 0) |
| Missing `category_code` / `brand` | 35,413,780 / 15,331,243 | Imputed `'unknown'` + binary indicators `has_category_code`, `has_brand` |
| Null `raw_user_session` rows | 12 | Recovered into chronological `(user_id, ts)` 30-min sessions (all 12 were valid cart events) |
| Bot-flagged users (`>1000` events or `>30`/min) | 1,191 users (1,735,911 events) | Flagged `is_bot_user=True` and excluded from clean modeling event store |
| Clean non-bot modeling events | 108,084,093 | Partitioned ZSTD Parquet (`datasets/processed/sessionized_events/`) |

## 2. Session Reconstruction (30-Minute Inactivity Timeout)

- **Raw non-bot UUIDs inspected:** 22,753,081
- **Reused/long-gap UUIDs split by 30-min inactivity gap:** 401,299
- **Max raw UUID span resolved:** 5,248,873 seconds
- **Reconstructed clean non-bot sessions:** 18,656,561 across 5,315,458 users
- **Outage isolation:** Hourly diagnostics identified a 37-hour zero-purchase logging outage (`2019-11-14 19:00:00` to `2019-11-16 08:00:00 UTC`); sessions overlapping this window or whose 24h verification horizon overlaps it are routed to `test_outage` (separate from `test_clean`).

## 3. Leakage-Free Chronological & Customer-Disjoint Splits

| Split | Sessions | Unique Users | Date Range | Purchase Sessions (%) | Eligible `pre_purchase_len >= 5` (%) | Mean Len | Max Duration (s) |
|---|---:|---:|---|---:|---:|---:|---:|
| `excluded_bot` | 99,493 | 1,191 | 2019-10-01 .. 2019-11-30 | 7,767 (7.81%) | 60,424 (5.91%) | 17.45 | 37,743 |
| `excluded_boundary_span` | 234 | 234 | 2019-10-24 .. 2019-11-01 | 19 (8.12%) | 195 (6.67%) | 18.84 | 10,044 |
| `excluded_returning_user` | 7,233,926 | 1,522,395 | 2019-10-25 .. 2019-11-30 | 506,382 (7.00%) | 2,784,003 (7.63%) | 6.57 | 32,964 |
| `test_clean` | 4,259,361 | 2,190,184 | 2019-11-01 .. 2019-11-30 | 275,101 (6.46%) | 1,201,052 (9.75%) | 4.99 | 43,744 |
| `test_outage` | 473,999 | 304,102 | 2019-11-13 .. 2019-11-16 | 7,642 (1.61%) | 215,323 (1.51%) | 7.99 | 22,765 |
| `train` | 6,076,240 | 2,558,722 | 2019-10-01 .. 2019-10-24 | 458,936 (7.55%) | 1,940,485 (8.46%) | 5.40 | 27,375 |
| `val` | 612,801 | 462,418 | 2019-10-25 .. 2019-10-31 | 34,641 (5.65%) | 155,582 (7.75%) | 4.44 | 34,527 |

## 4. Automated Validation Checks

- Non-monotonic timestamps inside sessions: `0`
- Broken `event_pos` sequences: `0`
- Inter-event gaps `> 1800s` or `< 0s` inside sessions: `0`
- Remaining exact duplicates: `0`
- Cross-split customer overlaps (`train↔val`, `train↔test`, `val↔test`): `0`, `0`, `0`