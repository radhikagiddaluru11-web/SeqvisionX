# Phase 3 Completion Report: Data Preprocessing & Session Reconstruction

**Completed:** 2026-12-01  
**Status:** PASSED (All automated DuckDB validation checks and pytest tests passed)

---

## 1. Files Created / Modified
- **Created:**
  - `configs/preprocessing.yaml`
  - `src/preprocessing/__init__.py`
  - `src/preprocessing/clean_events.py`
  - `src/preprocessing/session_reconstruction.py`
  - `src/preprocessing/data_validation.py`
  - `tests/test_preprocessing.py`
  - `datasets/processed/sessionized_events/shard=0..15/events.parquet`
  - `datasets/processed/reconstructed_sessions/shard=0..15/sessions.parquet`
  - `results/cleaning_stats.json`
  - `results/session_reconstruction_stats.json`
  - `results/data_quality_report.json`
  - `results/cleaning_report.md`

## 2. Implementation Summary
1. Streamed all `109,950,743` raw rows from `2019-Oct.csv` and `2019-Nov.csv` once into 16 `user_id % 16` Parquet shards (`155.84s`), keeping every user's full 61-day timeline self-contained per shard.
2. Validated timestamps, event types (`view`, `cart`, `purchase`), positive IDs, and non-negative prices; removed `130,739` exact duplicates; imputed `'unknown'` for missing `category_code` (`35,413,780`) and `brand` (`15,331,243`) with explicit presence flags.
3. Preserved `256,761` zero-price records (`252,203` views, `4,558` carts, `0` purchases) with an `is_zero_price` flag rather than deleting valid browsing steps.
4. Recovered all `12` null `raw_user_session` cart events into `(user_id, ts)` sessions.
5. Flagged `1,191` extreme/bot accounts (`>1,000` events or `>30` events/minute; `1,735,911` events) and excluded them from the clean modeling store.
6. Reconstructed `18,656,561` non-bot sessions across `5,315,458` users using a 30-minute (`1800s`) inactivity threshold, resolving `401,299` reused/long-span UUIDs (up to `5,248,873s`).
7. Isolated the 37-hour zero-purchase outage (`2019-11-14 19:00:00` to `2019-11-16 08:00:00 UTC`) into `test_outage` and enforced strict chronological + customer-disjoint `train` / `val` / `test_clean` splits.

## 3. Execution, Hardware & Test Results
- **Execution times:** Cleaning `368.5s`, Session Reconstruction `525.9s`, Validation `331.9s`.
- **Peak Process Memory (RSS):** `2,054.07 MB` (cleaning), `2,200.79 MB` (reconstruction) — well within 8 GB RAM.
- **Validation checks (`data_quality_report.json`):** `all_validation_checks_passed = true` (`0` bad timestamps/IDs/events/prices, `0` non-monotonic timestamps, `0` inter-event gaps `>1800s`, `0` remaining duplicates, `0 / 0 / 0` cross-split customer overlaps).
- **Split sizes (`pre_purchase_len >= 5`):** `train` = `1,940,485` (`8.46%` purchase), `val` = `155,582` (`7.75%` purchase), `test_clean` = `1,201,052` (`9.75%` purchase), `test_outage` = `215,323` (`1.51%` purchase).
- **Pytest (`tests/test_preprocessing.py`):** `2 passed in 0.53s`.

## 4. Unresolved Problems & Decisions
- `7,233,926` sessions belong to returning users appearing in multiple split periods (`excluded_returning_user`) and are excluded from the primary customer-disjoint splits to prevent user memorisation leakage.
- Synerise RecSys Challenge 2025 remains absent locally (logged for Phase 9).

## 5. Next Phase
Proceed to **Phase 4 — Customer Sequence Generation** (`src/sequence_generation/`).
