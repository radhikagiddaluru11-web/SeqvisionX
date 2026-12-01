# Stage 2: Dataset Suitability & Harmonisation Evaluation

**Project:** SeqVisionX — An Explainable Hybrid Platform for Intelligent Sequence Classification

---

## 1. Primary Dataset Evaluation: REES46 / OpenCDP E-Commerce Behaviour Dataset

Based on Stage 1's exact out-of-core profiling (`results/stage1_dataset_profile.json`) and published usage in `[P01]` and `[P05]`:

| Criterion | Stage 1 Verified Evidence | Suitability Verdict |
|---|---|---|
| **Timestamped Events** | 109,950,743 events across 61 days (`2019-10-01` to `2019-11-30`), 0 unparseable timestamps | **Suitable** |
| **Customer & Session IDs** | 5,316,649 `user_id`s; 23,016,650 `user_session`s (12 null rows); 3,821 UUIDs span Oct→Nov, max duration 60.7 days | **Suitable with 30-min re-sessionization** |
| **Purchase Events** | 1,659,788 `purchase` events (1.51% of events; 6.09% of all sessions; 12.11% of $L \ge 5$ sessions) | **Suitable** (must exclude `2019-11-15` zero-purchase outage) |
| **Early Purchase Prediction** | 6,810,709 sessions have $L \ge 5$ events (824,510 purchasing); supports 20/40/60/80% pre-purchase prefixes | **Highly suitable** |
| **Metadata Richness** | `product_id`, `category_id`, `category_code` (32.2% missing), `brand` (13.9% missing), `price` (0 negative) | **Suitable** (missingness explicitly encoded as `unknown`) |
| **Research Availability / License** | Publicly distributed by REES46 / OpenCDP on Kaggle for open research/educational analytics; files already verified locally (`13.67 GB`) | **Ready locally** |

**Required Data Hygiene (Stage 3):** Remove 130,739 exact duplicates; drop 12 null-session rows; re-sessionize via 30-min inactivity gap; cap extreme bot users; isolate `2019-11-15` logging outage.

---

## 2. Secondary Dataset Evaluation: Synerise RecSys Challenge 2025

Based on verified ACM RecSys '25 publications (`[P14]` DOI `10.1145/3705328.3748172`, `[P15]` DOI `10.1145/3758126.3758188`) and official RecSys Challenge 2025 dataset documentation:

| Criterion | Verified Evidence | Compatibility Assessment |
|---|---|---|
| **Local Availability** | **Not present locally** (`SeqVisionX/datasets/synerise_recsys_2025/` is empty) | **Blocked until downloaded** by user |
| **Timestamped Events** | Yes — `timestamp` (`YYYY-MM-DD HH:MM:SS`) across 6 months of real-world e-commerce interactions | **Compatible** |
| **Customer / Session IDs** | Has numeric `client_id`, **no pre-assigned `user_session` ID** | **Harmonisable** via unified 30-min inactivity-gap sessionizer |
| **Purchase Events** | Yes — dedicated `product_buy.parquet` (`client_id`, `timestamp`, `sku`), alongside `add_to_cart`, `remove_from_cart`, `page_visit`, `search_query` | **Compatible** (note: `page_visit` exposes `url` ID rather than `sku`, whereas `add_to_cart`/`remove_from_cart`/`product_buy` expose `sku`) |
| **Item Attributes** | `product_properties.parquet` provides `sku`, `category`, quantile-bucketed `price` (`int64` bucket ID), and quantized text `embedding` | **Partially compatible** — REES46 has continuous `price` whereas Synerise has price quantile buckets; canonical schema must normalize REES46 prices into train-fit quantile ranks/deciles for cross-dataset feature transfer |
| **Early Purchase Prediction Support** | Yes — chronological per-`client_id` interaction sequences leading to `product_buy` support inactivity-sessionized 20–80% pre-purchase prefixes | **Supported**, noting `page_visit` lacks `sku`/`price` directly (requires event-type + dwell + cart/search + category signals) |
| **License** | Official ACM RecSys Challenge 2025 / Synerise release is under **CC BY-NC 4.0** (non-commercial research with attribution to Synerise S.A.) | **Permits academic research use** (non-commercial) |

### Canonical Harmonisation Schema (REES46 ↔ Synerise 2025)
To enable cross-dataset validation without schema leakage:
- `customer_id`: `user_id` (REES46) ↔ `client_id` (Synerise)
- `session_id`: 30-min inactivity-gap session index within `(customer_id, timestamp)`
- `event_type`: canonical enum `{view/page_visit, cart/add_to_cart, remove_cart, search, purchase/product_buy}` (models evaluated on shared `{view, cart}` input vocabulary when transferring zero-shot across datasets!)
- `item_id`, `category_id`: mapped to frequency/rank encodings computed per training domain
- `price_quantile`: `[0, 1]` empirical price rank within dataset train split (aligns continuous REES46 `price` with Synerise quantile `price` buckets)

---

## 3. Recommended Alternative Secondary Datasets (If Synerise 2025 Remains Unavailable)

If Synerise RecSys Challenge 2025 files cannot be placed under `SeqVisionX/datasets/synerise_recsys_2025/` before Stage 9, we recommend these verified public clickstream benchmarks with matching timestamped `(user/session, event_type, item, timestamp)` schemas:

1. **RetailRocket E-commerce Dataset (Kaggle)** — Timestamped `visitorid`, `event` (`view`, `addtocart`, `transaction`), `itemid`, `transactionid`, plus item properties/categories (`[P17]`). Ideal drop-in replacement for sessionized early purchase prediction.
2. **Coveo / Requena et al. (2020) Fashion Clickstream Dataset (`[P07]`, `[P08]`)** — 203,084 real sessions (`detail`, `add`, `remove`, `purchase`, `click`) with dwell/order attributes, enabling direct comparison with published `Seq2Pat + LSTM` baselines (`[P08]`).
3. **YOOCHOOSE RecSys Challenge 2015 (`[P09]`, `[P17]`)** — Large-scale European retailer click & buy sequences (`session_id`, `timestamp`, `item_id`, `category`, `price`/`quantity` in buys), though lacks explicit `add_to_cart` events.

**Recommendation:** Keep **Synerise RecSys Challenge 2025** as the primary Stage 9 target (if downloaded via `https://recsys.synerise.com`), and use **RetailRocket** (or **Coveo**) as the immediate verified open fallback if Synerise is not locally provided.
