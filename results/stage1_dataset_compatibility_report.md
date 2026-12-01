# Stage 1: Dataset Profiling & Compatibility Report

**Project:** SeqVisionX — An Explainable Hybrid Platform for Intelligent Sequence Classification  
**Generated:** 2026-12-01  
**Source Data JSON:** [`stage1_dataset_profile.json`](stage1_dataset_profile.json)  
**Profiling Script:** [`src/profiling/profile_datasets.py`](../src/profiling/profile_datasets.py)

---

## 1. Local Dataset Inventory

| Dataset | Expected Role | Local Status | Path(s) |
|---|---|---|---|
| **REES46 / OpenCDP E-commerce Behaviour Dataset** | Primary | **Present** | `C:/Users/radhi/Downloads/archive (2)/2019-Oct.csv` (5.28 GB), `2019-Nov.csv` (8.39 GB) |
| **Synerise RecSys Challenge 2025** | Secondary (Cross-Dataset Validation) | **Not Present Locally** | Checked `SeqVisionX/datasets/synerise_recsys_2025`, `Downloads`, `Desktop`, `Documents`, `OneDrive` |
| *Other checked archive* (`archive (1).zip`) | Excluded candidate | Present (3.93 MB) | Contains `ecommerce_clickstream_transactions.csv` with non-chronological 2024 timestamps inside a single `(UserID=1, SessionID=1)`; unsuitable for temporal sequence modelling. |

---

## 2. Primary Dataset Profile: REES46 / OpenCDP (Oct + Nov 2019)

### 2.1 Schema
All columns were inspected directly from the CSV headers and DuckDB type inference:
- `event_time` (`VARCHAR`, formatted as `YYYY-MM-DD HH:MM:SS UTC`; 0 unparseable rows)
- `event_type` (`VARCHAR`: `view`, `cart`, `purchase`)
- `product_id` (`BIGINT`)
- `category_id` (`BIGINT`)
- `category_code` (`VARCHAR`, dot-delimited taxonomy, e.g. `electronics.smartphone`)
- `brand` (`VARCHAR`)
- `price` (`DOUBLE`)
- `user_id` (`BIGINT`)
- `user_session` (`VARCHAR` UUID)

### 2.2 Scale & Cardinality

| Metric | 2019-Oct | 2019-Nov | Combined (Oct + Nov) |
|---|---:|---:|---:|
| File size (GB) | 5.2793 | 8.3882 | 13.6675 |
| Total records | 42,448,764 | 67,501,979 | **109,950,743** |
| Unique customers (`user_id`) | 3,022,290 | 3,696,117 | **5,316,649** |
| Unique sessions (`user_session`, non-null) | 9,244,421 | 13,776,050 | **23,016,650** |
| Unique products (`product_id`) | 166,794 | 190,662 | **206,876** |
| Unique `category_id` / `category_code` | 624 / 126 | 684 / 129 | **691 / 129** |
| Unique `brand` | 3,445 | 4,201 | **4,303** |
| Exact full-row duplicates | 30,220 (0.0712%) | 100,519 (0.1489%) | **130,739 (0.1189%)** |

Cross-month overlap: **1,401,758** `user_id`s and **3,821** `user_session` UUIDs appear in both October and November.

### 2.3 Event Distribution

| `event_type` | 2019-Oct Count (%) | 2019-Nov Count (%) | Combined Count (%) |
|---|---:|---:|---:|
| `view` | 40,779,399 (96.0673%) | 63,556,110 (94.1544%) | **104,335,509 (94.8930%)** |
| `cart` | 926,516 (2.1827%) | 3,028,930 (4.4872%) | **3,955,446 (3.5975%)** |
| `purchase` | 742,849 (1.7500%) | 916,939 (1.3584%) | **1,659,788 (1.5096%)** |

*(Note: No `remove_from_cart` event exists in this REES46 extract.)*

### 2.4 Missing Values & Price Anomalies

| Column | Combined Missing Count | Missing % |
|---|---:|---:|
| `category_code` | 35,413,780 | 32.2088% |
| `brand` | 15,331,243 | 13.9437% |
| `user_session` | 12 | 0.0000% |
| All other 6 columns | 0 | 0.0000% |

- **Price:** min `0.0`, max `2574.07`, mean `291.6348`, median `164.93`. There are **0 negative prices**, and **256,761** rows with `price == 0.0`.

### 2.5 Timestamp Distribution & Data Anomalies
- Range: `2019-10-01 00:00:00` to `2019-11-30 23:59:59` UTC (61 days, 0 unparseable timestamps).
- **Critical Logging Anomaly (2019-11-14 to 2019-11-17):**
  - `2019-11-15` records **6,220,416** total events and **483,305** `cart` events, but **0 `purchase` events**.
  - `2019-11-16` records **6,502,957** events and **68,247** purchases.
  - `2019-11-17` records **6,395,377** events and **185,195** purchases (~7–8× normal daily purchase volume).
  - **Preprocessing impact:** `2019-11-15` must be flagged/excluded or isolated during target construction and temporal evaluation so unlogged purchases do not create false-negative labels.

### 2.6 Purchase Frequency, Class Imbalance & Session Length Distribution

| Metric | 2019-Oct | 2019-Nov | Combined |
|---|---:|---:|---:|
| Non-null sessions | 9,244,421 | 13,776,050 | **23,016,650** |
| Purchase sessions (`>=1` purchase) | 629,560 | 773,214 | **1,402,758** |
| Session positive rate | 6.8102% | 5.6127% | **6.0945%** |
| Session imbalance ratio (neg : pos) | 13.68 : 1 | 16.82 : 1 | **15.41 : 1** |
| Sessions with `len == 1` | 3,269,577 (35.4%) | 5,000,967 (36.3%) | **8,267,152 (35.9%)** |
| Sessions with `len >= 5` | 2,678,416 | 4,131,971 | **6,810,709** |
| Positive rate (`len >= 5`) | 13.0172% | 11.5165% | **12.1061%** |
| Customer positive rate | 11.4853% | 11.9487% | **13.1186%** |
| Session length quantiles (min/P25/P50/mean/P75/P90/P99/max) | 1/1/2/4.59/5/10/32/1159 | 1/1/2/4.90/5/11/36/4128 | **1/1/2/4.78/5/11/35/4128** |
| Session duration (median / P90 / max sec) | 63 / 716 / 2,640,529 | 60 / 798 / 2,538,224 | **61 / 764 / 5,248,873** |
| Max sessions per customer | 7,400 | 22,542 | **22,542** |

**Key Structural Findings:**
1. **Stale / Long-lived Session UUIDs:** `max_duration_sec = 5,248,873`s (~60.7 days) and `3,821` sessions spanning Oct→Nov show that raw `user_session` IDs are occasionally persisted across weeks/months. Re-sessionizing or splitting by an inactivity timeout (e.g., 30 minutes) prevents multi-week UUID artifacts.
2. **Bot / Outlier Customers:** `max_sessions_per_customer = 22,542` indicates automated/crawler or shared accounts that should be capped/filtered during cleaning.
3. **Single-Event Sessions:** 35.9% of sessions have length 1, where 20%/40%/60%/80% prefixing is degenerate. Early-prediction evaluation requires sequences with sufficient pre-purchase length (e.g., `>= 5` observable pre-purchase events).

---

## 3. Secondary Dataset & Cross-Dataset Compatibility

- **Synerise RecSys Challenge 2025** files were **not found** on the local filesystem.
- **Compatibility Plan (to verify once downloaded):**
  - REES46 provides `user_id`, `user_session`, `event_time`, `event_type` (`view`, `cart`, `purchase`), `product_id`, `category_id`, `category_code`, `brand`, `price`.
  - Synerise RecSys Challenge 2025 (Universal Behavioral Modeling) provides `client_id`, `timestamp`, separate event tables (`product_buy`, `add_to_cart`, `remove_from_cart`, `page_visit`, `search_query`), and item attributes (`sku`, `category`, `price`, `name`) without pre-assigned `user_session`.
  - **Canonical Schema Mapping:** Both datasets map cleanly to `(customer_id, session_id [via 30-min inactivity gap], timestamp, canonical_event_type ∈ {view, cart, remove_cart, search, purchase}, item_id, category_id, price)` enabling unified feature/sequence generation once Synerise files are placed in `SeqVisionX/datasets/synerise_recsys_2025/`.

---

## 4. Target Definition, Label Construction & Leakage-Prevention Protocol

Before any model training begins, the following protocol is fixed:

1. **Prediction Target:** Given an observed chronological pre-purchase event prefix $S_{1:k}$ ending at cutoff time $t_k$, predict $y \in \{0, 1\}$ indicating whether the customer completes a `purchase` event within the **prediction horizon $H$** after $t_k$ (defined as: within the remainder of the active inactivity-bounded session **and** within $\Delta T = 24\text{ hours}$ of $t_k$).
2. **Zero Target Leakage in Prefixes:**
   - For positive sessions, locate the **first `purchase` event** at index $t_{\text{buy}}$. Only events strictly preceding $t_{\text{buy}}$ (`index < t_buy`, `event_type != 'purchase'`) are eligible as input sequence events.
   - Prefixes at **20%, 40%, 60%, 80%** are computed over the **observable pre-purchase sequence** (for positives) and over the **non-purchase session** (for negatives), requiring $\ge 5$ observable events so every completion ratio $\{20\%, 40\%, 60\%, 80\%\}$ yields $\ge 1$ event.
   - All `purchase` events and post-cutoff events are strictly masked out from input features, statistics, and historical customer aggregates.
3. **Negative Label Verification:** A session/prefix is labelled `y = 0` only if no `purchase` occurs in the session **and** no `purchase` occurs for that `customer_id` within $\Delta T = 24\text{ hours}$ after the prefix cutoff (and excluding the `2019-11-15` zero-purchase logging anomaly window).
4. **Leakage-Free Temporal & Customer-Disjoint Splitting:**
   - **Temporal ordering:** Train on earlier period (e.g., `2019-10-01` to `2019-10-24`), Validate on `2019-10-25` to `2019-10-31`, Test on `2019-11-01` to `2019-11-13` & `2019-11-18` to `2019-11-30` (explicitly benchmarking both clean November days and sensitivity on the Nov 14–17 anomaly window).
   - **Customer-disjoint enforcement:** Because 1,401,758 users appear in both Oct and Nov, any `user_id` assigned to Validation or Test is excluded from Train (or evaluated under strict customer-disjoint vs. returning-customer cohorts) to prevent user memorisation leakage.
   - **Scalability on 8 GB RAM:** All preprocessing, sessionization, and sampling will run out-of-core via DuckDB/Parquet chunking (`memory_limit=3GB`) with deterministic seeded sampling (`seed=42`) into compact Parquet datasets.
