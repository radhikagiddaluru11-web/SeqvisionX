# Phase 4: Customer Sequence & Prefix Generation Report

**Generated:** 2026-12-01 19:55:16  
**Validation Status:** PASSED  

## 1. Label Construction, Rounding & Horizon Rules
- **Input events:** Strictly `view` (`1`) and `cart` (`2`) occurring strictly before `first_purchase_pos` (`<PAD>=0`). No `purchase` event ever enters model inputs.
- **Minimum observable length:** `pre_purchase_len >= 5` so every checkpoint `p ∈ {0.20, 0.40, 0.60, 0.80}` produces `k = max(1, floor(p * pre_purchase_len)) >= 1` observed event.
- **Positive label (`y=1`):** First purchase occurs within `(0, 86400]` seconds (24h horizon) after the prefix prediction timestamp (`0 <= t_purchase - t_k <= 86400`).
- **Negative label (`y=0`):** No purchase within the session, no customer purchase within 24h after `session_end_ts`, and session ends at least 24h before split boundary (right-censoring safe) outside the Nov 14–16 outage.

## 2. Sampled Sessions & Generated Prefix Counts

| Split | Eligible Pop (`len>=5`) | Pop Pos Rate | Sampled Sessions | Prefix Rows (`20/40/60/80%`) | Positive Rate |
|---|---:|---:|---:|---:|---:|
| `train` | 1,796,297 | 9.14% | 120,000 | 480,000 | 9.14% |
| `val` | 129,891 | 9.29% | 40,000 | 160,000 | 9.29% |
| `test_clean` | 1,114,888 | 10.51% | 80,000 | 320,000 | 10.51% |
| `test_outage` | 206,926 | 1.57% | 20,000 | 80,000 | 1.57% |

## 3. Train-Only Vocabulary Sizes
- `event_type`: `3` | `category_l1`: `15` | `category_l2`: `59` | `brand`: `302`

## 4. Anti-Leakage Verification
- Purchase tokens in input sequences: `0`
- Events after `first_purchase_ts`: `0`
- Customer overlap (`train↔val`, `train↔test`, `val↔test`): `0`, `0`, `0`

## 5. Sample Manually Audited Sequences

- **`test_clean` | `353600697_6` | `target=1` | ratio=0.2` (`k=6/32`)**: `view -> view -> view -> view -> view -> view` | `ttc=2959s`
- **`test_clean` | `149382035_1` | `target=0` | ratio=0.2` (`k=1/6`)**: `view` | `ttc=-1s`
- **`train` | `450275087_3` | `target=1` | ratio=0.2` (`k=3/19`)**: `view -> view -> cart` | `ttc=539s`
- **`train` | `244951053_4` | `target=0` | ratio=0.2` (`k=1/7`)**: `view` | `ttc=-1s`