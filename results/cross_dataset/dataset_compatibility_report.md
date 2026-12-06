# Phase 13 Step 4: External Dataset Compatibility Audit Report

**Selected Dataset:** `Retailrocket Recommender System Dataset` (`CC BY-NC-SA 4.0`)
**Compatibility Verdict:** **`PARTIALLY_COMPATIBLE`**
**Direct 125-Feature REES46 Zero-Shot Inference:** **`NOT_EVALUATED — INCOMPATIBLE_INPUT_OR_LABEL_SEMANTICS`**

## 1. Candidate Evaluation Summary
| Candidate | View / Cart / Purchase | Persistent Customer ID | Category / Brand / Price | Decision |
|---|---|---|---|---|
| **Retailrocket** | `view`, `addtocart`, `transaction` (All 3) | Yes (`visitorid`, 1.41M users) | Hierarchical `categoryid` tree / No `brand` / Obfuscated prop `790` | **SELECTED (`PARTIALLY_COMPATIBLE`)** |
| Yoochoose (RecSys 2015) | `click`, `buy` (No `cart`) | No (session-only) | Numeric cat / No brand / Buy-only price | Excluded |
| Coveo (Nature 2020) | `detail`, `add`, `purchase` | No (session-only) | Hashed SKUs & URLs | Excluded (form-gated, no user_id) |
| Synerise RecSys 2025 | `page_visit`, `add_to_cart`, `product_buy` | Yes (`client_id`) | Local files unavailable | Not present locally |

## 2. Raw Retailrocket Audit (`events.csv` + `category_tree.csv` + `item_properties`)
- **Total Events:** `2,756,101` (`0` critical nulls across `visitorid`, `itemid`, `timestamp`)
- **Unique Visitors / Items:** `1,407,580` visitors | `235,061` items | Span `138.0` days
- **Event Breakdown:** `view`: `2,664,312` (`96.67%`), `addtocart`: `69,332` (`2.52%`), `transaction`: `22,457` (`0.81%`)
- **Category Taxonomy:** `1669` categories (`25` root L1 categories).
- **Critical Semantic Gaps Preventing Direct 125-Feature REES46 Zero-Shot Transfer:**
  1. `brand` metadata does not exist anywhere in Retailrocket.
  2. Property `790` (`n15360.000`, `n21000.000`, etc.) contains undisclosed anonymized/scaled numeric values whose currency and scale cannot be aligned to REES46 USD prices without fabrication.
  3. `last_cat_l1_id`, `last_cat_l2_id`, `dom_cat_l1_id`, and `prior_*` target encodings use REES46-specific dictionary IDs.
  4. `easp_v3` embedding lookup tables (`sequence_vocabs.json`) are hardcoded to REES46 vocabulary indices.

## 3. Scientifically Defensible Phase 13 Plan
1. **Reject naive 125-feature zero-shot evaluation** cleanly (`NOT_EVALUATED — INCOMPATIBLE_INPUT_OR_LABEL_SEMANTICS`).
2. **Experiment B1 (Common Behavioural Subspace Transfer):** Isolate strictly `DIRECTLY_MAPPED` domain-invariant behavioural features (`view/cart/revisit/decay/timing/7d user history`) and evaluate bidirectional zero-shot transfer (`REES46 -> Retailrocket` & `Retailrocket -> REES46`).
3. **Experiment B2 (External-Domain Architecture Replication):** Train and evaluate all SeqVisionX model architectures from scratch on Retailrocket (`train -> val -> test`, customer-disjoint + chronological) using Retailrocket's native reproducible features.