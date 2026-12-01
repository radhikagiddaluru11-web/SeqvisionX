# Stage 2 Completion Report: Literature Review, Research Gap & Proposed Architecture

**Project:** SeqVisionX — An Explainable Hybrid Platform for Intelligent Sequence Classification  
**Completed:** 2026-12-01  
**Stage 1 Baseline Referenced:** [`stage1_dataset_compatibility_report.md`](stage1_dataset_compatibility_report.md)

---

## 1. Summary of Literature Verification

- **Number of papers in comparison matrix:** **35 verified papers** (`P01`–`P35` in [`research_comparison.csv`](research_comparison.csv)), plus 2 additional full-text neural-tree references (`ANT` arXiv:1807.06699, `NBDT` arXiv:2004.00221) inspected during architecture verification (**37 papers verified in total**; 24 published/preprint works from 2021–2026).
- **Number of papers fully verified (DOI / arXiv ID, authors, year, venue, publisher via Crossref/OpenAlex/arXiv):** **35 of 35** in the matrix (100%).
- **Breakdown by inspection depth (within the 35-paper matrix):**
  - **Full-Text Inspected:** **13 papers** (`P06`, `P08`, `P13`, `P17`, `P19`, `P22`, `P23`, `P25`, `P29`, `P30`, `P31`, `P32`, `P34`) — plus `ANT` and `NBDT` = **15 full-text papers inspected overall**.
  - **Abstract + Verified Metadata:** **15 papers** (`P01`, `P04`, `P05`, `P07`, `P09`, `P14`, `P15`, `P16`, `P18`, `P20`, `P21`, `P24`, `P26`, `P27`, `P28`).
  - **Metadata-Only (Paywalled / No Public Abstract in Crossref/OpenAlex):** **7 papers** (`P02`, `P03`, `P10`, `P11`, `P12`, `P33`, `P35`) — explicitly tagged as `[Metadata Only - Paywalled]` or `[Metadata Verified]` with no fabricated metrics.

---

## 2. Most Relevant Five Papers

1. **`P01` — Tokuç & Dağ (2025, *IEEE Access*, DOI `10.1109/access.2025.3548267`):** Direct REES46 benchmark comparing LightGBM/DT/GBDT/SVC/LR on aggregated vs recent-action vs hybrid clickstream features. Establishes the closest tabular REES46 baseline, while leaving progressive 20–80% early-prefix curves, neural encoders, and cross-dataset validation open.
2. **`P08` — Wang & Kadıoğlu (2022, *arXiv:2201.09178*, DOI `10.48550/arXiv.2201.09178`):** Evaluates `Seq2Pat` Dichotomic Pattern Mining + LightGBM vs LSTM (`F1 = 62.39%`, `ROC-AUC = 96.76%`) on 203,084 e-commerce clickstreams (`8,329` pos / `194,755` neg), using TreeSHAP on LightGBM. Uses random splits (no temporal/customer-disjoint control), omits PR-AUC, and omits progressive prefix cuts.
3. **`P07` — Requena et al. (2020, *Scientific Reports*, DOI `10.1038/s41598-020-73622-y`):** Foundational early shopper intent prediction from minimal clickstream trajectories (`k`-gram + visibility graph motifs vs LSTM), motivating early-window evaluation while highlighting the loss from discarding price, category, and inter-event timing.
4. **`P19` — Bento et al. (2021, *ACM KDD*, DOI `10.1145/3447548.3467166`):** `TimeSHAP`, extending KernelSHAP to recurrent models with temporal coalition pruning for feature- and event-step attribution—providing our primary event-attribution auditing framework.
5. **`P26` — Li et al. (2025, *IEEE TNNLS*, DOI `10.1109/tnnls.2024.3446891`):** Authoritative survey of Neural Trees (`SDT`, `DNDT`, `ANT`, `NBDT`, `NODE`, `SDTR`), explicitly establishing that neural-tree hybrids for **sequential/temporal inputs** remain underexplored relative to static tabular and vision tasks.

*(Essential methodological complements: `P18` Ji et al. 2023 ACM TOIS on temporal leakage; `P23` Renault et al. 2024 on ECTS evaluation; `P15` Dąbrowski et al. 2025 on the Synerise dataset.)*

---

## 3. Strongest Evidence-Supported Research Gap

The strongest evidence-supported gap lies at the intersection of **Gap D (Hybrid Sequential + Interpretable Decision-Tree Learning)**, **Gap B (Progressive 20%–80% Early Prefix Evaluation under Imbalance)**, and **Gap G (Leakage-Safe Clickstream Evaluation)**:
- Existing REES46 and clickstream intent studies either use tabular GBDTs/pattern mining without end-to-end sequential encoding (`P01`, `P06`, `P08`) or black-box/bidirectional RNNs (`P03`, `P05`) without tree-structured decision transparency or progressive 20/40/60/80% PR-AUC curves (`P23`).
- Meanwhile, neural decision trees (`P26`, `P27`, `P29`, `P30`, `P31`) have largely focused on static tabular/vision tasks rather than variable-length, heavily imbalanced (15.4:1) clickstream prefixes under strict temporal + customer-disjoint anti-leakage controls (`P18`).

---

## 4. Recommended Proposed Architecture & Implementation Decision

- **Both `SeqDT` and `EASP-Net` should proceed to implementation** in Stages 6–8, for complementary scientific reasons:
  1. **`SeqDT`** ([`seqdt_methodology.md`](seqdt_methodology.md)) provides an ultra-fast, single-path interpretable sequence-predicate tree (multi-scale exponential decay, ordered entity-matched transitions, trajectory trends) with exact `TreeSHAP` and microsecond CPU inference, tested against standard `DecisionTree` and `LightGBM`/`XGBoost` on identical predicates to verify honestly whether native sequence predicates add measurable value.
  2. **`EASP-Net`** ([`easp_net_methodology.md`](easp_net_methodology.md)) is the recommended primary hybrid architecture hypothesis: a lightweight CPU-trainable **Causal GRU (vs. Causal Transformer ablation) + Masked Temporal Attention + Prefix-Length-Aware Adaptive Gate + Low-Entropy Shallow Differentiable Tree Head** (~50K–120K parameters), audited via `TimeSHAP`-style event perturbation and root-to-leaf path traces.

---

## 5. Remaining Uncertainties

1. **Secondary Dataset Local Availability:** Synerise RecSys Challenge 2025 (`P15`, CC BY-NC 4.0) is still not downloaded locally; if unavailable before Stage 9, **RetailRocket** or **Coveo (`P07`/`P08`)** is prepared as an immediate open fallback ([`dataset_research.md`](dataset_research.md)).
2. **Paywalled Full Texts:** Seven records in `research_comparison.csv` (`P02`, `P03`, `P10`, `P11`, `P12`, `P33`, `P35`) were not accessible in full text here and are transparently flagged; in particular, exact numeric scores from `P03` (*Click2Buy Time*, 2026) and `P10` (2025) are not cited without verification.
3. **Empirical Hypothesis Risk:** On tabular-rich REES46 prefixes, `LightGBM`/`XGBoost` on engineered sequence features may be a very strong competitor (`P01`, `P16`), so `EASP-Net` and `SeqDT` must prove gains on PR-AUC, early-prefix stability (20%–40%), or interpretability-faithfulness in Stages 6–8 rather than assuming superiority.

---

## 6. Stage 2 Deliverables Created

| Deliverable | Path |
|---|---|
| Literature comparison matrix (35 verified papers) | [`results/research_comparison.csv`](research_comparison.csv) |
| Structured academic literature review | [`results/literature_review.md`](literature_review.md) |
| Research gap validation & matrix (Dimensions A–G) | [`results/research_gap_analysis.md`](research_gap_analysis.md) |
| `SeqDT` formal methodology & honesty criteria | [`results/seqdt_methodology.md`](seqdt_methodology.md) |
| `EASP-Net` formal architecture & ablation spec | [`results/easp_net_methodology.md`](easp_net_methodology.md) |
| Leakage-safe experimental & statistical protocol | [`results/experimental_design.md`](experimental_design.md) |
| Primary & secondary dataset suitability report | [`results/dataset_research.md`](dataset_research.md) |
| Research contribution positioning statement | [`results/research_contribution.md`](research_contribution.md) |
| Stage 2 completion report | [`results/stage2_completion_report.md`](stage2_completion_report.md) |

---

## 7. Recommended Next Stage

Proceed to **STAGE 3: Data Preprocessing & Sequence Construction** — implement the out-of-core DuckDB/Parquet pipeline implementing:
1. Exact deduplication, null-session removal, and bot-outlier capping;
2. 30-minute inactivity re-sessionization;
3. Isolation of the `2019-11-15` zero-purchase logging anomaly;
4. Strict pre-first-purchase prefix truncation at **20%, 40%, 60%, 80%** ($L_{\text{pre}} \ge 5$) and 24-hour negative-label verification;
5. Global chronological + customer-disjoint Train (`Oct 1–24`) / Val (`Oct 25–31`) / Clean Test (`Nov 1–13, 18–30`) / Anomaly Test (`Nov 14–17`) splits with train-only scalers and encoders.
