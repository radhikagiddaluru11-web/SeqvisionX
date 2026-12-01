# Stage 2: Research Contribution Positioning

**Project:** SeqVisionX — An Explainable Hybrid Platform for Intelligent Sequence Classification

To uphold rigorous IEEE research standards, we explicitly separate scientific contributions (validated algorithms and empirical findings) from software engineering deliverables (the demonstration platform). **Nothing is claimed as superior until experimentally validated in Stages 4–9.**

---

## 1. Algorithmic Contribution (Hypothesized, Subject to Empirical Validation)
- **EASP-Net (Explainable Adaptive Sequence Prediction Network):** A lightweight hybrid neural-tree architecture combining a causal sequential encoder (GRU / causal Transformer with masked temporal attention) and a prefix-length-conditioned adaptive gate that fuses sequence dynamics with prefix-safe behavioural summaries into a shallow, low-entropy differentiable decision tree ensemble. Unlike static neural trees (`SDT`, `DNDT`, `NODE`), EASP-Net operates directly on variable-length, imbalanced clickstreams without $\mathcal{O}(k^D)$ Kronecker scaling, while producing traceable routing paths alongside attention-verified event attributions.
- **SeqDT (Sequence Decision Tree):** An interpretable single-tree classifier induced directly over sequence-native temporal operators (multi-scale exponential recency accumulators, ordered entity-matched transition motifs, and early-vs-late prefix trajectory trends) with prefix-stage-balanced split weighting—providing microsecond CPU inference and exact polynomial-time `TreeSHAP` explanations.

## 2. Experimental Contribution
- **Leakage-Safe Multi-Stage Early Purchase Benchmark on Full-Scale REES46:** First systematic comparison of 5 tabular baselines (LR, DT, RF, XGBoost, LightGBM), 3 deep sequence encoders (GRU, LSTM, Transformer), `SeqDT`, and `EASP-Net` across **progressive pre-purchase completion stages (20%, 40%, 60%, 80%)** prioritized by **PR-AUC** and **F1** under real class imbalance (~12–15:1).
- **Four-Barrier Anti-Leakage & Anomaly Protocol:** Enforces (1) strict pre-first-purchase prefix truncation, (2) 30-minute inactivity re-sessionization (eliminating 60.7-day reused UUIDs), (3) global chronological + customer-disjoint splitting, and (4) train-only scaling/encoding, alongside explicit isolation of REES46's `2019-11-15` zero-purchase logging outage.
- **Cross-Dataset Generalisation Protocol:** Canonical schema harmonisation bridging REES46 with heterogeneous retailer event streams (Synerise RecSys 2025 or RetailRocket/Coveo fallback).

## 3. Explainability Contribution
- **Multi-Granularity Audited XAI:** Combines exact `TreeSHAP` (for `SeqDT` and tree baselines), root-to-leaf path traces + routing entropy (for `EASP-Net`), and `TimeSHAP`/leave-one-event-out perturbation auditing (to verify whether temporal attention weights faithfully reflect causal model sensitivity, explicitly distinguishing correlation from causation).
- **Cross-Prefix Explanation Consistency:** Quantifies how event and behavioural attributions evolve and remain consistent as an ongoing session progresses from 20% to 80% completion.

## 4. Software / Platform Contribution (Engineering Deliverable — Not Claimed as ML Novelty)
- **SeqVisionX Platform:** A reproducible, memory-bounded (8 GB RAM / CPU-compatible) DuckDB-to-Parquet research pipeline and **FastAPI** serving backend (`/upload-dataset`, `/preprocess`, `/predict`, `/explain`, `/model-metrics`, `/dataset-summary`) powering the SeqVisionX web interface with real validated model outputs clearly separated from demonstration fixtures.
