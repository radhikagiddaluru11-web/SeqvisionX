# SeqVisionX: An Explainable Hybrid Platform for Intelligent Sequence Classification

SeqVisionX is a reproducible, end-to-end machine learning research pipeline and interactive web platform for **early e-commerce purchase intention prediction** from partial customer clickstream sequences (`20%`, `40%`, `60%`, and `80%` observed sequence completion within a 24-hour prediction horizon), without future-event leakage.

---

## Key Verified Results (`REES46 / OpenCDP`, 109.95M Events)

- **Scale & Data Integrity:** Profiled `109,950,743` raw events across `2019-Oct.csv` and `2019-Nov.csv` (`5,316,649` users), removed `130,739` exact duplicates, quarantined `1,191` anomalous high-frequency bot accounts (`1,609,572` events), reconstructed `18,656,561` sessions using a 30-minute inactivity rule, isolated the November 14–16 (`37h`) purchase-logging outage, and enforced strict customer-disjoint temporal splits (`0` customer/session overlap).
- **10 Models Evaluated (`test_clean`, `n = 320,000` prefixes, `10.51%` positives):**
  - **EASP-Net (Proposed Hybrid GRU + Tabular Gating + Neural-Guided Tree):** Highest overall F1 (`0.3296`), highest overall ROC-AUC (`0.7131`), highest F1 across all four early checkpoints (`0.1958` / `0.3028` / `0.3657` / `0.3976`), and statistically significant earliest-stage gain at `20%` completion (`PR-AUC = 0.1764` vs. LightGBM `0.1647`, `Δ = +0.01157, p < 0.001`).
  - **LightGBM (Top Tabular GBDT Baseline):** Highest overall PR-AUC (`0.2688`, ROC-AUC `0.7077`, F1 `0.3226`), strong at mid-to-late prefixes (`40%–80%`).
  - **SeqDT (Proposed Single-Tree Sequence Classifier):** Improves F1 (`0.3071`) over tabular CART (`0.3044`) with sub-millisecond inference (`0.368 ms / 1k` samples) and human-readable single-path decision rules, while trailing ensemble GBDTs in ranking PR-AUC (`0.2513`).
- **Ablation Honesty Finding:** Replacing EASP-Net's neural-guided tree head with a linear head (`ablate_linear_head_no_tree`) lifts PR-AUC to `0.2757` and F1 to `0.3337`, demonstrating that the adaptive sequence-tabular fusion gate drives accuracy while the differentiable tree head trades optimization headroom for structured rule-path explainability.
- **Cross-Dataset Status:** Canonical Synerise RecSys Challenge 2025 schema adapter is implemented and unit-tested (`src/evaluation/cross_dataset.py`), with live benchmark execution explicitly reported as `NOT_RUN_MISSING_LOCAL_FILES` due to absence of raw Synerise files locally; cross-category generalization (`4` product verticals) and temporal outage robustness are reported from observed data.

---

## Project Architecture

```text
SeqVisionX/
├── api/                         # FastAPI backend (model registry, XAI, dataset upload/preprocess)
├── checkpoints/                 # Saved scalers, sequence vocabs, sklearn/GBDT & PyTorch weights
├── configs/                     # Dataset, preprocessing, sequence, baseline, and neural configs
├── datasets/                    # Processed Parquet shards & feature matrices (gitignored)
├── frontend/                    # React 19 + TypeScript + Tailwind v4 Liquid Glass UI
├── results/                     # JSON/CSV metrics, markdown reports, IEEE paper manuscript
│   └── phase_completion_reports/# Verified completion reports for every phase
├── src/
│   ├── profiling/               # Out-of-core DuckDB profiling
│   ├── preprocessing/           # Cleaning, bot isolation, 30-min sessionization, validation
│   ├── sequence_generation/     # Pre-purchase sequence extraction & 20/40/60/80% prefixes
│   ├── feature_engineering/     # 62 causal behavioural, temporal & sequence features
│   ├── models/                  # Baselines + SeqDT, GRU, LSTM, Transformer, EASP-Net
│   ├── training/                # Train & threshold calibration pipelines
│   ├── explainability/          # TreeSHAP, integrated gradients, perturbation, counterfactuals
│   └── evaluation/              # Early curves, bootstrap CI, McNemar, ablations, cross-dataset
├── tests/                       # Pytest suites across preprocessing, models, XAI, evaluation & e2e
├── visualizations/              # Publication PR/ROC/early/confusion & explainability figures
├── DEPLOYMENT.md                # Full setup, CPU reproduction, and hosting guide
└── requirements.txt             # Python dependencies
```

---

## Quick Start

1. **Start the FastAPI Backend (`:8000`):**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start the React Liquid Glass Frontend (`:5173`):**
   ```powershell
   cd frontend
   npm.cmd run dev
   ```
3. **Run All Automated Tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/ api/tests/ -v
   ```

See [DEPLOYMENT.md](DEPLOYMENT.md) for environment variables, production builds, and pipeline reproduction commands.

---

## Key Research & Engineering Deliverables

- IEEE Manuscript: [`results/SeqVisionX_IEEE_Conference_Paper.md`](results/SeqVisionX_IEEE_Conference_Paper.md)
- Master Evaluation Report: [`results/evaluation_report.md`](results/evaluation_report.md)
- Literature Review & Gap Analysis: [`results/literature_review.md`](results/literature_review.md), [`results/research_gap_analysis.md`](results/research_gap_analysis.md)
- Explainability Audit: [`results/explainability_report.md`](results/explainability_report.md)
