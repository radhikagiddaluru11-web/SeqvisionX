# SeqVisionX Deployment & Operations Guide

This guide covers reproducible setup, local CPU execution, FastAPI backend serving, React/TypeScript frontend hosting, and verification on resource-constrained hardware (`8 GB RAM`, `8 logical CPU cores`, no CUDA GPU).

---

## 1. Prerequisites

- **Python:** 3.12+ (`.venv` recommended)
- **Node.js:** 20+ (verified with Node `v24.14.0` and `npm.cmd`)
- **Hardware Baseline Tested:** Windows, 8 GB RAM, 8 CPU cores (CPU-only execution)

---

## 2. Backend Setup (Python + FastAPI)

```powershell
cd "c:\Users\radhi\final year project\SeqVisionX"

# 1. Create and activate virtual environment (if not already present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install ML & API dependencies
pip install -r requirements.txt
pip install -r api\requirements.txt

# 3. Copy optional environment config
copy api\.env.example api\.env

# 4. Launch FastAPI production server
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### API Verification
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `GET http://127.0.0.1:8000/api/health` (verifies all 10 checkpoints and `62` feature schema are loaded)

---

## 3. Frontend Setup (React + Vite + Liquid Glass UI)

### Development Server (HMR + `/api` proxy to `:8000`)
```powershell
cd "c:\Users\radhi\final year project\SeqVisionX\frontend"
npm.cmd install
npm.cmd run dev
```
Open `http://127.0.0.1:5173/`.

### Production Build & Preview
```powershell
cd "c:\Users\radhi\final year project\SeqVisionX\frontend"
npm.cmd run lint
npm.cmd run build
npm.cmd run preview -- --host 127.0.0.1 --port 4173
```
Note: `frontend/vite.config.ts` proxies `/api/*` requests to `http://127.0.0.1:8000` in both `dev` (`:5173`) and `preview` (`:4173`) modes. If deploying the static `frontend/dist/` bundle behind Nginx or a separate origin, set `VITE_API_URL` at build time (see `frontend/.env.example`) and add the frontend origin to `SEQVISIONX_CORS_ORIGINS` (see `api/.env.example`).

---

## 4. Reproducing the ML Pipeline (CPU / 8 GB RAM Safe)

All large-scale data stages stream through DuckDB and 16-shard Parquet partitioning (`datasets/processed/`) with explicit memory limits (`configs/preprocessing.yaml`, `configs/sequence_generation.yaml`):

```powershell
# Stage 1: Out-of-core raw dataset profiling
python -m src.profiling.profile_datasets

# Phase 3: Cleaning, bot filtering, 30-min inactivity sessionization, temporal+customer splits
python -m src.preprocessing.clean_events
python -m src.preprocessing.session_reconstruction
python -m src.preprocessing.data_validation

# Phase 4: Strict pre-purchase sequence building & 20/40/60/80% prefix generation
python -m src.sequence_generation.build_sequences
python -m src.sequence_generation.prefix_generator
python -m src.sequence_generation.sequence_validator

# Phase 5: 62 causal feature engineering & train-only scaling
python -m src.feature_engineering.feature_validation

# Phases 6 & 7: Train baselines + SeqDT, GRU, LSTM, Transformer, EASP-Net
python -m src.training.train_baselines
python -m src.training.train_proposed

# Phases 8 & 9: Explainability, significance tests, ablations, robustness & plots
python -m src.explainability.global_explainer
python -m src.evaluation.compare_models
python -m src.evaluation.early_prediction
python -m src.evaluation.ablation
python -m src.evaluation.cross_dataset
python -m src.evaluation.generate_evaluation_report
```

---

## 5. Automated Test Execution

```powershell
cd "c:\Users\radhi\final year project\SeqVisionX"
.\.venv\Scripts\python.exe -m pytest tests/ api/tests/ -v
```

Frontend lint & build check:
```powershell
cd "c:\Users\radhi\final year project\SeqVisionX\frontend"
npm.cmd run lint
npm.cmd run build
```
