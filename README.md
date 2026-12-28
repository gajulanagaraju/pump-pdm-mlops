# Pump Predictive Maintenance — Production MLOps Platform

A production-grade, open-source Predictive Maintenance (PdM) & MLOps platform rebuilt from Parinitha Gurram's centrifugal pump failure prediction project (`FM-01` through `FM-08`), designed for a **hybrid workflow**:
- **Google Colab GPU (T4 / L4 / A100)** for heavy GPU-accelerated training, Optuna hyperparameter/horizon sweeps, and PyTorch temporal deep learning (`TransformerFusionLite`, `LSTMAutoencoder`).
- **Local Docker Compose MLOps Stack** for experiment tracking (**MLflow**), real-time & batch serving (**FastAPI + WebSockets + Live Dashboard**), streaming telemetry (**Redpanda**), drift detection (**Evidently / Statistical Drift Engine**), and live observability (**Prometheus + Grafana**).

---

## Architecture Overview

```text
Synthetic / SCADA Telemetry (1-min ticks)
   │
   ├──► Data Quality Contracts (Pandera-style frozen, gap, range checks)
   ├──► Unified Feature Engine (60m + 6h rolling stats, baseline deltas, physics ratios)
   │
   ├──► [Offline / Google Colab GPU]
   │       ├── Correlation & Causality Engine (Pearson/Spearman, VIF, Lagged CCF, Granger, MI)
   │       ├── Pump-Rotation CV + Optuna HPO + Probability Calibration
   │       ├── Models: Calibrated LogReg, RF, XGBoost (CUDA), PyTorch TransformerFusionLite,
   │       │           Unsupervised IsolationForest & LSTM-Autoencoder (Flow-Only ready)
   │       └── MLflow Tracking & Model Registry (@champion / @challenger)
   │
   └──► [Online / Local Docker Compose]
           ├── Redpanda / Stream Simulator (replays holdout P-01 + optional Drift Injection)
           ├── FastAPI Service (/v1/predict, /v1/explain, /ws/stream, /metrics, Live UI at /)
           ├── SHAP / Sensor Attribution mapped to FM-01..FM-08 Inspection Playbooks
           ├── Alert State Machine (NORMAL → WATCH → WARNING → ALERT + k-persistence)
           └── Drift Monitor (PSI, KS-Test, Wasserstein, Quality & Alarm-Rate Drift)
                  └──► Prometheus + Grafana Dashboards + Auto-Retrain Webhook
```

---

## Quick Start (Local Python — No Docker Required to Test)

```powershell
cd pump-pdm-mlops
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Generate synthetic multi-pump datasets (FM-01 Cavitation, FM-03 Bearing, FM-06 Blockage, etc.)
python -m src.data.synthetic_generator --failure-modes FM-01_cavitation FM-03_bearing_degradation FM-06_blockage --n-pumps 6 --days 30

# 2. Run Correlation & Causality Establishment report
python -m src.analysis.correlation --dataset FM-01_cavitation

# 3. Run Leakage-Guarded Pump-Rotation Training + Optuna Tuning + Calibration + MLflow
python -m src.training.tune_and_train --dataset FM-01_cavitation --horizon 60 --holdout P-01 --n-trials 10

# 4. Run Drift Detection Simulation (Baseline vs. Drifted Holdout P-01)
python -m src.monitoring.drift_monitor --dataset FM-01_cavitation --inject-drift --shift-pct 0.18

# 5. Launch FastAPI Inference Server + Live Operations Dashboard (http://localhost:8000)
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000 --reload

# 6. (In another terminal) Replay Holdout P-01 live into the dashboard
python -m src.serving.stream_simulator --dataset FM-01_cavitation --pump P-01 --speed 120
```

---

## Quick Start (Local Docker Compose MLOps Stack)

Requires **Docker Desktop** installed and running:

```powershell
cd pump-pdm-mlops
docker compose -f docker/docker-compose.yml up --build -d
```

Services started:
- **Live PdM Dashboard & FastAPI API**: `http://localhost:8000` (Swagger docs: `http://localhost:8000/docs`)
- **MLflow Tracking & Model Registry**: `http://localhost:5000`
- **Grafana Observability & Drift Dashboards**: `http://localhost:3000` (login: `admin` / `admin`)
- **Prometheus Metrics**: `http://localhost:9090`
- **Redpanda Kafka-Compatible Broker**: `localhost:19092`

---

## Using Google Colab GPU + Syncing to Local Docker MLOps

Open [`notebooks/colab_gpu_training_and_tuning.ipynb`](notebooks/colab_gpu_training_and_tuning.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 / L4 / A100 GPU**.

Two sync modes are built in:
1. **Offline Artifact Bundle (Zero Networking Setup — Recommended for Sharing)**: Colab trains GPU models (XGBoost CUDA + PyTorch `TransformerFusionLite` + `LSTMAutoencoder` + Optuna), writes a self-contained `artifacts/colab_bundle.zip` (model weights, calibrated thresholds, MLflow run JSON, correlation reports, reference baseline), and you unzip it into `pump-pdm-mlops/artifacts/` so your local Docker Compose FastAPI & Drift Monitor immediately serve the GPU-trained Champion model.
2. **Live Remote MLflow Logging**: Expose your local Docker MLflow port (`5000`) via Cloudflare Quick Tunnel (`cloudflared tunnel --url http://localhost:5000`) or `ngrok http 5000` and paste the HTTPS URL into Cell 2 of the Colab notebook so every GPU trial logs live to your local MLflow UI!

---

## Running Tests

```powershell
pytest -v
```
