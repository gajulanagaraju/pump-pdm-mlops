# Pump PdM MLOps — Verified Colab GPU Results & Quickstart Reference

## Project Quickstart (README)

# Pump Predictive Maintenance â€” Production MLOps Platform

A production-grade, open-source Predictive Maintenance (PdM) & MLOps platform rebuilt from Parinitha Gurram's centrifugal pump failure prediction project (`FM-01` through `FM-08`), designed for a **hybrid workflow**:
- **Google Colab GPU (T4 / L4 / A100)** for heavy GPU-accelerated training, Optuna hyperparameter/horizon sweeps, and PyTorch temporal deep learning (`TransformerFusionLite`, `LSTMAutoencoder`).
- **Local Docker Compose MLOps Stack** for experiment tracking (**MLflow**), real-time & batch serving (**FastAPI + WebSockets + Live Dashboard**), simulated live telemetry over HTTP, drift detection (**built-in PSI / KS / Wasserstein checks**), and live observability (**Prometheus + Grafana**).

---

## Architecture Overview

```text
Synthetic / SCADA Telemetry (1-min ticks)
   â”‚
   â”œâ”€â”€â–º Data Quality Contracts (custom frozen, gap, range checks)
   â”œâ”€â”€â–º Unified Feature Engine (60m + 6h rolling stats, baseline deltas, physics ratios)
   â”‚
   â”œâ”€â”€â–º [Offline / Google Colab GPU]
   â”‚       â”œâ”€â”€ Correlation & Causality Engine (Pearson/Spearman, VIF, Lagged CCF, Granger, MI)
   â”‚       â”œâ”€â”€ Pump-Rotation CV + Optuna HPO + Probability Calibration
   â”‚       â”œâ”€â”€ Models: Calibrated LogReg, RF, XGBoost (CUDA), PyTorch TransformerFusionLite,
   â”‚       â”‚           Unsupervised IsolationForest & LSTM-Autoencoder (Flow-Only ready)
   â”‚       â””â”€â”€ MLflow Experiment Tracking + local champion bundle
   â”‚
   â””â”€â”€â–º [Online / Local Docker Compose]
           â”œâ”€â”€ Stream Simulator over HTTP (replays holdout P-01 + optional Drift Injection)
           â”œâ”€â”€ FastAPI Service (/v1/ingest/tick, /v1/predict/csv, /ws/stream, /metrics, Live UI at /)
           â”œâ”€â”€ Sensor Attribution (SHAP if installed) mapped to FM-01..FM-08 Inspection Playbooks
           â”œâ”€â”€ Alert State Machine (NORMAL â†’ WATCH â†’ WARNING â†’ ALERT + k-persistence)
           â””â”€â”€ Drift Monitor (PSI, KS-Test, Wasserstein, Missing-Data Drift)
                  â””â”€â”€â–º Prometheus + Grafana Dashboards (retraining is recommended, not automatic)
```

---

## Quick Start (Local Python â€” No Docker Required to Test)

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
- **MLflow Tracking**: `http://localhost:5000`
- **Grafana Observability & Drift Dashboards**: `http://localhost:3000` (login: `admin` / `admin`)
- **Prometheus Metrics**: `http://localhost:9090`
- **Redpanda Kafka-Compatible Broker**: `localhost:19092` (runs, but nothing publishes to or reads from it yet)

---

## Using Google Colab GPU + Syncing to Local Docker MLOps

Open [`notebooks/colab_gpu_training_and_tuning.ipynb`](notebooks/colab_gpu_training_and_tuning.ipynb) in Google Colab and select **Runtime â†’ Change runtime type â†’ T4 / L4 / A100 GPU**.

Two sync modes are built in:
1. **Offline Artifact Bundle (Zero Networking Setup â€” Recommended for Sharing)**: Colab trains GPU models (XGBoost CUDA + PyTorch `TransformerFusionLite` + `LSTMAutoencoder` + Optuna), writes a self-contained `artifacts/colab_bundle.zip` (model weights, calibrated thresholds, MLflow run JSON, correlation reports, reference baseline), and you unzip it into `pump-pdm-mlops/artifacts/` so your local Docker Compose FastAPI & Drift Monitor immediately serve the GPU-trained Champion model.
2. **Live Remote MLflow Logging**: Expose your local Docker MLflow port (`5000`) via Cloudflare Quick Tunnel (`cloudflared tunnel --url http://localhost:5000`) or `ngrok http 5000` and paste the HTTPS URL into Cell 2 of the Colab notebook so every GPU trial logs live to your local MLflow UI!

---

## Running Tests

```powershell
pytest -v
```


---
## Verified Correlation Report — FM-01 Cavitation

# Sensor Correlation & Causality Report â€” `FM-01_cavitation`

## 1. Precursor Lead-Time, Mutual Information & Granger Causality
| Sensor | Peak Lagged Corr | Optimal Lag (min) | Max Lead (min) | Direction | Mutual Info | Granger p-val | VIF |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `motor_current` | -0.044 | 0 | 0 | weak | 0.0009 | 0.000226 | 2.05 |
| `suction_pressure` | -0.609 | 0 | 120 | decrease | 0.0460 | 0 | 3.68 |
| `discharge_pressure` | -0.258 | 0 | 40 | decrease | 0.0208 | 0 | 2.67 |
| `flow` | -0.122 | 0 | 0 | decrease | 0.0107 | 0 | 1.88 |
| `vibration` | +0.794 | 0 | 120 | increase | 0.0513 | 0 | 2.89 |
| `ambient_temp` | +0.005 | 120 | 0 | weak | 0.0021 | 0.9054 | 2.20 |
| `bearing_temp` | -0.001 | 0 | 0 | weak | 0.0000 | 0.151 | 4.18 |
| `seal_temp` | +0.002 | 110 | 0 | weak | 0.0005 | 0.8341 | 3.00 |
| `vibration_axial` | +0.006 | 105 | 0 | weak | 0.0000 | 0.8128 | 1.38 |

## 2. Top Sensor-Pair Correlation Shifts (Normal vs. Fault Regime)
| Sensor Pair | Normal Spearman | Fault Spearman | Abs Shift |
| :--- | ---: | ---: | ---: |
| `suction_pressure` â†” `discharge_pressure` | -0.186 | +0.707 | 0.893 |
| `suction_pressure` â†” `vibration` | -0.069 | -0.928 | 0.859 |
| `flow` â†” `vibration` | +0.161 | -0.558 | 0.719 |
| `suction_pressure` â†” `flow` | -0.054 | +0.554 | 0.608 |
| `discharge_pressure` â†” `vibration` | -0.153 | -0.755 | 0.602 |
| `motor_current` â†” `suction_pressure` | -0.306 | +0.136 | 0.442 |

## 3. Programmed Site Sensor-Profile Feasibility
| Profile | Sensors | Info Coverage (%) | Peak Sensor Corr | Feasible? |
| :--- | :--- | ---: | ---: | :--- |
| `full` | motor_current, suction_pressure, discharge_pressure, flow, vibration, ambient_temp, bearing_temp, seal_temp, vibration_axial | 100.0% | 0.794 | YES |
| `core_6` | motor_current, suction_pressure, discharge_pressure, flow, vibration, ambient_temp | 99.6% | 0.794 | YES |
| `site_flow_only` | flow, discharge_pressure, motor_current | 24.5% | 0.258 | YES |


---
## Verified Correlation Report — FM-03 Bearing Degradation

# Sensor Correlation & Causality Report â€” `FM-03_bearing_degradation`

## 1. Precursor Lead-Time, Mutual Information & Granger Causality
| Sensor | Peak Lagged Corr | Optimal Lag (min) | Max Lead (min) | Direction | Mutual Info | Granger p-val | VIF |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `motor_current` | +0.209 | 0 | 100 | increase | 0.0113 | 0.2851 | 2.23 |
| `suction_pressure` | +0.004 | 0 | 0 | weak | 0.0001 | 0.793 | 2.38 |
| `discharge_pressure` | -0.009 | 0 | 0 | weak | 0.0000 | 0.4991 | 2.23 |
| `flow` | -0.003 | 0 | 0 | weak | 0.0039 | 0.3173 | 2.29 |
| `vibration` | +0.892 | 0 | 120 | increase | 0.1577 | 0 | 11.05 |
| `ambient_temp` | -0.008 | 120 | 0 | weak | 0.0000 | 0.2825 | 1.26 |
| `bearing_temp` | +0.739 | 0 | 120 | increase | 0.1047 | 0 | 6.28 |
| `seal_temp` | -0.005 | 120 | 0 | weak | 0.0000 | 0.7511 | 3.29 |
| `vibration_axial` | +0.893 | 0 | 120 | increase | 0.1475 | 0 | 11.61 |

## 2. Top Sensor-Pair Correlation Shifts (Normal vs. Fault Regime)
| Sensor Pair | Normal Spearman | Fault Spearman | Abs Shift |
| :--- | ---: | ---: | ---: |
| `vibration` â†” `bearing_temp` | -0.185 | +0.908 | 1.093 |
| `vibration` â†” `vibration_axial` | -0.105 | +0.968 | 1.072 |
| `bearing_temp` â†” `vibration_axial` | -0.089 | +0.912 | 1.002 |
| `motor_current` â†” `vibration_axial` | -0.173 | +0.532 | 0.705 |
| `motor_current` â†” `vibration` | +0.101 | +0.558 | 0.457 |
| `suction_pressure` â†” `vibration` | +0.337 | +0.042 | 0.294 |

## 3. Programmed Site Sensor-Profile Feasibility
| Profile | Sensors | Info Coverage (%) | Peak Sensor Corr | Feasible? |
| :--- | :--- | ---: | ---: | :--- |
| `full` | motor_current, suction_pressure, discharge_pressure, flow, vibration, ambient_temp, bearing_temp, seal_temp, vibration_axial | 100.0% | 0.893 | YES |
| `core_6` | motor_current, suction_pressure, discharge_pressure, flow, vibration, ambient_temp | 40.7% | 0.892 | YES |
| `site_flow_only` | flow, discharge_pressure, motor_current | 3.6% | 0.209 | YES |


---
## Verified Correlation Report — FM-06 Blockage

# Sensor Correlation & Causality Report â€” `FM-06_blockage`

## 1. Precursor Lead-Time, Mutual Information & Granger Causality
| Sensor | Peak Lagged Corr | Optimal Lag (min) | Max Lead (min) | Direction | Mutual Info | Granger p-val | VIF |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `motor_current` | +0.237 | 0 | 70 | increase | 0.0230 | 0 | 1.26 |
| `suction_pressure` | -0.620 | 0 | 120 | decrease | 0.0684 | 0 | 2.65 |
| `discharge_pressure` | +0.565 | 0 | 120 | increase | 0.0561 | 0 | 3.52 |
| `flow` | -0.452 | 0 | 120 | decrease | 0.0606 | 0 | 1.64 |
| `vibration` | +0.327 | 0 | 100 | increase | 0.0342 | 0 | 1.83 |
| `ambient_temp` | +0.030 | 0 | 0 | weak | 0.0001 | 0.3183 | 1.52 |
| `bearing_temp` | +0.009 | 0 | 0 | weak | 0.0006 | 0.7924 | 2.31 |
| `seal_temp` | +0.009 | 0 | 0 | weak | 0.0005 | 0.7981 | 2.09 |
| `vibration_axial` | +0.003 | 70 | 0 | weak | 0.0000 | 0.2141 | 1.51 |

## 2. Top Sensor-Pair Correlation Shifts (Normal vs. Fault Regime)
| Sensor Pair | Normal Spearman | Fault Spearman | Abs Shift |
| :--- | ---: | ---: | ---: |
| `suction_pressure` â†” `flow` | -0.055 | +0.816 | 0.871 |
| `flow` â†” `vibration` | +0.161 | -0.670 | 0.831 |
| `suction_pressure` â†” `vibration` | +0.013 | -0.765 | 0.777 |
| `motor_current` â†” `flow` | +0.197 | -0.549 | 0.747 |
| `motor_current` â†” `discharge_pressure` | -0.021 | +0.643 | 0.664 |
| `motor_current` â†” `vibration` | -0.041 | +0.616 | 0.657 |

## 3. Programmed Site Sensor-Profile Feasibility
| Profile | Sensors | Info Coverage (%) | Peak Sensor Corr | Feasible? |
| :--- | :--- | ---: | ---: | :--- |
| `full` | motor_current, suction_pressure, discharge_pressure, flow, vibration, ambient_temp, bearing_temp, seal_temp, vibration_axial | 100.0% | 0.620 | YES |
| `core_6` | motor_current, suction_pressure, discharge_pressure, flow, vibration, ambient_temp | 99.5% | 0.620 | YES |
| `site_flow_only` | flow, discharge_pressure, motor_current | 57.4% | 0.565 | YES |

