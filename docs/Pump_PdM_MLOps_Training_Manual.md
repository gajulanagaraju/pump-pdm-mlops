# Centrifugal Pump Predictive Maintenance & Production MLOps
## Complete Architecture, Correlation, Google GPU & Real-Data Onboarding Training Manual

**Project Repository:** `https://github.com/gajulanagaraju/pump-pdm-mlops`  
**Audience:** Parinitha Gurram (AI/ML Intern — Programmed) & Reliability Engineering / Operations Stakeholders  
**Purpose:** Comprehensive learning, onboarding, and stakeholder handover guide covering every production MLOps block, live synthetic-to-real validation results, Google GPU acceleration, and SCADA/CMMS integration.

---

## 1. Executive Summary — From Capstone Prototype to Production MLOps

Predictive maintenance on industrial centrifugal pumps fails in the real world not because of model choice, but because of **data leakage, uncalibrated alarm thresholds, training-serving feature skew, sensor drift, and black-box alerts that maintenance crews cannot act on**.

This rebuilt production platform transforms an offline pump-failure PoC into a **complete closed-loop MLOps system** built on 100% open-source tooling:
- **Zero-Leakage Evaluation**: Pump-level rotation cross-validation (leave-pumps-out) plus an untouched holdout pump (`P-01`) ensures metrics reflect real generalization to unseen equipment.
- **Verified Colab GPU Benchmark Results (`FM-01_cavitation`, 10 pumps × 60 days)**:
  - **Full 9-Sensor Profile**: **33/33 CV failures caught (100%)**, **87.9% warned ≥ 30 min ahead**, **64.0 min average lead time**, only **0.0389 false alarms/pump-week** (Event F1 = **0.9565**). On untouched holdout `P-01`: **5/5 caught (100%)**, **46.0 min avg lead**, **0 false alarms** (Event F1 = **1.000**).
  - **Programmed Real-Site Flow-Only Profile (`flow`, `discharge_pressure`, `motor_current`)**: **33/33 CV failures caught (100%)**, **61.5 min avg lead**, **0.0 false alarms/pump-week**; Holdout `P-01`: **5/5 caught (100%)**, **60.0 min avg lead**, **0 false alarms**!
- **Hybrid Compute Architecture**: Heavy GPU tuning and deep learning burst to **Google Colab GPUs (T4 / L4 / A100)**, while serving, experiment tracking, streaming telemetry, and drift detection run locally via **Docker Compose** (or isolated Python `.venv`).

---

## 2. End-to-End Architecture Blocks Explained

### Block 1 — Physics-Informed Synthetic Data Generator (`src/data/synthetic_generator.py`)
Why start with physics-informed synthetic data? Public pump benchmarks (like SKAB or Zenodo) either have acute 10-second faults or extreme 0.005% imbalance that do not match real centrifugal pump degradation curves.
- Simulates **10 independent pumps (`P-01`..`P-10`) × 60 days at 1-minute resolution** (~864,000 rows per dataset) saved in compressed **Apache Parquet**.
- Models **all 8 industrial failure modes (`FM-01` through `FM-08`)** plus a **mixed-failure fleet** dataset:
  1. `FM-01 Cavitation` (impeller blade inlet vapour collapse: suction pressure drop + broadband vibration surge)
  2. `FM-02 Dry Running` (mechanical seal overheating: flow drops to zero, seal temperature spikes rapidly)
  3. `FM-03 Bearing Degradation` (rolling element spalling: slow-developing vibration, axial vibration, bearing temp rise)
  4. `FM-04 Shaft Misalignment` (coupling cyclic load: axial + radial vibration and bearing temperature increase)
  5. `FM-05 Rotor / Impeller Unbalance` (1× centrifugal mass imbalance: radial vibration surge)
  6. `FM-06 Blockage` (suction/impeller obstruction: flow drops, suction drops, discharge & current shift)
  7. `FM-07 Motor & Electrical Failure` (stator winding/rotor bar degradation: motor current & thermal rise)
  8. `FM-08 Impeller Wear` (abrasive wear-ring clearance loss: gradual head & flow efficiency decay)
- Injects real-world operational messiness: unique per-pump healthy baselines, diurnal ambient temperature waves, planned maintenance stops (`run_status = 0`), random NaN sensor dropouts (~0.2%), frozen-sensor glitches (20-min flatlines), and ~15% **prevented** (intervened-early) faults to test leakage-safe exclusion masks.

### Block 2 — Data Quality Contracts & Unified Feature Engine (`src/data/schemas.py`, `src/data/features.py`)
- **Data Quality Gate (`validate_and_flag_quality`)**: Enforces required columns, monotonic timestamps, sampling gap detection (>2 min), physical bounds from `configs/fm_catalog.yaml`, frozen-sensor detection (rolling variance = 0 while running), and missingness thresholds at **both** training and live inference time.
- **Zero Training-Serving Skew (`features.py`)**: A single shared feature computation kernel powers both batch training (`make_windows`) and real-time streaming inference (`compute_window_features_from_buffer`):
  - **Windowing**: 60-minute sliding window stepped every 10 minutes + 15-minute acceleration delta + 6-hour long-term trend + 24-hour causal pump-specific baseline z-score (`__base_z`).
  - **Cross-Sensor Physics Features**: Automatically derives `phys_head_delta` (`discharge_pressure - suction_pressure`), `phys_hyd_eff_proxy` (`flow * discharge_pressure / motor_current`), `phys_flow_per_amp`, and `phys_bearing_temp_rise` (`bearing_temp - ambient_temp`)—yielding **132 engineered features** on the full 9-sensor profile and **72 features** on the 3-sensor flow-only profile.
  - **Leakage Guard (`get_feature_cols`)**: Strictly enforces the `channel__stat` naming convention and throws a hard `ValueError` if any ground-truth (`gt_*`) or target column ever enters the feature matrix.

### Block 3 — Correlation & Causality Establishment (`src/analysis/correlation.py`)
Before training any ML model, the pipeline scientifically proves **which sensors carry precursor signal**, **how far ahead they react**, and **whether Programmed's flow-only sites can detect each failure mode**:
1. **Regime Correlation Shift (Normal vs. Fault Spearman Matrix)**: Reveals physical coupling breakdowns (e.g., in `FM-01 Cavitation`, `suction_pressure ↔ vibration` flips from `-0.069` in normal operation to `-0.928` during cavitation—an `0.859` regime shift!).
2. **Lagged Cross-Correlation (CCF)**: Measures precursor lead time up to 120 minutes ahead.
3. **Granger Causality F-Test**: Statistically verifies ($p < 0.01$) whether changes in sensor $X$ forecast future failure proximity.
4. **Mutual Information (MI)** & **VIF Multicollinearity Diagnostics**: Captures non-linear signatures and flags collinear channels ($VIF > 10$, e.g., `vibration` and `vibration_axial` during bearing degradation).

#### Actual Verified Correlation Results Across Failure Modes

| Failure Mode | Primary Precursor Sensors (Peak Lagged $r$, Max Lead) | Biggest Normal→Fault Regime Shift | `site_flow_only` Info Coverage & Feasibility |
| :--- | :--- | :--- | :--- |
| **`FM-01` Cavitation** | `vibration` (+0.794, 120m), `suction_pressure` (-0.609, 120m), `discharge_pressure` (-0.258, 40m) — all Granger $p = 0$ | `suction_pressure ↔ discharge_pressure`: `-0.186 → +0.707` (**0.893 shift**) | **24.5%** coverage (peak $r = 0.258$) → **FEASIBLE** (verified 5/5 holdout caught!) |
| **`FM-03` Bearing Degradation** | `vibration_axial` (+0.893, 120m), `vibration` (+0.892, 120m), `bearing_temp` (+0.739, 120m) — all Granger $p = 0$ | `vibration ↔ bearing_temp`: `-0.185 → +0.908` (**1.093 shift**) | **3.6%** coverage (only weak `motor_current` +0.209) → **NEEDS Vibration / Bearing Temp Retrofit** |
| **`FM-06` Blockage** | `suction_pressure` (-0.620, 120m), `discharge_pressure` (+0.565, 120m), `flow` (-0.452, 120m), `motor_current` (+0.237, 70m) | `suction_pressure ↔ flow`: `-0.055 → +0.816` (**0.871 shift**) | **57.4%** coverage (peak $r = 0.565$) → **HIGHLY FEASIBLE** on flow-only pumps! |

**Engineering Insight for Stakeholders:** This correlation block immediately gives Programmed an honest, evidence-backed sensor ROI recommendation: deploy immediately on existing flow/pressure/current SCADA tags for **Cavitation (`FM-01`)** and **Blockage (`FM-06`)**, and prioritize adding low-cost clip-on vibration/temperature sensors on critical pumps where **Bearing Degradation (`FM-03`)** is the primary risk.

### Block 4 — Training, Optuna Tuning, Calibration & Deep Learning (`src/training/`)
- **Leakage-Safe Pump Rotation CV**: Splits pumps into 5 rotating `(train, val, test)` rounds so overlapping sliding windows from the same pump NEVER cross train/test boundaries; `P-01` is held out completely as an unseen deployment test.
- **Automated Optuna Hyperparameter Optimization**: Searches XGBoost depth, learning rate, subsampling, and regularization inside the pump-rotation folds optimizing validation PR-AUC.
- **Post-Hoc Probability Calibration (`PostHocCalibrator`)**: Fits Platt (`sigmoid`) or `isotonic` calibration strictly on validation pumps. This fixes the classic imbalanced-learning trap where `class_weight="balanced"` or `scale_pos_weight` saturates scores near `0` or `1` and destabilizes thresholds across unseen pumps (achieving Brier score `0.0005`!).
- **Multi-Family Model Benchmarking**:
  - Tabular Supervised: `LogReg` (with `ClipToTrainRange` + `StandardScaler`), `RandomForest`, `XGBoost` (`tree_method="hist"`, CUDA GPU enabled).
  - Temporal Deep Learning (PyTorch GPU AMP): `TransformerFusionLiteClassifier` operating directly on raw `(60, N_sensors)` sequences.
  - Unsupervised Normal-Only Fallback: `IsolationForestDetector` and PyTorch `LSTMAutoencoderDetector` trained exclusively on healthy (`gt_state == normal`) periods for unlabelled real SCADA deployments.
- **Operational Event Scoring (`evaluate_events.py`)**: Evaluates failure-by-failure with **$k$-consecutive window persistence (`k = 2`)** to suppress transient single-window false alarms while measuring caught rate, ≥30-min early warning rate, average lead time, and false alarms per pump-week.

### Block 5 — Real-Time Serving, Sensor Attribution & Alert State Machine (`src/serving/`)
- **FastAPI Serving Layer (`api.py`)**: Exposes `/v1/ingest/tick`, `/v1/predict/csv`, `/v1/models`, `/v1/drift/run`, `/v1/replay/start`, `/v1/alerts/ack`, Prometheus `/metrics`, and live WebSocket `/ws/stream`.
- **Per-Alert Sensor Attribution (`explain.py`)**: Uses an importance-weighted baseline-z method by default, or SHAP `TreeExplainer` when `shap` is installed, to aggregate feature contributions back to physical sensors and automatically map alerts to the corresponding `FM-01..FM-08` maintenance **Inspection Playbook** from `configs/fm_catalog.yaml`.
- **4-State Operational Alert Machine (`state_machine.py`)**: `NORMAL → WATCH → WARNING → ALERT` with $k$-consecutive persistence and operator acknowledgement tracking.
- **Interactive Live Operations Console (`frontend/index.html`)**: Single-pane browser dashboard displaying live risk vs. threshold, live sensor streams, per-alert sensor attribution bars, recommended crew inspection actions, per-sensor PSI drift bars, and one-click **Replay Holdout P-01**, **Check Clean Drift**, and **Inject Calibration Drift** controls.

### Block 6 — MLOps Observability, Drift Detection & Experiment Tracking (`src/monitoring/`, `docker/`)
- **MLflow Tracking (`http://localhost:5000`)**: Logs every Optuna hyperparameter, CV fold metric, event summary, holdout score, timeline chart, and serialized Champion bundle with `sklearn_version` lineage.
- **Statistical Drift Monitor (`drift_monitor.py`)**: Compares live telemetry against the saved 20,000-row training reference baseline using **Population Stability Index (PSI)**, **2-sample KS test**, **Wasserstein distance**, **sigma mean shift**, and **missingness delta**. Policy: flags `DRIFT ALERT` and sets `retrain_recommended = true` when dataset drift share ≥ 30% or max PSI ≥ 0.25.
  - Verified live test on `FM-01_cavitation`: injecting +18% calibration shift triggered `9/9 sensors drifted` (`flow` PSI = 8.28, `suction_pressure` PSI = 7.79, `discharge_pressure` PSI = 5.70) and flipped the live dashboard & Prometheus gauge immediately.
- **Local Docker Compose Stack (`docker/docker-compose.yml`)**: One-command deployment of **MLflow**, **FastAPI + Live Console**, **Redpanda** (Kafka-compatible broker, not yet connected to any code), **Prometheus**, and **Grafana** (with pre-provisioned `pdm_mlops_dashboard.json`).

---

## 3. Where & What Runs on Google GPUs vs. Local CPU

| Component / Job | Where It Runs | Hardware | Why |
| :--- | :--- | :--- | :--- |
| **Synthetic Parquet Generation (10 pumps × 60d)** | Google Colab or Local | CPU / High-RAM | Vectorized NumPy/Pandas; takes ~15s in Colab |
| **Correlation, CCF, Granger & VIF Reports** | Google Colab or Local | CPU | Fast SciPy/NumPy matrix math |
| **XGBoost + Optuna 25–100 Trial Sweeps** | **Google Colab GPU** (`notebooks/colab_gpu_training_and_tuning.ipynb`) | **NVIDIA T4 / L4 / A100** (`device="cuda"`) | 5×–15× speedup across multi-horizon & multi-FM sweeps |
| **PyTorch `TransformerFusionLite` (Sequence DL)** | **Google Colab GPU** | **NVIDIA T4 / L4 / A100** (FP16/BF16 AMP) | 20×–60× faster than laptop CPU |
| **PyTorch `LSTMAutoencoder` (Unsupervised DL)** | **Google Colab GPU** | **NVIDIA T4 / L4 / A100** | Fast sequence reconstruction training on normal-only SCADA |
| **MLflow UI, FastAPI Serving, WebSockets, Drift Monitor, Prometheus & Grafana** | **Local Machine (Docker Compose or `.venv`)** | Local CPU | Low-latency (<10 ms) inference, zero ongoing cloud GPU cost |

### Hybrid Sync Flow (Colab GPU ↔ Local MLOps Stack)
1. Code lives in GitHub (`gajulanagaraju/pump-pdm-mlops`) with CI tests (`.github/workflows/ci.yml`).
2. Colab Cell 1 clones the repo (using `GH_TOKEN` stored safely in Colab Secrets), verifies CUDA, and installs `requirements-gpu.txt` (with pinned `scikit-learn>=1.10.0,<1.11.0` for binary compatibility).
3. **Sync Option A (Offline Bundle)**: Colab Cell 11 zips `artifacts/` into `colab_mlops_bundle.zip`; running `.\scripts\sync_colab_bundle.ps1 -BundleZip ...` extracts models/reports locally and hot-reloads FastAPI via `POST /v1/models/reload`.
4. **Sync Option B (Live Remote MLflow)**: Expose local port `5000` via `cloudflared tunnel --url http://localhost:5000` and set `REMOTE_MLFLOW_URI` in Colab Cell 2 so every GPU trial logs live to your laptop's MLflow UI.

---

## 4. Connecting This Platform to Real Programmed SCADA & CMMS Data

When real operational exports arrive from Programmed's facilities, **zero core ML or serving code needs to be rewritten**. Follow this exact 5-step onboarding checklist:

1. **Map Historian Tags to Canonical Schema (`configs/fm_catalog.yaml` & `src/data/schemas.py`)**:
   - Export 6+ months of 1-minute (or resampled 1-minute) SCADA historian readings per pump into Parquet/CSV with `timestamp`, `asset_id`, `run_status`, and whichever sensor tags exist (e.g., `flow`, `discharge_pressure`, `motor_current`).
   - Select `--sensor-profile site_flow_only` (or add a custom site profile in `src/config.py`).
2. **Reconstruct Event Labels from CMMS Work Orders & SCADA Alarm Logs (`src/data/label.py`)**:
   - Real site work orders often omit exact failure modes (~50/day). Define ground-truth failure events from **Red Critical SCADA Alarms** + **Unplanned Stops (`run_status: 1 → 0`)** cross-checked against CMMS emergency call-out timestamps.
   - Mark technician-intervened stops as `gt_outcome = "prevented"` so the pipeline automatically sets `exclude = 1` and avoids noisy labels.
3. **Run Correlation & Feasibility Audit First (`src/analysis/correlation.py`)**:
   - Verify signal quality, sampling gaps, frozen sensors, and precursor lead times on real data before tuning complex models.
4. **Train Supervised + Unsupervised Side-by-Side**:
   - If real labelled failures $\ge 15$: run `tune_and_train.py` with pump-level rotation + Platt calibration + `persistence_k = 2`.
   - If real labelled failures are sparse ($< 10$): deploy the **Unsupervised `IsolationForest` + GPU `LSTMAutoencoder`** trained strictly on confirmed normal weeks, and use **Operator Alert Acknowledgements (`/v1/alerts/ack`)** to build a human-verified labelled dataset incrementally!
5. **Deploy in Shadow Mode → Live SCADA Streaming**:
   - Feed live historian ticks into `POST /v1/ingest/tick` (after seeding each pump with `POST /v1/ingest/history`) in **Shadow Mode** for 2–4 weeks, monitor weekly false alarms and PSI sensor drift in Grafana, and only wire alerts to maintenance SMS/CMMS work-order creation once false alarms stay $\le 0.1$/pump-week.

---

## 5. Quick Reference — Key Commands & Interview Talking Points

- **Start Local MLOps Stack (No Docker)**: `.\scripts\start_local_no_docker.ps1`
- **Start Full Docker MLOps Stack**: `docker compose -f docker/docker-compose.yml up --build -d`
- **Run Automated Test Suite (Leakage, Parity, Drift, API)**: `.\.venv\Scripts\python.exe -m pytest -v`
- **Sync Colab GPU Bundle**: `.\scripts\sync_colab_bundle.ps1 -BundleZip "$HOME\Downloads\colab_mlops_bundle.zip"`
- **Key Architectural Differentiators to Highlight in Final Presentation (9 March 2027)**:
  1. Strict pump-level rotation + untouched `P-01` holdout (zero temporal or cross-window leakage).
  2. Unified offline/online rolling-window feature engine verified by automated feature-parity unit tests.
  3. Post-hoc probability calibration solving imbalanced threshold drift across unseen pumps.
  4. Correlation & Granger causality proving exactly which failure modes work on flow-only pumps (`FM-01`, `FM-06`) vs. where vibration retrofits are required (`FM-03`).
  5. Closed-loop MLOps: live PSI drift detection + sensor attribution + maintenance playbooks + Google GPU burst training.
