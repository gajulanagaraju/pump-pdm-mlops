"""End-to-end automated test suite for the Pump PdM MLOps Platform.

Covers:
  1. Synthetic generation & Pandera-style data quality contracts
  2. Strict zero-leakage feature extraction & offline/online feature parity
  3. Correlation establishment (VIF, lagged CCF, Granger causality, profile readiness)
  4. Pump-rotation training, probability calibration, event evaluation & holdout scoring
  5. PyTorch GPU/CPU TransformerFusionLite & Unsupervised LSTMAutoencoder smoke test
  6. Drift detection (clean baseline vs. injected calibration drift)
  7. Sensor attribution (SHAP / fallback), Alert State Machine & FastAPI endpoints
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.analysis.correlation import run_correlation_analysis
from src.data.features import (
    compute_baseline_stats,
    compute_window_features_from_buffer,
    get_feature_cols,
    make_sequences_for_dl,
    make_windows,
)
from src.data.label import add_label
from src.data.schemas import load_dataset, validate_and_flag_quality
from src.data.synthetic_generator import generate_dataset
from src.monitoring.drift_monitor import evaluate_drift, inject_synthetic_drift, run_drift_check
from src.serving.explain import compute_sensor_attribution
from src.serving.state_machine import AlertStateManager
from src.training.models import HAS_TORCH
from src.training.tune_and_train import run_training_pipeline


@pytest.fixture(scope="module")
def sample_dataset():
    """Generate a compact 4-pump x 8-day dataset for fast deterministic CI tests."""
    ds_name = "FM-01_cavitation"
    generate_dataset(
        failure_mode=ds_name,
        n_pumps=4,
        days=8,
        events_per_pump=2,
        seed=123,
    )
    return ds_name


def test_data_quality_and_zero_leakage(sample_dataset):
    df = load_dataset(sample_dataset)
    flagged, report = validate_and_flag_quality(df)
    assert report.passed is True
    assert report.n_pumps == 4
    assert "flow" in report.sensor_cols

    W = add_label(make_windows(flagged, sensor_cols=report.sensor_cols), horizon=60)
    feats = get_feature_cols(W)
    assert len(feats) >= 50
    for f in feats:
        assert not f.startswith(config.LABEL_PREFIX)
        assert f not in config.TARGET_COLS

    # Verify leakage guard raises if a target column contains "__"
    bad_W = W.copy()
    bad_W["gt_leaked__mean"] = 1.0
    with pytest.raises(ValueError, match="leaked"):
        get_feature_cols(bad_W)


def test_offline_online_feature_parity(sample_dataset):
    """Ensure streaming buffer feature calculation matches batch make_windows."""
    df = load_dataset(sample_dataset)
    p1 = df[df[config.ASSET_COL] == "P-01"].sort_values(config.TIMESTAMP_COL).reset_index(drop=True)
    sensors = config.SENSOR_PROFILES["core_6"]

    sub_df = p1.iloc[:1500].copy()
    W = make_windows(sub_df, sensor_cols=sensors, include_physics=False)
    last_batch = W.iloc[-1]

    base_stats = compute_baseline_stats(sub_df, sensors, config.BASELINE_HOURS)
    online_feats = compute_window_features_from_buffer(
        sub_df, sensor_cols=sensors, baseline_stats=base_stats, include_physics=False
    )

    for s in sensors:
        assert np.isclose(last_batch[f"{s}__mean"], online_feats[f"{s}__mean"], atol=1e-4)
        assert np.isclose(last_batch[f"{s}__base_z"], online_feats[f"{s}__base_z"], atol=1e-4)


def test_correlation_establishment(sample_dataset):
    rep = run_correlation_analysis(sample_dataset, save_artifacts=True)
    assert "lagged_ccf" in rep
    assert "granger_causality" in rep
    assert "sensor_profile_readiness" in rep
    assert abs(rep["lagged_ccf"]["vibration"]["best_corr"]) > 0.15


def test_training_calibration_attribution_and_drift(sample_dataset):
    import joblib

    manifest = run_training_pipeline(
        dataset=sample_dataset,
        horizon=60,
        holdout=["P-01"],
        sensor_profile="full",
        n_trials=3,
        calibration_method="sigmoid",
        persistence_k=2,
        include_dl=False,
        include_unsupervised=True,
    )
    assert manifest["model_name"] in ("LogReg", "RF", "XGB")
    assert 0.0 < manifest["threshold"] < 1.0
    assert manifest["cv_event_summary"]["failures_total"] > 0

    # Verify Champion bundle + Sensor Attribution + FM playbook mapping
    bundle = joblib.load(config.MODELS_DIR / "active_champion.joblib")
    df = load_dataset(sample_dataset)
    p1 = df[df[config.ASSET_COL] == "P-01"].sort_values(config.TIMESTAMP_COL).reset_index(drop=True)
    feats = compute_window_features_from_buffer(p1.iloc[:1500], sensor_cols=bundle["sensor_cols"])
    explanation = compute_sensor_attribution(bundle, feats, top_k=5)
    assert len(explanation["top_sensors"]) == 5
    assert explanation["likely_failure_mode"]["code"].startswith("FM-")
    assert len(explanation["likely_failure_mode"]["inspection_playbook"]) > 20

    # Verify clean vs injected drift
    ref = df[df[config.ASSET_COL] != "P-01"]
    cur_clean = p1.head(2000)
    cur_drift = inject_synthetic_drift(cur_clean, shift_pct=0.25)

    r_clean = evaluate_drift(ref, cur_clean, config.SENSOR_PROFILES["core_6"])
    r_drift = evaluate_drift(ref, cur_drift, config.SENSOR_PROFILES["core_6"])
    assert r_drift["max_psi"] > r_clean["max_psi"]
    assert r_drift["drift_detected"] is True

    drift_rep = run_drift_check(sample_dataset, pump_id="P-01", inject_drift=True, shift_pct=0.20)
    assert drift_rep["drift_detected"] is True


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_pytorch_transformer_and_lstm_autoencoder_smoke(sample_dataset):
    from src.training.models import LSTMAutoencoderDetector, TransformerFusionLiteClassifier

    df = load_dataset(sample_dataset)
    p1 = df[df[config.ASSET_COL] == "P-01"].iloc[:3000].copy()
    sensors = config.SENSOR_PROFILES["site_flow_only"]
    W = add_label(make_windows(p1, sensor_cols=sensors, step=30), horizon=60)
    seqs = make_sequences_for_dl(p1, W, sensors, seq_len=30)
    y = W["detection"].to_numpy(np.int32)
    if y.sum() == 0:
        y[-5:] = 1

    clf = TransformerFusionLiteClassifier(d_model=16, nhead=2, num_layers=1, epochs=2, batch_size=32, use_gpu=False)
    clf.fit(seqs, y)
    probs = clf.predict_proba(seqs[:10])
    assert probs.shape == (10, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    ae = LSTMAutoencoderDetector(hidden_dim=16, epochs=2, batch_size=32, use_gpu=False)
    ae.fit(seqs[y == 0][:40])
    a_probs = ae.predict_proba(seqs[:10])
    assert a_probs.shape == (10, 2)


def test_alert_state_machine_persistence():
    sm = AlertStateManager(persistence_k=2)
    s1 = sm.update("P-99", risk=0.80, threshold=0.50)
    assert s1.state == "WARNING"
    s2 = sm.update("P-99", risk=0.82, threshold=0.50)
    assert s2.state == "ALERT"
    sm.acknowledge("P-99", operator="tech1")
    assert sm.get("P-99").acknowledged is True
    s3 = sm.update("P-99", risk=0.10, threshold=0.50)
    assert s3.state == "NORMAL"


def test_fastapi_endpoints_if_compatible(sample_dataset):
    """Verify FastAPI endpoints end-to-end when host FastAPI/Starlette versions match."""
    try:
        from fastapi.testclient import TestClient
        from src.serving.api import app, runtime
    except TypeError:
        pytest.skip("Host global FastAPI/Starlette mismatch; use venv with requirements.txt (fastapi>=0.115.0)")

    runtime.load_active_model()
    runtime.load_latest_drift()
    client = TestClient(app)

    assert client.get("/health").json()["model_loaded"] is True
    assert client.get("/v1/models").status_code == 200
    assert client.get("/").status_code == 200

    df = load_dataset(sample_dataset)
    row = df[df[config.ASSET_COL] == "P-01"].iloc[100]
    tick_payload = {
        "timestamp": pd.Timestamp(row[config.TIMESTAMP_COL]).isoformat(),
        "asset_id": "P-01",
        "motor_current": float(row["motor_current"]),
        "suction_pressure": float(row["suction_pressure"]),
        "discharge_pressure": float(row["discharge_pressure"]),
        "flow": float(row["flow"]),
        "vibration": float(row["vibration"]),
        "ambient_temp": float(row["ambient_temp"]),
        "bearing_temp": float(row["bearing_temp"]),
        "seal_temp": float(row["seal_temp"]),
        "vibration_axial": float(row["vibration_axial"]),
        "run_status": 1,
    }
    resp = client.post("/v1/ingest/tick", json=tick_payload)
    assert resp.status_code == 200
    assert "pdm_predictions_total" in client.get("/metrics").text

    # Verify UI-triggered clean & injected drift endpoints
    clean_dr = client.post("/v1/drift/run", json={"pump_id": "P-01", "inject_drift": False})
    assert clean_dr.status_code == 200
    inj_dr = client.post("/v1/drift/run", json={"pump_id": "P-01", "inject_drift": True, "shift_pct": 0.18})
    assert inj_dr.status_code == 200
    assert inj_dr.json()["drift_detected"] is True
    assert inj_dr.json()["max_psi"] > clean_dr.json()["max_psi"]

    # Verify UI-triggered replay start & stop endpoints
    rep_start = client.post("/v1/replay/start", json={"pump_id": "P-01", "speed": 600.0, "max_ticks": 5})
    assert rep_start.status_code == 200 and rep_start.json()["started"] is True
    rep_stop = client.post("/v1/replay/stop")
    assert rep_stop.status_code == 200 and rep_stop.json()["stopped"] is True
