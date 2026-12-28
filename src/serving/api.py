"""Production FastAPI Inference, Explainability, WebSocket & Prometheus Metrics Server.

Endpoints:
  GET  /                    -> Live Operations & MLOps Dashboard UI
  GET  /health              -> Liveness & active model status
  GET  /v1/models           -> Champion model metadata, CV & holdout performance
  POST /v1/predict          -> Batch JSON/CSV prediction with quality validation & attribution
  POST /v1/ingest/tick      -> Real-time 1-min sensor tick ingestion (updates rolling buffer & WS)
  POST /v1/alerts/ack       -> Operator alert acknowledgement
  GET  /v1/drift            -> Latest Drift Monitor status
  GET  /metrics             -> Prometheus metrics endpoint
  WS   /ws/stream           -> Live WebSocket telemetry + risk + alert state + SHAP stream
"""

from __future__ import annotations

import asyncio
import io
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from src import config
from src.data.features import compute_window_features_from_buffer, make_windows
from src.data.schemas import load_dataset, load_events, validate_and_flag_quality
from src.monitoring.drift_monitor import inject_synthetic_drift, run_drift_check
from src.serving.explain import compute_sensor_attribution
from src.serving.state_machine import AlertStateManager

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------
PREDICTIONS_TOTAL = Counter("pdm_predictions_total", "Total inference windows scored", ["asset_id", "state"])
INFERENCE_LATENCY = Histogram("pdm_inference_latency_seconds", "Inference latency in seconds")
PUMP_RISK_GAUGE = Gauge("pdm_pump_risk_score", "Latest calibrated failure risk score", ["asset_id"])
PUMP_UNSUP_GAUGE = Gauge("pdm_pump_anomaly_score", "Latest unsupervised anomaly score", ["asset_id"])
ACTIVE_ALERTS_GAUGE = Gauge("pdm_active_alerts", "Number of pumps currently in ALERT state")
SENSOR_DRIFT_PSI = Gauge("pdm_sensor_drift_psi", "Latest Population Stability Index per sensor", ["sensor"])
DATASET_DRIFT_FLAG = Gauge("pdm_dataset_drift_detected", "1 if active dataset drift exceeds threshold, else 0")


# ---------------------------------------------------------------------------
# Pydantic Request/Response Schemas
# ---------------------------------------------------------------------------
class SensorTick(BaseModel):
    timestamp: str
    asset_id: str = Field(default="P-01")
    motor_current: float | None = None
    suction_pressure: float | None = None
    discharge_pressure: float | None = None
    flow: float | None = None
    vibration: float | None = None
    ambient_temp: float | None = None
    bearing_temp: float | None = None
    seal_temp: float | None = None
    vibration_axial: float | None = None
    run_status: int = 1


class AckRequest(BaseModel):
    asset_id: str
    operator: str = "maintenance_engineer"


class DriftRunRequest(BaseModel):
    dataset: str | None = None
    pump_id: str = "P-01"
    inject_drift: bool = False
    shift_pct: float = 0.18


class ReplayRequest(BaseModel):
    dataset: str | None = None
    pump_id: str = "P-01"
    speed: float = 120.0
    max_ticks: int = 180
    inject_drift: bool = False
    shift_pct: float = 0.18


# ---------------------------------------------------------------------------
# Runtime State Container
# ---------------------------------------------------------------------------
class ServingRuntime:
    def __init__(self):
        self.bundle: dict[str, Any] | None = None
        self.state_manager = AlertStateManager(persistence_k=config.PERSISTENCE_K)
        self.buffers: dict[str, deque[dict]] = {}
        self.ws_clients: set[WebSocket] = set()
        self.replay_task: asyncio.Task | None = None
        self.replay_active: bool = False
        self.latest_drift: dict[str, Any] = {"status": "not_evaluated_yet", "drift_detected": False, "sensors": {}}
        self.load_active_model()
        self.load_latest_drift()

    def load_active_model(self) -> bool:
        path = config.MODELS_DIR / "active_champion.joblib"
        if not path.exists():
            # Fallback to any champion model in MODELS_DIR
            candidates = sorted(config.MODELS_DIR.glob("*_champion.joblib"))
            if not candidates:
                self.bundle = None
                return False
            path = candidates[-1]

        try:
            self.bundle = joblib.load(path)
        except Exception as exc:
            print(
                f"[api] WARNING: Could not load {path.name} (likely scikit-learn version mismatch "
                f"between training env and serving env): {exc}. Retrain in the active venv."
            )
            self.bundle = None
            return False

        self.state_manager = AlertStateManager(persistence_k=int(self.bundle.get("persistence_k", 2)))
        return True

    def load_latest_drift(self) -> None:
        drift_files = sorted(config.DRIFT_DIR.glob("*_drift_report.json"))
        if drift_files:
            try:
                data = json.loads(drift_files[-1].read_text(encoding="utf-8"))
                self.update_drift_state(data)
            except Exception:
                pass

    def update_drift_state(self, drift_report: dict[str, Any]) -> None:
        self.latest_drift = drift_report
        DATASET_DRIFT_FLAG.set(1.0 if drift_report.get("drift_detected") else 0.0)
        for sensor, info in drift_report.get("sensors", {}).items():
            SENSOR_DRIFT_PSI.labels(sensor=sensor).set(float(info.get("psi", 0.0)))

    def score_feature_dict(self, asset_id: str, feat_dict: dict[str, float]) -> dict[str, Any]:
        if self.bundle is None:
            raise HTTPException(status_code=503, detail="No trained champion model found. Run tune_and_train first.")

        t0 = time.perf_counter()
        feature_cols = self.bundle["feature_cols"]
        x = np.array([[float(feat_dict.get(c, 0.0)) for c in feature_cols]], dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0)

        risk = float(self.bundle["model"].predict_proba(x)[0, 1])
        threshold = float(self.bundle["threshold"])

        unsup_score = 0.0
        if self.bundle.get("unsupervised_model") is not None:
            unsup_score = float(self.bundle["unsupervised_model"].predict_proba(x)[0, 1])

        alert_state = self.state_manager.update(asset_id, risk, threshold)
        explanation = compute_sensor_attribution(self.bundle, feat_dict, top_k=5)

        elapsed = time.perf_counter() - t0
        INFERENCE_LATENCY.observe(elapsed)
        PREDICTIONS_TOTAL.labels(asset_id=asset_id, state=alert_state.state).inc()
        PUMP_RISK_GAUGE.labels(asset_id=asset_id).set(risk)
        PUMP_UNSUP_GAUGE.labels(asset_id=asset_id).set(unsup_score)
        active_cnt = sum(1 for st in self.state_manager.all_states().values() if st["state"] == "ALERT")
        ACTIVE_ALERTS_GAUGE.set(active_cnt)

        return {
            "asset_id": asset_id,
            "risk_score": round(risk, 4),
            "unsupervised_anomaly_score": round(unsup_score, 4),
            "threshold": round(threshold, 4),
            "alert_state": alert_state.to_dict(),
            "explanation": explanation,
            "latency_ms": round(elapsed * 1000.0, 2),
        }

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    async def process_tick_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        if self.bundle is None and not self.load_active_model():
            raise HTTPException(status_code=503, detail="No champion model loaded.")

        asset_id = str(row.get("asset_id", "P-01"))
        if asset_id not in self.buffers:
            self.buffers[asset_id] = deque(maxlen=config.LONG_WINDOW + 60)

        self.buffers[asset_id].append(row)
        buf_df = pd.DataFrame(list(self.buffers[asset_id]))
        buf_df[config.TIMESTAMP_COL] = pd.to_datetime(buf_df[config.TIMESTAMP_COL])

        sensor_cols = self.bundle["sensor_cols"]
        feats = compute_window_features_from_buffer(
            buf_df,
            sensor_cols=sensor_cols,
            window=int(self.bundle.get("window", config.WINDOW)),
            recent=int(self.bundle.get("recent", config.RECENT)),
            long_window=int(self.bundle.get("long_window", config.LONG_WINDOW)),
        )
        result = self.score_feature_dict(asset_id, feats)
        result["timestamp"] = row.get("timestamp", "")
        result["buffer_size"] = len(self.buffers[asset_id])
        result["sensors"] = {s: row.get(s) for s in sensor_cols}
        await self.broadcast(result)
        return result

    async def stop_replay(self) -> None:
        if self.replay_task is not None and not self.replay_task.done():
            self.replay_task.cancel()
            try:
                await self.replay_task
            except asyncio.CancelledError:
                pass
        self.replay_task = None
        self.replay_active = False
        await self.broadcast({"type": "replay_status", "running": False, "progress": 0, "total": 0})


runtime = ServingRuntime()
app = FastAPI(
    title="Pump Predictive Maintenance MLOps API",
    version="2.0.0",
    description="Production PdM Inference, SHAP Sensor Attribution, Alert State Machine & Drift Telemetry.",
)


@app.get("/", response_class=HTMLResponse)
async def dashboard_ui():
    ui_path = config.PROJECT_ROOT / "frontend" / "index.html"
    if ui_path.exists():
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Pump PdM MLOps API</h1><p>Visit <a href='/docs'>/docs</a></p>")


@app.get("/health")
async def health():
    if runtime.bundle is None:
        runtime.load_active_model()
    return {
        "status": "ok" if runtime.bundle is not None else "no_model_loaded",
        "model_loaded": runtime.bundle is not None,
        "run_id": runtime.bundle.get("run_id") if runtime.bundle else None,
        "model_name": runtime.bundle.get("model_name") if runtime.bundle else None,
    }


@app.get("/v1/models")
async def model_info():
    if runtime.bundle is None and not runtime.load_active_model():
        raise HTTPException(status_code=404, detail="No trained model registered yet.")
    b = runtime.bundle
    return {
        "run_id": b["run_id"],
        "dataset": b["dataset"],
        "model_name": b["model_name"],
        "sensor_profile": b["sensor_profile"],
        "sensor_cols": b["sensor_cols"],
        "n_features": len(b["feature_cols"]),
        "threshold": b["threshold"],
        "persistence_k": b["persistence_k"],
        "horizon_min": b["horizon"],
        "calibration_method": b["calibration_method"],
        "cv_window_metrics": b.get("cv_window_metrics", {}),
        "cv_event_summary": b.get("cv_event_summary", {}),
        "holdout_event_summary": b.get("holdout_event_summary", {}),
        "unsupervised_summary": b.get("unsupervised_summary", {}),
    }


@app.post("/v1/models/reload")
async def reload_model():
    ok = runtime.load_active_model()
    runtime.load_latest_drift()
    return {"reloaded": ok, "run_id": runtime.bundle.get("run_id") if runtime.bundle else None}


@app.post("/v1/ingest/tick")
async def ingest_tick(tick: SensorTick):
    """Ingest a single 1-minute SCADA sensor reading, update stateful window, and score."""
    return await runtime.process_tick_dict(tick.model_dump())


@app.post("/v1/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    """Batch CSV inference with schema validation, quality report, and top-risk explanations."""
    if runtime.bundle is None and not runtime.load_active_model():
        raise HTTPException(status_code=503, detail="No champion model loaded.")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    sensor_cols = runtime.bundle["sensor_cols"]
    df, quality = validate_and_flag_quality(df, sensor_cols=sensor_cols)
    if not quality.passed:
        raise HTTPException(status_code=422, detail={"message": "Data quality validation failed", "report": quality.to_dict()})

    windows = make_windows(df, sensor_cols=sensor_cols)
    if len(windows) == 0:
        raise HTTPException(status_code=422, detail="Not enough rows to construct a single 60-minute window.")

    feature_cols = runtime.bundle["feature_cols"]
    for col in feature_cols:
        if col not in windows.columns:
            windows[col] = 0.0

    X = np.nan_to_num(windows[feature_cols].to_numpy(np.float32), nan=0.0)
    risks = runtime.bundle["model"].predict_proba(X)[:, 1]
    thr = float(runtime.bundle["threshold"])
    alarms = risks >= thr

    peak_idx = int(np.argmax(risks))
    peak_feat = {c: float(windows.iloc[peak_idx][c]) for c in feature_cols}
    peak_explanation = compute_sensor_attribution(runtime.bundle, peak_feat, top_k=5)

    return {
        "n_windows": len(windows),
        "alarm_windows": int(alarms.sum()),
        "alarm_rate_pct": round(100.0 * float(alarms.mean()), 2),
        "max_risk": round(float(np.max(risks)), 4),
        "threshold": round(thr, 4),
        "peak_window_end": str(windows.iloc[peak_idx]["window_end"]),
        "peak_explanation": peak_explanation,
        "data_quality": quality.to_dict(),
    }


@app.post("/v1/alerts/ack")
async def acknowledge_alert(req: AckRequest):
    st = runtime.state_manager.acknowledge(req.asset_id, operator=req.operator)
    await runtime.broadcast({"type": "ack", "alert_state": st.to_dict()})
    return st.to_dict()


@app.get("/v1/states")
async def get_states():
    return runtime.state_manager.all_states()


@app.get("/v1/drift")
async def get_drift():
    runtime.load_latest_drift()
    return runtime.latest_drift


@app.post("/v1/drift/update")
async def post_drift(report: dict[str, Any]):
    runtime.update_drift_state(report)
    await runtime.broadcast({"type": "drift", "drift": report})
    return {"updated": True, "drift_detected": report.get("drift_detected", False)}


@app.post("/v1/drift/run")
async def trigger_drift_check(req: DriftRunRequest):
    """Run clean or injected drift evaluation directly from the UI and broadcast live."""
    dataset = req.dataset or (runtime.bundle.get("dataset") if runtime.bundle else config.DEFAULT_DATASET)
    sensor_profile = runtime.bundle.get("sensor_profile", "full") if runtime.bundle else "full"
    try:
        report = await asyncio.to_thread(
            run_drift_check,
            dataset=dataset,
            sensor_profile=sensor_profile,
            pump_id=req.pump_id,
            inject_drift=req.inject_drift,
            shift_pct=req.shift_pct,
            api_url=None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    runtime.update_drift_state(report)
    await runtime.broadcast({"type": "drift", "drift": report})
    return report


@app.post("/v1/replay/start")
async def start_replay(req: ReplayRequest):
    """Start in-process background replay of holdout pump telemetry into the live UI."""
    if runtime.bundle is None and not runtime.load_active_model():
        raise HTTPException(status_code=503, detail="No champion model loaded.")

    dataset = req.dataset or runtime.bundle.get("dataset", config.DEFAULT_DATASET)
    try:
        df = await asyncio.to_thread(load_dataset, dataset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    p_df = df[df[config.ASSET_COL].astype(str) == req.pump_id].sort_values(config.TIMESTAMP_COL).reset_index(drop=True)
    if len(p_df) == 0:
        raise HTTPException(status_code=404, detail=f"Pump '{req.pump_id}' not found in dataset '{dataset}'.")

    # Start ~90 minutes before first failure event so stakeholders see NORMAL -> ALERT cleanly
    events = await asyncio.to_thread(load_events, dataset)
    start_pos = 0
    if events is not None and len(events):
        p_ev = events[(events[config.ASSET_COL].astype(str) == req.pump_id) & (events["gt_outcome"] == "failed")]
        if len(p_ev):
            first_start = pd.to_datetime(p_ev.iloc[0]["fault_start"])
            match = p_df[p_df[config.TIMESTAMP_COL] >= first_start - pd.Timedelta(minutes=90)]
            if len(match):
                start_pos = int(match.index[0])

    replay_df = p_df.iloc[start_pos : start_pos + req.max_ticks].copy()
    if req.inject_drift:
        replay_df = inject_synthetic_drift(replay_df, shift_pct=req.shift_pct)

    await runtime.stop_replay()
    # Reset buffer for clean replay start
    runtime.buffers[req.pump_id] = deque(maxlen=config.LONG_WINDOW + 60)

    delay_sec = max(0.08, 60.0 / max(req.speed, 1.0))
    total_ticks = len(replay_df)

    async def _replay_worker():
        runtime.replay_active = True
        await runtime.broadcast(
            {"type": "replay_status", "running": True, "progress": 0, "total": total_ticks, "pump_id": req.pump_id}
        )
        try:
            for idx, (_, row) in enumerate(replay_df.iterrows(), start=1):
                payload = {
                    "timestamp": pd.Timestamp(row[config.TIMESTAMP_COL]).isoformat(),
                    "asset_id": str(row[config.ASSET_COL]),
                    "run_status": int(row.get(config.RUN_STATUS_COL, 1)),
                }
                for s in config.ALL_SENSOR_COLS:
                    if s in row and pd.notna(row[s]):
                        payload[s] = float(row[s])
                await runtime.process_tick_dict(payload)
                if idx % 5 == 0 or idx == total_ticks:
                    await runtime.broadcast(
                        {
                            "type": "replay_status",
                            "running": True,
                            "progress": idx,
                            "total": total_ticks,
                            "pump_id": req.pump_id,
                        }
                    )
                await asyncio.sleep(delay_sec)
        except asyncio.CancelledError:
            raise
        finally:
            runtime.replay_active = False
            await runtime.broadcast(
                {"type": "replay_status", "running": False, "progress": total_ticks, "total": total_ticks}
            )

    runtime.replay_task = asyncio.create_task(_replay_worker())
    return {"started": True, "dataset": dataset, "pump_id": req.pump_id, "total_ticks": total_ticks}


@app.post("/v1/replay/stop")
async def stop_replay():
    await runtime.stop_replay()
    return {"stopped": True}


@app.get("/v1/replay/status")
async def replay_status():
    return {"running": runtime.replay_active}


@app.get("/metrics")
async def prometheus_metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    runtime.ws_clients.add(websocket)
    try:
        await websocket.send_json(
            {
                "type": "init",
                "states": runtime.state_manager.all_states(),
                "drift": runtime.latest_drift,
                "replay_running": runtime.replay_active,
            }
        )
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "heartbeat"})
    except WebSocketDisconnect:
        runtime.ws_clients.discard(websocket)
