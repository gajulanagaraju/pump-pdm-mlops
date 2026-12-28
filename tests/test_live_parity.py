"""Live scoring must agree with offline evaluation, and tests must not touch real data."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.features import get_feature_cols, make_windows
from src.data.schemas import validate_and_flag_quality
from src.data.synthetic_generator import generate_dataset
from src.serving.replay import plan_replay
from src.serving.state_machine import AlertStateManager
from src.training.evaluate_events import apply_persistence


def test_tests_do_not_write_into_the_project():
    for path in (config.DATA_DIR, config.ARTIFACTS_DIR):
        assert config.PROJECT_ROOT not in path.resolve().parents


class _VibrationZModel:
    """Risk depends only on a baseline-relative feature, so any baseline mismatch shows."""

    def __init__(self, idx: int):
        self.idx = idx

    def predict_proba(self, X):
        r = np.clip(np.abs(X[:, self.idx]) / 50.0, 0, 1)
        return np.column_stack([1 - r, r])


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    api = pytest.importorskip("src.serving.api")
    data, events = generate_dataset(
        "FM-01_cavitation", n_pumps=1, days=5, events_per_pump=1, seed=5, output_dir=tmp_path_factory.mktemp("live")
    )
    df = pd.read_parquet(data)
    flagged, report = validate_and_flag_quality(df)
    W = make_windows(flagged, sensor_cols=report.sensor_cols)
    feats = [f for f in get_feature_cols(W) if not f.startswith("ops__")]
    bundle = {
        "feature_cols": feats,
        "sensor_cols": report.sensor_cols,
        "model": _VibrationZModel(feats.index("vibration__base_z")),
        "threshold": 0.2,
        "persistence_k": 2,
        "dataset": "FM-01_cavitation",
    }
    runtime = api.ServingRuntime()
    runtime.bundle = bundle
    return runtime, df, W, pd.read_csv(events, parse_dates=["fault_start", "event_end"])


def _tick(row) -> dict:
    out = {s: (float(row[s]) if pd.notna(row[s]) else None) for s in config.ALL_SENSOR_COLS}
    return {**out, "timestamp": row["timestamp"].isoformat(), "asset_id": row["asset_id"], "run_status": int(row["run_status"])}


def _feed(runtime, rows) -> list[dict]:
    async def go():
        return [await runtime.process_tick_dict(_tick(r)) for _, r in rows.iterrows()]

    return asyncio.run(go())


def test_live_risk_matches_offline_through_a_fault(live):
    runtime, df, W, events = live
    end = int(df["timestamp"].searchsorted(events["event_end"].iloc[0])) // 10 * 10
    start = end - 200
    runtime.seed_history("P-01", [_tick(r) for _, r in df.iloc[:start].iterrows()])
    res = _feed(runtime, df.iloc[start:end])

    offline = W.set_index("window_end")
    model, feats = runtime.bundle["model"], runtime.bundle["feature_cols"]
    checked = 0
    for r in res:
        ts = pd.Timestamp(r["timestamp"])
        if ts in offline.index:
            want = model.predict_proba(offline.loc[[ts], feats].to_numpy(np.float32))[0, 1]
            assert r["risk_score"] == pytest.approx(want, abs=2e-4)
            checked += 1
    assert checked == 20
    assert res[-1]["baseline_source"] == "history"
    assert max(r["risk_score"] for r in res) > 0.5  # the fault was really visible


def test_warmup_missing_sensors_and_stopped_pump_are_not_scored(live):
    runtime, df, _, _ = live
    runtime.seed_history("P-77", [])
    rows = df.iloc[:60].assign(asset_id="P-77", suction_pressure=np.nan)
    res = _feed(runtime, rows)
    assert [r["status"] for r in res] == ["warming_up"] * 59 + ["scored"]
    assert res[-1]["baseline_source"] == "provisional"

    stopped = _feed(runtime, df.iloc[60:120].assign(asset_id="P-77", run_status=0))
    assert stopped[-1]["status"] == "pump_stopped"


def test_stored_model_baseline_is_used_without_history(live):
    runtime, df, _, _ = live
    runtime.bundle["baseline_stats"] = {"P-88": {"vibration": (1.0, 0.5)}}
    runtime.seed_history("P-88", [])
    assert runtime.resolve_baseline("P-88") == ({"vibration": (1.0, 0.5)}, "model")


def test_live_persistence_matches_offline():
    risks = [0.1, 0.9, 0.45, 0.9, 0.9, 0.9, 0.1, 0.9]  # one value per 10-minute step
    t0 = pd.Timestamp("2025-01-01")
    preds = pd.DataFrame({"asset_id": "P", "alarm": [r >= 0.5 for r in risks]})
    for k in (1, 2, 3):
        want = apply_persistence(preds, k)["op_alarm"].tolist()
        sm, got = AlertStateManager(persistence_k=k), []
        for i, r in enumerate(risks):
            for minute in range(config.STEP):
                st = sm.update("P", r, 0.5, timestamp=t0 + pd.Timedelta(minutes=i * config.STEP + minute))
            got.append(st.state == "ALERT")
        assert got == want, k


def test_replay_shows_the_failure_even_for_long_faults():
    ts = pd.date_range("2025-01-01", periods=3000, freq="1min")
    df = pd.DataFrame({"timestamp": ts})
    ev = pd.DataFrame(
        {"asset_id": ["P"], "gt_outcome": ["failed"], "fault_start": [ts[2000]], "event_end": [ts[2400]]}
    )
    start, shows = plan_replay(df, ev, "P", max_ticks=180)
    assert shows and start <= 2340 and start + 180 > 2400
    assert plan_replay(df, ev.assign(gt_outcome="prevented"), "P", 180) == (1800, False)
