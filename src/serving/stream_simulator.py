"""Real-time SCADA Telemetry Replay Simulator for Holdout Pump `P-01`.

Streams 1-minute pump readings around a real failure event into FastAPI `/v1/ingest/tick`
so stakeholders can watch the live dashboard transition NORMAL -> WATCH -> WARNING ->
ALERT with sensor attributions. The pump's earlier readings are sent first to
`/v1/ingest/history`, so its healthy baseline matches training.

CLI:
    python -m src.serving.stream_simulator --dataset FM-01_cavitation --pump P-01 --speed 120
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
import requests

from src import config
from src.data.schemas import load_dataset, load_events
from src.serving.replay import plan_replay


def _tick_payload(row: pd.Series) -> dict:
    payload = {
        "timestamp": pd.Timestamp(row[config.TIMESTAMP_COL]).isoformat(),
        "asset_id": str(row[config.ASSET_COL]),
        "run_status": int(row.get(config.RUN_STATUS_COL, 1)),
    }
    for s in config.ALL_SENSOR_COLS:
        if s in row and pd.notna(row[s]):
            payload[s] = float(row[s])
    return payload


def stream_pump_telemetry(
    dataset: str = config.DEFAULT_DATASET,
    pump_id: str = "P-01",
    api_url: str = "http://localhost:8000",
    speed: float = 120.0,
    max_ticks: int = 240,
) -> None:
    df = load_dataset(dataset)
    p_df = df[df[config.ASSET_COL].astype(str) == pump_id].sort_values(config.TIMESTAMP_COL).reset_index(drop=True)
    if len(p_df) == 0:
        raise ValueError(f"Pump {pump_id} not found in {dataset}")

    start_pos, shows_failure = plan_replay(p_df, load_events(dataset), pump_id, max_ticks)
    if not shows_failure:
        print(f"[stream_simulator] Note: {pump_id} has no failure in {dataset}; replaying healthy data.")

    # Only the baseline period and the latest rolling window are needed from the past
    history = p_df.iloc[:start_pos]
    n_base, n_buf = config.BASELINE_HOURS * 60, config.LONG_WINDOW + 60
    if len(history) > n_base + n_buf:
        history = pd.concat([history.iloc[:n_base], history.iloc[-n_buf:]])
    if len(history):
        resp = requests.post(
            f"{api_url.rstrip('/')}/v1/ingest/history",
            json={"asset_id": pump_id, "ticks": [_tick_payload(r) for _, r in history.iterrows()]},
            timeout=60,
        )
        resp.raise_for_status()

    replay = p_df.iloc[start_pos : start_pos + max_ticks]
    delay_sec = max(0.05, 60.0 / max(speed, 1.0))
    endpoint = f"{api_url.rstrip('/')}/v1/ingest/tick"

    print(f"[stream_simulator] Replaying {len(replay)} ticks for {pump_id} ({dataset}) -> {endpoint}")
    for _, row in replay.iterrows():
        payload = _tick_payload(row)
        try:
            resp = requests.post(endpoint, json=payload, timeout=5)
            if resp.ok:
                data = resp.json()
                if data.get("status") != "scored":
                    print(f"  {payload['timestamp']} | {pump_id} | {data.get('status')}")
                    time.sleep(delay_sec)
                    continue
                st = data["alert_state"]["state"]
                top_s = data["explanation"]["top_sensors"][0]["sensor"] if data["explanation"]["top_sensors"] else "-"
                print(
                    f"  {payload['timestamp']} | {pump_id} | risk={data['risk_score']:.3f} "
                    f"(thr={data['threshold']:.3f}) | state={st:<7} | top_driver={top_s}"
                )
        except Exception as exc:
            print(f"  [error] {exc}")
        time.sleep(delay_sec)


def main():
    parser = argparse.ArgumentParser(description="Stream holdout pump telemetry into FastAPI.")
    parser.add_argument("--dataset", default=config.DEFAULT_DATASET)
    parser.add_argument("--pump", default="P-01")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--speed", type=float, default=120.0, help="Replay multiplier (120 = 2 ticks/sec)")
    parser.add_argument("--max-ticks", type=int, default=200)
    args = parser.parse_args()
    stream_pump_telemetry(args.dataset, args.pump, args.api_url, args.speed, args.max_ticks)


if __name__ == "__main__":
    main()
