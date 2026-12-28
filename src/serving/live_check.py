"""Replay every failure of a holdout pump through the live scoring path and log each tick.

Confirms that live risk equals offline risk, and records when the live alert fired.

CLI:
    python -m src.serving.live_check --dataset FM-01_cavitation --pump P-01 --out-dir results
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data.features import make_windows
from src.data.schemas import load_dataset, load_events, validate_and_flag_quality
from src.serving.api import ServingRuntime
from src.serving.state_machine import AlertStateManager

TICKS = 180
AFTER_FAILURE = 10


def check_profile(dataset: str, pump_id: str, profile: str, horizon: int) -> tuple[pd.DataFrame, list[dict]]:
    bundle = joblib.load(config.MODELS_DIR / f"{dataset}_{profile}_h{horizon}_champion.joblib")
    runtime = ServingRuntime()
    runtime.bundle = bundle
    runtime.state_manager = AlertStateManager(bundle["persistence_k"], bundle["step"])

    df = load_dataset(dataset)
    pump = df[df[config.ASSET_COL] == pump_id].reset_index(drop=True)
    events = load_events(dataset)
    failed = events[(events[config.ASSET_COL] == pump_id) & (events["gt_outcome"] == "failed")]

    flagged, _ = validate_and_flag_quality(pump, sensor_cols=bundle["sensor_cols"])
    W = make_windows(flagged, sensor_cols=bundle["sensor_cols"])
    X = np.nan_to_num(W[bundle["feature_cols"]].to_numpy(np.float32), nan=0.0)
    offline = pd.Series(bundle["model"].predict_proba(X)[:, 1], index=W["window_end"])

    async def feed(rows: list[dict]) -> list[dict]:
        return [await runtime.process_tick_dict(r) for r in rows]

    logs, summary = [], []
    for _, ev in failed.iterrows():
        end = int(pump[config.TIMESTAMP_COL].searchsorted(ev["event_end"]))
        start = max(0, end + AFTER_FAILURE - TICKS)
        runtime.seed_history(pump_id, pump.iloc[:start].to_dict("records"))
        res = asyncio.run(feed(pump.iloc[start : start + TICKS].to_dict("records")))
        log = pd.DataFrame(
            {
                "sensor_profile": profile,
                "gt_event_id": ev["gt_event_id"],
                "timestamp": [r["timestamp"] for r in res],
                "minutes_to_failure": [(ev["event_end"] - r["timestamp"]).total_seconds() / 60 for r in res],
                "status": [r["status"] for r in res],
                "live_risk": [r.get("risk_score") for r in res],
                "threshold": round(float(bundle["threshold"]), 4),
                "alert_state": [r["alert_state"]["state"] for r in res],
                **{s: [r["sensors"][s] for r in res] for s in bundle["sensor_cols"]},
            }
        )
        log.insert(6, "offline_risk", log["timestamp"].map(offline).round(4))
        alerts = log[(log["alert_state"] == "ALERT") & (log["minutes_to_failure"] >= 0)]
        diff = (log["live_risk"] - log["offline_risk"]).abs().dropna()
        summary.append(
            {
                "sensor_profile": profile,
                "model": bundle["model_name"],
                "gt_event_id": ev["gt_event_id"],
                "alerted": bool(len(alerts)),
                "alert_lead_min": float(alerts["minutes_to_failure"].max()) if len(alerts) else None,
                "windows_compared": int(len(diff)),
                "max_live_offline_diff": round(float(diff.max()), 4),
            }
        )
        logs.append(log)
    return pd.concat(logs, ignore_index=True), summary


def main():
    parser = argparse.ArgumentParser(description="Check live scoring against offline scoring on recorded failures.")
    parser.add_argument("--dataset", default=config.DEFAULT_DATASET)
    parser.add_argument("--pump", default="P-01")
    parser.add_argument("--horizon", type=int, default=config.HORIZON)
    parser.add_argument("--profiles", nargs="+", default=["full", "site_flow_only"])
    parser.add_argument("--out-dir", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args()

    logs, summary = [], []
    for profile in args.profiles:
        log, rows = check_profile(args.dataset, args.pump, profile, args.horizon)
        logs.append(log)
        summary += rows
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"live_replay_{args.dataset}_{args.pump}"
    pd.concat(logs, ignore_index=True).to_csv(f"{stem}.csv", index=False)
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))
    if any(row["max_live_offline_diff"] > 1e-3 for row in summary):
        raise SystemExit("Live and offline risk scores disagree.")


if __name__ == "__main__":
    main()
