"""Physics-informed synthetic centrifugal pump dataset generator.

Generates realistic multi-pump 1-minute sensor telemetry matching Parinitha's exact
schema (Data ss.png + Pump_Failure_Modes_Analysis.pdf) across all 8 failure modes
(FM-01..FM-08) plus a mixed-failure fleet scenario.

Includes:
  - Per-pump baseline offsets (mimicking real fleet heterogeneity)
  - Diurnal ambient temperature cycles and cross-sensor physical coupling
  - Planned pump stops (run_status=0), random NaN sensor dropouts, and frozen sensors
  - Developing degradation curves with both 'failed' and 'prevented' outcomes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

# Failure-mode degradation signatures:
# Each entry specifies duration range (min) and sensor deltas at full severity (severity=1.0)
FM_DEGRADATION_SPECS: dict[str, dict] = {
    "FM-01_cavitation": {
        "duration_range": (150, 420),
        "curve_power": 1.6,
        "deltas": {
            "suction_pressure": -0.18,
            "vibration": +4.8,
            "flow": -5.5,
            "discharge_pressure": -0.45,
            "motor_current": -0.9,
        },
        "extra_noise": {"vibration": 0.9, "flow": 1.4, "discharge_pressure": 0.08, "motor_current": 0.6},
    },
    "FM-02_dry_running": {
        "duration_range": (35, 110),
        "curve_power": 2.2,
        "deltas": {
            "flow": -31.0,
            "motor_current": -6.5,
            "suction_pressure": -0.26,
            "discharge_pressure": -1.7,
            "seal_temp": +48.0,
            "vibration": +1.6,
        },
        "extra_noise": {"flow": 1.0, "seal_temp": 1.2},
    },
    "FM-03_bearing_degradation": {
        "duration_range": (480, 1440),
        "curve_power": 1.8,
        "deltas": {
            "vibration": +6.5,
            "vibration_axial": +4.2,
            "bearing_temp": +28.0,
            "motor_current": +1.4,
        },
        "extra_noise": {"vibration": 0.7, "vibration_axial": 0.5},
    },
    "FM-04_shaft_misalignment": {
        "duration_range": (420, 1200),
        "curve_power": 1.5,
        "deltas": {
            "vibration": +5.2,
            "vibration_axial": +6.0,
            "bearing_temp": +18.0,
            "motor_current": +1.1,
        },
        "extra_noise": {"vibration_axial": 0.6},
    },
    "FM-05_rotor_unbalance": {
        "duration_range": (360, 1080),
        "curve_power": 1.7,
        "deltas": {
            "vibration": +7.0,
            "bearing_temp": +15.0,
            "motor_current": +0.8,
        },
        "extra_noise": {"vibration": 0.8},
    },
    "FM-06_blockage": {
        "duration_range": (240, 720),
        "curve_power": 1.5,
        "deltas": {
            "flow": -13.5,
            "suction_pressure": -0.14,
            "discharge_pressure": +0.55,
            "motor_current": +2.6,
            "vibration": +1.2,
        },
        "extra_noise": {"flow": 0.8, "discharge_pressure": 0.06},
    },
    "FM-07_motor_electrical": {
        "duration_range": (360, 1200),
        "curve_power": 1.9,
        "deltas": {
            "motor_current": +5.5,
            "bearing_temp": +14.0,
            "vibration": +2.1,
        },
        "extra_noise": {"motor_current": 0.9},
    },
    "FM-08_impeller_wear": {
        "duration_range": (600, 1600),
        "curve_power": 1.3,
        "deltas": {
            "discharge_pressure": -0.65,
            "flow": -7.5,
            "motor_current": -1.3,
            "vibration": +1.5,
        },
        "extra_noise": {"flow": 0.5},
    },
}


def _generate_single_pump(
    pump_id: str,
    failure_mode: str,
    n_minutes: int,
    start_time: pd.Timestamp,
    rng: np.random.Generator,
    events_per_pump: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Simulate 1-minute sensor readings and fault events for a single centrifugal pump."""
    timestamps = pd.date_range(start=start_time, periods=n_minutes, freq="1min")
    t_idx = np.arange(n_minutes, dtype=np.float64)

    # Pump-specific healthy baseline offsets (makes cross-pump generalization realistic!)
    base_flow = 34.0 + rng.normal(0.0, 1.4)
    base_suction = 0.33 + rng.normal(0.0, 0.015)
    base_discharge = 2.30 + rng.normal(0.0, 0.06)
    base_current = 17.7 + rng.normal(0.0, 0.45)
    base_vib = 2.35 + rng.normal(0.0, 0.12)
    base_vib_axial = 1.45 + rng.normal(0.0, 0.08)
    base_bearing_temp = 54.0 + rng.normal(0.0, 2.0)
    base_seal_temp = 46.0 + rng.normal(0.0, 1.8)

    # Diurnal ambient temperature cycle + slow drift
    ambient_temp = (
        22.0
        + 3.5 * np.sin(2.0 * np.pi * t_idx / 1440.0 + rng.uniform(0, 2 * np.pi))
        + rng.normal(0.0, 0.15, n_minutes)
    )

    # Slow operating load fluctuations (shared physical driver across flow, pressure, current)
    load_wave = (
        0.5 * np.sin(2.0 * np.pi * t_idx / 720.0 + rng.uniform(0, 2 * np.pi))
        + 0.25 * np.sin(2.0 * np.pi * t_idx / 180.0)
    )

    flow = base_flow + 0.8 * load_wave + rng.normal(0.0, 0.32, n_minutes)
    suction_pressure = base_suction - 0.005 * load_wave + rng.normal(0.0, 0.005, n_minutes)
    discharge_pressure = base_discharge + 0.03 * load_wave + rng.normal(0.0, 0.014, n_minutes)
    motor_current = base_current + 0.35 * load_wave + rng.normal(0.0, 0.18, n_minutes)
    vibration = base_vib + 0.06 * load_wave + rng.normal(0.0, 0.06, n_minutes)
    vibration_axial = base_vib_axial + 0.04 * load_wave + rng.normal(0.0, 0.045, n_minutes)
    bearing_temp = base_bearing_temp + 0.25 * (ambient_temp - 22.0) + rng.normal(0.0, 0.25, n_minutes)
    seal_temp = base_seal_temp + 0.20 * (ambient_temp - 22.0) + rng.normal(0.0, 0.22, n_minutes)

    run_status = np.ones(n_minutes, dtype=np.int8)
    gt_state = np.full(n_minutes, "normal", dtype=object)
    gt_fault_type = np.full(n_minutes, "none", dtype=object)
    gt_event_id = np.full(n_minutes, "", dtype=object)
    gt_outcome = np.full(n_minutes, "", dtype=object)
    ttf_min = np.full(n_minutes, np.nan, dtype=np.float32)

    sensors = {
        "motor_current": motor_current,
        "suction_pressure": suction_pressure,
        "discharge_pressure": discharge_pressure,
        "flow": flow,
        "vibration": vibration,
        "ambient_temp": ambient_temp,
        "bearing_temp": bearing_temp,
        "seal_temp": seal_temp,
        "vibration_axial": vibration_axial,
    }

    # Schedule non-overlapping fault events after initial 24h healthy baseline period
    events: list[dict] = []
    min_start = max(1440, int(n_minutes * 0.08))
    usable_span = n_minutes - min_start - 360
    if usable_span > 600 and events_per_pump > 0:
        slot_len = usable_span // events_per_pump
        fm_choices = list(FM_DEGRADATION_SPECS.keys())

        for ev_idx in range(events_per_pump):
            active_fm = (
                str(rng.choice(fm_choices)) if failure_mode == "mixed_failures" else failure_mode
            )
            spec = FM_DEGRADATION_SPECS[active_fm]
            lo, hi = spec["duration_range"]
            max_allowed_dur = max(60, min(hi, int(slot_len * 0.65)))
            min_allowed_dur = min(lo, max_allowed_dur - 15)
            dur = int(rng.integers(max(30, min_allowed_dur), max(45, max_allowed_dur)))

            slot_start = min_start + ev_idx * slot_len
            margin = max(60, slot_len - dur - 120)
            ev_start = int(slot_start + rng.integers(30, max(31, margin)))
            ev_end = min(n_minutes - 60, ev_start + dur)
            actual_dur = ev_end - ev_start
            if actual_dur < 30:
                continue

            # ~15% prevented events (intervened early before failure, matching Parinitha's exclude logic)
            is_prevented = rng.random() < 0.15
            outcome = "prevented" if is_prevented else "failed"
            event_id = f"{pump_id}_EV{ev_idx + 1:02d}"

            # Smooth accelerating degradation curve + realistic precursor onset
            progress = np.linspace(0.0, 1.0, actual_dur)
            max_sev = rng.uniform(0.55, 0.75) if is_prevented else rng.uniform(0.92, 1.15)
            severity = max_sev * (progress ** spec["curve_power"])

            # Apply physics-informed signatures with slight lead/lag across channels
            for ch_idx, (sensor_name, max_delta) in enumerate(spec["deltas"].items()):
                if sensor_name not in sensors:
                    continue
                # Primary precursor sensors lead secondary sensors by ~10-20% of duration
                lag_steps = int(ch_idx * max(3, actual_dur // 14))
                shifted_sev = np.zeros_like(severity)
                if lag_steps < actual_dur:
                    shifted_sev[lag_steps:] = severity[: actual_dur - lag_steps]
                sensors[sensor_name][ev_start:ev_end] += max_delta * shifted_sev

            for sensor_name, noise_std in spec.get("extra_noise", {}).items():
                if sensor_name in sensors:
                    sensors[sensor_name][ev_start:ev_end] += (
                        rng.normal(0.0, noise_std, actual_dur) * severity
                    )

            gt_state[ev_start:ev_end] = "fault"
            gt_fault_type[ev_start:ev_end] = active_fm
            gt_event_id[ev_start:ev_end] = event_id
            gt_outcome[ev_start:ev_end] = outcome
            ttf_min[ev_start:ev_end] = np.arange(actual_dur, 0, -1, dtype=np.float32)

            # Post-failure shutdown / repair recovery window (60 min stopped)
            stop_end = min(n_minutes, ev_end + 60)
            run_status[ev_end:stop_end] = 0
            sensors["flow"][ev_end:stop_end] = 0.0
            sensors["motor_current"][ev_end:stop_end] = 0.2
            sensors["discharge_pressure"][ev_end:stop_end] = 0.05
            sensors["vibration"][ev_end:stop_end] = 0.1

            events.append(
                {
                    "asset_id": pump_id,
                    "gt_event_id": event_id,
                    "gt_fault_type": active_fm,
                    "fault_start": timestamps[ev_start],
                    "event_end": timestamps[ev_end - 1],
                    "duration_min": actual_dur,
                    "gt_outcome": outcome,
                }
            )

    # Inject a few planned non-fault stops (run_status=0)
    n_stops = max(1, n_minutes // 10080)
    for _ in range(n_stops):
        s_idx = int(rng.integers(300, max(301, n_minutes - 120)))
        if np.all(gt_state[s_idx : s_idx + 45] == "normal"):
            run_status[s_idx : s_idx + 30] = 0
            sensors["flow"][s_idx : s_idx + 30] = 0.0
            sensors["motor_current"][s_idx : s_idx + 30] = 0.15
            sensors["discharge_pressure"][s_idx : s_idx + 30] = 0.05
            sensors["vibration"][s_idx : s_idx + 30] = 0.08

    # Physical clipping so normal noise stays realistic
    sensors["flow"] = np.clip(sensors["flow"], 0.0, 120.0)
    sensors["motor_current"] = np.clip(sensors["motor_current"], 0.0, 60.0)
    sensors["discharge_pressure"] = np.clip(sensors["discharge_pressure"], 0.0, 15.0)
    sensors["suction_pressure"] = np.clip(sensors["suction_pressure"], -0.4, 5.0)
    sensors["vibration"] = np.clip(sensors["vibration"], 0.0, 45.0)
    sensors["vibration_axial"] = np.clip(sensors["vibration_axial"], 0.0, 45.0)

    # Inject realistic data quality defects: ~0.2% NaN dropouts + 2 frozen-sensor glitches
    for sensor_name in ["flow", "vibration", "suction_pressure", "discharge_pressure"]:
        drop_mask = rng.random(n_minutes) < 0.002
        sensors[sensor_name][drop_mask] = np.nan

    for _ in range(2):
        f_start = int(rng.integers(200, max(201, n_minutes - 60)))
        f_sensor = str(rng.choice(["flow", "suction_pressure", "vibration"]))
        val = sensors[f_sensor][f_start]
        if not np.isnan(val):
            sensors[f_sensor][f_start : f_start + 20] = val

    df = pd.DataFrame(
        {
            config.TIMESTAMP_COL: timestamps,
            config.ASSET_COL: pump_id,
            **{k: np.round(v, 4) for k, v in sensors.items()},
            config.RUN_STATUS_COL: run_status,
            config.STATE_COL: gt_state,
            config.FAULT_TYPE_COL: gt_fault_type,
            config.EVENT_ID_COL: gt_event_id,
            config.OUTCOME_COL: gt_outcome,
            config.TTF_COL: ttf_min,
        }
    )
    return df, events


def generate_dataset(
    failure_mode: str = config.DEFAULT_DATASET,
    n_pumps: int = 6,
    days: int = 30,
    events_per_pump: int = 4,
    seed: int = config.RANDOM_STATE,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate a full multi-pump dataset and persist it + its ground-truth events table."""
    if failure_mode != "mixed_failures" and failure_mode not in FM_DEGRADATION_SPECS:
        raise ValueError(
            f"Unknown failure_mode '{failure_mode}'. Choose from "
            f"{list(FM_DEGRADATION_SPECS.keys()) + ['mixed_failures']}"
        )

    rng = np.random.default_rng(seed)
    n_minutes = days * 1440
    start_time = pd.Timestamp("2025-04-01 00:00:00")

    pump_frames: list[pd.DataFrame] = []
    all_events: list[dict] = []

    for i in range(1, n_pumps + 1):
        pump_id = f"P-{i:02d}"
        df_p, ev_p = _generate_single_pump(
            pump_id=pump_id,
            failure_mode=failure_mode,
            n_minutes=n_minutes,
            start_time=start_time,
            rng=rng,
            events_per_pump=events_per_pump,
        )
        pump_frames.append(df_p)
        all_events.extend(ev_p)

    full_df = pd.concat(pump_frames, ignore_index=True)
    events_df = pd.DataFrame(all_events)

    out_root = output_dir or config.PARQUET_DATA_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    events_path = out_root / f"{failure_mode}_events.csv"
    events_df.to_csv(events_path, index=False)

    # Prefer Parquet when pyarrow/fastparquet is installed; fallback seamlessly to compressed CSV
    try:
        data_path = out_root / f"{failure_mode}.parquet"
        full_df.to_parquet(data_path, index=False)
    except Exception:
        data_path = out_root / f"{failure_mode}.csv.gz"
        full_df.to_csv(data_path, index=False, compression="gzip")

    failed_cnt = int((events_df["gt_outcome"] == "failed").sum()) if len(events_df) else 0
    prev_cnt = int((events_df["gt_outcome"] == "prevented").sum()) if len(events_df) else 0
    print(
        f"[synthetic_generator] Saved {failure_mode}: {len(full_df):,} rows "
        f"({n_pumps} pumps x {days}d), {failed_cnt} failed + {prev_cnt} prevented events -> {data_path.name}"
    )
    return data_path, events_path


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic centrifugal pump datasets.")
    parser.add_argument(
        "--failure-modes",
        nargs="+",
        default=["FM-01_cavitation", "FM-03_bearing_degradation", "FM-06_blockage"],
        help="Failure modes to generate (or 'all' for FM-01..FM-08 + mixed_failures)",
    )
    parser.add_argument("--n-pumps", type=int, default=6, help="Number of pumps (P-01..P-NN)")
    parser.add_argument("--days", type=int, default=30, help="Days of 1-min telemetry per pump")
    parser.add_argument("--events-per-pump", type=int, default=4, help="Fault events per pump")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    args = parser.parse_args()

    modes = (
        list(FM_DEGRADATION_SPECS.keys()) + ["mixed_failures"]
        if args.failure_modes == ["all"]
        else args.failure_modes
    )
    for idx, fm in enumerate(modes):
        generate_dataset(
            failure_mode=fm,
            n_pumps=args.n_pumps,
            days=args.days,
            events_per_pump=args.events_per_pump,
            seed=args.seed + idx * 17,
        )


if __name__ == "__main__":
    main()
