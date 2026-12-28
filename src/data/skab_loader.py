"""Load SKAB (Skoltech Anomaly Benchmark): real sensor data from a water-pump test rig.

SKAB differs from this project's synthetic data, so treat it as an anomaly *detection* set:
  - 1-second samples and ~20-minute recordings, not 1-minute samples over weeks
  - each labelled recording has one induced anomaly; nothing is run to failure, so there is
    no time-to-failure and "60 minutes ahead" prediction cannot be tested on it
  - vibration is acceleration in g, not velocity in mm/s, so models trained on the
    synthetic data must not be applied to it directly

Data licence: GPL-3.0 (https://github.com/waico/SKAB). An unmodified copy with its licence
is in `data/raw/skab`; `--download` fetches the same pinned version again.
Cite: Katser & Kozitsin (2020), doi:10.34740/KAGGLE/DSV/1693952.

CLI:
    python -m src.data.skab_loader --download
"""

from __future__ import annotations

import argparse
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src import config

SKAB_COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
SKAB_URL = f"https://codeload.github.com/waico/SKAB/zip/{SKAB_COMMIT}"
SKAB_DIR = config.RAW_DATA_DIR / "skab"
FAULT_GROUPS = ("valve1", "valve2", "other")

# Only channels with the same physical meaning take a canonical name; the rest keep their own.
COLUMN_MAP = {
    "Current": "motor_current",            # A
    "Pressure": "discharge_pressure",      # bar, after the pump
    "Volume Flow RateRMS": "flow",         # L/min
    "Accelerometer1RMS": "vibration",      # g
    "Accelerometer2RMS": "vibration_2",    # g
    "Temperature": "motor_temp",           # deg C, engine body
    "Thermocouple": "fluid_temp",          # deg C
    "Voltage": "voltage",                  # V
}
SKAB_SENSOR_COLS = list(COLUMN_MAP.values())

# Descriptions from SKAB's data/README.md
_OTHER_FAULTS = {
    **dict.fromkeys((1, 2, 3, 4), "fluid_leak_or_addition"),
    **dict.fromkeys((5, 6, 7, 8, 9), "rotor_imbalance"),
    **dict.fromkeys((10, 11), "excess_water"),
    **dict.fromkeys((12, 13), "cavitation"),
    14: "hot_water_supply",
}


def fault_type(group: str, number: int) -> str:
    if group == "valve1":
        return "inlet_valve_closing"
    if group == "valve2":
        return "outlet_valve_closing"
    return _OTHER_FAULTS[number]


def download_skab(dest: Path = SKAB_DIR) -> Path:
    """Fetch the pinned SKAB version and extract only its CSV recordings."""
    with urllib.request.urlopen(SKAB_URL, timeout=120) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    count = 0
    for name in archive.namelist():
        match = re.fullmatch(r"[^/]+/data/(anomaly-free|valve1|valve2|other)/([\w-]+\.csv)", name)
        if match:
            out = dest / match[1] / match[2]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(archive.read(name))
            count += 1
    if count == 0:
        raise RuntimeError(f"No recordings found in {SKAB_URL}")
    print(f"[skab_loader] Saved {count} recordings to {dest}")
    return dest


def load_skab(
    root: Path = SKAB_DIR, groups: tuple[str, ...] = FAULT_GROUPS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (readings, events) in this project's schema, one `asset_id` per recording.

    Pass "anomaly-free" in `groups` to include the long healthy recording, which has no labels
    in the source files and is loaded as all normal.
    """
    frames: list[pd.DataFrame] = []
    events: list[dict] = []
    for group in groups:
        paths = sorted((Path(root) / group).glob("*.csv"), key=lambda p: (len(p.stem), p.stem))
        if not paths:
            raise FileNotFoundError(
                f"No SKAB '{group}' recordings in {root}. Run: python -m src.data.skab_loader --download"
            )
        for path in paths:
            raw = pd.read_csv(path, sep=";", parse_dates=["datetime"])
            healthy = group == "anomaly-free"
            name = "healthy" if healthy else f"{group}-{int(path.stem):02d}"
            df = raw.rename(columns={"datetime": config.TIMESTAMP_COL, **COLUMN_MAP})
            df = df.sort_values(config.TIMESTAMP_COL).reset_index(drop=True)
            is_anomaly = pd.Series(False, index=df.index) if healthy else df["anomaly"] == 1
            kind = "none" if healthy else fault_type(group, int(path.stem))

            out = df[[config.TIMESTAMP_COL, *SKAB_SENSOR_COLS]].copy()
            out.insert(1, config.ASSET_COL, f"SKAB-{name}")
            out["group"] = group
            out[config.STATE_COL] = is_anomaly.map({True: "fault", False: "normal"})
            out[config.FAULT_TYPE_COL] = is_anomaly.map({True: kind, False: "none"})
            frames.append(out)
            if is_anomaly.any():
                times = df.loc[is_anomaly, config.TIMESTAMP_COL]
                events.append(
                    {
                        "asset_id": f"SKAB-{name}",
                        "gt_event_id": f"SKAB-{name}_EV01",
                        "gt_fault_type": kind,
                        "fault_start": times.iloc[0],
                        "event_end": times.iloc[-1],
                        "onset_row": int(is_anomaly.to_numpy().argmax()),
                        "gt_outcome": "anomaly",
                    }
                )
    readings = pd.concat(frames, ignore_index=True)
    readings.attrs["dataset"] = "SKAB"
    return readings, pd.DataFrame(events)


def main():
    parser = argparse.ArgumentParser(description="Download and summarise the SKAB pump-rig dataset.")
    parser.add_argument("--download", action="store_true", help="Download from GitHub (GPL-3.0 data)")
    args = parser.parse_args()
    if args.download:
        download_skab()
    readings, events = load_skab(groups=("anomaly-free", *FAULT_GROUPS))
    print(f"{len(readings):,} readings, {readings[config.ASSET_COL].nunique()} recordings")
    print(events["gt_fault_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
