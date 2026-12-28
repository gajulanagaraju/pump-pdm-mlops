"""Central configuration for the Pump Predictive Maintenance MLOps platform."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# Project root & directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = Path(os.getenv("PDM_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DATA_DIR = DATA_DIR / "raw"
PARQUET_DATA_DIR = DATA_DIR / "parquet"
ARTIFACTS_DIR = Path(os.getenv("PDM_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
DRIFT_DIR = ARTIFACTS_DIR / "drift"

for _d in (RAW_DATA_DIR, PARQUET_DATA_DIR, MODELS_DIR, REPORTS_DIR, DRIFT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"file:///{(ARTIFACTS_DIR / 'mlruns').as_posix()}")
MLFLOW_EXPERIMENT_PREFIX = os.getenv("MLFLOW_EXPERIMENT_PREFIX", "pump_pdm")

# Core schema columns (matching Parinitha's Data ss.png & train.py conventions)
TIMESTAMP_COL = "timestamp"
ASSET_COL = "asset_id"
RUN_STATUS_COL = "run_status"
TTF_COL = "ttf_min"
OUTCOME_COL = "gt_outcome"
STATE_COL = "gt_state"
FAULT_TYPE_COL = "gt_fault_type"
EVENT_ID_COL = "gt_event_id"

LABEL_PREFIX = "gt_"
TARGET_COLS = {
    "label",
    "detection",
    "exclude",
    TTF_COL,
    OUTCOME_COL,
    STATE_COL,
    FAULT_TYPE_COL,
    EVENT_ID_COL,
    "rul_min",
}

# Full canonical 9+ sensor set (flow-only subset supported via sensor_profile="flow_only")
ALL_SENSOR_COLS = [
    "motor_current",
    "suction_pressure",
    "discharge_pressure",
    "flow",
    "vibration",
    "ambient_temp",
    "bearing_temp",
    "seal_temp",
    "vibration_axial",
]

SENSOR_PROFILES = {
    "full": ALL_SENSOR_COLS,
    "core_6": [
        "motor_current",
        "suction_pressure",
        "discharge_pressure",
        "flow",
        "vibration",
        "ambient_temp",
    ],
    # Mirrors Programmed's real site visit finding (Slide 9: mostly flow + basic hydraulics/current)
    "site_flow_only": [
        "flow",
        "discharge_pressure",
        "motor_current",
    ],
}

# Sliding-window & feature parameters (aligned with Parinitha's train.py & slides)
DEFAULT_DATASET = "FM-01_cavitation"
HORIZON = 60          # minutes ahead to predict failure
WINDOW = 60           # minutes in primary sliding window
STEP = 10             # minutes between consecutive windows
RECENT = 15           # minutes for recent acceleration / short-term delta
LONG_WINDOW = 360     # 6-hour trend lookback (minutes)
BASELINE_HOURS = 24   # normal-operation baseline window (hours)

# Modeling & Evaluation defaults
RANDOM_STATE = 42
LOGREG_C = 0.5
PERSISTENCE_K = 2     # consecutive alarm windows required to fire operational ALERT
MAX_FALSE_ALARMS_PER_WEEK = 0.15
MIN_WARNING_LEAD_MIN = 30


def load_fm_catalog() -> dict[str, Any]:
    """Load failure-mode catalog and sensor bounds from YAML."""
    catalog_path = CONFIG_DIR / "fm_catalog.yaml"
    with open(catalog_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_pumps(df) -> list[str]:
    """Return sorted unique asset IDs present in a dataframe."""
    return sorted(df[ASSET_COL].dropna().astype(str).unique().tolist())


def make_folds(pump_list: list[str]) -> list[tuple[list[str], list[str], list[str]]]:
    """Create leakage-free rotating (train, val, test) pump splits.

    Every pump appears in the test set in exactly one round (preserving Parinitha's
    pump-level rotation strategy while handling any pump count >= 3 gracefully).
    """
    n = len(pump_list)
    if n < 3:
        raise ValueError(f"Need at least 3 pumps for train/val/test rotation, got {n}: {pump_list}")

    # Group into up to 5 rounds (matching her 5-round setup for 9-10 pumps)
    n_rounds = min(5, n)
    groups: list[list[str]] = [[] for _ in range(n_rounds)]
    for idx, pump in enumerate(pump_list):
        groups[idx % n_rounds].append(pump)

    folds: list[tuple[list[str], list[str], list[str]]] = []
    for i in range(n_rounds):
        test_pumps = groups[i]
        val_pumps = groups[(i + 1) % n_rounds]
        train_pumps = [
            p for j in range(n_rounds) if j not in (i, (i + 1) % n_rounds) for p in groups[j]
        ]
        folds.append((train_pumps, val_pumps, test_pumps))
    return folds
