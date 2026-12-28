"""Data loading, schema contracts, and data-quality inspection layer.

Implements strict production validation checks shared across training and inference:
  - Required column schema check
  - Timestamp monotonicity and sampling gap detection
  - Physical operating range validation (from configs/fm_catalog.yaml)
  - Frozen-sensor detection (zero variance over consecutive running minutes)
  - Missing-value & pump-stopped quality flags
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


@dataclass
class DataQualityReport:
    """Structured telemetry quality report used in CI, API validation, and drift monitoring."""

    passed: bool
    n_rows: int
    n_pumps: int
    sensor_cols: list[str]
    missing_rates: dict[str, float] = field(default_factory=dict)
    frozen_rates: dict[str, float] = field(default_factory=dict)
    out_of_range_rates: dict[str, float] = field(default_factory=dict)
    gap_count: int = 0
    stopped_rate: float = 0.0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def load_dataset(dataset_name: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Load a pump telemetry dataset from Parquet, CSV.GZ, or CSV."""
    root = data_dir or config.PARQUET_DATA_DIR
    candidates = [
        Path(dataset_name),
        root / f"{dataset_name}.parquet",
        root / f"{dataset_name}.csv.gz",
        root / f"{dataset_name}.csv",
        config.RAW_DATA_DIR / f"{dataset_name}.csv",
    ]
    for path in candidates:
        if path.is_file():
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path, parse_dates=[config.TIMESTAMP_COL])
            df[config.TIMESTAMP_COL] = pd.to_datetime(df[config.TIMESTAMP_COL])
            df = df.sort_values([config.ASSET_COL, config.TIMESTAMP_COL]).reset_index(drop=True)
            df.attrs["dataset"] = dataset_name
            return df

    raise FileNotFoundError(
        f"Dataset '{dataset_name}' not found in {root} or {config.RAW_DATA_DIR}. "
        f"Run: python -m src.data.synthetic_generator --failure-modes {dataset_name}"
    )


def load_events(dataset_name: str, data_dir: Path | None = None) -> pd.DataFrame | None:
    """Load ground-truth event list if available."""
    root = data_dir or config.PARQUET_DATA_DIR
    path = root / f"{dataset_name}_events.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["fault_start", "event_end"])
    return df


def validate_and_flag_quality(
    df: pd.DataFrame,
    sensor_cols: list[str] | None = None,
    frozen_window: int = 10,
    max_missing_error_rate: float = 0.50,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate schema & sensor physics and append per-row quality flags.

    Adds boolean flag columns (`qf_stopped`, `qf_any_missing`, `qf_any_frozen`,
    `qf_any_oor`) without leaking any target information.
    """
    errors: list[str] = []
    warnings: list[str] = []

    for req_col in (config.TIMESTAMP_COL, config.ASSET_COL):
        if req_col not in df.columns:
            errors.append(f"Missing required column: '{req_col}'")

    if errors:
        return df, DataQualityReport(
            passed=False,
            n_rows=len(df),
            n_pumps=0,
            sensor_cols=[],
            errors=errors,
        )

    out = df.copy()
    out[config.TIMESTAMP_COL] = pd.to_datetime(out[config.TIMESTAMP_COL])
    out = out.sort_values([config.ASSET_COL, config.TIMESTAMP_COL]).reset_index(drop=True)

    available_sensors = (
        [c for c in sensor_cols if c in out.columns]
        if sensor_cols is not None
        else [c for c in config.ALL_SENSOR_COLS if c in out.columns]
    )
    if not available_sensors:
        errors.append("No recognized sensor columns found in dataframe.")
        return out, DataQualityReport(
            passed=False,
            n_rows=len(out),
            n_pumps=int(out[config.ASSET_COL].nunique()),
            sensor_cols=[],
            errors=errors,
        )

    catalog = config.load_fm_catalog()
    bounds = catalog.get("sensor_bounds", {})

    # Pump stopped flag
    if config.RUN_STATUS_COL in out.columns:
        stopped_mask = (out[config.RUN_STATUS_COL] == 0).to_numpy()
    else:
        stopped_mask = np.zeros(len(out), dtype=bool)
    out["qf_stopped"] = stopped_mask

    # Sampling gaps (> 2 minutes between consecutive readings on same pump)
    gap_count = 0
    for _, grp in out.groupby(config.ASSET_COL, sort=False):
        diffs = grp[config.TIMESTAMP_COL].diff().dt.total_seconds().dropna()
        gap_count += int((diffs > 120.0).sum())
        if (diffs < 0).any():
            errors.append("Non-monotonic timestamps detected.")

    missing_rates: dict[str, float] = {}
    frozen_rates: dict[str, float] = {}
    oor_rates: dict[str, float] = {}

    any_missing = np.zeros(len(out), dtype=bool)
    any_frozen = np.zeros(len(out), dtype=bool)
    any_oor = np.zeros(len(out), dtype=bool)

    running_mask = ~stopped_mask

    for col in available_sensors:
        vals = out[col].astype(float)
        miss = vals.isna().to_numpy()
        missing_rates[col] = round(float(miss.mean()), 5)
        any_missing |= miss
        if missing_rates[col] > max_missing_error_rate:
            errors.append(f"Sensor '{col}' missing rate {missing_rates[col]:.1%} exceeds {max_missing_error_rate:.0%}.")
        elif missing_rates[col] > 0.05:
            warnings.append(f"Sensor '{col}' has elevated missingness ({missing_rates[col]:.1%}).")

        # Out-of-range check
        if col in bounds:
            lo, hi = bounds[col]
            oor = (~miss) & ((vals.to_numpy() < lo) | (vals.to_numpy() > hi))
            oor_rates[col] = round(float(oor.mean()), 5)
            any_oor |= oor
            if oor_rates[col] > 0.02:
                warnings.append(f"Sensor '{col}' has {oor_rates[col]:.1%} out-of-range readings.")
        else:
            oor_rates[col] = 0.0

        # Frozen sensor detection (rolling std == 0 over frozen_window while running)
        frozen_col = np.zeros(len(out), dtype=bool)
        for _, idx in out.groupby(config.ASSET_COL, sort=False).groups.items():
            sub_std = vals.iloc[idx].rolling(frozen_window, min_periods=frozen_window).std()
            is_zero = (sub_std == 0.0).fillna(False).to_numpy()
            frozen_col[idx] = is_zero & running_mask[idx]
        frozen_rates[col] = round(float(frozen_col.mean()), 5)
        any_frozen |= frozen_col
        if frozen_rates[col] > 0.05:
            warnings.append(f"Sensor '{col}' appears frozen for {frozen_rates[col]:.1%} of running ticks.")

    out["qf_any_missing"] = any_missing
    out["qf_any_frozen"] = any_frozen
    out["qf_any_oor"] = any_oor

    report = DataQualityReport(
        passed=len(errors) == 0,
        n_rows=len(out),
        n_pumps=int(out[config.ASSET_COL].nunique()),
        sensor_cols=available_sensors,
        missing_rates=missing_rates,
        frozen_rates=frozen_rates,
        out_of_range_rates=oor_rates,
        gap_count=gap_count,
        stopped_rate=round(float(stopped_mask.mean()), 5),
        warnings=warnings,
        errors=errors,
    )
    return out, report
