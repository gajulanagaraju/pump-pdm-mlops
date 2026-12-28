"""Unified offline + online sliding-window feature engine.

Eliminates training-serving skew by sharing the exact same window statistics and
physics-derived feature formulas between:
  1. Batch training (`make_windows` over full multi-pump telemetry)
  2. Real-time streaming / FastAPI inference (`compute_window_features_from_buffer`)

Naming convention:
  All model features follow `<sensor_or_phys>__<stat>` so `get_feature_cols()`
  cleanly isolates features and guards against target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def _linear_slope(values: np.ndarray) -> float:
    """Fast OLS slope per minute ignoring NaNs."""
    valid = ~np.isnan(values)
    n = int(valid.sum())
    if n < 3:
        return 0.0
    x = np.arange(len(values), dtype=np.float64)[valid]
    y = values[valid]
    x_mean = x.mean()
    denom = float(np.sum((x - x_mean) ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y.mean())) / denom)


def _add_physics_channels(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute cross-sensor hydraulic/mechanical physics channels where sensors exist."""
    out = df.copy()
    phys_cols: list[str] = []

    if {"discharge_pressure", "suction_pressure"}.issubset(out.columns):
        out["phys_head_delta"] = out["discharge_pressure"] - out["suction_pressure"]
        phys_cols.append("phys_head_delta")

    if {"flow", "discharge_pressure", "motor_current"}.issubset(out.columns):
        out["phys_hyd_eff_proxy"] = (
            out["flow"] * out["discharge_pressure"] / np.maximum(out["motor_current"], 0.5)
        )
        phys_cols.append("phys_hyd_eff_proxy")

    if {"flow", "motor_current"}.issubset(out.columns):
        out["phys_flow_per_amp"] = out["flow"] / np.maximum(out["motor_current"], 0.5)
        phys_cols.append("phys_flow_per_amp")

    if {"bearing_temp", "ambient_temp"}.issubset(out.columns):
        out["phys_bearing_temp_rise"] = out["bearing_temp"] - out["ambient_temp"]
        phys_cols.append("phys_bearing_temp_rise")

    return out, phys_cols


def compute_baseline_stats(df_pump: pd.DataFrame, channels: list[str], baseline_hours: int) -> dict[str, tuple[float, float]]:
    """Compute per-pump healthy baseline (median, robust std) from the initial running period.

    Strictly causal: uses ONLY the earliest `baseline_hours` of running data on that pump,
    so no future fault data ever leaks into the pump's baseline.
    """
    n_base = min(len(df_pump), baseline_hours * 60)
    base_slice = df_pump.iloc[:n_base]
    if config.RUN_STATUS_COL in base_slice.columns:
        running = base_slice[base_slice[config.RUN_STATUS_COL] == 1]
        if len(running) >= 30:
            base_slice = running

    stats: dict[str, tuple[float, float]] = {}
    for ch in channels:
        vals = base_slice[ch].dropna().to_numpy(dtype=np.float64)
        if len(vals) >= 10:
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            std = max(iqr / 1.349, float(np.std(vals)), 1e-4)
        else:
            med, std = 0.0, 1.0
        stats[ch] = (med, std)
    return stats


def compute_pump_baselines(
    readings: pd.DataFrame,
    sensor_cols: list[str],
    baseline_hours: int = config.BASELINE_HOURS,
) -> dict[str, dict[str, tuple[float, float]]]:
    """Per-pump healthy baselines, identical to those `make_windows` uses for training."""
    df, phys_cols = _add_physics_channels(readings)
    channels = [c for c in sensor_cols if c in df.columns] + phys_cols
    return {
        str(pump_id): compute_baseline_stats(
            grp.sort_values(config.TIMESTAMP_COL).reset_index(drop=True), channels, baseline_hours
        )
        for pump_id, grp in df.groupby(config.ASSET_COL, sort=True)
    }


def extract_window_row(
    win_slice: pd.DataFrame,
    long_slice: pd.DataFrame,
    channels: list[str],
    baseline_stats: dict[str, tuple[float, float]],
    recent: int = config.RECENT,
) -> dict[str, float]:
    """Compute feature dict for a single window (shared by batch & live streaming!)."""
    feats: dict[str, float] = {}

    for ch in channels:
        arr = win_slice[ch].to_numpy(dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        base_med, base_std = baseline_stats.get(ch, (0.0, 1.0))

        if len(valid) == 0:
            w_mean = base_med
            w_std = 0.0
            w_min = base_med
            w_max = base_med
            w_q90 = base_med
            w_slope = 0.0
            recent_delta = 0.0
        else:
            w_mean = float(np.mean(valid))
            w_std = float(np.std(valid))
            w_min = float(np.min(valid))
            w_max = float(np.max(valid))
            w_q90 = float(np.percentile(valid, 90))
            w_slope = _linear_slope(arr)
            rec_arr = arr[-min(recent, len(arr)) :]
            rec_valid = rec_arr[~np.isnan(rec_arr)]
            rec_mean = float(np.mean(rec_valid)) if len(rec_valid) else w_mean
            recent_delta = rec_mean - w_mean

        long_arr = long_slice[ch].to_numpy(dtype=np.float64)
        long_valid = long_arr[~np.isnan(long_arr)]
        long_mean = float(np.mean(long_valid)) if len(long_valid) else w_mean

        feats[f"{ch}__mean"] = w_mean
        feats[f"{ch}__std"] = w_std
        feats[f"{ch}__min"] = w_min
        feats[f"{ch}__max"] = w_max
        feats[f"{ch}__q90"] = w_q90
        feats[f"{ch}__slope"] = w_slope
        feats[f"{ch}__recent_delta"] = recent_delta
        feats[f"{ch}__long_delta"] = w_mean - long_mean
        feats[f"{ch}__base_z"] = (w_mean - base_med) / base_std
        feats[f"{ch}__missing_frac"] = float(np.isnan(arr).mean())

    # Operational context features
    if config.RUN_STATUS_COL in win_slice.columns:
        feats["ops__running_frac"] = float(win_slice[config.RUN_STATUS_COL].mean())
    if "qf_any_frozen" in win_slice.columns:
        feats["ops__frozen_frac"] = float(win_slice["qf_any_frozen"].mean())

    return feats


def make_windows(
    readings: pd.DataFrame,
    sensor_cols: list[str] | None = None,
    window: int = config.WINDOW,
    step: int = config.STEP,
    recent: int = config.RECENT,
    long_window: int = config.LONG_WINDOW,
    baseline_hours: int = config.BASELINE_HOURS,
    include_physics: bool = True,
) -> pd.DataFrame:
    """Transform 1-minute pump telemetry into sliding-window feature table.

    Strictly causal: every window at `window_end` uses only readings <= `window_end`.
    """
    base_sensors = (
        [c for c in sensor_cols if c in readings.columns]
        if sensor_cols is not None
        else [c for c in config.ALL_SENSOR_COLS if c in readings.columns]
    )

    df = readings
    phys_cols: list[str] = []
    if include_physics:
        df, phys_cols = _add_physics_channels(df)

    channels = base_sensors + phys_cols
    rows: list[dict] = []

    for pump_id, grp in df.groupby(config.ASSET_COL, sort=True):
        grp = grp.sort_values(config.TIMESTAMP_COL).reset_index(drop=True)
        n = len(grp)
        if n < window:
            continue

        baseline_stats = compute_baseline_stats(grp, channels, baseline_hours)

        # Pre-extract numpy arrays for fast slicing
        ts_arr = grp[config.TIMESTAMP_COL].to_numpy()
        has_ttf = config.TTF_COL in grp.columns
        has_state = config.STATE_COL in grp.columns
        has_outcome = config.OUTCOME_COL in grp.columns
        has_fault_type = config.FAULT_TYPE_COL in grp.columns
        has_event_id = config.EVENT_ID_COL in grp.columns
        has_run = config.RUN_STATUS_COL in grp.columns
        has_frozen = "qf_any_frozen" in grp.columns

        ch_arrays = {ch: grp[ch].to_numpy(dtype=np.float64) for ch in channels}
        run_arr = grp[config.RUN_STATUS_COL].to_numpy(dtype=np.float64) if has_run else None
        frozen_arr = grp["qf_any_frozen"].to_numpy(dtype=np.float64) if has_frozen else None

        ttf_arr = grp[config.TTF_COL].to_numpy() if has_ttf else None
        state_arr = grp[config.STATE_COL].to_numpy() if has_state else None
        outcome_arr = grp[config.OUTCOME_COL].to_numpy() if has_outcome else None
        fault_type_arr = grp[config.FAULT_TYPE_COL].to_numpy() if has_fault_type else None
        event_id_arr = grp[config.EVENT_ID_COL].to_numpy() if has_event_id else None

        for end_idx in range(window, n + 1, step):
            start_idx = end_idx - window
            long_start = max(0, end_idx - long_window)
            last_i = end_idx - 1

            # Skip windows where pump is mostly stopped (<20% running)
            if run_arr is not None and float(run_arr[start_idx:end_idx].mean()) < 0.2:
                continue

            row: dict = {
                config.ASSET_COL: pump_id,
                "window_end": ts_arr[last_i],
            }
            if has_ttf:
                row[config.TTF_COL] = ttf_arr[last_i]
            if has_state:
                row[config.STATE_COL] = state_arr[last_i]
            if has_outcome:
                row[config.OUTCOME_COL] = outcome_arr[last_i]
            if has_fault_type:
                row[config.FAULT_TYPE_COL] = fault_type_arr[last_i]
            if has_event_id:
                row[config.EVENT_ID_COL] = event_id_arr[last_i]

            for ch in channels:
                arr = ch_arrays[ch][start_idx:end_idx]
                valid = arr[~np.isnan(arr)]
                base_med, base_std = baseline_stats[ch]
                if len(valid) == 0:
                    w_mean = base_med
                    w_std = 0.0
                    w_min = base_med
                    w_max = base_med
                    w_q90 = base_med
                    w_slope = 0.0
                    recent_delta = 0.0
                else:
                    w_mean = float(np.mean(valid))
                    w_std = float(np.std(valid))
                    w_min = float(np.min(valid))
                    w_max = float(np.max(valid))
                    w_q90 = float(np.percentile(valid, 90))
                    w_slope = _linear_slope(arr)
                    rec_arr = arr[-min(recent, len(arr)) :]
                    rec_valid = rec_arr[~np.isnan(rec_arr)]
                    rec_mean = float(np.mean(rec_valid)) if len(rec_valid) else w_mean
                    recent_delta = rec_mean - w_mean

                l_arr = ch_arrays[ch][long_start:end_idx]
                l_valid = l_arr[~np.isnan(l_arr)]
                long_mean = float(np.mean(l_valid)) if len(l_valid) else w_mean

                row[f"{ch}__mean"] = w_mean
                row[f"{ch}__std"] = w_std
                row[f"{ch}__min"] = w_min
                row[f"{ch}__max"] = w_max
                row[f"{ch}__q90"] = w_q90
                row[f"{ch}__slope"] = w_slope
                row[f"{ch}__recent_delta"] = recent_delta
                row[f"{ch}__long_delta"] = w_mean - long_mean
                row[f"{ch}__base_z"] = (w_mean - base_med) / base_std
                row[f"{ch}__missing_frac"] = float(np.isnan(arr).mean())

            if run_arr is not None:
                row["ops__running_frac"] = float(run_arr[start_idx:end_idx].mean())
            if frozen_arr is not None:
                row["ops__frozen_frac"] = float(frozen_arr[start_idx:end_idx].mean())

            rows.append(row)

    windows_df = pd.DataFrame(rows)
    windows_df.attrs["sensor_cols"] = base_sensors
    windows_df.attrs["phys_cols"] = phys_cols
    windows_df.attrs["dataset"] = readings.attrs.get("dataset", "unknown")
    return windows_df


def compute_window_features_from_buffer(
    buffer_df: pd.DataFrame,
    sensor_cols: list[str],
    baseline_stats: dict[str, tuple[float, float]] | None = None,
    window: int = config.WINDOW,
    recent: int = config.RECENT,
    long_window: int = config.LONG_WINDOW,
    include_physics: bool = True,
) -> dict[str, float]:
    """Online streaming helper: compute exact same feature vector from a rolling pump buffer.

    Pass the pump's stored `baseline_stats`. Without them the baseline is taken from the
    buffer itself, which only matches training if the buffer starts at the pump's first
    reading and spans the full baseline period.
    """
    df = buffer_df.sort_values(config.TIMESTAMP_COL)
    phys_cols: list[str] = []
    if include_physics:
        df, phys_cols = _add_physics_channels(df)

    channels = [c for c in sensor_cols if c in df.columns] + phys_cols
    if baseline_stats is None:
        baseline_stats = compute_baseline_stats(df, channels, config.BASELINE_HOURS)

    win_slice = df.iloc[-min(window, len(df)) :]
    long_slice = df.iloc[-min(long_window, len(df)) :]
    return extract_window_row(win_slice, long_slice, channels, baseline_stats, recent=recent)


def get_feature_cols(W: pd.DataFrame) -> list[str]:
    """Return strictly validated feature columns (Preserving Parinitha's leakage check)."""
    feature_columns = [col for col in W.columns if "__" in col]
    leaked = [
        col
        for col in feature_columns
        if col.startswith(config.LABEL_PREFIX) or col in config.TARGET_COLS
    ]
    if leaked:
        raise ValueError(f"Answer/target columns leaked into features: {leaked}")
    return feature_columns


def make_sequences_for_dl(
    readings: pd.DataFrame,
    windows_df: pd.DataFrame,
    sensor_cols: list[str],
    seq_len: int = config.WINDOW,
) -> np.ndarray:
    """Build (N_windows, seq_len, N_sensors) tensor aligned 1-to-1 with `windows_df` for PyTorch DL."""
    n_win = len(windows_df)
    n_ch = len(sensor_cols)
    seqs = np.zeros((n_win, seq_len, n_ch), dtype=np.float32)

    # Index readings per pump for O(1) lookup by timestamp
    pump_lookup: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}
    for pump_id, grp in readings.groupby(config.ASSET_COL, sort=False):
        grp = grp.sort_values(config.TIMESTAMP_COL)
        vals = grp[sensor_cols].ffill().bfill().fillna(0.0).to_numpy(dtype=np.float32)
        pump_lookup[str(pump_id)] = (pd.DatetimeIndex(grp[config.TIMESTAMP_COL]), vals)

    for i, (pump_id, w_end) in enumerate(
        zip(windows_df[config.ASSET_COL].astype(str), pd.to_datetime(windows_df["window_end"]))
    ):
        ts_index, vals = pump_lookup[pump_id]
        pos = int(ts_index.searchsorted(w_end, side="right"))
        start = max(0, pos - seq_len)
        chunk = vals[start:pos]
        if len(chunk) == seq_len:
            seqs[i] = chunk
        elif len(chunk) > 0:
            seqs[i, seq_len - len(chunk) :] = chunk
    return seqs
