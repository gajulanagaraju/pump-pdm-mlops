"""Choose which slice of a recorded pump history to replay as a live demo."""

from __future__ import annotations

import pandas as pd

from src import config

LEAD_IN_MIN = 90    # healthy minutes shown before the fault starts
TAIL_MIN = 10       # minutes shown after the failure


def plan_replay(
    pump_df: pd.DataFrame,
    events: pd.DataFrame | None,
    pump_id: str,
    max_ticks: int,
) -> tuple[int, bool]:
    """Return (start position, whether the slice contains a real failure).

    `pump_df` must hold one pump, sorted by time with a 0..n-1 index. Rows before the
    start position are the pump's history and should be used to seed its baseline.
    """
    if events is not None and len(events):
        failed = events[
            (events[config.ASSET_COL].astype(str) == pump_id) & (events["gt_outcome"] == "failed")
        ].sort_values("event_end")
        if len(failed):
            first = failed.iloc[0]
            ts = pump_df[config.TIMESTAMP_COL]
            fault_pos = int(ts.searchsorted(pd.to_datetime(first["fault_start"])))
            end_pos = int(ts.searchsorted(pd.to_datetime(first["event_end"])))
            # Long faults do not fit in max_ticks: start later so the failure is still shown.
            start = max(fault_pos - LEAD_IN_MIN, end_pos + TAIL_MIN - max_ticks, 0)
            return start, True

    # No failure to show: start once a full baseline is available, if the recording allows it.
    after_baseline = config.BASELINE_HOURS * 60 + config.LONG_WINDOW
    return max(0, min(after_baseline, len(pump_df) - max_ticks)), False
