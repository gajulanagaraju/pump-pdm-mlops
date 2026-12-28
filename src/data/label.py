"""Target label generation for detection, horizon prediction, and RUL regression.

Preserves Parinitha's leakage-safe labeling conventions:
  - `detection`: 1 whenever a fault is active (`gt_state == 'fault'`)
  - `label`: 1 when a real failure (`gt_outcome == 'failed'`) will occur within `horizon` min
  - `exclude`: 1 for ambiguous prevented-fault windows within `horizon` min of intervention
  - `rul_min`: capped continuous Time-to-Failure for survival/RUL regression on slow faults
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def add_label(W: pd.DataFrame, horizon: int = config.HORIZON, max_rul_cap: float = 1440.0) -> pd.DataFrame:
    """Attach `detection`, `label`, `exclude`, and `rul_min` columns to window table."""
    out = W.copy()

    if config.STATE_COL in out.columns:
        out["detection"] = (out[config.STATE_COL] == "fault").astype(np.int8)
    else:
        out["detection"] = np.zeros(len(out), dtype=np.int8)

    if config.TTF_COL in out.columns and config.OUTCOME_COL in out.columns:
        ttf = out[config.TTF_COL].astype(float)
        outcome = out[config.OUTCOME_COL].fillna("").astype(str)

        is_failed = outcome == "failed"
        is_prevented = outcome == "prevented"
        within_horizon = ttf.notna() & (ttf <= float(horizon)) & (ttf > 0.0)

        out["label"] = (is_failed & within_horizon).astype(np.int8)
        # Prevented events cannot be known to fail or not fail in the final horizon -> exclude
        out["exclude"] = (is_prevented & within_horizon).astype(np.int8)
        out["rul_min"] = np.where(is_failed & ttf.notna(), np.minimum(ttf, max_rul_cap), max_rul_cap).astype(np.float32)
    else:
        out["label"] = out["detection"].copy()
        out["exclude"] = np.zeros(len(out), dtype=np.int8)
        out["rul_min"] = np.full(len(out), max_rul_cap, dtype=np.float32)

    return out
