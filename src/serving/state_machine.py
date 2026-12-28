"""Operational Alert State Machine with k-consecutive persistence & acknowledgement.

States: NORMAL -> WATCH -> WARNING -> ALERT
Preserves Parinitha's 4-state operational model and adds hysteresis/persistence
to suppress transient single-window false alarms.

Offline evaluation applies persistence to windows `config.STEP` minutes apart, while live
ticks arrive every minute. Passing `timestamp` makes the live state advance at that same
cadence, so k=2 means the same thing in both places.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import pandas as pd

from src import config


@dataclass
class PumpAlertState:
    asset_id: str
    state: str = "NORMAL"
    consecutive_high: int = 0
    last_risk: float = 0.0
    threshold: float = 0.5
    acknowledged: bool = False
    acknowledged_by: str | None = None
    last_updated_utc: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class AlertStateManager:
    """Maintains per-pump alert states across streaming and batch requests."""

    def __init__(self, persistence_k: int = 2, step_min: float = config.STEP):
        self.persistence_k = max(1, int(persistence_k))
        self.step_min = float(step_min)
        self._last_eval: dict[str, pd.Timestamp] = {}
        self._states: dict[str, PumpAlertState] = {}

    def get(self, asset_id: str) -> PumpAlertState:
        if asset_id not in self._states:
            self._states[asset_id] = PumpAlertState(asset_id=asset_id)
        return self._states[asset_id]

    def reset(self, asset_id: str) -> None:
        self._states.pop(asset_id, None)
        self._last_eval.pop(asset_id, None)

    def _is_due(self, asset_id: str, timestamp) -> bool:
        """True when a full evaluation step has passed since the state last advanced."""
        if timestamp is None:
            return True
        ts = pd.to_datetime(timestamp, utc=True)
        last = self._last_eval.get(asset_id)
        if last is not None and 0 <= (ts - last).total_seconds() < self.step_min * 60.0:
            return False
        self._last_eval[asset_id] = ts
        return True

    def update(self, asset_id: str, risk: float, threshold: float, timestamp=None) -> PumpAlertState:
        """Record the latest risk; advance the alert state only once per evaluation step."""
        st = self.get(asset_id)
        st.last_risk = round(float(risk), 4)
        st.threshold = round(float(threshold), 4)
        st.last_updated_utc = datetime.now(timezone.utc).isoformat()

        if not self._is_due(asset_id, timestamp):
            return st

        watch_thr = threshold * 0.55
        warn_thr = threshold * 0.85

        if risk >= threshold:
            st.consecutive_high += 1
            if st.consecutive_high >= self.persistence_k:
                if st.state != "ALERT":
                    st.acknowledged = False
                    st.acknowledged_by = None
                st.state = "ALERT"
            else:
                st.state = "WARNING"
        elif risk >= warn_thr:
            st.consecutive_high = 0  # any window below threshold breaks the streak, as offline
            st.state = "WARNING"
        elif risk >= watch_thr:
            st.consecutive_high = 0
            st.state = "WATCH"
        else:
            st.consecutive_high = 0
            st.state = "NORMAL"
            st.acknowledged = False
            st.acknowledged_by = None

        return st

    def acknowledge(self, asset_id: str, operator: str = "maintenance_engineer") -> PumpAlertState:
        st = self.get(asset_id)
        st.acknowledged = True
        st.acknowledged_by = operator
        st.last_updated_utc = datetime.now(timezone.utc).isoformat()
        return st

    def all_states(self) -> dict[str, dict]:
        return {k: v.to_dict() for k, v in self._states.items()}
