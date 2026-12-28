"""Operational Alert State Machine with k-consecutive persistence & acknowledgement.

States: NORMAL -> WATCH -> WARNING -> ALERT
Preserves Parinitha's 4-state operational model and adds hysteresis/persistence
to suppress transient single-window false alarms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone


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

    def __init__(self, persistence_k: int = 2):
        self.persistence_k = max(1, int(persistence_k))
        self._states: dict[str, PumpAlertState] = {}

    def get(self, asset_id: str) -> PumpAlertState:
        if asset_id not in self._states:
            self._states[asset_id] = PumpAlertState(asset_id=asset_id)
        return self._states[asset_id]

    def update(self, asset_id: str, risk: float, threshold: float) -> PumpAlertState:
        st = self.get(asset_id)
        st.last_risk = round(float(risk), 4)
        st.threshold = round(float(threshold), 4)
        st.last_updated_utc = datetime.now(timezone.utc).isoformat()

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
            st.consecutive_high = max(0, st.consecutive_high - 1)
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
