"""Event-level predictive maintenance evaluation, persistence filtering & timeline plotting.

Directly scores operational value beyond window F1:
  - Real failures caught & % warned >= 30 min ahead
  - Average & median warning lead time (minutes)
  - False alarm episodes per pump per week
  - Operational Event F1 / F2 score
  - k-consecutive window persistence filter (reducing transient single-window spikes)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config


def apply_persistence(predictions_df: pd.DataFrame, persistence_k: int = 1) -> pd.DataFrame:
    """Require `persistence_k` consecutive raw alarms per pump before raising operational alarm."""
    out = predictions_df.copy()
    if persistence_k <= 1:
        out["op_alarm"] = out["alarm"].astype(bool)
        return out

    op_alarms = np.zeros(len(out), dtype=bool)
    for _, idx in out.groupby(config.ASSET_COL, sort=False).groups.items():
        raw = out.loc[idx, "alarm"].astype(int).to_numpy()
        streak = 0
        res = np.zeros(len(raw), dtype=bool)
        for i, val in enumerate(raw):
            streak = streak + 1 if val else 0
            if streak >= persistence_k:
                res[i] = True
        op_alarms[idx] = res
    out["op_alarm"] = op_alarms
    return out


def score_events(
    predictions_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
    horizon: int = config.HORIZON,
    persistence_k: int = config.PERSISTENCE_K,
    min_lead_min: int = config.MIN_WARNING_LEAD_MIN,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Evaluate predictions failure-by-failure and compute false alarms per pump-week."""
    df = apply_persistence(predictions_df, persistence_k=persistence_k)
    df["window_end"] = pd.to_datetime(df["window_end"])

    if events_df is None or len(events_df) == 0:
        return pd.DataFrame(), {"failures_total": 0, "failures_caught": 0}, df

    ev = events_df.copy()
    ev["fault_start"] = pd.to_datetime(ev["fault_start"])
    ev["event_end"] = pd.to_datetime(ev["event_end"])

    # Only score events on pumps present in predictions_df
    pred_pumps = set(df[config.ASSET_COL].astype(str).unique())
    ev = ev[ev[config.ASSET_COL].astype(str).isin(pred_pumps)].copy()
    failed_events = ev[ev["gt_outcome"] == "failed"].copy()

    event_rows: list[dict] = []
    # Track timestamps belonging to ANY fault event so early/developing fault alarms aren't penalized as false alarms
    in_any_fault_mask = np.zeros(len(df), dtype=bool)
    for _, row in ev.iterrows():
        m = (
            (df[config.ASSET_COL].astype(str) == str(row[config.ASSET_COL]))
            & (df["window_end"] >= row["fault_start"])
            & (df["window_end"] <= row["event_end"])
        )
        in_any_fault_mask |= m.to_numpy()

    for _, row in failed_events.iterrows():
        p_id = str(row[config.ASSET_COL])
        f_start = row["fault_start"]
        f_end = row["event_end"]

        sub = df[
            (df[config.ASSET_COL].astype(str) == p_id)
            & (df["window_end"] >= f_start)
            & (df["window_end"] <= f_end)
            & (df["op_alarm"])
        ]
        if len(sub) > 0:
            first_alarm = sub["window_end"].min()
            lead_min = float((f_end - first_alarm).total_seconds() / 60.0)
            caught = True
            warned_early = lead_min >= float(min_lead_min)
        else:
            first_alarm = pd.NaT
            lead_min = 0.0
            caught = False
            warned_early = False

        event_rows.append(
            {
                "asset_id": p_id,
                "gt_event_id": row["gt_event_id"],
                "gt_fault_type": row.get("gt_fault_type", "unknown"),
                "fault_start": f_start,
                "event_end": f_end,
                "caught": caught,
                "warned_30m_plus": warned_early,
                "lead_time_min": round(lead_min, 1),
                "first_alarm": first_alarm,
            }
        )

    event_table = pd.DataFrame(event_rows)

    # Count distinct false alarm episodes outside any fault window (cooldown 60 min)
    fa_episodes = 0
    total_pump_weeks = 0.0
    for p_id, grp in df.groupby(config.ASSET_COL, sort=True):
        grp = grp.sort_values("window_end")
        span_days = max((grp["window_end"].max() - grp["window_end"].min()).total_seconds() / 86400.0, 1.0)
        total_pump_weeks += span_days / 7.0

        grp_mask = ~in_any_fault_mask[grp.index]
        fa_times = grp.loc[grp_mask & grp["op_alarm"], "window_end"].tolist()
        last_ep = None
        for ts in fa_times:
            if last_ep is None or (ts - last_ep).total_seconds() >= 3600.0:
                fa_episodes += 1
                last_ep = ts

    n_total = len(event_table)
    n_caught = int(event_table["caught"].sum()) if n_total else 0
    n_early = int(event_table["warned_30m_plus"].sum()) if n_total else 0
    caught_leads = event_table.loc[event_table["caught"], "lead_time_min"] if n_caught else pd.Series(dtype=float)

    ev_prec = n_caught / max(n_caught + fa_episodes, 1)
    ev_rec = n_caught / max(n_total, 1)
    ev_f1 = 2 * ev_prec * ev_rec / max(ev_prec + ev_rec, 1e-12)
    ev_f2 = 5 * ev_prec * ev_rec / max(4 * ev_prec + ev_rec, 1e-12)

    summary = {
        "horizon_min": int(horizon),
        "persistence_k": int(persistence_k),
        "failures_total": int(n_total),
        "failures_caught": int(n_caught),
        "caught_rate": round(float(n_caught / max(n_total, 1)), 4),
        "warned_30m_plus": int(n_early),
        "warned_30m_rate": round(float(n_early / max(n_total, 1)), 4),
        "avg_warning_min": round(float(caught_leads.mean()), 1) if len(caught_leads) else 0.0,
        "median_warning_min": round(float(caught_leads.median()), 1) if len(caught_leads) else 0.0,
        "false_alarm_episodes": int(fa_episodes),
        "false_alarms_per_pump_week": round(float(fa_episodes / max(total_pump_weeks, 1e-6)), 4),
        "event_precision": round(float(ev_prec), 4),
        "event_recall": round(float(ev_rec), 4),
        "event_f1": round(float(ev_f1), 4),
        "event_f2": round(float(ev_f2), 4),
    }
    return event_table, summary, df


def plot_timeline(
    scored_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
    run_name: str,
    horizon: int,
    out_path: Path,
    max_pumps: int = 4,
) -> None:
    """Plot risk timelines, calibrated thresholds, alarms, and ground-truth failure bands."""
    pumps = sorted(scored_df[config.ASSET_COL].astype(str).unique())[:max_pumps]
    if not pumps:
        return

    fig, axes = plt.subplots(len(pumps), 1, figsize=(14, 3.0 * len(pumps)), sharex=False)
    if len(pumps) == 1:
        axes = [axes]

    fig.suptitle(f"Pump Risk Timeline — {run_name} (horizon={horizon} min)", fontsize=12, fontweight="bold")

    for ax, p_id in zip(axes, pumps):
        sub = scored_df[scored_df[config.ASSET_COL].astype(str) == p_id].sort_values("window_end")
        ax.plot(sub["window_end"], sub["risk"], color="#1d4ed8", linewidth=1.1, label="Calibrated Risk")
        ax.plot(sub["window_end"], sub["threshold"], color="#dc2626", linestyle="--", linewidth=1.0, label="Threshold")

        alarms = sub[sub["op_alarm"]]
        if len(alarms):
            ax.scatter(alarms["window_end"], alarms["risk"], color="#dc2626", s=14, zorder=4, label="Alarm")

        if events_df is not None and len(events_df):
            p_ev = events_df[events_df[config.ASSET_COL].astype(str) == p_id]
            for _, er in p_ev.iterrows():
                color = "#fca5a5" if er["gt_outcome"] == "failed" else "#fde68a"
                ax.axvspan(pd.to_datetime(er["fault_start"]), pd.to_datetime(er["event_end"]), color=color, alpha=0.35)

        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(p_id, fontweight="bold")
        ax.grid(alpha=0.25)

    axes[0].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
