"""Production Data Drift, Sensor Quality Drift & Retraining Trigger Engine.

Computes per-sensor Population Stability Index (PSI), 2-sample KS test, Wasserstein
distance, and missingness/frozen drift comparing live or holdout telemetry against
the registered training reference baseline.

Also includes a synthetic drift injector for live stakeholder demonstrations
and optional push to the FastAPI `/v1/drift/update` Prometheus/WebSocket endpoint.

CLI:
    python -m src.monitoring.drift_monitor --dataset FM-01_cavitation --inject-drift --shift-pct 0.18
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.data.schemas import load_dataset, validate_and_flag_quality


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI): <0.10 stable, 0.10-0.20 moderate, >=0.20 severe drift."""
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) < 20 or len(cur) < 20:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.maximum(ref_counts / len(ref), 1e-4)
    cur_pct = np.maximum(cur_counts / len(cur), 1e-4)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi, 0.0), 4)


def inject_synthetic_drift(
    df: pd.DataFrame,
    sensors: list[str] | None = None,
    shift_pct: float = 0.18,
    extra_missing_rate: float = 0.04,
    seed: int = 99,
) -> pd.DataFrame:
    """Simulate real-world calibration drift, seasonal ambient shift, and sensor dropouts."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    targets = sensors or [c for c in ["suction_pressure", "flow", "ambient_temp", "vibration"] if c in out.columns]

    for col in targets:
        vals = out[col].astype(float).to_numpy()
        mean_abs = max(float(np.nanmean(np.abs(vals))), 0.1)
        vals = vals + shift_pct * mean_abs + rng.normal(0.0, 0.03 * mean_abs, len(vals))
        if extra_missing_rate > 0:
            drop = rng.random(len(vals)) < extra_missing_rate
            vals[drop] = np.nan
        out[col] = vals
    return out


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    sensor_cols: list[str],
    psi_threshold: float = 0.20,
    drift_share_threshold: float = 0.30,
) -> dict[str, Any]:
    """Compare live/current dataframe against training reference distribution."""
    sensor_results: dict[str, dict] = {}
    drifted_count = 0
    max_psi = 0.0

    for col in sensor_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref = reference_df[col].astype(float).to_numpy()
        cur = current_df[col].astype(float).to_numpy()
        ref_valid = ref[~np.isnan(ref)]
        cur_valid = cur[~np.isnan(cur)]

        psi = compute_psi(ref, cur)
        max_psi = max(max_psi, psi)

        if len(ref_valid) >= 20 and len(cur_valid) >= 20:
            ks_stat, ks_p = stats.ks_2samp(ref_valid, cur_valid)
            wass = float(stats.wasserstein_distance(ref_valid, cur_valid))
            ref_std = max(float(np.std(ref_valid)), 1e-4)
            z_shift = float((np.mean(cur_valid) - np.mean(ref_valid)) / ref_std)
        else:
            ks_stat, ks_p, wass, z_shift = 0.0, 1.0, 0.0, 0.0

        ref_miss = float(np.isnan(ref).mean())
        cur_miss = float(np.isnan(cur).mean())
        is_drifted = bool(psi >= psi_threshold or abs(z_shift) >= 1.5 or (cur_miss - ref_miss) >= 0.05)
        if is_drifted:
            drifted_count += 1

        sensor_results[col] = {
            "psi": psi,
            "ks_stat": round(float(ks_stat), 4),
            "ks_p_value": round(float(ks_p), 6),
            "wasserstein": round(wass, 4),
            "mean_shift_sigma": round(z_shift, 3),
            "ref_missing_rate": round(ref_miss, 4),
            "cur_missing_rate": round(cur_miss, 4),
            "drifted": is_drifted,
            "severity": "CRITICAL" if psi >= 0.25 else ("WARNING" if psi >= 0.10 else "OK"),
        }

    n_sensors = max(len(sensor_results), 1)
    drift_share = round(drifted_count / n_sensors, 4)
    drift_detected = bool(drift_share >= drift_share_threshold or max_psi >= 0.25)

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_reference_rows": len(reference_df),
        "n_current_rows": len(current_df),
        "drifted_sensor_count": drifted_count,
        "total_sensors": len(sensor_results),
        "dataset_drift_share": drift_share,
        "max_psi": round(max_psi, 4),
        "drift_detected": drift_detected,
        "retrain_recommended": drift_detected,
        "policy": {
            "psi_threshold": psi_threshold,
            "drift_share_threshold": drift_share_threshold,
        },
        "sensors": sensor_results,
    }


def _render_html_report(report: dict[str, Any], dataset: str) -> str:
    rows_html = ""
    for s, info in report["sensors"].items():
        color = "#ef4444" if info["drifted"] else "#10b981"
        rows_html += (
            f"<tr><td><code>{s}</code></td><td>{info['psi']:.4f}</td>"
            f"<td>{info['ks_stat']:.4f}</td><td>{info['wasserstein']:.4f}</td>"
            f"<td>{info['mean_shift_sigma']:+.2f}σ</td><td>{info['cur_missing_rate']:.2%}</td>"
            f"<td style='color:{color};font-weight:700'>{info['severity']}</td></tr>"
        )
    status_badge = "DRIFT DETECTED — RETRAIN RECOMMENDED" if report["drift_detected"] else "HEALTHY — NO SIGNIFICANT DRIFT"
    status_col = "#ef4444" if report["drift_detected"] else "#10b981"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Drift Report — {dataset}</title>
<style>body{{font-family:Inter,system-ui,sans-serif;background:#0b1220;color:#e2e8f0;padding:24px}}
table{{border-collapse:collapse;width:100%;margin-top:16px;background:#121c30}}
th,td{{padding:10px 12px;border:1px solid #1f2e4a;text-align:left;font-size:0.9rem}}
th{{background:#1e293b}}.pill{{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:700;background:{status_col}22;color:{status_col};border:1px solid {status_col}}}</style>
</head><body>
<h1>MLOps Sensor Drift Report — {dataset}</h1>
<div class="pill">{status_badge}</div>
<p style="color:#94a3b8;margin-top:10px">Evaluated: {report['evaluated_at_utc']} | Ref rows: {report['n_reference_rows']:,} | Current rows: {report['n_current_rows']:,} | Drifted sensors: {report['drifted_sensor_count']}/{report['total_sensors']} | Max PSI: {report['max_psi']:.4f}</p>
<table><thead><tr><th>Sensor</th><th>PSI</th><th>KS Stat</th><th>Wasserstein</th><th>Mean Shift</th><th>Missing Rate</th><th>Status</th></tr></thead>
<tbody>{rows_html}</tbody></table></body></html>"""


def run_drift_check(
    dataset: str = config.DEFAULT_DATASET,
    sensor_profile: str = "full",
    pump_id: str = "P-01",
    inject_drift: bool = False,
    shift_pct: float = 0.18,
    api_url: str | None = None,
) -> dict[str, Any]:
    """Load training reference + live holdout slice, evaluate drift, and persist reports."""
    ref_path = config.DRIFT_DIR / f"{dataset}_{sensor_profile}_reference.csv"
    full_df = load_dataset(dataset)
    sensor_cols = [c for c in config.SENSOR_PROFILES[sensor_profile] if c in full_df.columns]

    if ref_path.exists():
        ref_df = pd.read_csv(ref_path)
    else:
        ref_df = full_df[full_df[config.ASSET_COL].astype(str) != pump_id][sensor_cols].dropna()

    cur_df = full_df[full_df[config.ASSET_COL].astype(str) == pump_id].copy()
    if len(cur_df) == 0:
        cur_df = full_df.tail(5000).copy()
    else:
        cur_df = cur_df.tail(min(len(cur_df), 5000)).copy()

    if inject_drift:
        cur_df = inject_synthetic_drift(cur_df, shift_pct=shift_pct)

    cur_df, quality = validate_and_flag_quality(cur_df, sensor_cols=sensor_cols)
    report = evaluate_drift(ref_df, cur_df, sensor_cols=sensor_cols)
    report["dataset"] = dataset
    report["pump_id"] = pump_id
    report["injected_drift"] = inject_drift
    report["data_quality_warnings"] = quality.warnings

    json_path = config.DRIFT_DIR / f"{dataset}_{sensor_profile}_drift_report.json"
    html_path = config.DRIFT_DIR / f"{dataset}_{sensor_profile}_drift_report.html"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    html_path.write_text(_render_html_report(report, dataset), encoding="utf-8")

    print(
        f"[drift_monitor] {dataset} (pump={pump_id}, injected={inject_drift}) -> "
        f"drift_detected={report['drift_detected']} "
        f"({report['drifted_sensor_count']}/{report['total_sensors']} sensors, max_psi={report['max_psi']:.4f}) "
        f"-> {html_path.name}"
    )

    if api_url:
        try:
            import requests

            requests.post(f"{api_url.rstrip('/')}/v1/drift/update", json=report, timeout=5)
            print(f"[drift_monitor] Pushed drift telemetry to {api_url}")
        except Exception as exc:
            print(f"[drift_monitor] Could not push to {api_url}: {exc}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate sensor & prediction drift against reference baseline.")
    parser.add_argument("--dataset", default=config.DEFAULT_DATASET)
    parser.add_argument("--sensor-profile", default="full", choices=list(config.SENSOR_PROFILES.keys()))
    parser.add_argument("--pump", default="P-01")
    parser.add_argument("--inject-drift", action="store_true", help="Inject synthetic calibration/missingness drift")
    parser.add_argument("--shift-pct", type=float, default=0.18)
    parser.add_argument("--api-url", default=None, help="Optional FastAPI URL (e.g. http://localhost:8000)")
    args = parser.parse_args()

    run_drift_check(
        dataset=args.dataset,
        sensor_profile=args.sensor_profile,
        pump_id=args.pump,
        inject_drift=args.inject_drift,
        shift_pct=args.shift_pct,
        api_url=args.api_url,
    )


if __name__ == "__main__":
    main()
