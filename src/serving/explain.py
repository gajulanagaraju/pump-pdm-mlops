"""Per-alert Sensor Attribution (SHAP + Fast Fallback) & Failure-Mode Playbook Mapper.

Maps individual window features (`sensor__stat`) back to physical sensor channels,
identifies top drivers behind an alert, and matches against FM-01..FM-08 inspection
playbooks from `configs/fm_catalog.yaml`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src import config

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


def _unwrap_base_estimator(model: Any) -> Any:
    """Extract underlying sklearn/XGB estimator from PostHocCalibrator or Pipeline."""
    est = getattr(model, "base_estimator", model)
    if hasattr(est, "named_steps") and "model" in est.named_steps:
        return est.named_steps["model"]
    return est


def compute_sensor_attribution(
    model_bundle: dict[str, Any],
    feature_vector: dict[str, float],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute per-sensor contribution scores (%) and match likely failure mode."""
    feature_cols: list[str] = model_bundle["feature_cols"]
    sensor_cols: list[str] = model_bundle["sensor_cols"]
    model = model_bundle["model"]

    x = np.array([[float(feature_vector.get(c, 0.0)) for c in feature_cols]], dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0)

    feat_contribs: np.ndarray | None = None
    method_used = "zscore_importance"

    base_est = _unwrap_base_estimator(model)

    # 1. Use SHAP TreeExplainer when shap is installed and model is tree-based
    if HAS_SHAP and hasattr(base_est, "feature_importances_"):
        try:
            explainer = shap.TreeExplainer(base_est)
            sv = explainer.shap_values(x)
            if isinstance(sv, list):
                sv = sv[-1]
            arr = np.asarray(sv)
            if arr.ndim == 3:
                arr = arr[0, :, -1]
            else:
                arr = arr[0]
            feat_contribs = arr
            method_used = "shap_tree"
        except Exception:
            feat_contribs = None

    # 2. Fast exact fallback: model importance/coefficients weighted by standardized anomaly magnitude
    if feat_contribs is None:
        if hasattr(base_est, "feature_importances_"):
            weights = np.asarray(base_est.feature_importances_, dtype=np.float64)
        elif hasattr(base_est, "coef_"):
            weights = np.abs(np.asarray(base_est.coef_, dtype=np.float64).ravel())
        else:
            weights = np.ones(len(feature_cols), dtype=np.float64)

        # Weight by each feature's deviation (emphasizing base_z, slope, long_delta)
        dev = np.zeros(len(feature_cols), dtype=np.float64)
        for i, col in enumerate(feature_cols):
            val = float(x[0, i])
            if col.endswith("__base_z"):
                dev[i] = abs(val)
            elif col.endswith("__slope") or col.endswith("__recent_delta") or col.endswith("__long_delta"):
                dev[i] = abs(val) * 1.5
            else:
                dev[i] = 0.25
        feat_contribs = weights * (dev + 0.05)

    # Aggregate feature-level attributions back to raw physical sensors
    sensor_totals: dict[str, float] = {s: 0.0 for s in sensor_cols}
    sensor_directions: dict[str, str] = {}

    for col, contrib in zip(feature_cols, feat_contribs):
        raw_ch = col.split("__")[0]
        if raw_ch in sensor_totals:
            sensor_totals[raw_ch] += abs(float(contrib))
        elif raw_ch == "phys_head_delta":
            for s in ("discharge_pressure", "suction_pressure"):
                if s in sensor_totals:
                    sensor_totals[s] += 0.5 * abs(float(contrib))
        elif raw_ch == "phys_hyd_eff_proxy":
            for s in ("flow", "discharge_pressure", "motor_current"):
                if s in sensor_totals:
                    sensor_totals[s] += 0.33 * abs(float(contrib))
        elif raw_ch == "phys_flow_per_amp":
            for s in ("flow", "motor_current"):
                if s in sensor_totals:
                    sensor_totals[s] += 0.5 * abs(float(contrib))
        elif raw_ch == "phys_bearing_temp_rise" and "bearing_temp" in sensor_totals:
            sensor_totals["bearing_temp"] += abs(float(contrib))

    total_mass = sum(sensor_totals.values()) + 1e-12
    ranked = sorted(sensor_totals.items(), key=lambda kv: kv[1], reverse=True)

    attributions = []
    for sensor, val in ranked[:top_k]:
        z_val = float(feature_vector.get(f"{sensor}__base_z", 0.0))
        direction = "elevated" if z_val > 0.35 else ("depressed" if z_val < -0.35 else "fluctuating")
        sensor_directions[sensor] = direction
        attributions.append(
            {
                "sensor": sensor,
                "contribution_pct": round(100.0 * val / total_mass, 1),
                "baseline_z": round(z_val, 2),
                "direction": direction,
            }
        )

    # Match top contributing sensors against FM-01..FM-08 catalog
    catalog = config.load_fm_catalog().get("failure_modes", {})
    top_sensors = {a["sensor"] for a in attributions[:3] if a["contribution_pct"] >= 10.0}
    best_fm_key = model_bundle.get("dataset", "FM-01_cavitation")
    best_overlap = -1.0

    for fm_key, fm_info in catalog.items():
        prim = set(fm_info.get("primary_sensors", []))
        if not prim:
            continue
        overlap = len(top_sensors & prim) / max(len(prim), 1)
        # Small prior bonus for the model's trained failure mode if it's a single-FM model
        if fm_key == model_bundle.get("dataset"):
            overlap += 0.15
        if overlap > best_overlap:
            best_overlap = overlap
            best_fm_key = fm_key

    fm_meta = catalog.get(best_fm_key, {})
    return {
        "method": method_used,
        "top_sensors": attributions,
        "likely_failure_mode": {
            "key": best_fm_key,
            "code": fm_meta.get("code", "FM-XX"),
            "name": fm_meta.get("name", best_fm_key),
            "impacted_component": fm_meta.get("impacted_component", "Centrifugal Pump"),
            "inspection_playbook": fm_meta.get(
                "inspection_playbook",
                "Inspect primary contributing sensor channels and verify pump operating point.",
            ),
        },
    }
