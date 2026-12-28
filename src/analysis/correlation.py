"""Sensor correlation establishment, lagged precursor discovery, and Granger causality.

Directly establishes quantitative physical relationships for each failure mode:
  1. Pearson & Spearman correlation matrices (Normal vs. Fault regime shift)
  2. Variance Inflation Factor (VIF) multicollinearity diagnostics
  3. Lagged Cross-Correlation (CCF) identifying exact precursor lead times (minutes)
  4. Granger Causality F-test (whether sensor X statistically forecasts failure risk)
  5. Mutual Information (capturing non-linear failure signatures like FM-06 Blockage)
  6. Site Sensor-Profile Readiness (`full` vs `core_6` vs `site_flow_only`)

CLI:
    python -m src.analysis.correlation --dataset FM-01_cavitation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from src import config
from src.data.schemas import load_dataset, validate_and_flag_quality


def compute_vif(df: pd.DataFrame, sensor_cols: list[str]) -> dict[str, float]:
    """Compute Variance Inflation Factor for each sensor via OLS R^2."""
    clean = df[sensor_cols].dropna()
    if len(clean) < 50 or len(sensor_cols) < 2:
        return {c: 1.0 for c in sensor_cols}

    X = clean.to_numpy(dtype=np.float64)
    # Standardize for numerical stability
    stds = np.std(X, axis=0)
    valid_mask = stds > 1e-12
    X_std = np.zeros_like(X)
    X_std[:, valid_mask] = (X[:, valid_mask] - np.mean(X[:, valid_mask], axis=0)) / stds[valid_mask]

    vifs: dict[str, float] = {}
    for i, col in enumerate(sensor_cols):
        if not valid_mask[i]:
            vifs[col] = 1.0
            continue
        y = X_std[:, i]
        others = np.delete(X_std, i, axis=1)
        coef, _, _, _ = np.linalg.lstsq(others, y, rcond=None)
        y_hat = others @ coef
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
        vif = 1.0 / max(1.0 - min(r2, 0.9999), 1e-4)
        vifs[col] = round(float(vif), 3)
    return vifs


def compute_lagged_ccf(
    df: pd.DataFrame,
    sensor_cols: list[str],
    max_lag_min: int = 120,
    lag_step: int = 5,
) -> dict[str, dict]:
    """Compute lagged cross-correlation between sensor(t - lag) and fault_proximity(t).

    Positive optimal lag L means sensor changes L minutes BEFORE peak fault severity.
    """
    # Construct continuous failure-proximity signal (0 = normal, ramping to 1 at failure)
    if config.TTF_COL in df.columns:
        ttf = df[config.TTF_COL].astype(float).to_numpy()
        proximity = np.where(np.isnan(ttf), 0.0, 1.0 / (1.0 + ttf / 60.0))
    elif config.STATE_COL in df.columns:
        proximity = (df[config.STATE_COL] == "fault").astype(np.float64).to_numpy()
    else:
        return {}

    lags = list(range(0, max_lag_min + 1, lag_step))
    results: dict[str, dict] = {}

    # Compute on first pump with failures (or concatenated by pump without crossing boundaries)
    pump_groups = [
        (pid, grp.reset_index(drop=True))
        for pid, grp in df.groupby(config.ASSET_COL, sort=True)
    ]

    for col in sensor_cols:
        lag_corrs: dict[int, float] = {}
        for lag in lags:
            xs, ys = [], []
            for _, grp in pump_groups:
                vals = grp[col].astype(float).to_numpy()
                if config.TTF_COL in grp.columns:
                    g_ttf = grp[config.TTF_COL].astype(float).to_numpy()
                    g_prox = np.where(np.isnan(g_ttf), 0.0, 1.0 / (1.0 + g_ttf / 60.0))
                else:
                    g_prox = (grp[config.STATE_COL] == "fault").astype(np.float64).to_numpy()

                if lag == 0:
                    x_seg, y_seg = vals, g_prox
                elif len(vals) > lag:
                    x_seg, y_seg = vals[:-lag], g_prox[lag:]
                else:
                    continue
                valid = ~np.isnan(x_seg)
                xs.append(x_seg[valid])
                ys.append(y_seg[valid])

            if not xs:
                lag_corrs[lag] = 0.0
                continue
            x_all = np.concatenate(xs)
            y_all = np.concatenate(ys)
            if np.std(x_all) < 1e-12 or np.std(y_all) < 1e-12:
                lag_corrs[lag] = 0.0
            else:
                corr = float(np.corrcoef(x_all, y_all)[0, 1])
                lag_corrs[lag] = round(0.0 if np.isnan(corr) else corr, 4)

        best_lag = max(lag_corrs, key=lambda k: abs(lag_corrs[k]))
        best_corr = lag_corrs[best_lag]
        # Earliest lag with meaningful signal (|r| >= 0.15)
        precursor_lags = [k for k, v in lag_corrs.items() if abs(v) >= 0.15]
        max_lead_min = max(precursor_lags) if precursor_lags else 0

        results[col] = {
            "corr_at_lag_0": lag_corrs.get(0, 0.0),
            "best_lag_min": int(best_lag),
            "best_corr": float(best_corr),
            "max_detectable_lead_min": int(max_lead_min),
            "direction": "increase" if best_corr > 0.05 else ("decrease" if best_corr < -0.05 else "weak"),
            "lag_curve": lag_corrs,
        }
    return results


def _granger_f_test(x: np.ndarray, y: np.ndarray, max_lag: int = 10) -> tuple[float, float]:
    """Exact OLS F-test for Granger causality: does past X improve forecasting Y?"""
    n = len(y)
    if n <= 3 * max_lag + 10:
        return 0.0, 1.0

    # Downsample slightly if series is very long to keep test crisp & fast
    y_target = y[max_lag:]
    n_obs = len(y_target)

    # Restricted model: Y_t ~ const + Y_{t-1..t-p}
    y_lags = np.column_stack([y[max_lag - k : n - k] for k in range(1, max_lag + 1)])
    X_r = np.column_stack([np.ones(n_obs), y_lags])

    # Unrestricted model: Y_t ~ const + Y_{t-1..t-p} + X_{t-1..t-p}
    x_lags = np.column_stack([x[max_lag - k : n - k] for k in range(1, max_lag + 1)])
    X_u = np.column_stack([X_r, x_lags])

    b_r, _, _, _ = np.linalg.lstsq(X_r, y_target, rcond=None)
    b_u, _, _, _ = np.linalg.lstsq(X_u, y_target, rcond=None)

    rss_r = float(np.sum((y_target - X_r @ b_r) ** 2))
    rss_u = float(np.sum((y_target - X_u @ b_u) ** 2))

    df1 = max_lag
    df2 = max(1, n_obs - X_u.shape[1])
    if rss_u <= 1e-12 or rss_r <= rss_u:
        return 0.0, 1.0

    f_stat = ((rss_r - rss_u) / df1) / (rss_u / df2)
    p_val = float(1.0 - stats.f.cdf(f_stat, df1, df2))
    return round(float(f_stat), 3), float(p_val)


def compute_granger_causality(
    df: pd.DataFrame,
    sensor_cols: list[str],
    resample_min: int = 5,
    max_lag_steps: int = 6,
) -> dict[str, dict]:
    """Test whether each sensor Granger-causes failure proximity (lag up to 30 min)."""
    # Use first pump with fault events to preserve clean contiguous time ordering
    chosen_grp = None
    for _, grp in df.groupby(config.ASSET_COL, sort=True):
        if config.STATE_COL in grp.columns and (grp[config.STATE_COL] == "fault").any():
            chosen_grp = grp.copy()
            break
    if chosen_grp is None:
        return {}

    chosen_grp = chosen_grp.sort_values(config.TIMESTAMP_COL).set_index(config.TIMESTAMP_COL)
    if config.TTF_COL in chosen_grp.columns:
        ttf = chosen_grp[config.TTF_COL].astype(float)
        chosen_grp["_prox"] = np.where(ttf.isna(), 0.0, 1.0 / (1.0 + ttf / 60.0))
    else:
        chosen_grp["_prox"] = (chosen_grp[config.STATE_COL] == "fault").astype(float)

    sub = chosen_grp[sensor_cols + ["_prox"]].resample(f"{resample_min}min").mean().interpolate().bfill().ffill()
    y = sub["_prox"].to_numpy(dtype=np.float64)

    out: dict[str, dict] = {}
    for col in sensor_cols:
        x = sub[col].to_numpy(dtype=np.float64)
        # First-difference x for approximate stationarity
        dx = np.diff(x, prepend=x[0])
        f_stat, p_val = _granger_f_test(dx, y, max_lag=max_lag_steps)
        out[col] = {
            "f_stat": f_stat,
            "p_value": round(p_val, 6),
            "granger_causes_failure": bool(p_val < 0.01 and f_stat > 2.0),
            "horizon_tested_min": resample_min * max_lag_steps,
        }
    return out


def run_correlation_analysis(
    dataset_name: str,
    save_artifacts: bool = True,
    output_dir: Path | None = None,
) -> dict:
    """Run full correlation, VIF, lagged CCF, Granger causality, and MI analysis."""
    df = load_dataset(dataset_name)
    df, quality = validate_and_flag_quality(df)
    sensor_cols = quality.sensor_cols

    running = df[~df["qf_stopped"]].copy()
    normal_df = running[running[config.STATE_COL] == "normal"] if config.STATE_COL in running.columns else running
    fault_df = running[running[config.STATE_COL] == "fault"] if config.STATE_COL in running.columns else pd.DataFrame()

    # 1. Regime correlation matrices (Normal vs Fault)
    corr_normal = normal_df[sensor_cols].corr(method="spearman").fillna(0.0).round(4)
    corr_fault = (
        fault_df[sensor_cols].corr(method="spearman").fillna(0.0).round(4)
        if len(fault_df) >= 30
        else corr_normal.copy()
    )
    corr_shift = (corr_fault - corr_normal).round(4)

    # Top regime-shifting sensor pairs (strong physical diagnostic!)
    pair_shifts = []
    for i, c1 in enumerate(sensor_cols):
        for c2 in sensor_cols[i + 1 :]:
            delta = float(corr_shift.loc[c1, c2])
            pair_shifts.append(
                {
                    "sensor_a": c1,
                    "sensor_b": c2,
                    "normal_corr": float(corr_normal.loc[c1, c2]),
                    "fault_corr": float(corr_fault.loc[c1, c2]),
                    "abs_shift": round(abs(delta), 4),
                }
            )
    pair_shifts.sort(key=lambda d: d["abs_shift"], reverse=True)

    # 2. VIF multicollinearity
    vifs = compute_vif(running, sensor_cols)

    # 3. Lagged CCF
    lagged_ccf = compute_lagged_ccf(running, sensor_cols)

    # 4. Granger causality
    granger = compute_granger_causality(running, sensor_cols)

    # 5. Non-linear Mutual Information against fault indicator
    mi_scores: dict[str, float] = {}
    if config.STATE_COL in running.columns and (running[config.STATE_COL] == "fault").any():
        sample = running[sensor_cols + [config.STATE_COL]].dropna()
        if len(sample) > 15000:
            sample = sample.sample(15000, random_state=config.RANDOM_STATE)
        y_bin = (sample[config.STATE_COL] == "fault").astype(int).to_numpy()
        X_mat = sample[sensor_cols].to_numpy(dtype=np.float64)
        mi = mutual_info_classif(X_mat, y_bin, random_state=config.RANDOM_STATE)
        mi_scores = {c: round(float(v), 5) for c, v in zip(sensor_cols, mi)}

    # 6. Site sensor-profile readiness (Full vs Core-6 vs Site Flow-Only)
    profile_readiness: dict[str, dict] = {}
    total_mi = sum(mi_scores.values()) + 1e-12
    for prof_name, prof_cols in config.SENSOR_PROFILES.items():
        present = [c for c in prof_cols if c in sensor_cols]
        prof_mi = sum(mi_scores.get(c, 0.0) for c in present)
        prof_max_corr = max((abs(lagged_ccf.get(c, {}).get("best_corr", 0.0)) for c in present), default=0.0)
        profile_readiness[prof_name] = {
            "sensors": present,
            "information_coverage_pct": round(100.0 * prof_mi / total_mi, 1),
            "peak_sensor_corr": round(float(prof_max_corr), 4),
            "feasible_for_prediction": bool(prof_max_corr >= 0.15 or (prof_mi / total_mi) >= 0.20),
        }

    report = {
        "dataset": dataset_name,
        "n_rows": len(df),
        "sensor_cols": sensor_cols,
        "data_quality": quality.to_dict(),
        "vif": vifs,
        "high_multicollinearity_sensors": [k for k, v in vifs.items() if v > 10.0],
        "top_regime_correlation_shifts": pair_shifts[:8],
        "lagged_ccf": lagged_ccf,
        "granger_causality": granger,
        "mutual_information": mi_scores,
        "sensor_profile_readiness": profile_readiness,
    }

    if save_artifacts:
        out_dir = output_dir or config.REPORTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        json_path = out_dir / f"{dataset_name}_correlation.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        _write_markdown_report(report, out_dir / f"{dataset_name}_correlation.md")
        _plot_correlation_dashboard(
            dataset_name=dataset_name,
            corr_shift=corr_shift,
            lagged_ccf=lagged_ccf,
            mi_scores=mi_scores,
            out_path=out_dir / f"{dataset_name}_correlation.png",
        )
        print(f"[correlation] Saved JSON, MD & PNG reports for {dataset_name} -> {out_dir}")

    return report


def _write_markdown_report(report: dict, path: Path) -> None:
    lines = [
        f"# Sensor Correlation & Causality Report — `{report['dataset']}`",
        "",
        "## 1. Precursor Lead-Time, Mutual Information & Granger Causality",
        "| Sensor | Peak Lagged Corr | Optimal Lag (min) | Max Lead (min) | Direction | Mutual Info | Granger p-val | VIF |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for s in report["sensor_cols"]:
        c = report["lagged_ccf"].get(s, {})
        g = report["granger_causality"].get(s, {})
        mi = report["mutual_information"].get(s, 0.0)
        vif = report["vif"].get(s, 1.0)
        lines.append(
            f"| `{s}` | {c.get('best_corr', 0.0):+.3f} | {c.get('best_lag_min', 0)} | "
            f"{c.get('max_detectable_lead_min', 0)} | {c.get('direction', 'weak')} | "
            f"{mi:.4f} | {g.get('p_value', 1.0):.4g} | {vif:.2f} |"
        )

    lines += [
        "",
        "## 2. Top Sensor-Pair Correlation Shifts (Normal vs. Fault Regime)",
        "| Sensor Pair | Normal Spearman | Fault Spearman | Abs Shift |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for p in report["top_regime_correlation_shifts"][:6]:
        lines.append(
            f"| `{p['sensor_a']}` ↔ `{p['sensor_b']}` | {p['normal_corr']:+.3f} | "
            f"{p['fault_corr']:+.3f} | {p['abs_shift']:.3f} |"
        )

    lines += [
        "",
        "## 3. Programmed Site Sensor-Profile Feasibility",
        "| Profile | Sensors | Info Coverage (%) | Peak Sensor Corr | Feasible? |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for prof, info in report["sensor_profile_readiness"].items():
        lines.append(
            f"| `{prof}` | {', '.join(info['sensors'])} | {info['information_coverage_pct']}% | "
            f"{info['peak_sensor_corr']:.3f} | {'YES' if info['feasible_for_prediction'] else 'LIMITED (Needs Vibration/Temp)'} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_correlation_dashboard(
    dataset_name: str,
    corr_shift: pd.DataFrame,
    lagged_ccf: dict[str, dict],
    mi_scores: dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.suptitle(f"Correlation & Precursor Establishment — {dataset_name}", fontsize=13, fontweight="bold")

    # Panel 1: Correlation shift heatmap (Fault - Normal)
    ax = axes[0]
    im = ax.imshow(corr_shift.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(corr_shift.columns)))
    ax.set_yticks(range(len(corr_shift.index)))
    ax.set_xticklabels(corr_shift.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr_shift.index, fontsize=8)
    ax.set_title("Regime Correlation Shift (Fault - Normal)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 2: Peak lagged correlation & lead time
    ax = axes[1]
    sensors = list(lagged_ccf.keys())
    corrs = [lagged_ccf[s]["best_corr"] for s in sensors]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in corrs]
    y_pos = np.arange(len(sensors))
    ax.barh(y_pos, corrs, color=colors, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sensors, fontsize=8)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlim(-1.0, 1.0)
    ax.set_title("Peak Lagged Sensor Correlation to Failure")
    ax.set_xlabel("Correlation r")

    # Panel 3: Non-linear Mutual Information
    ax = axes[2]
    mi_items = sorted(mi_scores.items(), key=lambda kv: kv[1])
    if mi_items:
        m_names, m_vals = zip(*mi_items)
        ax.barh(range(len(m_names)), m_vals, color="#0f766e", alpha=0.85)
        ax.set_yticks(range(len(m_names)))
        ax.set_yticklabels(m_names, fontsize=8)
    ax.set_title("Mutual Information (Non-Linear Signal)")
    ax.set_xlabel("MI Score")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run correlation and causality establishment.")
    parser.add_argument("--dataset", default=config.DEFAULT_DATASET)
    args = parser.parse_args()
    run_correlation_analysis(args.dataset)


if __name__ == "__main__":
    main()
