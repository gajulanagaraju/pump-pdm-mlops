"""First real-data check: anomaly detection on the SKAB pump rig.

Reuses the project's feature engine and models with windows counted in seconds. Two splits:
  - `by_recording`: 5-fold, whole recordings held out. Optimistic, because most recordings are
    repeats of the same valve experiment on the same day.
  - `by_group`: train on two experiment groups, test on the third. Closer to meeting a fault
    type and operating point the model has not seen.

Alarm thresholds come from inner cross-validation on training recordings, never test ones.

CLI:
    python -m src.training.skab_benchmark
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from src import config
from src.data.features import get_feature_cols, make_windows
from src.data.label import add_label
from src.data.skab_loader import FAULT_GROUPS, SKAB_SENSOR_COLS, load_skab
from src.training.models import IsolationForestDetector, build_tabular_model
from src.training.tune_and_train import pick_threshold

WINDOW = 60            # samples (~seconds)
STEP = 10
LONG_WINDOW = 360
BASELINE_SAMPLES = 360
# Features measured against the recording's own healthy start or recent past
RELATIVE_STATS = ("base_z", "slope", "recent_delta", "long_delta")
MODELS = ("BaselineZ", "IForest", "LogReg", "RF", "XGB")


def build_windows() -> tuple[pd.DataFrame, list[str]]:
    """Return (windows, recordings dropped because the anomaly starts inside the baseline)."""
    readings, events = load_skab()
    dropped = events.loc[events["onset_row"] < BASELINE_SAMPLES, config.ASSET_COL].tolist()
    readings = readings[~readings[config.ASSET_COL].isin(dropped)]
    W = make_windows(
        readings,
        sensor_cols=SKAB_SENSOR_COLS,
        window=WINDOW,
        step=STEP,
        long_window=LONG_WINDOW,
        baseline_hours=BASELINE_SAMPLES // 60,  # the engine multiplies by 60 samples
    )
    W = add_label(W)  # no time-to-failure here, so label == "anomaly present at window end"
    # Windows inside the baseline period would be scored against statistics they helped set
    start = readings.groupby(config.ASSET_COL)[config.TIMESTAMP_COL].apply(lambda s: s.iloc[BASELINE_SAMPLES - 1])
    W = W[W["window_end"] > W[config.ASSET_COL].map(start)].reset_index(drop=True)
    W["group"] = W[config.ASSET_COL].str.extract(r"SKAB-(\w+)-", expand=False)
    return W, dropped


def _scores(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, z_idx: list[int]) -> np.ndarray:
    if name == "BaselineZ":  # no learning: largest deviation of any sensor from its own baseline
        z = np.abs(X_te[:, z_idx]).max(axis=1)
        return z / (1.0 + z)
    if name == "IForest":
        return IsolationForestDetector().fit(X_tr[y_tr == 0]).predict_proba(X_te)[:, 1]
    return build_tabular_model(name, y_tr).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]


def evaluate(W: pd.DataFrame, features: list[str], splits, model: str) -> dict[str, float]:
    X = W[features].to_numpy(np.float32)
    y = W["label"].to_numpy(int)
    recs = W[config.ASSET_COL].to_numpy()
    z_idx = [i for i, f in enumerate(features) if f.endswith("__base_z")]
    risk = np.full(len(W), np.nan)
    alarm = np.zeros(len(W), dtype=bool)
    fold_ap, fold_auc = [], []
    for tr, te in splits:
        inner = np.full(len(tr), np.nan)
        for a, b in GroupKFold(n_splits=3).split(tr, groups=recs[tr]):
            inner[b] = _scores(model, X[tr[a]], y[tr[a]], X[tr[b]], z_idx)
        risk[te] = _scores(model, X[tr], y[tr], X[te], z_idx)
        # pick_threshold caps at 0.95, which suits probabilities; the z score needs its full range
        if model == "BaselineZ":
            grid = np.unique(np.quantile(inner, np.linspace(0, 1, 200)))
            thr = max(grid, key=lambda t: _f1(y[tr], inner >= t))
        else:
            thr = pick_threshold(y[tr], inner)
        alarm[te] = risk[te] >= thr
        fold_ap.append(average_precision_score(y[te], risk[te]))
        fold_auc.append(roc_auc_score(y[te], risk[te]))
    return {
        # averaged over folds: scores from different fitted models are not on one scale
        "pr_auc": round(float(np.mean(fold_ap)), 3),
        "roc_auc": round(float(np.mean(fold_auc)), 3),
        "f1": round(_f1(y, alarm), 3),
        "false_alarm_rate": round(float(alarm[y == 0].mean()), 3),
        "missed_rate": round(float((~alarm[y == 1]).mean()), 3),
        "recordings_detected": int(pd.Series(alarm & (y == 1)).groupby(recs).any().sum()),
    }


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = float(np.sum(pred & (y == 1)))
    return 2 * tp / max(float(pred.sum() + (y == 1).sum()), 1.0)


def run_benchmark(models: tuple[str, ...] = MODELS) -> dict:
    W, dropped = build_windows()
    all_feats = get_feature_cols(W)
    feature_sets = {"all": all_feats, "relative": [f for f in all_feats if f.endswith(RELATIVE_STATS)]}
    recs = W[config.ASSET_COL].to_numpy()
    splits = {
        "by_recording": list(GroupKFold(n_splits=5).split(W, groups=recs)),
        "by_group": [(np.flatnonzero(W["group"] != g), np.flatnonzero(W["group"] == g)) for g in FAULT_GROUPS],
    }
    y = W["label"].to_numpy(int)
    report = {
        "recordings": int(W[config.ASSET_COL].nunique()),
        "dropped_recordings": dropped,
        "windows": len(W),
        "anomaly_share": round(float(y.mean()), 3),
        "always_alarm_f1": round(_f1(y, np.ones(len(y), dtype=bool)), 3),
        "results": [
            {"split": s, "features": fs, "model": m, **evaluate(W, cols, sp, m)}
            for s, sp in splits.items()
            for fs, cols in feature_sets.items()
            for m in models
            if not (m == "BaselineZ" and fs == "all")  # uses only base_z, so identical in both
        ],
    }
    out = config.REPORTS_DIR / "SKAB_benchmark.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    report = run_benchmark()
    print({k: v for k, v in report.items() if k != "results"})
    print(pd.DataFrame(report["results"]).to_string(index=False))


if __name__ == "__main__":
    main()
