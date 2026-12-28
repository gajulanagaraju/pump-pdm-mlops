"""SKAB loader tests on small files in SKAB's format (no download needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.data.features import get_feature_cols, make_windows
from src.data.label import add_label
from src.data.skab_loader import COLUMN_MAP, SKAB_SENSOR_COLS, load_skab


def _write(path, n=600, labelled=True, start="2020-03-09 10:00:00"):
    df = pd.DataFrame({"datetime": pd.date_range(start, periods=n, freq="1s")})
    for i, col in enumerate(COLUMN_MAP):
        df[col] = float(i) + (df.index % 7) * 0.01
    if labelled:
        df["anomaly"] = [float(400 <= i < 500) for i in range(n)]
        df["changepoint"] = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", index=False)


@pytest.fixture
def skab_root(tmp_path):
    _write(tmp_path / "valve1" / "0.csv")
    _write(tmp_path / "valve1" / "10.csv")
    _write(tmp_path / "other" / "12.csv")
    _write(tmp_path / "anomaly-free" / "anomaly-free.csv", labelled=False)
    return tmp_path


def test_loader_maps_schema_labels_and_events(skab_root):
    df, ev = load_skab(skab_root, groups=("anomaly-free", "valve1", "other"))
    assert df["asset_id"].unique().tolist() == ["SKAB-healthy", "SKAB-valve1-00", "SKAB-valve1-10", "SKAB-other-12"]
    assert (df.loc[df["asset_id"] == "SKAB-healthy", "gt_state"] == "normal").all()
    assert df.loc[0, "motor_current"] == list(COLUMN_MAP).index("Current")
    assert ev["gt_fault_type"].tolist() == ["inlet_valve_closing", "inlet_valve_closing", "cavitation"]
    assert ev["onset_row"].tolist() == [400, 400, 400]


def test_windows_label_anomalies_without_leaking_targets(skab_root):
    df, _ = load_skab(skab_root, groups=("valve1",))
    W = add_label(make_windows(df, sensor_cols=SKAB_SENSOR_COLS, baseline_hours=5))
    assert not {"group", "gt_state"} & set(get_feature_cols(W))
    one = W[W["asset_id"] == "SKAB-valve1-00"]
    assert one["label"].sum() == 10 and one["exclude"].sum() == 0


def test_missing_data_explains_how_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        load_skab(tmp_path)


def test_committed_recordings_load():
    root = config.PROJECT_ROOT / "data" / "raw" / "skab"
    if not root.exists():
        pytest.skip("SKAB recordings not present")
    df, ev = load_skab(root, groups=("anomaly-free", "valve1", "valve2", "other"))
    assert df["asset_id"].nunique() == 35 and len(ev) == 34
    assert not df[SKAB_SENSOR_COLS].isna().any().any()
