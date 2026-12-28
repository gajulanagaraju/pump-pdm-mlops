"""Redirect every test read/write to a throwaway directory.

`src.config` resolves its paths at import time, so these variables must be set here,
before any test module imports `src`. Without this, pytest overwrites the real
datasets and the active champion model.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="pump_pdm_tests_"))
os.environ["PDM_DATA_DIR"] = str(_TMP_ROOT / "data")
os.environ["PDM_ARTIFACTS_DIR"] = str(_TMP_ROOT / "artifacts")
os.environ["MLFLOW_TRACKING_URI"] = f"file:///{(_TMP_ROOT / 'mlruns').as_posix()}"


def pytest_unconfigure(config):
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)
