"""Shared fixtures for the gued tests.

gued reads its settings from gued_globals.py through `from gued_globals import *`,
so each name lands in the gued module namespace. The `gued_synth` fixture
monkeypatches those names to fit the 128 x 128 synthetic images and restores
them after each test.
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for p in (str(REPO), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from synthetic import make_synthetic_ued  # noqa: E402

# Real data is opt-in and never part of the repo. Point this at a folder of
# ANDOR tifs, e.g. GUED_REAL_DATA=/path/to/thiophenone pytest -m realdata
REAL_DATA_ENV = "GUED_REAL_DATA"


def pytest_configure(config):
    config.addinivalue_line(
        "markers", f"realdata: needs real UED images; set {REAL_DATA_ENV} to a folder of tifs"
    )


def pytest_collection_modifyitems(config, items):
    if os.environ.get(REAL_DATA_ENV):
        return
    skip = pytest.mark.skip(reason=f"set {REAL_DATA_ENV} to run real-data tests")
    for item in items:
        if "realdata" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """Synthetic CF3I dataset written to a temporary folder (runs 1, 2, 10)."""
    return make_synthetic_ued(root=tmp_path_factory.mktemp("synthetic_ued"))


@pytest.fixture
def gued_synth(monkeypatch, synthetic):
    """The gued module, with its globals set for the synthetic geometry."""
    import gued

    cx, cy = synthetic.center
    r_thresh = 25  # bright disk of about this radius for center finding
    settings = {
        "PATH_SEPARATOR": os.sep,
        "SEPARATORS": "_",
        "CENTER_GUESS": (round(cx), round(cy)),
        "RADIUS_GUESS": r_thresh,
        "DISK_RADIUS": 3,
        "THRESHOLD": float(synthetic.profile_ground[r_thresh]),
        "MASK_CENTER": [round(cx), round(cy)],
        "MASK_RADIUS": int(np.ceil(synthetic.beam_block_radius)) + 1,
        "ADDED_MASK": [],
        "MAX_PROCESSORS": 2,
    }
    for name, value in settings.items():
        monkeypatch.setattr(gued, name, value, raising=True)
    return gued


@pytest.fixture(scope="session")
def real_files():
    """Sorted list of real tif files, or skip."""
    folder = os.environ.get(REAL_DATA_ENV)
    if not folder:
        pytest.skip(f"set {REAL_DATA_ENV}")
    files = sorted(Path(folder).glob("*.tif"))
    if not files:
        pytest.skip(f"no .tif files in {folder}")
    return [str(f) for f in files]
