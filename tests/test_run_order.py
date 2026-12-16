"""read_combined_data must return runs in numerical (acquisition) order.

Before the fix it walked group.keys(), which h5py returns in name order
(I_run_1, I_run_10, I_run_11, I_run_2), so concatenated data from run 10 on
came back out of lab-time order. It also matched datasets with
startswith(variable_name), so asking for "I" pulled in "I_std" too.

Self-contained: only numpy, h5py, pytest and gued.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
RUNS = [1, 2, 10, 11]


@pytest.fixture(scope="module")
def gued():
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(REPO))
    import gued

    return gued


@pytest.fixture
def h5(gued, tmp_path):
    """One h5 group with runs 1, 2, 10, 11; each run's values encode the run number."""
    fname = str(tmp_path / "runs.h5")
    for run in RUNS:
        gued.save_data(
            fname,
            "grp",
            run,
            {
                "I": np.full((2, 3), float(run)),
                "I_std": np.full((2, 3), -float(run)),
                "stage_positions": np.array([run + 0.1, run + 0.2]),
            },
        )
    return fname


def test_all_runs_in_numerical_order(gued, h5):
    out = gued.read_combined_data(h5, "grp", ["I", "stage_positions"])
    np.testing.assert_array_equal(out["I"][:, 0], np.repeat(RUNS, 2).astype(float))
    np.testing.assert_allclose(out["stage_positions"], [r + d for r in RUNS for d in (0.1, 0.2)])


def test_selected_runs_in_numerical_order(gued, h5):
    out = gued.read_combined_data(h5, "grp", ["I"], run_numbers=[10, 2])
    np.testing.assert_array_equal(out["I"][:, 0], [2.0, 2.0, 10.0, 10.0])


def test_prefix_names_not_mixed(gued, h5):
    """'I' must not pick up 'I_std'."""
    out = gued.read_combined_data(h5, "grp", ["I", "I_std"])
    assert out["I"].shape == (8, 3)
    assert np.all(out["I"] > 0)
    assert np.all(out["I_std"] < 0)


def test_dataset_without_run_number_is_ignored(gued, h5):
    """add_to_h5(..., run_number=None) writes a plain name; reading runs must not crash on it."""
    gued.add_to_h5(h5, "grp", {"note_values": np.arange(3)})
    out = gued.read_combined_data(h5, "grp", ["I"], run_numbers=[1, 11])
    np.testing.assert_array_equal(out["I"][:, 0], [1.0, 1.0, 11.0, 11.0])
