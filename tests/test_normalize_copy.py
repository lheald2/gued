"""normalize_to_baseline must not change the array it is given.

Before the fix it ran data_array2d[:, :25] = np.nan on the caller's array,
so the first 25 points of the caller's azimuthal averages were silently
replaced by NaN, and an integer array raised ValueError.

Self-contained: only numpy, pytest and gued.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gued():
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(REPO))
    import gued

    return gued


def _data():
    rng = np.random.default_rng(3)
    return np.outer([1.0, 2.0, 0.5, 1.5], 1.0 + 0.1 * rng.random(200))


def test_input_unchanged(gued):
    data = _data()
    before = data.copy()
    gued.normalize_to_baseline(data)
    np.testing.assert_array_equal(data, before)


def test_output_unchanged_by_fix(gued):
    """Same result as before: first 25 points NaN, equal sums over the range."""
    data = _data()
    norm, factors = gued.normalize_to_baseline(data, min_val=50, max_val=100, return_factor=True)
    assert np.all(np.isnan(norm[:, :25]))
    sums = np.nansum(norm[:, 50:100], axis=1)
    np.testing.assert_allclose(sums, sums[0], rtol=1e-12)
    np.testing.assert_allclose(norm[:, 25:], data[:, 25:] * factors[:, None], rtol=1e-12)


def test_integer_input(gued):
    data = np.round(_data() * 1000).astype(np.int64)
    norm = gued.normalize_to_baseline(data)
    assert np.all(np.isnan(norm[:, :25]))
    assert np.all(np.isfinite(norm[:, 25:]))


def test_repeat_call_gives_same_result(gued):
    """Calling twice on the same array gives the same answer, and the caller keeps finite data."""
    data = _data()
    first = gued.normalize_to_baseline(data)
    second = gued.normalize_to_baseline(data)
    np.testing.assert_array_equal(first, second)
    assert np.all(np.isfinite(data))
