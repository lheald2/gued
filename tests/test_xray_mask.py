"""remove_xrays_pool must keep its masks.

Before the fix it built masked arrays per image, then returned
np.array(list_of_masked_arrays), which drops every mask: flagged x-ray
pixels came back with their original values, and any mask on the input
(hot pixels) was lost too. Flagged pixels now come back masked, with NaN
underneath so the removal survives np.asarray and saving to h5.

Self-contained: only numpy, pytest and gued.
"""

import sys
from pathlib import Path

import numpy as np
import numpy.ma as ma
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gued():
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(REPO))
    import gued

    return gued


N, NY, NX = 30, 32, 48  # non-square on purpose
XRAY_IMAGE = 12
XRAY = (np.array([5, 5, 6, 6]), np.array([20, 21, 20, 21]))
HOT = (np.array([2, 25, 30]), np.array([3, 40, 7]))


def _stack(seed=0):
    rng = np.random.default_rng(seed)
    data = rng.poisson(1000.0, size=(N, NY, NX)).astype(float)
    data[XRAY_IMAGE][XRAY] += 20000.0
    return data


def test_xray_hit_is_removed(gued):
    data = _stack()
    clean = gued.remove_xrays_pool(data)
    assert ma.isMaskedArray(clean)
    assert np.all(ma.getmaskarray(clean)[XRAY_IMAGE][XRAY])
    # removal survives losing the mask (np.asarray, h5py)
    assert np.all(np.isnan(np.asarray(clean)[XRAY_IMAGE][XRAY]))


def test_input_mask_is_kept(gued):
    data = ma.masked_array(_stack(), mask=False)
    data[:, HOT[0], HOT[1]] = ma.masked
    clean = gued.remove_xrays_pool(data)
    mask = ma.getmaskarray(clean)
    assert np.all(mask[:, HOT[0], HOT[1]])
    assert np.all(mask[XRAY_IMAGE][XRAY])


def test_nan_input_counts_as_masked(gued):
    """A detector-mask NaN in one image must not stop x-ray removal at that
    pixel in the other images."""
    data = _stack()
    data[0][XRAY] = np.nan
    clean = gued.remove_xrays_pool(data)
    assert np.all(np.isnan(np.asarray(clean)[0][XRAY]))
    assert np.all(ma.getmaskarray(clean)[XRAY_IMAGE][XRAY])


def test_unflagged_pixels_unchanged(gued):
    data = _stack()
    clean = gued.remove_xrays_pool(data)
    keep = ~ma.getmaskarray(clean)
    np.testing.assert_array_equal(np.asarray(clean)[keep], data[keep])
    assert keep.mean() > 0.99


def test_percent_removed_uses_image_size(gued):
    data = _stack()
    clean, pct = gued.remove_xrays_pool(data, return_pct=True)
    n_flagged = ma.getmaskarray(clean).reshape(N, -1).sum(axis=1)
    np.testing.assert_allclose(pct, 100.0 * n_flagged / (NY * NX))


def test_serial_matches_pool(gued):
    data = _stack()
    pool = gued.remove_xrays_pool(data)
    serial = gued.remove_xrays(data, plot=False)
    assert np.all(ma.getmaskarray(serial)[XRAY_IMAGE][XRAY])
    np.testing.assert_array_equal(ma.getmaskarray(serial), ma.getmaskarray(pool))
