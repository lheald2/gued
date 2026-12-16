"""Opt-in checks on real ANDOR images. Never run in CI; the data stays local.

    GUED_REAL_DATA=/path/to/tifs pytest -m realdata

Written against the thiophenone set (1024 x 1024 uint16, files named
ANDOR1_Delay_<n>_<stage>_0001.tif with n from 1 to 6731, unpadded past 999).
The tests only read the files.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.realdata

N_IMAGES = 40


def _first(files, n):
    """First n files in acquisition order (by the number in the name)."""
    return sorted(files, key=lambda f: int(f.rsplit("/", 1)[-1].split("_")[2]))[:n]


@pytest.fixture(scope="module")
def real(real_files):
    import os
    import gued

    old = gued.PATH_SEPARATOR
    gued.PATH_SEPARATOR = os.sep
    try:
        files = _first(real_files, N_IMAGES)
        yield gued, files, gued.get_image_details(files, sort=True)
    finally:
        gued.PATH_SEPARATOR = old


def test_read_and_sort(real):
    gued, files, (data, stages, order, counts) = real
    assert data.shape[0] == len(files)
    assert data.ndim == 3
    assert np.all(np.diff(order) > 0), "images not in acquisition order"
    assert np.all(np.isfinite(stages))
    np.testing.assert_allclose(counts, data.reshape(len(data), -1).sum(axis=1).astype(float))


def test_sort_uses_numbers_not_names(real_files):
    """Name order puts 1000 before 101; sort=True must not."""
    import os
    import gued

    names = sorted(real_files)  # plain string order
    if len(names) < 1001:
        pytest.skip("needs more than 1000 files")
    sample = names[:5] + names[-5:]
    gued_sep, gued.PATH_SEPARATOR = gued.PATH_SEPARATOR, os.sep
    try:
        _, _, order, _ = gued.get_image_details(sample, sort=True)
    finally:
        gued.PATH_SEPARATOR = gued_sep
    assert np.all(np.diff(order) > 0)


def test_center_is_stable(real):
    """Regression guard with gued's default globals: the center stays put
    across consecutive images. Values from today's code: about (549.7, 505.1)
    with a spread near 1 px."""
    gued, _, (data, *_rest) = real
    cx, cy = gued.find_center_pool(data.astype(float), plot=False)
    assert np.std(cx) < 3 and np.std(cy) < 3
