"""make_delay_scans, the synthetic data of tutorial 3."""

import numpy as np
import pytest

import gued
from gued.datasets import make_delay_scans


@pytest.fixture(scope="module")
def scans(tmp_path_factory):
    return make_delay_scans(tmp_path_factory.mktemp("scans"), n_scans=3)


def test_files_read_back_as_scans(scans):
    images, stages, order, _ = gued.get_image_details(scans.files)
    assert images.shape == (63, 256, 256)
    assert order.tolist() == list(range(1, 64))
    assert np.unique(stages).tolist() == scans.stage_positions
    ids = gued.get_scan_ids(order, stages)
    assert np.bincount(ids).tolist() == [21, 21, 21]


def test_drift_and_sign(scans):
    t0 = gued.stage_to_delay(scans.t0_stages, 100.0, scans.delay_sign)
    assert t0 == pytest.approx([0.25, 0.0, -0.25])


def test_signal_is_after_time_zero(scans):
    """Losing the C-I bond darkens s = 2.5-3 1/Angstrom, on the side the delay sign calls late."""
    images, stages, _, _ = gued.get_image_details(scans.files)
    delay = gued.stage_to_delay(stages, 100.0, scans.delay_sign)
    y, x = np.mgrid[:256, :256]
    r = np.hypot(x - 126.6, y - 133.4)
    ring = images[:, (r > 26) & (r < 30)].mean(axis=1)
    assert ring[delay > 1].max() < 0.98 * ring[delay < -1].min()
