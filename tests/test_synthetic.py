"""Checks on the synthetic data generator itself, so a bad fixture
cannot make the gued tests pass or fail for the wrong reason."""

import numpy as np

from gued.datasets import CF3I, form_factor, iam, make_synthetic_ued


def test_layout(synthetic):
    assert synthetic.images.shape == (30, 128, 128)
    assert synthetic.images.dtype == np.uint16
    assert [r.name for r in synthetic.runs] == ["1", "2", "10"]
    assert len(synthetic.files) == 30
    # name order of the run folders differs from time order
    assert sorted(r.name for r in synthetic.runs) == ["1", "10", "2"]
    assert np.all(np.diff([r.lab_time for r in synthetic.runs]) > 0)


def test_pre_t0_has_no_signal(synthetic):
    for stage, dI in synthetic.dI_I_by_delay.items():
        if stage < synthetic.t0_stage:
            assert np.all(dI == 0)
        else:
            assert np.max(np.abs(dI)) > 1e-3
    assert sum(st < synthetic.t0_stage for st in synthetic.dI_I_by_delay) == 2


def test_signal_grows_with_excited_fraction(synthetic):
    stages = sorted(s for s in synthetic.dI_I_by_delay if s > synthetic.t0_stage)
    amp = [np.max(np.abs(synthetic.dI_I_by_delay[s])) for s in stages]
    assert np.all(np.diff(amp) > 0)


def test_iam_limits():
    s = np.array([1e-6])
    i_at, i_mol = iam(CF3I, s)
    # sinc -> 1 at s = 0, so I_at + I_mol = (sum f)^2
    f_sum = sum(form_factor(a, s) for a, _ in CF3I)
    np.testing.assert_allclose(i_at + i_mol, f_sum**2, rtol=1e-9)


def test_center_of_mass_matches_planted_center(synthetic):
    """Noise-averaged image is radially symmetric about the planted center."""
    mean = synthetic.images.astype(float).mean(axis=0)
    mean[synthetic.hot_pixel_mask] = synthetic.background
    mean[synthetic.xray_pixels[:, 0], synthetic.xray_pixels[:, 1]] = synthetic.background
    w = np.clip(mean - synthetic.background, 0, None)
    # crop to a disk inside the image so edges don't bias the centroid
    yy, xx = np.indices(w.shape)
    cx, cy = synthetic.center
    w[np.hypot(xx - cx, yy - cy) > 55] = 0
    np.testing.assert_allclose(
        [np.sum(w * xx) / w.sum(), np.sum(w * yy) / w.sum()], synthetic.center, atol=0.1
    )


def test_reproducible():
    a = make_synthetic_ued()
    b = make_synthetic_ued()
    np.testing.assert_array_equal(a.images, b.images)


def test_planted_defects(synthetic):
    img = synthetic.images[synthetic.xray_image].astype(float)
    hit = img[synthetic.xray_pixels[:, 0], synthetic.xray_pixels[:, 1]]
    assert np.all(hit > 15000)
    for im in synthetic.images:
        assert np.all(im[synthetic.hot_pixels[:, 0], synthetic.hot_pixels[:, 1]] == 60000)
