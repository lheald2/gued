"""Regression tests for gued.py steps that work correctly today.

Known bugs are tested on their own fix branches (fix/xray-mask,
fix/run-order, fix/normalize-copy, fix/pdf-damping, fix/dcs-path), so
nothing here depends on them.
"""

import numpy as np
import pytest


def _clean(synthetic):
    """Images as float with the beam block and planted defects set to NaN."""
    data = synthetic.images.astype(float)
    yy, xx = np.indices(data.shape[1:])
    cx, cy = synthetic.center
    block = np.hypot(xx - cx, yy - cy) <= synthetic.beam_block_radius + 1
    data[:, block] = np.nan
    data[:, synthetic.hot_pixel_mask] = np.nan
    data[synthetic.xray_image, synthetic.xray_pixels[:, 0], synthetic.xray_pixels[:, 1]] = np.nan
    return data


def test_get_image_details_parses_names(gued_synth, synthetic):
    rng = np.random.default_rng(0)
    files = list(rng.permutation(synthetic.files))
    data, stages, order, counts = gued_synth.get_image_details(files, sort=True)
    np.testing.assert_array_equal(order, synthetic.file_order)
    np.testing.assert_allclose(stages, synthetic.stage_positions)
    np.testing.assert_array_equal(data, synthetic.images)
    np.testing.assert_allclose(counts, synthetic.images.reshape(30, -1).sum(axis=1))


def test_center(gued_synth, synthetic):
    """Center finding recovers the planted center within 0.5 pixel."""
    cx, cy = gued_synth.find_center_pool(synthetic.images.astype(float), plot=False)
    assert np.all(np.abs(cx - synthetic.center[0]) < 0.5)
    assert np.all(np.abs(cy - synthetic.center[1]) < 0.5)


def test_azimuthal_average_matches_truth(gued_synth, synthetic):
    data = _clean(synthetic)
    ground = synthetic.stage_positions < synthetic.t0_stage
    avg, _ = gued_synth.get_azimuthal_average_pool(data[ground], list(synthetic.center))
    mean = np.nanmean(avg, axis=0)
    r = np.arange(len(mean))
    rmax = int(min(synthetic.center))  # full circles only
    ok = (r > synthetic.beam_block_radius + 2) & (r < rmax) & np.isfinite(mean)
    truth = np.interp(r[ok], np.arange(len(synthetic.profile_ground)), synthetic.profile_ground)
    # measured 0.7% max error; a 1 px center error gives 1.9%, so 1% catches it
    np.testing.assert_allclose(mean[ok], truth, rtol=0.01)


def test_dI_I_recovers_signal(gued_synth, synthetic):
    """End to end: azimuthal average, then ΔI/I per delay against the truth."""
    data = _clean(synthetic)
    avg, _ = gued_synth.get_azimuthal_average_pool(data, list(synthetic.center))
    stages = synthetic.stage_positions
    ref = np.nanmean(avg[stages < synthetic.t0_stage], axis=0)
    r = np.arange(avg.shape[1])
    ok = (r > 15) & (r < int(min(synthetic.center))) & np.isfinite(ref)
    for stage in np.unique(stages):
        if stage < synthetic.t0_stage:
            continue
        dI = np.nanmean(avg[stages == stage], axis=0) / ref - 1
        truth = np.interp(r, np.arange(len(synthetic.profile_ground)), synthetic.dI_I_by_delay[stage])
        corr = np.corrcoef(dI[ok], truth[ok])[0, 1]
        # measured 0.991-0.999; a mismatched truth curve gives about -0.37
        assert corr > 0.97, f"stage {stage}: corr {corr:.3f}"


def test_normalize_to_baseline_values(gued_synth):
    rng = np.random.default_rng(1)
    base = 1.0 + 0.1 * rng.random(200)
    data = np.outer([1.0, 2.0, 0.5], base)
    norm = gued_synth.normalize_to_baseline(data.copy(), min_val=50, max_val=100)
    # every row ends up with the same sum over the normalization range
    sums = np.nansum(norm[:, 50:100], axis=1)
    np.testing.assert_allclose(sums, sums[0], rtol=1e-12)
    # and the first 25 points are blanked
    assert np.all(np.isnan(norm[:, :25]))


def test_save_and_read_single_run(gued_synth, tmp_path):
    fname = str(tmp_path / "out.h5")
    I = np.arange(12.0).reshape(3, 4)
    st = np.array([1.0, 2.0, 3.0])
    gued_synth.save_data(fname, "grp", 1, {"I": I, "stage_positions": st})
    out = gued_synth.read_combined_data(fname, "grp", ["I", "stage_positions"])
    np.testing.assert_array_equal(out["I"], I)
    np.testing.assert_array_equal(out["stage_positions"], st)
