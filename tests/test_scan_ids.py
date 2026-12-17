"""Scan ids and file numbers are saved, and every image is processed.

process_all.py used to keep only the first 2000 images, dropped the images
after the last multiple of group_size, and saved neither the image numbers
nor the delay scan of each image, which blocks scan-level resampling.
"""

import numpy as np
import pytest


# --- gued.get_scan_ids -------------------------------------------------------

def _shuffled_scans(n_scans=5, n_delays=7, last=4, seed=0):
    """Scans that visit every delay once in a new random order; the last scan is partial."""
    rng = np.random.default_rng(seed)
    delays = np.linspace(100.0, 103.0, n_delays)
    stages, truth = [], []
    for k in range(n_scans):
        visit = rng.permutation(delays)
        if k == n_scans - 1:
            visit = visit[:last]
        stages.extend(visit)
        truth.extend([k] * len(visit))
    order = np.arange(1, len(stages) + 1)
    return order, np.array(stages), np.array(truth)


def test_repeat_detection(gued_synth):
    order, stages, truth = _shuffled_scans()
    np.testing.assert_array_equal(gued_synth.get_scan_ids(order, stages), truth)


def test_input_order_does_not_matter(gued_synth):
    order, stages, truth = _shuffled_scans()
    p = np.random.default_rng(1).permutation(len(order))
    np.testing.assert_array_equal(gued_synth.get_scan_ids(order[p], stages[p]), truth[p])


def test_fixed_images_per_scan(gued_synth):
    order, stages, truth = _shuffled_scans()
    np.testing.assert_array_equal(gued_synth.get_scan_ids(order + 100, stages, images_per_scan=7), truth)


def test_revisited_delay_needs_images_per_scan(gued_synth):
    """A scan that revisits a delay is split by repeat detection; images_per_scan handles it."""
    stages = np.array([1.0, 2.0, 1.0, 3.0] * 3)
    order = np.arange(len(stages))
    assert gued_synth.get_scan_ids(order, stages).max() > 2
    np.testing.assert_array_equal(gued_synth.get_scan_ids(order, stages, images_per_scan=4), np.repeat([0, 1, 2], 4))


def test_repeated_file_numbers_rejected(gued_synth):
    with pytest.raises(ValueError):
        gued_synth.get_scan_ids(np.array([1, 2, 2]), np.array([1.0, 2.0, 3.0]))


# --- process_all.process_files end to end -----------------------------------

@pytest.fixture
def processed(gued_synth, synthetic, tmp_path):
    import process_all

    fname = str(tmp_path / "processed.h5")
    n_runs = process_all.process_files(synthetic.files, fname, "synthetic", group_size=7)
    return fname, n_runs


def test_all_images_processed_with_ids(gued_synth, synthetic, processed):
    fname, n_runs = processed
    assert n_runs == 5  # 7 + 7 + 7 + 7 + 2: the short last run is kept
    out = gued_synth.read_combined_data(fname, "synthetic", ["file_numbers", "scan_ids", "stage_positions", "I"])
    kept = out["file_numbers"]
    assert len(kept) == len(out["I"]) == len(out["scan_ids"])
    assert np.all(np.diff(kept) > 0)
    assert set(kept) <= set(synthetic.file_order)
    assert len(kept) >= 28  # remove_counts may drop an outlier image or two, nothing more
    # 6 passes over 5 delays: the scan of image n is (n - 1) // 5
    np.testing.assert_array_equal(out["scan_ids"], (kept - 1) // 5)
    truth_stage = dict(zip(synthetic.file_order, synthetic.stage_positions))
    np.testing.assert_allclose(out["stage_positions"], [truth_stage[n] for n in kept])


def test_max_images_cap_is_optional(gued_synth, synthetic, tmp_path):
    import process_all

    fname = str(tmp_path / "capped.h5")
    process_all.process_files(synthetic.files, fname, "capped", group_size=7, max_images=10)
    out = gued_synth.read_combined_data(fname, "capped", ["file_numbers"])
    assert len(out["file_numbers"]) == 10


def test_group_edges():
    import process_all

    np.testing.assert_array_equal(process_all._group_edges(30, 7), [0, 7, 14, 21, 28, 30])
    np.testing.assert_array_equal(process_all._group_edges(28, 7), [0, 7, 14, 21, 28])
    np.testing.assert_array_equal(process_all._group_edges(1950, 200)[-2:], [1800, 1950])


# --- centers: one pair vs one per image --------------------------------------

@pytest.mark.parametrize("n_images", [1, 2, 3])
def test_per_image_centers_for_short_runs(gued_synth, synthetic, n_images):
    """A list of 2 per-image centers was taken as one (x, y) pair; a list of 1 was skipped."""
    data = synthetic.images[:n_images].astype(float)
    per_image = [tuple(synthetic.center)] * n_images
    I, _ = gued_synth.get_azimuthal_average_pool(data, per_image, normalize=False, plot=False)
    I_avg, _ = gued_synth.get_azimuthal_average_pool(data, list(synthetic.center), normalize=False, plot=False)
    assert len(I) == n_images
    np.testing.assert_allclose(I, I_avg)
    cleaned = gued_synth.remove_radial_outliers_pool(data, per_image, plot=False)
    assert len(cleaned) == n_images


def test_bad_centers_shape_rejected(gued_synth, synthetic):
    with pytest.raises(ValueError):
        gued_synth.get_azimuthal_average_pool(synthetic.images[:2].astype(float), [1.0, 2.0, 3.0], plot=False)
