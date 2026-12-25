"""The dI/I baseline and the outlier filter, in the reduction and through the gued command."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from gued import cli, datasets, settings
from gued.statistics import bootstrap as gb
from gued.utils import parser as inp

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(autouse=True)
def restore_settings():
    saved = settings.snapshot()
    yield
    settings._apply(saved)
    import gued.theory
    gued.theory.set_beam_energy(3700)


def _images(rng, per_cell=30, n_delays=6, n_s=200, noise=0.003):
    """Images with a smooth I(s), a large real change after the first two delays and per-image noise."""
    x = np.linspace(-1, 1, n_s)
    ground = np.exp(-1.5 * (x + 1))
    signal = 0.05 * np.sin(12 * x)
    stage = np.tile(np.arange(n_delays, dtype=float), per_cell)
    scans = np.repeat(np.arange(per_cell), n_delays)
    I = ground * (1 + np.where(stage[:, None] >= 2, signal, 0.0)) * (1 + noise * rng.standard_normal((len(stage), n_s)))
    I[:, :10] = np.nan
    return I, stage, scans, x, signal


def test_baseline_removes_a_planted_polynomial():
    rng = np.random.default_rng(1)
    I, stage, scans, x, signal = _images(rng, noise=0.0)
    after = stage >= 2
    tilted = I.copy()
    tilted[after] *= 1 + (0.01 - 0.02 * x + 0.015 * x ** 2) / (1 + signal)  # adds the polynomial to dI/I
    delays, ref = np.arange(6.0), [0.0, 1.0]
    plain = gb.reduce(gb.prepare(I, stage, scans, delays), ref, dI_degree=2)["dI_I"]
    fixed = gb.reduce(gb.prepare(tilted, stage, scans, delays), ref, dI_degree=2)["dI_I"]
    raw = gb.reduce(gb.prepare(tilted, stage, scans, delays), ref)["dI_I"]
    np.testing.assert_allclose(fixed, plain, atol=1e-12)
    assert np.nanmax(np.abs(raw - plain)) > 0.02
    np.testing.assert_allclose(plain[4, 10:], signal[10:], atol=0.02)  # the oscillation survives


def test_baseline_range_keeps_an_edge_out_of_the_fit():
    rng = np.random.default_rng(2)
    I, stage, scans, x, _ = _images(rng, noise=0.0)
    edge = I.copy()
    edge[np.ix_(stage >= 2, np.arange(10, 15))] *= 1.5
    delays, ref = np.arange(6.0), [0.0, 1.0]
    kw = dict(dI_degree=2, dI_bins=(15, 200))
    a = gb.reduce(gb.prepare(I, stage, scans, delays), ref, **kw)["dI_I"]
    b = gb.reduce(gb.prepare(edge, stage, scans, delays), ref, **kw)["dI_I"]
    np.testing.assert_allclose(a[:, 15:], b[:, 15:], atol=1e-12)
    assert np.isfinite(b[:, 10:15]).all()  # still reported, only left out of the fit


def test_every_replicate_refits_the_baseline():
    rng = np.random.default_rng(3)
    I, stage, scans, x, _ = _images(rng)
    data = gb.prepare(I, stage, scans, np.arange(6.0))
    reps = gb.bootstrap(data, [0.0, 1.0], B=5, seed=4, dI_degree=2)["dI_I"][:, :, 10:].astype(float)
    V = np.vander(x[10:], 3)
    coef = np.linalg.lstsq(V, reps.reshape(-1, reps.shape[-1]).T, rcond=None)[0]
    assert np.abs(coef).max() < 1e-7
    assert np.abs(reps).max() > 0.03


def test_outliers_found_and_signal_kept():
    rng = np.random.default_rng(5)
    I, stage, _, x, _ = _images(rng)
    planted = [7, 40, 111]
    for k in planted:
        I[k] = I[k] - 0.02 * (x + 1)  # too much background taken off, worst at high s
    found = gb.find_outliers(I, stage, 8)
    np.testing.assert_array_equal(np.flatnonzero(found), planted)  # and none of the real 5% changes


def test_no_outliers_in_plain_noise():
    I, stage, *_ = _images(np.random.default_rng(6), per_cell=300)
    assert not gb.find_outliers(I, stage, 6).any()


def test_one_large_outlier_among_few_images():
    I, stage, *_ = _images(np.random.default_rng(7), per_cell=4)
    I[5, 100:] = 0
    np.testing.assert_array_equal(np.flatnonzero(gb.find_outliers(I, stage, 20)), [5])


def test_delays_with_two_images_are_not_checked():
    I, stage, *_ = _images(np.random.default_rng(8), per_cell=2)
    I[5, 100:] = 0
    assert not gb.find_outliers(I, stage, 6).any()


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    datasets.make_demo(folder / "demo_data")
    path = folder / "demo.in"
    path.write_text((SAMPLES / "demo_3.7MeV.in").read_text())
    saved = settings.snapshot()
    code = cli.main([str(path), "--job", "process", "--plot", "0"])
    settings._apply(saved)
    assert code == 0
    return path, folder / "demo_output.h5"


def _run(demo, tmp_path, *options, job="reduce", spoil=None):
    path, h5 = demo
    out = tmp_path / "out.h5"
    with h5py.File(h5, "r") as src, h5py.File(out, "a") as dst:
        if "processed" not in dst:
            src.copy("processed", dst)
            if spoil is not None:
                dst["processed/I_run_1"][spoil, 60:] *= 0.5
                number = int(dst["processed/file_numbers_run_1"][spoil])
    code = cli.main([str(path), "--job", job, "--h5_file", str(out), "--plot", "0", *options])
    if code:
        return code
    with h5py.File(out, "r") as f:
        group = f["reduced" if job == "reduce" else job]
        data = {k: group[k][()] for k in group}
        params = json.loads(group.attrs["parameters"])
    return (data, params, number) if spoil is not None else (data, params)


def test_command_drops_the_spoiled_image(demo, tmp_path, capsys):
    options = ("--outlier_threshold", "20")
    clean, _ = _run(demo, tmp_path)
    (tmp_path / "b").mkdir()
    spoiled, params, number = _run(demo, tmp_path / "b", *options, spoil=3)
    assert spoiled["dropped_files"].tolist() == [number]
    assert f"Left out 1 outlier images (file numbers {number})" in capsys.readouterr().out
    assert params["outlier_threshold"] == 20
    assert clean["dropped_files"].size == 0
    assert np.nanmax(np.abs(spoiled["dI_I"] - clean["dI_I"])[:, 25:110]) < 0.005


def test_command_subtracts_the_baseline_in_both_jobs(demo, tmp_path):
    options = ("--baseline_degree", "1", "--baseline_range", "25", "110")
    plain, _ = _run(demo, tmp_path)
    red, params = _run(demo, tmp_path, *options)
    err, _ = _run(demo, tmp_path, *options, "--n_boot", "20", job="bootstrap")
    assert params["baseline_degree"] == 1 and params["baseline_range"] == [25, 110]
    x = np.arange(25, 110)
    for row, before in zip(red["dI_I"], plain["dI_I"]):
        assert np.abs(np.polyfit(x, row[25:110], 1)).max() < 1e-12
        np.testing.assert_allclose(row[25:110], before[25:110] - np.polyval(np.polyfit(x, before[25:110], 1), x),
                                   atol=1e-12)
    np.testing.assert_array_equal(err["dI_I"], red["dI_I"])
    if "dsM" in plain:
        np.testing.assert_array_equal(red["dsM"], plain["dsM"])


@pytest.mark.parametrize("options, message", [
    (("--baseline_range", "25", "110"), "without baseline_degree"),
    (("--baseline_degree", "2", "--baseline_range", "30", "32"), "too few for baseline_degree"),
    (("--baseline_degree", "2", "--baseline_range", "110", "25"), "too few for baseline_degree"),
    (("--baseline_degree", "-1"), "expected 0 or more"),
    (("--outlier_threshold", "0"), "above 0"),
])
def test_bad_values_stop_the_run(demo, tmp_path, capsys, options, message):
    assert _run(demo, tmp_path, *options) == 2
    assert message in capsys.readouterr().err


def test_both_options_are_off_by_default():
    params = inp.defaults()
    assert params["baseline_degree"] is params["baseline_range"] is params["outlier_threshold"] is None
