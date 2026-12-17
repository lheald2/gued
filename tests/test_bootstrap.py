"""Bootstrap error bars (gued_bootstrap).

Statistical checks on fake per-image I(s) with a known answer, plus exactness of
the fast replicate layout and an end-to-end run on the synthetic image set.
"""

import numpy as np
import pytest

import gued_bootstrap as gb


def fake_experiment(rng, n_scans=20, n_delays=6, n_pre=3, per_cell=5, n_s=40, drift=0.0, signal=0.02, noise=0.01,
                    tau=10.0):
    """Per-image I(s): a smooth curve, a known signal after t0, Gaussian counting noise, and an optional
    drift in the shape of I(s) (a tilt) that per-image normalization cannot remove.

    The drift is an AR(1) process in lab time with a correlation time of tau images, shorter than a scan.
    A drift constant over a whole scan would cancel in dI/I, since every scan visits every delay; what
    matters is drift shared by images taken close together within a scan."""
    s = np.linspace(1.0, 10.0, n_s)
    base = 1.0 + 0.5 * np.exp(-s / 3.0)
    delays = np.arange(n_delays, dtype=float)
    shape = np.sin(2.0 * s) / s
    true_I = np.array([base * (1 + (signal * shape * (k - n_pre + 1) if k >= n_pre else 0.0)) for k in range(n_delays)])
    I, stage, scan = [], [], []
    rho = np.exp(-1.0 / tau)
    c = rng.standard_normal()
    for j in range(n_scans):
        for k in rng.permutation(n_delays):
            for _ in range(per_cell):
                c = rho * c + np.sqrt(1 - rho ** 2) * rng.standard_normal()
                tilt = 1.0 + drift * c * (s - s.mean()) / np.ptp(s)
                I.append(true_I[k] * tilt * (1 + noise * rng.standard_normal(n_s)))
                stage.append(delays[k])
                scan.append(j)
    ref = delays[:n_pre]
    true_ref = true_I[:n_pre].mean(axis=0)
    true_dI_I = (true_I - true_ref) / true_ref
    return np.array(I), np.array(stage), np.array(scan), delays, ref, s, true_dI_I


def direct_reduce(I, stage, delays, ref):
    """The reduction written out with plain NaN-aware means over images."""
    I_t = np.array([np.nanmean(I[stage == d], axis=0) for d in delays])
    I_ref = np.nanmean(I[np.isin(stage, ref)], axis=0)
    return I_t, (I_t - I_ref) / I_ref


# --- exactness of the cell layout ---------------------------------------------

def test_reduce_matches_direct_means():
    rng = np.random.default_rng(0)
    I, stage, scan, delays, ref, s, _ = fake_experiment(rng, per_cell=3)
    I[rng.random(I.shape) < 0.05] = np.nan            # scattered masked pixels
    I[:, :4] = np.nan                                  # masked low-s bins
    full = gb.reduce(gb.prepare(I, stage, scan, delays), ref)
    I_t, dI_I = direct_reduce(I, stage, delays, ref)
    np.testing.assert_allclose(full["I"], I_t, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(full["dI_I"], dI_I, rtol=1e-10, atol=1e-14, equal_nan=True)


def test_replicate_is_concatenation_of_drawn_scans():
    """Leave-one-scan-out replicates equal the reduction of the images that remain."""
    rng = np.random.default_rng(1)
    I, stage, scan, delays, ref, s, _ = fake_experiment(rng, n_scans=6)
    I[rng.random(I.shape) < 0.05] = np.nan
    reps, _ = gb.jackknife(gb.prepare(I, stage, scan, delays), ref)
    for j in range(6):
        keep = scan != j
        np.testing.assert_allclose(reps["dI_I"][j], direct_reduce(I[keep], stage[keep], delays, ref)[1],
                                   rtol=1e-5, atol=1e-7)


def test_seed_reproducible():
    rng = np.random.default_rng(2)
    I, stage, scan, delays, ref, s, _ = fake_experiment(rng)
    data = gb.prepare(I, stage, scan, delays)
    a = gb.bootstrap(data, ref, B=20, seed=7)["dI_I"]
    np.testing.assert_array_equal(a, gb.bootstrap(data, ref, B=20, seed=7)["dI_I"])
    assert not np.array_equal(a, gb.bootstrap(data, ref, B=20, seed=8)["dI_I"])


# --- checks from the design: the error bars are right ---------------------------

def test_shot_noise_floor():
    """With no drift, the image bootstrap SE of the mean I(s) equals std / sqrt(n)."""
    rng = np.random.default_rng(3)
    I, stage, scan, delays, ref, s, _ = fake_experiment(rng, drift=0.0)
    data = gb.prepare(I, stage, np.arange(len(I)), delays)
    reps = gb.bootstrap(data, ref, B=800, seed=0)
    se_boot = np.std(reps["I"].astype(float), axis=0, ddof=1)
    ratio = se_boot / gb.shot_noise_se(I, stage, delays)
    assert 0.93 < np.median(ratio) < 1.05


def _coverage(resample, drift, n_exp=60, B=300):
    hits = []
    for e in range(n_exp):
        rng = np.random.default_rng(100 + e)
        I, stage, scan, delays, ref, s, truth = fake_experiment(rng, drift=drift)
        groups = scan if resample == "scan" else np.arange(len(I))
        data = gb.prepare(I, stage, groups, delays)
        full = gb.reduce(data, ref)
        band = gb.summarize(gb.bootstrap(data, ref, B=B, seed=e)["dI_I"], full["dI_I"])
        post = slice(3, None)
        hits.append(((truth[post] >= band["lo"][post]) & (truth[post] <= band["hi"][post])).mean())
    return float(np.mean(hits))


def test_scan_bootstrap_covers_truth_with_drift():
    """The 95% band from whole scans holds the true dI/I about 95% of the time, even with drift;
    resampling single images ignores the drift and under-covers."""
    scan_cov = _coverage("scan", drift=0.1)
    image_cov = _coverage("image", drift=0.1)
    assert 0.90 < scan_cov < 0.99
    assert image_cov < 0.88


def _pooled_z(n_exp=25, B=300, drift=0.1):
    """z at three s points of the pre-t0 delays kept out of the reference, pooled over independent
    experiments. One experiment's z values are strongly correlated across s (the drift is smooth in s),
    so a single experiment says little about the spread of z."""
    zn, zs = [], []
    for e in range(n_exp):
        rng = np.random.default_rng(500 + e)
        I, stage, scan, delays, ref, s, _ = fake_experiment(rng, n_scans=30, n_delays=8, n_pre=8, drift=drift)
        ref, test = delays[::2], delays[1::2]
        rows, cols = np.isin(delays, test), [0, 20, 39]
        data = gb.prepare(I, stage, scan, delays)
        full = gb.reduce(data, ref)
        se = gb.summarize(gb.bootstrap(data, ref, B=B, seed=e)["dI_I"], full["dI_I"])["se"]
        zn.append((full["dI_I"] / se)[rows][:, cols].ravel())
        zs.append(gb.split_half(I, stage, scan, delays, ref, B=B, seed=e)[rows][:, cols].ravel())
    return np.concatenate(zn), np.concatenate(zs)


def test_null_and_split_half():
    """Signal over SE at no-signal delays, and odd-minus-even scans over their combined SE, both behave like
    N(0, 1). The spread is a little above 1 because the SE is itself estimated from 15-30 scans (Student t)."""
    zn, zs = _pooled_z()
    frac, std = gb.null_test(zn, np.ones_like(zn), slice(None))
    assert 0.90 < frac < 0.98 and 0.9 < std < 1.2
    assert 0.90 < np.mean(np.abs(zs) < 2) < 0.98 and 0.9 < np.std(zs) < 1.25


def test_drift_ratio():
    rng = np.random.default_rng(6)
    args = fake_experiment(rng, drift=0.0)
    I, stage, scan, delays, ref = args[:5]
    assert 0.85 < gb.drift_ratio(I, stage, scan, delays, ref, B=300) < 1.15
    rng = np.random.default_rng(6)
    I, stage, scan, delays, ref = fake_experiment(rng, drift=0.1)[:5]
    assert gb.drift_ratio(I, stage, scan, delays, ref, B=300) > 1.2


# --- dsM: fixed scale and baseline ----------------------------------------------

def test_dsm_uses_one_fixed_scale():
    rng = np.random.default_rng(7)
    I, stage, scan, delays, ref, s, _ = fake_experiment(rng)
    I_at = np.ones_like(s)
    data = gb.prepare(I, stage, scan, delays)
    full = gb.reduce(data, ref, s=s, I_at=I_at, degree=2)
    assert np.nanmax(np.abs(full["dsM"])) == pytest.approx(1.0)
    reps = gb.bootstrap(data, ref, B=200, seed=0, s=s, I_at=I_at, degree=2, scale=full["scale"])
    # every replicate is in the full data's units, not rescaled to its own maximum
    assert np.std(np.nanmax(np.abs(reps["dsM"]), axis=(1, 2))) > 0
    err = gb.summarize(reps["dsM"], full["dsM"])
    assert np.nanmedian(np.abs(err["bias_over_se"])) < 0.25


def test_baseline_removes_polynomial():
    s = np.linspace(1, 10, 50)
    y = np.stack([np.sin(s), np.cos(s)])
    poly = 0.3 - 0.02 * s + 0.004 * s ** 2
    out = gb._poly_baseline(y + poly, s, 2)
    np.testing.assert_allclose(out, gb._poly_baseline(y, s, 2), atol=1e-10)
    y2 = y + poly
    y2[0, :5] = np.nan
    assert np.all(np.isnan(gb._poly_baseline(y2, s, 2)[0, :5]))


def test_self_normalize_removes_per_image_scale():
    rng = np.random.default_rng(8)
    I = rng.random((5, 120)) + 1
    scaled = I * rng.uniform(0.5, 2, size=(5, 1))
    np.testing.assert_allclose(gb.self_normalize(scaled), gb.self_normalize(I))
    np.testing.assert_allclose(np.nansum(gb.self_normalize(I)[:, 50:100], axis=1), 1.0)


# --- end to end on the synthetic image set --------------------------------------

def test_end_to_end_from_process_files(gued_synth, synthetic, tmp_path):
    import process_all

    fname = str(tmp_path / "boot.h5")
    process_all.process_files(synthetic.files, fname, "synthetic", group_size=10)
    d = gb.load_processed(fname, "synthetic")
    I = gb.self_normalize(d["I"])
    delays = np.unique(d["stage_positions"])
    ref = delays[:2]                                   # the two delays before t0
    data = gb.prepare(I, d["stage_positions"], d["scan_ids"], delays)
    full = gb.reduce(data, ref)
    reps = gb.bootstrap(data, ref, B=100, seed=0)
    err = gb.summarize(reps["dI_I"], full["dI_I"])
    assert reps["dI_I"].shape == (100, len(delays), I.shape[1])
    s_ok = np.isfinite(full["dI_I"][-1])
    assert s_ok.sum() > 30
    assert np.all(err["se"][-1][s_ok] > 0)
    # the largest signal (last delay) stands well above its error bars somewhere
    assert np.nanmax(np.abs(full["dI_I"][-1] / err["se"][-1])) > 5


def test_jackknife_agrees_with_bootstrap():
    rng = np.random.default_rng(9)
    I, stage, scan, delays, ref, s, _ = fake_experiment(rng, n_scans=30, drift=0.1)
    data = gb.prepare(I, stage, scan, delays)
    full = gb.reduce(data, ref)
    se_boot = gb.summarize(gb.bootstrap(data, ref, B=1000, seed=0)["dI_I"], full["dI_I"])["se"]
    _, se_jack = gb.jackknife(data, ref)
    r = se_jack["dI_I"][3:] / se_boot[3:]
    assert 0.9 < np.median(r) < 1.15


def test_one_image_per_delay_per_scan():
    """With one image per delay in each scan, drift moves the reference and the delays together and partly
    cancels in dI/I: the scan bootstrap still covers about 95%, the image bootstrap's bands are too wide."""
    ratios, hits = [], {"scan": [], "image": []}
    for e in range(40):
        rng = np.random.default_rng(100 + e)
        I, stage, scan, delays, ref, s, truth = fake_experiment(rng, n_scans=30, n_delays=12, n_pre=4, per_cell=1,
                                                                drift=0.1, tau=30)
        for mode, groups in (("scan", scan), ("image", np.arange(len(I)))):
            data = gb.prepare(I, stage, groups, delays)
            full = gb.reduce(data, ref)
            band = gb.summarize(gb.bootstrap(data, ref, B=300, seed=e)["dI_I"], full["dI_I"])
            hits[mode].append(((truth[4:] >= band["lo"][4:]) & (truth[4:] <= band["hi"][4:])).mean())
        if e < 5:
            ratios.append(gb.drift_ratio(I, stage, scan, delays, ref, B=300))
    assert 0.90 < np.mean(hits["scan"]) < 0.99
    assert np.mean(hits["image"]) > 0.975
    assert np.mean(ratios) < 0.85
