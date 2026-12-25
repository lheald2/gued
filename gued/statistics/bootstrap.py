"""
Bootstrap error bars for gued.

Resamples whole delay scans (or single images, for comparison) of the per-image azimuthal averages that
gued.process.process_files saves, reruns every step that pools images in each replicate (mean per delay,
reference, dI/I, dsM and its polynomial baseline), and reads standard errors, percentile bands, bias and
covariance off the replicates.

Images taken close together share slow drifts in beam current, fluence, gas density and pointing, so they are
not independent. A scan holds its own reference delays and all delays taken close in time, so resampling whole
scans keeps that drift the way a repeat measurement would. Resampling single images ignores it, and its error
bars can be wrong either way: too small when consecutive images share a delay and its drift, too large when
each scan takes one image per delay, since drift then moves the reference and the delays together and partly
cancels in dI/I. Compare the two with drift_ratio.

Typical use:

    from gued.statistics import bootstrap as gb
    d = gb.load_processed("run.h5", "s1")
    I = gb.self_normalize(d["I"])
    delays = np.unique(d["stage_positions"])
    ref = delays[:10]                                     # reference delays chosen by time, before t0
    data = gb.prepare(I, d["stage_positions"], d["scan_ids"], delays)
    full = gb.reduce(data, ref, s=s, I_at=I_at, degree=4)
    reps = gb.bootstrap(data, ref, B=1000, seed=0, s=s, I_at=I_at, degree=4, scale=full["scale"])
    err = gb.summarize(reps["dsM"], full["dsM"])
"""

import numpy as np
import warnings

from ..utils.data_io import read_combined_data


# --- loading and per-image steps (run once, outside the bootstrap) -----------

def load_processed(file_name, group_name, run_numbers="all"):
    """
    Reads per-image I(s), stage positions, scan ids and file numbers saved by gued.process.process_files.

    RETURNS:

    data (dict):
        'I' (n_images, n_s), 'stage_positions', 'scan_ids', 'file_numbers', in run (lab-time) order
    """
    names = ["I", "stage_positions", "scan_ids", "file_numbers"]
    data = read_combined_data(file_name, group_name, names, run_numbers=run_numbers)
    return {k: np.asarray(data[k]) for k in names}


def self_normalize(I, norm_range=(50, 100)):
    """
    Scales each image's I(s) so its sum over the bins norm_range[0]:norm_range[1] is 1.

    Images from get_azimuthal_average_pool(normalize=True) are already scaled by a per-image factor times a
    constant shared by their processing group. Normalizing each image by its own sum removes both, so images
    from different groups sit on one scale.
    """
    I = np.asarray(I, dtype=float)
    lo, hi = norm_range
    total = np.nansum(I[:, lo:hi], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = I / total[:, None]
    out[total <= 0] = np.nan
    return out


def find_outliers(I, stage_positions, threshold, n_bands=10):
    """
    Finds images whose I(s) differs strongly from the other images at the same delay, such as one whose background
    was raised by an x-ray hit in a corner.

    The s bins that hold data are split into n_bands bands of equal width. In each band, the image's mean I(s) is
    compared with the median image at its own delay, so a real change with delay is not taken for an outlier. An
    image is an outlier if any band is off by more than threshold robust standard deviations (1.4826 times the
    median absolute deviation over all images). Delays with fewer than three images are not checked.

    ARGUMENTS:

    I (2d array):
        per-image I(s), (n_images, n_s), already self-normalized
    stage_positions (1d array):
        stage position of each image
    threshold (float):
        number of robust standard deviations. Slow drifts widen the tails, so use a high value: start near 10.

    OPTIONAL ARGUMENTS:

    n_bands (int):
        number of bands

    RETURNS:

    outliers (1d boolean array):
        True for images to leave out
    """
    if threshold <= 0:
        raise ValueError("threshold must be above 0")
    I = np.asarray(I, dtype=float)
    stage_positions = np.asarray(stage_positions)
    bins = np.flatnonzero(np.isfinite(I).any(axis=0))
    outliers = np.zeros(len(I), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for band in np.array_split(bins, min(n_bands, len(bins)) or 1):
            level = np.nanmean(I[:, band], axis=1)
            off = np.full(len(I), np.nan)
            for d in np.unique(stage_positions):
                here = stage_positions == d
                if here.sum() >= 3:  # with two, the median cannot tell which one is wrong
                    off[here] = level[here] - np.nanmedian(level[here])
            spread = 1.4826 * np.nanmedian(np.abs(off))
            if spread > 0:
                outliers |= np.abs(off) > threshold * spread
    return outliers


# --- data layout for fast replicates ------------------------------------------

def prepare(I, stage_positions, groups, delays=None):
    """
    Sums and counts of I(s) for every (group, delay) cell that holds images, so a replicate is a weight per group.

    A replicate that draws group g w_g times has, at each delay, mean = sum_g w_g S_gd / sum_g w_g N_gd, which
    is exactly the NaN-aware mean over the concatenated images of the drawn groups.

    ARGUMENTS:

    I (2d array):
        per-image I(s), (n_images, n_s), already self-normalized
    stage_positions (1d array):
        stage position of each image
    groups (1d array):
        resampling unit of each image: scan ids for the scan bootstrap, np.arange(n_images) for single images

    OPTIONAL ARGUMENTS:

    delays (1d array):
        stage positions to keep, in the order the output rows should have. Default: np.unique(stage_positions)

    RETURNS:

    data (dict):
        'S' and 'N' (n_cells, n_s) sums and counts of finite values, 'cell_group' and 'cell_delay' (n_cells,)
        indices, 'groups', 'delays'
    """
    I = np.asarray(I, dtype=float)
    stage_positions = np.asarray(stage_positions)
    groups = np.asarray(groups)
    if not (len(I) == len(stage_positions) == len(groups)):
        raise ValueError("I, stage_positions and groups must have the same length")
    if delays is None:
        delays = np.unique(stage_positions)
    delays = np.asarray(delays)
    group_ids, g_index = np.unique(groups, return_inverse=True)
    d_index = np.full(len(stage_positions), -1)
    for k, d in enumerate(delays):
        d_index[stage_positions == d] = k
    keep = d_index >= 0
    cells, c_index = np.unique(np.stack([g_index[keep], d_index[keep]], axis=1), axis=0, return_inverse=True)
    c_index = c_index.ravel()
    finite = np.isfinite(I[keep])
    S = np.zeros((len(cells), I.shape[1]))
    N = np.zeros_like(S)
    np.add.at(S, c_index, np.where(finite, I[keep], 0.0))
    np.add.at(N, c_index, finite.astype(float))
    return {"S": S, "N": N, "cell_group": cells[:, 0], "cell_delay": cells[:, 1],
            "groups": group_ids, "delays": delays}


# --- the reduction every replicate reruns -------------------------------------

def _poly_baseline(y, s, degree, bins=None):
    """
    Subtracts a least-squares polynomial in s from every row of y (NaN-aware), like gued.poly_fit. With bins, the
    fit uses only bins[0]:bins[1], and the polynomial is still subtracted from every bin.
    """
    used = np.ones(y.shape[-1], dtype=bool)
    if bins is not None:
        used[:] = False
        used[bins[0]:bins[1]] = True
    out = np.full_like(y, np.nan)
    rows = y.reshape(-1, y.shape[-1])
    res = out.reshape(-1, y.shape[-1])
    V = np.vander(s, degree + 1)
    finite = np.isfinite(rows) & used
    patterns, inverse = np.unique(finite, axis=0, return_inverse=True)
    for p, ok in enumerate(patterns):
        idx = np.flatnonzero(inverse.ravel() == p)
        if ok.sum() <= degree:
            continue
        coef, *_ = np.linalg.lstsq(V[ok], rows[idx][:, ok].T, rcond=None)
        res[idx] = rows[idx] - (V @ coef).T
    return out


def _reduce_weighted(data, ref_mask, w, s=None, I_at=None, degree=None, scale=1.0, dI_degree=None, dI_bins=None):
    """Reduction for a batch of weight vectors w (n_rep, n_groups)."""
    S, N = data["S"], data["N"]
    n_s = S.shape[-1]
    n_d = len(data["delays"])
    wc = w[:, data["cell_group"]]
    St = np.zeros((len(w), n_d, n_s))
    Nt = np.zeros_like(St)
    for k in range(n_d):
        c = data["cell_delay"] == k
        St[:, k] = wc[:, c] @ S[c]
        Nt[:, k] = wc[:, c] @ N[c]
    with np.errstate(divide="ignore", invalid="ignore"):
        I_t = St / Nt
        I_ref = St[:, ref_mask].sum(axis=1) / Nt[:, ref_mask].sum(axis=1)
        I_ref = I_ref[:, None, :]
        dI = I_t - I_ref
        out = {"I": I_t, "I_ref": I_ref[:, 0], "dI_I": dI / I_ref}
        if dI_degree is not None:
            # x from -1 to 1 rather than bin numbers, to keep the fit well conditioned
            out["dI_I"] = _poly_baseline(out["dI_I"], np.linspace(-1, 1, n_s), dI_degree, dI_bins)
        if s is not None and I_at is not None:
            s = np.asarray(s, dtype=float)
            if len(s) != n_s or len(I_at) != n_s:
                raise ValueError("s and I_at must have one value per s bin of I")
            dsM = s * dI / np.asarray(I_at, dtype=float)
            if degree is not None:
                dsM = _poly_baseline(dsM, s, degree)
            out["dsM"] = dsM / scale
    return out


def _ref_mask(data, ref_delays):
    ref_mask = np.isin(data["delays"], ref_delays)
    if not ref_mask.any():
        raise ValueError("none of ref_delays is in the data's delays")
    return ref_mask


def reduce(data, ref_delays, s=None, I_at=None, degree=None, scale=None, dI_degree=None, dI_bins=None):
    """
    Full-data reduction: mean I(s) per delay, the reference, dI/I and, given s and I_at, dsM = s dI / I_at.

    ARGUMENTS:

    data (dict):
        from prepare
    ref_delays (array):
        stage positions pooled into the reference I_ref(s). Choose them by delay time (before t0), not index.

    OPTIONAL ARGUMENTS:

    s (1d array), I_at (1d array):
        s grid of I and the atomic scattering on it, for dsM
    degree (int or None):
        degree of the polynomial baseline subtracted from each dsM row (gued.poly_fit). None skips it.
    scale (float or None):
        dsM is divided by this. None uses max |dsM| of the full data, returned as 'scale'; pass the same
        number to bootstrap so every replicate is in the same units.
    dI_degree (int or None):
        degree of the polynomial baseline subtracted from each dI/I row. None skips it. dsM is not changed by it.
    dI_bins (two ints or None):
        bins the dI/I baseline is fitted over, first and one past the last. None uses every bin with data.

    RETURNS:

    out (dict):
        'I' (n_delays, n_s), 'I_ref' (n_s), 'dI_I' (n_delays, n_s), and 'dsM', 'scale' when s and I_at are given
    """
    ref_mask = _ref_mask(data, ref_delays)
    w = np.ones((1, len(data["groups"])))
    out = _reduce_weighted(data, ref_mask, w, s, I_at, degree, 1.0, dI_degree, dI_bins)
    out = {k: v[0] for k, v in out.items()}
    if "dsM" in out:
        if scale is None:
            scale = float(np.nanmax(np.abs(out["dsM"])))
        out["dsM"] = out["dsM"] / scale
        out["scale"] = scale
    return out


# --- resampling ----------------------------------------------------------------

def _run_weights(data, ref_mask, weights, batch, **kw):
    reps = {}
    for start in range(0, len(weights), batch):
        part = _reduce_weighted(data, ref_mask, weights[start:start + batch], **kw)
        for k, v in part.items():
            reps.setdefault(k, []).append(v.astype(np.float32) if k != "I_ref" else v)
    return {k: np.concatenate(v) for k, v in reps.items()}


def bootstrap(data, ref_delays, B=1000, seed=0, s=None, I_at=None, degree=None, scale=1.0, batch=50, dI_degree=None,
              dI_bins=None):
    """
    Bootstrap over the groups in data: each replicate draws as many groups as there are, with replacement, and
    keeps every image of each group drawn.

    Pass data built with scan ids for the scan bootstrap, or with one group per image for the image bootstrap.
    Use the scale that reduce returned so replicates and the full-data result share units, and the same dI_degree and
    dI_bins, so every replicate refits its own dI/I baseline.

    RETURNS:

    reps (dict):
        'I', 'dI_I' and, with s and I_at, 'dsM': (B, n_delays, n_s) float32 arrays; 'I_ref' (B, n_s)
    """
    rng = np.random.default_rng(seed)
    n = len(data["groups"])
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)
    return _run_weights(data, _ref_mask(data, ref_delays), weights, batch,
                        s=s, I_at=I_at, degree=degree, scale=scale, dI_degree=dI_degree, dI_bins=dI_bins)


def jackknife(data, ref_delays, s=None, I_at=None, degree=None, scale=1.0, batch=50, dI_degree=None, dI_bins=None):
    """
    Leave-one-group-out replicates and the jackknife standard error, a cheap cross-check of the bootstrap.

    RETURNS:

    reps (dict):
        as bootstrap, with n_groups replicates
    se (dict):
        jackknife SE, sqrt((n-1)/n * sum (x_i - mean)^2), for each key of reps except 'I_ref'
    """
    n = len(data["groups"])
    weights = 1.0 - np.eye(n)
    reps = _run_weights(data, _ref_mask(data, ref_delays), weights, batch,
                        s=s, I_at=I_at, degree=degree, scale=scale, dI_degree=dI_degree, dI_bins=dI_bins)
    se = {}
    for k, v in reps.items():
        if k == "I_ref":
            continue
        v = v.astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            se[k] = np.sqrt((n - 1) / n * np.nansum((v - np.nanmean(v, axis=0)) ** 2, axis=0))
        se[k][np.all(np.isnan(v), axis=0)] = np.nan
    return reps, se


# --- from replicates to error bars ---------------------------------------------

def summarize(reps, full, level=0.95):
    """
    Standard error, percentile band and bias of an array of replicates.

    ARGUMENTS:

    reps (array):
        (B, ...) replicates
    full (array):
        the full-data value, shape reps.shape[1:]

    RETURNS:

    out (dict):
        'se' (std over replicates, ddof=1), 'lo' and 'hi' (percentile band, e.g. 2.5 and 97.5 for level 0.95),
        'bias' (replicate mean - full), 'bias_over_se'. Above about 0.25 a nonlinear step biases the estimate;
        report the full-data value with the percentile band.
    """
    reps = np.asarray(reps, dtype=float)
    alpha = 100 * (1 - level) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        se = np.nanstd(reps, axis=0, ddof=1)
        lo, hi = np.nanpercentile(reps, [alpha, 100 - alpha], axis=0)
        bias = np.nanmean(reps, axis=0) - full
        ratio = bias / se
    return {"se": se, "lo": lo, "hi": hi, "bias": bias, "bias_over_se": ratio}


def covariance(reps, delay_index=None, s_mask=None):
    """
    Covariance of the replicates across s at one delay (delay_index given), or across delays at each s bin
    (delay_index None, returns (n_s, n_delays, n_delays)). The baseline fit, any filter and the shared
    reference tie neighbouring points together, so a chi-squared fit needs this, not just the SE. A full s-by-s
    covariance needs many more replicates than s points; bin s or use few points otherwise.
    """
    reps = np.asarray(reps, dtype=float)
    if delay_index is not None:
        x = reps[:, delay_index]
        if s_mask is not None:
            x = x[:, s_mask]
        return np.cov(x, rowvar=False)
    x = reps if s_mask is None else reps[..., s_mask]
    return np.stack([np.cov(x[:, :, j], rowvar=False) for j in range(x.shape[-1])])


# --- checks that the error bars are right ---------------------------------------

def shot_noise_se(I, stage_positions, delays):
    """Analytic SE of the mean I(s) per delay, std over images / sqrt(n_images): the floor for the bootstrap."""
    I = np.asarray(I, dtype=float)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for d in delays:
            x = I[stage_positions == d]
            out.append(np.nanstd(x, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(x), axis=0)))
    return np.array(out)


def null_test(full, se, rows):
    """
    Signal over SE at delays with no signal (pre-t0 delays kept out of the reference).

    RETURNS:

    frac_within_2 (float):
        fraction of |z| < 2; about 0.95 if the error bars are right
    std_z (float):
        standard deviation of z; about 1. Well above 1 means the error bars are too small.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.asarray(full)[rows] / np.asarray(se)[rows]).ravel()
    z = z[np.isfinite(z)]
    return float(np.mean(np.abs(z) < 2)), float(np.std(z))


def split_half(I, stage_positions, scan_ids, delays, ref_delays, B=500, seed=0, key="dI_I", **kw):
    """
    Reduces odd and even scans separately, each with its own scan bootstrap, and returns
    z = (A - B) / sqrt(SE_A^2 + SE_B^2), which should look like N(0, 1) at every delay.
    """
    scan_ids = np.asarray(scan_ids)
    halves = []
    for parity in (0, 1):
        m = scan_ids % 2 == parity
        data = prepare(I[m], stage_positions[m], scan_ids[m], delays)
        full = reduce(data, ref_delays, **kw)
        if "dsM" in full:
            kw = dict(kw, scale=full["scale"])
        reps = bootstrap(data, ref_delays, B=B, seed=seed + parity, **kw)
        halves.append((full[key], summarize(reps[key], full[key])["se"]))
    (a, sa), (b, sb) = halves
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / np.sqrt(sa ** 2 + sb ** 2)


def drift_ratio(I, stage_positions, scan_ids, delays, ref_delays, B=500, seed=0, key="dI_I", **kw):
    """
    Median over (delay, s) of SE from the scan bootstrap over SE from the image bootstrap.

    Near 1: shot noise dominates and the two agree. Above 1: images taken close together at one delay share
    drift, and image-level error bars are too small. Below 1: drift is shared by the reference and the delays
    of a scan (typical when each scan takes one image per delay) and partly cancels in dI/I, which only the scan
    bootstrap credits; image-level error bars are too large. Either way, use the scan bootstrap.
    """
    stage_positions = np.asarray(stage_positions)
    se = []
    for groups in (scan_ids, np.arange(len(stage_positions))):
        data = prepare(I, stage_positions, groups, delays)
        full = reduce(data, ref_delays, **kw)
        if "dsM" in full:
            kw = dict(kw, scale=full["scale"])
        reps = bootstrap(data, ref_delays, B=B, seed=seed, **kw)
        se.append(summarize(reps[key], full[key])["se"])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = se[0] / se[1]
    return float(np.nanmedian(r[np.isfinite(r)]))
