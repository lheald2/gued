"""The jobs behind the gued command: process, reduce, theory and bootstrap.

Each takes the flat parameter dictionary from gued.utils.parser and writes one group of the output .h5 file, together
with every parameter, the gued version and the git commit, so a result can be rebuilt.

    processed    per-image I(s), centers, delays and scan ids (gued.process)
    reduced      mean I(s) per delay, the reference, dI/I and, with a molecule and s_per_pixel, dsM
    theory       I_at, I_mol and sM of the molecule
    bootstrap    standard errors and 95% bands of dI/I and dsM
"""

import glob
import json
import os
import subprocess
from datetime import datetime

import h5py
import numpy as np

from . import settings
from ._version import __version__
from .process import process_files
from .reduction.delays import reference_stages, stage_to_delay
from .statistics import bootstrap as boot
from .utils.parser import InputError

JOBS = ("process", "reduce", "theory", "bootstrap")
_SETTINGS = ("separators", "center_guess", "radius_guess", "disk_radius", "threshold", "corner_radius", "check_number",
             "mask_center", "mask_radius", "added_mask", "std_factor", "beam_energy")


def apply_settings(params):
    """Puts the parameters that gued's functions read into gued.settings, starting from the defaults."""
    settings.reset()
    values = {key.upper(): params[key] for key in _SETTINGS}
    values["MAX_PROCESSORS"] = params["nproc"]
    if "," in values["SEPARATORS"]:
        values["SEPARATORS"] = [s.strip() for s in values["SEPARATORS"].split(",")]
    settings.update(**values)


def _need(params, job, *keys):
    missing = [k for k in keys if params[k] is None]
    if missing:
        raise InputError(f"the {job} job needs {', '.join(missing)} in the input file")


def git_commit():
    """Commit of the gued checkout in use, with '-dirty' after local changes, or 'unknown' for an installed copy."""
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        return subprocess.run(["git", "-C", here, *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        git("ls-files", "--error-unmatch", "__init__.py")  # this copy of gued is tracked, not just inside some repo
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _stamp(group, params):
    group.attrs["parameters"] = json.dumps(params, sort_keys=True)
    group.attrs["gued_version"] = __version__
    group.attrs["git_commit"] = git_commit()
    group.attrs["created"] = datetime.now().astimezone().isoformat(timespec="seconds")


def _write(params, name, arrays):
    """Writes a computed group, replacing the one of an earlier run."""
    with h5py.File(params["h5_file"], "a") as f:
        if name in f:
            print(f"Replacing the earlier '{name}' results in {params['h5_file']}")
            del f[name]
        group = f.create_group(name)
        for key, value in arrays.items():
            group.create_dataset(key, data=value)
        _stamp(group, params)


def _has_group(params, name):
    if not os.path.isfile(params["h5_file"]):
        return False
    with h5py.File(params["h5_file"], "r") as f:
        return name in f


def process(params):
    """Images to azimuthal averages. Stops if the output file already holds processed images."""
    _need(params, "process", "data_dir", "h5_file")
    if _has_group(params, "processed"):
        raise InputError(f"{params['h5_file']} already holds processed images. Choose another h5_file, or run the "
                         f"later jobs on it with --job reduce, theory or bootstrap.")
    pattern = os.path.join(params["data_dir"], params["file_pattern"])
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise InputError(f"no files match {pattern}")
    process_files(files, params["h5_file"], "processed", group_size=params["images_per_run"],
                  max_images=params["max_images"] or None, images_per_scan=params["images_per_scan"] or None,
                  smooth_centers=params["smooth_centers"], center_breaks=params["center_breaks"],
                  group_note="Processed by the gued command line")
    with h5py.File(params["h5_file"], "a") as f:
        _stamp(f["processed"], params)


def load_molecule(name):
    """Coordinates and number of atoms, from a path or from the structures shipped with gued."""
    from .theory.structures import load_molecular_structure
    path = name if os.path.isfile(name) else os.path.join(settings.MOLECULES, name)
    stem, ext = os.path.splitext(path)
    if ext not in (".xyz", ".csv"):
        raise InputError(f"molecule {name} must be an .xyz or .csv file")
    if not os.path.isfile(path):
        raise InputError(f"molecule {name} is neither a file nor a structure shipped with gued ({settings.MOLECULES})")
    return load_molecular_structure("", stem, ext)


def _atomic(params, s):
    """I_at on the experimental s grid, NaN past s_max or the form factor tables."""
    from .theory import form_factors
    from .theory.iam import get_I_atomic
    coor, n_atoms = load_molecule(params["molecule"])
    out = np.full(len(s), np.nan)
    ok = s <= min(params["s_max"], form_factors.S_THEORY[-1] * 1e-10)
    out[ok] = get_I_atomic(coor, n_atoms, s[ok])[0]
    return out


def _load_for_reduction(params, job):
    _need(params, job, "h5_file", "n_ref", "t0_stage", "delay_sign")
    if not _has_group(params, "processed"):
        raise InputError(f"{params['h5_file']} has no processed images yet. Run --job process first.")
    raw = boot.load_processed(params["h5_file"], "processed")
    I = boot.self_normalize(raw["I"], params["norm_range"])
    if np.all(np.isnan(I)):
        raise InputError(f"norm_range {params['norm_range']} covers no valid bins; I(s) has {I.shape[1]} bins")
    raw["dropped"] = np.array([], dtype=int)
    if params["outlier_threshold"] is not None:
        bad = boot.find_outliers(I, raw["stage_positions"], params["outlier_threshold"])
        raw["dropped"] = np.sort(raw["file_numbers"][bad])
        for key in ("stage_positions", "scan_ids", "file_numbers"):
            raw[key] = raw[key][~bad]
        I = I[~bad]
        if len(I) == 0:
            raise InputError(f"outlier_threshold {params['outlier_threshold']:g} leaves no images")
    stages = np.unique(raw["stage_positions"])
    delays = stage_to_delay(stages, params["t0_stage"], params["delay_sign"])
    stages = stages[np.argsort(delays)]  # rows run from the earliest delay to the latest
    try:
        ref = reference_stages(stages, params["t0_stage"], params["delay_sign"], params["n_ref"])
    except ValueError as err:
        raise InputError(str(err)) from None
    kw = {}
    if params["molecule"] and params["s_per_pixel"]:
        s = np.arange(I.shape[1]) * params["s_per_pixel"]
        kw = dict(s=s, I_at=_atomic(params, s), degree=params["poly_degree"])
    if params["baseline_degree"] is not None:
        lo, hi = params["baseline_range"] or (0, I.shape[1])
        used = np.isfinite(I[:, max(lo, 0):hi]).any(axis=0).sum() if lo < hi else 0
        if used <= params["baseline_degree"]:
            raise InputError(f"baseline_range covers {used} bins with data, too few for baseline_degree "
                             f"{params['baseline_degree']}")
        kw.update(dI_degree=params["baseline_degree"], dI_bins=params["baseline_range"])
    elif params["baseline_range"] is not None:
        raise InputError("baseline_range is given without baseline_degree")
    return raw, I, stages, np.sort(delays), ref, kw


def reduce(params):
    """Mean I(s) per delay, the reference, dI/I and dsM."""
    raw, I, stages, delays, ref, kw = _load_for_reduction(params, "reduce")
    out = boot.reduce(boot.prepare(I, raw["stage_positions"], raw["scan_ids"], stages), ref, **kw)
    out.update(stage_positions=stages, delays_ps=delays, reference_stages=ref, dropped_files=raw["dropped"])
    if "s" in kw:
        out["s"] = kw["s"]
    _write(params, "reduced", out)
    print(f"Reduced {len(I)} images at {len(stages)} delays ({delays[0]:.2f} to {delays[-1]:.2f} ps), reference: "
          f"{len(ref)} earliest delays")
    if params["outlier_threshold"] is not None:
        shown = ", ".join(map(str, raw["dropped"][:20])) + (", ..." if len(raw["dropped"]) > 20 else "")
        print(f"Left out {len(raw['dropped'])} outlier images" + (f" (file numbers {shown})" if shown else ""))
    if "s" not in kw:
        print("dsM was skipped: it needs molecule and s_per_pixel")


def theory(params):
    """I_at, I_mol and sM of the molecule at the beam energy."""
    _need(params, "theory", "molecule", "h5_file")
    from .theory.iam import get_I_from_xyz
    coor, n_atoms = load_molecule(params["molecule"])
    I_tot, I_at, I_mol, s = get_I_from_xyz(coor, n_atoms, params["s_max"])
    _write(params, "theory", {"s": s, "I_total": I_tot, "I_at": I_at, "I_mol": I_mol, "sM": s * I_mol / I_at})
    print(f"Simulated {os.path.basename(params['molecule'])} at {params['beam_energy']:g} keV")


def bootstrap(params):
    """Standard errors and 95% bands of dI/I and dsM."""
    raw, I, stages, delays, ref, kw = _load_for_reduction(params, "bootstrap")
    groups = raw["scan_ids"] if params["resample"] == "scan" else np.arange(len(I))
    n = len(np.unique(groups))
    if n < 2:
        raise InputError(f"the bootstrap needs at least 2 {params['resample']}s, the data has {n}")
    if n < 15:
        print(f"Warning: only {n} {params['resample']}s. Bootstrap errors from so few tend to be too small.")
    data = boot.prepare(I, raw["stage_positions"], groups, stages)
    full = boot.reduce(data, ref, **kw)
    reps = boot.bootstrap(data, ref, B=params["n_boot"], seed=params["random_seed"], scale=full.get("scale", 1.0), **kw)
    out = {"stage_positions": stages, "delays_ps": delays}
    for key in ("dI_I", "dsM"):
        if key in full:
            stats = boot.summarize(reps[key], full[key])
            out[key] = full[key]
            out.update({f"{key}_{name}": stats[name] for name in ("se", "lo", "hi", "bias")})
    if "s" in kw:
        out["s"] = kw["s"]
    _write(params, "bootstrap", out)
    print(f"Bootstrapped {n} {params['resample']}s, {params['n_boot']} replicates")


def run(params, job="all"):
    """Runs one job, or all that the input file has the values for. Returns the names of the jobs that ran."""
    if job != "all":
        names = [job]
    else:
        names = ["process"]
        skipped = {}
        if None in (params["n_ref"], params["t0_stage"], params["delay_sign"]):
            skipped["reduce and bootstrap"] = "n_ref, t0_stage and delay_sign"
        else:
            names += ["reduce", "bootstrap"]
        if params["molecule"] is None:
            skipped["theory"] = "molecule"
        else:
            names.insert(-1 if "bootstrap" in names else len(names), "theory")
        for what, why in skipped.items():
            print(f"Skipping {what}: the input file does not give {why}")
    _need(params, names[0], "h5_file")
    os.makedirs(os.path.dirname(params["h5_file"]) or ".", exist_ok=True)
    apply_settings(params)
    for name in names:
        print(f"--- {name}")
        globals()[name](params)
    return names
