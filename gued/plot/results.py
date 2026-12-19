"""Overview plot of a finished run."""

import os

import h5py
import matplotlib.pyplot as plt
import numpy as np

from ..utils.parser import InputError


def plot_results(h5_file, png_file=None):
    """
    Plots dI/I (and dsM) against s and delay, with the last delay and its 95% band, from the file gued writes.

    RETURNS:

    png_file (str):
        the image written. Default: next to h5_file, with the ending .png
    """
    png_file = png_file or os.path.splitext(h5_file)[0] + ".png"
    with h5py.File(h5_file, "r") as f:
        if "reduced" not in f:
            raise InputError(f"{h5_file} has no reduced data to plot; run --job reduce first")
        red = {k: f["reduced"][k][()] for k in f["reduced"]}
        err = {k: f["bootstrap"][k][()] for k in f["bootstrap"]} if "bootstrap" in f else {}
    keys = [k for k in ("dI_I", "dsM") if k in red]
    x, xlabel = (red["s"], "s (1/Å)") if "s" in red else (np.arange(red["I"].shape[1]), "Radius (pixels)")
    fig, axes = plt.subplots(len(keys), 2, figsize=(11, 3.8 * len(keys)), squeeze=False, layout="constrained")
    for row, key in zip(axes, keys):
        label = {"dI_I": "ΔI/I", "dsM": "ΔsM (scaled to max 1)"}[key]
        z = red[key]
        lim = np.nanpercentile(np.abs(z), 98) if np.isfinite(z).any() else 1
        mesh = row[0].pcolormesh(x, red["delays_ps"], z, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        fig.colorbar(mesh, ax=row[0], label=label)
        valid = x[np.isfinite(z).any(axis=0)]
        row[0].set(xlabel=xlabel, ylabel="Delay (ps)")
        if len(valid):
            row[0].set_xlim(valid[0], valid[-1])
        row[1].axhline(0, color="0.7", lw=0.8)
        row[1].plot(x, z[-1], color="C0", lw=1.5, label=f"{red['delays_ps'][-1]:.2f} ps")
        if f"{key}_lo" in err and err[f"{key}_lo"].shape == z.shape:
            row[1].fill_between(x, err[f"{key}_lo"][-1], err[f"{key}_hi"][-1], color="C0", alpha=0.25, lw=0,
                                label="95% band")
        row[1].set(xlabel=xlabel, ylabel=label, ylim=(-2 * lim, 2 * lim))
        row[1].legend(frameon=False)
    fig.savefig(png_file, dpi=150)
    plt.close(fig)
    return png_file
