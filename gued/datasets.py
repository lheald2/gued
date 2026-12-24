"""Synthetic gas-phase UED data for the tests, the sample input files and the tutorials.

    python -m gued.datasets samples/demo_data

writes the images that samples/demo_3.7MeV.in reads. Builds small detector images with a known beam center and a known
diffraction signal, so tests can check gued against ground truth without
shipping any real data. Pure numpy: nothing here imports gued, so the code
under test never checks itself.

Physics is deliberately simple. Atomic scattering amplitudes use the
screened-Coulomb (Wentzel) form f(s) = 2 Z / (a0 (s^2 + 1/R^2)) with
R = 0.885 a0 Z^(-1/3), not ELSEPA. The patterns are realistic in shape
(falling I_at, oscillating I_mol), not quantitatively correct for any
beam energy.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

A0 = 0.529177  # Bohr radius, Angstrom
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17, "Br": 35, "I": 53}

# CF3I geometry, same values as gued/data/molecules/CF3I.csv (Angstrom).
CF3I = (
    ("C", (1.1532298, -0.0007255, -0.0003347)),
    ("I", (-1.0193249, 0.0006853, 0.0001262)),
    ("F", (1.6533487, 1.2880786, -0.084105)),
    ("F", (1.6545753, -0.7174814, -1.0739162)),
    ("F", (1.6543296, -0.5705573, 1.1582301)),
)


def form_factor(symbol, s):
    """Screened-Coulomb electron scattering amplitude (arbitrary units)."""
    z = Z[symbol]
    r_screen = 0.885 * A0 * z ** (-1.0 / 3.0)
    return 2.0 * z / (A0 * (s**2 + 1.0 / r_screen**2))


def iam(atoms, s, broken_pairs=()):
    """Independent-atom-model I_at(s) and I_mol(s).

    broken_pairs lists index pairs (i, j) whose interference term is dropped,
    which mimics a dissociated bond.
    """
    s = np.asarray(s, dtype=float)
    syms = [a for a, _ in atoms]
    xyz = np.array([p for _, p in atoms], dtype=float)
    f = np.array([form_factor(a, s) for a in syms])
    i_at = np.sum(f**2, axis=0)
    broken = {tuple(sorted(p)) for p in broken_pairs}
    i_mol = np.zeros_like(s)
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            if (i, j) in broken:
                continue
            r = np.linalg.norm(xyz[i] - xyz[j])
            i_mol += 2.0 * f[i] * f[j] * np.sinc(s * r / np.pi)  # np.sinc(x) = sin(pi x)/(pi x)
    return i_at, i_mol


@dataclass
class SyntheticRun:
    name: str          # run label: "1", "2" or "10"
    lab_time: float    # acquisition order in arbitrary seconds
    files: list = field(default_factory=list)


@dataclass
class SyntheticUED:
    """Everything a test needs: images, files on disk, and the ground truth."""

    images: np.ndarray            # (N, ny, nx) uint16, in acquisition order
    stage_positions: np.ndarray   # (N,) mm
    file_order: np.ndarray        # (N,) image number from the file name
    run_of_image: np.ndarray      # (N,) run label per image
    center: tuple                 # true beam center (x, y), sub-pixel
    beam_block_radius: float      # pixels
    ds: float                     # s per pixel, 1/Angstrom
    s: np.ndarray                 # s at integer radius r = 0 .. r_max
    profile_ground: np.ndarray    # noiseless ground-state radial profile I(r), background included
    profile_by_delay: dict        # stage position -> noiseless I(r)
    dI_I_by_delay: dict           # stage position -> true (I - I_ground)/I_ground
    t0_stage: float               # delays with stage < t0_stage carry no signal
    background: float             # flat background level, counts
    hot_pixels: np.ndarray        # (K, 2) (row, col), stuck high in every image
    xray_image: int               # index of the image with the planted x-ray hit
    xray_pixels: np.ndarray       # (M, 2) (row, col) of that hit
    root: Path = None             # folder holding the run folders
    runs: list = field(default_factory=list)

    @property
    def files(self):
        return [f for run in self.runs for f in run.files]

    @property
    def hot_pixel_mask(self):
        mask = np.zeros(self.images.shape[1:], dtype=bool)
        mask[self.hot_pixels[:, 0], self.hot_pixels[:, 1]] = True
        return mask


def make_synthetic_ued(
    root=None,
    shape=(128, 128),
    center=(63.3, 66.7),
    stage_positions=(100.0, 100.5, 101.0, 101.5, 102.0),
    t0_stage=100.75,
    excited_fraction=(0.0, 0.0, 0.1, 0.2, 0.3),
    run_names=("1", "2", "10"),
    images_per_delay_per_run=2,
    s_max=12.0,
    peak_counts=20000.0,
    background=500.0,
    beam_block_radius=8.0,
    seed=20261215,
):
    """Build a synthetic dataset; write tifs under root if given.

    Signal model: a fraction p of molecules lose the C-I bond (the C-I, I-F
    interference terms vanish) for delays after t0. Delays before t0 carry no
    signal. ΔI/I is therefore known exactly for every delay.
    """
    rng = np.random.default_rng(seed)
    ny, nx = shape
    cx, cy = center
    r_max_pix = int(np.ceil(np.hypot(max(cx, nx - cx), max(cy, ny - cy))))
    ds = s_max / min(cx, cy, nx - cx, ny - cy)  # s_max at the nearest edge

    # Radial profiles on a fine grid, then sampled per pixel by interpolation.
    r_grid = np.arange(0, r_max_pix + 2, dtype=float)
    s_grid = np.maximum(r_grid * ds, 1e-6)
    i_at, i_mol = iam(CF3I, s_grid)
    _, i_mol_diss = iam(CF3I, s_grid, broken_pairs=[(0, 1), (1, 2), (1, 3), (1, 4)])
    scale = peak_counts / (i_at + i_mol)[int(beam_block_radius) + 1]

    profile_ground = scale * (i_at + i_mol) + background
    profile_by_delay, dI_I_by_delay = {}, {}
    for stage, p in zip(stage_positions, excited_fraction):
        prof = scale * (i_at + (1 - p) * i_mol + p * i_mol_diss) + background
        profile_by_delay[stage] = prof
        dI_I_by_delay[stage] = (prof - profile_ground) / profile_ground

    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy)
    block = rr <= beam_block_radius

    hot_pixels = np.array([[10, 20], [100, 30], [40, 110], [90, 95]])
    xray_pixels = np.array([[30, 80], [30, 81], [31, 80], [31, 81]])

    images, stages, orders, run_of_image, runs = [], [], [], [], []
    n = 0
    for k, run_name in enumerate(run_names):
        run = SyntheticRun(name=run_name, lab_time=1000.0 * k)
        for _ in range(images_per_delay_per_run):
            for stage in stage_positions:
                expected = np.interp(rr, r_grid, profile_by_delay[stage])
                expected[block] = background  # beam block shadow
                img = rng.poisson(expected).astype(float)
                img[hot_pixels[:, 0], hot_pixels[:, 1]] = 60000
                images.append(img)
                n += 1
                stages.append(stage)
                orders.append(n)
                run_of_image.append(run_name)
        runs.append(run)

    images = np.array(images)
    xray_image = len(images) // 2
    images[xray_image, xray_pixels[:, 0], xray_pixels[:, 1]] += 20000
    images = np.clip(images, 0, 65535).astype(np.uint16)

    data = SyntheticUED(
        images=images,
        stage_positions=np.array(stages),
        file_order=np.array(orders),
        run_of_image=np.array(run_of_image),
        center=(cx, cy),
        beam_block_radius=beam_block_radius,
        ds=ds,
        s=r_grid * ds,
        profile_ground=profile_ground,
        profile_by_delay=profile_by_delay,
        dI_I_by_delay=dI_I_by_delay,
        t0_stage=t0_stage,
        background=background,
        hot_pixels=hot_pixels,
        xray_image=xray_image,
        xray_pixels=xray_pixels,
        runs=runs,
    )

    if root is not None:
        _write_tifs(data, Path(root))
    return data


def _write_tifs(data, root):
    """Write one folder per run, files named like real ANDOR output:
    ANDOR1_Delay_<image number>_<stage position>_0001.tif
    """
    import tifffile

    data.root = root
    for run in data.runs:
        folder = root / run.name
        folder.mkdir(parents=True, exist_ok=True)
        idx = np.where(data.run_of_image == run.name)[0]
        for i in idx:
            name = f"ANDOR1_Delay_{data.file_order[i]:03d}_{data.stage_positions[i]:.8f}_0001.tif"
            path = folder / name
            tifffile.imwrite(path, data.images[i])
            run.files.append(str(path))


def make_demo(folder=None):
    """The demo data set: 20 scans of 5 delays, one 256 x 256 image each. Writes the images if folder is given."""
    return make_synthetic_ued(root=folder, shape=(256, 256), center=(126.6, 133.4), beam_block_radius=16.0,
                              run_names=tuple(str(k) for k in range(1, 21)), images_per_delay_per_run=1)


@dataclass
class DelayScans:
    """What make_delay_scans wrote, and the values it used."""

    files: list             # image files, in acquisition order
    stage_positions: list   # mm, the stage positions every scan visits
    t0_stages: np.ndarray   # mm, true time zero of each scan
    delay_sign: int         # 1: delay grows with stage position, -1: it falls
    fwhm_ps: float          # time resolution, full width at half maximum
    max_fraction: float     # fraction of molecules without a C-I bond long after time zero


def make_delay_scans(folder, n_scans=12, t0_stage=100.0, drift_ps=0.5, fwhm_ps=0.4, delay_sign=-1, max_fraction=0.3,
                     step_ps=0.2, seed=20261223):
    """
    A fine delay scan around time zero, for finding t0: n_scans scans of 21 delays, one 256 x 256 image each.

    The signal rises as an error function of width fwhm_ps. Time zero drifts evenly by drift_ps over the scans,
    centered on t0_stage. Needs scipy.
    """
    from scipy.special import erf

    mm_per_ps = 0.299792458 / 2  # stage travel for 1 ps: the light covers the distance twice
    stages = np.round(t0_stage + delay_sign * mm_per_ps * step_ps * (np.arange(21) - 8), 4)
    t0_stages = t0_stage + mm_per_ps * drift_ps * np.linspace(-0.5, 0.5, n_scans)
    files = []
    for k, t0 in enumerate(t0_stages):
        delays = delay_sign * (stages - t0) / mm_per_ps
        fraction = max_fraction * 0.5 * (1 + erf(2 * np.sqrt(np.log(2)) * delays / fwhm_ps))
        scan = make_synthetic_ued(shape=(256, 256), center=(126.6, 133.4), beam_block_radius=16.0,
                                  stage_positions=tuple(stages), t0_stage=t0, excited_fraction=tuple(fraction),
                                  run_names=(f"{k + 1:02d}",), images_per_delay_per_run=1, seed=seed + k)
        scan.file_order = scan.file_order + k * len(stages)
        _write_tifs(scan, Path(folder))
        files += scan.files
    return DelayScans(files, sorted(stages.tolist()), t0_stages, delay_sign, fwhm_ps, max_fraction)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: python -m gued.datasets FOLDER")
    if Path(sys.argv[1]).exists() and any(Path(sys.argv[1]).iterdir()):
        sys.exit(f"{sys.argv[1]} is not empty; choose a new folder")
    demo = make_demo(sys.argv[1])
    print(f"Wrote {len(demo.files)} images to {sys.argv[1]}")
