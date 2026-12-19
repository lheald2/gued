"""Independent atom model scattering, simulations and PDF analysis.

Needs the theory extra: pip install "gued[theory]".

FORM_FACTORS, S_THEORY, BEAM_ENERGY and PATH_DCS always give the current values, after set_beam_energy too.
"""

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"gued\.theory")

from .. import settings
from ..plot.theory import plot_I_sM_PDF, plot_delay_matrix
from ..utils.data_io import add_to_h5, inspect_h5, save_data
from .form_factors import (
    TABLE, dcs_folder_label, default_dcs_path, electron_wavelength, _read_elsepa, _check_energy, import_s, read_dat_dcs,
    sym_to_no, no_to_sym, import_DCS, set_beam_energy,
)
from .structures import (
    load_molecular_structure, mol2_to_xyz, _load_xyz, get_bonds, load_freq_xyz, load_traj_xyz, load_hot_xyz,
    _get_modified_coor, load_time_evolving_xyz, load_trajectory_h5,
)
from .iam import (
    get_I_atomic, get_I_molecular, get_I_from_xyz, get_sM_and_PDF_from_I,
)
from .simulate import (
    apply_conv, static_sim, dI_I_from_trajectory, trajectory_sim, freq_sim, dissoc_sim,
)
from .xray import (
    load_form_factor, get_I_atomic_xray, get_I_molecular_xray, get_I_xray, freq_sim_xray, dissoc_sim_xray,
    dissoc_freq_sim_xray, trajectory_sim_xray,
)
from .pdf import (
    poly_fit, fit_high_s, power_fit, bandpass_filter, get_exp_sM_PDF, remove_nan_from_data, low_freq_filter,
    find_zeros, find_near_zeros, get_I_exp_at_zeros, fit_every_3_points, fit_background, rescale_along_y_axis,
    retrieve_PDF, sM_err, scan_s_calibration,
)
from .arrays import (
    get_2d_matrix, get_3d_matrix,
)


def __getattr__(name):
    from . import form_factors
    if name in ("FORM_FACTORS", "S_THEORY"):
        return getattr(form_factors, name)
    if name in settings.NAMES:
        return getattr(settings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
