"""gued: processing and analysis of ultrafast electron diffraction data.

Written by Lauren F. Heald with support from Caidan Moore, Cuong Le, and Yusong Liu, for ultrafast gas phase electron
diffraction data collected at the MeV-UED hutch of LCLS at the Stanford Linear Accelerator National Laboratory.

    gued.image        detector images to azimuthal averages
    gued.reduction    normalization, baselines and dI/I
    gued.process      a whole data set, images to .h5
    gued.statistics   bootstrap error bars
    gued.theory       independent atom model, simulations, sM and PDF
    gued.settings     values that change from experiment to experiment

The image, reduction and .h5 functions are also available directly, as gued.find_center_pool and so on.
"""

import importlib as _importlib
import sys as _sys
import types as _types
import warnings as _warnings

# Empty radial bins are normal in azimuthal averages
_warnings.filterwarnings('ignore', category=RuntimeWarning, message='Mean of empty slice')
_warnings.filterwarnings('ignore', category=RuntimeWarning, message='Degrees of freedom <= 0 for slice')
_warnings.filterwarnings('ignore', category=RuntimeWarning, message='divide by zero encountered in log')
_warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value encountered in log')

from . import settings
from .settings import update as update_settings
from .image.files import (
    _show_counts, _get_counts, get_image_details, get_image_details_keV, get_scan_ids, _sort_files_multistage,
    _sort_files, remove_counts,
)
from .image.background import (
    remove_background, _remove_background, remove_background_pool, subtract_background,
)
from .image.xrays import (
    _remove_xrays, _xray_stack, remove_xrays, remove_xrays_pool,
)
from .image.mask import (
    add_detector_mask, mask_generator_alg, apply_mask,
)
from .image.center import (
    remove_based_on_center, finding_center_alg, find_center_pool,
)
from .image.azimuthal import (
    cart2pol, preprocess_for_azimuthal_checking, cleaning_2d_data, outlier_rev_algo,
    remove_radial_outliers_pool, fill_missing, _median_filter, median_filter_pool, azimuthal_integration_alg,
    get_azimuthal_average_pool,
)
from .reduction.normalize import (
    normalize_to_baseline, normalize_to_range,
)
from .reduction.filters import (
    poly_fit, bandpass_filter,
)
from .reduction.delays import reference_stages, stage_to_delay
from .utils.data_io import (
    save_data, add_to_h5, read_combined_data, _print_h5_structure, inspect_h5, clean_h5,
)

from ._version import __version__


class _Package(_types.ModuleType):
    """Lets gued.CENTER_GUESS and the like read and write gued.settings, as when gued was a single file."""

    def __getattr__(self, name):
        if name in settings.NAMES:
            return getattr(settings, name)
        if name in ("theory", "process", "statistics", "plot"):  # loaded on first use
            return _importlib.import_module(f"gued.{name}")
        raise AttributeError(f"module 'gued' has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name in settings.NAMES:
            settings.update(**{name: value})
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in settings.NAMES:  # back to the default
            settings.update(**{name: settings.default(name)})
        else:
            super().__delattr__(name)


_sys.modules[__name__].__class__ = _Package
