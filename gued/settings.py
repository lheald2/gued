"""Settings that change from experiment to experiment.

Every function in gued reads these values when it is called, as settings.NAME. Set them in one of three ways:

* an input file, for the gued command line (see gued.utils.parser);
* gued.update_settings(CENTER_GUESS=(465, 475), MASK_RADIUS=50) in a script or notebook;
* plain assignment, gued.CENTER_GUESS = (465, 475).

Older notebooks write their values to a gued_globals.py file. If Python can import one, its values are still used,
and a warning names the file.
"""

import copy
import importlib.util
import os
import warnings

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# Folder of .xyz and .csv structures shipped with gued, for path_mol arguments
MOLECULES = os.path.join(DATA_DIR, 'molecules', '')


def dcs_folder_label(energy_kev):
    """Folder name for a beam energy: 3700 -> '3.7MeV', 90 -> '90keV'."""
    if energy_kev >= 1000:
        return f"{energy_kev / 1000:g}MeV"
    return f"{energy_kev:g}keV"


def default_dcs_path(energy_kev):
    """Folder of ELSEPA .dat files shipped with gued for a beam energy (it may not exist yet)."""
    return os.path.join(DATA_DIR, 'form_factors', dcs_folder_label(energy_kev), '')


_DEFAULTS = dict(
    # Reading files
    PATH_SEPARATOR=os.sep,      # folder separator in the file paths
    SEPARATORS='_',             # underscore or dash usually, based on how the files are named

    # Center finding
    CENTER_GUESS=(465, 475),
    RADIUS_GUESS=35,
    DISK_RADIUS=3,
    THRESHOLD=3000,

    # Background from the image corners
    CORNER_RADIUS=20,
    CHECK_NUMBER=50,

    # Masks
    MASK_CENTER=[525, 515],     # x, y position for mask
    MASK_RADIUS=50,
    ADDED_MASK=[[578, 505, 50], [472, 554, 50]],    # more circles, [x, y, radius]
    REC_LENGTH=None,            # first column of the rectangular mask, for add_rectangular=True
    REC_EXTENT=None,            # (rows, columns) of the rectangular mask

    # Default cut for removing outliers, in standard deviations
    STD_FACTOR=3,

    # Maximum number of parallel workers
    MAX_PROCESSORS=8,

    FIGSIZE=(12, 4),

    # Electron beam kinetic energy in keV (3700 = 3.7 MeV at SLAC MeV-UED, 90 for a 90 keV source) and the folder of
    # ELSEPA files made for it. gued.theory.set_beam_energy() switches both at run time.
    BEAM_ENERGY=3700,
    PATH_DCS=default_dcs_path(3700),
)
NAMES = tuple(_DEFAULTS)


def _apply(values):
    globals().update(values)


def default(name):
    """Default value of one setting."""
    return copy.deepcopy(_DEFAULTS[name])


def reset():
    """Puts every setting back to its default."""
    _apply(copy.deepcopy(_DEFAULTS))


def snapshot():
    """All current settings as a dictionary."""
    return {name: globals()[name] for name in NAMES}


def update(**values):
    """
    Changes settings by name, e.g. update(CENTER_GUESS=(465, 475), STD_FACTOR=4).

    An unknown name raises ValueError, so a typo cannot pass unnoticed. Giving BEAM_ENERGY alone also points PATH_DCS
    at the form factors shipped for that energy.
    """
    unknown = sorted(set(values) - set(NAMES))
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}. Known: {', '.join(NAMES)}")
    if 'BEAM_ENERGY' in values or 'PATH_DCS' in values:
        import sys
        if 'gued.theory.form_factors' in sys.modules:
            from .theory.form_factors import set_beam_energy
            set_beam_energy(values.get('BEAM_ENERGY', snapshot()['BEAM_ENERGY']), values.get('PATH_DCS'))
        elif 'PATH_DCS' not in values:
            values = dict(values, PATH_DCS=default_dcs_path(values['BEAM_ENERGY']))
    _apply(values)


def _load_gued_globals():
    """Uses the values of an old gued_globals.py, if Python can import one."""
    spec = importlib.util.find_spec('gued_globals')
    if spec is None:
        return
    import gued_globals
    values = {n: getattr(gued_globals, n) for n in NAMES if hasattr(gued_globals, n)}
    if 'BEAM_ENERGY' in values and 'PATH_DCS' not in values:
        values['PATH_DCS'] = default_dcs_path(values['BEAM_ENERGY'])
    message = f"gued is using settings from {spec.origin}. Input files replace gued_globals.py; see the README."
    path = values.get('PATH_DCS')
    if path is not None and not os.path.isfile(os.path.join(path, 'Periodic_Table.csv')):
        values['PATH_DCS'] = default_dcs_path(values.get('BEAM_ENERGY', _DEFAULTS['BEAM_ENERGY']))
        message += f" Its PATH_DCS ({path}) has no form factor files, so {values['PATH_DCS']} is used instead."
    _apply(values)
    warnings.warn(message, stacklevel=2)


reset()
_load_gued_globals()
