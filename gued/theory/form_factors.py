"""Electron scattering factors from ELSEPA tables, chosen by beam energy."""

import os
import re

import numpy as np
import pandas as pd
from scipy import constants

from .. import settings
from ..settings import dcs_folder_label, default_dcs_path

TABLE = pd.read_csv(os.path.join(settings.PATH_DCS, 'Periodic_Table.csv'))


def electron_wavelength(energy_kev):
    """Relativistic de Broglie wavelength of an electron, in Angstrom.

    ARGUMENTS:

    energy_kev (float or array):
        kinetic energy in keV (90 for 90 keV, 3700 for 3.7 MeV)

    RETURNS:

    wavelength (float or array):
        lambda = h c / sqrt(E^2 + 2 E m c^2), in Angstrom. 90 keV gives 0.03919, 3.7 MeV gives 0.002966.
    """
    mc2 = constants.m_e * constants.c**2 / (constants.e * 1e3)  # electron rest energy, keV
    hc = constants.h * constants.c / (constants.e * 1e3) * 1e10  # keV Angstrom
    energy_kev = np.asarray(energy_kev, dtype=float)
    return hc / np.sqrt(energy_kev**2 + 2 * energy_kev * mc2)


def _read_elsepa(path):
    """Reads an ELSEPA .dat file. Returns (kinetic energy in keV, theta in degrees, DCS in cm^2/sr)."""
    with open(path, 'r') as file:
        header = file.read()
    match = re.search(r'Kinetic energy\s*=\s*([0-9.Ee+-]+)\s*eV', header)
    if match is None:
        raise ValueError(f"No 'Kinetic energy = ... eV' line in {path}; is this an ELSEPA DCS file?")
    energy_kev = float(match.group(1)) / 1e3
    table = np.loadtxt(path, comments='#')
    return energy_kev, table[:, 0], table[:, 2]


def _check_energy(file_energy_kev, energy_kev, path):
    if energy_kev is not None and not np.isclose(file_energy_kev, energy_kev, rtol=1e-3):
        raise ValueError(f"{path} is for {file_energy_kev:g} keV but the beam energy is {energy_kev:g} keV. "
                         f"Set PATH_DCS to ELSEPA files for {energy_kev:g} keV.")


def import_s(path_dcs=None, energy_kev=None):
    """ Uses the C.dat file to generate the values of s for the simulation calculations.

    OPTIONAL ARGUMENTS:

    path_dcs (str):
        folder of ELSEPA .dat files. Default is PATH_DCS.
    energy_kev (float):
        expected beam energy in keV. Default is BEAM_ENERGY. Raises ValueError if the file was made for another energy.

    RETURNS:

    s (array) = s values (1/m) at the tabulated angles, s = 2 k sin(theta/2), using the energy in the file header.
    """
    path_dcs = settings.PATH_DCS if path_dcs is None else path_dcs
    energy_kev = settings.BEAM_ENERGY if energy_kev is None else energy_kev
    path = os.path.join(path_dcs, 'C.dat')
    file_energy_kev, theta_deg, _ = _read_elsepa(path)
    _check_energy(file_energy_kev, energy_kev, path)
    k = 2 * np.pi / (electron_wavelength(file_energy_kev) * 1e-10)  # wave vector of the incident electron, 1/m
    theta = theta_deg * np.pi / 180
    return 2 * k * np.sin(0.5 * theta)


def read_dat_dcs(atom_no, path_dcs=None, energy_kev=None):
    """ 
    Reads in the scattering intensity (form factors) for each atom in the molecule of interest from the .dat files calculated using ELSEPA. 
    
    ARGUMENTS: 

    atom_no (int):
        atomic number

    OPTIONAL ARGUMENTS:

    path_dcs (str):
        folder of ELSEPA .dat files. Default is PATH_DCS.
    energy_kev (float):
        expected beam energy in keV. Default is BEAM_ENERGY.
    
    RETURNS:

    data (array):
        |f| in cm, the square root of the DCS, at every angle in the file.
    """
    path_dcs = settings.PATH_DCS if path_dcs is None else path_dcs
    energy_kev = settings.BEAM_ENERGY if energy_kev is None else energy_kev
    path = os.path.join(path_dcs, no_to_sym(atom_no)+'.dat')
    file_energy_kev, _, dcs = _read_elsepa(path)
    _check_energy(file_energy_kev, energy_kev, path)
    return dcs**0.5 ## returns in cm


def sym_to_no(atom_symbol):
    """ 
    Short cut for getting the atomic number from the atomic symbol.
    
    ARGUMENTS: 

    atom_symbol (string):
        atomic symbol
    
    RETURNS:

    atom_number (int):
        atomic number
    """
    
    n=np.where(TABLE['Symbol']==atom_symbol)[0]
    if len(n) == 0:
        raise ValueError(f"Unknown atomic symbol: {atom_symbol!r}")
    atom_number = int(n[0])+1  # n[0] is a scalar; int() of a 1-element array fails under NumPy 2
    return atom_number


def no_to_sym(atom_number):
    """ 
    Short cut for getting the atomic symbol from the atomic number. 
    
    ARGUMENTS: 
    atom_number (int):
        atomic number
    
    RETURNS:
    atom_symbol (string):
        atomic symbol    
    """
    
    atom_symbol = TABLE['Symbol'][atom_number-1]
    return atom_symbol


def import_DCS(max_at_no=55, path_dcs=None, energy_kev=None):
    """ 
    Uses read_dat_dcs to get the form factors for all the atoms available. 
    
    OPTIONAL ARGUMENTS: 
    
    max_at_no (int):
        maximum atomic number of interest (default value is 55)
    path_dcs (str):
        folder of ELSEPA .dat files. Default is PATH_DCS.
    energy_kev (float):
        expected beam energy in keV. Default is BEAM_ENERGY.

    RETURNS:

    f (array):
        form factors for all atoms, shape (max_at_no + 1, number of angles); row Z is atomic number Z
    """
    rows = [read_dat_dcs(z, path_dcs, energy_kev) for z in range(1, max_at_no+1)]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("ELSEPA files in the DCS folder do not share one angle grid")
    f=np.empty((max_at_no+1, len(rows[0])))
    f[1:] = rows
    return f


def set_beam_energy(energy_kev, path_dcs=None):
    """Switches the electron form factors to another beam energy.

    Reloads FORM_FACTORS and S_THEORY from the ELSEPA files for that energy, so every IAM function after this call
    uses them.

    ARGUMENTS:

    energy_kev (float):
        kinetic energy in keV, e.g. 90 or 3700

    OPTIONAL ARGUMENTS:

    path_dcs (str):
        folder of ELSEPA .dat files for this energy. Default is the folder shipped with gued, data/form_factors/<label>/.
    """
    global FORM_FACTORS, S_THEORY
    path_dcs = default_dcs_path(energy_kev) if path_dcs is None else path_dcs
    if not os.path.isfile(os.path.join(path_dcs, 'C.dat')):
        raise FileNotFoundError(f"No ELSEPA files for {energy_kev:g} keV in {path_dcs}. Generate them with ELSEPA "
                                f"(one <element>.dat per atom) or pass path_dcs.")
    form_factors_new = import_DCS(path_dcs=path_dcs, energy_kev=energy_kev)
    s_new = import_s(path_dcs=path_dcs, energy_kev=energy_kev)
    settings.BEAM_ENERGY, settings.PATH_DCS, FORM_FACTORS, S_THEORY = energy_kev, path_dcs, form_factors_new, s_new


FORM_FACTORS = import_DCS()
S_THEORY = import_s()
