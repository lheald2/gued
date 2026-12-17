"""Beam energy is a setting, not hard-coded to 3.7 MeV.

The reference wavelengths were computed by hand from
lambda = h c / sqrt(E^2 + 2 E m c^2) with CODATA 2018 constants.
"""

import os
import re
import shutil

import numpy as np
import pytest


@pytest.fixture
def gt():
    """gued_theory, restored to its default beam energy after each test."""
    import gued_theory

    energy, path, ff, s = (gued_theory.BEAM_ENERGY, gued_theory.PATH_DCS,
                           gued_theory.FORM_FACTORS, gued_theory.S_THEORY)
    yield gued_theory
    gued_theory.BEAM_ENERGY, gued_theory.PATH_DCS = energy, path
    gued_theory.FORM_FACTORS, gued_theory.S_THEORY = ff, s


def test_wavelength(gt):
    np.testing.assert_allclose(gt.electron_wavelength(90), 0.03919, rtol=1e-4)
    np.testing.assert_allclose(gt.electron_wavelength(3700), 0.002966, rtol=1e-4)
    # non-relativistic limit: 100 eV -> h / sqrt(2 m E) = 1.2264 A
    np.testing.assert_allclose(gt.electron_wavelength(0.1), 1.2264, rtol=1e-4)


def test_default_energy_matches_shipped_files(gt):
    assert gt.BEAM_ENERGY == 3700
    energy, theta, dcs = gt._read_elsepa(os.path.join(gt.PATH_DCS, "C.dat"))
    assert energy == pytest.approx(3700)
    assert theta[0] == 0 and theta[-1] == 180
    assert gt.FORM_FACTORS.shape[1] == len(theta)


def test_s_grid_matches_lauren_constants(gt):
    """Same s grid as the old hard-coded 3.7 MeV code (CODATA 2010), to 1e-7."""
    qe, me, c, h = 1.602176565e-19, 9.10938291e-31, 299792458, 6.62606957e-34
    E = 3700000 * qe + me * c**2
    k = 2 * np.pi / (h / (E**2 / c**2 - me**2 * c**2) ** 0.5)
    _, theta, _ = gt._read_elsepa(os.path.join(gt.PATH_DCS, "C.dat"))
    np.testing.assert_allclose(gt.S_THEORY, 2 * k * np.sin(np.radians(theta) / 2), rtol=1e-7)


def test_wrong_energy_is_refused(gt):
    with pytest.raises(ValueError, match="3700 keV but the beam energy is 90 keV"):
        gt.import_s(path_dcs=gt.PATH_DCS, energy_kev=90)


def test_missing_energy_folder(gt, tmp_path):
    with pytest.raises(FileNotFoundError, match="90 keV"):
        gt.set_beam_energy(90, path_dcs=str(tmp_path))
    assert gt.BEAM_ENERGY == 3700  # unchanged after a failed switch


def test_folder_label(gt):
    assert gt.dcs_folder_label(3700) == "3.7MeV"
    assert gt.dcs_folder_label(90) == "90keV"
    assert gt.default_dcs_path(90).rstrip(os.sep).endswith(os.path.join("dcs_repositiory", "90keV"))


@pytest.fixture
def relabeled_90kev(gt, tmp_path):
    """The 3.7 MeV files with their header energy changed to 90 keV.

    Not real 90 keV form factors: only the energy label changes, so the s grid
    must scale by lambda(3.7 MeV) / lambda(90 keV) while |f| stays the same.
    Tests the plumbing, not the physics.
    """
    for f in os.listdir(gt.PATH_DCS):
        src = os.path.join(gt.PATH_DCS, f)
        if f.endswith(".dat"):
            text = open(src).read()
            text = re.sub(r"Kinetic energy =\s*[0-9.Ee+-]+ eV", "Kinetic energy = 9.00000E+04 eV", text, count=1)
            open(tmp_path / f, "w").write(text)
        else:
            shutil.copy(src, tmp_path / f)
    return str(tmp_path)


def test_set_beam_energy_switches_s_grid(gt, relabeled_90kev):
    s_37 = gt.S_THEORY.copy()
    ff_37 = gt.FORM_FACTORS.copy()
    gt.set_beam_energy(90, path_dcs=relabeled_90kev)
    assert gt.BEAM_ENERGY == 90
    ratio = gt.electron_wavelength(3700) / gt.electron_wavelength(90)
    np.testing.assert_allclose(gt.S_THEORY[1:], s_37[1:] * ratio, rtol=1e-12)
    np.testing.assert_array_equal(gt.FORM_FACTORS[1:], ff_37[1:])


def test_iam_reaches_s12_at_90kev(gt, relabeled_90kev):
    """At 90 keV, s = 12 1/A needs angles far past the first 125 rows of the table
    (row 125 is s = 1.3 1/A at 90 keV), which the old code cut off."""
    gt.set_beam_energy(90, path_dcs=relabeled_90kev)
    coor = np.zeros((2, 5), dtype=object)
    coor[:, 4] = [6, 53]
    coor[1, 1:4] = [2.14, 0.0, 0.0]
    I_at, s = gt.get_I_atomic(coor, 2, s_val=12)
    assert s.max() == pytest.approx(12)
    assert np.all(np.isfinite(I_at)) and np.all(I_at > 0)
