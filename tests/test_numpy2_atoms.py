"""Atomic-number lookup must work with NumPy 2.

sym_to_no did int(n[0] + 1) where n[0] is a one-element array from
np.where. NumPy 1.25 deprecated converting a 1-element array to a scalar
this way and NumPy 2 raises TypeError, so load_molecular_structure, and
every simulation that reads a molecule file, failed under NumPy 2.

Self-contained: only numpy, pytest and gued_theory.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gt():
    """Import gued_theory; on main its data paths only work from the repo root."""
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(REPO))
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        import gued_globals

        if not os.path.isdir(gued_globals.PATH_DCS):
            gued_globals.PATH_DCS = "packages/dcs_repositiory/3.7MeV/"
        import gued_theory
    finally:
        os.chdir(cwd)
    return gued_theory


@pytest.mark.parametrize("symbol, z", [("H", 1), ("C", 6), ("F", 9), ("S", 16), ("I", 53)])
def test_sym_to_no(gt, symbol, z):
    assert gt.sym_to_no(symbol) == z
    assert type(gt.sym_to_no(symbol)) is int


def test_round_trip(gt):
    for z in range(1, 56):
        assert gt.sym_to_no(gt.no_to_sym(z)) == z


def test_unknown_symbol(gt):
    with pytest.raises(ValueError):
        gt.sym_to_no("Xx")


def test_load_molecule(gt):
    coor, atom_sum = gt.load_molecular_structure(str(REPO / "packages" / "Molecular_coordinates") + os.sep, "CF3I", file_type=".csv")[:2]
    assert atom_sum == 5
    np.testing.assert_array_equal(coor[:, 4].astype(float), [6, 53, 9, 9, 9])


def test_load_xyz(gt):
    path = str(REPO / "packages" / "Molecular_coordinates") + os.sep
    coor, atom_sum = gt.load_molecular_structure(path, "C2H4", file_type=".xyz")[:2]
    assert atom_sum == 6
    assert sorted(coor[:, 4].astype(float)) == [1, 1, 1, 1, 6, 6]
