"""Loading the x-ray form factors must not overwrite mendeleev's element().

gued_theory imports `element` from mendeleev, then loads the x-ray form
factor table at module level with `element = vals[0]` as its loop
variable. After import, gued_theory.element was the last symbol in the
table ('Cf'), so get_bonds, which calls element(ident), raised
TypeError: 'str' object is not callable.

Self-contained: only pytest, mendeleev and gued_theory.
"""

import os
import sys
from pathlib import Path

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


def test_element_is_mendeleev_function(gt):
    from mendeleev import element

    assert gt.element is element


def test_element_lookup_used_by_get_bonds(gt):
    """The calls get_bonds makes for each atom."""
    c = gt.element("C")
    assert c.atomic_number == 6
    assert c.atomic_radius > 0
    assert isinstance(c.cpk_color, str)


def test_xray_form_factors_still_loaded(gt):
    assert {"C", "F", "I", "Cf"} <= set(gt.form_factors)
    ff = gt.load_form_factor("C")
    assert abs(ff(0.0) - 6.0) < 0.05  # f_x(0) = Z for a neutral atom
