"""get_exp_sM_PDF must damp every delay the same way.

Before the fix it computed, for delay i,
    PDF_i(r) = sum_s sM_i(s) exp(-ds s^2) sin(r s) ds * exp(-alpha s_exp[i]^2)
i.e. the Gaussian used the s step ds as its coefficient, and each delay's
PDF was then scaled by a factor that depends on the delay index i through
s_exp[i]. The intended transform, matching the alpha the function prints and
the exp(-s^2 alpha) curve plotted in PDF_Generation.ipynb, is
    PDF_i(r) = sum_s sM_i(s) exp(-alpha s^2) sin(r s) ds,
with alpha = ln(100) / s_max^2 so the damping reaches 1% at s_max.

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
    """Import gued_theory from a fresh clone.

    gued_theory reads its form factor files at import time through paths that
    only work from the repo root (see fix/dcs-path), so import it from there.
    """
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


def _inputs(n_delays=6, r0=2.0):
    s = np.linspace(0.5, 10.0, 400)
    coor = np.zeros((2, 5))
    coor[0, :3] = [0.0, 0.0, 0.0]
    coor[1, :3] = [r0, 0.0, 0.0]
    coor[:, 4] = 6  # two carbon atoms
    row = np.sin(s * r0) / s * np.exp(-0.05 * s)
    dI = np.tile(row, (n_delays, 1))
    return coor, s, dI


def test_identical_delays_give_identical_pdfs(gt):
    """Same sM at every delay must give the same PDF at every delay."""
    coor, s, dI = _inputs()
    _, pdf, _ = gt.get_exp_sM_PDF(coor, 2, s, dI)
    for i in range(1, len(pdf)):
        np.testing.assert_allclose(pdf[i], pdf[0], rtol=1e-12, atol=1e-15)


def test_pdf_matches_damped_sine_transform(gt):
    """PDF equals the sine transform of sM with exp(-alpha s^2), alpha = ln(100)/s_max^2."""
    coor, s, dI = _inputs(n_delays=3)
    sM, pdf, r = gt.get_exp_sM_PDF(coor, 2, s, dI)
    ds = s[1] - s[0]
    alpha = np.log(100.0) / np.max(s) ** 2
    damped = sM * np.exp(-alpha * s**2)
    expected = np.array([[np.nansum(row * np.sin(rj * s)) * ds for rj in r] for row in damped])
    np.testing.assert_allclose(pdf, expected, rtol=1e-10, atol=1e-12)


def test_pdf_peak_at_bond_length(gt):
    """A single distance r0 in sM gives the main PDF peak near r0."""
    r0 = 2.0
    coor, s, dI = _inputs(n_delays=2, r0=r0)
    _, pdf, r = gt.get_exp_sM_PDF(coor, 2, s, dI)
    assert abs(r[np.argmax(pdf[0])] - r0) < 0.1


def test_more_delays_than_s_points(gt):
    """Delay count must not be tied to the number of s points."""
    coor, s, _ = _inputs()
    s = s[:50]
    dI = np.tile(np.sin(2.0 * s) / s, (60, 1))
    _, pdf, _ = gt.get_exp_sM_PDF(coor, 2, s, dI)
    assert pdf.shape[0] == 60
