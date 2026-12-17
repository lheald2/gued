"""gued_theory must import on a fresh clone, from any working directory.

Before the fix, gued_globals set PATH_DCS = '/packages/dcs_repositiory/3.7MeV/',
an absolute path at the filesystem root, and gued_theory opened
'packages/x_ray_ff/atomic_FF_coeffs_clean.csv' relative to the working
directory. Importing gued_theory raised FileNotFoundError unless both
happened to resolve.

Each check runs in a fresh Python process, started outside the repo, so
earlier imports cannot hide the problem.

Self-contained: only the standard library and pytest.
"""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _run(code, cwd):
    env = {"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin"}
    return subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(REPO)!r}); {code}"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_import_from_outside_repo(tmp_path):
    r = _run("import gued_theory", cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]


def test_import_from_repo_root():
    r = _run("import gued_theory", cwd=REPO)
    assert r.returncode == 0, r.stderr[-2000:]


def test_form_factors_loaded(tmp_path):
    """Electron (ELSEPA) and x-ray form factor tables both load."""
    code = (
        "import gued_theory as gt;"
        "assert gt.FORM_FACTORS.shape[0] >= 54, gt.FORM_FACTORS.shape;"
        "assert gt.S_THEORY.size == gt.FORM_FACTORS.shape[1] >= 130;"
        "assert 'C' in gt.form_factors and 'I' in gt.form_factors"
    )
    r = _run(code, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]


def test_path_dcs_points_inside_repo():
    r = _run(
        "import os, gued_globals as g;"
        "print(os.path.isfile(os.path.join(g.PATH_DCS, 'C.dat')))",
        cwd=REPO,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == "True"
