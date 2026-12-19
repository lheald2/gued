"""The package layout: settings reach every function and worker, and old names keep working."""

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import gued
from gued import settings

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def restore_settings():
    saved = settings.snapshot()
    yield
    settings._apply(saved)


def _run(code, cwd):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=cwd, env=env, capture_output=True,
                          text=True, timeout=300)


def test_unknown_setting_is_an_error():
    with pytest.raises(ValueError, match="MASK_RADUIS"):
        gued.update_settings(MASK_RADUIS=10)


def test_old_style_assignment_reaches_functions():
    image = np.ones((64, 64))
    gued.MASK_CENTER, gued.ADDED_MASK = [32, 32], []
    gued.MASK_RADIUS = 5
    small = np.isnan(gued.mask_generator_alg(image)).sum()
    gued.MASK_RADIUS = 10
    assert settings.MASK_RADIUS == 10
    assert np.isnan(gued.mask_generator_alg(image)).sum() > 3 * small


def test_process_workers_use_current_settings():
    """Workers re-import gued on macOS and Windows; without help they would use the default CORNER_RADIUS."""
    rng = np.random.default_rng(0)
    images = rng.normal(100, 5, (3, 64, 64))
    images[:, :12, :12] += 500  # a corner radius of 4 and of 20 see different backgrounds
    settings.update(MAX_PROCESSORS=2, CORNER_RADIUS=4)
    here = np.array([gued._remove_background(im)[0] for im in images])
    pooled = gued.remove_background_pool(images, remove_noise=True, plot=False)
    np.testing.assert_array_equal(pooled, here)
    settings.update(CORNER_RADIUS=20)
    assert not np.allclose(np.array([gued._remove_background(im)[0] for im in images]), here)


def test_std_factor_default_follows_settings():
    data = np.r_[np.zeros(50) + np.tile([1.0, -1.0], 25), 3.5]
    settings.update(STD_FACTOR=10)
    loose = np.isnan(np.asarray(gued.outlier_rev_algo(data.copy()), dtype=float)).sum()
    settings.update(STD_FACTOR=2)
    tight = np.isnan(np.asarray(gued.outlier_rev_algo(data.copy()), dtype=float)).sum()
    assert loose == 0 and tight == 1


def test_gued_globals_file_is_still_used(tmp_path):
    (tmp_path / "gued_globals.py").write_text("MASK_RADIUS = 17\nPATH_DCS = '/packages/dcs_repositiory/3.7MeV/'\n")
    r = _run("""
        import gued, gued_theory as gt
        assert gued.MASK_RADIUS == 17
        assert gt.FORM_FACTORS.shape[0] == 56
    """, tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "gued_globals.py" in r.stderr and "PATH_DCS" in r.stderr


def test_import_gued_does_not_need_theory(tmp_path):
    r = _run("import sys, gued; assert 'mendeleev' not in sys.modules and 'gued.theory' not in sys.modules", tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]


def test_beam_energy_assignment_reloads_tables():
    import gued_theory as gt
    before = gt.FORM_FACTORS.copy()
    try:
        gued.BEAM_ENERGY = 90
        assert gued.theory.BEAM_ENERGY == gt.BEAM_ENERGY == 90
        assert "90keV" in gt.PATH_DCS and not np.allclose(gt.FORM_FACTORS[6], before[6])
    finally:
        gt.set_beam_energy(3700)
    np.testing.assert_array_equal(gt.FORM_FACTORS[1:], before[1:])


def test_rectangular_mask_needs_its_settings():
    image = np.ones((64, 64))
    with pytest.raises(ValueError, match="REC_LENGTH"):
        gued.mask_generator_alg(image, add_rectangular=True)
    settings.update(REC_LENGTH=40, REC_EXTENT=(8, 10), ADDED_MASK=[], MASK_CENTER=[10, 50], MASK_RADIUS=3)
    assert np.isnan(gued.mask_generator_alg(image, add_rectangular=True)[:8, 40:50]).all()


def test_center_breaks_keep_jumps():
    from gued.process import _smooth_sections
    centers = np.r_[np.full(40, 500.0), np.full(60, 505.0)]
    np.testing.assert_allclose(_smooth_sections(centers, [40]), centers)
    assert not np.allclose(_smooth_sections(centers, None), centers)
    assert len(_smooth_sections(centers, [40])) == len(centers)


def test_every_name_used_by_the_legacy_notebooks_exists():
    import gued_theory
    modules = {"gued": gued, "gt": gued_theory}
    missing = set()
    for nb in (REPO / "legacy").glob("*.ipynb"):
        for cell in json.loads(nb.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                for mod, name in re.findall(r"(?<![\w./\\])(gued|gt)\.([A-Za-z_]\w*)", "".join(cell["source"])):
                    if not hasattr(modules[mod], name):
                        missing.add((nb.name, f"{mod}.{name}"))
    assert not missing, missing
