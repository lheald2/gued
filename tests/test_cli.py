"""Input files and the gued command, from synthetic images to error bars."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from gued import cli, datasets, settings
from gued.reduction import reference_stages, stage_to_delay
from gued.utils import parser as inp

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(autouse=True)
def restore_settings():
    saved = settings.snapshot()
    yield
    settings._apply(saved)
    import gued.theory
    gued.theory.set_beam_energy(3700)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """The demo input run once, end to end."""
    folder = tmp_path_factory.mktemp("demo")
    truth = datasets.make_demo(folder / "demo_data")
    path = folder / "demo.in"
    path.write_text((SAMPLES / "demo_3.7MeV.in").read_text())
    saved = settings.snapshot()
    code = cli.main([str(path)])
    settings._apply(saved)
    assert code == 0
    return path, folder / "demo_output.h5", truth


def _read(h5, group):
    with h5py.File(h5, "r") as f:
        return {k: f[group][k][()] for k in f[group]}, dict(f[group].attrs)


def _write(tmp_path, text):
    path = tmp_path / "run.in"
    path.write_text(text)
    return str(path)


def _expected_profile(truth, profile):
    """Noiseless radial profile after gued's own background step.

    The image corners still hold real scattering, so subtracting them removes too much and raises dI/I at high s (by
    8% of the signal at bin 70, 60% at bin 124). That is a property of corner backgrounds, so the expected values
    include it.
    """
    import gued
    ny, nx = truth.images.shape[1:]
    cx, cy = truth.center
    rr = np.hypot(*np.meshgrid(np.arange(nx) - cx, np.arange(ny) - cy))
    settings.update(CORNER_RADIUS=20)
    clean = gued._remove_background(np.interp(rr, np.arange(len(profile)), profile))[0]
    ring = np.rint(rr).astype(int).ravel()
    out = np.bincount(ring, clean.ravel())[:110] / np.bincount(ring)[:110]
    return out / out[50:100].sum()


def test_demo_recovers_the_planted_signal(demo):
    _, h5, truth = demo
    red, _ = _read(h5, "reduced")
    err, _ = _read(h5, "bootstrap")
    assert np.all(np.diff(red["delays_ps"]) > 0)
    np.testing.assert_allclose(red["reference_stages"], [100.0, 100.5])
    bins = np.arange(25, 110)  # gued blanks the first 25 bins
    ground = _expected_profile(truth, truth.profile_ground)
    for k, stage in enumerate(red["stage_positions"]):
        expected = (_expected_profile(truth, truth.profile_by_delay[stage]) / ground - 1)[bins]
        diff = red["dI_I"][k, bins] - expected
        assert np.sqrt(np.mean(diff ** 2)) < 0.001, stage  # signal rms is 0.018 at the last delay
        assert np.abs(diff).max() < 0.004, stage
    assert np.all(err["dI_I_se"][2:, bins] > 0)
    assert (demo[0].parent / "demo_output.png").stat().st_size > 10000


def test_results_carry_their_provenance(demo):
    _, h5, _ = demo
    for group in ("processed", "reduced", "theory", "bootstrap"):
        _, attrs = _read(h5, group)
        params = json.loads(attrs["parameters"])
        assert set(params) == set(inp.SECTION_OF)
        assert params["mask_radius"] == 17 and params["n_boot"] == 500
        assert attrs["gued_version"] and attrs["git_commit"]


def test_single_job_with_override(demo, capsys):
    path, h5, _ = demo
    before, _ = _read(h5, "bootstrap")
    reduced, _ = _read(h5, "reduced")
    assert cli.main([str(path), "--job", "bootstrap", "--n_boot", "50", "--plot", "0"]) == 0
    assert "--n_boot 50 replaces 500" in capsys.readouterr().err
    after, attrs = _read(h5, "bootstrap")
    assert json.loads(attrs["parameters"])["n_boot"] == 50
    assert not np.array_equal(before["dI_I_se"], after["dI_I_se"])
    np.testing.assert_array_equal(_read(h5, "reduced")[0]["dI_I"], reduced["dI_I"])


def test_processed_images_are_never_overwritten(demo, capsys):
    path, h5, _ = demo
    before, _ = _read(h5, "processed")
    assert cli.main([str(path)]) == 2
    assert "already holds processed images" in capsys.readouterr().err
    after, _ = _read(h5, "processed")
    assert before.keys() == after.keys()


def test_delay_sign_moves_the_reference(demo, capsys):
    """With the sign flipped, the reference comes from the other end of the stage, not from the same index."""
    path, h5, _ = demo
    out = str(h5.parent / "flipped.h5")
    with h5py.File(h5, "r") as src, h5py.File(out, "w") as dst:
        src.copy("processed", dst)
    assert cli.main([str(path), "--job", "reduce", "--delay_sign", "-1", "--h5_file", out, "--plot", "0"]) == 0
    red, _ = _read(out, "reduced")
    np.testing.assert_allclose(np.sort(red["reference_stages"]), [101.5, 102.0])


@pytest.mark.parametrize("body, message", [
    ("$image\nmask_raduis 5\n$end", "Did you mean mask_radius"),
    ("$imge\nmask_radius 5\n$end", "Did you mean image"),
    ("$image\nnproc 5\n$end", r"belongs in \$experiment"),
    ("$image\nmask_radius 5\nmask_radius 6\n$end", "already given on line 2"),
    ("$image\nmask_radius five\n$end", "bad value for mask_radius"),
    ("$image\nmask_radius\n$end", "has no value"),
    ("$image\ncenter_guess 5\n$end", "expected 2 whole numbers"),
    ("$image\nadded_mask 1 2 3 4\n$end", "triples"),
    ("$reduction\ndelay_sign 0\n$end", "expected 1"),
    ("$image\nmask_radius 5", "no \\$end"),
    ("mask_radius 5", "outside any section"),
])
def test_bad_input_stops_the_run(tmp_path, body, message):
    with pytest.raises(inp.InputError, match=message):
        inp.read_input(_write(tmp_path, body))


def test_bad_key_exits_before_any_work(tmp_path, capsys):
    path = _write(tmp_path, "$output\nh5_file out.h5\n$end\n$image\nthresold 5\n$end")
    assert cli.main([path]) == 2
    assert "threshold" in capsys.readouterr().err
    assert not (tmp_path / "out.h5").exists()


def test_parsing(tmp_path):
    p = inp.read_input(_write(tmp_path, "! comment\n$IMAGE\nadded_mask 1 2 3  4 5 6 ! two\nthreshold 1e3\n$end\n"
                                        "$experiment\ndata_dir my data\n$end"))
    assert p == {"added_mask": [[1, 2, 3], [4, 5, 6]], "threshold": 1000.0, "data_dir": str(tmp_path / "my data")}


@pytest.mark.parametrize("sample", sorted(SAMPLES.glob("*.in")), ids=lambda p: p.name)
def test_samples_parse(sample):
    inp.read_input(str(sample))


def test_input_file_ignores_earlier_settings(tmp_path):
    from gued import jobs
    settings.update(MASK_RADIUS=99, CORNER_RADIUS=7)
    params = inp.defaults()
    params["mask_radius"] = 12
    jobs.apply_settings(params)
    assert settings.MASK_RADIUS == 12 and settings.CORNER_RADIUS == 20


def test_theory_job_uses_the_beam_energy(tmp_path):
    path = _write(tmp_path, "$theory\nmolecule CF3I.csv\n$end\n$output\nh5_file t.h5\n$end")
    sM = {}
    for energy in ("3700", "90"):
        out = str(tmp_path / f"{energy}.h5")
        assert cli.main([path, "--job", "theory", "--beam_energy", energy, "--h5_file", out]) == 0
        sM[energy] = _read(out, "theory")[0]["sM"]
    # heavy iodine scatters outside the Born regime at 90 keV, so the curves differ by several percent
    assert 0.02 < np.nanmax(np.abs(sM["90"] - sM["3700"])) / np.nanmax(np.abs(sM["3700"])) < 0.15


def test_delays_and_reference():
    stages = [10.0, 10.149896229, 10.3]
    np.testing.assert_allclose(stage_to_delay(stages[:2], 10.0, 1), [0, 1], atol=1e-9)
    np.testing.assert_allclose(stage_to_delay(stages[:2], 10.0, -1), [0, -1], atol=1e-9)
    np.testing.assert_allclose(reference_stages(stages, 10.2, 1, 1), [10.0])
    np.testing.assert_allclose(reference_stages(stages, 10.2, -1, 1), [10.3])
    with pytest.raises(ValueError, match="come before time zero"):
        reference_stages(stages, 10.2, -1, 2)
