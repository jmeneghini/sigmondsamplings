"""PyCalQ fit_spectrum_levels files: reading, NI assignments and conversion."""

import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from sigmondsamplings import SigmondLoader
from sigmondsamplings.cli.main import app
from sigmondsamplings.io.pycalq import (
    convert_pycalq_levels,
    is_pycalq_levels_file,
    read_pycalq_levels,
    read_shift_particles,
)

HEADER = (
    "<SigmondSamplingsFile><MCBinsInfo>"
    "<MCEnsembleInfo>phirho_s8_t16_mp0100_mr0310|400|1|8|8|8|16</MCEnsembleInfo>"
    "<NumberOfMeasurements>400</NumberOfMeasurements><NumberOfBins>100</NumberOfBins>"
    "<TweakEnsemble><Rebin>4</Rebin></TweakEnsemble></MCBinsInfo>"
    "<MCSamplingInfo><Bootstrapper><NumberResamplings>4</NumberResamplings>"
    "<Seed>0</Seed><BootSkip>0</BootSkip></Bootstrapper></MCSamplingInfo>"
    "</SigmondSamplingsFile><SinglePivotOfCorrMat><NormTime>3</NormTime></SinglePivotOfCorrMat>"
)

NI_YML = """\
fit_spectrum:
  non_interacting_levels:
    isosinglet S=0 A1g_1 PSQ=0: [[Phi(0)], [Phi(0), Phi(0)]]
    isosinglet S=0 A1_1 P=(0,0,1): [[Phi(1)], [Phi(1), Phi(0)]]
"""


def values(center):
    return np.array([center, center * 1.01, center * 0.99, center * 1.02, center * 0.98])


@pytest.fixture
def pycalq_file(tmp_path):
    path = tmp_path / "fit_spectrum_levels-test_B-samplings.hdf5"
    with h5py.File(path, "w") as f:
        f["Info/FIdentifier"] = "Sigmond--SinglePivotFile-RN"
        f["Info/Endianness"] = "L"
        f["Info/Header"] = HEADER
        for mom, irrep in (("PSQ0", "A1g"), ("P001", "A1")):
            group = f.create_group(f"isosinglet_S0/{mom}/{irrep}")
            for level, ecm in enumerate((0.15, 0.31)):
                group[f"ecm_{level}"] = values(ecm)
                group[f"ecm_{level}_ref"] = values(ecm / 0.15)
                group[f"elab_{level}"] = values(ecm + 0.05)
                group[f"dElab_{level}"] = values(0.001 * (level + 1))
        f["single_hadrons/Phi(0)"] = values(0.15)
        f["single_hadrons/Phi(0)_ref"] = np.ones(5)
        f["single_hadrons/Rho(1)"] = values(0.42)
        f["single_hadrons/ref"] = values(0.15)
    yml = tmp_path / "ni.yml"
    yml.write_text(NI_YML)
    return path, yml


def test_shift_particles_accept_channel_prefixed_sector_keys(pycalq_file):
    assignments = read_shift_particles(pycalq_file[1])
    assert [str(p) for p in assignments[("A1g", 0, 1)]] == ["phi(0)", "phi(0)"]
    assert [str(p) for p in assignments[("A1", 1, 1)]] == ["phi(1)", "phi(0)"]


def test_plain_sector_keys_still_parse(tmp_path):
    path = tmp_path / "plain.yml"
    path.write_text("non_interacting_levels:\n  A1g PSQ=0: [[pi(0), pi(0)]]\n")
    assert list(read_shift_particles(path)) == [("A1g", 0, 0)]


def test_detection(pycalq_file, tmp_path):
    assert is_pycalq_levels_file(pycalq_file[0])
    assert not is_pycalq_levels_file(pycalq_file[1])


def test_read_levels_metadata(pycalq_file):
    path, yml = pycalq_file
    coll = read_pycalq_levels(path, ni_yml=yml)
    # 2 sectors x 2 levels x (ecm, ecm_ref, elab, delab) + 3 single hadrons
    assert len(coll) == 19
    ecm = coll.filter(energy_type="ecm")
    level = next(
        s for s in ecm
        if s.observable_info.psq == 1 and s.observable_info.level_index == 1
        and not s.observable_info.ref_particle
    )
    info = level.observable_info
    assert info.irrep == "A1"
    assert info.sector_info.twoI == 0 and info.sector_info.S == 0
    assert [str(p) for p in info.ni_particles] == ["phi(1)", "phi(0)"]
    assert level.full_sample_value == pytest.approx(0.31)
    assert level.ensemble_info.name == "phirho_s8_t16_mp0100_mr0310"
    assert level.sampling_info.num_resamplings == 4
    refs = {s.observable_info.ref_particle for s in coll if s.observable_info.ref_particle}
    assert refs == {"phi"}
    sh = [s for s in coll if s.observable_info.is_single_hadron]
    assert {(s.observable_info.particle, s.observable_info.psq) for s in sh} == {
        ("phi", 0), ("rho", 1)
    }


def test_shift_levels_need_ni_assignments(pycalq_file, caplog):
    coll = read_pycalq_levels(pycalq_file[0])
    assert not len(coll.filter(energy_type="delab"))
    assert "shift-energy" in caplog.text


def test_convert_round_trip(pycalq_file, tmp_path):
    path, yml = pycalq_file
    out = tmp_path / "out.hdf5"
    convert_pycalq_levels(path, out, ni_yml=yml)
    loaded = SigmondLoader(str(out)).observables
    original = read_pycalq_levels(path, ni_yml=yml)
    assert len(loaded) == len(original)
    by_name = {s.observable_info.name: s for s in loaded}
    for s in original:
        reloaded = by_name[s.observable_info.name]
        np.testing.assert_array_equal(np.asarray(reloaded.data), np.asarray(s.data))
        assert reloaded.observable_info.ni_particles == s.observable_info.ni_particles


def test_levels_get_typed_energy_keys_that_survive_conversion(pycalq_file, tmp_path):
    from sigmondsamplings.keys import EnergyKey

    path, yml = pycalq_file
    original = read_pycalq_levels(path, ni_yml=yml)
    keys = [s.key for s in original]
    assert all(isinstance(key, EnergyKey) for key in keys) and len(set(keys)) == len(keys)
    shifted = [k for k in keys if k.energy_type == "delab"]
    assert shifted and all(k.shift and k.frame == "lab" for k in shifted)
    assigned = [s for s in original if s.observable_info.energy_type == "ecm" and s.observable_info.ni_particles]
    assert assigned and all(not s.key.shift for s in assigned)
    assert {k.hadron for k in keys if k.single_hadron} == {"phi", "rho"}
    out = tmp_path / "out.hdf5"
    convert_pycalq_levels(path, out, ni_yml=yml)
    assert {s.key for s in SigmondLoader(str(out)).observables} == set(keys)


def test_cli_convert_detects_pycalq(pycalq_file, tmp_path):
    path, yml = pycalq_file
    out = tmp_path / "cli.hdf5"
    result = CliRunner().invoke(app, ["convert", str(path), str(out), "--ni-yml", str(yml)])
    assert result.exit_code == 0, result.output
    assert len(SigmondLoader(str(out)).observables) == 19
