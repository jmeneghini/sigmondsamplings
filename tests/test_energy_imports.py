"""The energy package keeps prior import and pickle paths compatible."""

import pickle
from importlib import import_module

import pytest

import sigmondsamplings as ss


@pytest.mark.parametrize(
    ("old_module", "new_module", "class_name"),
    [
        ("energy_levels", "levels", "Particle"),
        ("energy_levels", "levels", "EnergyObsInfo"),
        ("energy_levels", "levels", "SHEnergyObsInfo"),
        ("energy_level_collection", "collection", "SingleEnsembleEnergyCollection"),
        ("energy_level_collection", "collection", "MultiEnsembleEnergyCollection"),
        ("kinematics", "kinematics", "MultiParticleKinem"),
        ("kinematics", "kinematics", "TwoParticleKinem"),
        ("spectrum_spec", "spectrum_spec", "SectorSpec"),
        ("spectrum_spec", "spectrum_spec", "SpectrumSpec"),
    ],
)
def test_energy_imports_and_legacy_pickle_globals(old_module, new_module, class_name):
    old_path = f"sigmondsamplings.{old_module}"
    canonical = import_module(f"sigmondsamplings.energy.{new_module}")
    expected = getattr(canonical, class_name)

    assert import_module(old_path) is canonical
    assert getattr(ss, class_name) is expected
    # A protocol-0 GLOBAL opcode stores the pre-move module and class names.
    assert pickle.loads(f"c{old_path}\n{class_name}\n.".encode("ascii")) is expected
