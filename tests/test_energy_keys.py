"""Typed energy keys (observable key design, step 4 part 1)."""
import json

import numpy as np
import pytest

from sigmondsamplings.energy_levels import EnergyObsInfo, Particle, SHEnergyObsInfo
from sigmondsamplings.identity import EnsembleKey, SnapshotEditError
from sigmondsamplings.info import EnsembleInfo, SamplingInfo, SectorInfo
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.keys import EnergyKey, MomentumSquaredKey, NonInteractingEnergyKey
from sigmondsamplings.metadata import (
    EffectiveEnergyInfo,
    EnergyTarget,
    SeriesInfo,
    element_from_record,
)
from sigmondsamplings.sampling import SigmondSampling

SECTOR = SectorInfo(psq=0, irrep="A1g")
ENS = EnsembleInfo("keys_ens", 64, 8, 16)
SAMP = SamplingInfo("bootstrap", 2, seed=7)
PAIR = (Particle("pi", 0), Particle("pi", 0))

ENERGIES = dict(
    single_hadron=(lambda **kw: SHEnergyObsInfo(psq=1, particle="pi", energy_type="elab", ensemble_info=ENS, **kw),
                   EnergyKey),
    normalized=(lambda **kw: SHEnergyObsInfo(psq=0, particle="N", energy_type="elab", ref_particle="N",
                                        ensemble_info=ENS, **kw), EnergyKey),
    lab=(lambda **kw: EnergyObsInfo(sector_info=SECTOR, energy_type="elab", level_index=0, ensemble_info=ENS, **kw),
         EnergyKey),
    cm=(lambda **kw: EnergyObsInfo(sector_info=SECTOR, energy_type="ecm", level_index=1, ensemble_info=ENS, **kw),
        EnergyKey),
    assigned=(lambda **kw: EnergyObsInfo(sector_info=SECTOR, energy_type="ecm", level_index=2,
                                    ni_particles=PAIR, ensemble_info=ENS, **kw), EnergyKey),
    shifted_lab=(lambda **kw: EnergyObsInfo(sector_info=SECTOR, energy_type="delab", level_index=0,
                                       ni_particles=PAIR, ensemble_info=ENS, **kw), EnergyKey),
    shifted_cm=(lambda **kw: EnergyObsInfo(sector_info=SECTOR, energy_type="decm", level_index=0,
                                      ni_particles=PAIR, ref_particle="pi", ensemble_info=ENS, **kw), EnergyKey),
    qcmsq=(lambda **kw: EnergyObsInfo(sector_info=SECTOR, energy_type="qcmsq", level_index=0,
                                 ni_particles=PAIR, ensemble_info=ENS, **kw), MomentumSquaredKey),
    non_interacting=(lambda **kw: EnergyObsInfo(ni_particles=(Particle("pi", 1), Particle("pi", 0)),
                                           non_interacting=True, psq=1, ensemble_info=ENS, **kw),
                     NonInteractingEnergyKey),
    mode=(lambda **kw: EnergyObsInfo(sector_info=SECTOR, energy_type="elab", rot_idx=3, ensemble_info=ENS, **kw),
          EnergyKey),
    named=(lambda **kw: EnergyObsInfo(name="my_level", sector_info=SECTOR, energy_type="elab",
                                 ensemble_info=ENS, **kw), EnergyKey),
)


def sampling(info, value=1.0):
    return SigmondSampling(np.array([value, value * 1.01, value * 0.99]), info, SAMP)


@pytest.mark.parametrize("kind", sorted(ENERGIES))
def test_each_energy_has_a_typed_key_that_projects_its_energy_type(kind):
    make, key_type = ENERGIES[kind]
    info = make()
    key = info.key
    assert type(key) is key_type and key == make().key and hash(key) == hash(make().key)
    assert key.ensemble == EnsembleKey.of("keys_ens") and key.energy_type == info.energy_type
    assert key.sector_info == info.sector_info and key.rot_idx == info.rot_idx
    assert key.ref_particle == info.ref_particle
    assert (key.token is None) == (kind != "named")


@pytest.mark.parametrize("lazy", [False, True])
def test_every_energy_kind_round_trips_its_key_through_hdf5(tmp_path, lazy):
    infos = [make(index=i) for i, (make, _) in enumerate(ENERGIES.values())]
    path = tmp_path / "energies.hdf5"
    SigmondWriter(create_backups=False).write_hdf5(str(path), [sampling(info, i + 1.0) for i, info in
                                                               enumerate(infos)], group="g")
    first = SigmondLoader(str(path), lazy=lazy).observables
    loaded = {s.key: s for s in first}
    assert set(loaded) == {info.key for info in infos}
    for info in infos:
        assert loaded[info.key].observable_info.ni_particles == info.ni_particles
    second = {s.key: s.estimate for s in SigmondLoader(str(path), lazy=lazy).observables}
    assert second == {key: s.estimate for key, s in loaded.items()}


def test_rebinned_copies_and_both_estimates_share_an_energy_key():
    make, _ = ENERGIES["cm"]
    rebinned = EnsembleInfo("keys_ens", 64, 8, 16, num_bins=32)
    a, b = sampling(make()), sampling(EnergyObsInfo(sector_info=SECTOR, energy_type="ecm", level_index=1,
                                                    ensemble_info=rebinned), 2.0)
    assert a.key == b.key and a.estimate != b.estimate


def test_an_unshifted_levels_assignment_is_an_association_and_a_shift_is_identity():
    level = sampling(ENERGIES["cm"][0]())
    info = level.observable_info.copy()
    info.ni_particles = PAIR  # an association: settable in place
    assigned = level.with_observable_info(info)
    assert assigned.key == level.key and assigned.estimate == level.estimate
    original = ENERGIES["shifted_cm"][0]()
    with pytest.raises(SnapshotEditError, match="ni_particles"):
        original.ni_particles = (Particle("K", 0), Particle("pi", 0))
    shifted = original.replace(ni_particles=(Particle("K", 0), Particle("pi", 0)))
    assert shifted.key.shift == (Particle("K", 0), Particle("pi", 0))
    assert shifted.key != ENERGIES["shifted_cm"][0]().key


def test_presentation_edits_keep_an_energys_key_and_reinterpretation_changes_it():
    level = sampling(ENERGIES["lab"][0]())
    pretty = level.with_display(latex=r"E_0")
    assert (pretty.key, pretty.estimate) == (level.key, level.estimate)
    cm = level.reinterpret(energy_type="ecm")
    assert cm.key.frame == "cm" and cm.estimate != level.estimate


def test_energy_keys_reject_contradictory_states():
    with pytest.raises(ValueError, match="frame"):
        EnergyKey("e", sector=SECTOR, frame="rest")
    with pytest.raises(ValueError, match="single-hadron"):
        EnergyKey("e", sector=SECTOR, hadron="pi")
    with pytest.raises(ValueError, match="shifted"):
        EnergyKey("e", sector=SECTOR, shift=PAIR)
    with pytest.raises(ValueError, match="constituents"):
        NonInteractingEnergyKey("e", sector=SECTOR, particles=())
    with pytest.raises(TypeError, match="Particle"):
        MomentumSquaredKey("e", sector=SECTOR, channel=("pi",))


def test_energy_target_is_a_key_and_ignores_the_ensemble_description():
    lab = EnergyObsInfo(sector_info=SECTOR, energy_type="elab", rot_idx=1, ref_particle="pi", ensemble_info=ENS)
    rebinned = EnsembleInfo("keys_ens", 64, 8, 16, num_bins=32)
    target = EnergyTarget.from_energy(lab)
    other = EnergyTarget.from_energy(EnergyObsInfo(sector_info=SECTOR, energy_type="elab", rot_idx=1,
                                                   ref_particle="pi", ensemble_info=rebinned))
    assert isinstance(target.key, EnergyKey) and target == other and hash(target) == hash(other)
    assert target.key.mode == 1 and target.key.normalization == "pi" and target.key.frame == "lab"
    assert target.energy.ensemble_info == ENS and other.energy.ensemble_info == rebinned
    with pytest.raises(ValueError, match="unshifted lab energy"):
        EnergyTarget(lab.key.__class__(lab.key.ensemble, sector=SECTOR, frame="cm"))


def test_energy_target_records_keep_their_format_and_legacy_records_load():
    target = EnergyTarget.from_energy(EnergyObsInfo(sector_info=SECTOR, energy_type="elab", ensemble_info=ENS))
    record = target.to_record()
    assert record["ensemble"]["name"] == "keys_ens" and record["ensemble"]["num_measurements"] == 64
    assert EnergyTarget.from_record(json.loads(json.dumps(record))) == target
    element = EffectiveEnergyInfo(SeriesInfo("{}"), target=target)
    assert element_from_record(element.to_record()).target.energy.ensemble_info == ENS
    bare = EnergyTarget.of(SECTOR, "keys_ens")
    assert bare == target and bare.to_record()["ensemble"] == "keys_ens"
    with pytest.raises(ValueError, match="no ensemble description"):
        bare.energy
