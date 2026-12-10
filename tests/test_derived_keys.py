"""Derived arithmetic keys and refs (observable key design, step 4 part 2)."""
import numpy as np
import pytest

from sigmondsamplings import DerivedObsInfo
from sigmondsamplings.energy_levels import EnergyObsInfo
from sigmondsamplings.identity import EnsembleKey
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo, SectorInfo
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.keys import DerivedKey
from sigmondsamplings.sampling import SigmondSampling
from sigmondsamplings.sampling_array import SigmondDataArray

ENS = EnsembleInfo("derived_a", 3, spatial_extent=8, temporal_extent=32)
REBINNED = EnsembleInfo("derived_a", 3, spatial_extent=8, temporal_extent=32, num_bins=2)
OTHER = EnsembleInfo("derived_b", 5, spatial_extent=8, temporal_extent=32)
BOOT = SamplingInfo("bootstrap", 2, seed=7)
SECTOR = SectorInfo(psq=0, irrep="A1g")


def level(ensemble=ENS, values=(2., 1.8, 2.2), level_index=0):
    info = EnergyObsInfo(ensemble_info=ensemble, sector_info=SECTOR, energy_type="elab",
                         level_index=level_index)
    return SigmondSampling(np.array(values), info, BOOT)


def test_a_scalar_result_has_a_derived_key_over_operand_keys_and_constants():
    a, b = level(), level(values=(1., 1.1, .9), level_index=1)
    total = a + b
    key = total.key
    assert isinstance(total.observable_info, DerivedObsInfo) and isinstance(key, DerivedKey)
    assert key.operation == "add" and len(key.operands) == 2 and key.contract == "n"
    assert key.ensemble == EnsembleKey.of("derived_a") and key.sector_info == SECTOR
    assert (a + b).key == key and (b + a).key != key
    assert (a + 1).key != (a + 2).key and (a + 1).key != (a + 1.0).key


def test_rebinned_operands_give_one_derived_key_and_distinct_estimates():
    coarse, fine = level(), level(REBINNED)
    assert coarse.key == fine.key
    assert (coarse * 2).key == (fine * 2).key
    assert (coarse * 2).estimate != (fine * 2).estimate


def test_arithmetic_refs_derive_from_input_refs_and_constants():
    a, b = level(), level(values=(1., 1.1, .9), level_index=1)
    total = a / b
    ref = total.estimate
    assert ref.producer == "derived" and ref.inputs == (a.estimate, b.estimate)
    assert (a / b).estimate == ref
    assert (a / 2).estimate != (a / 3).estimate and (a / 2).estimate.inputs == (a.estimate,)
    replaced = a.with_data(np.array([5., 5.1, 4.9]))
    assert (replaced / b).estimate != ref and (replaced / b).key == total.key


def test_a_result_over_two_ensembles_carries_their_joint_key(tmp_path):
    a, b = level(), level(OTHER)
    difference = a - b
    assert difference.observable_info.ensemble_info.name == "indep"
    assert difference.key.ensemble == EnsembleKey.joint("derived_a", "derived_b")
    path = tmp_path / "joint.hdf5"
    SigmondWriter(create_backups=False).write_hdf5(str(path), [difference], group="g")
    for lazy in (False, True):
        (loaded,) = SigmondLoader(str(path), lazy=lazy).observables
        assert loaded.key == difference.key


@pytest.mark.parametrize("lazy", [False, True])
def test_derived_keys_round_trip_through_hdf5(tmp_path, lazy):
    a, b = level(), level(values=(1., 1.1, .9), level_index=1)
    results = [a + b, a * 2, np.sqrt(a)]
    path = tmp_path / "derived.hdf5"
    SigmondWriter(create_backups=False).write_hdf5(str(path), results, group="g")
    loaded = SigmondLoader(str(path), lazy=lazy).observables
    assert {s.key for s in loaded} == {s.key for s in results}


def test_array_arithmetic_derives_cell_refs_from_operand_cells():
    left = SigmondDataArray.from_samplings([level(), level(values=(1., 1.1, .9), level_index=1)],
                                           dim_names=["state"])
    right = SigmondDataArray.from_samplings([level(OTHER), level(OTHER, level_index=1)],
                                            dim_names=["state"])
    result = left * right
    for i in range(2):
        cell = result.cell_estimates[i]
        assert cell.producer == "derived"
        assert cell.inputs == (left.cell_estimates[i], right.cell_estimates[i])
    assert result.cell_estimates[0] != result.cell_estimates[1]
    assert result.estimate.producer == "derived" and set(result.estimate.inputs) == set(result.cell_estimates)
    scalar = left.isel(state=1) * right.isel(state=1)
    assert scalar.key == result.keys[1]


def test_constant_arrays_enter_refs_by_value():
    array = SigmondDataArray.from_samplings([level(), level(level_index=1)], dim_names=["state"])
    one = array * np.array([[1.], [2.]])
    two = array * np.array([[1.], [3.]])
    assert one.cell_estimates[0] != two.cell_estimates[0]


def test_plain_operands_still_derive_keys():
    plain = SigmondSampling(np.array([1., 2., 3.]), ObservableInfo("x", ensemble_info=ENS), BOOT)
    assert isinstance((plain + plain).key, DerivedKey)


def _legacy(info):
    """``info``'s attrs and storage name as written before step 4 (full description)."""
    from sigmondsamplings.metadata import ensemble_record, generated_name

    attrs = info.to_attrs()
    record = dict(attrs["identity_record"])
    record["context"] = dict(record["context"], ensemble=ensemble_record(info.ensemble_info))
    attrs["identity_record"] = record
    return attrs, generated_name("Derived", record)


def test_legacy_records_with_an_ensemble_description_still_verify():
    info = (level() * 2).observable_info
    attrs, name = _legacy(info)
    restored = DerivedObsInfo.from_attrs(ObservableInfo(name, ensemble_info=ENS), attrs)
    assert restored.key == info.key and restored.name == info.name != name
    tampered = dict(attrs, identity_record=dict(attrs["identity_record"], context=dict(
        attrs["identity_record"]["context"], index=4)))
    with pytest.raises(ValueError, match="contradicts"):
        DerivedObsInfo.from_attrs(ObservableInfo(name, ensemble_info=ENS), tampered)
    with pytest.raises(ValueError, match="contradicts"):
        DerivedObsInfo.from_attrs(ObservableInfo(name, ensemble_info=OTHER), attrs)


def test_derived_names_do_not_depend_on_the_ensemble_description():
    assert (level() * 2).observable_info.name == (level(REBINNED) * 2).observable_info.name
    assert (level() * 2).observable_info != (level(REBINNED) * 2).observable_info
