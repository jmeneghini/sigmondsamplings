"""Step 1 of the observable key design: the (key, estimate ref) identity contract.

See ``docs/observable_key_design_handoff.md``: keys carry the ensemble ID, never
its description; estimate refs are SHA-256 digests derived from the inputs; and
snapshot methods replace in-place edits, which warn from user code.
"""

from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import sys
import warnings

import h5py
import numpy as np
import pytest
from buffers import writable

from sigmondsamplings.correlators import CorrelatorObsInfo
from sigmondsamplings.correlators.keys import CorrelatorAtTimeInfo
from sigmondsamplings.energy_levels import EnergyObsInfo
from sigmondsamplings.identity import (
    ARTIFACT_ATTR,
    EnsembleKey,
    EstimateRef,
    NamedKey,
    SnapshotEditError,
)
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.keys import EnergyKey
from sigmondsamplings.observable_collection import ObservableCollection
from sigmondsamplings.sampling import SigmondSampling

ENSEMBLE = EnsembleInfo("ens_A", 100)
REBINNED = EnsembleInfo("ens_A", 100, num_bins=50)
SAMPLING = SamplingInfo("bootstrap", 20, seed=42)


def sampling(value=1.0, name="x", ensemble=ENSEMBLE, **info_kwargs) -> SigmondSampling:
    info = ObservableInfo(name, 0, ensemble_info=ensemble, **info_kwargs)
    data = value + 0.01 * np.arange(21, dtype=float)
    return SigmondSampling(data, info, SAMPLING)


def write(path, observables, group="g", **kwargs):
    SigmondWriter(create_backups=False).write_hdf5(str(path), list(observables), group=group, **kwargs)
    return path


# -- keys ---------------------------------------------------------------------


def test_ensemble_key_is_the_canonical_id_or_a_joint_member_set():
    assert ENSEMBLE.key == REBINNED.key == EnsembleKey.of("ens_A")
    assert str(ENSEMBLE.key) == ENSEMBLE.key.id == "ens_A"
    joint = EnsembleKey.joint(ENSEMBLE, "ens_B", EnsembleKey.of("ens_A"))
    assert joint.members == ("ens_A", "ens_B") and joint.is_joint and str(joint) == "ens_A+ens_B"
    with pytest.raises(ValueError):
        joint.id


def test_plain_info_gives_a_named_key_spelled_natively():
    info = ObservableInfo("PSQ0_N", 3, op_type="s", re_im="im", ensemble_info=ENSEMBLE)
    key = info.key
    assert isinstance(key, NamedKey)
    assert (key.token, key.index, key.component, key.contract) == ("PSQ0_N", 3, "im", "s")
    assert str(key) == str(info) == "PSQ0_N 3"
    assert key.definition == ObservableInfo("PSQ0_N", 3, "s", "im", EnsembleInfo("ens_B", 7)).key.definition


def test_rebinned_descriptions_share_a_key_but_not_info_equality():
    coarse = ObservableInfo("x", ensemble_info=ENSEMBLE)
    fine = ObservableInfo("x", ensemble_info=REBINNED)
    assert coarse != fine
    assert coarse.key == fine.key and hash(coarse.key) == hash(fine.key)
    energy = EnergyObsInfo(irrep="A1g", psq=0, energy_type="elab", level_index=0, ensemble_info=ENSEMBLE)
    rebinned = EnergyObsInfo(irrep="A1g", psq=0, energy_type="elab", level_index=0, ensemble_info=REBINNED)
    assert isinstance(energy.key, EnergyKey) and energy.key == rebinned.key
    assert energy.key != EnergyObsInfo(irrep="A1g", psq=0, energy_type="ecm", level_index=0,
                                       ensemble_info=ENSEMBLE).key


def test_correlator_native_key_is_renamed_and_key_is_the_observable_key():
    from sigmondsamplings.correlators.keys import CorrelatorInfo
    from sigmondsamplings.correlators.operators import parse_operator

    op = parse_operator("isosinglet P=(0,0,0) A1gp_1 SS_0")
    native = CorrelatorAtTimeInfo(CorrelatorInfo(op, op), 3, hermitian=True)
    info = CorrelatorObsInfo(native_key=native, ensemble_info=ENSEMBLE)
    assert info.native_key == native
    assert CorrelatorObsInfo(key=native, ensemble_info=ENSEMBLE).native_key == native  # legacy kwarg
    assert info.key.native == native and info.key.ensemble == ENSEMBLE.key  # typed since step 3
    assert info.key == CorrelatorObsInfo(native_key=native, ensemble_info=REBINNED).key


# -- estimate refs and SigmondData identity -------------------------------------


def test_identity_is_key_and_estimate():
    first, second = sampling(1.0), sampling(2.0)
    assert first.key == second.key and first.estimate != second.estimate and first != second
    assert sampling(1.0) == first and hash(sampling(1.0)) == hash(first)
    assert sampling(1.0, ensemble=REBINNED).key == first.key
    assert sampling(1.0, ensemble=REBINNED) != first  # sample context is part of the ref
    assert isinstance(first.estimate, EstimateRef) and first.estimate.producer == "samples"


def test_refs_are_equal_across_processes():
    code = (
        "import numpy as np;"
        "from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo;"
        "from sigmondsamplings.sampling import SigmondSampling;"
        "info = ObservableInfo('x', 0, ensemble_info=EnsembleInfo('ens_A', 100));"
        "s = SigmondSampling(1.0 + 0.01 * np.arange(21, dtype=float), info, SamplingInfo('bootstrap', 20, seed=42));"
        "print(s.estimate.digest)"
    )
    env = dict(os.environ, PYTHONHASHSEED="12345")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == sampling(1.0).estimate.digest


@pytest.mark.parametrize("lazy", [False, True])
def test_loading_one_unchanged_file_twice_gives_equal_data(tmp_path, lazy):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "a"), sampling(2.0, "b")])
    first = list(SigmondLoader(str(path), lazy=lazy).observables)
    second = list(SigmondLoader(str(path), lazy=lazy).observables)
    assert first == second
    assert all(obs.estimate.producer == "import" for obs in first)
    if lazy:
        assert not any(obs.is_materialized for obs in first + second)
    eager = list(SigmondLoader(str(path)).observables)
    assert eager == first  # eager and lazy reads of one record agree


def test_rewriting_a_file_gives_new_refs(tmp_path):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "a")])
    before = SigmondLoader(str(path)).observables[0]
    write(path, [sampling(5.0, "a")], overwrite=True, mode="w")
    after = SigmondLoader(str(path)).observables[0]
    assert before.key == after.key and before.estimate != after.estimate
    write(path, [sampling(7.0, "a")], overwrite=True, mode="a")  # record replaced in place
    appended = SigmondLoader(str(path)).observables[0]
    assert appended.estimate not in (before.estimate, after.estimate)


def test_file_without_revision_uses_path_size_and_mtime(tmp_path):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "a")])
    with h5py.File(path, "r+") as f:
        del f.attrs[ARTIFACT_ATTR]  # as written by Sigmond itself
    copy = shutil.copy2(path, tmp_path / "copy.hdf5")
    original = SigmondLoader(str(path)).observables[0]
    assert SigmondLoader(str(path)).observables[0] == original
    assert SigmondLoader(str(copy)).observables[0].estimate != original.estimate


def test_pickle_keeps_identity_and_reads_old_state():
    obs = sampling(1.0)
    assert pickle.loads(pickle.dumps(obs)) == obs
    old = SigmondSampling.__new__(SigmondSampling)
    state = {k: v for k, v in obs.__dict__.items() if k not in ("_data", "_estimate")}
    old.__setstate__(dict(state, data=obs.data))  # a pickle from before .data was a property
    np.testing.assert_array_equal(old.data, obs.data)
    assert old == obs


# -- collections ----------------------------------------------------------------


def test_collections_keep_occurrences_and_concatenate():
    a, a2, b = sampling(1.0, "a"), sampling(9.0, "a"), sampling(2.0, "b")
    both = ObservableCollection([a, a2])
    assert len(both) == 2
    assert len(ObservableCollection([a]) + ObservableCollection([a, b])) == 3
    assert list(ObservableCollection([a, a2, b]) - ObservableCollection([a2])) == [a, b]
    assert a.key in both and sampling(1.0, "b") not in both


def test_to_dict_keys_by_observable_key_and_raises_on_duplicates():
    a, b = sampling(1.0, "a"), sampling(2.0, "b")
    mapping = ObservableCollection([a, b]).to_dict()
    assert list(mapping) == [a.key, b.key] and [str(k) for k in mapping] == ["a 0", "b 0"]
    assert ObservableCollection([a, b], return_type="dict").obs.name == {a.key: "a", b.key: "b"}
    a2 = sampling(9.0, "a")
    with pytest.raises(ValueError, match="duplicate observable key a 0") as excinfo:
        ObservableCollection([a, a2]).to_dict()
    assert str(a.estimate) in str(excinfo.value) and str(a2.estimate) in str(excinfo.value)
    with pytest.raises(ValueError, match="duplicate observable key"):
        ObservableCollection([a, a2], return_type="dict").obs.name


# -- snapshot methods -----------------------------------------------------------


def test_with_data_keeps_key_and_derives_a_new_ref():
    obs = sampling(1.0)
    new = obs.with_data(obs.data * 2)
    assert new.key == obs.key and new.estimate != obs.estimate
    writable(new)[0] = -1.0
    assert obs.data[0] == 1.0
    assert obs.with_data(obs.data) == obs  # same numbers, same ref
    with pytest.raises(ValueError, match="shape"):
        obs.with_data(obs.data[:-1])


def test_with_display_preserves_key_and_estimate():
    obs = sampling(1.0)
    pretty = obs.with_display(latex=r"C_{22}(8)")
    assert pretty.key == obs.key and pretty.estimate == obs.estimate
    assert pretty.observable_info.latex_str == r"C_{22}(8)" and obs.observable_info.latex_str != r"C_{22}(8)"


def test_reinterpret_gives_a_new_key_and_a_linked_ref():
    obs = sampling(1.0, "a")
    members = {obs.observable_info}
    renamed = obs.reinterpret(name="b")
    assert obs.observable_info in members  # the original is untouched and still reachable
    assert str(renamed.key) == "b 0" and renamed.estimate != obs.estimate
    assert renamed.estimate.inputs == (obs.estimate,)
    np.testing.assert_array_equal(renamed.data, obs.data)
    resampled = obs.reinterpret(name="b", data=obs.data + 1)
    assert resampled.key == renamed.key and resampled.estimate != renamed.estimate
    with pytest.raises(ValueError, match="unchanged"):
        obs.reinterpret(latex_str="x")
    with pytest.raises(TypeError, match="no field"):
        obs.reinterpret(not_a_field=1)


def test_named_gives_a_named_key():
    total = sampling(1.0, "m_K") + sampling(2.0, "m_pi")
    threshold = total.named("threshold_K_pi", latex=r"E_{K\pi}")
    assert isinstance(threshold.key, NamedKey) and str(threshold.key) == "threshold_K_pi 0"
    assert threshold.estimate.inputs == (total.estimate,)
    assert threshold.observable_info.latex_str == r"E_{K\pi}"


# -- in-place edits from user code ------------------------------------------------


def test_assigning_or_writing_data_from_user_code_raises():
    obs = sampling(1.0)
    before = (obs.estimate, obs.data.copy())
    with pytest.raises(SnapshotEditError, match="with_data"):
        obs.data = obs.data * 3
    with pytest.raises(ValueError, match="read-only"):
        obs.data[0] = 5.0
    assert obs.estimate == before[0] and np.array_equal(obs.data, before[1])


def test_lazy_data_is_read_only_and_cannot_be_assigned(tmp_path):
    obs = SigmondLoader(str(write(tmp_path / "f.hdf5", [sampling(1.0)])), lazy=True).observables[0]
    before = obs.estimate
    with pytest.raises(SnapshotEditError):
        obs.data = np.ones(21)
    with pytest.raises(ValueError, match="read-only"):
        obs.data[0] = 5.0
    assert obs.estimate == before and obs.data[0] == 1.0


def test_identity_setters_raise_from_user_code_only():
    info = ObservableInfo("x", ensemble_info=ENSEMBLE)
    key = info.key
    for field, value in [("name", "y"), ("index", 2), ("re_im", "im"), ("irrep", "A1g")]:
        with pytest.raises(SnapshotEditError, match=field):
            setattr(info, field, value)
    with pytest.raises(SnapshotEditError, match="ensemble"):
        info.ensemble_info = EnsembleInfo("ens_B", 100)
    assert info.key == key and isinstance(SnapshotEditError("x"), AttributeError)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        info.ensemble_info = EnsembleInfo("ens_A", 100, num_bins=20)  # a description edit
        info.latex_str = "x"  # presentation
        ObservableCollection([sampling(1.0)]).obs.replace(name="z")  # library-internal edit
        sampling(1.0).with_display(latex="y")
        sampling(1.0).copy()


def test_info_replace_returns_a_changed_copy_and_leaves_the_original():
    info = ObservableInfo("x", ensemble_info=ENSEMBLE)
    renamed = info.replace(name="y", index=2)
    assert (renamed.name, renamed.index) == ("y", 2) and (info.name, info.index) == ("x", 0)
    assert renamed.key != info.key
    with pytest.raises(TypeError, match="no field"):
        info.replace(nonexistent=1)


def test_moving_a_sampling_to_another_ensemble_in_place_raises():
    obs = sampling(1.0)
    with pytest.raises(SnapshotEditError, match="reinterpret"):
        obs.ensemble_info = EnsembleInfo("ens_B", 100)
    assert obs.key.ensemble == EnsembleKey.of(ENSEMBLE)
    obs.ensemble_info = EnsembleInfo(ENSEMBLE.name, 100, num_bins=20)  # a rebinned description
    assert obs.key.ensemble == EnsembleKey.of(ENSEMBLE)
