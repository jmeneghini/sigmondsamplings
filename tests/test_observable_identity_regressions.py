"""Step 0 of the observable key design: the six identity failures as strict xfails.

Each test asserts the *required* behavior from the "Why this change" table in
``docs/observable_key_design_handoff.md`` and is marked ``xfail(strict=True)`` with
``raises=AssertionError``, so it must fail on that assertion and nothing else. When a
later step fixes a failure, the strict marker turns the unexpected pass into an error:
remove the marker in the same change and name the test in that step's exit condition.

| Test | Expected to pass after |
| --- | --- |
| rename_keeps_set_membership | step 5 (setters removed); step 1 via snapshot methods |
| equal_metadata_estimates_both_survive | passes since step 1 |
| ensemble_equality_and_hash_agree | passes since step 1 |
| reim_pairing_respects_simplicity | step 2 |
| matrix_export_keeps_pivot_bindings | step 3 |
| replaced_view_does_not_alias_samples | step 5 |
"""

from __future__ import annotations

import numpy as np
import pytest
from pivot_data import spectrum

from sigmondsamplings.correlators import SinglePivot
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.observable_collection import ObservableCollection
from sigmondsamplings.sampling import SigmondSampling

ENSEMBLE = EnsembleInfo("ens_A", 100)
SAMPLING = SamplingInfo("bootstrap", 20, seed=42)


def regression(step: str, reason: str):
    return pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=f"{reason} (fixed in step {step})"
    )


def info(name: str = "x", op_type: str = "n", re_im: str = "re") -> ObservableInfo:
    return ObservableInfo(name=name, index=0, op_type=op_type, re_im=re_im, ensemble_info=ENSEMBLE)


def sampling(value: float, **kwargs) -> SigmondSampling:
    return SigmondSampling(np.full(21, value), info(**kwargs), SAMPLING)


@regression("5", "renaming an info changes its hash, so a set can no longer find it")
def test_rename_keeps_set_membership():
    target = info("a")
    members = {target}
    try:
        target.name = "b"
    except (AttributeError, TypeError):
        pass  # identity fields without setters satisfy the contract
    assert target in members


def test_equal_metadata_estimates_both_survive():
    first, second = sampling(1.0), sampling(2.0)
    assert first != second
    assert len(ObservableCollection([first, second])) == 2


def test_ensemble_equality_and_hash_agree():
    small = EnsembleInfo("ens_A", 100, spatial_extent=16, temporal_extent=32)
    large = EnsembleInfo("ens_A", 100, spatial_extent=24, temporal_extent=48)
    if small == large:
        assert hash(small) == hash(large)
        assert len({small, large}) == 1
    else:
        assert len({small, large}) == 2


@regression("2", "Re and Im records with the same name and index fuse across simplicity flags")
@pytest.mark.parametrize("lazy", [False, True])
def test_reim_pairing_respects_simplicity(tmp_path, lazy):
    path = tmp_path / "mixed_simplicity.hdf5"
    parts = [sampling(1.0, op_type="s", re_im="re"), sampling(2.0, op_type="n", re_im="im")]
    SigmondWriter(create_backups=False).write_hdf5(str(path), parts, group="g")
    loaded = list(SigmondLoader(str(path), lazy=lazy).observables)
    assert len(loaded) == 2
    assert not any(obs.is_complex for obs in loaded)


@regression("3", "matrix export rebuilds keys from operators and drops the cells' pivot bindings")
def test_matrix_export_keeps_pivot_bindings():
    matrix, _ = spectrum()
    pivot = SinglePivot.from_matrix(
        matrix, norm_time=1, metric_time=1, diagonalize_time=3, min_inv_condition=1e-8
    )
    rotated = pivot.rotate(matrix)
    cell = rotated.values.infos[2, 1, 2]
    assert cell.sink_rotation is not None and cell.source_rotation is not None

    def bindings(collection):
        return [
            (obs.observable_info.sink_rotation, obs.observable_info.source_rotation)
            for obs in collection
            if obs.observable_info.native_key == cell.native_key
        ]

    expected = [(cell.sink_rotation, cell.source_rotation)]
    assert bindings(rotated.values.to_collection()) == expected
    assert bindings(rotated.to_collection(include_vevs=False)) == expected


@regression("5", "a metadata-only view from obs.replace shares a writable sample buffer")
def test_replaced_view_does_not_alias_samples():
    original = sampling(1.0, name="y")
    renamed = ObservableCollection([original]).obs.replace(name="z")[0]
    try:
        renamed.data[0] = 99.0
    except ValueError:
        pass  # read-only buffers satisfy the contract
    assert original.data[0] == 1.0
