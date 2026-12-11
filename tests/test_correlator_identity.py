"""Step 3 of the observable key design: typed correlator-path keys and pivot IDs.

Covers operator qualification, correlator/VEV/overlap/effective-energy keys,
pivot IDs derived from input refs, qualifications and estimate refs through
import, matrix assembly, rotation, selection and export, and point infos
(``PointObsInfo``) replacing the at-coordinate and array infos.
"""

from __future__ import annotations

import numpy as np
import pytest
from pivot_data import spectrum

from sigmondsamplings.correlators import CorrelatorIndex, SinglePivot
from sigmondsamplings.correlators.effective import effective_energy
from sigmondsamplings.correlators.matrix import CorrelatorMatrix
from sigmondsamplings.data import SigmondData
from sigmondsamplings.identity import EnsembleKey, SnapshotEditError
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.keys import (
    CorrelatorKey,
    CorrelatorSeriesKey,
    DerivedSeriesKey,
    EffectiveEnergySeriesKey,
    NamedSeriesKey,
    OperatorKey,
    OverlapKey,
    PointKey,
    VEVKey,
    unqualified,
)
from sigmondsamplings.metadata import (
    EffectiveEnergyInfo,
    PointObsInfo,
    RotationBinding,
    SeriesInfo,
    ensemble_record,
    generated_name,
)
from sigmondsamplings.observable_collection import ObservableCollection
from sigmondsamplings.sampling import SigmondSampling

SETTINGS = dict(norm_time=1, metric_time=1, diagonalize_time=3, min_inv_condition=1e-8)


def solve(matrix, **changes):
    return SinglePivot.from_matrix(matrix, **{**SETTINGS, **changes})


def write(path, items):
    SigmondWriter(create_backups=False).write_hdf5(str(path), list(items), group="g")
    return path


def bindings_of(collection):
    """(native key, sink binding, source binding, component) of every correlator cell."""
    return sorted(
        (str(o.observable_info.native_key), o.observable_info.sink_rotation,
         o.observable_info.source_rotation, o.observable_info.re_im)
        for o in collection
        if hasattr(o.observable_info, "sink_rotation")
    )


# -- keys -----------------------------------------------------------------------


def test_correlator_keys_are_typed_and_qualified():
    matrix, _ = spectrum()
    cell = matrix.values.infos[2, 0, 1]
    key = cell.key
    assert isinstance(key, CorrelatorKey) and isinstance(key.series, CorrelatorSeriesKey)
    assert key.time == 2 and key.native == cell.native_key and key.component == "re"
    assert key.sink == OperatorKey(cell.sink) and key.hermitian
    assert key.series.at(2) == key and key.series.at(3) != key
    rebinned = EnsembleInfo(cell.ensemble_info.name, 12, num_bins=6)
    assert type(cell)(native_key=cell.native_key, ensemble_info=rebinned).key == key

    p = solve(matrix)
    rotated = p.rotate(matrix).values.infos[2, 0, 1]
    assert rotated.key.sink.rotation == RotationBinding(p.identifier, 0)
    assert rotated.key.source.rotation == RotationBinding(p.identifier, 1)
    assert rotated.key != rotated.with_rotation(None, None).key
    assert unqualified(rotated.key) == rotated.with_rotation(None, None).key


def test_vev_and_overlap_keys():
    matrix, _ = spectrum(vevs=True)
    vev = matrix.vevs.infos[1]
    assert vev.key == VEVKey(EnsembleKey.of(vev.ensemble_info), OperatorKey(vev.operator))
    qualified = vev.with_rotation(RotationBinding("abc", 1))
    assert qualified.key.operator.rotation.index == 1 and qualified.key != vev.key
    assert qualified.rot_idx == 1 and type(vev).from_attrs(qualified, qualified.to_attrs()) == qualified

    p = solve(spectrum()[0])
    amps = {op: SigmondSampling(np.full(13, 1.0 + k), ObservableInfo(op.coordinate, ensemble_info=p.ensemble_info),
                                p.sampling_info)
            for k, op in enumerate(p.rotated_operators)}
    overlap = p.overlaps(amps)
    info = overlap.infos[0, 1]
    assert isinstance(info.key, OverlapKey) and info.key.level.pivot_id == p.identifier
    assert info.name.startswith(f"Z2_{p.label}_")


def test_effective_energy_point_keys_exclude_the_target():
    matrix, _ = spectrum()
    p = solve(matrix)
    eff = effective_energy(p.rotate(matrix).diagonal(component="real"))
    info = eff.infos[0, 1]
    key = info.key
    assert isinstance(key, PointKey) and isinstance(key.family, EffectiveEnergySeriesKey)
    assert key.time == info.time and key.family.source.sink.rotation == RotationBinding(p.identifier, 1)
    assert key.family.algorithm == "forward" and key.family.step == 1
    assert eff.infos[1, 1].key.family == key.family and eff.infos[1, 1].key != key


# -- pivot IDs ------------------------------------------------------------------


def test_pivot_ids_follow_input_data_and_reproduce():
    a, _ = spectrum(noise=0.001)
    b, _ = spectrum(noise=0.002)
    p, q = solve(a), solve(b)
    assert p.identifier != q.identifier  # same settings and labels, different data
    assert solve(a).identifier == p.identifier and solve(spectrum(noise=0.001)[0]).identifier == p.identifier
    assert solve(a, diagonalize_time=4).identifier != p.identifier
    assert len(p.identifier) == 64 and p.label == p.identifier[:8] and p.ref.digest == p.identifier


def test_pivot_id_persists_and_legacy_files_recover_it(tmp_path):
    matrix, _ = spectrum()
    p = solve(matrix)
    p.write(tmp_path / "p.hdf5")
    assert SinglePivot.read(tmp_path / "p.hdf5").identifier == p.identifier

    from dataclasses import replace

    legacy = replace(p, input_refs=None)  # a pivot file written before input refs
    assert legacy.ref is None and len(legacy.identifier) == 8
    assert legacy.with_inputs(matrix).identifier == p.identifier
    with pytest.raises(ValueError, match="build basis"):
        legacy.with_inputs(matrix.select(matrix.operators[:2]))


# -- qualifications through the correlator path ----------------------------------


@pytest.mark.parametrize("lazy", [False, True])
def test_import_matrix_pivot_selection_export_keeps_qualifications(tmp_path, lazy):
    matrix, _ = spectrum(noise=0.001)
    p = solve(matrix)
    rotated = p.rotate(matrix)
    assert rotated.bindings == {op.coordinate: RotationBinding(p.identifier, k)
                                for k, op in enumerate(p.rotated_operators)}
    path = write(tmp_path / "rotated.hdf5", rotated.to_collection(include_vevs=False))

    loader = SigmondLoader(str(path), lazy=lazy)
    reassembled = loader.correlators.matrix(rotated.operators)
    assert reassembled.bindings == rotated.bindings
    assert bindings_of(reassembled.to_collection()) == bindings_of(rotated.to_collection())

    ops = list(reversed(rotated.operators[1:]))
    selected = reassembled.select(ops)
    assert selected.bindings == {op.coordinate: rotated.bindings[op.coordinate] for op in ops}
    for t, i, j in np.ndindex(selected.values.infos.shape):
        cell = selected.values.infos[t, i, j]
        assert cell.sink_rotation == rotated.bindings[ops[i].coordinate]
        assert cell.source_rotation == rotated.bindings[ops[j].coordinate]
        assert cell.time == selected.times[t]
    diagonal = selected.diagonal(component="real")
    keys = [diagonal.infos[t, k].key for t in range(diagonal.shape[0]) for k in range(2)]
    assert all(k.sink.rotation == k.source.rotation is not None for k in keys)

    exported = write(tmp_path / "exported.hdf5", selected.to_collection())
    again = SigmondLoader(str(exported), lazy=lazy).observables
    assert bindings_of(again) == bindings_of(selected.to_collection())
    original = {o.observable_info.key: o.estimate for o in loader.observables}
    assert {o.observable_info.key for o in again} <= set(original)


def _roots(ref, imported):
    """The imported refs that ``ref`` was derived from (itself, if imported)."""
    if ref in imported:
        return {ref}
    return set().union(*(_roots(r, imported) for r in ref.inputs)) if ref.inputs else set()


@pytest.mark.parametrize("lazy", [False, True])
def test_import_matrix_pivot_selection_export_keeps_estimate_refs(tmp_path, lazy):
    matrix, _ = spectrum(noise=0.001)
    path = write(tmp_path / "input.hdf5",
                 matrix.to_collection(include_vevs=False, upper_triangle_only=True))
    loader = SigmondLoader(str(path), lazy=lazy)
    imported = {o.observable_info.key: o.estimate for o in loader.observables}
    ops = matrix.operators

    # Every stored cell leaves with the ref it was read with; the mirrored cells
    # are derived from it.
    reassembled = loader.correlators.matrix(ops)
    exported = {o.observable_info.key: o.estimate for o in reassembled.to_collection()}
    assert {k: exported[k] for k in imported} == imported
    for key, ref in exported.items():
        if key not in imported:
            assert ref.producer == "derived" and _roots(ref, set(imported.values()))

    # Eager and lazy loads of one file agree, so the pivot solved from either has one ID.
    other = SigmondLoader(str(path), lazy=not lazy).correlators.matrix(ops)
    assert other.values.estimate == reassembled.values.estimate
    p = solve(reassembled)
    assert p.identifier == solve(other).identifier

    # Selection and the real diagonal keep the refs.
    picked = list(reversed(ops[1:]))
    selected = reassembled.select(picked)
    for o in selected.to_collection():
        assert o.estimate == exported[o.observable_info.key]
    diagonal = reassembled.diagonal(component="real")
    for o in diagonal.to_collection():
        roots = _roots(o.estimate, set(imported.values()))
        assert len(roots) == 1 and roots <= set(imported.values())

    # Rotated cells are derived from the input and the pivot, reproducibly, and
    # selection, the diagonal and export keep them.
    rotated = p.rotate(reassembled)
    again = solve(other).rotate(other)
    assert np.array_equal(rotated.values.cell_estimates, again.values.cell_estimates)
    cell = rotated.values.cell_estimates[0, 0, 0]
    assert p.ref in cell.inputs and reassembled.values.estimate in cell.inputs
    sub = rotated.select(list(reversed(rotated.operators)))
    rot_refs = {o.observable_info.key: o.estimate for o in rotated.to_collection()}
    assert all(o.estimate == rot_refs[o.observable_info.key] for o in sub.to_collection())
    diag = sub.diagonal(component="real")
    assert all(_roots(o.estimate, set(rot_refs.values())) for o in diag.to_collection())


def test_two_pivots_with_identical_labels_coexist_with_diagnostics(tmp_path):
    a, _ = spectrum(noise=0.001)
    b, _ = spectrum(noise=0.002)
    p, q = solve(a), solve(b)
    rp, rq = p.rotate(a), q.rotate(b)
    cp, cq = rp.values[2, 0, 1], rq.values[2, 0, 1]
    assert cp.observable_info.native_key == cq.observable_info.native_key
    assert cp.observable_info.key != cq.observable_info.key

    both = ObservableCollection([cp, cq])
    assert len(both) == 2 and len(both.to_dict()) == 2

    with pytest.raises(ValueError, match="ambiguous native key.*index each pivot"):
        CorrelatorIndex.from_collection([cp, cq])
    with pytest.raises(ValueError, match="Duplicate logical observable"):
        write(tmp_path / "both.hdf5", [cp, cq])


def test_a_matrix_rejects_mixed_qualifications_of_one_operator():
    matrix, _ = spectrum()
    infos = matrix.values.infos.copy()
    infos[0, 0, 1] = infos[0, 0, 1].with_rotation(RotationBinding("pivotA", 0), None)
    with pytest.raises(ValueError, match="carries 2 qualifications"):
        CorrelatorMatrix(matrix.info, matrix.values._with_replaced_infos(infos))
    with pytest.raises(ValueError, match="outside the basis"):
        CorrelatorMatrix(matrix.info, matrix.values, bindings={"nope": None})


# -- point infos ----------------------------------------------------------------

ENSEMBLE = EnsembleInfo("point_test", 12, spatial_extent=8, temporal_extent=16)


def legacy_at_record(element, coord, value, ensemble):
    """The storage name and attrs the version-1 ``AtObsInfo`` wrote."""
    record = dict(obs_kind="at", metadata_version=1, coord=coord, value=value,
                  element=element.to_record(),
                  context=dict(index=0, op_type="n", re_im="re", ensemble=ensemble_record(ensemble)))
    prefix = "EffEn" if isinstance(element, EffectiveEnergyInfo) else "At"
    attrs = dict(obs_kind="at", metadata_version=1, coord=coord, value=value,
                 element=element.to_record(), identity_record=record)
    return generated_name(prefix, record), attrs


def test_version_1_at_records_load_as_point_infos():
    element = EffectiveEnergyInfo(SeriesInfo('{"name": "C"}', (("op", "a"),)))
    name, attrs = legacy_at_record(element, "time", 3, ENSEMBLE)
    info = PointObsInfo.from_attrs(ObservableInfo(name, ensemble_info=ENSEMBLE), attrs)
    assert info == PointObsInfo.of(element, "time", 3, ensemble_info=ENSEMBLE)
    assert isinstance(info.key, PointKey) and info.key.family == element.series_key(ENSEMBLE)
    assert info.name != name  # re-export writes the point key's generated name

    tampered = dict(attrs, value=4)
    with pytest.raises(ValueError, match="identity record"):
        PointObsInfo.from_attrs(ObservableInfo(name, ensemble_info=ENSEMBLE), tampered)
    with pytest.raises(ValueError, match="storage name"):
        PointObsInfo.from_attrs(ObservableInfo("At_ID" + "0" * 32, ensemble_info=ENSEMBLE), attrs)


def test_point_keys_follow_component_and_ensemble_edits():
    info = PointObsInfo.of(SeriesInfo('{}'), "time", 2, ensemble_info=ENSEMBLE)
    with pytest.raises(SnapshotEditError, match="re_im"):
        info.copy().re_im = "im"
    copy = info.replace(re_im="im")
    assert copy.key.component == "im" and info.key.component == "re" and copy.name != info.name
    rebinned = EnsembleInfo(ENSEMBLE.name, 12, 8, 16, num_bins=6)
    copy = info.copy()
    copy.ensemble_info = rebinned
    assert copy.key == info.key  # the same ensemble ID: binning is sample context
    with pytest.raises(SnapshotEditError, match="another ensemble"):
        info.copy().ensemble_info = EnsembleInfo("other", 12)
    other = info.replace(ensemble_info=EnsembleInfo("other", 12))
    assert other.key.ensemble == EnsembleKey.of("other")
    assert other.key.family.ensemble == EnsembleKey.of("other")


def test_arrays_use_plain_infos_and_time_cells_are_series_points():
    plan = SamplingInfo.jackknife_for(ENSEMBLE)
    times = np.arange(4)
    data = SigmondData.from_data(np.ones((2, 4, 13)), "C", plan, dim_names=("op", "time"),
                                 coords={"op": ["a", "b"], "time": times}, ensemble_info=ENSEMBLE)
    assert type(data.observable_info) is ObservableInfo
    cell = data.infos[1, 2]
    assert isinstance(cell, PointObsInfo) and cell.time == 2
    assert isinstance(cell.key.family, NamedSeriesKey)
    assert cell.key.family.coordinates == (("op", "b"),)
    assert data.infos[1, 0].key.family == cell.key.family

    # Time-wise arithmetic gives one derived family per series, a point per time.
    product = data * data
    family = product.infos[1, 0].key.family
    assert isinstance(family, DerivedSeriesKey)
    assert all(product.infos[1, t].key.family == family for t in range(4))
    assert product.infos[0, 0].key.family != family

    flat = SigmondData.from_data(np.ones((2, 13)), "V", plan, dim_names=("op",),
                                 ensemble_info=ENSEMBLE)
    assert type(flat.infos[1]) is ObservableInfo and flat.infos[1].name == "V[1]"
