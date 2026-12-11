"""Numerical, identity and coverage contracts for symmetry averages."""
from dataclasses import replace

import numpy as np
import pytest

from sigmondsamplings.bins import SigmondBins
from sigmondsamplings.correlators import (
    BasicLapHOperator,
    CorrelatorAtTimeInfo,
    CorrelatorIndex,
    CorrelatorInfo,
    GenIrrepOperator,
    average_matrices,
    averaged_operator,
    averaging_plan,
)
from sigmondsamplings.correlators.observables import observable_info_for
from sigmondsamplings.info import EnsembleInfo, SamplingInfo

ENS = EnsembleInfo("average_test", 6, spatial_extent=8, temporal_extent=16, num_streams=1)


def terms(*, rows=(1, 2, 3), times=(0, 1), momentum=(0, 0, 0), missing=None):
    items, raw = [], {}
    for row in rows:
        ops = [BasicLapHOperator.single("pion", momentum, "T1up", row, "SS", i)
               for i in range(2)]
        for t in times:
            for i in range(2):
                for j in range(2):
                    if missing and missing(row, t, i, j):
                        continue
                    values = row * 10 + i * 3 + j + t + np.arange(6) / 10
                    values = values + 1j * (row + 2 * i - j + np.arange(6) / 20)
                    key = CorrelatorAtTimeInfo(CorrelatorInfo(ops[i], ops[j]), t)
                    info = observable_info_for(key.to_sigmond(), "re", ENS)
                    items.append(SigmondBins(values, info, is_complex=True))
                    raw[row, t, i, j] = values
    return CorrelatorIndex.from_collection(items), raw


def matrices(index):
    plan, = averaging_plan(index)
    return plan, [index.matrix(term.operators) for term in plan.terms]


def reduce(ms, ops, **kwargs):
    ids = [tuple(map(str, range(m.values.data.shape[-1]))) for m in ms]
    return average_matrices(ms, result_operators=ops, sample_ids=ids, **kwargs)


@pytest.mark.parametrize("normalise,divisor", [("sum", 1), ("mean", 3)])
def test_hand_computed_complex_coefficients(normalise, divisor):
    index, raw = terms()
    plan, ms = matrices(index)
    coefficients = np.array([[1, 2], [1j, -1], [-2, 3j]])
    result = reduce(ms, plan.result_operators, coefficients=coefficients, normalise=normalise)
    expected = np.zeros((2, 2, 2, 6), dtype=complex)
    for k, row in enumerate((1, 2, 3)):
        for t in (0, 1):
            for i in range(2):
                for j in range(2):
                    value = (raw[row, t, i, j] + raw[row, t, j, i].conj()) / 2
                    expected[t, i, j] += coefficients[k, i] * coefficients[k, j].conj() * value / divisor
    np.testing.assert_allclose(result.matrix.values.data, expected)
    assert result.report.divisor == divisor
    assert result.report.max_diagonal_imag > 0
    assert all(ref.producer == "derived" for ref in result.matrix.values.cell_estimates.flat)
    # The sources retain their measured imaginary diagonals.
    assert np.any(ms[0].values.data[:, 0, 0].imag)


def test_preserve_diagonal_and_conjugate_flipped_input():
    index, raw = terms(missing=lambda row, t, i, j: (i, j) == (0, 1))
    plan, ms = matrices(index)
    result = reduce(ms, plan.result_operators, normalise="mean", diagonal_imag="preserve")
    np.testing.assert_allclose(result.matrix.values.data[0, 0, 1],
                               sum(raw[row, 0, 1, 0].conj() for row in (1, 2, 3)) / 3)
    np.testing.assert_allclose(result.matrix.values.data[0, 0, 0],
                               sum(raw[row, 0, 0, 0] for row in (1, 2, 3)) / 3)


def test_sample_ids_are_checked_even_with_equal_metadata():
    index, _ = terms()
    plan, ms = matrices(index)
    ids = [list(map(str, range(6))) for _ in ms]
    ids[1].reverse()
    with pytest.raises(ValueError, match="sample order"):
        average_matrices(ms, result_operators=plan.result_operators, sample_ids=ids, normalise="mean")
    with pytest.raises(TypeError, match="normalise"):
        reduce(ms, plan.result_operators)


def test_rebinning_context_and_sampling_plan_are_checked():
    index, _ = terms()
    plan, ms = matrices(index)
    changed = ms[1].values.observable_info.copy()
    changed.ensemble_info = EnsembleInfo(ENS.name, 6, spatial_extent=32)
    values = ms[1].values._new(ms[1].values.data, changed, True)
    with pytest.raises(ValueError, match="context"):
        reduce([ms[0], ms[1]._replace(values=values)], plan.result_operators, normalise="mean")
    with pytest.raises(ValueError, match="sample"):
        reduce([ms[0], ms[1]._replace(values=ms[1].values.resample(SamplingInfo("jackknife", 6)))],
               plan.result_operators, normalise="mean")


def test_intersection_drops_whole_time_and_reports_it():
    index, _ = terms(missing=lambda row, t, i, j: row == 2 and t == 1 and i != j)
    plan, = averaging_plan(index)
    with pytest.warns(UserWarning, match="left out"):
        ms = [index.matrix(term.operators) for term in plan.terms]
    with pytest.raises(ValueError, match="unequal term times"):
        reduce(ms, plan.result_operators, normalise="mean")
    result = reduce(ms, plan.result_operators, normalise="mean", time_policy="intersection")
    assert result.matrix.times == (0,)
    assert result.report.omitted_times == (1,)


def test_missing_operator_never_shifts_a_term_into_another_frame():
    index, _ = terms(missing=lambda row, t, i, j: row == 2 and (i == 1 or j == 1))
    with pytest.raises(ValueError, match="missing from raw channels"):
        averaging_plan(index)
    plan, = averaging_plan(index, basis_policy="intersection")
    assert len(plan.result_operators) == 1 and len(plan.dropped_operators) == 1
    assert [term.channel.row for term in plan.terms] == [1, 2, 3]
    assert all(term.operators[0].hadrons[0].spatial_id == 0 for term in plan.terms)


def test_plan_uses_names_when_operator_order_is_shuffled():
    index, _ = terms()
    reversed_index = CorrelatorIndex.from_collection(reversed(list(index._by_key.values())))
    plan, = averaging_plan(reversed_index)
    for term in plan.terms:
        assert [op.hadrons[0].spatial_id for op in term.operators] == [0, 1]


def test_psq9_orbits_remain_separate():
    a, _ = terms(rows=(1,), momentum=(3, 0, 0))
    b, _ = terms(rows=(1,), momentum=(2, 2, 1))
    index = CorrelatorIndex.from_collection([*a._by_key.values(), *b._by_key.values()])
    plans = averaging_plan(index)
    assert {p.orbit for p in plans} == {(0, 0, 3), (1, 2, 2)}
    assert len({p.group_name for p in plans}) == 2


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("irrep", [False, True])
def test_reference_naming(spatial, irrep):
    # Frozen expectations from sigmond_scripts _getAveragedOperator; the CG
    # occurrence ID is retained independently of presentation switches.
    op = BasicLapHOperator.from_sigmond(
        "isotriplet_pion_pion T1up_2 CG_1 [P=(0,0,1) A2m SS_0] [P=(0,0,-1) A2m SS_1]")
    result = averaged_operator(op, spatial_info=spatial, irrep_info=irrep)
    bodies = ["1" + (f"_SS{i}" if spatial else "") + ("A2m" if irrep else "") for i in (0, 1)]
    assert result.name == "".join(f"P({body})" for body in bodies)
    assert result.index == 1 and result.row is None
    single = BasicLapHOperator.single("pion", (0, 0, 0), "T1up", 1, "SS", 3)
    assert averaged_operator(single, spatial_info=spatial, irrep_info=irrep).name == "P-SS_3"


def test_collision_gi_backward_and_invalid_weights():
    index, _ = terms()
    plan, ms = matrices(index)
    gi = GenIrrepOperator.from_channel(plan.channel, name="X")
    with pytest.raises(ValueError, match="explicit map"):
        averaged_operator(gi)
    with pytest.raises(ValueError, match="backward"):
        averaged_operator(replace(ms[0].operators[0], backwards=True))
    with pytest.raises(ValueError, match="weights"):
        reduce(ms, plan.result_operators, normalise="mean", weights=[0, 0, 0])
    with pytest.raises(ValueError, match="coefficients"):
        reduce(ms, plan.result_operators, normalise="mean", coefficients=[[1]])


def test_jackknife_of_average_equals_average_of_aligned_jackknives():
    index, _ = terms()
    plan, ms = matrices(index)
    jack = SamplingInfo("jackknife", 6)
    a = reduce(ms, plan.result_operators, normalise="mean").matrix.values.resample(jack)
    jack_ms = [m._replace(values=m.values.resample(jack)) for m in ms]
    b = reduce(jack_ms, plan.result_operators, normalise="mean").matrix.values
    np.testing.assert_allclose(a.data, b.data)
    np.testing.assert_allclose(a.error, b.error)


def test_name_collision_and_distinct_cg_occurrences():
    op = BasicLapHOperator.from_sigmond(
        "isotriplet_pion_pion T1up_1 [P=(0,0,1) A2m SS_0] [P=(0,0,-1) A2m SS_0]")
    other = replace(op, hadrons=(op.hadrons[0], replace(op.hadrons[1], spatial_id=1)))
    items = []
    for item in (op, other):
        key = CorrelatorAtTimeInfo(CorrelatorInfo(item, item), 0)
        info = observable_info_for(key.to_sigmond(), "re", ENS)
        items.append(SigmondBins(np.ones(6), info))
    index = CorrelatorIndex.from_collection(items)
    with pytest.raises(ValueError, match="name collision"):
        averaging_plan(index, spatial_info=False)
    assert len(averaging_plan(index)[0].result_operators) == 2
    assert averaged_operator(op) != averaged_operator(replace(op, lg_cg=1))


def test_reducer_rejects_inequivalent_momentum_orbits():
    a, _ = terms(rows=(1,), momentum=(3, 0, 0))
    b, _ = terms(rows=(1,), momentum=(2, 2, 1))
    pa, ma = matrices(a)
    _, mb = matrices(b)
    with pytest.raises(ValueError, match="orbits"):
        reduce([*ma, *mb], pa.result_operators, normalise="mean")


def test_same_compatibility_name_cannot_hide_different_displacements():
    items = []
    for row, displacement in ((1, 2), (2, 3)):
        op = BasicLapHOperator.single("pion", (0, 0, 0), "T1up", row, "SD", 0,
                                      displacement=displacement)
        key = CorrelatorAtTimeInfo(CorrelatorInfo(op, op), 0)
        info = observable_info_for(key.to_sigmond(), "re", ENS)
        items.append(SigmondBins(np.ones(6), info))
    with pytest.raises(ValueError, match="different operator constructions"):
        averaging_plan(CorrelatorIndex.from_collection(items))
