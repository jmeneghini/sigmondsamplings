"""Average symmetry-equivalent matrices without introducing cross-term correlators.

The sample axis is retained. ``sample_ids`` is an assertion about configuration
order (bins) or actual draw identities (samplings), not just SamplingInfo.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations, product
from typing import Literal

import numpy as np

from ..data import _kind_cls
from ..identity import derived_ref, digest
from .keys import CorrelatorMatrixInfo
from .matrix import CorrelatorMatrix, _matrix_infos
from .operators import BasicLapHOperator, Channel, GenIrrepOperator

NAME_MAP = {
    "pion": "P", "eta": "e", "phi": "p", "kaon": "K", "kbar": "k",
    "nucleon": "N", "delta": "D", "sigma": "S", "lambda": "L",
    "xi": "X", "omega": "O",
}


@dataclass(frozen=True)
class AveragingReport:
    term_ids: tuple[str, ...]
    normalise: str
    divisor: float
    omitted_times: tuple[int, ...]
    max_diagonal_imag: float
    sample_order_digest: str


@dataclass(frozen=True)
class AveragingResult:
    matrix: CorrelatorMatrix
    report: AveragingReport


def average_matrices(
    matrices, coefficients=None, *, normalise: Literal["sum", "mean"],
    result_operators, sample_ids, term_ids=None, weights=None,
    time_policy: Literal["strict", "intersection"] = "strict",
    diagonal_imag: Literal["zero", "preserve"] = "zero",
) -> AveragingResult:
    """Reduce aligned matrices: sum_k w_k d_ki conj(d_kj) C_kij / Z.

    Each input must already use the result basis order, established by an
    explicit map, and Hermitian assembly. ``sample_ids[k]`` must identify each
    bin or each actual resampling draw, including the full estimate. Matching
    seeds alone do not establish matching draws. Missing times can only be
    dropped for the entire matrix. No VEVs are combined implicitly.
    """
    matrices = tuple(matrices)
    if not matrices:
        raise ValueError("averaging needs at least one matrix")
    if normalise not in ("sum", "mean"):
        raise ValueError("normalise must be sum or mean")
    if time_policy not in ("strict", "intersection"):
        raise ValueError("time_policy must be strict or intersection")
    if diagonal_imag not in ("zero", "preserve"):
        raise ValueError("diagonal_imag must be zero or preserve")
    first = matrices[0]
    info = CorrelatorMatrixInfo(result_operators, hermitian=True,
                                subtract_vev=first.info.subtract_vev)
    k, n = len(matrices), len(info)
    if any(not isinstance(op, GenIrrepOperator) or op.row is not None for op in info.operators):
        raise ValueError("result operators must be row-averaged GI labels")
    orbits = {tuple(sorted(abs(p) for p in m.info.channel.momentum)) for m in matrices
              if m.info.channel.momentum is not None}
    if len(orbits) > 1:
        raise ValueError("input momentum orbits differ")
    terms = tuple(str(t) for t in (range(k) if term_ids is None else term_ids))
    if len(terms) != k or len(set(terms)) != k:
        raise ValueError("term_ids must be unique and match the number of matrices")
    ids = tuple(tuple(str(x) for x in row) for row in sample_ids)
    ns = first.values.data.shape[-1]
    if len(ids) != k or any(len(row) != ns for row in ids):
        raise ValueError("sample_ids must identify every sample of every term")
    if len(set(ids[0])) != ns or any(row != ids[0] for row in ids):
        raise ValueError("sample order/draw identities differ; align samples before averaging")
    ens = first.values.ensemble_info
    union, common, incomplete = set(), set(first.times), set()
    for term, matrix in zip(terms, matrices):
        if len(matrix) != n:
            raise ValueError(f"{term}: basis size differs from result basis")
        if not matrix.info.hermitian:
            raise ValueError(f"{term}: assemble with hermitian=True before averaging")
        if matrix.info.subtract_vev != info.subtract_vev:
            raise ValueError("cannot mix VEV-subtracted and unsubtracted matrices")
        if matrix.vevs is not None:
            raise ValueError("attached VEVs require a separate connected-correlator plan")
        if any(matrix.bindings.values()):
            raise ValueError("qualified pivot operators cannot be relabeled by averaging")
        channel = matrix.info.channel
        target = info.channel
        if (channel.isospin, channel.strangeness, channel.irrep, channel.momentum_squared) != (
            target.isospin, target.strangeness, target.irrep, target.momentum_squared
        ):
            raise ValueError(f"{term}: quantum numbers differ from result channel")
        if (matrix.values.ensemble_info != ens
                or matrix.values.ensemble_info.__dict__ != ens.__dict__):
            raise ValueError(f"{term}: ensemble or binning context differs")
        if matrix.sampling_info != first.sampling_info or matrix.values.data.shape[-1] != ns:
            raise ValueError(f"{term}: sampling plan or sample length differs")
        if not np.isfinite(matrix.values.data).all():
            raise ValueError(f"{term}: nonfinite correlator values")
        union.update(matrix.times)
        union.update(matrix.omitted_times)
        common.intersection_update(matrix.times)
        incomplete.update(matrix.omitted_times)
    common -= incomplete
    omitted = tuple(sorted(union - common))
    if omitted and time_policy == "strict":
        raise ValueError(f"incomplete or unequal term times: {list(omitted)}")
    times = sorted(common)
    if not times:
        raise ValueError("no common complete times")
    d = np.ones((k, n)) if coefficients is None else np.asarray(coefficients)
    if d.shape != (k, n) or not np.isfinite(d).all():
        raise ValueError(f"coefficients must be finite with shape ({k}, {n})")
    w = np.ones(k) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (k,) or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be finite, nonnegative, and have positive sum")
    divisor = float(w.sum()) if normalise == "mean" else 1.0
    dtype = np.result_type(*(m.values.data.dtype for m in matrices), d.dtype, float)
    out = np.zeros((len(times), n, n, ns), dtype=dtype)
    selected = [m.sel_times(times) for m in matrices]
    for a, matrix in enumerate(selected):
        scale = w[a] / divisor * d[a, :, None] * d[a, None, :].conj()
        out += scale[None, :, :, None] * matrix.values.data
    diag = np.arange(n)
    max_imag = float(np.max(np.abs(out[:, diag, diag].imag)))
    if diagonal_imag == "zero" and np.iscomplexobj(out):
        out[:, diag, diag] = out[:, diag, diag].real
    coords = list(info.coordinates)
    params = dict(normalise=normalise, divisor=divisor, coefficients=d, weights=w,
                  term_ids=terms, sample_order=digest(ids[0]), diagonal_imag=diagonal_imag)
    refs = np.empty(out.shape[:-1], dtype=object)
    parents = [m.values.cell_estimates for m in selected]
    for t, i, j in np.ndindex(refs.shape):
        refs[t, i, j] = derived_ref("channel_average", [p[t, i, j] for p in parents],
                                    params, selector=[times[t], coords[i], coords[j]])
    values = _kind_cls(first.sampling_info)._from_parts(
        out, first.values.observable_info, first.sampling_info, np.iscomplexobj(out),
        ("time", "sink", "source"),
        {"time": times, "sink": coords, "source": coords},
        _matrix_infos(info.operators, times, True, info.subtract_vev, ens), refs,
    )
    matrix = CorrelatorMatrix(info, values, omitted_times=omitted, numeric_type="complex")
    return AveragingResult(matrix, AveragingReport(
        terms, normalise, divisor, omitted, max_imag, digest(ids[0])))


@dataclass(frozen=True)
class AveragingTerm:
    channel: Channel
    operators: tuple


@dataclass(frozen=True)
class AveragingGroup:
    channel: Channel
    orbit: tuple[int, int, int]
    result_operators: tuple[GenIrrepOperator, ...]
    terms: tuple[AveragingTerm, ...]
    dropped_operators: tuple[str, ...] = ()

    @property
    def group_name(self):
        c = self.channel
        return f"PSQ{c.momentum_squared}_{c.irrep}_iso{c.isospin}_S{c.strangeness}_orbit{'_'.join(map(str, self.orbit))}"

    def to_record(self):
        return dict(group=self.group_name, channel=str(self.channel), orbit=list(self.orbit),
                    result_operators=[str(op) for op in self.result_operators],
                    dropped_operators=list(self.dropped_operators),
                    terms=[dict(channel=str(term.channel),
                                mapping={str(a): str(b) for a, b in
                                         zip(self.result_operators, term.operators)})
                           for term in self.terms])


def averaged_operator(operator, *, spatial_info=True, irrep_info=True):
    """Reference sigmond_scripts _getAveragedOperator naming, with validation.

    Naming alone is not a proof of equivalence. BL inputs are assumed to use
    the same construction convention; collisions and unsupported labels raise.
    """
    if not isinstance(operator, BasicLapHOperator) or operator.is_vacuum:
        raise ValueError("automatic averaging requires non-vacuum BL operators; use an explicit map for GI")
    if operator.backwards:
        raise ValueError("backward operators require explicit time/phase alignment first")
    try:
        if operator.n_hadrons == 1:
            h = operator.hadrons[0]
            name = f"{NAME_MAP[h.flavor]}-{h.spatial_type}_{h.spatial_id}"
            index = 0
        else:
            name = ""
            for h in operator.hadrons:
                body = str(sum(p * p for p in h.momentum))
                if spatial_info:
                    body += f"_{h.spatial_type}{h.spatial_id}"
                if irrep_info:
                    body += h.irrep
                name += f"{NAME_MAP[h.flavor]}({body})"
            index = operator.lg_cg
    except KeyError as exc:
        raise ValueError(f"unsupported reference naming flavor: {exc}") from exc
    c = operator.channel
    result = GenIrrepOperator(c.isospin, c.strangeness, c.irrep, name, index,
                             momentum_squared=c.momentum_squared)
    result.to_sigmond()  # fail on encoding limits before any output is written
    return result


def _construction_signature(operator):
    """Invariants beyond the intentionally abbreviated compatibility name.

    Momentum tuples are rotated together: matching individual shells does not
    establish equivalence of multi-hadron momentum arrangements.
    """
    momenta = [operator.momentum, *(h.momentum for h in operator.hadrons)]
    orbit = min(tuple(tuple(sign[d] * p[perm[d]] for d in range(3)) for p in momenta)
                for perm in permutations(range(3)) for sign in product((-1, 1), repeat=3))
    return (operator.iso_cg, operator.lg_cg, orbit,
            tuple((h.flavor, h.irrep, h.spatial_type, h.spatial_id, h.displacement, h.color)
                  for h in operator.hadrons))


def averaging_plan(index, *, spatial_info=True, irrep_info=True, basis_policy="strict"):
    """Group BL channels by exact sector and cubic momentum orbit, pairing by name.

    Assumes a cubic spatial lattice with the usual full cubic symmetry and a
    common operator-construction convention. No direction phases are fitted.
    """
    return _plan_channels(index.channels, spatial_info=spatial_info, irrep_info=irrep_info,
                          basis_policy=basis_policy)


def _plan_channels(channels, *, spatial_info=True, irrep_info=True, basis_policy="strict"):
    if basis_policy not in ("strict", "intersection"):
        raise ValueError("basis_policy must be strict or intersection")
    groups = {}
    for channel, operators in channels.items():
        if any(not isinstance(op, BasicLapHOperator) for op in operators):
            raise ValueError("automatic averaging requires BL operators; use an explicit map for GI")
        if channel.momentum is None:
            raise ValueError("automatic averaging requires definite momentum inputs")
        orbit = tuple(sorted(abs(p) for p in channel.momentum))
        averaged = replace(channel, momentum=(0, 0, 0) if not any(orbit) else None, row=None)
        mapping = {}
        for op in operators:
            label = averaged_operator(op, spatial_info=spatial_info, irrep_info=irrep_info)
            if label in mapping:
                raise ValueError(f"averaged operator name collision in {channel}: {label}")
            mapping[label] = op
        groups.setdefault((averaged, orbit), []).append((channel, mapping))
    plans = []
    for (channel, orbit), terms in sorted(groups.items(), key=lambda x: str(x[0])):
        union = set().union(*(set(m) for _, m in terms))
        common = set.intersection(*(set(m) for _, m in terms))
        missing = [(str(op), str(c)) for c, m in terms for op in sorted(union - set(m))]
        if missing and basis_policy == "strict":
            raise ValueError(f"averaged operators missing from raw channels: {missing}")
        if not common:
            raise ValueError(f"no common operators for {channel}, orbit {orbit}")
        ops = tuple(sorted(common))
        for op in ops:
            signatures = {_construction_signature(mapping[op]) for _, mapping in terms}
            if len(signatures) != 1:
                raise ValueError(f"matching averaged name hides different operator constructions: {op}; use an explicit map")
        plans.append(AveragingGroup(channel, orbit, ops,
                                   tuple(AveragingTerm(c, tuple(m[op] for op in ops))
                                         for c, m in terms),
                                   tuple(str(op) for op in sorted(union - common))))
    if not plans:
        raise ValueError("no correlator channels to average")
    return tuple(plans)
