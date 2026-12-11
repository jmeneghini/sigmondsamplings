"""Metadata planning and execution for a complete source grid of BL bins."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

from ..average_spec import SigmondAverageSourceSpec
from ..bins import SigmondBins
from ..correlators.average import _plan_channels, average_matrices
from ..correlators.index import CorrelatorIndex
from ..correlators.operators import BasicLapHOperator, Channel
from ..identity import derived_ref, digest
from .loader import SigmondLoader


@dataclass
class _Source:
    spec: SigmondAverageSourceSpec
    index: CorrelatorIndex
    operators: dict[Channel, dict[BasicLapHOperator, BasicLapHOperator]]


@dataclass
class _Term:
    source: _Source
    channel: Channel
    operators: tuple[BasicLapHOperator, ...]
    direction: int
    phase_rule: str
    key_form: str

    @property
    def label(self):
        return f"source {self.source.spec.id!r}, channel {self.channel}"

    def matrix(self, times, nt):
        matrix = self.source.index.matrix(self.operators, times=times, hermitian=True,
                                          key_form=self.key_form)
        if self.phase_rule != "antiperiodic":
            return matrix
        origins = self.source.spec.t0
        sink = np.asarray(origins)[None, :] + self.direction * np.asarray(times)[:, None]
        factor = self.direction * np.where((sink < 0) | (sink >= nt), -1, 1)
        values = matrix.values
        refs = np.empty(values.shape, dtype=object)
        parents = values.cell_estimates
        phase_params = [dict(nt=nt, direction=self.direction, factors=digest(row)) for row in factor]
        for t, i, j in np.ndindex(refs.shape):
            refs[t, i, j] = derived_ref("boundary_phase", [parents[t, i, j]], phase_params[t])
        corrected = SigmondBins._from_parts(
            values.data * factor[:, None, None, :], values.observable_info, None,
            values.is_complex, values.dims, values.coords, values.infos, refs,
        )
        return matrix._replace(values=corrected)


def _validate_bins(index, config_ids):
    if not index.is_bins:
        raise ValueError("expected configuration bins")
    ens = index.ensemble_info
    if ens.tweak_info["rebin"] != 1:
        raise ValueError("rebinned inputs are unsupported; expected rebin factor 1")
    nmeas = ens.num_measurements
    try:
        omissions = {int(value) for value in str(ens.tweak_info.get("omissions") or "").split()}
        first = int(ens.tweak_info.get("keepfirst", 0))
        last = int(ens.tweak_info.get("keeplast", nmeas - 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid omission metadata") from exc
    if not (0 <= first < nmeas and 0 <= last < nmeas) or any(
        not 0 <= n < nmeas for n in omissions
    ):
        raise ValueError("omission metadata is outside the ensemble measurements")
    retained = max(last - first + 1, 0) - sum(first <= n <= last for n in omissions)
    if index.sample_length != ens.num_bins or ens.num_bins != retained:
        raise ValueError("stored bins disagree with the ensemble bin count after omissions")
    if len(config_ids) != retained:
        raise ValueError("config_ids length differs from the retained bin count")
    return ens


def _source_operators(index):
    result = {}
    for channel, basis in index.channels.items():
        operators = {}
        for original in basis:
            if not isinstance(original, BasicLapHOperator):
                raise ValueError(f"{channel}: source-list averaging requires BL operators")
            aligned = original.with_backwards(False)
            if aligned in operators:
                raise ValueError(f"{channel}: both propagation directions stored for {aligned}")
            operators[aligned] = original
        result[channel] = operators
    return result


def _check_identities(expected, actual):
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"raw channels differ; missing {sorted(map(str, missing))}, "
                         f"unexpected {sorted(map(str, extra))}")
    for channel, operators in expected.items():
        missing = operators.keys() - actual[channel].keys()
        extra = actual[channel].keys() - operators.keys()
        if missing or extra:
            raise ValueError(f"{channel}: operator identities differ; missing "
                             f"{sorted(map(str, missing))}, unexpected {sorted(map(str, extra))}")


def _load_sources(spec, base_dir, destination):
    sources, records = [], []
    seen = set()
    config_ids = spec.sources[0].config_ids
    source_ids = [source.id for source in spec.sources]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("duplicate source ID in recipe")
    if len(set(config_ids)) != len(config_ids):
        raise ValueError("duplicate configuration ID in recipe")
    prefix = f"{spec.replica}:"
    if any(not id_.startswith(prefix) or not id_[len(prefix):].strip() for id_ in config_ids):
        raise ValueError(f"config_ids must be qualified with replica prefix {prefix!r}")
    for entry in spec.sources:
        path = (base_dir / entry.file).resolve()
        try:
            if entry.config_ids != config_ids:
                raise ValueError("configuration ID order differs from the first source")
            if destination == path or (destination is not None and destination.exists()
                                       and path.samefile(destination)):
                raise ValueError("output would overwrite a recipe input")
            loader = SigmondLoader(str(path), group=entry.group, lazy=True)
            # Check physical identity as well as name so HDF5 aliases and
            # hard-linked files cannot duplicate a measurement.
            with h5py.File(path, "r") as handle:
                group = handle[loader.group]
                group_file = Path(group.file.filename)
                if destination is not None and destination.exists() and group_file.samefile(destination):
                    raise ValueError("output would overwrite a recipe input")
                stat = group_file.stat()
                identity = stat.st_dev, stat.st_ino, h5py.h5o.get_info(group.id).addr
            if identity in seen:
                raise ValueError(f"repeated input file/group {path}[{loader.group}]")
            seen.add(identity)
            index = loader.correlators
            ens = _validate_bins(index, config_ids)
            if sources and vars(ens) != vars(sources[0].index.ensemble_info):
                raise ValueError("ensemble or binning context differs from the first source")
            if spec.nt is not None and ens.temporal_extent not in (None, spec.nt):
                raise ValueError(f"nt={spec.nt} differs from ensemble Nt={ens.temporal_extent}")
            operators = _source_operators(index)
            if sources:
                _check_identities(sources[0].operators, operators)
        except (OSError, ValueError, KeyError, NotImplementedError) as exc:
            raise ValueError(f"source {entry.id!r}: {exc}") from exc
        sources.append(_Source(entry, index, operators))
        records.append(dict(id=entry.id, file=str(path), group=loader.group,
                            config_ids=entry.config_ids, key_form=entry.key_form, t0=entry.t0))
    return sources, records


def _needs_phase(operator):
    kinds = tuple(hadron.kind for hadron in operator.hadrons)
    return kinds in (("baryon",), ("meson", "baryon"))


def _plan_group(group, sources, spec, tmin, tmax):
    terms, coverages = [], []
    for source in sources:
        for term in group.terms:
            channel = term.channel
            label = f"source {source.spec.id!r}, channel {channel}"
            operators = tuple(source.operators[channel][op] for op in term.operators)
            directions = {-1 if op.backwards else 1 for op in operators}
            if len(directions) != 1:
                raise ValueError(f"{label}: mixed propagation directions in matrix")
            phase_rule = "as_stored"
            if spec.phase == "raw":
                phase_checks = {_needs_phase(op) for op in operators}
                if len(phase_checks) != 1:
                    raise ValueError(f"{label}: mixed boundary phase rules in matrix")
                if phase_checks.pop():
                    phase_rule = "antiperiodic"
                    origins = source.spec.t0
                    if spec.nt is None or origins is None:
                        raise ValueError(f"{label}: antiperiodic phase requires nt and t0")
                    if len(origins) != len(source.spec.config_ids) or any(
                        not 0 <= origin < spec.nt for origin in origins
                    ):
                        raise ValueError(f"{label}: t0 must have one origin in [0, nt) per configuration")
            try:
                coverage = source.index.coverage(operators, hermitian=True,
                                                 key_form=source.spec.key_form)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
            terms.append(_Term(source, channel, operators, directions.pop(), phase_rule,
                               coverage.attrs["key_form"]))
            coverages.append(coverage.sel(time=slice(tmin, tmax)))

    times = sorted({int(t) for coverage in coverages for t in coverage.time.values})
    if not times:
        raise ValueError(f"{group.group_name}: selected separation range is empty")
    for term, coverage in zip(terms, coverages):
        missing = sorted(set(times) - set(coverage.time.values))
        if missing:
            raise ValueError(f"{term.label}: missing separations {missing}")
        for t, measured in zip(times, coverage.values):
            if not measured.all():
                i, j = np.argwhere(~measured)[0]
                raise ValueError(f"{term.label}: missing cell ({term.operators[i]}, "
                                 f"{term.operators[j]}) at separation {t}")
        if term.phase_rule == "antiperiodic" and not all(0 <= t < spec.nt for t in times):
            raise ValueError(f"{term.label}: separations must be in [0, nt) for antiperiodic phase")
    return times, terms


def average_sources(spec, base_dir, destination, report, *, dry_run):
    sources, source_records = _load_sources(spec, base_dir, destination)
    first = sources[0]
    try:
        groups = _plan_channels({channel: tuple(operators)
                                 for channel, operators in first.operators.items()})
    except ValueError as exc:
        raise ValueError(f"source {first.spec.id!r}: {exc}") from exc
    report.update(kind="sigmond", recipe=spec.model_dump(), sources=source_records,
                  plans=[], results=[])
    normalise = report["normalise"]
    planned = []
    for group in groups:
        times, terms = _plan_group(group, sources, spec, report["tmin"], report["tmax"])
        record = group.to_record()
        record.update(separations=times, term_count=len(terms),
                      divisor=len(terms) if normalise == "mean" else 1,
                      source_terms=[dict(source=term.source.spec.id, channel=str(term.channel),
                                         direction=term.direction, phase_rule=term.phase_rule,
                                         key_form=term.key_form) for term in terms])
        report["plans"].append(record)
        planned.append((group, times, terms))
    results = []
    for group, times, terms in planned:
        if dry_run:
            report["results"].append(dict(group=group.group_name, planned=True))
            continue
        result = average_matrices(
            [term.matrix(times, spec.nt) for term in terms],
            normalise=normalise, result_operators=group.result_operators,
            sample_ids=[term.source.spec.config_ids for term in terms],
            term_ids=[term.label for term in terms], diagonal_imag=report["diagonal_imag"],
        )
        report["results"].append(dict(group=group.group_name, **asdict(result.report)))
        results.append((group.group_name, result.matrix))
    return results
