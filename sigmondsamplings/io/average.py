"""Plan, execute and atomically publish correlator averages."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import h5py

from ..average_spec import SigmondSourceAverageSpec, read_average_spec
from ..correlators.average import average_matrices, averaging_plan
from ..correlators.keys import CorrelatorMatrixInfo
from ..correlators.operators import parse_operator
from ..data import _kind_cls
from ..identity import derived_ref
from ..info import SamplingInfo
from .average_sources import average_sources
from .loader import SigmondLoader


def _matrix(index, operators, *, time_policy, tmin, tmax, key_form):
    coverage = index.coverage(operators, hermitian=True, key_form=key_form)
    times = [int(t) for t in coverage.coords["time"].values
             if (tmin is None or t >= tmin) and (tmax is None or t <= tmax)]
    if not times:
        raise ValueError("selected time range is empty")
    if time_policy == "strict":
        return index.matrix(operators, times=times, hermitian=True, key_form=key_form)
    if time_policy != "intersection":
        raise ValueError("time_policy must be strict or intersection")
    complete = [t for t in times if coverage.sel(time=t).values.all()]
    matrix = index.matrix(operators, times=complete, hermitian=True, key_form=key_form)
    return matrix._replace(omitted_times=tuple(t for t in times if t not in complete))


def average_file(
    file=None, output=None, *, normalise, recipe=None, channel=None,
    in_group=None, spatial_info=True, irrep_info=True, basis_policy="strict",
    time_policy="strict", diagonal_imag="zero", key_form=None,
    tmin=None, tmax=None, overwrite=False, dry_run=False, sampling=None,
):
    """Average a Sigmond file or recipe, returning its report.

    A JSON manifest is embedded as a dataset in each output data group;
    native Sigmond keys and scaffolding remain standard. Publication uses one
    sibling temporary file and an atomic rename, after every group succeeds.
    Existing files are never modified by dry-run or by a failed conversion.
    """
    if normalise not in ("sum", "mean"):
        raise ValueError("normalise must be sum or mean")
    if diagonal_imag not in ("zero", "preserve"):
        raise ValueError("diagonal_imag must be zero or preserve")
    if time_policy not in ("strict", "intersection") or basis_policy not in ("strict", "intersection"):
        raise ValueError("time_policy and basis_policy must be strict or intersection")
    if (tmin is not None and tmin < 0) or (tmax is not None and tmax < 0):
        raise ValueError("time bounds must be nonnegative")
    if tmin is not None and tmax is not None and tmin > tmax:
        raise ValueError("tmin must not exceed tmax")
    if (file is None) == (recipe is None):
        raise ValueError("provide exactly one input FILE or --recipe")
    if not dry_run and output is None:
        raise ValueError("output is required unless dry_run=True")
    destination = None if output is None else Path(output).resolve()
    if destination is not None:
        if destination.suffix.lower() not in (".h5", ".hdf5"):
            raise ValueError("output must have .h5 or .hdf5 suffix")
        inputs = [p for p in (file, recipe) if p is not None]
        if any(destination == Path(p).resolve() for p in inputs):
            raise ValueError("output must differ from the input/recipe")
        if destination.exists() and not overwrite and not dry_run:
            raise FileExistsError(f"output already exists: {destination}; use --overwrite")
    results = []
    report = dict(version=1, normalise=normalise, diagonal_imag=diagonal_imag,
                  time_policy=time_policy, basis_policy=basis_policy,
                  spatial_info=spatial_info, irrep_info=irrep_info, tmin=tmin, tmax=tmax,
                  sampling=sampling)
    spec = None
    if recipe is not None:
        if any((channel is not None, in_group is not None, key_form is not None,
                not spatial_info, not irrep_info, basis_policy != "strict",
                time_policy != "strict")):
            raise ValueError("put input selection/grouping in the recipe when using --recipe")
        spec = read_average_spec(recipe)
        base_dir = Path(recipe).resolve().parent
    if isinstance(spec, SigmondSourceAverageSpec):
        results = average_sources(spec, base_dir, destination, report, dry_run=dry_run)
    elif spec is not None:
        info = CorrelatorMatrixInfo(spec.result_operators)
        names = list(spec.result_operators)
        if len(set(names)) != len(names):
            raise ValueError("duplicate result operator labels")
        matrices, coefficients, planned = [], [], []
        ids = [term.sample_ids for term in spec.terms]
        if any(row != ids[0] for row in ids) or len(set(ids[0])) != len(ids[0]):
            raise ValueError("sample order/draw identities differ")
        for number, term in enumerate(spec.terms):
            path = (base_dir / term.file).resolve()
            if destination == path:
                raise ValueError("output would overwrite a recipe input")
            mapping = {parse_operator(a): parse_operator(b) for a, b in term.operators.items()}
            if set(mapping) != set(info.operators) or len(mapping) != len(term.operators):
                raise ValueError(f"term {number}: mapping must cover each result operator exactly once")
            unknown = set(term.coefficients) - set(names)
            if unknown:
                raise ValueError(f"term {number}: coefficients name unknown operators: {sorted(unknown)}")
            index = SigmondLoader(str(path), group=term.group, lazy=True).correlators
            if index.sample_length != len(term.sample_ids):
                raise ValueError(f"term {number}: sample_ids length differs from stored samples")
            ops = tuple(mapping[op] for op in info.operators)
            cov = index.coverage(ops, hermitian=True, key_form=term.key_form)
            times = [int(t) for t in cov.coords["time"].values
                     if (tmin is None or t >= tmin) and (tmax is None or t <= tmax)]
            planned.append(dict(file=str(path), group=term.group, key_form=term.key_form, mapping=term.operators,
                                sample_ids=term.sample_ids, times=times,
                                coefficients=term.coefficients))
            coefficients.append([complex(*value) if isinstance(value, tuple) else value
                                 for name in names for value in [term.coefficients.get(name, 1.)]])
            if not dry_run:
                matrices.append(_matrix(index, ops, time_policy="strict", tmin=tmin,
                                        tmax=tmax, key_form=term.key_form))
        report.update(kind="sigmond", recipe=spec.model_dump(), terms=planned)
        if not dry_run:
            result = average_matrices(matrices, coefficients, normalise=normalise,
                                      result_operators=info.operators, sample_ids=ids,
                                      diagonal_imag=diagonal_imag)
            report["result"] = asdict(result.report)
            results.append(("averaged", result.matrix))
    else:
        index = SigmondLoader(str(file), group=in_group, lazy=True).correlators
        plans = averaging_plan(index, spatial_info=spatial_info, irrep_info=irrep_info,
                               basis_policy=basis_policy)
        if channel is not None:
            if str(channel).isdigit():
                number = int(channel)
                if number >= len(plans):
                    raise ValueError(f"channel #{number} out of range (plan has {len(plans)} channels)")
                matches = [plans[number]]
            else:
                matches = [p for p in plans if str(channel) in str(p.channel)]
            if len(matches) != 1:
                raise ValueError(f"channel selector must identify exactly one averaged channel, got {len(matches)}")
            plans = tuple(matches)
        report.update(kind="sigmond", input=str(Path(file).resolve()), in_group=in_group,
                      convention="common Sigmond BL construction; full cubic spatial symmetry",
                      plans=[p.to_record() for p in plans], results=[])
        for plan in plans:
            # Coverage is metadata-only, and is checked even in dry-run.
            coverage = []
            for term in plan.terms:
                cov = index.coverage(term.operators, hermitian=True, key_form=key_form)
                times = [int(t) for t in cov.coords["time"].values
                         if (tmin is None or t >= tmin) and (tmax is None or t <= tmax)]
                coverage.append(dict(channel=str(term.channel), times=times,
                                     incomplete_times=[t for t in times if not cov.sel(time=t).values.all()]))
            report["plans"][len(report["results"])]["coverage"] = coverage
            if dry_run:
                report["results"].append(dict(group=plan.group_name, planned=True))
                continue
            matrices = [_matrix(index, term.operators, time_policy=time_policy,
                                tmin=tmin, tmax=tmax, key_form=key_form) for term in plan.terms]
            # All terms come from ONE index's common sample axis. No assertion
            # about independently generated resampling files is made here.
            ids = tuple(str(i) for i in range(index.sample_length))
            result = average_matrices(
                matrices, normalise=normalise, result_operators=plan.result_operators,
                sample_ids=[ids] * len(matrices), term_ids=[str(t.channel) for t in plan.terms],
                time_policy=time_policy, diagonal_imag=diagonal_imag)
            report["results"].append(dict(group=plan.group_name, **asdict(result.report)))
            results.append((plan.group_name, result.matrix))
    if dry_run:
        return report
    if sampling is not None:
        results = [(group, _resample(matrix, sampling)) for group, matrix in results]
    write_averaged_matrices(results, destination, manifest=report, overwrite=overwrite,
                            upper_triangle_only=diagonal_imag == "zero")
    return report


def write_averaged_matrices(matrices, output, *, manifest, overwrite=False, upper_triangle_only=False):
    """Atomically publish named matrices and a JSON manifest as standard Sigmond HDF5.

    Raw-data adapters can use this public boundary without adding producer file
    formats to the library. No output is replaced until every group succeeds.
    """
    results = tuple(matrices)
    if not results or len({name for name, _ in results}) != len(results):
        raise ValueError("provide nonempty matrices with unique output group names")
    destination = Path(output).resolve()
    if destination.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("output must have .h5 or .hdf5 suffix")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {destination}; use --overwrite")
    serialized = json.dumps(manifest, sort_keys=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".partial",
                                     dir=destination.parent)
    os.close(fd)
    try:
        for i, (group, matrix) in enumerate(results):
            matrix.write(temporary, group=group, mode="w" if i == 0 else "a", overwrite=True,
                         upper_triangle_only=upper_triangle_only)
            with h5py.File(temporary, "r+") as handle:
                handle[group].create_dataset("AveragingManifest", data=serialized,
                                             dtype=h5py.string_dtype("utf-8"))
                handle[group].attrs["ss_averaging_manifest"] = "AveragingManifest"
        # Hard-link publication provides no-clobber semantics even if another
        # writer creates the destination after the initial check.
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
            os.unlink(temporary)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination


def _resample(matrix, sampling):
    """One joint draw plan over all cells; retain the average's provenance."""
    if not matrix.is_bins:
        raise ValueError("--sampling applies only to bins inputs")
    if sampling == "jackknife":
        info = SamplingInfo.jackknife_for(matrix.values.ensemble_info)
    else:
        parts = sampling.split(":")
        if parts[0] != "bootstrap" or len(parts) not in (2, 3):
            raise ValueError("sampling must be jackknife or bootstrap:N[:SEED]")
        try:
            params = list(map(int, parts[1:]))
        except ValueError as exc:
            raise ValueError("sampling must be jackknife or bootstrap:N[:SEED]") from exc
        if params[0] < 1:
            raise ValueError("bootstrap sample count must be positive")
        info = SamplingInfo("bootstrap", *params)
    values = matrix.values.resample(info)
    parents = matrix.values.cell_estimates
    import numpy as np
    refs = np.empty(matrix.values.shape, dtype=object)
    for idx in np.ndindex(refs.shape):
        refs[idx] = derived_ref("resample_average", [parents[idx]], params=dict(sampling=sampling))
    values = _kind_cls(info)._from_parts(values.data, values.observable_info, info,
                                         values.is_complex, values.dims, values.coords, values.infos, refs)
    return matrix._replace(values=values)
