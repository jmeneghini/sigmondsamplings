"""The public ``slat`` imports resolve to the same objects as ``sigmondsamplings``."""

import importlib
import subprocess
import sys

import numpy as np
import pytest
from pivot_data import spectrum

import sigmondsamplings
import sigmondsamplings.correlators as ss_correlators
import sigmondsamplings.fitting as ss_fitting
from sigmondsamplings.observables.series import RotationBinding as SSRotationBinding

PAIRS = {
    "slat.correlators": [
        (name, ss_correlators)
        for name in ("Channel", "CorrelatorIndex", "CorrelatorMatrix", "CorrelatorMatrixInfo",
                     "GenIrrepOperator", "Operator", "PivotError", "PivotSettings", "PivotWarning",
                     "SinglePivot", "Transformation", "parse_operator", "solve_gevp")
    ],
    "slat.io": [("SigmondLoader", sigmondsamplings), ("SigmondWriter", sigmondsamplings)],
    "slat.sampling": [("EnsembleInfo", sigmondsamplings), ("SamplingInfo", sigmondsamplings),
                      ("SigmondSampling", sigmondsamplings)],
    "slat.energy": [(name, sigmondsamplings)
                    for name in ("EnergyObsInfo", "SectorInfo", "SingleEnsembleEnergyCollection")],
    "slat.fitting": [
        (name, ss_fitting)
        for name in ("CallableXModel", "FitResult", "MinimizerConfig", "ParamSetSpec", "ParamSpec",
                     "SamplingFit", "WhiteningTransform", "algorithm_settings")
    ],
}


@pytest.mark.parametrize("module", sorted(PAIRS))
def test_names_are_identical(module):
    public = importlib.import_module(module)
    names = [name for name, _ in PAIRS[module]]
    if module == "slat.correlators":
        names.append("RotationBinding")
        assert public.RotationBinding is SSRotationBinding
    assert sorted(public.__all__) == sorted(names)
    assert sorted(dir(public)) == sorted(names)
    for name, source in PAIRS[module]:
        assert getattr(public, name) is getattr(source, name)
    with pytest.raises(AttributeError):
        public.not_a_name  # noqa: B018


def test_import_stays_light():
    code = ("import sys, slat.correlators, slat.io, slat.sampling, slat.fitting, slat.energy; "
            "print(int(any(m.startswith(('sigmondsamplings.correlators.pivot', "
            "'sigmondsamplings.fitting.fit', 'optimagic')) for m in sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "0"


def test_hdf5_readback_has_same_classes(tmp_path):
    from slat.correlators import CorrelatorMatrix, RotationBinding, SinglePivot
    from slat.io import SigmondLoader
    from slat.sampling import SamplingInfo

    matrix, _ = spectrum(complex_values=True, noise=.001)
    pivot = SinglePivot.from_matrix(matrix, norm_time=1, metric_time=1, diagonalize_time=3,
                                    min_inv_condition=1e-8)
    rotated = pivot.rotate(matrix)
    pivot_path, rotated_path = tmp_path / "pivot.hdf5", tmp_path / "rotated.hdf5"
    pivot.write(pivot_path)
    rotated.write(rotated_path, group="rotated")

    restored = SinglePivot.read(pivot_path)
    assert type(restored) is ss_correlators.SinglePivot
    assert restored.identifier == pivot.identifier
    assert type(restored.sampling_info) is SamplingInfo is sigmondsamplings.SamplingInfo

    index = SigmondLoader(str(rotated_path), group="rotated").correlators
    assert type(index) is ss_correlators.CorrelatorIndex
    loaded = index.matrix(rotated.operators)
    assert type(loaded) is CorrelatorMatrix is ss_correlators.CorrelatorMatrix
    np.testing.assert_array_equal(loaded.values.data, rotated.values.data)
    assert loaded.sampling_info == matrix.sampling_info
    assert loaded.bindings == rotated.bindings
    for index, op in enumerate(pivot.rotated_operators):
        binding = loaded.bindings[op.coordinate]
        assert type(binding) is RotationBinding is SSRotationBinding
        assert binding == RotationBinding(pivot.identifier, index)


def test_fit_result_from_public_names(tmp_path):
    import h5py

    from slat.fitting import (
        CallableXModel,
        FitResult,
        MinimizerConfig,
        ParamSetSpec,
        ParamSpec,
        SamplingFit,
    )

    matrix, _ = spectrum(noise=.001)
    series = matrix.correlator(matrix.operators[0], matrix.operators[0]).to_real()
    data = series.ts.window(1, 5)
    model = CallableXModel(lambda t, p: p[0] * np.exp(-p[1] * t), ("A", "E"))
    params = ParamSetSpec(values={"A": ParamSpec(initial=1., lower=0, upper=50),
                                  "E": ParamSpec(initial=.3, lower=.01, upper=3)}).resolve()
    fit = SamplingFit.from_data(data, model, params, minimizer=MinimizerConfig(algorithm="scipy_ls_trf"))
    assert fit.objective.whitening.source == "cholesky"
    result = fit.fit_resampled(backend="serial", num_workers=1, progress=False)
    assert type(result) is FitResult is ss_fitting.FitResult
    result.write_params(tmp_path / "p.hdf5", group="fit")
    with h5py.File(tmp_path / "p.hdf5", "r") as handle:
        assert list(handle["fit"].attrs["ParamOrder"]) == ["A", "E"]


def test_energy_export_roundtrip(tmp_path):
    from slat.energy import EnergyObsInfo, SectorInfo, SingleEnsembleEnergyCollection
    from slat.io import SigmondLoader, SigmondWriter
    from slat.sampling import EnsembleInfo, SamplingInfo, SigmondSampling

    ens = EnsembleInfo("slat_energy_ens", 4, 8, 16)
    sector = SectorInfo(twoI=2, S=0, psq=0, irrep="T1up")
    samplings = [SigmondSampling(np.array([0.5 + i, 0.51 + i, 0.49 + i, 0.5 + i, 0.505 + i]),
                                 EnergyObsInfo(sector_info=sector, energy_type="elab", rot_idx=i,
                                               ensemble_info=ens),
                                 SamplingInfo.jackknife_for(ens)) for i in range(2)]
    path = tmp_path / "spectrum.hdf5"
    SigmondWriter(create_backups=False).write_hdf5(str(path), samplings, group="spectrum")
    loaded = SigmondLoader(str(path), group="spectrum")
    energies = loaded.energy_observables()
    assert isinstance(energies, SingleEnsembleEnergyCollection)
    by_rot = {s.observable_info.rot_idx: s for s in loaded.observables}
    assert sorted(by_rot) == [0, 1]
    for s in samplings:
        assert np.array_equal(np.asarray(by_rot[s.observable_info.rot_idx].data), np.asarray(s.data))
