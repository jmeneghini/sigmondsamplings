"""The public ``slat`` imports resolve to the same objects as ``sigmondsamplings``."""

import importlib
import subprocess
import sys

import numpy as np
import pytest
from pivot_data import spectrum

import sigmondsamplings
import sigmondsamplings.correlators as ss_correlators
from sigmondsamplings.observables.series import RotationBinding as SSRotationBinding

PAIRS = {
    "slat.correlators": [
        (name, ss_correlators)
        for name in ("Channel", "CorrelatorIndex", "CorrelatorMatrix", "CorrelatorMatrixInfo",
                     "GenIrrepOperator", "Operator", "PivotError", "PivotSettings", "PivotWarning",
                     "SinglePivot", "Transformation", "parse_operator", "solve_gevp")
    ],
    "slat.io": [("SigmondLoader", sigmondsamplings)],
    "slat.sampling": [("EnsembleInfo", sigmondsamplings), ("SamplingInfo", sigmondsamplings)],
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
    code = ("import sys, slat.correlators, slat.io, slat.sampling; "
            "print(int(any(m.startswith('sigmondsamplings.correlators.pivot') for m in sys.modules)))")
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
