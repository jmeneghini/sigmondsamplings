"""Both correlator key families keep their original import and pickle paths."""

import pickle
from importlib import import_module

import pytest

from sigmondsamplings.correlators import native_keys, observable_keys


def test_native_descriptors_keep_the_legacy_module():
    legacy_path = "sigmondsamplings.correlators.keys"

    assert import_module(legacy_path) is native_keys
    for name in ("CorrelatorAtTimeInfo", "CorrelatorInfo", "CorrelatorMatrixInfo", "VEVInfo"):
        legacy_global = f"c{legacy_path}\n{name}\n.".encode("ascii")
        assert pickle.loads(legacy_global) is getattr(native_keys, name)


@pytest.mark.parametrize("legacy_path", ["sigmondsamplings.keys", "sigmondsamplings.observables.keys"])
def test_scientific_keys_keep_legacy_exports(legacy_path):
    legacy = import_module(legacy_path)
    for name in (
        "OperatorKey", "CorrelatorSeriesKey", "CorrelatorKey", "VEVKey", "OverlapKey",
        "correlator_series_key", "unqualified",
    ):
        expected = getattr(observable_keys, name)
        assert getattr(legacy, name) is expected
        assert name in legacy.__all__
        legacy_global = f"c{legacy_path}\n{name}\n.".encode("ascii")
        assert pickle.loads(legacy_global) is expected
