"""Legacy observable imports and pickle globals resolve to the moved classes."""

import pickle
from importlib import import_module

import pytest


@pytest.mark.parametrize(
    ("old_module", "new_module", "name"),
    [
        ("info", "context", "EnsembleInfo"),
        ("info", "context", "KnownEnsembles"),
        ("info", "context", "SamplingInfo"),
        ("info", "context", "SectorInfo"),
        ("info", "info", "ObservableInfo"),
        ("info", "info", "register_obs_kind"),
        ("identity", "identity", "EnsembleKey"),
        ("identity", "identity", "EstimateRef"),
        ("identity", "identity", "ObservableKey"),
        ("keys", "keys", "PointKey"),
        ("keys", "keys", "EnergyKey"),
        ("metadata", "series", "PointObsInfo"),
        ("metadata", "series", "SeriesInfo"),
        ("metadata", "series", "_PointRole"),
    ],
)
def test_observable_imports_and_legacy_pickle_globals(old_module, new_module, name):
    old_path = f"sigmondsamplings.{old_module}"
    canonical = import_module(f"sigmondsamplings.observables.{new_module}")
    expected = getattr(canonical, name)

    assert getattr(import_module(old_path), name) is expected
    # A protocol-0 GLOBAL opcode names the old module even after its objects move.
    assert pickle.loads(f"c{old_path}\n{name}\n.".encode("ascii")) is expected


def test_legacy_info_reexports_the_same_sample_context_and_key_types():
    from sigmondsamplings import EnsembleInfo, ObservableInfo
    from sigmondsamplings.info import INDEP_ENSEMBLE, NamedKey
    from sigmondsamplings.observables.context import INDEP_ENSEMBLE as context_default
    from sigmondsamplings.observables.identity import NamedKey as IdentityNamedKey

    assert INDEP_ENSEMBLE is context_default
    assert type(context_default) is EnsembleInfo
    assert type(ObservableInfo("demo").key) is NamedKey is IdentityNamedKey
