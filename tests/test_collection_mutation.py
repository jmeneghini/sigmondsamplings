"""Collection attribute-writing API: replace (copies) vs update (in place)."""

from __future__ import annotations

import pytest

from sigmondsamplings.energy_levels import EnergyObsInfo
from sigmondsamplings.identity import SnapshotEditError


def test_replace_leaves_the_original_untouched(observables):
    new = observables.obs.replace(name="renamed")
    assert set(new.obs.name) == {"renamed"}
    assert "PSQ0_N" in set(observables.obs.name)


def test_update_writes_through_to_the_original(observables):
    observables.obs.update(latex_str="E")
    assert set(observables.obs.latex_str) == {"E"}


def test_an_update_that_changes_keys_raises_and_changes_nothing(observables):
    before = [(s.key, s.estimate) for s in observables]
    with pytest.raises(SnapshotEditError, match="obs.update"):
        observables.obs.update(name="renamed")
    with pytest.raises(SnapshotEditError, match="obs.update"):
        observables.filter(name="junk_obs").obs.update(index=7)
    assert [(s.key, s.estimate) for s in observables] == before


def test_update_on_a_filtered_scope_reaches_the_parent(observables):
    observables.filter(name="junk_obs").obs.update(latex_str="J")
    assert next(s.observable_info.latex_str for s in observables if s.observable_info.name == "junk_obs") == "J"


def test_update_accepts_the_same_value_forms_as_replace(observables):
    observables.obs.update(latex_str=lambda obs: f"x_{obs.name}")
    assert all(label.startswith("x_") for label in observables.obs.latex_str)

    labels = [f"L{i}" for i in range(len(observables))]
    observables.obs.update(latex_str=labels)
    assert list(observables.obs.latex_str) == labels


def test_update_rejects_a_mismatched_list_length(observables):
    with pytest.raises(ValueError, match="must match collection length"):
        observables.obs.update(index=[1, 2])


def test_update_rejects_an_empty_call(observables):
    with pytest.raises(ValueError, match="at least one attribute"):
        observables.obs.update()


def test_update_invalidates_the_shared_attr_cache(observables):
    # Only presentation fields can be updated in place now; the cache must still
    # be invalidated, so a cached value is recomputed after any update.
    assert observables.shared_attr("index") == 0
    version = observables._mutation_version[0]
    observables.obs.update(latex_str="A")
    assert observables._mutation_version[0] > version


# ---------------------------------------------------------------------------
# update_name
# ---------------------------------------------------------------------------


def _energy_info(**kwargs) -> EnergyObsInfo:
    defaults = dict(name="orig", index=0, irrep="A1g", psq=0, energy_type="elab", level_index=0)
    return EnergyObsInfo(**{**defaults, **kwargs})


def test_update_name_builds_the_canonical_name():
    info = _energy_info()
    with pytest.raises(SnapshotEditError, match="canonical_name"):
        info.update_name()  # a rename from user code is an in-place identity edit
    assert info.name == "orig"
    assert info.replace(name=info.canonical_name).name == "PSQ0_A1g_elab_0"
    canonical = info.replace(name="PSQ0_A1g_elab_0")
    assert canonical.update_name() is True  # nothing to rename


def test_replace_keeps_a_canonical_name_canonical():
    level = _energy_info(name="PSQ0_A1g_elab_0")
    assert level.replace(energy_type="ecm").name == "PSQ0_A1g_ecm_0"
    assert _energy_info().replace(energy_type="ecm").name == "orig"
    assert level.replace(energy_type="ecm", name="mine").name == "mine"


def test_update_name_raises_on_incomplete_attrs_by_default():
    info = _energy_info(irrep=None)
    with pytest.raises(ValueError, match="Cannot generate canonical name"):
        info.update_name()


def test_update_name_non_strict_keeps_the_existing_name():
    info = _energy_info(irrep=None)
    assert info.update_name(strict=False) is False
    assert info.name == "orig"


# ---------------------------------------------------------------------------
# Scoped, validated edits (observable key design step 4, part 3)
# ---------------------------------------------------------------------------


def _levels():
    import numpy as np

    from sigmondsamplings.energy_level_collection import SingleEnsembleEnergyCollection
    from sigmondsamplings.info import EnsembleInfo, SamplingInfo
    from sigmondsamplings.sampling import SigmondSampling

    ens, samp = EnsembleInfo("scoped", 8), SamplingInfo("bootstrap", 2, seed=3)
    rows = [SigmondSampling(np.array([1.0 + i, 1.1 + i, 0.9 + i]),
                            EnergyObsInfo(irrep="A1g" if i < 2 else "T1u", psq=0, energy_type="elab",
                                          level_index=i, ensemble_info=ens), samp)
            for i in range(4)]
    return SingleEnsembleEnergyCollection(rows)


def _state(collection):
    return [(s.observable_info.name, s.key, s.estimate) for s in collection]


@pytest.mark.parametrize("method", ["replace", "update"])
def test_a_rejected_value_leaves_every_row_unchanged(method):
    levels = _levels()
    before = _state(levels)
    with pytest.raises(ValueError, match="energy_type"):
        getattr(levels.obs, method)(energy_type=["ecm", "ecm", "bogus", "ecm"])
    assert _state(levels) == before


def test_callables_see_the_original_rows_whatever_the_argument_order():
    levels = _levels()
    new = levels.obs.replace(level_index=9, name=lambda info: f"lvl_{info.level_index}")
    assert list(new.obs.name) == [f"lvl_{i}" for i in range(4)]
    assert set(new.obs.level_index) == {9}


def test_presentation_edits_keep_keys_and_estimates():
    levels = _levels()
    before = [(s.key, s.estimate) for s in levels]
    pretty = levels.obs.replace(latex_str=r"E")
    assert [(s.key, s.estimate) for s in pretty] == before
    levels.obs.update(latex_str=r"E")
    assert [(s.key, s.estimate) for s in levels] == before


@pytest.mark.parametrize("method", ["replace", "rebind"])
def test_identity_edits_give_new_keys_and_reinterpret_refs(method):
    levels = _levels()
    old = [(s.key, s.estimate) for s in levels]
    if method == "replace":
        edited = levels.obs.replace(energy_type="ecm")
    else:
        with pytest.raises(SnapshotEditError, match="4 observable"):
            levels.obs.update(energy_type="ecm")
        edited = levels.rebind(levels, levels.obs.replace(energy_type="ecm"))
    for row, (key, estimate) in zip(edited, old):
        assert row.key != key and row.key.frame == "cm"
        assert row.estimate != estimate and row.estimate.inputs == (estimate,)


def test_rebind_puts_a_scopes_replacement_into_a_new_parent():
    levels = _levels()
    before = _state(levels)
    scope = levels.filter(irrep="T1u")
    rebound = levels.rebind(scope, scope.obs.replace(energy_type="ecm"))
    assert _state(levels) == before
    assert list(rebound.obs.energy_type) == ["elab", "elab", "ecm", "ecm"]
    assert list(rebound)[:2] == list(levels)[:2] and type(rebound) is type(levels)
    with pytest.raises(ValueError, match="not a row"):
        levels.rebind(_levels().filter(irrep="T1u"), scope)
    with pytest.raises(ValueError, match="rows for a scope"):
        levels.rebind(scope, list(scope)[:1])


def test_rebind_pairs_repeated_occurrences_in_order():
    levels = _levels()
    row = list(levels)[0]
    doubled = levels.__class__([row, row])
    a, b = (row.with_display(latex=f"v{i}") for i in range(2))
    rebound = doubled.rebind(doubled, [a, b])
    assert list(rebound) == [a, b] and [s.observable_info.latex_str for s in rebound] == ["v0", "v1"]


def test_lookup_is_unique_and_reports_competing_estimates():
    import numpy as np

    levels = _levels()
    first = list(levels)[0]
    assert levels.lookup(first.key) is first and levels.lookup(first.observable_info) is first
    other = first.with_data(np.array([5.0, 5.1, 4.9]))
    both = levels + levels.__class__([other])
    with pytest.raises(ValueError, match="competing estimates"):
        both.lookup(first.key)
    assert both.lookup(first.key, estimate=other.estimate) is other
    assert levels.find(lambda s: s.key == first.key) is first
    with pytest.raises(KeyError):
        levels.lookup(first.key, estimate=other.estimate)


def test_sampling_info_replace_leaves_the_shared_original_intact():
    levels = _levels()
    new = levels.samp.replace(seed=99)
    assert set(new.samp.seed) == {99} and set(levels.samp.seed) == {3}
