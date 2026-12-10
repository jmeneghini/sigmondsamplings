"""Fit refs and fit-parameter keys (observable key design, step 4 part 4)."""
import numpy as np
import pytest

from sigmondsamplings.identity import EnsembleKey, NamedKey
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.observable_collection import ObservableCollection
from sigmondsamplings.sampling import SigmondSampling
from sigmondsamplings.stats import SamplingStats

pytest.importorskip("optimagic")

from sigmondsamplings.fitting import (  # noqa: E402
    CallableModel,
    CallableXModel,
    MinimizerConfig,
    ParamSetSpec,
    ParamSpec,
    SamplingFit,
)
from sigmondsamplings.fitting.fit import model_identity  # noqa: E402

LS = MinimizerConfig(algorithm="scipy_ls_trf")
TIMES = list(range(2, 8))
ENS = EnsembleInfo("fit_keys_a", 20, spatial_extent=8, temporal_extent=16)
OTHER = EnsembleInfo("fit_keys_b", 20, spatial_extent=8, temporal_extent=16)


def _exp(t, theta):
    return theta[0] * np.exp(-theta[1] * t)


def _exp_plus(t, theta):
    return theta[0] * np.exp(-theta[1] * t) + 0.0


def _series(seed=0, ensemble=ENS):
    rng = np.random.default_rng(seed)
    mean = 1.25 * np.exp(-0.31 * np.asarray(TIMES, dtype=float))
    buffer = np.empty((len(TIMES), 21))
    buffer[:, 0] = mean
    buffer[:, 1:] = rng.normal(mean[:, None], 0.02 * mean[:, None] + 1e-4, (len(TIMES), 20))
    return SigmondSampling.from_data(buffer, "corr", SamplingInfo.bootstrap(20), dim_names=["time"],
                                     coords={"time": TIMES}, ensemble_info=ensemble)


def _params():
    return ParamSetSpec(values={"A": ParamSpec(initial=1.0), "E": ParamSpec(initial=0.5)}).resolve()


def _fit(model=_exp, series=None, **kw):
    model = model if isinstance(model, CallableXModel) else CallableXModel(model, ("A", "E"))
    return SamplingFit.from_data(_series() if series is None else series, model, _params(),
                                 minimizer=LS, **kw)


def test_parameters_have_named_keys_on_the_fits_ensemble_and_derived_refs():
    result = _fit().fit_resampled(progress=False)
    energy = result.param("E")
    assert isinstance(energy.key, NamedKey)
    assert (energy.key.ensemble, energy.key.token, energy.key.index) == (EnsembleKey.of(ENS), "E", 0)
    ref = energy.estimate
    assert ref.producer == "derived" and len(ref.inputs) == 1 and ref.inputs[0].producer == "derived"
    assert ref.inputs[0].inputs == tuple(s.estimate for s in _series().to_collection())
    outputs = [result.param("A").estimate, ref, result.chi_squared.estimate,
               *(s.estimate for s in result.theory)]
    assert len(set(outputs)) == len(outputs)


def test_a_rerun_reproduces_the_refs_and_new_inputs_or_settings_change_them():
    first = _fit().fit_resampled(progress=False).param("E").estimate
    assert _fit().fit_resampled(progress=False).param("E").estimate == first
    assert _fit(series=_series(seed=1)).fit_resampled(progress=False).param("E").estimate != first
    other = SamplingFit.from_data(_series(), CallableXModel(_exp, ("A", "E")), _params(),
                                  minimizer=MinimizerConfig(algorithm="scipy_lbfgsb"))
    assert other.fit_resampled(progress=False).param("E").estimate != first


def test_a_changed_model_source_changes_the_ref(monkeypatch):
    import inspect

    first = model_identity(CallableXModel(_exp, ("A", "E")))
    original = inspect.getsource
    monkeypatch.setattr(inspect, "getsource",
                        lambda obj: original(obj) + "# edited\n" if obj is _exp else original(obj))
    edited = model_identity(CallableXModel(_exp, ("A", "E")))
    assert first["name"] == edited["name"] and first["source"] != edited["source"]


@pytest.mark.parametrize("model", [lambda t, theta: theta[0] * np.exp(-theta[1] * t),
                                   (lambda scale: lambda t, theta: scale * _exp(t, theta))(1.0)])
def test_models_without_source_identity_use_a_run_id(model):
    assert model_identity(CallableXModel(model, ("A", "E"))) is None
    fit = _fit(model)
    a = fit.fit_resampled(progress=False).param("E").estimate
    assert fit.fit_resampled(progress=False).param("E").estimate == a
    assert _fit(model).fit_resampled(progress=False).param("E").estimate != a


def test_unseeded_synthetic_draws_get_a_new_ref_each_run():
    fit = _fit()
    seeded = fit.fit_full_sample(rng=3).param("E").estimate
    assert fit.fit_full_sample(rng=3).param("E").estimate == seeded
    assert fit.fit_full_sample(rng=4).param("E").estimate != seeded
    assert fit.fit_full_sample().param("E").estimate != fit.fit_full_sample().param("E").estimate
    assert fit.fit_resampled(progress=False).param("E").estimate != seeded


def test_two_fits_of_one_target_on_one_ensemble_survive_in_one_collection():
    a = _fit(_exp).fit_resampled(progress=False).param("E")
    b = _fit(_exp_plus).fit_resampled(progress=False).param("E")
    assert a.key == b.key and a.estimate != b.estimate
    both = ObservableCollection([a, b])
    assert len(both) == 2 and a in both and b in both
    with pytest.raises(ValueError, match="competing estimates"):
        both.to_dict()
    assert both.lookup(a.key, estimate=b.estimate) is b


def test_a_multi_ensemble_fits_outputs_carry_the_joint_key(tmp_path):
    rows = list(_series(ensemble=ENS).to_collection()) + list(_series(1, OTHER).to_collection())
    times = np.array(TIMES * 2, dtype=float)
    model = CallableModel(lambda theta: _exp(times, theta), ("A", "E"))
    fit = SamplingFit.from_model(SamplingStats(rows), model, _params(), minimizer=LS)
    result = fit.fit_resampled(progress=False)
    joint = EnsembleKey.joint("fit_keys_a", "fit_keys_b")
    assert fit.output_ensemble == joint
    assert result.param("E").key.ensemble == joint and result.chi_squared.key.ensemble == joint
    path = tmp_path / "joint.hdf5"
    SigmondWriter(create_backups=False).write_hdf5(str(path), list(result.params), group="g")
    for lazy in (False, True):
        loaded = SigmondLoader(str(path), lazy=lazy).observables
        assert {s.key for s in loaded} == {s.key for s in result.params}


def test_a_joint_key_applies_only_while_the_description_is_the_placeholder():
    info = ObservableInfo("abc")
    info._join_ensembles(EnsembleKey.joint("x", "y"))
    assert info.key.ensemble == EnsembleKey.joint("x", "y")
    info.ensemble_info = ENS
    assert info.key.ensemble == EnsembleKey.of(ENS)
    single = ObservableInfo("abc")
    single._join_ensembles(EnsembleKey.of("x"))
    assert single.key.ensemble == EnsembleKey.of("indep")
