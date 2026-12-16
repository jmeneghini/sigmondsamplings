"""Tests for the optimagic-native fit driver (SamplingFit / FitResult / scan)."""

import numpy as np
import pytest

from sigmondsamplings.info import ObservableInfo, SamplingInfo
from sigmondsamplings.sampling import SigmondSampling
from sigmondsamplings.stats import SamplingStats

om = pytest.importorskip("optimagic")

from sigmondsamplings.fitting import (  # noqa: E402
    CallableModel,
    CallableObjective,
    CentralFit,
    FitResult,
    LeastSquaresObjective,
    MinimizerConfig,
    ParamSetSpec,
    ParamSpec,
    ResampleBatch,
    SamplingFit,
    evaluate_chi2_function_scan,
    evaluate_chi2_scan,
)

A_TRUE, E_TRUE = 1.25, 0.31
T = np.arange(1, 9, dtype=float)


def _make_stats(method="bootstrap", n_resamp=400, seed=0, noise=0.02):
    """Synthetic exponential-decay SamplingStats with Gaussian resamples."""
    rng = np.random.default_rng(seed)
    info = SamplingInfo(method, n_resamp, seed=1)
    factor = (n_resamp - 1) / np.sqrt(n_resamp) if method == "jackknife" else 1.0
    samps = []
    for i, ti in enumerate(T):
        mean = A_TRUE * np.exp(-E_TRUE * ti)
        err = noise * mean + 1e-3
        data = np.empty(n_resamp + 1)
        data[0] = mean
        # draw so that SigmondSampling.error ~= err regardless of method
        data[1:] = rng.normal(mean, err / factor, n_resamp)
        samps.append(SigmondSampling(data, ObservableInfo(name=f"y{i}", index=i), info))
    return SamplingStats(samps)


def _model():
    return CallableModel(lambda th: th[0] * np.exp(-th[1] * T), ["A", "E"])


def _param_set(**over):
    return ParamSetSpec(
        values={
            "A": ParamSpec(initial=over.get("A", 1.0)),
            "E": ParamSpec(initial=over.get("E", 0.5)),
        }
    ).resolve()


def _fit(method="bootstrap", **kw):
    stats = _make_stats(method=method, **kw)
    return SamplingFit.from_model(
        stats, _model(), _param_set(), minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )


class ResampleShiftModel:
    def __init__(self, offsets):
        self.offsets = np.asarray(offsets, dtype=float)

    def predict(self, params):
        return np.array([params["p"]], dtype=float)

    def predict_at(self, params, resamp_idx):
        return np.array([params["p"] + self.offsets[resamp_idx]], dtype=float)


# --- fit_one ------------------------------------------------------------------


def test_fit_one_recovers_truth():
    r = _fit().fit_one(0)
    assert r.params["A"] == pytest.approx(A_TRUE, abs=1e-3)
    assert r.params["E"] == pytest.approx(E_TRUE, abs=1e-3)
    assert r.success


def test_fit_one_writes_sqlite_log(tmp_path):
    db = tmp_path / "fit.db"
    r = _fit().fit_one(0, trace_path=str(db))
    assert db.exists()
    assert r.history is not None


def test_full_sample_and_resampling_can_use_different_minimizers(monkeypatch):
    central = MinimizerConfig(algorithm="scipy_ls_trf")
    resample = MinimizerConfig(algorithm="scipy_lbfgsb")
    fit = SamplingFit.from_model(
        _make_stats(n_resamp=4),
        _model(),
        _param_set(),
        minimizer=central,
        resample_minimizer=resample,
    )

    monkeypatch.setattr(
        "sigmondsamplings.fitting.fit._run_minimize",
        lambda objective, param_set, minimizer, resamp_idx, x0, logging_path=None: minimizer,
    )

    assert fit.fit_one(0) is central
    assert fit.fit_one(1) is resample


# --- fit_full_sample (jacobian mode) ------------------------------------------


def test_full_sample_synthetic_error_matches_cov_bootstrap():
    result = _fit("bootstrap").fit_full_sample(rng=42)
    assert isinstance(result, FitResult)
    assert result.is_synthetic
    se = result.standard_errors
    for name in result.param_names:
        # SigmondSampling.error must reproduce sqrt(diag(cov)) exactly
        assert result.param(name).error == pytest.approx(se[name], rel=1e-9)


def test_full_sample_synthetic_error_matches_cov_jackknife():
    result = _fit("jackknife", n_resamp=60).fit_full_sample(rng=42)
    se = result.standard_errors
    for name in result.param_names:
        assert result.param(name).error == pytest.approx(se[name], rel=1e-9)


@pytest.mark.parametrize("method", ["bootstrap", "jackknife"])
def test_full_sample_synthetic_resamplings_respect_hard_bounds(method):
    stats = _make_stats(method=method, n_resamp=120)
    pset = ParamSetSpec(
        values={
            "A": ParamSpec(initial=1.25, lower=1.245, upper=1.255),
            "E": ParamSpec(initial=0.31, lower=0.305, upper=0.315),
        }
    ).resolve()
    fit = SamplingFit.from_model(
        stats, _model(), pset, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )

    result = fit.fit_full_sample(rng=42)

    assert np.all(result.param("A").resampled_values >= 1.245)
    assert np.all(result.param("A").resampled_values <= 1.255)
    assert np.all(result.param("E").resampled_values >= 0.305)
    assert np.all(result.param("E").resampled_values <= 0.315)


def test_full_sample_synthetic_resamplings_respect_one_sided_bounds():
    stats = _make_stats(n_resamp=120)
    pset = ParamSetSpec(
        values={
            "A": ParamSpec(initial=1.25, lower=1.249),
            "E": ParamSpec(initial=0.31, upper=0.311),
        }
    ).resolve()
    fit = SamplingFit.from_model(
        stats, _model(), pset, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )

    result = fit.fit_full_sample(rng=42)

    assert np.all(result.param("A").resampled_values >= 1.249)
    assert np.all(result.param("E").resampled_values <= 0.311)


def test_nonbinding_hard_bounds_preserve_jacobian_covariance():
    stats = _make_stats(n_resamp=120)
    pset = ParamSetSpec(
        values={
            "A": ParamSpec(initial=1.0, lower=0.0, upper=10.0),
            "E": ParamSpec(initial=0.5, lower=0.0, upper=10.0),
        }
    ).resolve()
    fit = SamplingFit.from_model(
        stats, _model(), pset, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )

    result = fit.fit_full_sample(rng=42)

    expected = np.linalg.inv(result.residual_jacobian.T @ result.residual_jacobian)
    assert result.cov == pytest.approx(expected, rel=1e-8)


def test_soft_bounds_do_not_truncate_synthetic_resamplings():
    stats = _make_stats(n_resamp=120)
    pset = ParamSetSpec(
        values={
            "A": ParamSpec(initial=1.0, soft_lower=A_TRUE, soft_upper=A_TRUE),
            "E": ParamSpec(initial=0.5),
        }
    ).resolve()
    fit = SamplingFit.from_model(
        stats, _model(), pset, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )

    result = fit.fit_full_sample(rng=42)

    assert np.any(result.param("A").resampled_values < A_TRUE)
    assert np.any(result.param("A").resampled_values > A_TRUE)


def test_full_sample_cov_source_is_numerical_jacobian():
    # scipy_ls_trf does not populate result.jac -> falls back to first_derivative
    result = _fit().fit_full_sample(rng=0)
    assert result.cov_source == "first_derivative"


def test_full_sample_stores_residual_jacobian():
    result = _fit().fit_full_sample(rng=0)
    jac = result.residual_jacobian
    assert jac is not None
    # rows = whitened residuals (one per fitted observable), cols = free params
    assert jac.shape == (result.num_data_residuals, len(result.free_param_names))
    assert result.free_param_names == ["A", "E"]
    assert np.isfinite(jac).all()


def test_jacobian_reproduces_free_covariance():
    # inv(JᵀJ) is what the driver used for the synthesized covariance, so the
    # stored Jacobian must reproduce the free block of FitResult.cov.
    result = _fit().fit_full_sample(rng=0)
    jac = result.residual_jacobian
    expected = np.linalg.inv(jac.T @ jac)
    free_idx = [result.param_names.index(n) for n in result.free_param_names]
    assert result.cov[np.ix_(free_idx, free_idx)] == pytest.approx(expected, rel=1e-8)


def test_jacobian_diagnostics_on_well_conditioned_fit():
    result = _fit().fit_full_sample(rng=0)
    assert result.rank == len(result.free_param_names)
    assert result.condition_number > 1.0
    assert np.isfinite(result.condition_number)
    assert not result.cov_singular
    sv = result.singular_values
    assert sv.shape == (len(result.free_param_names),)
    assert result.condition_number == pytest.approx(sv[0] / sv[-1])
    assert result.summary()["rank"] == result.rank


def test_jacobian_columns_exclude_fixed_params():
    stats = _make_stats()
    pset = ParamSetSpec(
        values={
            "A": ParamSpec(initial=1.0),
            "E": ParamSpec(initial=E_TRUE, fixed=True),
        }
    ).resolve()
    fit = SamplingFit.from_model(
        stats, _model(), pset, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )
    result = fit.fit_full_sample(rng=0)
    assert result.free_param_names == ["A"]
    assert result.residual_jacobian.shape[1] == 1
    assert result.rank == 1


def test_degenerate_model_is_rank_deficient():
    # A*B is degenerate in the product: one flat direction, so J loses a rank.
    stats = _make_stats()
    model = CallableModel(lambda th: th[0] * th[1] * np.exp(-E_TRUE * T), ["A", "B"])
    pset = ParamSetSpec(values={"A": ParamSpec(initial=1.0), "B": ParamSpec(initial=1.0)}).resolve()
    fit = SamplingFit.from_model(
        stats, model, pset, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )
    result = fit.fit_full_sample(rng=0)
    assert result.rank == 1 < len(result.free_param_names)
    assert result.condition_number > 1e8
    # inv() does not raise on a matrix this ill-conditioned, so the flag has to come
    # from the rank check rather than from a LinAlgError
    assert result.cov_singular


def test_resampled_result_has_no_jacobian():
    result = _fit("bootstrap", n_resamp=40).fit_resampled(progress=False)
    assert result.residual_jacobian is None
    assert result.condition_number is None
    assert result.rank is None
    assert result.singular_values is None
    # free params are still recorded on the resampled path
    assert result.free_param_names == ["A", "E"]


def test_jacobian_round_trips_through_hdf5(tmp_path):
    result = _fit().fit_full_sample(rng=0)
    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_chi2(h5)
    result.write_jacobian(h5)

    # without jacobian_file the Jacobian is absent (the pre-existing behaviour)
    bare = FitResult.from_hdf5(params_file=h5, chi2_file=h5, num_data_residuals=len(T))
    assert bare.residual_jacobian is None

    loaded = FitResult.from_hdf5(
        params_file=h5, chi2_file=h5, jacobian_file=h5, num_data_residuals=len(T)
    )
    assert loaded.residual_jacobian == pytest.approx(result.residual_jacobian)
    assert loaded.free_param_names == result.free_param_names
    assert loaded.cov_source == result.cov_source
    assert loaded.cov_singular == result.cov_singular
    assert loaded.rank == result.rank
    assert loaded.condition_number == pytest.approx(result.condition_number)


def test_write_jacobian_group_is_invisible_to_the_loader(tmp_path):
    # the jacobian group must not disturb the observable groups in the same file
    result = _fit().fit_full_sample(rng=0)
    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_jacobian(h5)
    result.write_chi2(h5)  # written after, to catch the group tripping up the writer

    round_trip = FitResult.from_hdf5(params_file=h5, chi2_file=h5, num_data_residuals=len(T))
    assert round_trip.param_names == result.param_names
    assert round_trip.chi2 == pytest.approx(result.chi2)


def test_write_jacobian_requires_overwrite_and_a_jacobian(tmp_path):
    result = _fit().fit_full_sample(rng=0)
    h5 = tmp_path / "results.h5"
    result.write_jacobian(h5)
    with pytest.raises(ValueError, match="already exists"):
        result.write_jacobian(h5)
    result.write_jacobian(h5, overwrite=True)  # no raise

    resampled = _fit("bootstrap", n_resamp=40).fit_resampled(progress=False)
    with pytest.raises(ValueError, match="No residual Jacobian"):
        resampled.write_jacobian(tmp_path / "other.h5")


def test_records_round_trip_through_hdf5(tmp_path):
    from dataclasses import replace

    result = _fit("bootstrap", n_resamp=40).fit_resampled(progress=False)
    assert result.records is not None and len(result.records) == 40
    # mark one resample as failed so failures are rebuilt on reload
    records = [dict(r) for r in result.records]
    records[6] = {**records[6], "success": False, "message": "did not converge"}
    result = replace(result, records=records)

    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_chi2(h5)
    result.write_records(h5)

    bare = FitResult.from_hdf5(params_file=h5, chi2_file=h5, num_data_residuals=len(T))
    assert bare.records is None
    assert bare.failures == {}

    loaded = FitResult.from_hdf5(
        params_file=h5, chi2_file=h5, records_file=h5, num_data_residuals=len(T)
    )
    assert [r["resamp_idx"] for r in loaded.records] == list(range(1, 41))
    for got, want in zip(loaded.records, records):
        assert got["params"] == pytest.approx(np.asarray(want["params"]))
        assert got["chi2"] == pytest.approx(want["chi2"])
        assert got["success"] == want["success"]
        assert got["n_iterations"] == want["n_iterations"]
        assert got["message"] == want["message"]
    assert loaded.failures == {records[6]["resamp_idx"]: "did not converge"}
    # the counts agree with the restored records (regression: both came back 0)
    assert loaded.n_fits == 40
    assert loaded.n_failed == 1
    assert loaded.summary()["n_fits"] == 40
    assert loaded.summary()["n_failed"] == 1
    # drop_failed can identify every failure, so it does not refuse
    loaded.model_func(lambda x, a, e: a * np.exp(-e * x), drop_failed=True)
    # without records the counts keep their (constructor) defaults
    assert (bare.n_fits, bare.n_failed) == (0, 0)


def test_from_hdf5_counts_follow_records_over_supplied_metadata(tmp_path):
    from dataclasses import replace

    result = _fit("bootstrap", n_resamp=24).fit_resampled(progress=False)
    records = [dict(r) for r in result.records]
    records[3] = {**records[3], "success": False, "message": "did not converge"}
    result = replace(result, records=records, n_failed=1, failures={4: "did not converge"})
    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_chi2(h5)
    result.write_records(h5)
    load = dict(params_file=h5, chi2_file=h5, records_file=h5, num_data_residuals=len(T))

    # consistent metadata is accepted silently
    agreeing = FitResult.from_hdf5(**load, n_fits=24, n_failed=1)
    assert (agreeing.n_fits, agreeing.n_failed) == (24, 1)

    # contradicting metadata: the records win, with a warning
    with pytest.warns(UserWarning, match="n_fits=0 .* records"):
        stale = FitResult.from_hdf5(**load, n_fits=0)
    assert (stale.n_fits, stale.n_failed) == (24, 1)
    with pytest.warns(UserWarning, match="n_failed=5 .* records"):
        stale = FitResult.from_hdf5(**load, n_failed=5)
    assert (stale.n_fits, stale.n_failed) == (24, 1)

    # records supplied directly (no records file) are honoured the same way
    direct = FitResult.from_hdf5(params_file=h5, chi2_file=h5, records=records,
                                 num_data_residuals=len(T))
    assert (direct.n_fits, direct.n_failed) == (24, 1)

    # no records: supplied counts pass through untouched (previous behaviour)
    bare = FitResult.from_hdf5(params_file=h5, chi2_file=h5, n_fits=24, n_failed=1,
                               num_data_residuals=len(T))
    assert bare.records is None
    assert (bare.n_fits, bare.n_failed) == (24, 1)


def _model_curve(x, a, e):
    return a * np.exp(-e * x)


def _saved_fit_with_failure(tmp_path, method="bootstrap", n_resamp=24, failed_position=3):
    """Write a resampled fit whose record at ``failed_position`` failed; return it and its load kwargs."""
    from dataclasses import replace

    result = _fit(method, n_resamp=n_resamp).fit_resampled(progress=False)
    records = [dict(r) for r in result.records]
    records[failed_position] = {
        **records[failed_position], "success": False, "message": "file failure"
    }
    result = replace(result, records=records)
    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_chi2(h5)
    result.write_records(h5)
    return records, dict(params_file=h5, chi2_file=h5, num_data_residuals=len(T))


def _excluded_slots(model):
    assert model.valid_slots is not None
    return sorted(int(i) for i in np.flatnonzero(~model.valid_slots))


def test_direct_records_derive_failures_and_drop_the_exact_index(tmp_path):
    records, load = _saved_fit_with_failure(tmp_path)  # file: resamp_idx 4 failed
    direct = [dict(r) for r in records]
    direct[3] = {**direct[3], "success": True, "message": ""}
    direct[8] = {**direct[8], "success": False, "message": "direct failure"}  # resamp_idx 9

    # direct records only: the failure map comes from the same list as the counts
    only_direct = FitResult.from_hdf5(**load, records=direct)
    assert (only_direct.n_fits, only_direct.n_failed) == (24, 1)
    assert only_direct.failures == {9: "direct failure"}
    assert _excluded_slots(only_direct.model_func(_model_curve, drop_failed=True)) == [9]

    # records file only: index 4 is dropped
    from_file = FitResult.from_hdf5(**load, records_file=load["params_file"])
    assert from_file.failures == {4: "file failure"}
    assert _excluded_slots(from_file.model_func(_model_curve, drop_failed=True)) == [4]

    # both, with equal failure counts at different indices: the explicit list is
    # authoritative for counts AND the failure map, and the conflict is reported
    with pytest.warns(UserWarning, match="records"):
        both = FitResult.from_hdf5(**load, records_file=load["params_file"], records=direct)
    assert [r["success"] for r in both.records] == [r["success"] for r in direct]
    assert (both.n_fits, both.n_failed) == (24, 1)
    assert both.failures == {9: "direct failure"}
    assert _excluded_slots(both.model_func(_model_curve, drop_failed=True)) == [9]

    # both, identical: no warning
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")
        same = FitResult.from_hdf5(**load, records_file=load["params_file"], records=records)
    assert same.failures == {4: "file failure"}


def test_supplied_failures_conflicting_with_records_are_replaced(tmp_path):
    records, load = _saved_fit_with_failure(tmp_path)  # resamp_idx 4 failed
    with pytest.warns(UserWarning, match="failures"):
        loaded = FitResult.from_hdf5(
            **load, records_file=load["params_file"], failures={7: "stale"}
        )
    assert loaded.failures == {4: "file failure"}
    assert loaded.n_failed == 1
    assert _excluded_slots(loaded.model_func(_model_curve, drop_failed=True)) == [4]

    # with a directly supplied list too
    with pytest.warns(UserWarning, match="failures"):
        loaded = FitResult.from_hdf5(**load, records=records, failures={7: "stale"})
    assert loaded.failures == {4: "file failure"}


def test_counts_and_failures_without_records_pass_through(tmp_path):
    _, load = _saved_fit_with_failure(tmp_path)
    # older kbfit runs / keep="none": only counts were kept
    counts_only = FitResult.from_hdf5(**load, n_fits=24, n_failed=2)
    assert counts_only.records is None
    assert (counts_only.n_fits, counts_only.n_failed) == (24, 2)
    assert counts_only.failures == {}
    with pytest.raises(ValueError, match="cannot be dropped"):
        counts_only.model_func(_model_curve, drop_failed=True)

    supplied = FitResult.from_hdf5(**load, n_fits=24, n_failed=1, failures={5: "kept"})
    assert supplied.failures == {5: "kept"}
    assert _excluded_slots(supplied.model_func(_model_curve, drop_failed=True)) == [5]


def test_failed_jackknife_records_still_refuse_drop_failed(tmp_path):
    _, load = _saved_fit_with_failure(tmp_path, method="jackknife", n_resamp=20)
    loaded = FitResult.from_hdf5(**load, records_file=load["params_file"])
    assert (loaded.n_fits, loaded.n_failed) == (20, 1)
    assert loaded.failures == {4: "file failure"}
    with pytest.raises(ValueError, match="only bootstrap"):
        loaded.model_func(_model_curve, drop_failed=True)


def test_unreadable_trace_still_reloads_hdf5_data(tmp_path):
    records, load = _saved_fit_with_failure(tmp_path)
    trace = tmp_path / "trace.db"
    trace.write_bytes(b"this is not an SQLite database")
    loaded = FitResult.from_hdf5(**load, records_file=load["params_file"], trace_path=trace)
    assert loaded.log_reader is None
    assert loaded.trace_path == trace
    assert list(loaded.param_names) == ["A", "E"]
    assert (loaded.n_fits, loaded.n_failed) == (24, 1)
    assert loaded.failures == {4: "file failure"}
    assert loaded.chi2 == pytest.approx(
        float(FitResult.from_hdf5(**load).chi_squared.full_sample_value)
    )

    missing = FitResult.from_hdf5(**load, trace_path=tmp_path / "absent.db")
    assert missing.log_reader is None
    assert list(missing.param_names) == ["A", "E"]


def test_from_hdf5_keeps_declared_param_order(tmp_path):
    # "E" before "A": not alphabetical, so a reload that fell back to HDF5's
    # listing order would reorder the params and reject the records
    model = CallableModel(lambda th: th[1] * np.exp(-th[0] * T), ["E", "A"])
    params = ParamSetSpec(
        values={"E": ParamSpec(initial=0.5), "A": ParamSpec(initial=1.0)}
    ).resolve()
    fit = SamplingFit.from_model(
        _make_stats(n_resamp=20), model, params, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )
    result = fit.fit_resampled(progress=False)
    assert result.param_names == ["E", "A"]

    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_chi2(h5)
    result.write_records(h5)

    loaded = FitResult.from_hdf5(
        params_file=h5, chi2_file=h5, records_file=h5, num_data_residuals=len(T)
    )
    assert loaded.param_names == ["E", "A"]
    assert loaded.best_params == pytest.approx(result.best_params)
    for got, want in zip(loaded.records, result.records):
        assert got["params"] == pytest.approx(np.asarray(want["params"]))


def test_resample_record_chi2_is_evaluated_at_returned_params(monkeypatch):
    # an abnormal optimagic stop can report ``fun`` from another evaluation than
    # ``params``; the record must carry the chi2 of the params it stores
    from sigmondsamplings.fitting import fit as fit_module

    real = fit_module._run_minimize

    def stale_fun(*args, **kwargs):
        result = real(*args, **kwargs)
        result.fun = float(result.fun) + 100.0
        return result

    monkeypatch.setattr(fit_module, "_run_minimize", stale_fun)
    fit = _fit("bootstrap", n_resamp=5)
    worker = fit_module._ResampleWorker(
        fit.objective, fit.param_set, fit.resample_minimizer, fit.param_set.start_values()
    )
    record = worker(3)
    params = dict(zip(fit.param_set.names, record["params"]))
    assert record["chi2"] == pytest.approx(fit.objective.chi2(params, 3))


def test_write_records_requires_overwrite_and_records(tmp_path):
    result = _fit("bootstrap", n_resamp=40).fit_resampled(progress=False)
    h5 = tmp_path / "results.h5"
    result.write_records(h5)
    with pytest.raises(ValueError, match="already exists"):
        result.write_records(h5)
    result.write_records(h5, overwrite=True)  # no raise

    with pytest.raises(ValueError, match="No per-resample records"):
        _fit().fit_full_sample(rng=0).write_records(tmp_path / "other.h5")
    none_kept = _fit("bootstrap", n_resamp=40).fit_resampled(progress=False, keep="none")
    with pytest.raises(ValueError, match="No per-resample records"):
        none_kept.write_records(tmp_path / "other.h5")


def test_all_write_methods_share_one_file(tmp_path):
    # every write_* appends, so the full result round-trips from a single file
    from dataclasses import replace

    result = replace(_fit().fit_full_sample(rng=0), x=T, x_name="t")
    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_chi2(h5)
    result.write_theory(h5)
    result.write_jacobian(h5)

    loaded = FitResult.from_hdf5(
        h5, chi2_file=h5, theory_file=h5, jacobian_file=h5, num_data_residuals=len(T)
    )
    assert loaded.param_names == result.param_names
    assert loaded.best_params == pytest.approx(result.best_params)
    assert loaded.chi2 == pytest.approx(result.chi2)
    assert loaded.best_theory == pytest.approx(result.best_theory)
    assert loaded.residual_jacobian == pytest.approx(result.residual_jacobian)
    assert loaded.free_param_names == result.free_param_names
    assert loaded.x_name == "t"
    np.testing.assert_array_equal(loaded.x, T)


def test_write_methods_replace_only_with_overwrite(tmp_path):
    from dataclasses import replace

    result = replace(_fit().fit_full_sample(rng=0), x=T, x_name="t")
    h5 = tmp_path / "results.h5"
    writers = [result.write_params, result.write_chi2, result.write_theory]
    for write in writers:
        write(h5)
    for write in writers:
        with pytest.raises(ValueError, match="already exists"):
            write(h5)

    # a rewrite replaces the whole group: the old one's observables and sampling
    # info are gone, and the other groups are untouched
    other = replace(
        _fit("jackknife", n_resamp=30).fit_full_sample(rng=0), x=T[:4], x_name="t2"
    )
    other = replace(other, theory=SamplingStats(list(other.theory)[:4]))
    other.write_theory(h5, overwrite=True)
    loaded = FitResult.from_hdf5(h5, chi2_file=h5, theory_file=h5)
    assert len(loaded.theory) == 4
    info = loaded.theory.sampling_info
    assert (info.method, info.num_resamplings) == ("jackknife", 30)

    assert loaded.x_name == "t2"
    assert loaded.chi2 == pytest.approx(result.chi2)
    assert loaded.best_params == pytest.approx(result.best_params)


def test_multi_ensemble_theory_appends(tmp_path):
    from dataclasses import replace

    from sigmondsamplings.info import EnsembleInfo

    result = _fit().fit_full_sample(rng=0)
    theory = []
    for ens in (EnsembleInfo("ens_a", 100), EnsembleInfo("ens_b", 100)):
        for s in result.theory:
            info = ObservableInfo(s.observable_info.name, s.observable_info.index, ensemble_info=ens)
            theory.append(SigmondSampling(s.data, info, s.sampling_info))
    result = replace(result, theory=SamplingStats(theory))
    assert result.theory.hdf5_group_names("theory") == ["theory_ens_a", "theory_ens_b"]

    h5 = tmp_path / "results.h5"
    result.write_params(h5)
    result.write_theory(h5)
    with pytest.raises(ValueError, match="already exists"):
        result.write_theory(h5)
    result.write_theory(h5, overwrite=True)

    loaded = FitResult.from_hdf5(h5, theory_file=h5, theory_group="theory_ens_b")
    assert loaded.best_params == pytest.approx(result.best_params)
    assert len(loaded.theory) == len(T)



def test_full_sample_full_value_is_best_fit():
    result = _fit().fit_full_sample(rng=0)
    assert result.param("A").full_sample_value == pytest.approx(A_TRUE, abs=1e-3)
    assert result.param("E").full_sample_value == pytest.approx(E_TRUE, abs=1e-3)
    assert result.chi_squared.full_sample_value == pytest.approx(result.chi2)
    assert np.isnan(result.chi_squared.resampled_values).all()


def test_params_is_stats_and_cov_matches_errors():
    from sigmondsamplings.stats import SamplingStats

    result = _fit().fit_full_sample(rng=0)
    assert isinstance(result.params, SamplingStats)
    # cov is delegated to the params stats object; its diagonal must match the
    # per-parameter standard errors exactly.
    se = result.standard_errors
    diag = np.sqrt(np.diag(result.cov))
    for i, name in enumerate(result.param_names):
        assert diag[i] == pytest.approx(se[name], rel=1e-9)


def test_theory_stats_tracks_best_fit():
    from sigmondsamplings.stats import SamplingStats

    stats = _make_stats()
    fit = SamplingFit.from_model(
        stats, _model(), _param_set(), minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )
    result = fit.fit_full_sample(rng=0)
    assert isinstance(result.theory, SamplingStats)
    # one theory observable per fitted data observable, same sample count
    assert result.theory.num_observables == stats.num_observables
    assert result.theory.array.shape == stats.array.shape
    # full-sample theory == model at the best fit == close to the data means
    expected = _model().predict(result.best_params)
    assert np.allclose(result.best_theory, expected)
    assert np.allclose(result.best_theory, stats.array[:, 0], rtol=0.05)


def test_full_sample_theory_band_is_linear_propagation():
    import optimagic as om

    stats = _make_stats()
    calls = {"n": 0}

    def counted(theta):
        calls["n"] += 1
        return theta[0] * np.exp(-theta[1] * T)

    model = CallableModel(counted, ["A", "E"])
    fit = SamplingFit.from_model(
        stats, model, _param_set(), minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )
    result = fit.fit_full_sample(rng=42)

    # theory band reproduces sqrt(diag(G cov G^T)) exactly (linear propagation)
    theta = result.best_params
    deriv = om.first_derivative(model.predict, theta).derivative
    g = np.column_stack([deriv["A"], deriv["E"]])
    analytic = np.sqrt(np.diag(g @ result.cov @ g.T))
    assert np.allclose(np.asarray(result.theory.val.error), analytic, rtol=1e-8)

    # the model was NOT evaluated once per synthesized resample (only m(θ̂) + the
    # Jacobian finite differences), so the call count stays tiny vs n_resamp.
    assert calls["n"] < stats.num_samples
    result = _fit("bootstrap", n_resamp=80).fit_resampled(progress=False)
    assert result.theory is not None
    # theory error band is positive everywhere
    assert np.all(np.asarray(result.theory.val.error) > 0)


def test_resampled_theory_uses_post_fit_predictions():
    stats = _make_stats(n_resamp=40)
    calls = {"n": 0}

    def counted(theta):
        calls["n"] += 1
        return theta[0] * np.exp(-theta[1] * T)

    model = CallableModel(counted, ["A", "E"])
    fit = SamplingFit.from_model(
        stats, model, _param_set(), minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )
    result = fit.fit_resampled(progress=False)
    calls_after_fit = calls["n"]

    # the stored theory must equal the model at each best fit exactly...
    theory = result.theory.array
    param_arr = result.params.array
    for j in range(param_arr.shape[1]):
        expected = counted(param_arr[:, j])
        assert np.allclose(theory[:, j], expected)
    # ...and the fit made one post-fit prediction per stored sample.
    assert calls["n"] == calls_after_fit + param_arr.shape[1]


def test_resampled_model_predict_at_drives_objective_and_theory():
    n_resamp = 8
    info = SamplingInfo("bootstrap", n_resamp, seed=1)
    offsets = np.linspace(0.0, 0.7, n_resamp + 1)
    p_true = 1.5
    data = p_true + offsets
    stats = SamplingStats([SigmondSampling(data, ObservableInfo(name="y", index=0), info)])
    model = ResampleShiftModel(offsets)
    fit = SamplingFit.from_model(
        stats,
        model,
        ParamSetSpec(values={"p": ParamSpec(initial=0.0)}).resolve(),
        minimizer=MinimizerConfig(algorithm="scipy_ls_trf"),
    )

    obj = fit.objective
    assert obj.whitened_residuals({"p": p_true}, 3) == pytest.approx([0.0])

    result = fit.fit_resampled(progress=False, backend="serial")
    assert np.allclose(result.param("p").data, p_true)
    assert result.theory is not None
    assert np.allclose(result.theory.array[0], data)


def test_theory_none_for_custom_objective():
    stats = _make_stats()
    whitener = np.diag(1.0 / np.asarray(stats.val.error))
    data = stats.array
    model = _model()

    def residual_fn(params, idx):
        return whitener @ (data[:, idx] - model.predict(params))

    fit = SamplingFit(
        CallableObjective(residual_fn, num_data_residuals=len(T)),
        _param_set(),
        sampling_info=stats.sampling_info,
    )
    result = fit.fit_full_sample(rng=0)
    assert result.theory is None
    assert result.best_theory is None


def test_uncorrelated_objective_uses_diagonal_whitening_vector():
    stats = _make_stats()
    obj = LeastSquaresObjective(stats, _model(), use_correlation=False)
    assert obj.whitening.source == "diagonal"
    assert obj.whitening.operator.ndim == 1
    assert obj.whitening.rank == stats.num_observables

    params = {"A": A_TRUE, "E": E_TRUE}
    theory = _model().predict(params)
    expected = stats.whitened_residuals(theory, use_corr=False)
    assert np.allclose(obj.whitened_residuals(params, 0), expected)


def test_model_func_builds_from_param_stats():
    result = _fit().fit_full_sample(rng=0)
    mf = result.model_func(lambda x, A, E: A * np.exp(-E * x))
    assert mf is not None


def test_fixed_param_has_zero_variance():
    stats = _make_stats()
    pset = ParamSetSpec(
        values={
            "A": ParamSpec(initial=1.0),
            "E": ParamSpec(initial=E_TRUE, fixed=True),
        }
    ).resolve()
    fit = SamplingFit.from_model(
        stats, _model(), pset, minimizer=MinimizerConfig(algorithm="scipy_ls_trf")
    )
    result = fit.fit_full_sample(rng=0)
    assert result.num_free_params == 1
    assert result.standard_errors["E"] == pytest.approx(0.0, abs=1e-12)
    assert result.param("E").error == pytest.approx(0.0, abs=1e-9)


# --- fit_resampled ------------------------------------------------------------


def test_resampled_spread_matches_jacobian_error():
    fit = _fit("bootstrap", n_resamp=600)
    jac = fit.fit_full_sample(rng=0)
    res = fit.fit_resampled(progress=False)
    assert not res.is_synthetic
    assert res.n_failed == 0
    # empirical spread of real resample fits ~ analytic jacobian error
    for name in res.param_names:
        assert res.param(name).error == pytest.approx(jac.param(name).error, rel=0.1)


def test_resampled_thread_backend_matches_serial():
    fit = _fit("bootstrap", n_resamp=80)
    serial = fit.fit_resampled(progress=False, backend="serial")
    thread = fit.fit_resampled(progress=False, backend="thread", num_workers=2)
    assert np.allclose(serial.params.array, thread.params.array)


def test_resampled_keep_none_drops_records():
    fit = _fit("bootstrap", n_resamp=40)
    assert fit.fit_resampled(progress=False, keep="summary").records is not None
    assert fit.fit_resampled(progress=False, keep="none").records is None


def test_resampled_keep_full_retains_optimize_results():
    fit = _fit("bootstrap", n_resamp=20)
    summary = fit.fit_resampled(progress=False, keep="summary")
    assert summary.optimize_results is None
    # records must not carry the heavy OptimizeResult objects
    assert all("result" not in rec for rec in summary.records)

    full = fit.fit_resampled(progress=False, keep="full")
    assert full.optimize_results is not None
    # one per resample plus the full sample at index 0
    assert set(full.optimize_results) == set(range(0, 21))
    assert full.optimize_results[0] is full.optimize_result
    assert full.optimize_results[5].params["A"] == pytest.approx(
        full.param("A").resampled_values[4], rel=1e-9
    )


def test_resampled_rejects_out_of_range_n():
    fit = _fit(n_resamp=40)
    with pytest.raises(ValueError, match="n_resamplings must be in"):
        fit.fit_resampled(progress=False, n_resamplings=1000)


def test_resampled_is_composed_from_portable_batches():
    fit = _fit("bootstrap", n_resamp=12)
    central = fit.prepare_resampled()
    odd = fit.fit_indices(range(1, 13, 2), central=central, progress=False)
    even = fit.fit_indices(range(2, 13, 2), central=central, progress=False)

    assembled = fit.assemble_resampled(central, [even, odd], n_resamplings=12)
    direct = fit.fit_resampled(progress=False, n_resamplings=12)

    assert np.allclose(assembled.params.array, direct.params.array)
    assert np.allclose(assembled.chi_squared.data, direct.chi_squared.data)
    assert [record["resamp_idx"] for record in assembled.records] == list(range(1, 13))


def test_resampling_batch_round_trip(tmp_path):
    fit = _fit("bootstrap", n_resamp=8)
    central = fit.prepare_resampled()
    batch = fit.fit_indices(range(1, 9), central=central, progress=False)
    central_path = tmp_path / "central.json"
    batch_path = tmp_path / "batch.npz"

    central.write(central_path)
    batch.write(batch_path)
    loaded_central = CentralFit.read(central_path)
    loaded_batch = ResampleBatch.read(batch_path)
    result = fit.assemble_resampled(
        loaded_central, [loaded_batch], n_resamplings=8, keep="summary"
    )

    assert np.allclose(result.params.array[:, 0], list(central.params.values()))
    assert result.n_failed == 0
    assert result.optimize_result.params == central.params


def test_fit_indices_rejects_indices_the_objective_cannot_evaluate():
    """A sharded objective must not silently substitute an evaluator it does hold."""
    fit = _fit("bootstrap", n_resamp=8)
    fit.objective.resampling_indices = frozenset({0, 1, 2})
    central = fit.prepare_resampled()

    # In range for the data, but outside what this objective was built to fit.
    with pytest.raises(ValueError, match="no evaluator for resampling"):
        fit.fit_indices([2, 5], central=central, progress=False)

    batch = fit.fit_indices([1, 2], central=central, progress=False)
    assert batch.indices.tolist() == [1, 2]


def test_assemble_rejects_missing_or_duplicate_indices():
    fit = _fit("bootstrap", n_resamp=4)
    central = fit.prepare_resampled()
    first = fit.fit_indices([1, 2], central=central, progress=False)
    overlap = fit.fit_indices([2, 3, 4], central=central, progress=False)

    with pytest.raises(ValueError, match="coverage mismatch"):
        fit.assemble_resampled(central, [first], n_resamplings=4)
    with pytest.raises(ValueError, match="duplicate resampling index 2"):
        fit.assemble_resampled(central, [first, overlap], n_resamplings=4)


# --- diagnostics / information criteria ---------------------------------------


def test_information_criteria_and_dof():
    result = _fit().fit_full_sample(rng=0)
    assert result.dof == result.num_data_residuals - result.num_free_params
    assert result.aic() == pytest.approx(result.chi2 - 2 * result.dof)
    assert result.bic() == pytest.approx(
        result.chi2 + result.num_free_params * np.log(result.num_data_residuals)
    )
    assert 0.0 <= result.goodness_of_fit() <= 1.0
    summary = result.summary()
    assert summary["is_synthetic"] is True
    assert set(summary) >= {"chi2", "dof", "aic", "bic", "aicc", "Q"}


# --- custom objective ---------------------------------------------------------


def test_callable_objective_requires_sampling_info():
    stats = _make_stats()
    whitener = np.diag(1.0 / np.asarray(stats.val.error))
    data = stats.array
    model = _model()

    def residual_fn(params, idx):
        np.array([params["A"], params["E"]])
        return whitener @ (data[:, idx] - model.predict(params))

    obj = CallableObjective(residual_fn, num_data_residuals=len(T))
    # no stats on the objective -> sampling_info must be supplied
    with pytest.raises(ValueError, match="sampling_info"):
        SamplingFit(obj, _param_set())

    fit = SamplingFit(obj, _param_set(), sampling_info=stats.sampling_info)
    r = fit.fit_one(0)
    assert r.params["A"] == pytest.approx(A_TRUE, abs=1e-3)


# --- chi2 scan ----------------------------------------------------------------


def test_chi2_scan_minimised_at_truth():
    stats = _make_stats()
    pred = lambda p: p[0] * np.exp(-p[1] * T)  # noqa: E731
    a_vals = np.linspace(1.1, 1.4, 7)
    grid = np.column_stack([a_vals, np.full_like(a_vals, E_TRUE)])
    scan = evaluate_chi2_scan(stats, pred, [0, 1], grid)
    # minimum chi2 nearest A_TRUE
    assert a_vals[int(np.argmin(scan.chi2_values))] == pytest.approx(A_TRUE, abs=0.06)


def test_chi2_function_scan_matches_prediction_scan():
    stats = _make_stats()
    pred = lambda p: p[0] * np.exp(-p[1] * T)  # noqa: E731
    grid = np.column_stack([np.linspace(1.1, 1.4, 5), np.full(5, E_TRUE)])
    a = evaluate_chi2_scan(stats, pred, [0, 1], grid)
    b = evaluate_chi2_function_scan(lambda p: float(stats.chi_squared(pred(p))), [0, 1], grid)
    assert np.allclose(a.chi2_values, b.chi2_values)
