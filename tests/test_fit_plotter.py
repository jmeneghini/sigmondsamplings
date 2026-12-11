"""plot_fit_result and the confidence-ellipse helpers it draws with."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

import slat.plotting as slp
from sigmondsamplings.fitting import FitPlotStyle, plot_fit_result
from sigmondsamplings.fitting.model_func import SigmondModelFunc
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo
from sigmondsamplings.observable_collection import ObservableCollection
from sigmondsamplings.sampling import SigmondSampling
from sigmondsamplings.stats import SamplingStats

N = 400
ENS = EnsembleInfo("ens", 64)
BOOT = SamplingInfo("bootstrap", N, seed=3)
JACK = SamplingInfo("jackknife", N, seed=0)


def _sampling(name: str, data, sinfo=BOOT, index: int = 0) -> SigmondSampling:
    info = ObservableInfo(name=name, index=index, op_type="n", re_im="re", ensemble_info=ENS)
    return SigmondSampling(data=np.asarray(data, dtype=float), observable_info=info,
                           sampling_info=sinfo)


def _pair(sx=0.1, sy=0.3, r=-0.8, seed=0, sinfo=BOOT, center=(1.0, 2.0)):
    """Correlated (x, y) samplings; slot 0 is the full sample."""
    rng = np.random.default_rng(seed)
    cov = [[sx**2, r * sx * sy], [r * sx * sy, sy**2]]
    data = rng.multivariate_normal(center, cov, N + 1).T
    data[:, 0] = center
    return _sampling("x", data[0], sinfo, seed), _sampling("y", data[1], sinfo, seed)


def _line_model(sinfo=BOOT):
    rng = np.random.default_rng(1)
    a = _sampling("a", np.r_[0.5, rng.normal(0.5, 0.02, N)], sinfo, index=0)
    b = _sampling("b", np.r_[2.0, rng.normal(2.0, 0.05, N)], sinfo, index=1)

    def line(x, a, b):
        return a + b * x

    return SigmondModelFunc.from_observable_collection(
        line, ObservableCollection([a, b]), latex_str="a + b {VAR}", independent_var_latex="x"
    )


def _data(noisy_x: bool):
    """Three points off the model curve, so data and model-at-data differ."""
    xs, ys = [], []
    for i, (x0, y0) in enumerate([(0.0, 1.0), (1.0, 2.0), (2.0, 5.0)]):
        x, y = _pair(seed=i, center=(x0, y0))
        xs.append(x if noisy_x else x0)
        ys.append(y)
    return xs, ys


class TestPlotFitResult:
    def test_exact_x_plots_the_data(self):
        xs, ys = _data(noisy_x=False)
        with slp.record() as rec:
            plot_fit_result(xs, ys, _line_model())
        assert rec.kinds()[:4] == ["band", "line", "line", "errorbar"]
        bar = rec.first("errorbar")
        np.testing.assert_allclose(bar.args[1], [1.0, 2.0, 5.0])
        assert bar.kwargs["label"] == "data"
        assert np.asarray(bar.kwargs["yerr"]).shape == (2, 3)

    def test_noisy_x_draws_one_ellipse_per_point_at_the_data(self):
        xs, ys = _data(noisy_x=True)
        with slp.record() as rec:
            plot_fit_result(xs, ys, _line_model())
        polygons = rec.of_kind("polygon")
        assert len(polygons) == 3
        assert [p.kwargs["label"] for p in polygons] == ["data", None, None]
        centers = rec.of_kind("points")
        np.testing.assert_allclose([c.args[1][0] for c in centers], [1.0, 2.0, 5.0])
        # The default ellipse is centered on the full sample
        ys2 = polygons[2].args[1]
        assert (ys2.max() + ys2.min()) / 2 == pytest.approx(5.0, abs=1e-3)
        assert all(c.kwargs["label"] is None for c in centers)
        assert all(c.kwargs["edgecolor"] is None for c in centers)

    def test_ellipse_centers_take_an_outline(self):
        xs, ys = _data(noisy_x=True)
        with slp.record() as rec:
            plot_fit_result(xs, ys, _line_model(), style=FitPlotStyle(ellipse_center_edgecolor="k"))
        assert {c.kwargs["edgecolor"] for c in rec.of_kind("points")} == {"k"}

    def test_without_y_values_only_the_model_is_drawn(self):
        xs, _ = _data(noisy_x=False)
        with slp.record() as rec:
            plot_fit_result(xs, None, _line_model())
        assert not rec.of_kind("errorbar") and not rec.of_kind("polygon")
        assert "band" in rec.kinds()

    def test_model_at_data_is_opt_in(self):
        xs, ys = _data(noisy_x=False)
        style = FitPlotStyle(show_model_at_data=True, show_data=False)
        with slp.record() as rec:
            plot_fit_result(xs, ys, _line_model(), style=style)
        bar = rec.first("errorbar")
        np.testing.assert_allclose(bar.args[1], [0.5, 2.5, 4.5])
        assert bar.kwargs["label"] == "model at data"

    def test_bootstrap_cloud_is_one_mark_of_the_data(self):
        xs, ys = _data(noisy_x=True)
        style = FitPlotStyle(show_bootstrap_cloud=True)
        with slp.record() as rec:
            plot_fit_result(xs, ys, _line_model(), style=style, show_fit=False)
        cloud = rec.first("points")
        assert len(cloud.args[0]) == 3 * N
        np.testing.assert_allclose(cloud.args[1][:N], ys[0].resampled_values)
        assert cloud.kwargs["native"] is None

    @pytest.mark.parametrize("cloud_kwargs, rasterized", [({}, True), ({"rasterized": False}, False)])
    def test_matplotlib_rasterizes_the_cloud_by_default(self, cloud_kwargs, rasterized):
        from matplotlib.collections import PathCollection

        xs, ys = _data(noisy_x=True)
        style = FitPlotStyle(show_bootstrap_cloud=True, cloud_kwargs=cloud_kwargs)
        axes = plot_fit_result(xs, ys, _line_model(), style=style, show_fit=False,
                               backend="matplotlib")
        (cloud,) = [c for c in axes.native.collections
                    if isinstance(c, PathCollection) and len(c.get_offsets()) == 3 * N]
        assert cloud.get_rasterized() is rasterized

    @pytest.mark.parametrize("cloud_kwargs, trace_type", [({}, "scattergl"),
                                                          ({"rasterized": False}, "scatter")])
    def test_plotly_rasterizes_the_cloud_by_default(self, cloud_kwargs, trace_type):
        xs, ys = _data(noisy_x=True)
        style = FitPlotStyle(show_bootstrap_cloud=True, cloud_kwargs=cloud_kwargs)
        axes = plot_fit_result(xs, ys, _line_model(), style=style, show_fit=False,
                               backend="plotly")
        (cloud,) = [t for t in axes.figure.native.data
                    if t.mode == "markers" and len(t.x) == 3 * N]
        assert cloud.type == trace_type

    def test_plotly_cloud_takes_no_hover(self):
        xs, ys = _data(noisy_x=True)
        style = FitPlotStyle(show_bootstrap_cloud=True)
        axes = plot_fit_result(xs, ys, _line_model(), style=style, show_fit=False,
                               backend="plotly")
        markers = [t for t in axes.figure.native.data if t.mode == "markers"]
        assert [t.hoverinfo for t in markers if len(t.x) == 3 * N] == ["skip"]
        centers = [t for t in markers if len(t.x) == 1]
        assert len(centers) == 3 and all(t.hoverinfo != "skip" for t in centers)

    def test_plotly_hover_title_renders_the_name_not_raw_latex(self):
        xs, ys = _data(noisy_x=True)
        ys[0] = _sampling("qcot_ref PSQ1 A2", ys[0].data)
        ys[1].observable_info.latex_str = r"E_{\mathrm{cm}}"
        ys[2].observable_info.latex_str = r"$E_0$"
        axes = plot_fit_result(xs, ys, _line_model(), show_fit=False, backend="plotly")
        titles = [t.hovertext[0].split("<br>")[0] for t in axes.figure.native.data
                  if t.mode == "markers" and len(t.x) == 1]
        assert titles == ["qcot_ref PSQ1 A2", "E<sub>cm</sub>", "E<sub>0</sub>"]

    def test_metrics_need_y_values(self):
        xs, _ = _data(noisy_x=False)
        with pytest.raises(ValueError, match="y_values"):
            plot_fit_result(xs, None, _line_model(), style=FitPlotStyle(metrics=["chi_squared"]))

    def test_y_values_must_match_x_values(self):
        xs, ys = _data(noisy_x=False)
        with pytest.raises(ValueError, match="entries"):
            plot_fit_result(xs, ys[:2], _line_model())

    def test_annotation_and_title(self):
        xs, ys = _data(noisy_x=False)
        style = FitPlotStyle(metrics=["chi_squared", "dof"], display_params=True, title="T")
        with slp.record() as rec:
            plot_fit_result(xs, ys, _line_model(), style=style)
        (text,) = rec.of_kind("text")
        assert text.kwargs["coords"] == "axes"
        assert len(text.args[2].split("\n")) == 4
        assert rec.first("set").kwargs["title"] == "T"

    @pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
    def test_renders_on_each_backend(self, backend):
        if backend == "plotly":
            pytest.importorskip("plotly")
        xs, ys = _data(noisy_x=True)
        style = FitPlotStyle(metrics=["chi2_per_dof"], show_bootstrap_cloud=True)
        axes = plot_fit_result(xs, ys, _line_model(), backend=backend, style=style)
        assert axes.backend == backend

    def test_draws_on_a_native_matplotlib_axes(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        xs, ys = _data(noisy_x=True)
        axes = plot_fit_result(xs, ys, _line_model(), axes=ax)
        assert axes.native is ax
        assert len(ax.patches) == 3
        plt.close(fig)


class TestEllipseOptions:
    def test_marginal_projections_are_the_error_bars(self):
        x, y = _pair()
        xs, ys = SamplingStats.confidence_ellipse_polygon(
            x, y, 0.68, coverage="marginal", n_points=2000
        )
        z = np.sqrt(chi2.ppf(0.68, 1))
        assert (xs.max() - xs.min()) / 2 == pytest.approx(z * x.error, rel=1e-4)
        assert (ys.max() - ys.min()) / 2 == pytest.approx(z * y.error, rel=1e-4)

    def test_joint_is_larger_than_marginal(self):
        x, y = _pair()
        _, _, wj, hj, _ = SamplingStats.confidence_ellipse_params(x, y, coverage="joint")
        _, _, wm, hm, _ = SamplingStats.confidence_ellipse_params(x, y, coverage="marginal")
        ratio = np.sqrt(chi2.ppf(0.68, 2) / chi2.ppf(0.68, 1))
        assert wj / wm == pytest.approx(ratio)
        assert hj / hm == pytest.approx(ratio)

    def test_center_choice(self):
        x, y = _pair()
        assert SamplingStats.confidence_ellipse_params(x, y)[:2] == (x.mean, y.mean)
        full = SamplingStats.confidence_ellipse_params(x, y, center="full")[:2]
        assert full == (1.0, 2.0)

    def test_robust_ignores_heavy_tails(self):
        x, y = _pair(r=0.0)
        tailed = y.data.copy()
        tailed[1:9] = 100.0  # 2% of resamples far out, as when a pole is crossed
        y_tailed = _sampling("y", tailed)
        clean = SamplingStats.confidence_ellipse_polygon(x, y, estimator="robust")
        robust = SamplingStats.confidence_ellipse_polygon(x, y_tailed, estimator="robust")
        plain = SamplingStats.confidence_ellipse_polygon(x, y_tailed, estimator="covariance")
        height = [np.ptp(p[1]) for p in (clean, robust, plain)]
        assert height[1] == pytest.approx(height[0], rel=0.1)
        assert height[2] > 10 * height[0]

    def test_robust_matches_covariance_for_gaussian_data(self):
        x, y = _pair()
        robust = SamplingStats.confidence_ellipse_params(x, y, estimator="robust")
        plain = SamplingStats.confidence_ellipse_params(x, y)
        np.testing.assert_allclose(robust[2:4], plain[2:4], rtol=0.1)
        assert robust[4] == pytest.approx(plain[4], abs=3.0)

    def test_robust_needs_bootstrap_and_auto_falls_back(self):
        x, y = _pair(sinfo=JACK)
        with pytest.raises(ValueError, match="bootstrap"):
            SamplingStats.confidence_ellipse_params(x, y, estimator="robust")
        assert SamplingStats.confidence_ellipse_params(
            x, y, estimator="auto"
        ) == SamplingStats.confidence_ellipse_params(x, y)

    def test_rejects_unknown_options(self):
        x, y = _pair()
        with pytest.raises(ValueError, match="coverage"):
            SamplingStats.confidence_ellipse_params(x, y, coverage="both")


def _grid_model(calls=None):
    """A grid-hook model: ``a + b x``, undefined (NaN) for ``x < 0`` in slots > 0."""
    model = _line_model()

    def curve(x, params, slots):
        if calls is not None:
            calls.append(np.asarray(slots).tolist())
        values = params[:, [0]] + params[:, [1]] * np.asarray(x)[None, :]
        return np.where(
            (np.asarray(slots)[:, None] > 0) & (np.asarray(x)[None, :] < 0), np.nan, values
        )

    return SigmondModelFunc.from_observable_collection(
        None, model.params, latex_str="a + b {VAR}", independent_var_latex="x", evaluate_grid=curve
    )


class TestGridHook:
    def test_hook_and_func_give_the_same_statistics(self):
        x = np.linspace(0.0, 2.0, 7)
        ours = _grid_model().evaluate_summary(x, 0.9)
        theirs = _line_model().evaluate_summary(x, 0.9)
        for a, b in zip(ours, theirs):
            np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(
            _grid_model().evaluate_samples(x), _line_model().evaluate_samples(x)
        )

    def test_points_without_every_resample_have_no_interval(self):
        means, lowers, uppers, fulls = _grid_model().evaluate_summary(np.array([-1.0, 1.0]))
        assert np.isnan([means[0], lowers[0], uppers[0]]).all()
        assert np.isfinite([means[1], lowers[1], uppers[1], fulls[0], fulls[1]]).all()

    def test_full_sample_evaluation_asks_for_slot_zero_only(self):
        calls = []
        assert _grid_model(calls).evaluate_full_sample(1.0) == pytest.approx(2.5)
        assert calls == [[0]]

    def test_full_sample_of_a_plain_function_uses_numbers(self):
        def line(x, a, b):
            assert isinstance(a, float) and isinstance(b, float)
            return a + b * x

        model = SigmondModelFunc.from_observable_collection(line, _line_model().params)
        np.testing.assert_allclose(model.evaluate_full_sample([0.0, 1.0]), [0.5, 2.5])

    def test_a_constant_model_is_a_sampling(self):
        model = SigmondModelFunc.from_observable_collection(
            lambda x, a, b: 3.0, _line_model().params
        )
        means, lowers, uppers, fulls = model.evaluate_summary(np.array([0.0, 1.0]))
        np.testing.assert_allclose([means, lowers, uppers, fulls], 3.0)

    def test_hook_only_models_evaluate_aligned_sampled_x(self):
        x, _ = _pair()
        ours = _grid_model()(x)
        theirs = _line_model()(x)
        np.testing.assert_allclose(ours.data, theirs.data)

    def test_sampled_x_metadata_must_match_the_fit(self):
        x, _ = _pair(sinfo=JACK)
        with pytest.raises(ValueError, match="cannot be paired"):
            _grid_model()(x)

    def test_empty_grid_evaluation_stays_empty(self):
        assert _grid_model()([]) == []

    def test_central_sampled_x_asks_for_slot_zero_only(self):
        x, _ = _pair()
        calls = []
        assert _grid_model(calls).evaluate_full_sample(x) == pytest.approx(2.5)
        assert calls == [[0]]


class TestCentralOnlyAndGaps:
    def test_central_only_plot_never_evaluates_resamples(self):
        calls = []
        style = FitPlotStyle(show_confidence_band=False, show_mean=False)
        with slp.record() as rec:
            plot_fit_result(np.linspace(0, 1, 5), None, _grid_model(calls), style=style)
        assert calls == [[0]]
        assert rec.kinds()[:1] == ["line"]

    def test_a_gap_splits_the_band_with_one_legend_entry(self):
        x = np.linspace(-1.0, 1.0, 9)
        with slp.record() as rec:
            plot_fit_result(x, None, _grid_model(), x_fit_values=x)
        bands = rec.of_kind("band")
        assert len(bands) == 1 and bands[0].args[0].min() >= 0
        means = [line for line in rec.of_kind("line") if line.kwargs["label"] == "resample mean"]
        assert np.isnan(means[0].args[1][:4]).all()

    def test_outside_the_fit_support_is_drawn_as_an_extrapolation(self):
        x = np.linspace(0.0, 4.0, 9)
        style = FitPlotStyle(extrapolation_linestyle="-.", extrapolation_band_alpha=0.05)
        with slp.record() as rec:
            plot_fit_result(x, None, _line_model(), x_fit_values=x, fit_support=(1.0, 2.0),
                            style=style)
        bands = rec.of_kind("band")
        assert [b.kwargs["alpha"] for b in bands] == [0.22, 0.05, 0.05]
        assert [b.kwargs["label"] for b in bands] == ["68% band", None, None]
        np.testing.assert_allclose(bands[0].args[0], [1.0, 1.5, 2.0])
        # The extrapolated runs meet the supported one at its edge points.
        np.testing.assert_allclose(bands[1].args[0], [0.0, 0.5, 1.0])
        np.testing.assert_allclose(bands[2].args[0], [2.0, 2.5, 3.0, 3.5, 4.0])
        lines = rec.of_kind("line")
        assert [line.kwargs["linestyle"] for line in lines] == ["-", "--", "-.", "-."]
        assert [line.kwargs["label"] for line in lines] == ["resample mean", "full sample", None, None]
        supported, extrapolated = lines[1].args[1], lines[3].args[1]
        np.testing.assert_array_equal(np.isfinite(supported), (x >= 1.0) & (x <= 2.0))
        np.testing.assert_array_equal(np.isfinite(extrapolated), (x <= 1.0) | (x >= 2.0))

    def test_a_support_covering_the_curve_draws_it_once(self):
        x = np.linspace(0.0, 1.0, 5)
        with slp.record() as plain:
            plot_fit_result(x, None, _line_model(), x_fit_values=x)
        with slp.record() as covered:
            plot_fit_result(x, None, _line_model(), x_fit_values=x, fit_support=(-1.0, 2.0))
        assert covered.kinds() == plain.kinds()

    def test_fit_support_must_be_increasing(self):
        with pytest.raises(ValueError, match="fit_support"):
            plot_fit_result([0.0, 1.0], None, _line_model(), fit_support=(1.0, 0.0))

    def test_confidence_level_is_an_argument(self):
        x = np.linspace(0.0, 2.0, 5)
        with slp.record() as narrow:
            plot_fit_result(x, None, _line_model(), confidence_level=0.5)
        with slp.record() as wide:
            plot_fit_result(x, None, _line_model(), confidence_level=0.95)
        width = lambda rec: np.mean(rec.first("band").args[2] - rec.first("band").args[1])  # noqa: E731
        assert width(wide) > width(narrow)
        assert wide.first("band").kwargs["label"] == "95% band"


def test_jackknife_band_uses_a_standard_error_label_without_changing_its_width():
    x = np.linspace(0.0, 2.0, 5)
    model = _line_model(JACK)
    with slp.record() as narrow:
        plot_fit_result(x, None, model, x_fit_values=x, confidence_level=0.68)
    with slp.record() as wide:
        plot_fit_result(x, None, model, x_fit_values=x, confidence_level=0.95)
    for rec in (narrow, wide):
        assert rec.first("band").kwargs["label"] == "mean ± standard error"
    for bounds in (1, 2):
        np.testing.assert_array_equal(narrow.first("band").args[bounds], wide.first("band").args[bounds])


class TestFitPlotStyleSchema:
    def test_style_is_validated(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            FitPlotStyle(band_alpha=2.0)
        with pytest.raises(ValidationError):
            FitPlotStyle(confidence_level=0.9)  # statistics, not style

    def test_style_round_trips_through_toml_data(self):
        style = FitPlotStyle.model_validate({"full_color": "red", "metrics": ["chi_squared"]})
        assert style.metrics == ("chi_squared",)
        assert FitPlotStyle.model_validate(style.model_dump(mode="json")) == style


class TestValidSlots:
    """Failed refits are dropped from the statistics, not averaged in as copies."""

    @staticmethod
    def _valid(bad):
        valid = np.ones(N + 1, dtype=bool)
        valid[list(bad)] = False
        return valid

    def test_dropped_slots_match_the_surviving_resamples(self):
        bad = [3, 10, 50]
        x = np.linspace(0.0, 2.0, 5)
        for make in (_grid_model, _line_model):
            model = make()
            full = model.evaluate_samples(x)
            model.set_valid_slots(self._valid(bad))
            kept = model.evaluate_samples(x)
            np.testing.assert_allclose(kept, np.delete(full, bad, axis=0))
            means, lowers, uppers, fulls = model.evaluate_summary(x, 0.68)
            expected = np.delete(full, bad, axis=0)[1:]
            np.testing.assert_allclose(means, expected.mean(axis=0))
            np.testing.assert_allclose(lowers, np.percentile(expected, 16, axis=0))
            np.testing.assert_allclose(uppers, np.percentile(expected, 84, axis=0))
            np.testing.assert_allclose(fulls, full[0])

    def test_grid_hook_skips_the_dropped_slots(self):
        calls = []
        model = _grid_model(calls)
        model.set_valid_slots(self._valid([2, 5]))
        model.evaluate_samples(np.array([1.0]))
        assert calls[-1] == [s for s in range(N + 1) if s not in (2, 5)]

    def test_sampled_x_keeps_every_slot_with_nan_for_dropped(self):
        model = _line_model()
        model.set_valid_slots(self._valid([4]))
        x, _ = _pair()
        out = model(x)
        assert out.data.shape == (N + 1,)
        assert np.isnan(out.data[4]) and np.isfinite(np.delete(out.data, 4)).all()

    def test_refusals(self):
        with pytest.raises(ValueError, match="slot 0"):
            _line_model().set_valid_slots(self._valid([0]))
        with pytest.raises(ValueError, match="shape"):
            _line_model().set_valid_slots(np.ones(3, dtype=bool))
        jack = _line_model(JACK)
        with pytest.raises(ValueError, match="bootstrap"):
            jack.set_valid_slots(self._valid([1]))
        model = _line_model()
        model.set_valid_slots(self._valid([1]))
        model.set_valid_slots(None)
        assert model.valid_slots is None

    def test_plot_draws_with_dropped_slots(self):
        model = _grid_model()
        model.set_valid_slots(self._valid(range(1, 40)))
        x, y = _pair()
        plot_fit_result([x], [y], model, x_fit_range=(0.0, 2.0))
