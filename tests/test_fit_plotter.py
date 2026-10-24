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


def _line_model():
    rng = np.random.default_rng(1)
    a = _sampling("a", np.r_[0.5, rng.normal(0.5, 0.02, N)], index=0)
    b = _sampling("b", np.r_[2.0, rng.normal(2.0, 0.05, N)], index=1)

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
