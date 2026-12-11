"""Lightweight plot schemas and catalog shared by Python, SS CLI and consumers.

Importing this module does not load data, fitting, or plotting backends.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

from pydantic import Field, model_validator

from slat.toml_config import StrictModel

_HISTOGRAM_CONFIDENCE = 0.68


class FigureStyle(StrictModel):
    figsize: tuple[float, float] | None = None
    dpi: float = Field(default=100, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _size(self):
        if self.figsize is not None and any(
            not isfinite(size) or size <= 0 for size in self.figsize
        ):
            raise ValueError("figure.figsize must be finite and positive")
        return self


class DiagnosticStyle(StrictModel):
    figure: FigureStyle = Field(default_factory=FigureStyle)


class EmptyOptions(StrictModel):
    pass


class HistogramOptions(StrictModel):
    sampling: int | None = Field(default=None, ge=0)
    bins: int | Literal["auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt"] = Field(
        default="auto", union_mode="left_to_right"
    )
    confidence_level: float = Field(default=_HISTOGRAM_CONFIDENCE, gt=0, lt=1)
    show_bias: bool = False

    @model_validator(mode="after")
    def _bins(self):
        if isinstance(self.bins, int) and self.bins < 1:
            raise ValueError("bins must be positive")
        return self


class SummaryOptions(StrictModel):
    panels: tuple[Literal["errorbar", "correlation", "histogram", "eff_sample_size"], ...] = Field(
        default=("histogram", "correlation"), min_length=1
    )
    obs_index: int | None = Field(default=None, ge=0)


class BootstrapOptions(StrictModel):
    confidence_levels: tuple[float, ...] = (0.68, 0.95)

    @model_validator(mode="after")
    def _levels(self):
        if not self.confidence_levels or any(not 0 < level < 1 for level in self.confidence_levels):
            raise ValueError("confidence_levels must be nonempty and within (0, 1)")
        return self


class UncertaintyOptions(StrictModel):
    error_metric: Literal["error", "confidence_interval"] | None = None
    confidence_level: float | None = Field(default=None, gt=0, lt=1)
    percentiles: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _interval(self):
        if self.percentiles is not None and self.confidence_level is not None:
            raise ValueError("pass percentiles or confidence_level, not both")
        if (
            self.percentiles is not None
            and not 0 <= self.percentiles[0] < self.percentiles[1] <= 100
        ):
            raise ValueError("percentiles must be increasing within [0, 100]")
        if self.error_metric == "error" and (
            self.percentiles is not None or self.confidence_level is not None
        ):
            raise ValueError("interval choices require confidence_interval errors")
        return self

    def resolved(self) -> dict[str, Any]:
        from .rcparams import rc

        values = self.model_dump(mode="json", exclude_none=True)
        interval = self.percentiles is not None or self.confidence_level is not None
        values["error_metric"] = self.error_metric or (
            "confidence_interval" if interval else rc["plot.error_metric"]
        )
        if values["error_metric"] == "confidence_interval" and self.percentiles is None:
            values.setdefault("confidence_level", rc["plot.confidence_level"])
        return values


class SpectrumOptions(UncertaintyOptions):
    hover_confidence_level: float | None = Field(default=None, gt=0, lt=1)
    energy_type: Literal["ecm", "elab", "delab", "decm", "qcmsq"] | None = None


class SpectrumStyle(StrictModel):
    col_spacing: float = Field(default=1, gt=0)
    group_separator_color: str = "black"
    group_separator_linewidth: float = Field(default=1, ge=0)
    group_separator_linestyle: str = "-"
    group_separator_tick_length: float = Field(default=10, ge=0)
    stack_width: float = Field(default=0.3, ge=0)
    capsize: float = Field(default=5, ge=0)
    markersize: float = Field(default=6, ge=0)
    linewidth: float = Field(default=1.5, ge=0)
    fontsize: float | None = None
    column_label_fontsize: float | None = None
    outer_label_fontsize: float | None = None
    outer_label_offset: float = -50
    marker_label_fontsize: float | None = None
    marker_label_pad: float = Field(default=4, ge=0)
    marker_edge_pad: float = Field(default=0.3, ge=0)
    ypad_frac: float = Field(default=0.05, ge=0)
    color_cycle: tuple[str, ...] | None = Field(default=None, min_length=1)
    excluded_color: str = "lightgrey"
    errorbar_kwargs: dict[str, Any] | None = None
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _limits(self):
        import math

        for name in ("xlim", "ylim"):
            limits = getattr(self, name)
            if limits is not None and (
                not all(map(math.isfinite, limits)) or limits[0] >= limits[1]
            ):
                raise ValueError(f"{name} must be finite and increasing")
        return self


class FitPlotStyle(StrictModel):
    """Per-element styling for :func:`~sigmondsamplings.fitting.plot_fit_result`.

    Any color field left as ``None`` resolves to the rc-derived primary fit
    color. ``band_label=None`` uses the bootstrap confidence level or labels
    the jackknife standard-error band. The confidence level is a
    ``plot_fit_result`` argument rather than style; other labels set to
    ``None`` are left out of the legend.

    Every element also has a ``*_kwargs`` dict that is passed to the backend
    call as its ``native`` escape (matplotlib or plotly keywords), overriding
    the typed fields on conflict.
    """

    fit_color: str | None = Field(default=None, description="Primary fit color; rc palette when unset.")

    # Data points: error bars where x is exact, ellipses where x is sampled
    show_data: bool = Field(default=True, description="Draw the data points.")
    data_color: str = Field(default="black", description="Data point color.")
    data_marker: str = Field(default="o", description="Data point marker.")
    data_markersize: float = Field(default=4.0, ge=0, description="Data marker size.")
    data_capsize: float = Field(default=3.0, ge=0, description="Error-bar cap size.")
    data_label: str | None = Field(default="data", description="Legend label for the data.")
    data_kwargs: dict[str, Any] = Field(default_factory=dict, description="Native data keywords.")

    # Confidence ellipses for data points with a sampled x
    show_confidence_ellipses: bool = Field(
        default=True, description="Draw an ellipse for each point with a sampled x."
    )
    ellipse_facecolor: str | None = Field(default=None, description="Ellipse fill; fit color when unset.")
    ellipse_edgecolor: str = Field(default="black", description="Ellipse edge color.")
    ellipse_alpha: float = Field(default=0.35, ge=0, le=1, description="Ellipse opacity.")
    ellipse_linewidth: float = Field(default=1.0, ge=0, description="Ellipse edge width.")
    ellipse_center_color: str | None = Field(
        default=None, description="Ellipse center color; data color when unset."
    )
    ellipse_center_markersize: float = Field(default=3.0, ge=0, description="Ellipse center size.")
    ellipse_center_edgecolor: str | None = Field(
        default=None, description="Ellipse center outline color; no outline when unset."
    )
    # See SamplingStats.confidence_ellipse_params. The defaults center each
    # ellipse where an error bar would sit and make its projections the
    # error-bar widths, robust to heavy bootstrap tails.
    ellipse_center: Literal["full", "mean"] = Field(default="full", description="Ellipse center.")
    ellipse_coverage: Literal["marginal", "joint"] = Field(
        default="marginal", description="Marginal: projections are the error bars."
    )
    ellipse_estimator: Literal["auto", "robust", "covariance"] = Field(
        default="auto", description="Ellipse shape estimator."
    )
    ellipse_kwargs: dict[str, Any] = Field(default_factory=dict, description="Native ellipse keywords.")

    # The model evaluated at each data x (the curve's value there, not data)
    show_model_at_data: bool = Field(default=False, description="Mark the model at each data x.")
    model_at_data_label: str | None = Field(
        default="model at data", description="Legend label for the model at the data."
    )

    # Bootstrap cloud of the data (or of the model at data without y_values)
    show_bootstrap_cloud: bool = Field(default=False, description="Scatter every resample.")
    cloud_color: str = Field(default="0.35", description="Resample cloud color.")
    cloud_alpha: float = Field(default=0.12, ge=0, le=1, description="Resample cloud opacity.")
    cloud_size: float = Field(default=2.0, ge=0, description="Resample marker diameter in points.")
    cloud_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Native cloud keywords. By default both backends rasterize the cloud "
            "(plotly draws it with WebGL) and plotly skips its hover."
        ),
    )

    # Confidence band
    show_confidence_band: bool = Field(default=True, description="Draw the model's confidence band.")
    band_color: str | None = Field(default=None, description="Band color; fit color when unset.")
    band_alpha: float = Field(default=0.22, ge=0, le=1, description="Band opacity.")
    band_label: str | None = Field(
        default=None, description="Band label; bootstrap coverage or mean ± standard error when unset."
    )
    band_kwargs: dict[str, Any] = Field(default_factory=dict, description="Native band keywords.")

    # Resample-mean fit line
    show_mean: bool = Field(default=True, description="Draw the resample-mean curve.")
    mean_color: str | None = Field(default=None, description="Mean curve color; fit color when unset.")
    mean_linewidth: float = Field(default=2.0, ge=0, description="Mean curve width.")
    mean_label: str | None = Field(default="resample mean", description="Mean curve legend label.")
    mean_kwargs: dict[str, Any] = Field(default_factory=dict, description="Native mean keywords.")

    # Full-sample fit line
    show_full: bool = Field(default=True, description="Draw the full-sample curve.")
    full_color: str = Field(default="black", description="Full-sample curve color.")
    full_linewidth: float = Field(default=1.5, ge=0, description="Full-sample curve width.")
    full_linestyle: str = Field(default="--", description="Full-sample curve style.")
    full_label: str | None = Field(default="full sample", description="Full-sample legend label.")
    full_kwargs: dict[str, Any] = Field(default_factory=dict, description="Native full-sample keywords.")

    # Curve outside plot_fit_result's fit_support (extrapolation)
    extrapolation_linestyle: str = Field(
        default=":", description="Mean and full-sample curve style outside the fit support."
    )
    extrapolation_band_alpha: float = Field(
        default=0.1, ge=0, le=1, description="Band opacity outside the fit support."
    )

    # Axes
    title: str | None = Field(default=None, description="Axes title.")
    xlabel: str | None = Field(default=None, description="x-axis label; from the model when unset.")
    ylabel: str | None = Field(default=None, description="y-axis label; from the model when unset.")
    grid: bool = Field(default=True, description="Draw a grid.")
    grid_alpha: float = Field(default=0.25, ge=0, le=1, description="Grid opacity.")
    show_legend: bool = Field(default=True, description="Draw the legend.")
    legend_loc: str | None = Field(default=None, description="Legend location; automatic when unset.")
    legend_frameon: bool = Field(default=False, description="Frame the legend.")
    legend_fontsize: float | None = Field(default=None, description="Legend font size.")

    # Fit-summary annotation box (params + metrics)
    display_params: bool = Field(default=False, description="Annotate the fitted parameters.")
    metrics: tuple[str, ...] | None = Field(
        default=None,
        description="Goodness-of-fit metrics computed against the plotted data, e.g. chi_squared.",
    )
    annotation_loc: str = Field(default="upper right", description="Annotation box location.")
    annotation_fontsize: float | None = Field(default=None, description="Annotation font size.")
    annotation_kwargs: dict[str, Any] = Field(
        default_factory=dict, description="Native annotation keywords."
    )


class PlotInputError(ValueError):
    """Inputs cannot supply the requested diagnostic."""


@dataclass(frozen=True)
class PlotResult:
    figure: Any
    options: dict[str, Any]
    style: dict[str, Any] | None
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = None


def _no_statistics(options, target) -> dict[str, Any]:
    return {}


def _mean_and_error(options, target) -> dict[str, Any]:
    return {"central": "mean", "error_metric": "error"}


def _histogram_statistics(options, target) -> dict[str, Any]:
    return _histogram_description(target.stats[options.sampling or 0], options.confidence_level)


def _histogram_description(sampling, confidence_level=_HISTOGRAM_CONFIDENCE):
    # Bootstrap histograms draw a confidence interval; others the mean ± error.
    if sampling.sampling_info.method != "bootstrap":
        return {"central": "mean", "error_metric": "error"}
    return {
        "central": "mean",
        "error_metric": "confidence_interval",
        "confidence_level": confidence_level,
    }


def _summary_statistics(options, target):
    panels = []
    for panel, index in target._summary_slots(options.panels, options.obs_index):
        row = {"panel": panel}
        if panel == "histogram":
            sampling = target.stats[index]
            row.update(observable_index=index, method=sampling.sampling_info.method,
                       **_histogram_description(sampling))
        elif panel == "errorbar":
            row.update(central="mean", error_metric="error")
        panels.append(row)
    return {"panels": panels}


def _bootstrap_statistics(options, target) -> dict[str, Any]:
    return {
        "central": "mean",
        "error_metric": "confidence_interval",
        "confidence_levels": list(options.confidence_levels),
    }


_PORTABLE = frozenset({"matplotlib", "plotly", "recording"})


@dataclass(frozen=True)
class PlotDefinition:
    """One catalog plot: its schemas, backends, and how to draw and describe it.

    ``method`` is called on the target: a ``SamplingPlotter`` for the sampling
    family, the diagnostic provider itself for the diagnostic family. A plot
    with ``takes_figsize=False`` is resized after drawing instead.
    ``statistics(options, target)`` gives the statistics recorded with the figure.
    """

    name: str
    family: str
    options_model: type[StrictModel]
    style_model: type[StrictModel] | None
    backends: frozenset[str]
    method: str
    takes_figsize: bool
    statistics: Callable[[Any, Any], dict[str, Any]]

    def validate_input(self, data, options) -> None:
        from .plotting.catalog import validate_input

        validate_input(self, data, options)

    def make(self, data, *, options=None, style=None, backend=None) -> PlotResult:
        from .plotting.catalog import make_plot

        return make_plot(self, data, options=options, style=style, backend=backend)


_DEFINITIONS = (
    PlotDefinition(
        "histogram", "sampling", HistogramOptions, DiagnosticStyle, _PORTABLE,
        method="plot_sampling_histogram", takes_figsize=True, statistics=_histogram_statistics,
    ),
    PlotDefinition(
        "errorbar", "sampling", EmptyOptions, DiagnosticStyle, _PORTABLE,
        method="plot_sampling_errorbar", takes_figsize=True, statistics=_mean_and_error,
    ),
    PlotDefinition(
        "correlation", "sampling", EmptyOptions, DiagnosticStyle, _PORTABLE,
        method="plot_correlation_matrix", takes_figsize=True, statistics=_no_statistics,
    ),
    PlotDefinition(
        "eff-sample-size", "sampling", EmptyOptions, DiagnosticStyle, _PORTABLE,
        method="plot_effective_sample_size", takes_figsize=True, statistics=_no_statistics,
    ),
    PlotDefinition(
        "summary", "sampling", SummaryOptions, DiagnosticStyle, _PORTABLE,
        method="plot_stats_summary", takes_figsize=True, statistics=_summary_statistics,
    ),
    PlotDefinition(
        "bootstrap-intervals", "sampling", BootstrapOptions, DiagnosticStyle, _PORTABLE,
        method="plot_bootstrap_intervals", takes_figsize=True, statistics=_bootstrap_statistics,
    ),
    PlotDefinition(
        "corner", "sampling", EmptyOptions, DiagnosticStyle, frozenset({"matplotlib"}),
        method="plot_corner", takes_figsize=False, statistics=_no_statistics,
    ),
    PlotDefinition(
        "criterion", "diagnostic", EmptyOptions, DiagnosticStyle, frozenset({"plotly"}),
        method="criterion_plot", takes_figsize=False, statistics=_no_statistics,
    ),
    PlotDefinition(
        "params", "diagnostic", EmptyOptions, DiagnosticStyle, frozenset({"plotly"}),
        method="params_plot", takes_figsize=False, statistics=_no_statistics,
    ),
)


def plot_definitions(*, family=None) -> tuple[PlotDefinition, ...]:
    return tuple(d for d in _DEFINITIONS if family is None or d.family == family)


def get_plot_definition(name, *, family="sampling") -> PlotDefinition:
    for definition in plot_definitions(family=family):
        if definition.name == name:
            return definition
    raise ValueError(
        f"unknown {family} plot {name!r}; accepted: {[d.name for d in plot_definitions(family=family)]}"
    )
