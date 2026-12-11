"""Post-fit model wrapper with automatic parameter sampling and error propagation.

This is the *post-fit* engine: given a callable ``func(x, p0, p1, ...)`` and a set
of fitted parameter samplings, :class:`SigmondModelFunc` evaluates the model and
propagates uncertainty through :class:`~sigmondsamplings.sampling.SigmondSampling`
arithmetic for plotting and downstream analysis.

It is distinct from :class:`sigmondsamplings.fitting.model.Model` /
:class:`~sigmondsamplings.fitting.model.CallableModel`, the *fit-time* flat-vector
theory model the objective differentiates. Fit-time parameter description (initial
values, bounds, constraints) lives in :class:`sigmondsamplings.fitting.params.ParamSetResolved`;
this module only consumes the resulting parameter samplings.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np

from ..observable_collection import ObservableCollection
from ..observables.context import INDEP_ENSEMBLE, SamplingInfo
from ..observables.info import ObservableInfo
from ..sampling import SigmondSampling

if TYPE_CHECKING:
    from ..data import SigmondData
    from ..observables.context import SectorInfo
    from ..observables.series import EnergyTarget
    from ..stats import SamplingStats

__all__ = [
    "SigmondModelFunc",
    "exponential_decay_model",
    "gaussian_model",
    "polynomial_model",
]


def _normalize_parameter_infos(
    params: Iterable[str | ObservableInfo],
    *,
    ensemble_info=INDEP_ENSEMBLE,
) -> list[ObservableInfo]:
    """Normalize parameter names or ObservableInfo objects to ObservableInfo list."""
    infos: list[ObservableInfo] = []
    for idx, param in enumerate(params):
        if isinstance(param, ObservableInfo):
            infos.append(param)
        elif isinstance(param, str):
            infos.append(ObservableInfo(param, idx, "n", "re", ensemble_info))
        else:
            raise TypeError(
                "parameter_infos must contain parameter names or ObservableInfo objects"
            )
    if not infos:
        raise ValueError("parameter_infos must contain at least one parameter")
    return infos


METRIC_LATEX: dict[str, str] = {
    "chi_squared": r"\chi^2",
    "chi2_per_dof": r"\chi^2/\mathrm{dof}",
    "dof": r"\mathrm{dof}",
    "aic": r"\mathrm{AIC}",
    "bic": r"\mathrm{BIC}",
    "aicc": r"\mathrm{AICc}",
    "goodness_of_fit": "Q",
}


def _format_metric(label: str, value: float | int, *, integer: bool = False) -> str:
    label = label.strip("$")
    if integer:
        return rf"${label} = {int(value):d}$"
    return rf"${label} = {float(value):.4g}$"


class SigmondModelFunc:
    """
    A wrapper class for model functions that automatically handles parameter
    sampling and uncertainty propagation for lattice QCD analysis.

    This class takes a regular model function f(x, param1, param2, ...) and
    manages the statistical sampling of parameters internally, providing
    automatic error propagation.

    The parameters are stored in an ObservableCollection, providing fast
    filtering and querying capabilities. Access parameters via:
        - model.params.val.mean  # Parameter means
        - model.params.val.error  # Parameter errors
        - model.params.to_dict()  # Dict mapping ObsInfo -> SigmondSampling
    """

    def __init__(
        self,
        func: Callable | None,
        parameter_infos: list[ObservableInfo | str] | ObservableCollection,
        sampling_info: SamplingInfo | None = None,
        latex_str: str | None = None,
        independent_var_latex: str | None = None,
        *,
        evaluate_grid: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    ):
        """
        Initialize the model function wrapper.

        Args:
            func: Model function f(x, param1, param2, ...). May be ``None`` when
                ``evaluate_grid`` is given; aligned sampled x uses that hook too.
            parameter_infos: List of ObservableInfo (or parameter names) for each
                parameter, or an ObservableCollection containing fitted parameter
                samplings.
            sampling_info: SamplingInfo describing the resampling method. Required
                when parameter_infos is a list; inferred when an ObservableCollection
                is provided.
            latex_str: Optional LaTeX string for the function (e.g., r"A e^{-m{VAR}}" where {VAR} gets replaced)
            independent_var_latex: Optional LaTeX string for independent variable (e.g., r"t" for time)
            evaluate_grid: Optional numerical evaluation of whole curves,
                ``evaluate_grid(x, params, slots) -> values``. ``x`` is the 1-D
                grid, ``params`` has shape ``(len(slots), n_params)`` in model
                parameter order, and ``slots`` are the sample-axis indices of its
                rows (0 is the full sample). It returns ``(len(slots), len(x))``;
                non-finite values mark points where a slot has no valid value.
                Numeric x then evaluates through this hook rather than ``func``,
                so a model can process each sample's curve as a whole (e.g. to
                choose a branch) while statistics stay here.
        """
        parameter_collection = None
        if isinstance(parameter_infos, ObservableCollection):
            parameter_collection = parameter_infos
            sampling_info = parameter_collection.shared_attr("sampling_info", strict=True)
            parameter_infos = [s.observable_info for s in parameter_collection]
        elif sampling_info is None:
            raise ValueError("sampling_info is required when parameter_infos is not a collection")

        if func is None and evaluate_grid is None:
            raise ValueError("a model needs func, evaluate_grid or both")
        self.func = func
        self.evaluate_grid = evaluate_grid
        self.valid_slots: np.ndarray | None = None
        self._initial_parameter_infos = _normalize_parameter_infos(parameter_infos)
        self.sampling_info = sampling_info
        self.latex_str = latex_str
        self.independent_var_latex = independent_var_latex

        if func is not None:
            self._validate_function_signature(len(self._initial_parameter_infos))
        if parameter_collection is not None:
            self.params = parameter_collection

    # ------------------------------------------------------------------
    # valid-slot masking (failed refits)
    # ------------------------------------------------------------------

    def set_valid_slots(self, valid: np.ndarray | None) -> None:
        """Restrict numeric-x evaluation to the slots in ``valid``.

        ``valid`` is a boolean array over the sample axis (full sample first,
        length ``num_resamplings + 1``); ``None`` clears the mask. Numeric-x
        evaluations then use only the valid slots, and their results carry a
        bootstrap :class:`SamplingInfo` with that many resamples, so means and
        percentile intervals are taken over the surviving resamples alone.
        The full sample must be valid. Only bootstrap samplings can drop
        resamples: a jackknife error is defined by all of its leave-one-out
        samples. Sampled-x evaluation keeps every slot, with the invalid ones
        set to NaN.
        """
        if valid is None:
            self.valid_slots = None
            return
        valid = np.asarray(valid, dtype=bool)
        expected = self.sampling_info.num_resamplings + 1
        if valid.shape != (expected,):
            raise ValueError(f"valid slots must have shape ({expected},), not {valid.shape}")
        if not valid[0]:
            raise ValueError("the full sample (slot 0) cannot be dropped")
        if valid.all():
            self.valid_slots = None
            return
        if self.sampling_info.method != "bootstrap":
            raise ValueError(
                f"only bootstrap resamples can be dropped, not {self.sampling_info.method}: "
                "its error is defined by all leave-one-out samples"
            )
        if valid.sum() < 2:
            raise ValueError("no valid resample is left to build statistics from")
        self.valid_slots = valid

    def _valid_index(self) -> np.ndarray | None:
        return None if self.valid_slots is None else np.flatnonzero(self.valid_slots)

    def _result_sampling_info(self) -> SamplingInfo:
        """The sampling metadata of numeric-x results: reduced when slots are dropped."""
        if self.valid_slots is None:
            return self.sampling_info
        info = self.sampling_info
        return SamplingInfo(
            info.method,
            int(self.valid_slots.sum()) - 1,
            seed=info.seed,
            boot_skip=info.boot_skip,
            **info.extra_params,
        )

    def _reduce(self, sampling: SigmondSampling) -> SigmondSampling:
        """*sampling* restricted to the valid slots (itself without a mask)."""
        if self.valid_slots is None or sampling.data.shape[-1] != self.valid_slots.size:
            return sampling
        return SigmondSampling(
            sampling.data[self.valid_slots],
            sampling.observable_info,
            self._result_sampling_info(),
            is_complex=sampling.is_complex,
        )

    def _blank_invalid(self, sampling: SigmondSampling) -> SigmondSampling:
        """*sampling* with its invalid slots set to NaN (itself without a mask)."""
        if self.valid_slots is None or sampling.is_complex:
            return sampling
        data = np.where(self.valid_slots, sampling.data, np.nan)
        return SigmondSampling(
            data, sampling.observable_info, sampling.sampling_info, is_complex=False
        )

    def _validate_function_signature(self, n_params: int) -> None:
        """Validate fixed-arity model functions while allowing ``*params`` models."""
        sig = inspect.signature(self.func)
        parameters = list(sig.parameters.values())
        if not parameters:
            raise ValueError("Model function must accept an independent variable argument")

        model_params = parameters[1:]
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in model_params):
            return

        positional = [
            p
            for p in model_params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        required_keyword_only = [
            p
            for p in model_params
            if p.kind == inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Signature.empty
        ]
        if required_keyword_only:
            names = ", ".join(p.name for p in required_keyword_only)
            raise ValueError(
                f"Model function has unsupported required keyword-only parameters: {names}"
            )

        if len(positional) != n_params:
            raise ValueError(
                f"Function expects {len(positional)} parameters but got {n_params} parameter infos"
            )

    @property
    def parameter_infos(self) -> list[ObservableInfo]:
        """Get parameter ObservableInfo objects."""
        if hasattr(self, "params"):
            return [s.observable_info for s in self.params]
        return self._initial_parameter_infos

    @property
    def param_names(self) -> list[str]:
        """Get parameter names in model order."""
        return [info.name for info in self.parameter_infos]

    @property
    def name(self) -> str:
        """The model's name, for labels: its function's, else its grid hook's."""
        return getattr(self.func if self.func is not None else self.evaluate_grid, "__name__", "model")

    @classmethod
    def from_observable_collection(
        cls,
        func: Callable | None,
        parameter_collection: ObservableCollection,
        latex_str: str | None = None,
        independent_var_latex: str | None = None,
        *,
        evaluate_grid: Callable | None = None,
    ) -> SigmondModelFunc:
        """
        Alternative constructor using an ObservableCollection for parameters.

        Args:
            func: Model function f(x, param1, param2, ...)
            parameter_collection: ObservableCollection containing the parameter data
            latex_str: Optional LaTeX string for the function
            independent_var_latex: Optional LaTeX string for independent variable

        Returns:
            SigmondModelFunc instance with parameters already set
        """
        return cls(
            func,
            parameter_collection,
            None,
            latex_str,
            independent_var_latex,
            evaluate_grid=evaluate_grid,
        )

    def set_parameters(
        self,
        param_data: list[np.ndarray] | list[SigmondSampling] | ObservableCollection,
    ):
        """
        Set the model parameters from fitted data.

        Args:
            param_data: Either list of parameter arrays, list of SigmondSampling objects,
                       or an ObservableCollection
        """
        # Handle ObservableCollection input
        if isinstance(param_data, ObservableCollection):
            self.params = param_data
            sampling_info = param_data.shared_attr("sampling_info", strict=True)
            if self.sampling_info != sampling_info:
                warnings.warn(
                    "Parameter sampling_info updated to match provided parameter data: "
                    f"{self.sampling_info} -> {sampling_info}"
                )
                self.sampling_info = sampling_info
            return

        # Handle list input
        if len(param_data) != len(self.parameter_infos):
            raise ValueError(
                "Number of parameter data entries must match number of parameter infos"
            )
        if not param_data:
            raise ValueError("Parameter data cannot be empty")

        samplings = []
        if isinstance(param_data[0], np.ndarray):
            # Convert arrays to SigmondSampling
            for data, info in zip(param_data, self.parameter_infos):
                samplings.append(SigmondSampling(data, info, self.sampling_info))
        elif isinstance(param_data[0], SigmondSampling):
            samplings = param_data
        else:
            raise ValueError("Invalid parameter data format")

        # Create ObservableCollection and update the initial info if different
        self.params = ObservableCollection(samplings)
        first_sampling = next(iter(self.params), None)
        if first_sampling is not None and self.sampling_info != first_sampling.sampling_info:
            warnings.warn(
                "Parameter sampling_info updated to match provided parameter data: "
                f"{self.sampling_info} -> {first_sampling.sampling_info}"
            )
            self.sampling_info = first_sampling.sampling_info

    def format_params(self) -> list[str]:
        """Format fitted parameters using each sampling's canonical LaTeX string."""
        if not hasattr(self, "params"):
            raise AttributeError(
                "Model has no fitted params; build it via fit_result.model_func() first"
            )
        return [s.latex_str for s in self.params]

    def format_metrics(
        self,
        stats: SamplingStats,
        x_data: Iterable[float] | np.ndarray,
        names: Iterable[str],
    ) -> list[str]:
        """Compute and format goodness-of-fit metrics from the stats module.

        Dispatches each ``name`` to the matching :class:`SamplingStats` method
        (``chi_squared``, ``aic``, ``bic``, ``aicc``, ``goodness_of_fit``);
        also accepts the derived names ``dof`` and ``chi2_per_dof``. nparams
        is taken from ``len(self.params)`` and theory values are computed from
        full-sample model values at ``x_data``. chi-squared is cached so
        multiple chi2-derived metrics share one evaluation.

        Display labels come from :data:`METRIC_LATEX`; unknown names fall
        through to ``getattr(stats, name)(theory_values)`` with the raw name
        as the label. Formatting is intentionally fixed for plot annotations.
        """
        if not hasattr(self, "params"):
            raise AttributeError(
                "Model has no fitted params; build it via fit_result.model_func() first"
            )
        x_arr = np.asarray(
            [x.full_sample_value if isinstance(x, SigmondSampling) else float(x) for x in x_data]
        )
        theory_full = self._evaluate_full_sample_values(x_arr)
        nparams = len(self.params)
        n_obs = stats.num_observables
        dof = n_obs - nparams

        chi2_cache: list[float] = []

        def chi2() -> float:
            if not chi2_cache:
                chi2_cache.append(float(stats.chi_squared(theory_full)))
            return chi2_cache[0]

        entries: list[str] = []
        for name in names:
            if name == "dof":
                entries.append(_format_metric(METRIC_LATEX["dof"], dof, integer=True))
                continue
            if name == "chi2_per_dof":
                value = chi2() / dof if dof > 0 else float("nan")
                label = METRIC_LATEX["chi2_per_dof"]
            elif name == "chi_squared":
                value = chi2()
                label = METRIC_LATEX["chi_squared"]
            elif name in ("aic", "bic", "aicc"):
                value = float(getattr(stats, name)(nparams=nparams, chi2_val=chi2()))
                label = METRIC_LATEX[name]
            elif name == "goodness_of_fit":
                value = float(stats.goodness_of_fit(nparams=nparams, chi2_val=chi2()))
                label = METRIC_LATEX[name]
            else:
                method = getattr(stats, name, None)
                if not callable(method):
                    raise ValueError(
                        f"Unknown metric {name!r}; expected a SamplingStats method "
                        f"or one of {sorted(METRIC_LATEX)}"
                    )
                value = float(method(theory_full))
                label = name
            entries.append(_format_metric(label, value))
        return entries

    def get_latex_str_with_var(self, var_latex: str | None = None, index: int | None = None) -> str:
        """
        Get the complete LaTeX string with independent variable substituted.

        Args:
            var_latex: Optional override for the independent variable LaTeX string
            index: Optional index for the variable substitution

        Returns:
            Complete LaTeX string with variable substituted
        """
        if not self.latex_str:
            return None

        # Use provided var_latex, or stored independent_var_latex, or default 'x'
        var_to_use = var_latex or self.independent_var_latex or "x"
        var_to_use = var_to_use.strip("$")  # Remove $ if present
        if index is not None:
            var_to_use = var_to_use + f"_{{{index}}}"

        # Replace {VAR} placeholder with the actual variable
        if "{VAR}" in self.latex_str or "{var}" in self.latex_str:
            from ..labels import coordinate_label
            return coordinate_label(self.latex_str, var_to_use)
        else:
            # If no placeholder, return as-is (assumes it's already complete)
            return self.latex_str

    def __call__(
        self,
        x_values: np.ndarray | list[SigmondSampling] | SigmondSampling,
        output_info: ObservableInfo | None = None,
        *,
        reference_x: np.ndarray | None = None,
    ) -> SigmondSampling | list[SigmondSampling]:
        """
        Evaluate model at x_values using internal parameters.
        Uses the ufunc nature of SigmondSampling for automatic error propagation.

        Args:
            x_values: Input values where to evaluate the model - can be:
                     - np.ndarray of fixed x values
                     - Single SigmondSampling for x with uncertainties
                     - List of SigmondSampling objects for multiple x with uncertainties
            reference_x: Optional numeric reference grid for sampled-x grid
                hooks, e.g. the displayed curve's grid for a shared branch.
            output_info: Optional ObservableInfo for the result

        Returns:
            SigmondSampling or list of SigmondSampling containing model evaluations with uncertainties
        """
        if not hasattr(self, "params"):
            raise ValueError("Parameters not set. Call set_parameters() first.")

        # Handle different input types for x_values
        params = list(self.params)

        if isinstance(x_values, SigmondSampling):
            if self.evaluate_grid is not None:
                values = self._sampled_grid_values([x_values], reference_x)
                return self._blank_invalid(SigmondSampling(values[:, 0], self._result_info_for_x(x_values, None, output_info), self.sampling_info))
            result = self._blank_invalid(self._sampled_func(x_values, params))
            return result.with_observable_info(self._result_info_for_x(x_values, None, output_info))

        sequence_values = self._coerce_sequence(x_values)
        if sequence_values is not None and all(
            isinstance(x, SigmondSampling) for x in sequence_values
        ):
            if self.evaluate_grid is not None:
                values = self._sampled_grid_values(sequence_values, reference_x)
                return [self._blank_invalid(SigmondSampling(values[:, i], self._result_info_for_x(x, i, output_info), self.sampling_info))
                        for i, x in enumerate(sequence_values)]
            results: list[SigmondSampling] = []
            for i, x_val in enumerate(sequence_values):
                result = self._blank_invalid(self._sampled_func(x_val, params))
                results.append(result.with_observable_info(self._result_info_for_x(x_val, i, output_info)))
            return results
        if sequence_values is not None:
            if any(isinstance(x, SigmondSampling) for x in sequence_values):
                raise TypeError(
                    "x_values must be all numeric values or all SigmondSampling objects"
                )
            x_values = sequence_values

        # Fixed x values - convert to numpy array and evaluate point by point
        x_values = np.asarray(x_values)
        if x_values.ndim == 0:
            x_values = np.array([x_values])
            return_single = True
        else:
            return_single = False

        if self.evaluate_grid is not None:
            values = self._grid_values(x_values.astype(float), self._valid_index())
            results = [
                SigmondSampling(column, self._result_info_for_fixed_x(i, output_info), self._result_sampling_info())
                for i, column in enumerate(values.T)
            ]
            return results[0] if return_single else results

        results = []
        for i, x_val in enumerate(x_values):
            result = self._reduce(self._as_sampling(self.func(x_val, *params)))
            results.append(result.with_observable_info(self._result_info_for_fixed_x(i, output_info)))

        return results[0] if return_single else results

    def _sampled_func(self, x_value: SigmondSampling, params: list[SigmondSampling]) -> SigmondSampling:
        if self.func is None:
            raise TypeError("this model evaluates only numeric x (it has a grid hook and no func)")
        return self._as_sampling(self.func(x_value, *params))

    def _sampled_grid_values(self, x_values, reference_x=None):
        """Evaluate aligned noisy coordinates through the existing grid hook.

        Each slot sees the reference grid plus its own coordinates, sorted.
        Include the full-sample row in each call for branch alignment, without
        evaluating every slot at every other slot's coordinates.
        """
        if not x_values:
            return np.empty((self.sampling_info.num_resamplings + 1, 0))
        if any(x.sampling_info != self.sampling_info for x in x_values):
            raise ValueError("sampled x and fitted parameters cannot be paired: sampling metadata differ")
        x = np.column_stack([v.data for v in x_values])
        finite = x[np.isfinite(x)]
        if not finite.size:
            return np.full_like(x, np.nan, dtype=float)
        if reference_x is None:
            reference_x = np.linspace(finite.min(), finite.max(), 200)
        reference = np.unique(np.r_[reference_x, finite.min(), finite.max()])
        reference = reference[np.isfinite(reference)]
        reference = np.unique(np.r_[reference, np.linspace(reference.min(), reference.max(), max(200, len(reference)))])
        result = np.full_like(x, np.nan, dtype=float)
        for slot, row in enumerate(x):
            valid = np.isfinite(row)
            grid = np.unique(np.r_[reference, row[valid]])
            slots = np.array([0]) if slot == 0 else np.array([0, slot])
            values = self._grid_values(grid, slots)
            result[slot, valid] = values[-1, np.searchsorted(grid, row[valid])]
        return result

    def _as_sampling(self, result) -> SigmondSampling:
        """A model whose value is a plain number (a constant) is the same value in every slot."""
        if isinstance(result, SigmondSampling):
            return result
        return SigmondSampling.from_single_value(
            result, ObservableInfo(f"{self.name}_result", 0, "n", "re"), self.sampling_info
        )

    def _param_matrix(self) -> np.ndarray:
        """``(n_slots, n_params)``: each parameter's samples, full sample first."""
        return np.column_stack([np.asarray(p.data, dtype=float) for p in self.params])

    def _grid_values(self, x_values: np.ndarray, slots: np.ndarray | None = None) -> np.ndarray:
        """The grid hook's ``(len(slots), len(x))`` values; every slot by default."""
        if slots is None:
            matrix = self._param_matrix()
            slots = np.arange(matrix.shape[0])
        else:
            matrix = np.column_stack([np.asarray(p.data)[slots] for p in self.params])
        values = np.asarray(self.evaluate_grid(x_values, matrix, slots), dtype=float)
        if values.shape != (len(slots), len(x_values)):
            raise ValueError(
                f"evaluate_grid returned shape {values.shape}; expected {(len(slots), len(x_values))}"
            )
        return values

    def series(self, x_values, dim: str = "time", *, sector_info: SectorInfo | None = None,
               target: EnergyTarget | None = None, label: str | None = None,
               coordinate_label: str | None = None) -> SigmondData:
        """Evaluate once and wrap predictions as an immutable identified series.

        Numeric coordinates retain fractional values. For sampled x inputs,
        use their full-sample values as display coordinates. Physical context
        is supplied explicitly; parameter names do not establish a sector.
        The existing scalar/list-returning :meth:`__call__` is unchanged.
        """
        from ..predictions import _prediction_descriptor, _wrap_predictions
        if isinstance(x_values, SigmondSampling):
            coordinates = [x_values.full_sample_value]
        else:
            sequence = self._coerce_sequence(x_values)
            if sequence is not None:
                x_values = sequence
                coordinates = [x.full_sample_value if isinstance(x, SigmondSampling) else x for x in sequence]
            else:
                coordinates = [x_values]
        evaluated = self(x_values)
        predictions = evaluated if isinstance(evaluated, list) else [evaluated]
        descriptor = _prediction_descriptor(predictions, coordinates, dim,
                        sector_info=sector_info, target=target,
                        label=self.latex_str if label is None else label,
                        coordinate_label=self.independent_var_latex if coordinate_label is None else coordinate_label)
        return _wrap_predictions(predictions, coordinates, dim, descriptor)

    def _coerce_sequence(self, x_values) -> list | None:
        if isinstance(x_values, np.ndarray):
            return list(np.asarray(x_values, dtype=object).reshape(-1))
        if isinstance(x_values, Iterable) and not isinstance(x_values, (str, bytes)):
            return list(x_values)
        return None

    def _result_info_for_x(
        self,
        x_value: SigmondSampling,
        index: int | None,
        output_info: ObservableInfo | None,
    ) -> ObservableInfo:
        if output_info is not None:
            if index is None:
                return output_info
            return ObservableInfo(
                output_info.name,
                index,
                output_info.op_type,
                output_info.re_im,
                output_info.ensemble_info,
                output_info.latex_str,
            )

        x_info = x_value.observable_info
        return ObservableInfo(
            f"{self.name}({x_info.name})",
            x_info.index,
            "n",
            "re",
            x_info.ensemble_info,
            latex_str=self.get_latex_str_with_var(x_info.latex_str),
        )

    def _result_info_for_fixed_x(
        self,
        index: int,
        output_info: ObservableInfo | None,
    ) -> ObservableInfo:
        if output_info is not None:
            return ObservableInfo(
                output_info.name,
                index,
                output_info.op_type,
                output_info.re_im,
                output_info.ensemble_info,
                output_info.latex_str,
            )

        return ObservableInfo(
            f"{self.name}_result",
            index,
            "n",
            "re",
            next(iter(self.params)).observable_info.ensemble_info,
            latex_str=self.get_latex_str_with_var(index=index),
        )

    @staticmethod
    def _as_result_list(results: SigmondSampling | list[SigmondSampling]):
        if isinstance(results, SigmondSampling):
            return [results], True
        return results, False

    def evaluate_with_uncertainty(
        self,
        x_values: np.ndarray | list[SigmondSampling] | SigmondSampling,
        confidence_level: float = 0.68,
    ) -> tuple:
        """
        Evaluate model with uncertainty bands.

        Args:
            x_values: Input values where to evaluate the model (can have uncertainties)
            confidence_level: Confidence level for uncertainty bands

        Returns:
            Tuple of (mean_values, lower_bounds, upper_bounds)
        """
        means, lowers, uppers, _ = self.evaluate_summary(x_values, confidence_level)
        return means, lowers, uppers

    def evaluate_summary(
        self,
        x_values: np.ndarray | list[SigmondSampling] | SigmondSampling,
        confidence_level: float = 0.68,
    ) -> tuple:
        """Evaluate mean, interval bounds, and full-sample values in one pass.

        A point where any resample is non-finite has no interval: its mean and
        bounds are NaN (the full-sample value is kept as evaluated).
        """
        result_list, return_single = self._as_result_list(self(x_values))
        if not result_list:
            raise ValueError("x_values must contain at least one value")
        fulls = np.array([r.full_sample_value for r in result_list])
        valid = np.array([bool(np.all(np.isfinite(r.resampled_values))) for r in result_list])
        means = np.full(len(result_list), np.nan)
        lowers = np.full(len(result_list), np.nan)
        uppers = np.full(len(result_list), np.nan)
        kept = [r for r, ok in zip(result_list, valid) if ok]
        if kept:
            means[valid] = [r.mean for r in kept]
            if kept[0].sampling_info.method == "bootstrap":
                intervals = [r.confidence_interval(confidence_level) for r in kept]
                lowers[valid] = [interval[0] for interval in intervals]
                uppers[valid] = [interval[1] for interval in intervals]
            else:
                errors = np.array([r.error for r in kept])
                lowers[valid] = means[valid] - errors
                uppers[valid] = means[valid] + errors

        if return_single:
            return means.item(), lowers.item(), uppers.item(), fulls.item()
        return means, lowers, uppers, fulls

    def _evaluate_full_sample_values(
        self,
        x_values: np.ndarray | list[SigmondSampling] | SigmondSampling,
    ) -> float | np.ndarray:
        result_list, return_single = self._as_result_list(self(x_values))
        if not result_list:
            raise ValueError("x_values must contain at least one value")
        fulls = np.array([r.full_sample_value for r in result_list])
        return fulls.item() if return_single else fulls

    def evaluate_full_sample(
        self, x_values: np.ndarray | list[SigmondSampling] | SigmondSampling
    ) -> float | np.ndarray:
        """Evaluate the model at the full-sample parameters only.

        Numeric x never touches the resamples: the grid hook is asked for slot 0
        alone, and ``func`` gets the full-sample parameter values as numbers.
        Sampled x uses its full-sample coordinate and never reads resamples.
        """
        if isinstance(x_values, SigmondSampling):
            return self.evaluate_full_sample(float(x_values.full_sample_value))
        sequence = self._coerce_sequence(x_values)
        if sequence is not None and any(isinstance(x, SigmondSampling) for x in sequence):
            return self.evaluate_full_sample(np.asarray([
                x.full_sample_value if isinstance(x, SigmondSampling) else float(x)
                for x in sequence
            ]))
        x_arr = np.asarray(x_values, dtype=float)
        x_flat = np.atleast_1d(x_arr)
        if not hasattr(self, "params"):
            raise ValueError("Parameters not set. Call set_parameters() first.")
        if self.evaluate_grid is not None:
            fulls = self._grid_values(x_flat, np.array([0]))[0]
        else:
            central = [float(p.full_sample_value) for p in self.params]
            fulls = np.array([float(self.func(x, *central)) for x in x_flat])
        return fulls.item() if x_arr.ndim == 0 else fulls

    def evaluate_samples(
        self, x_values: np.ndarray | list[SigmondSampling] | SigmondSampling
    ) -> np.ndarray:
        """
        Return all bootstrap/jackknife sample evaluations.

        Args:
            x_values: Input values where to evaluate the model (can have uncertainties)

        Returns:
            Array of shape (n_samples, len(x_values)) containing all evaluations
        """
        # Get all evaluations using the main __call__ method
        result_list, return_single = self._as_result_list(self(x_values))
        if return_single:
            # Single x value - return column vector
            return result_list[0].data.reshape(-1, 1)  # Shape: (n_samples, 1)
        # Multiple x values - stack the data arrays
        return np.column_stack([r.data for r in result_list])  # Shape: (n_samples, len(x_values))

    def __repr__(self):
        if hasattr(self, "params"):
            param_names = list(self.params.obs.name)
            return f"SigmondModelFunc({self.name}, parameters={param_names})"
        return f"SigmondModelFunc({self.name}, parameters not set)"

    def __str__(self):
        if hasattr(self, "params"):
            param_labels = [str(info) for info in self.params.obs]
            param_str = ", ".join(param_labels)
            return f"{self.name}(x; {param_str})"
        return f"{self.name}(x; parameters not set)"


# Convenience functions for common models
def exponential_decay_model(
    sampling_info: SamplingInfo,
    ensemble_info=INDEP_ENSEMBLE,
    latex_str: str = r"A e^{-m{VAR}}",
    independent_var_latex: str = "t",
) -> SigmondModelFunc:
    """Create exponential decay model: A * exp(-m * x)"""

    def exp_func(x, A, m):
        return A * np.exp(-m * x)

    amp = ObservableInfo("amplitude", 0, "n", "re", ensemble_info, r"$A$")
    mass = ObservableInfo("mass", 1, "n", "re", ensemble_info, r"$m$")

    return SigmondModelFunc(
        exp_func, [amp, mass], sampling_info, latex_str, independent_var_latex
    )


def polynomial_model(
    degree: int,
    sampling_info: SamplingInfo,
    ensemble_info=INDEP_ENSEMBLE,
    latex_str: str | None = None,
    independent_var_latex: str = "x",
) -> SigmondModelFunc:
    """Create polynomial model of specified degree"""

    def poly_func(x, *coeffs):
        return np.polyval(coeffs, x)

    param_infos = [
        ObservableInfo(f"coeff_{i}", i, "n", "re", ensemble_info, f"$c_{i}$")
        for i in range(degree + 1)
    ]

    if latex_str is None:
        latex_str = "P({VAR})" if degree > 1 else r"c_0 + c_1 {VAR}"

    return SigmondModelFunc(poly_func, param_infos, sampling_info, latex_str, independent_var_latex)


def gaussian_model(
    sampling_info: SamplingInfo,
    ensemble_info=INDEP_ENSEMBLE,
    latex_str: str = r"A e^{-\frac{({VAR}-\mu)^2}{2\sigma^2}}",
    independent_var_latex: str = "x",
) -> SigmondModelFunc:
    """Create Gaussian model: A * exp(-(x-mu)^2 / (2*sigma^2))"""

    def gauss_func(x, A, mu, sigma):
        return A * np.exp(-((x - mu) ** 2) / (2 * sigma**2))

    amp_info = ObservableInfo("amplitude", 0, "n", "re", ensemble_info, r"$A$")
    mean_info = ObservableInfo("mean", 1, "n", "re", ensemble_info, r"$\mu$")
    sigma_info = ObservableInfo("sigma", 2, "n", "re", ensemble_info, r"$\sigma$")

    return SigmondModelFunc(
        gauss_func,
        [amp_info, mean_info, sigma_info],
        sampling_info,
        latex_str,
        independent_var_latex,
    )
