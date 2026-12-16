"""Sampling fits under the public ``slat`` namespace (same objects).

The names fvspec's fit stage uses: the driver, a model of an independent
variable, parameter specs, the minimizer config and the result type.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._reexport import attach

_NAMES = dict.fromkeys(
    ("CallableXModel", "FitResult", "MinimizerConfig", "ParamSetSpec", "ParamSpec",
     "SamplingFit", "WhiteningTransform", "algorithm_settings"),
    "sigmondsamplings.fitting",
)

if TYPE_CHECKING:
    from sigmondsamplings.fitting import CallableXModel as CallableXModel
    from sigmondsamplings.fitting import FitResult as FitResult
    from sigmondsamplings.fitting import MinimizerConfig as MinimizerConfig
    from sigmondsamplings.fitting import ParamSetSpec as ParamSetSpec
    from sigmondsamplings.fitting import ParamSpec as ParamSpec
    from sigmondsamplings.fitting import SamplingFit as SamplingFit
    from sigmondsamplings.fitting import WhiteningTransform as WhiteningTransform
    from sigmondsamplings.fitting import algorithm_settings as algorithm_settings

__getattr__, __dir__, __all__ = attach(__name__, _NAMES)
