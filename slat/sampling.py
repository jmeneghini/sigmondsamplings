"""Ensemble, sampling metadata and samplings under the public ``slat`` namespace (same objects)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._reexport import attach

_NAMES = {"EnsembleInfo": "sigmondsamplings.observables.context",
          "SamplingInfo": "sigmondsamplings.observables.context",
          "SigmondSampling": "sigmondsamplings.sampling"}

if TYPE_CHECKING:
    from sigmondsamplings.observables.context import EnsembleInfo as EnsembleInfo
    from sigmondsamplings.observables.context import SamplingInfo as SamplingInfo
    from sigmondsamplings.sampling import SigmondSampling as SigmondSampling

__getattr__, __dir__, __all__ = attach(__name__, _NAMES)
