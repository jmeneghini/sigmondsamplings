"""Ensemble and sampling metadata under the public ``slat`` namespace (same objects)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._reexport import attach

_NAMES = dict.fromkeys(("EnsembleInfo", "SamplingInfo"), "sigmondsamplings.observables.context")

if TYPE_CHECKING:
    from sigmondsamplings.observables.context import EnsembleInfo as EnsembleInfo
    from sigmondsamplings.observables.context import SamplingInfo as SamplingInfo

__getattr__, __dir__, __all__ = attach(__name__, _NAMES)
