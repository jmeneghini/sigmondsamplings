"""Energy-level observables under the public ``slat`` namespace (same objects).

The names a spectroscopy export needs: the energy observable info, its sector,
and the energy collection consumers such as kbfit read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._reexport import attach

_NAMES = {"EnergyObsInfo": "sigmondsamplings.energy.levels",
          "SectorInfo": "sigmondsamplings.observables.context",
          "SingleEnsembleEnergyCollection": "sigmondsamplings.energy.collection"}

if TYPE_CHECKING:
    from sigmondsamplings.energy.collection import (
        SingleEnsembleEnergyCollection as SingleEnsembleEnergyCollection,
    )
    from sigmondsamplings.energy.levels import EnergyObsInfo as EnergyObsInfo
    from sigmondsamplings.observables.context import SectorInfo as SectorInfo

__getattr__, __dir__, __all__ = attach(__name__, _NAMES)
