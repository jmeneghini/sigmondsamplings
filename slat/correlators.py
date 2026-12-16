"""Correlator matrices, their index and fixed GEVP pivots.

Public ``slat`` names for the implementation shipped by ``sigmondsamplings``
during the pilot; each name is the identical class or function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._reexport import attach

_CORRELATORS = "sigmondsamplings.correlators"
_NAMES = {
    **dict.fromkeys(
        (
            "Channel",
            "CorrelatorIndex",
            "CorrelatorMatrix",
            "CorrelatorMatrixInfo",
            "GenIrrepOperator",
            "Operator",
            "PivotError",
            "PivotSettings",
            "PivotWarning",
            "SinglePivot",
            "Transformation",
            "parse_operator",
            "solve_gevp",
        ),
        _CORRELATORS,
    ),
    "RotationBinding": "sigmondsamplings.observables.series",
}

if TYPE_CHECKING:
    from sigmondsamplings.correlators import (
        Channel as Channel,
    )
    from sigmondsamplings.correlators import (
        CorrelatorIndex as CorrelatorIndex,
    )
    from sigmondsamplings.correlators import (
        CorrelatorMatrix as CorrelatorMatrix,
    )
    from sigmondsamplings.correlators import (
        CorrelatorMatrixInfo as CorrelatorMatrixInfo,
    )
    from sigmondsamplings.correlators import (
        GenIrrepOperator as GenIrrepOperator,
    )
    from sigmondsamplings.correlators import (
        Operator as Operator,
    )
    from sigmondsamplings.correlators import (
        PivotError as PivotError,
    )
    from sigmondsamplings.correlators import (
        PivotSettings as PivotSettings,
    )
    from sigmondsamplings.correlators import (
        PivotWarning as PivotWarning,
    )
    from sigmondsamplings.correlators import (
        SinglePivot as SinglePivot,
    )
    from sigmondsamplings.correlators import (
        Transformation as Transformation,
    )
    from sigmondsamplings.correlators import (
        parse_operator as parse_operator,
    )
    from sigmondsamplings.correlators import (
        solve_gevp as solve_gevp,
    )
    from sigmondsamplings.observables.series import RotationBinding as RotationBinding

__getattr__, __dir__, __all__ = attach(__name__, _NAMES)
