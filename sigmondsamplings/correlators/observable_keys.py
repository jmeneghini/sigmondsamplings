"""Scientific keys for correlators, VEVs and pivot overlaps.

The keys describe an observable on an ensemble. Operator endpoints can also
carry the pivot that defines their rotation. Native descriptors live in
:mod:`.native_keys` and are available through the correlator and VEV keys'
``native`` properties.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..observables.identity import EnsembleKey, ObservableKey, _check_component

if TYPE_CHECKING:
    from ..observables.context import SectorInfo
    from ..observables.series import RotationBinding
    from .native_keys import CorrelatorAtTimeInfo, VEVInfo
    from .operators import Operator


def _check_binding(binding) -> None:
    from ..observables.series import RotationBinding

    if binding is not None and not isinstance(binding, RotationBinding):
        raise TypeError("a qualification must be a RotationBinding or None")


@dataclass(frozen=True)
class OperatorKey:
    """A native operator, optionally qualified by the pivot that defines it.

    ``rotation`` is the pivot ref and local mode index of a rotated operator.
    Operator keys carry no ensemble: an unqualified operator is a definition,
    and a qualified one is ensemble-specific through its pivot ref.
    """

    operator: Operator
    rotation: RotationBinding | None = None

    def __post_init__(self):
        from .operators import parse_operator

        if isinstance(self.operator, str):
            object.__setattr__(self, "operator", parse_operator(self.operator))
        _check_binding(self.rotation)

    @property
    def sector_info(self) -> SectorInfo:
        return self.operator.channel.to_sector()

    @property
    def coordinate(self) -> str:
        return self.operator.coordinate

    def __str__(self) -> str:
        if self.rotation is None:
            return self.coordinate
        return f"{self.coordinate} @ pivot {self.rotation.pivot_id[:8]}"


def _summary(sink: OperatorKey, source: OperatorKey) -> SectorInfo:
    from ..observables.context import SectorInfo

    a, b = sink.sector_info, source.sector_info
    return a if a == b else SectorInfo()


@dataclass(frozen=True)
class CorrelatorSeriesKey(ObservableKey):
    """A correlator family over source time.

    ``hermitian`` and ``subtract_vev`` are the stored convention; ``component``
    the represented part. ``sink`` and ``source`` are qualified independently.
    """

    sink: OperatorKey
    source: OperatorKey
    hermitian: bool = False
    subtract_vev: bool = False
    component: str = "re"

    def __post_init__(self):
        super().__post_init__()
        if type(self.hermitian) is not bool or type(self.subtract_vev) is not bool:
            raise TypeError("correlator flags must be boolean")
        _check_component(self.component)

    def at(self, time: int) -> CorrelatorKey:
        """The point key at source time ``time``."""
        return CorrelatorKey(self.ensemble, self, time)

    @property
    def sector_info(self) -> SectorInfo:
        """Fields known and equal at both endpoints."""
        return _summary(self.sink, self.source)

    @property
    def is_qualified(self) -> bool:
        return self.sink.rotation is not None or self.source.rotation is not None

    def __str__(self) -> str:
        flags = "".join((" HermMat" if self.hermitian else "", " SubVEV" if self.subtract_vev else ""))
        return f"C[{self.sink} | {self.source}]{flags} {self.component}"


@dataclass(frozen=True)
class CorrelatorKey(ObservableKey):
    """One correlator at source time ``time``; build it with :meth:`CorrelatorSeriesKey.at`."""

    series: CorrelatorSeriesKey
    time: int

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.series, CorrelatorSeriesKey):
            raise TypeError("series must be a CorrelatorSeriesKey")
        if self.series.ensemble != self.ensemble:
            raise ValueError("a point key and its series must share an ensemble")
        if isinstance(self.time, bool) or int(self.time) != self.time:
            raise ValueError(f"source time must be an integer, got {self.time!r}")
        object.__setattr__(self, "time", int(self.time))

    def __getattr__(self, name: str) -> Any:
        # Delegate series facets (sink, source, flags, component, sector_info).
        if name.startswith("__") or name in ("series", "time", "ensemble"):
            raise AttributeError(name)
        return getattr(self.series, name)

    @property
    def native(self) -> CorrelatorAtTimeInfo:
        """The native ``<CorrT>`` record (without qualification or component)."""
        from .native_keys import CorrelatorAtTimeInfo, CorrelatorInfo

        s = self.series
        return CorrelatorAtTimeInfo(CorrelatorInfo(s.sink.operator, s.source.operator), self.time,
                                    s.hermitian, s.subtract_vev)

    def __str__(self) -> str:
        return f"{self.series} t={self.time}"


@dataclass(frozen=True)
class VEVKey(ObservableKey):
    """The vacuum expectation value of a (possibly qualified) operator."""

    operator: OperatorKey
    component: str = "re"

    def __post_init__(self):
        super().__post_init__()
        _check_component(self.component)

    @property
    def sector_info(self) -> SectorInfo:
        return self.operator.sector_info

    @property
    def native(self) -> VEVInfo:
        from .native_keys import VEVInfo

        return VEVInfo(self.operator.operator)

    def __str__(self) -> str:
        return f"<{self.operator}> {self.component}"


@dataclass(frozen=True)
class OverlapKey(ObservableKey):
    """A single-pivot overlap ``|Z|^2`` (``Z2``) or its row-normalized form (``Z2N``).

    ``level`` is the pivot ref and rotated level; the pivot ref fixes the solve
    times, so they are not part of the key.
    """

    operator: OperatorKey
    level: RotationBinding
    normalize: bool = False

    def __post_init__(self):
        from ..observables.series import RotationBinding

        super().__post_init__()
        if not isinstance(self.level, RotationBinding):
            raise TypeError("an overlap level must be a RotationBinding")

    @property
    def sector_info(self) -> SectorInfo:
        return self.operator.sector_info

    def __str__(self) -> str:
        return f"{'Z2N' if self.normalize else 'Z2'}[{self.operator}, level {self.level.index}]"


def correlator_series_key(ensemble, sink, source, hermitian, subtract_vev, component,
                          sink_rotation=None, source_rotation=None) -> CorrelatorSeriesKey:
    """A correlator series key from native parts and endpoint qualifications."""
    return CorrelatorSeriesKey(EnsembleKey.of(ensemble), OperatorKey(sink, sink_rotation),
                               OperatorKey(source, source_rotation), bool(hermitian),
                               bool(subtract_vev), component)


def unqualified(key: ObservableKey) -> ObservableKey:
    """``key`` with every operator qualification removed (its native-label projection)."""
    if isinstance(key, OperatorKey):
        return OperatorKey(key.operator)
    if not dataclasses.is_dataclass(key):
        return key
    changes = {f.name: unqualified(getattr(key, f.name)) for f in dataclasses.fields(key)
               if isinstance(getattr(key, f.name), (OperatorKey, ObservableKey))
               and f.name != "ensemble"}
    return dataclasses.replace(key, **changes) if changes else key
