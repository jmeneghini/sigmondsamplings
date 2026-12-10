"""Typed observable keys (observable key design, steps 3 and 4).

Every key here is an immutable, hashable :class:`~.identity.ObservableKey`, so
it carries the :class:`~.identity.EnsembleKey` and never the ensemble
description. A *family* key (a correlator or effective-energy series, a named
series) binds one coordinate through ``.at(...)``, which returns its *point*
key:

* :class:`OperatorKey` is a native operator plus its optional qualification: the
  pivot ref and local mode (a :class:`~.metadata.RotationBinding`) of a rotated
  operator. Two pivots that both name their levels ``ROT 0, 1, ...`` therefore
  produce distinct keys for the same native label.
* :class:`CorrelatorSeriesKey` holds independently qualified sink and source,
  the stored convention (ordered or Hermitian, raw or connected) and the
  represented part; ``.at(t)`` gives a :class:`CorrelatorKey`.
* :class:`VEVKey`, :class:`OverlapKey`, :class:`EffectiveEnergySeriesKey` and
  :class:`NamedSeriesKey` cover the other elements of the correlator path;
  :class:`DerivedSeriesKey` and :class:`PredictionSeriesKey` name arithmetic and
  prediction series; :class:`PointKey` binds one coordinate of any
  non-correlator family, with the point's index, type and represented part.
* :class:`EnergyKey`, :class:`NonInteractingEnergyKey` and
  :class:`MomentumSquaredKey` name energies, and :class:`DerivedKey` a scalar
  arithmetic result (step 4).

The native Sigmond record of a correlator or VEV key is :attr:`native`; the
qualification lives only in Python and in SS metadata.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .identity import EnsembleKey, ObservableKey

if TYPE_CHECKING:
    from .correlators.keys import CorrelatorAtTimeInfo, VEVInfo
    from .correlators.operators import Operator
    from .info import SectorInfo
    from .metadata import RotationBinding


def _check_component(component: str) -> str:
    if component not in ("re", "im"):
        raise ValueError(f"component must be 're' or 'im', got {component!r}")
    return component


def _check_binding(binding) -> None:
    from .metadata import RotationBinding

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
        from .correlators.operators import parse_operator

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
    from .info import SectorInfo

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
        from .correlators.keys import CorrelatorAtTimeInfo, CorrelatorInfo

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
        from .correlators.keys import VEVInfo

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
        from .metadata import RotationBinding

        super().__post_init__()
        if not isinstance(self.level, RotationBinding):
            raise TypeError("an overlap level must be a RotationBinding")

    @property
    def sector_info(self) -> SectorInfo:
        return self.operator.sector_info

    def __str__(self) -> str:
        return f"{'Z2N' if self.normalize else 'Z2'}[{self.operator}, level {self.level.index}]"


@dataclass(frozen=True)
class NamedSeriesKey(ObservableKey):
    """A named family over coordinates: a generic series from a user array.

    ``parent`` is the canonical identity record (JSON) of what the series came
    from, ``coordinates`` the non-time coordinates that select it.
    """

    parent: str
    coordinates: tuple = ()
    sector: Any = None

    def at(self, coord: str, value, **context) -> PointKey:
        return PointKey(self.ensemble, self, coord, value, **context)

    @property
    def sector_info(self):
        from .info import SectorInfo

        return self.sector if self.sector is not None else SectorInfo()


@dataclass(frozen=True)
class DerivedSeriesKey(ObservableKey):
    """A family of arithmetic results along a coordinate.

    ``operands`` are the canonical identities of the operands (constants
    included), in order; time offset and extent are part of the prescription.
    """

    operation: str
    operands: tuple[str, ...]
    sector: Any = None
    time_offset: float | None = 0.0
    time_extent: int | None = None

    def at(self, coord: str, value, **context) -> PointKey:
        return PointKey(self.ensemble, self, coord, value, **context)

    @property
    def sector_info(self):
        from .info import SectorInfo

        return self.sector if self.sector is not None else SectorInfo()


@dataclass(frozen=True)
class PredictionSeriesKey(ObservableKey):
    """A sampled prediction series: the producing run's series ID and its dimension."""

    series_id: str
    dim: str = "time"
    sector: Any = None

    def at(self, value, **context) -> PointKey:
        return PointKey(self.ensemble, self, self.dim, value, **context)

    @property
    def sector_info(self):
        from .info import SectorInfo

        return self.sector if self.sector is not None else SectorInfo()


@dataclass(frozen=True)
class EffectiveEnergySeriesKey(ObservableKey):
    """An effective energy family: source family, algorithm and prescription.

    ``source`` is a :class:`CorrelatorSeriesKey` or a :class:`NamedSeriesKey`.
    A known energy target is an analysis association on the info, not identity.
    """

    source: ObservableKey
    algorithm: str = "forward"
    step: int = 1
    time_extent: int | None = None
    subtract_const: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.source, (CorrelatorSeriesKey, NamedSeriesKey)):
            raise TypeError("an effective energy source must be a series key")
        if self.source.ensemble != self.ensemble:
            raise ValueError("an effective energy and its source must share an ensemble")

    def at(self, time, **context) -> PointKey:
        return PointKey(self.ensemble, self, "time", time, **context)

    @property
    def sector_info(self):
        return self.source.sector_info


@dataclass(frozen=True)
class PointKey(ObservableKey):
    """One value of a non-correlator family at a typed coordinate.

    ``index``, ``op_type`` and ``component`` are the point's own native-style
    context (``component`` is the represented part).
    """

    family: ObservableKey
    coord: str
    value: Any
    index: int = 0
    op_type: str = "n"
    component: str = "re"
    # ``8`` and ``8.0`` are different coordinates; equality would otherwise merge them.
    value_type: str = dataclasses.field(default="", init=False, repr=False)

    def __post_init__(self):
        from .metadata import _scalar

        super().__post_init__()
        if not isinstance(self.family, FAMILY_KEYS):
            raise TypeError("a point key needs a family key")
        if self.family.ensemble != self.ensemble:
            raise ValueError("a point key and its family must share an ensemble")
        if not isinstance(self.coord, str) or not self.coord:
            raise ValueError("coord must be a nonempty string")
        if isinstance(self.family, PredictionSeriesKey) and self.coord != self.family.dim:
            raise ValueError("Prediction coordinate contradicts its series dimension")
        value = _scalar(self.value)
        if value is None:
            raise ValueError("a point's coordinate value must be specified")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "value_type", type(value).__name__)
        object.__setattr__(self, "index", int(self.index))
        _check_component(self.component)

    @property
    def time(self):
        return self.value if self.coord == "time" else None

    @property
    def sector_info(self):
        return self.family.sector_info

    def __str__(self) -> str:
        return f"{type(self.family).__name__}[{self.coord}={self.value}]"


FAMILY_KEYS = (EffectiveEnergySeriesKey, NamedSeriesKey, DerivedSeriesKey, PredictionSeriesKey)


@dataclass(frozen=True)
class DerivedKey(ObservableKey):
    """A scalar arithmetic result: operation, operand identities and point context.

    ``operands`` are, in order, digests of the operands' observable keys and
    the canonical records of constant arguments (the operation's parameters).
    ``contract`` defaults to nonsimple: arithmetic establishes no bin-level
    contract. A result over several ensembles carries their joint key.
    """

    operation: str
    operands: tuple[str, ...]
    sector: Any = None
    index: int = 0
    component: str = "re"
    contract: str = "n"

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.operation, str) or not self.operation:
            raise ValueError("a derived operation must be a nonempty string")
        object.__setattr__(self, "operands", tuple(self.operands))
        object.__setattr__(self, "index", int(self.index))
        _check_component(self.component)

    @property
    def sector_info(self):
        from .info import SectorInfo

        return self.sector if self.sector is not None else SectorInfo()

    def __str__(self) -> str:
        return f"{self.operation}({len(self.operands)} operands) {self.index}"


# ---------------------------------------------------------------------------
# Energies (step 4)
# ---------------------------------------------------------------------------

FRAMES = ("lab", "cm")
"""The reference frames of an energy: the lab frame and the center-of-mass frame."""


def _particles(values, name: str) -> tuple:
    from .energy_levels import Particle

    values = tuple(values)
    if not all(isinstance(value, Particle) for value in values):
        raise TypeError(f"{name} must contain Particle records")
    return values


def _optional_index(value, name: str):
    if value is None:
        return None
    if isinstance(value, bool) or int(value) != value or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return int(value)


@dataclass(frozen=True, kw_only=True)
class _EnergyKeyBase(ObservableKey):
    """Fields shared by every energy key.

    ``sector`` is the momentum-irrep sector, ``mode`` a pivot-local mode
    (``rot_idx``), ``normalization`` the particle whose mass the energy is
    expressed in (``ref_particle``, or ``"ref"`` for a generic reference).
    ``token`` is the native name of a level whose state the other fields do
    not determine (its name is not the canonical one); it is ``None`` otherwise.
    """

    sector: Any
    mode: int | None = None
    normalization: str | None = None
    token: str | None = None
    index: int = 0
    component: str = "re"
    contract: str = "n"

    def __post_init__(self):
        from .info import SectorInfo

        super().__post_init__()
        if not isinstance(self.sector, SectorInfo):
            raise TypeError("an energy sector must be a SectorInfo")
        object.__setattr__(self, "mode", _optional_index(self.mode, "mode"))
        object.__setattr__(self, "index", int(self.index))
        if self.normalization is not None and not isinstance(self.normalization, str):
            raise TypeError("normalization must be a particle name or 'ref'")
        if self.token is not None and (not isinstance(self.token, str) or not self.token):
            raise ValueError("token must be a nonempty native name")
        _check_component(self.component)

    @property
    def sector_info(self):
        return self.sector

    @property
    def rot_idx(self):
        return self.mode

    @property
    def ref_particle(self):
        return self.normalization


@dataclass(frozen=True, kw_only=True)
class EnergyKey(_EnergyKeyBase):
    """An energy level: sector, state, frame, and any shift or normalization.

    The state is a single hadron (``single_hadron`` with ``hadron``), a level
    (``level``, the level index within its sector), a pivot-local ``mode``, or a
    native ``token``. ``frame`` is ``"lab"``, ``"cm"`` or ``None`` when unknown.
    ``shift`` holds the non-interacting reference subtracted from a shifted
    level (``delab``/``decm``); it is empty for an unshifted energy. A
    non-interacting assignment of an unshifted level is not identity.
    """

    frame: str | None = None
    single_hadron: bool = False
    hadron: str | None = None
    level: int | None = None
    shift: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        if self.frame is not None and self.frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES} or None, got {self.frame!r}")
        if type(self.single_hadron) is not bool:
            raise TypeError("single_hadron must be boolean")
        if self.hadron is not None and not self.single_hadron:
            raise ValueError("a hadron names a single-hadron state")
        object.__setattr__(self, "level", _optional_index(self.level, "level"))
        object.__setattr__(self, "shift", _particles(self.shift, "shift"))
        if self.shift and self.frame is None:
            raise ValueError("a shifted energy needs a frame")
        if self.shift and self.single_hadron:
            raise ValueError("a single hadron cannot be a shifted energy")

    @property
    def energy_type(self) -> str | None:
        if self.frame is None:
            return None
        return ("d" if self.shift else "") + "e" + self.frame

    def __str__(self) -> str:
        state = self.hadron if self.single_hadron else self.token or (
            "?" if self.level is None else f"level {self.level}")
        mode = "" if self.mode is None else f" mode {self.mode}"
        return f"{self.energy_type or 'E'}[{state}{mode}] {self.sector.irrep or ''}".rstrip()


@dataclass(frozen=True, kw_only=True)
class NonInteractingEnergyKey(_EnergyKeyBase):
    """A non-interacting energy: its constituent particles and momenta, and frame."""

    particles: tuple
    frame: str = "lab"

    def __post_init__(self):
        super().__post_init__()
        if self.frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, got {self.frame!r}")
        object.__setattr__(self, "particles", _particles(self.particles, "particles"))
        if not self.particles:
            raise ValueError("a non-interacting energy needs its constituents")

    @property
    def energy_type(self) -> str:
        return "e" + self.frame

    def __str__(self) -> str:
        return f"{self.energy_type}[ni {' '.join(str(p) for p in self.particles)}]"


@dataclass(frozen=True, kw_only=True)
class MomentumSquaredKey(_EnergyKeyBase):
    """A ``qcmsq`` value: momentum-squared meaning for a level and its decay channel.

    ``channel`` holds the kinematic inputs (the decay channel's particles).
    """

    level: int | None = None
    channel: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "level", _optional_index(self.level, "level"))
        object.__setattr__(self, "channel", _particles(self.channel, "channel"))

    @property
    def energy_type(self) -> str:
        return "qcmsq"

    def __str__(self) -> str:
        level = "?" if self.level is None else self.level
        return f"qcmsq[level {level}] {self.sector.irrep or ''}".rstrip()


ENERGY_KEYS = (EnergyKey, NonInteractingEnergyKey, MomentumSquaredKey)


def correlator_series_key(ensemble, sink, source, hermitian, subtract_vev, component,
                          sink_rotation=None, source_rotation=None) -> CorrelatorSeriesKey:
    """A correlator series key from native parts and endpoint qualifications."""
    return CorrelatorSeriesKey(EnsembleKey.of(ensemble), OperatorKey(sink, sink_rotation),
                               OperatorKey(source, source_rotation), bool(hermitian),
                               bool(subtract_vev), component)


def on_ensemble(key: ObservableKey, ensemble: EnsembleKey) -> ObservableKey:
    """``key`` and every key nested in it moved to ``ensemble``."""
    changes = {f.name: on_ensemble(getattr(key, f.name), ensemble)
               for f in dataclasses.fields(key)
               if isinstance(getattr(key, f.name), ObservableKey)}
    return dataclasses.replace(key, ensemble=ensemble, **changes)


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
