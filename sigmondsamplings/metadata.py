"""Immutable element snapshots and the concrete SS nested metadata codec.

Storage identities are versioned, deterministic records. Labels are presentation
only; metadata equality and hashing never inspect sample buffers.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from numbers import Integral
from typing import TYPE_CHECKING

from .info import INDEP_ENSEMBLE, EnsembleInfo, ObservableInfo, SectorInfo, register_obs_kind

if TYPE_CHECKING:
    from .correlators.keys import CorrelatorInfo

VERSION = 1


def _scalar(value):
    import numpy as np

    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(f"coordinate/metadata value must be a finite JSON scalar, got {value!r}")


def _normalized(value):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("metadata record keys must be strings")
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalized(item) for item in value]
    return _scalar(value)


def _json(value):
    return json.dumps(_normalized(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _typed(value):
    """Preserve numeric types and exact floating values in persistent identity."""
    value = _normalized(value)
    if isinstance(value, dict):
        return ["map", [[key, _typed(value[key])] for key in sorted(value)]]
    if isinstance(value, list):
        return ["list", [_typed(item) for item in value]]
    if isinstance(value, float):
        return ["float", value.hex()]
    if isinstance(value, int) and not isinstance(value, bool):
        return ["int", str(value)]
    if isinstance(value, bool):
        return ["bool", value]
    if value is None:
        return ["null"]
    return ["str", value]


def identity_json(record):
    return _json(_typed(record))


def generated_name(prefix, record):
    return f"{prefix}_ID{hashlib.sha256(identity_json(record).encode('utf-8')).hexdigest()[:32]}"


def _version(record, *, required=False):
    if required and "metadata_version" not in record:
        raise ValueError("Missing metadata version")
    version = record.get("metadata_version", VERSION)
    if type(version) is not int or version != VERSION:
        raise ValueError(f"Unsupported metadata version: {version!r}")


def ensemble_record(ensemble):
    return _normalized(dict(name=ensemble.name, num_measurements=ensemble.num_measurements,
                num_bins=ensemble.num_bins, spatial_extent=ensemble.spatial_extent,
                temporal_extent=ensemble.temporal_extent, num_streams=ensemble.num_streams or 1,
                tweak_info=ensemble.tweak_info))


def observable_record(info):
    attrs = dict(info.to_attrs())
    for label_field in ("latex_str", "element_label", "source_label", "operand_labels", "element_operand_labels", "prediction_label", "prediction_coordinate_label"):
        attrs.pop(label_field, None)
    return dict(name=info.name, index=info.index, op_type=info.op_type, re_im=info.re_im,
                ensemble=ensemble_record(info.ensemble_info), metadata=attrs)


def _ensemble_free(record, ensemble):
    """``record`` with its top-level context ensemble description replaced by the ID.

    Observable keys carry the ensemble ID, never its binning or extents. Operand
    records nested inside a derivation still embed descriptions until the typed
    derived keys replace them.
    """
    context = dict(record.get("context", {}))
    if "ensemble" in context:
        context["ensemble"] = ensemble.name
    return dict(record, context=context)


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


@dataclass(frozen=True)
class RotationBinding:
    pivot_id: str
    index: int

    def __post_init__(self):
        if not isinstance(self.pivot_id, str) or not self.pivot_id:
            raise ValueError("pivot_id must be a nonempty string")
        object.__setattr__(self, "index", _nonnegative(self.index, "rotation index"))

    def to_record(self):
        return {"pivot_id": self.pivot_id, "index": self.index}


def binding_from_record(record):
    return None if record is None else RotationBinding(**record)


@dataclass(frozen=True)
class CorrelatorSource:
    correlator: CorrelatorInfo
    hermitian: bool
    subtract_vev: bool
    re_im: str
    sink_rotation: RotationBinding | None = None
    source_rotation: RotationBinding | None = None

    def __post_init__(self):
        from .correlators.keys import CorrelatorInfo

        if not isinstance(self.correlator, CorrelatorInfo):
            raise TypeError("correlator source requires a frozen CorrelatorInfo")
        if type(self.hermitian) is not bool or type(self.subtract_vev) is not bool:
            raise TypeError("correlator flags must be boolean")
        if self.re_im not in ("re", "im"):
            raise ValueError("source component must be re or im")
        for binding in (self.sink_rotation, self.source_rotation):
            if binding is not None and not isinstance(binding, RotationBinding):
                raise TypeError("rotation bindings must be RotationBinding records")

    @property
    def sector_info(self):
        a, b = self.correlator.sink.channel.to_sector(), self.correlator.source.channel.to_sector()
        return a if a == b else SectorInfo()

    @property
    def rot_idx(self):
        if (self.correlator.sink == self.correlator.source and self.sink_rotation is not None
                and self.sink_rotation == self.source_rotation):
            return self.sink_rotation.index
        return None

    def series_key(self, ensemble):
        """The :class:`~.keys.CorrelatorSeriesKey` this source names on ``ensemble``."""
        from .keys import correlator_series_key

        return correlator_series_key(ensemble, self.correlator.sink, self.correlator.source,
                                     self.hermitian, self.subtract_vev, self.re_im,
                                     self.sink_rotation, self.source_rotation)

    def to_record(self):
        return dict(source_kind="correlator", correlator=self.correlator.to_sigmond(),
                    hermitian=self.hermitian, subtract_vev=self.subtract_vev, re_im=self.re_im,
                    sink_rotation=None if self.sink_rotation is None else self.sink_rotation.to_record(),
                    source_rotation=None if self.source_rotation is None else self.source_rotation.to_record())


@dataclass(frozen=True, eq=False)
class SeriesInfo:
    """A source identity plus named non-time coordinates; no live source object."""
    parent_identity: str
    coordinates: tuple = ()
    sector_info: SectorInfo = field(default_factory=SectorInfo)
    label: str | None = field(default=None, compare=False, hash=False)

    def __post_init__(self):
        # Freeze/normalize nested identities supplied by callers as well.
        object.__setattr__(self, "parent_identity", _json(json.loads(self.parent_identity)))
        coords = tuple((str(name), _scalar(value)) for name, value in self.coordinates)
        if len({name for name, _ in coords}) != len(coords):
            raise ValueError("series coordinate names must be unique")
        object.__setattr__(self, "coordinates", coords)
        if not isinstance(self.sector_info, SectorInfo):
            raise TypeError("series sector_info must be a SectorInfo")
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError("series labels must be strings")

    @property
    def rot_idx(self):
        return None

    def series_key(self, ensemble):
        """The :class:`~.keys.NamedSeriesKey` of this series on ``ensemble``."""
        from .identity import EnsembleKey
        from .keys import NamedSeriesKey

        return NamedSeriesKey(EnsembleKey.of(ensemble), self.parent_identity, self.coordinates,
                              self.sector_info)

    @property
    def latex_str(self):
        return r"\mathrm{series}" if self.label is None else self.label

    def to_record(self):
        return dict(element_kind="series", metadata_version=VERSION,
                    parent_identity=json.loads(self.parent_identity), coordinates=dict(self.coordinates),
                    sector_info=self.sector_info.to_dict())

    def __eq__(self, other):
        return isinstance(other, SeriesInfo) and identity_json(self.to_record()) == identity_json(other.to_record())

    def __hash__(self):
        return hash(identity_json(self.to_record()))


def source_from_record(record):
    _version(record)
    kind = record.get("source_kind")
    if kind == "correlator":
        from .correlators.keys import CorrelatorInfo

        return CorrelatorSource(CorrelatorInfo.from_sigmond(record["correlator"]),
                                record["hermitian"], record["subtract_vev"], record["re_im"],
                                binding_from_record(record.get("sink_rotation")),
                                binding_from_record(record.get("source_rotation")))
    if kind == "series":
        return element_from_record({**record, "element_kind": "series"})
    raise ValueError(f"Unsupported source metadata kind: {kind!r}")


@dataclass(frozen=True)
class EnergyTarget:
    """A known lab-energy target, snapshotted without mutable infos.

    Identity is :attr:`key`, an :class:`~.keys.EnergyKey` that holds only the
    ensemble ID, so targets on rebinned copies of one ensemble are equal. The
    ensemble ``description`` (canonical JSON) rebuilds :attr:`energy` and is
    persisted unchanged, but it is not compared.
    """
    key: object
    description: str | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        from .keys import EnergyKey

        key = self.key
        if not isinstance(key, EnergyKey):
            raise TypeError("an energy target is an EnergyKey")
        if (key.frame != "lab" or key.shift or key.single_hadron or key.level is not None
                or key.token is not None):
            raise ValueError("an energy target is an unshifted lab energy with no level or token")
        if self.description is not None:
            record = json.loads(self.description)
            if record.get("name") != key.ensemble.id:
                raise ValueError("target ensemble description names another ensemble")
            object.__setattr__(self, "description", _json(record))

    @classmethod
    def of(cls, sector_info, ensemble, rot_idx=None, ref_particle=None):
        """The target for ``sector_info`` on ``ensemble`` (an ``EnsembleInfo``, ID or key)."""
        from .identity import EnsembleKey
        from .keys import EnergyKey

        if not isinstance(sector_info, SectorInfo):
            raise TypeError("target sector_info must be a SectorInfo")
        if rot_idx is not None:
            rot_idx = _nonnegative(rot_idx, "rot_idx")
        if ref_particle is not None and not isinstance(ref_particle, str):
            raise TypeError("target ref_particle must be a string")
        description = _json(ensemble_record(ensemble)) if isinstance(ensemble, EnsembleInfo) else None
        return cls(EnergyKey(EnsembleKey.of(ensemble), sector=sector_info, frame="lab", mode=rot_idx,
                             normalization=ref_particle), description)

    @classmethod
    def from_energy(cls, info):
        return cls.of(info.sector_info, info.ensemble_info, info.rot_idx, info.ref_particle)

    @classmethod
    def from_record(cls, record):
        _version(record)
        ensemble = record["ensemble"]
        if isinstance(ensemble, str):
            ensemble = dict(name=ensemble)
        target = cls.of(SectorInfo(**record["sector_info"]), ensemble["name"], record.get("rot_idx"),
                        record.get("ref_particle"))
        description = _json(ensemble) if set(ensemble) != {"name"} else None
        return cls(target.key, description)

    @property
    def sector_info(self):
        return self.key.sector

    @property
    def rot_idx(self):
        return self.key.mode

    @property
    def ref_particle(self):
        return self.key.normalization

    @property
    def ensemble_identity(self):
        """The ensemble description JSON (legacy accessor); ``None`` when unknown."""
        return self.description

    @property
    def energy(self):
        from .energy_levels import EnergyObsInfo

        if self.description is None:
            raise ValueError(f"target {self.key} has no ensemble description to rebuild an energy from")
        return EnergyObsInfo(sector_info=self.sector_info,
                             name="effective_energy_target" if self.sector_info.psq is None or self.sector_info.irrep is None else None,
                             ensemble_info=EnsembleInfo(**json.loads(self.description)),
                             energy_type="elab", rot_idx=self.rot_idx, ref_particle=self.ref_particle)

    def to_record(self):
        ensemble = self.key.ensemble.id if self.description is None else json.loads(self.description)
        return dict(sector_info=self.sector_info.to_dict(), ensemble=ensemble, rot_idx=self.rot_idx,
                    ref_particle=self.ref_particle)


@dataclass(frozen=True)
class EffectiveEnergyInfo:
    source: CorrelatorSource | SeriesInfo
    kind: str = "forward"
    step: int = 1
    time_extent: int | None = None
    subtract_const: float = 0.0
    target: EnergyTarget | None = None

    def __post_init__(self):
        from .correlators.effective import effective_time_offset

        if not isinstance(self.source, (CorrelatorSource, SeriesInfo)):
            raise TypeError("effective-energy source must be an immutable source snapshot")
        effective_time_offset(self.kind, self.step)
        step = _nonnegative(self.step, "step")
        if step == 0:
            raise ValueError("step must be positive")
        object.__setattr__(self, "step", step)
        if self.time_extent is not None:
            extent = _nonnegative(self.time_extent, "time_extent")
            if extent == 0:
                raise ValueError("time_extent must be positive")
            object.__setattr__(self, "time_extent", extent)
        const = float(self.subtract_const)
        if not math.isfinite(const):
            raise ValueError("subtract_const must be finite")
        object.__setattr__(self, "subtract_const", const)
        if self.target is not None and not isinstance(self.target, EnergyTarget):
            raise TypeError("target must be an immutable EnergyTarget")

    @property
    def sector_info(self):
        return self.source.sector_info

    @property
    def rot_idx(self):
        return self.source.rot_idx

    @property
    def energy(self):
        return None if self.target is None else self.target.energy

    def series_key(self, ensemble):
        """The :class:`~.keys.EffectiveEnergySeriesKey` on ``ensemble``; ``target`` is not identity."""
        from .identity import EnsembleKey
        from .keys import EffectiveEnergySeriesKey

        return EffectiveEnergySeriesKey(EnsembleKey.of(ensemble), self.source.series_key(ensemble),
                                        self.kind, self.step, self.time_extent, self.subtract_const)

    @property
    def time_offset(self):
        from .correlators.effective import effective_time_offset

        return effective_time_offset(self.kind, self.step)

    @property
    def latex_str(self):
        from .labels import effective_energy_label

        return effective_energy_label(rot_idx=self.rot_idx,
                                      ref_particle=None if self.target is None else self.target.ref_particle)

    def to_record(self):
        source = self.source.to_record()
        if isinstance(self.source, SeriesInfo):
            source = {**source, "source_kind": "series"}
            source.pop("element_kind")
        record = dict(element_kind="effective_energy", metadata_version=VERSION,
                    sector_info=self.sector_info.to_dict(), source=source, kind=self.kind,
                    step=self.step, time_extent=self.time_extent, subtract_const=self.subtract_const,
                    target=None if self.target is None else self.target.to_record())
        if isinstance(self.source, SeriesInfo):
            # The generic source already owns its explicitly supplied sector.
            record.pop("sector_info")
        return record


def element_from_record(record):
    _version(record)
    kind = record.get("element_kind")
    if kind == "derived":
        from .arithmetic import DerivedElement
        return DerivedElement.from_record(record)
    if kind == "prediction":
        from .predictions import PredictionSeriesInfo
        return PredictionSeriesInfo.from_record(record)
    if kind == "series":
        return SeriesInfo(_json(record["parent_identity"]), tuple(record.get("coordinates", {}).items()),
                          SectorInfo(**record.get("sector_info", {})))
    if kind == "effective_energy":
        target = record.get("target")
        target = None if target is None else EnergyTarget.from_record(target)
        element = EffectiveEnergyInfo(source_from_record(record["source"]), record["kind"],
                                      record["step"], record.get("time_extent"), record["subtract_const"], target)
        if "sector_info" in record and SectorInfo(**record["sector_info"]) != element.sector_info:
            raise ValueError("Effective-energy sector annotation contradicts its source")
        return element
    raise ValueError(f"Unsupported element metadata kind: {kind!r}")


def _prefix(family):
    from .keys import EffectiveEnergySeriesKey

    return "EffEn" if isinstance(family, EffectiveEnergySeriesKey) else "At"


def _labeled_element(element, attrs):
    """``element`` with the presentation labels stored beside its record."""
    from dataclasses import replace

    from .arithmetic import DerivedElement
    from .predictions import PredictionSeriesInfo

    if isinstance(element, DerivedElement):
        return replace(element, labels=tuple(attrs.get("element_operand_labels", ())))
    if isinstance(element, PredictionSeriesInfo):
        return replace(element, label=attrs.get("prediction_label"),
                       coordinate_label=attrs.get("prediction_coordinate_label"))
    if isinstance(element, SeriesInfo) and attrs.get("element_label") is not None:
        return replace(element, label=attrs["element_label"])
    if (isinstance(element, EffectiveEnergyInfo) and isinstance(element.source, SeriesInfo)
            and attrs.get("source_label") is not None):
        return replace(element, source=replace(element.source, label=attrs["source_label"]))
    return element


def _element_labels(element):
    from .arithmetic import DerivedElement
    from .predictions import PredictionSeriesInfo

    attrs = {}
    if isinstance(element, DerivedElement):
        attrs["element_operand_labels"] = list(element.labels)
    if isinstance(element, PredictionSeriesInfo):
        if element.label is not None:
            attrs["prediction_label"] = element.label
        if element.coordinate_label is not None:
            attrs["prediction_coordinate_label"] = element.coordinate_label
    if isinstance(element, SeriesInfo) and element.label is not None:
        attrs["element_label"] = element.label
    if (isinstance(element, EffectiveEnergyInfo) and isinstance(element.source, SeriesInfo)
            and element.source.label is not None):
        attrs["source_label"] = element.source.label
    return attrs


def _family_elements():
    from .arithmetic import DerivedElement
    from .predictions import PredictionSeriesInfo

    return (EffectiveEnergyInfo, SeriesInfo, DerivedElement, PredictionSeriesInfo)


@register_obs_kind("point", "at")
class PointObsInfo(ObservableInfo):
    """One point of a family, identified by its :class:`~.keys.PointKey`.

    The key comes from the family's ``.at()``: the family key (an effective
    energy, a generic or derived series, or a prediction series), the bound
    coordinate and value, and the point's index, type and represented part.
    The family's descriptor (``element``) rides along as an analysis
    association: it holds what is not identity, such as an effective energy's
    known target and the presentation labels. It must name the key's family.

    ``PointObsInfo.of(element, coord, value, ...)`` builds both from a
    descriptor. Records written as obs kind ``"at"`` (metadata version 1) still
    load; they are verified against their stored identity record and storage
    name, and get the point key's generated name.
    """

    def __init__(self, key, *, element, ensemble_info=INDEP_ENSEMBLE, latex_str=None):
        from .identity import EnsembleKey
        from .keys import PointKey

        if not isinstance(key, PointKey):
            raise TypeError("a PointObsInfo needs a PointKey")
        if not isinstance(element, _family_elements()):
            raise TypeError("a PointObsInfo needs a registered immutable element")
        if EnsembleKey.of(ensemble_info) != key.ensemble:
            raise ValueError("the sample context's ensemble differs from the key's")
        if element.series_key(ensemble_info) != key.family:
            raise ValueError("the element does not name the key's family")
        self.__dict__.update(_key=key, _element=element, _ensemble_info=ensemble_info,
                             _latex_str=latex_str)

    @classmethod
    def of(cls, element, coord, value, *, ensemble_info=INDEP_ENSEMBLE, index=0, op_type="n",
           re_im="re", latex_str=None):
        """The point of ``element``'s family at ``coord=value``."""
        if not isinstance(element, _family_elements()):
            raise TypeError("a PointObsInfo needs a registered immutable element")
        if not isinstance(coord, str) or not coord:
            raise ValueError("coord must be a nonempty string")
        from .keys import PointKey

        family = element.series_key(ensemble_info)
        key = PointKey(family.ensemble, family, coord, value, index, op_type, re_im)
        return cls(key, element=element, ensemble_info=ensemble_info, latex_str=latex_str)

    # -- identity --------------------------------------------------------------

    @property
    def key(self):
        return self._key

    def _rekey(self, **changes):
        from dataclasses import replace

        self.__dict__["_key"] = replace(self._key, **changes)

    @property
    def name(self):
        from .identity import canonical

        return generated_name(_prefix(self._key.family), canonical(self._key))

    @name.setter
    def name(self, value):
        if value != "" and value != self.name:
            raise ValueError("point names are generated from their keys")

    @property
    def index(self):
        return self._key.index

    @index.setter
    def index(self, value):
        self._rekey(index=int(value))

    @property
    def op_type(self):
        return self._key.op_type

    @op_type.setter
    def op_type(self, value):
        self._rekey(op_type=value)

    @property
    def re_im(self):
        return self._key.component

    @re_im.setter
    def re_im(self, value):
        self._rekey(component=value)

    @property
    def ensemble_info(self):
        return self._ensemble_info

    @ensemble_info.setter
    def ensemble_info(self, value):
        from .identity import EnsembleKey
        from .keys import on_ensemble

        self.__dict__["_ensemble_info"] = value
        ensemble = EnsembleKey.of(value)
        if ensemble != self._key.ensemble:
            self.__dict__["_key"] = on_ensemble(self._key, ensemble)

    # -- family and coordinate -------------------------------------------------

    @property
    def element(self):
        return self._element

    @property
    def coord(self):
        return self._key.coord

    @property
    def value(self):
        return self._key.value

    @property
    def time(self):
        return self._key.time

    @property
    def sector_info(self):
        return self._element.sector_info

    @property
    def rot_idx(self):
        return self._element.rot_idx

    @property
    def latex_str(self):
        if self._latex_str is not None:
            return self._latex_str
        from .labels import coordinate_label

        return coordinate_label(self._element.latex_str, self.value)

    @latex_str.setter
    def latex_str(self, value):
        self.__dict__["_latex_str"] = value

    def __eq__(self, other):
        return (isinstance(other, PointObsInfo) and self._key == other._key
                and self._ensemble_info == other._ensemble_info)

    def __hash__(self):
        return hash(self._key)

    def __repr__(self):
        return f"PointObsInfo({self._key})"

    # -- persistence -----------------------------------------------------------

    def to_attrs(self):
        from .identity import digest

        attrs = dict(obs_kind=self.obs_kind, metadata_version=VERSION, coord=self.coord,
                     value=self.value, element=self._element.to_record(), point_key=digest(self._key))
        if self._latex_str is not None:
            attrs["latex_str"] = self._latex_str
        attrs.update(_element_labels(self._element))
        return attrs

    def public_attributes(self):
        return dict(super().public_attributes(), op_type=self.op_type, re_im=self.re_im,
                    ensemble_info=self.ensemble_info, coord=self.coord, value=self.value,
                    time=self.time)

    @classmethod
    def from_attrs(cls, base, attrs):
        from .identity import digest

        legacy = attrs.get("obs_kind") == "at"
        _version(attrs, required=True)
        element = _labeled_element(element_from_record(attrs["element"]), attrs)
        result = cls.of(element, attrs["coord"], attrs["value"], ensemble_info=base.ensemble_info,
                        index=base.index, op_type=base.op_type, re_im=base.re_im,
                        latex_str=attrs.get("latex_str"))
        if legacy:
            record = dict(obs_kind="at", metadata_version=VERSION, coord=result.coord,
                          value=result.value, element=element.to_record(),
                          context=dict(index=base.index, op_type=base.op_type, re_im=base.re_im,
                                       ensemble=ensemble_record(base.ensemble_info)))
            if "identity_record" in attrs and identity_json(attrs["identity_record"]) != identity_json(record):
                raise ValueError("At metadata identity record contradicts its fields or ensemble context")
            if generated_name(_prefix(result.key.family), record) != base.name:
                raise ValueError("Generated at-coordinate storage name contradicts its identity record")
            return result
        if attrs.get("point_key") != digest(result.key):
            raise ValueError("Point metadata identity (key) contradicts its fields or ensemble")
        if result.name != base.name:
            raise ValueError("Point storage name contradicts its identity key")
        return result


def series_parent_record(info):
    """The identity record of the array or observable a generic series comes from.

    Like :func:`observable_record` but naming the ensemble by its ID, so a
    rebinned copy names the same series.
    """
    return dict(observable_record(info), ensemble=info.ensemble_info.name)


def source_elements(data):
    """Validate source metadata along time and return one snapshot per other position.

    A point of a generic series (a placeholder cell of a user array) has that
    series as its source; a point of any other family is wrapped as a series of
    its element over the non-time coordinates.
    """
    import numpy as np
    from .correlators.observables import CorrelatorObsInfo

    axis = data.dims.index("time")
    dims = tuple(dim for dim in data.dims if dim != "time")
    shape = tuple(data.shape[data.dims.index(dim)] for dim in dims)
    infos = np.moveaxis(data.infos, axis, -1)
    if not infos.shape[-1]:
        raise ValueError("empty time axis has no element metadata")
    output = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        coords = tuple((dim, _scalar(data.coords[dim][i]) if dim in data.coords else i)
                       for dim, i in zip(dims, idx))
        established = None
        context = None
        for t, info in enumerate(infos[idx]):
            if isinstance(info, PointObsInfo) and info.coord != "time":
                raise ValueError("at-coordinate metadata does not describe the time axis")
            cell_context = identity_json(dict(index=info.index, op_type=info.op_type, re_im=info.re_im,
                                             ensemble=ensemble_record(info.ensemble_info)))
            if isinstance(info, CorrelatorObsInfo):
                if info.native_key is None:
                    raise ValueError(f"cannot establish source from opaque correlator key: {info.key_error}")
                source = CorrelatorSource(info.element, info.hermitian, info.subtract_vev, info.re_im,
                                          info.sink_rotation, info.source_rotation)
            elif isinstance(info, PointObsInfo) and isinstance(info.element, SeriesInfo):
                source = info.element
            else:
                record = info.element.to_record() if isinstance(info, PointObsInfo) else observable_record(info)
                source = SeriesInfo(_json(record), coords, info.sector_info, info.latex_str)
            if hasattr(info, "time") and info.time is not None and info.time != data.coords["time"][t]:
                raise ValueError("cell time metadata disagrees with time coordinates")
            if established is None:
                established, context = source, cell_context
            elif identity_json(source.to_record()) != identity_json(established.to_record()) or context != cell_context:
                raise ValueError(f"inconsistent source element/context along time at {dict(coords)}")
        output[idx] = established
    return output


def _sector_view(name):
    return property(lambda info: getattr(info.sector_info, name))


# A small structural convention, without an element inheritance hierarchy.
for _record_type in (CorrelatorSource, SeriesInfo, EffectiveEnergyInfo, EnergyTarget):
    for _sector_field in fields(SectorInfo):
        setattr(_record_type, _sector_field.name, _sector_view(_sector_field.name))
    _record_type.strangeness = _sector_view("S")
    _record_type.isospin = property(ObservableInfo.isospin.fget)
