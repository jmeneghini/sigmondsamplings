"""Small immutable arithmetic descriptors; no live operand graph or sample identity."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from numbers import Integral, Real

import numpy as np

from .observables.context import INDEP_ENSEMBLE, SectorInfo
from .observables.identity import EnsembleKey, canonical, digest
from .observables.info import ComposedInfoView, ObservableInfo, register_obs_kind
from .observables.series import (
    VERSION,
    PointObsInfo,
    _json,
    _version,
    generated_name,
    identity_json,
)


def operand_identifier(info, *, at_time=False):
    """The identity of an arithmetic operand: a digest of its observable key.

    A time-aligned operand drops its time, which belongs to the result, so every
    time of one series shares one derived family. Keys hold the ensemble ID, so
    rebinned copies of an operand give one identifier.
    """
    key = info.key
    if at_time and isinstance(info, PointObsInfo):
        record = dict(family=canonical(key.family), coord=key.coord, index=key.index,
                      op_type=key.op_type, component=key.component)
    elif at_time and hasattr(key, "series") and hasattr(key, "time"):
        record = dict(family=canonical(key.series), index=info.index, op_type=info.op_type)
    else:
        record = dict(key=canonical(key))
    return digest(record)


def constant_record(value):
    """Exact scalar arguments and deterministic numeric-array value fingerprints."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (bool, int)):
        return dict(kind=type(value).__name__, value=value)
    if isinstance(value, float):
        return dict(kind="float", value=value.hex())
    if isinstance(value, complex):
        return dict(kind="complex", real=value.real.hex(), imag=value.imag.hex())
    array = np.asarray(value)
    if array.dtype.kind not in "biufc":
        raise TypeError("Arithmetic constants must be numeric")
    array = np.ascontiguousarray(array)
    return dict(kind="array", shape=list(array.shape), dtype=array.dtype.str,
                fingerprint=hashlib.sha256(array.tobytes()).hexdigest())


def _expression(operation, labels):
    args = [f"({label})" for label in labels]
    symbols = dict(add="+", subtract="-", multiply=r"\,", divide="/", power="^")
    if operation in symbols and len(args) == 2:
        return f"{args[0]}{symbols[operation]}{args[1]}"
    if operation == "negative":
        return "-" + args[0]
    if operation == "positive":
        return "+" + args[0]
    return rf"\mathrm{{{operation}}}" + "(" + ",".join(args) + ")"


@dataclass(frozen=True, eq=False)
class DerivedElement:
    """Ordered operand identifiers and arguments, separate from presentation."""
    operation: str
    operands: tuple[str, ...]
    sector_info: SectorInfo = field(default_factory=SectorInfo)
    labels: tuple[str, ...] = field(default=(), compare=False, hash=False)
    time_offset: float | None = 0.0
    time_extent: int | None = None

    def __post_init__(self):
        if not isinstance(self.operation, str) or not self.operation:
            raise ValueError("Derived operation must be a nonempty string")
        object.__setattr__(self, "operands", tuple(_json(json.loads(item)) for item in self.operands))
        object.__setattr__(self, "labels", tuple(self.labels))
        if not isinstance(self.sector_info, SectorInfo):
            raise TypeError("Derived sector must be a SectorInfo")
        if self.labels and (len(self.labels) != len(self.operands) or
                            any(not isinstance(label, str) for label in self.labels)):
            raise ValueError("Derived operand labels must match the operands")
        if self.time_offset is not None:
            if isinstance(self.time_offset, bool) or not isinstance(self.time_offset, Real) or not math.isfinite(self.time_offset):
                raise ValueError("Derived time offset must be finite or unknown")
            object.__setattr__(self, "time_offset", float(self.time_offset))
        if self.time_extent is not None:
            if isinstance(self.time_extent, bool) or not isinstance(self.time_extent, Integral) or self.time_extent <= 0:
                raise ValueError("Derived time extent must be a positive integer or unknown")
            object.__setattr__(self, "time_extent", int(self.time_extent))

    @property
    def rot_idx(self):
        return None

    def series_key(self, ensemble):
        """The :class:`~.keys.DerivedSeriesKey` of this derivation on ``ensemble``."""
        from .observables.identity import EnsembleKey
        from .observables.keys import DerivedSeriesKey

        return DerivedSeriesKey(EnsembleKey.of(ensemble), self.operation, self.operands,
                                self.sector_info, self.time_offset, self.time_extent)

    @property
    def latex_str(self):
        return _expression(self.operation, self.labels or tuple("?" for _ in self.operands))

    def to_record(self):
        return dict(element_kind="derived", metadata_version=VERSION, operation=self.operation,
                    operands=[json.loads(item) for item in self.operands], sector_info=self.sector_info.to_dict(),
                    time_offset=self.time_offset, time_extent=self.time_extent)

    @classmethod
    def from_record(cls, record):
        _version(record, required=True)
        return cls(record["operation"], tuple(_json(item) for item in record["operands"]),
                   SectorInfo(**record["sector_info"]), time_offset=record.get("time_offset", 0.0),
                   time_extent=record.get("time_extent"))

    def __eq__(self, other):
        return isinstance(other, DerivedElement) and identity_json(self.to_record()) == identity_json(other.to_record())

    def __hash__(self):
        return hash(identity_json(self.to_record()))


for _field in fields(SectorInfo):
    setattr(DerivedElement, _field.name, property(lambda self, name=_field.name: getattr(self.sector_info, name)))
DerivedElement.strangeness = property(lambda self: self.sector_info.S)
DerivedElement.isospin = property(ObservableInfo.isospin.fget)


def _identity_record(info):
    """The record a derived result's storage name is generated from.

    Its context holds the ensemble ID(s), not the description: extents and
    binning are sample context, and a native header cannot always keep them.
    """
    key = info._okey
    return dict(obs_kind="derived", metadata_version=VERSION, derivation=info._association.to_record(),
                context=dict(index=key.index, op_type=key.contract, re_im=key.component,
                             ensemble=list(key.ensemble.members)))


class _DerivedRole:
    """How a composed :class:`ObservableInfo` around a :class:`~.keys.DerivedKey` behaves."""

    obs_kind = "derived"

    @staticmethod
    def validate(info):
        from .observables.keys import DerivedKey

        key, derivation = info._okey, info._association
        if not isinstance(key, DerivedKey):
            raise TypeError("a derived info needs a DerivedKey")
        if not isinstance(derivation, DerivedElement):
            raise TypeError("derivation must be a DerivedElement")
        if (key.operation, key.operands, key.sector) != (derivation.operation, derivation.operands,
                                                         derivation.sector_info):
            raise ValueError("the derivation does not match the key")

    @staticmethod
    def name(info):
        return generated_name("Derived", _identity_record(info))

    @staticmethod
    def sector_info(info):
        return info._association.sector_info

    @staticmethod
    def default_latex(info):
        return info._association.latex_str

    @staticmethod
    def context(info):
        key = info._okey
        return dict(index=key.index, op_type=key.contract, re_im=key.component)

    @staticmethod
    def with_context(info, *, index=None, op_type=None, re_im=None):
        from dataclasses import replace

        changes = dict(index=index, contract=op_type, component=re_im)
        info._rekey(replace(info._okey, **{k: v for k, v in changes.items() if v is not None}))

    @staticmethod
    def on_ensemble(info, ensemble):
        from dataclasses import replace

        current = info._okey.ensemble
        if current.is_joint and not ensemble.is_joint and info.ensemble_info.name == INDEP_ENSEMBLE.name:
            return  # a joint result stays joint while it is described by the placeholder
        if ensemble != current:
            info._rekey(replace(info._okey, ensemble=ensemble))

    extras = dict(derivation=lambda info: info._association, identity_record=_identity_record)

    @staticmethod
    def eq(info, other):
        return (info.ensemble_info == other.ensemble_info
                and identity_json(_identity_record(info)) == identity_json(_identity_record(other)))

    @staticmethod
    def hash(info):
        return hash(identity_json(_identity_record(info)))

    @staticmethod
    def repr(info):
        return f"DerivedObsInfo({info._okey})"

    @staticmethod
    def public(info):
        return ("op_type", "re_im", "ensemble_info")

    @staticmethod
    def to_attrs(info):
        derivation = info._association
        attrs = dict(obs_kind="derived", metadata_version=VERSION, derivation=derivation.to_record(),
                     operand_labels=list(derivation.labels), identity_record=_identity_record(info))
        if info._latex_str is not None:
            attrs["latex_str"] = info._latex_str
        if info._okey.ensemble.is_joint:
            attrs["ensemble_key"] = list(info._okey.ensemble.members)
        return attrs


@register_obs_kind("derived")
class DerivedObsInfo(metaclass=ComposedInfoView):
    """An arithmetic result: an :class:`ObservableInfo` around a :class:`~.keys.DerivedKey`.

    It has source context but no energy or pivot claims. The derivation (with
    operand labels and time conventions) is its analysis association.
    ``ensemble_key`` is the joint key of a result whose operands span ensembles;
    it applies only while the info's description is the ``indep`` placeholder.
    This name is not a subclass: calling it builds an ``ObservableInfo``.
    """

    @staticmethod
    def key_type():
        from .observables.keys import DerivedKey

        return DerivedKey

    @staticmethod
    def create(derivation, *, ensemble_info=INDEP_ENSEMBLE, latex_str=None, ensemble_key=None,
               index=0, op_type="n", re_im="re"):
        from .observables.keys import DerivedKey

        if not isinstance(derivation, DerivedElement):
            raise TypeError("derivation must be a DerivedElement")
        ensemble = EnsembleKey.of(ensemble_info)
        if ensemble_key is not None and ensemble_info.name == INDEP_ENSEMBLE.name:
            joint = EnsembleKey.of(ensemble_key)
            ensemble = joint if joint.is_joint else ensemble
        key = DerivedKey(ensemble, derivation.operation, derivation.operands, derivation.sector_info,
                         index, re_im, op_type)
        return ObservableInfo.of(key, association=derivation, ensemble_info=ensemble_info,
                                 latex_str=latex_str)

    @staticmethod
    def from_attrs(base, attrs):
        from dataclasses import replace
        _version(attrs, required=True)
        derivation = DerivedElement.from_record(attrs["derivation"])
        derivation = replace(derivation, labels=tuple(attrs.get("operand_labels", ())))
        joint = attrs.get("ensemble_key")
        result = DerivedObsInfo(derivation, ensemble_info=base.ensemble_info, latex_str=attrs.get("latex_str"),
                                ensemble_key=None if joint is None else EnsembleKey(tuple(str(m) for m in joint)),
                                index=base.index, op_type=base.op_type, re_im=base.re_im)
        stored = attrs["identity_record"]
        context = dict(stored.get("context", {}))
        if isinstance(context.get("ensemble"), dict):
            # A record written before step 4 embeds the ensemble description, which
            # the file header may not keep: verify the record against itself, its
            # storage name and everything but that description. It re-exports under
            # the new generated name.
            ours = result.identity_record
            ok = (base.name == generated_name("Derived", stored)
                  and context["ensemble"].get("name") == base.ensemble_info.name
                  and identity_json(dict(stored, context=dict(context, ensemble=None)))
                  == identity_json(dict(ours, context=dict(ours["context"], ensemble=None))))
        else:
            ok = result.name == base.name and identity_json(stored) == identity_json(result.identity_record)
        if not ok:
            raise ValueError("Derived storage name or identity record contradicts metadata")
        return result


def _register_derived_role():
    from .observables.info import register_info_role
    from .observables.keys import DerivedKey

    register_info_role(DerivedKey, _DerivedRole)


_register_derived_role()


def arithmetic_info(operation, inputs):
    """One policy for scalar and broadcast-cell ufunc results."""
    infos = [item for item in inputs if isinstance(item, ObservableInfo)]
    sectors = [info.sector_info for info in infos]
    sector = SectorInfo(**{f.name: getattr(sectors[0], f.name) if all(
        getattr(s, f.name) == getattr(sectors[0], f.name) for s in sectors) else None
        for f in fields(SectorInfo)})
    ensemble = infos[0].ensemble_info if all(info.ensemble_info == infos[0].ensemble_info for info in infos) else INDEP_ENSEMBLE
    joint = EnsembleKey.joint(*(info.key.ensemble for info in infos))
    times = [info.time for info in infos if getattr(info, "time", None) is not None]
    at_time = bool(times) and all(time == times[0] for time in times)
    records, labels = [], []
    for item in inputs:
        if isinstance(item, ObservableInfo):
            if at_time and isinstance(item, PointObsInfo):
                label = item._latex_str if item._latex_str is not None else item.element.latex_str
            else:
                label = item.latex_str
            identifier = operand_identifier(item, at_time=at_time)
            records.append(_json(dict(kind="observable", identifier=identifier)))
            labels.append(label)
        else:
            records.append(_json(constant_record(item)))
            labels.append(str(item) if np.ndim(item) == 0 else r"\mathrm{array}")
    timed_infos = [info for info in infos if getattr(info, "time", None) is not None]
    offsets = [getattr(getattr(info, "element", None), "time_offset", 0.0) for info in timed_infos]
    extents = [getattr(getattr(info, "element", None), "time_extent", info.ensemble_info.temporal_extent)
               for info in timed_infos]
    offset = offsets[0] if offsets and all(value == offsets[0] for value in offsets) else (None if offsets else 0.0)
    extent = extents[0] if extents and all(value == extents[0] for value in extents) else None
    element = DerivedElement(operation, tuple(records), sector, tuple(labels), offset, extent)
    if at_time:
        return PointObsInfo.of(element, "time", times[0], ensemble_info=ensemble)
    return DerivedObsInfo(element, ensemble_info=ensemble,
                          ensemble_key=joint if joint.is_joint else None)


def arithmetic_params(inputs):
    """The parameters of an arithmetic ref: each constant argument's record, in order.

    A ``SigmondData`` argument is a placeholder (``None``); its estimate ref is an input.
    """
    from .data import SigmondData

    return dict(arguments=[None if isinstance(item, SigmondData) else constant_record(item)
                           for item in inputs])


def arithmetic_ref(operation, params, refs, selector=None):
    """The estimate ref of an arithmetic result: the operation, input refs and constants.

    The ref never hashes result samples; ``selector`` names a cell of an array result.
    """
    from .observables.identity import derived_ref

    return derived_ref(operation, refs, params, selector)
