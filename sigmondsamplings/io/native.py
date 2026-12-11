"""Canonical Sigmond record keys: the one native codec for reads and writes.

Step 2 of ``docs/observable_key_design_handoff.md``. Every path that touches a
Sigmond record key goes through here: the eager and lazy HDF5 readers, the
fstream (``sigmond_query``) reader and :class:`~.writer.SigmondWriter`.

:class:`NativeObservableKey` is one ``MCObsInfo`` record key, canonicalized the
way Sigmond's ``MCObsInfo`` constructor reads it (``observables/mcobs_info.cc``):

* wrappers ``<MCObservable>``, ``<MCObsInfo>`` and ``<MCObs>`` are aliases;
* ``<Arg>`` accepts ``Re``/``RealPart`` and ``Im``/``ImaginaryPart`` and
  defaults to the real part;
* named (secondary) keys come as ``<Info>name [index [s|n [re|im]]]</Info>``
  (defaults ``0 n re``; ``<Arg>`` is ignored, as in Sigmond) or as the long
  ``<ObsName>``/``<Index>``/``<Simple/>`` form;
* correlators come as short ``<CorrT>`` or long ``<Correlator>`` /
  ``<CorrelatorInfo>`` with short operator tags; ``SubVEV`` makes them
  nonsimple. ``<VEV>`` and ``<Vacuum/>`` are primary and simple.

Equal keys are the same native record, so two spellings of one record are
caught as duplicates. Primary/secondary and simple/nonsimple are kept
independently. A known key that fails to parse becomes an *opaque* key carrying
its diagnostic (or raises, for a strict read); long-form operator tags are not
decoded yet and stay opaque.

:func:`pair_components` is the one Re/Im pairing routine: rows pair only when
their keys agree on everything but the component, duplicates are reported with
their locators, and their metadata must agree.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ..correlators.native_keys import CorrelatorAtTimeInfo, CorrelatorInfo, VEVInfo
from ..correlators.operators import OPERATOR_TAGS, operator_from_xml

logger = logging.getLogger(__name__)

Component = Literal["re", "im"]
Kind = Literal["named", "correlator", "vev", "vacuum", "opaque"]

WRAPPER_TAGS = ("MCObservable", "MCObsInfo", "MCObs")
_RE_ARGS = ("re", "realpart")
_IM_ARGS = ("im", "imaginarypart")
_CORRELATOR_TAGS = ("Correlator", "CorrelatorInfo")
_KNOWN_TAGS = ("Info", "ObsName", "VEV", "CorrT", *_CORRELATOR_TAGS, "Vacuum")

# Names Sigmond's MCObsInfo::encode rejects for a named observable.
RESERVED_NAMES = frozenset((
    "RealPart", "ImaginaryPart", "HermMat", "SubtractVEV", "HermitianMatrix", "Arg", "Info",
    "Time", "TimeIndex", "Corr", "CorrT", "Correlator", "CorrelatorInfo", "MCObsInfo",
    "MCObservable", "MCObs", "Operator", "OperatorInfo", "SubVEV",
))
MAX_NAME_LENGTH = 64
MIN_NAME_LENGTH = 3
MAX_INDEX = (1 << 29) - 1  # icode[0] keeps 3 bits for component, simplicity, category


class NativeKeyError(ValueError):
    """A record key that is not a Sigmond ``MCObsInfo`` key at all, or (strict) malformed."""


def _component(value: str) -> Component:
    value = value.strip().lower()
    if value in _RE_ARGS:
        return "re"
    if value in _IM_ARGS:
        return "im"
    raise ValueError(f"invalid <Arg> {value!r}; expected Re, RealPart, Im or ImaginaryPart")


def _xml(element: ET.Element) -> str:
    element = _detached(element)
    return ET.tostring(element, encoding="unicode")


def _detached(element: ET.Element) -> ET.Element:
    copy = ET.Element(element.tag, element.attrib)
    copy.text = element.text
    copy.extend(list(element))
    return copy


@dataclass(frozen=True)
class NativeObservableKey:
    """One canonical Sigmond ``MCObsInfo`` record key.

    ``kind`` is ``named`` (secondary), ``correlator``, ``vev`` or ``vacuum``
    (primary), or ``opaque`` for a key that could not be decoded. ``simple``
    is Sigmond's estimation contract (``None`` when unknown, for opaque keys).
    ``error`` explains an opaque key and is not part of equality.
    """

    kind: Kind
    component: Component = "re"
    simple: bool | None = None
    name: str | None = None
    index: int = 0
    primary: CorrelatorAtTimeInfo | VEVInfo | None = None
    body: str | None = None
    error: str | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.component not in ("re", "im"):
            raise ValueError(f"component must be 're' or 'im', got {self.component!r}")
        if self.kind == "named":
            if not isinstance(self.name, str) or not self.name or any(c.isspace() for c in self.name):
                raise ValueError(f"a named key needs a nonempty name without blanks, got {self.name!r}")
            if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
                raise ValueError(f"a named key needs a nonnegative integer index, got {self.index!r}")
            object.__setattr__(self, "simple", bool(self.simple))
        elif self.kind == "correlator":
            if not isinstance(self.primary, CorrelatorAtTimeInfo):
                raise TypeError("a correlator key needs a CorrelatorAtTimeInfo")
            object.__setattr__(self, "simple", not self.primary.subtract_vev)
        elif self.kind == "vev":
            if not isinstance(self.primary, VEVInfo):
                raise TypeError("a VEV key needs a VEVInfo")
            object.__setattr__(self, "simple", True)
        elif self.kind == "vacuum":
            object.__setattr__(self, "simple", True)
            object.__setattr__(self, "component", "re")
        elif self.kind == "opaque":
            if not isinstance(self.body, str) or not self.body.startswith("<"):
                raise ValueError("an opaque key needs its XML body")
        else:
            raise ValueError(f"unknown native key kind {self.kind!r}")

    # -- constructors -------------------------------------------------------

    @classmethod
    def named(cls, name: str, index: int = 0, simple: bool = False,
              component: Component = "re") -> NativeObservableKey:
        return cls("named", component, simple, name=name, index=int(index))

    @classmethod
    def correlator(cls, key: CorrelatorAtTimeInfo, component: Component = "re") -> NativeObservableKey:
        return cls("correlator", component, primary=key)

    @classmethod
    def vev(cls, key: VEVInfo, component: Component = "re") -> NativeObservableKey:
        return cls("vev", component, primary=key)

    @classmethod
    def vacuum(cls) -> NativeObservableKey:
        return cls("vacuum")

    @classmethod
    def opaque(cls, body: str, component: Component = "re", simple: bool | None = None,
               error: str | None = None) -> NativeObservableKey:
        return cls("opaque", component, simple, body=body, error=error)

    # -- classification -----------------------------------------------------

    @property
    def is_primary(self) -> bool | None:
        """Sigmond's primary (VEV, correlator, vacuum) versus secondary (named) category."""
        if self.kind == "opaque":
            return None
        return self.kind != "named"

    @property
    def op_type(self) -> str:
        """The native ``s``/``n`` simplicity letter (``n`` when unknown)."""
        return "s" if self.simple else "n"

    @property
    def pair_identity(self) -> NativeObservableKey:
        """Every field except the component: Re/Im rows pair on equal identities."""
        return replace(self, component="re", error=None) if self.kind != "vacuum" else self

    def with_component(self, component: Component) -> NativeObservableKey:
        return self if self.kind == "vacuum" else replace(self, component=component)

    def sigmond_problems(self) -> list[str]:
        """Reasons Sigmond's ``MCObsInfo`` would reject this key (empty if none)."""
        if self.kind == "opaque":
            return [self.error or "opaque key"]
        if self.kind != "named":
            return []
        problems = []
        name = self.name
        if not MIN_NAME_LENGTH <= len(name) <= MAX_NAME_LENGTH:
            problems.append(f"name {name!r} must have {MIN_NAME_LENGTH} to {MAX_NAME_LENGTH} characters")
        if not name.isascii():
            problems.append(f"name {name!r} must be ASCII")
        if name in RESERVED_NAMES:
            problems.append(f"name {name!r} is reserved by Sigmond")
        if self.index > MAX_INDEX:
            problems.append(f"index {self.index} exceeds Sigmond's limit {MAX_INDEX}")
        return problems

    # -- serialization ------------------------------------------------------

    def to_xml(self) -> str:
        """The short-form XML Sigmond writes (``MCObsInfo::output(longform=false)``)."""
        arg = "Re" if self.component == "re" else "Im"
        if self.kind == "named":
            root = ET.Element("MCObservable")
            ET.SubElement(root, "Info").text = (
                f"{self.name} {self.index} {self.op_type} {self.component}"
            )
            return ET.tostring(root, encoding="unicode")
        if self.kind == "vacuum":
            return "<MCObservable><Vacuum/></MCObservable>"
        body = self.body if self.kind == "opaque" else self.primary.to_sigmond()
        return f"<MCObservable>{body}<Arg>{arg}</Arg></MCObservable>"

    def serialize(self) -> str:
        """The HDF5 dataset name (``MCObsInfo::serialize``: every ``/`` becomes ``|``)."""
        return self.to_xml().replace("/", "|")

    def __str__(self) -> str:
        if self.kind == "named":
            return f"{self.name} {self.index} {self.op_type} {self.component}"
        return self.to_xml()

    # -- parsing ------------------------------------------------------------

    @classmethod
    def parse(cls, text: str, *, strict: bool = False) -> NativeObservableKey:
        """Parse a record key: an HDF5 dataset name or any accepted XML spelling.

        Raises :class:`NativeKeyError` for text that is not an ``MCObsInfo``
        key. A known key that fails validation becomes an opaque key with its
        diagnostic, or raises when ``strict``.
        """
        source = text.strip().replace("|", "/")
        try:
            root = ET.fromstring(source)
        except ET.ParseError as e:
            raise NativeKeyError(f"not XML: {e}: {text[:120]!r}") from None
        if root.tag not in WRAPPER_TAGS:
            raise NativeKeyError(f"<{root.tag}> is not an MCObsInfo wrapper: {text[:120]!r}")
        arg = root.find("Arg")
        try:
            component = _component(arg.text or "") if arg is not None else "re"
        except ValueError as e:
            if strict:
                raise NativeKeyError(str(e)) from None
            component, arg_error = "re", str(e)
        else:
            arg_error = None
        children = [c for c in root if c.tag != "Arg"]
        identifying = [c for c in children if c.tag in _KNOWN_TAGS]
        if not identifying:
            if not children:
                raise NativeKeyError(f"empty MCObsInfo key: {text[:120]!r}")
            return cls._malformed(children[0], component, f"unknown key element <{children[0].tag}>", strict)
        if len(identifying) > 1:
            return cls._malformed(identifying[0], component,
                                  "more than one identifying element", strict)
        child = identifying[0]
        try:
            key = cls._decode(child, root, component)
        except (ValueError, TypeError) as e:
            return cls._malformed(child, component, str(e), strict)
        if arg_error is not None:
            return cls._malformed(child, component, arg_error, strict)
        if strict and key.sigmond_problems():
            raise NativeKeyError("; ".join(key.sigmond_problems()))
        return key

    @classmethod
    def _decode(cls, child: ET.Element, root: ET.Element, component: Component) -> NativeObservableKey:
        tag = child.tag
        if tag == "Info":
            tokens = (child.text or "").split()
            if not 1 <= len(tokens) <= 4:
                raise ValueError(f"<Info> needs 1 to 4 tokens, got {len(tokens)}")
            name = tokens[0]
            index = _uint(tokens[1], "<Info> index") if len(tokens) > 1 else 0
            if len(tokens) > 2 and tokens[2] not in ("s", "n"):
                raise ValueError(f"<Info> simplicity must be 's' or 'n', got {tokens[2]!r}")
            simple = len(tokens) > 2 and tokens[2] == "s"
            if len(tokens) > 3 and tokens[3] not in ("re", "im"):
                raise ValueError(f"<Info> component must be 're' or 'im', got {tokens[3]!r}")
            info_component = tokens[3] if len(tokens) > 3 else "re"  # Sigmond ignores <Arg> here
            return cls.named(name, index, simple, info_component)
        if tag == "ObsName":
            name = (child.text or "").strip()
            index_el = root.find("Index")
            index = _uint(index_el.text or "", "<Index>") if index_el is not None else 0
            return cls.named(name, index, root.find("Simple") is not None, component)
        if tag == "CorrT":
            return cls.correlator(CorrelatorAtTimeInfo.from_sigmond(_xml(child)), component)
        if tag in _CORRELATOR_TAGS:
            return cls.correlator(_long_correlator(child), component)
        if tag == "VEV":
            return cls.vev(VEVInfo.from_sigmond(_xml(child)), component)
        return cls.vacuum()

    @classmethod
    def _malformed(cls, child: ET.Element, component: Component, error: str,
                   strict: bool) -> NativeObservableKey:
        body = _xml(child)
        if strict:
            raise NativeKeyError(f"{error}: {body[:120]!r}")
        simple = None
        if child.tag == "VEV" or child.tag == "Vacuum":
            simple = True
        elif child.tag == "CorrT":
            simple = "SubVEV" not in (child.text or "").split()
        elif child.tag in _CORRELATOR_TAGS:
            simple = child.find("SubtractVEV") is None
        elif child.tag == "ObsName":
            simple = None
        return cls.opaque(body, component, simple, error)


def _uint(text: str, what: str) -> int:
    text = text.strip()
    if not text.isdigit():
        raise ValueError(f"{what} must be a nonnegative integer, got {text!r}")
    return int(text)


def _long_operator(parent: ET.Element | None, role: str):
    if parent is None:
        raise ValueError(f"long-form correlator lacks <{role}>")
    ops = [c for c in parent if c.tag in OPERATOR_TAGS]
    if len(ops) != 1:
        raise ValueError(
            f"<{role}> needs exactly one short operator tag ({', '.join(OPERATOR_TAGS)}); "
            "long <Operator> forms are not decoded"
        )
    return operator_from_xml(ops[0])


def _long_correlator(element: ET.Element) -> CorrelatorAtTimeInfo:
    sink = _long_operator(element.find("Sink"), "Sink")
    source = _long_operator(element.find("Source"), "Source")
    time_el = element.find("TimeIndex")
    if time_el is None:
        raise ValueError("long-form correlator lacks <TimeIndex>")
    return CorrelatorAtTimeInfo(
        CorrelatorInfo(sink, source),
        _uint(time_el.text or "", "<TimeIndex>"),
        element.find("HermitianMatrix") is not None,
        element.find("SubtractVEV") is not None,
    )


# ---------------------------------------------------------------------------
# Python infos <-> native keys
# ---------------------------------------------------------------------------


def native_key_for(info, component: Component | None = None) -> NativeObservableKey:
    """The native record key of one component of ``info`` (default: ``info.re_im``)."""
    from ..correlators.observables import CorrelatorObsInfo, VEVObsInfo, _KeyedObsInfo

    component = component or info.re_im
    if isinstance(info, _KeyedObsInfo):
        native = info.native_key
        if isinstance(info, CorrelatorObsInfo) and native is not None:
            return NativeObservableKey.correlator(native, component)
        if isinstance(info, VEVObsInfo) and native is not None:
            return NativeObservableKey.vev(native, component)
        return NativeObservableKey.opaque(info.name, component, error=str(info.key_error))
    name = info.name
    if isinstance(name, str) and name.startswith("<"):
        try:
            parsed = NativeObservableKey.parse(f"<MCObservable>{name}</MCObservable>")
        except NativeKeyError:
            return NativeObservableKey.opaque(name, component, error="unparsed XML name")
        if parsed.kind != "named":
            return parsed.with_component(component)
    return NativeObservableKey.named(name, info.index, info.op_type == "s", component)


def info_for_native(native: NativeObservableKey, ensemble_info):
    """The ObservableInfo a record key decodes to, before any SS metadata."""
    from ..correlators.observables import CorrelatorObsInfo, VEVObsInfo, observable_info_for
    from ..observables.info import ObservableInfo

    if native.kind == "named":
        return ObservableInfo(native.name, native.index, native.op_type, native.component, ensemble_info)
    if native.kind == "correlator":
        return CorrelatorObsInfo(native_key=native.primary, re_im=native.component,
                                 ensemble_info=ensemble_info)
    if native.kind == "vev":
        return VEVObsInfo(native_key=native.primary, re_im=native.component, ensemble_info=ensemble_info)
    if native.kind == "vacuum":
        return ObservableInfo("<Vacuum/>", 0, "s", "re", ensemble_info)
    info = observable_info_for(native.body, native.component, ensemble_info)
    if native.simple is not None and type(info) is ObservableInfo:
        info.op_type = native.op_type
    return info


def decode_metadata(info, attrs: Mapping[str, Any] | None):
    """Upgrade a key-decoded info with its SS metadata (``ObsMeta`` row or legacy attrs).

    A result over several ensembles also gets back its joint ensemble key.
    """
    result = _decode_metadata(info, attrs)
    if attrs and attrs.get("ensemble_key") is not None:
        from ..observables.identity import EnsembleKey

        if result is info:
            result = info.copy()
        result._join_ensembles(EnsembleKey(tuple(str(m) for m in attrs["ensemble_key"])))
    return result


def _decode_metadata(info, attrs: Mapping[str, Any] | None):
    """Upgrade a key-decoded info with its SS metadata (``ObsMeta`` row or legacy attrs).

    Rows the writer tagged with an ``obs_kind`` (including version-1 element
    records) rebuild the registered concrete type, so reads are deterministic
    rather than relying on name heuristics. Untagged rows (old files, Sigmond
    files, fstream) keep their native classification; legacy flat sector attrs
    and explicit ``latex_str`` annotations are still read.
    """
    from ..observables.context import SectorInfo
    from ..observables.info import obs_kind_class

    if not attrs:
        return info
    if "metadata_version" in attrs:
        from ..observables.series import _version

        _version(attrs)
    cls = obs_kind_class(attrs.get("obs_kind"))
    if cls is not None:
        result = cls.from_attrs(info, attrs)
        if attrs.get("latex_str") is not None:
            result.latex_str = attrs["latex_str"]
        return result
    if "metadata_version" in attrs:
        raise ValueError(f"Unsupported observable metadata kind: {attrs.get('obs_kind')!r}")
    if any(name in attrs for name in ("sector_info", "strangeness", "isospin", *SectorInfo.__dataclass_fields__)):
        return type(info).from_attrs(info, attrs)
    latex_str = attrs.get("latex_str")
    if latex_str is not None:
        info = info.copy()
        info.latex_str = latex_str
    return info


# ---------------------------------------------------------------------------
# Re/Im pairing
# ---------------------------------------------------------------------------

# ObsMeta fields that describe one stored component rather than the observable.
_COMPONENT_FIELDS = frozenset(("shape", "dtype"))


@dataclass(frozen=True)
class NativeRow:
    """One stored component record: its key, where it is, its metadata and payload."""

    native: NativeObservableKey
    locator: str
    attrs: Mapping[str, Any] | None = None
    payload: Any = None
    shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class NativeRecord:
    """One logical observable: one or two component rows with one identity."""

    identity: NativeObservableKey
    parts: Mapping[str, NativeRow]
    attrs: Mapping[str, Any]

    @property
    def is_complex(self) -> bool:
        return "re" in self.parts and "im" in self.parts

    @property
    def component(self) -> Component:
        """``re`` for a pair, else the lone row's component."""
        return "re" if "re" in self.parts else "im"

    @property
    def native(self) -> NativeObservableKey:
        """The key of the observable as read: the pair identity with its component."""
        return self.identity.with_component(self.component)

    def info(self, ensemble_info):
        """The decoded ObservableInfo, including SS metadata."""
        return decode_metadata(info_for_native(self.native, ensemble_info), self.attrs)

    def import_native(self) -> dict:
        """The native identity an import estimate ref hashes."""
        return dict(native=self.identity.serialize(), components=sorted(self.parts))


def pair_components(rows: Iterable[NativeRow], *, where: str = "") -> list[NativeRecord]:
    """Group component rows into observables, in first-seen order.

    Rows pair only when their canonical keys agree on every field but the
    component, so a simple Re row and a nonsimple Im row stay two observables.
    Two rows with one canonical component key raise, naming both locators. A
    paired observable's rows must have one sample shape, and their metadata are
    merged: a field one row omits is taken from the other, and contradictory
    values raise.
    """
    where = f" in {where}" if where else ""
    grouped: dict[NativeObservableKey, dict[str, NativeRow]] = {}
    for row in rows:
        parts = grouped.setdefault(row.native.pair_identity, {})
        component = row.native.component
        if component in parts:
            raise ValueError(
                f"duplicate {component} component of {row.native.pair_identity}{where}: "
                f"{parts[component].locator!r} and {row.locator!r}"
            )
        parts[component] = row
    records = []
    for identity, parts in grouped.items():
        re, im = parts.get("re"), parts.get("im")
        if re is not None and im is not None and None not in (re.shape, im.shape) and re.shape != im.shape:
            raise ValueError(
                f"Re and Im components of {identity}{where} have different shapes "
                f"{re.shape} and {im.shape}: {re.locator!r}, {im.locator!r}"
            )
        records.append(NativeRecord(identity, dict(parts), _merged_attrs(parts, where)))
    return records


def _merged_attrs(parts: Mapping[str, NativeRow], where: str) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    origin: dict[str, str] = {}
    for row in (parts.get("re"), parts.get("im")):
        if row is None or not row.attrs:
            continue
        for name, value in row.attrs.items():
            if name in _COMPONENT_FIELDS:
                continue
            if name in merged and not _same(merged[name], value):
                raise ValueError(
                    f"conflicting metadata {name!r}{where}: {merged[name]!r} on {origin[name]!r} "
                    f"versus {value!r} on {row.locator!r}"
                )
            merged.setdefault(name, value)
            origin.setdefault(name, row.locator)
    return merged


def _same(a, b) -> bool:
    try:
        import numpy as np

        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
    except ImportError:
        pass
    return a == b
