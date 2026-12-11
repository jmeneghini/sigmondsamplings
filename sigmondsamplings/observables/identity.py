"""Observable keys, estimate references and snapshot-edit errors.

Step 1 of ``docs/observable_key_design_handoff.md``. Identity is split in two:

* an :class:`ObservableKey` names the scientific quantity on an ensemble. It holds
  only the canonical :class:`EnsembleKey`, never the ensemble description, so one
  level at two rebinnings has one key;
* an :class:`EstimateRef` names one sampled output of that quantity. It is a
  SHA-256 digest over canonical JSON (never Python's ``hash()``), derived from the
  inputs that produced the numbers, so loading an unchanged file twice or rerunning
  a notebook reproduces it.

``SigmondData`` identity is the (key, estimate ref) pair. The typed correlator and
energy keys arrive in later steps; until then every info class other than a plain
:class:`~sigmondsamplings.info.ObservableInfo` maps onto the generic
:class:`InfoKey` adapter.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ARTIFACT_ATTR = "ss_artifact_id"
"""Root HDF5 attribute holding the artifact revision UUID that import refs hash.

SigmondWriter writes a fresh UUID on every write, so rewriting a record in place
can never keep its old ref. A file without one (every Sigmond-written file)
fingerprints by absolute path, size and modification time instead.
"""


class SnapshotEditError(AttributeError):
    """An in-place edit of an observable's identity or samples from outside the library.

    Raised for assigning ``SigmondData.data``, for setting identity fields on an
    ``ObservableInfo`` and for an ``obs.update`` that changes keys. Use
    ``with_data``, ``reinterpret``, ``named``, ``with_display`` or
    ``collection.rebind``, which return new snapshots.
    """


class SnapshotEditWarning(FutureWarning):
    """The warning these edits gave before they became :class:`SnapshotEditError`.

    Nothing emits it any more; it is kept so that filters naming it still import.
    """


_INTERNAL_PACKAGES = ("sigmondsamplings", "slat")


def _is_internal(module: str) -> bool:
    return any(module == pkg or module.startswith(pkg + ".") for pkg in _INTERNAL_PACKAGES)


def forbid_snapshot_edit(message: str, depth: int = 2) -> None:
    """Raise :class:`SnapshotEditError` if the frame ``depth`` levels up is outside the library.

    ``depth=2`` means the caller of the function that called this one, which is
    where an attribute assignment such as ``info.name = ...`` was written.
    Library code still edits fresh objects in place while building them; only
    user code is refused.
    """
    try:
        frame = sys._getframe(depth)
    except ValueError:
        return
    if _is_internal(frame.f_globals.get("__name__", "")):
        return
    raise SnapshotEditError(message)


# ---------------------------------------------------------------------------
# Canonical records
# ---------------------------------------------------------------------------


def canonical(value: Any) -> Any:
    """A JSON-ready, type-tagged rendering of ``value`` for stable digests.

    Floats render as exact hex strings and integers keep their type, so ``1`` and
    ``1.0`` digest differently. Dataclasses (keys, ``SectorInfo``, operators)
    render through their compared fields; objects with ``to_record`` use it.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        return ["float", value.hex() if math.isfinite(value) else repr(value)]
    if isinstance(value, complex):
        return ["complex", canonical(value.real), canonical(value.imag)]
    if isinstance(value, EnsembleKey):
        return ["ensemble", list(value.members)]
    if isinstance(value, ObservableKey):
        return value.to_record()
    if isinstance(value, EstimateRef):
        return ["ref", value.digest]
    if isinstance(value, Mapping):
        return ["map", [[str(k), canonical(value[k])] for k in sorted(value, key=str)]]
    if isinstance(value, (list, tuple)):
        return ["list", [canonical(item) for item in value]]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted((canonical(item) for item in value), key=_json)]
    coordinate = getattr(type(value), "coordinate", None)
    if isinstance(coordinate, property) and hasattr(value, "channel"):
        # Operators compare by their canonical coordinate, not their fields.
        return ["operator", value.coordinate]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            type(value).__name__,
            [[f.name, canonical(getattr(value, f.name))] for f in dataclasses.fields(value) if f.compare],
        ]
    to_record = getattr(value, "to_record", None)
    if callable(to_record):
        return [type(value).__name__, canonical(to_record())]
    return [type(value).__name__, repr(value)]


def _json(record: Any) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(record: Any) -> str:
    """SHA-256 hex digest of ``record``'s canonical JSON."""
    return hashlib.sha256(_json(canonical(record)).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def _check_component(component: str) -> str:
    if component not in ("re", "im"):
        raise ValueError(f"component must be 're' or 'im', got {component!r}")
    return component


@dataclass(frozen=True, order=True)
class EnsembleKey:
    """The canonical ensemble ID, or a joint key over member IDs.

    Lattice extents, measurement counts, binning and weighting are sample context
    and live on the ``EnsembleInfo`` description, not here.
    """

    members: tuple[str, ...]

    def __post_init__(self):
        members = self.members
        if isinstance(members, str):
            members = (members,)
        members = tuple(sorted(set(members)))
        if not members or not all(isinstance(m, str) and m for m in members):
            raise ValueError("an EnsembleKey needs one or more nonempty ensemble IDs")
        object.__setattr__(self, "members", members)

    @classmethod
    def of(cls, ensemble: EnsembleKey | str | Any) -> EnsembleKey:
        """The key for an ``EnsembleKey``, an ID string, or anything with ``.name``."""
        if isinstance(ensemble, EnsembleKey):
            return ensemble
        if isinstance(ensemble, str):
            return cls((ensemble,))
        name = getattr(ensemble, "name", None)
        if not isinstance(name, str):
            raise TypeError(f"cannot derive an EnsembleKey from {ensemble!r}")
        return cls((name,))

    @classmethod
    def joint(cls, *ensembles: EnsembleKey | str | Any) -> EnsembleKey:
        """The joint key over every member of ``ensembles``."""
        members: list[str] = []
        for ensemble in ensembles:
            members.extend(cls.of(ensemble).members)
        return cls(tuple(members))

    @property
    def is_joint(self) -> bool:
        return len(self.members) > 1

    @property
    def id(self) -> str:
        """The single ensemble ID; raises for a joint key."""
        if self.is_joint:
            raise ValueError(f"joint key {self} has no single ID")
        return self.members[0]

    def __str__(self) -> str:
        return "+".join(self.members)


@dataclass(frozen=True)
class ObservableKey:
    """The scientific meaning of a scalar on an ensemble. Immutable and hashable."""

    ensemble: EnsembleKey

    def __post_init__(self):
        if not isinstance(self.ensemble, EnsembleKey):
            object.__setattr__(self, "ensemble", EnsembleKey.of(self.ensemble))

    @property
    def definition(self) -> tuple:
        """The ensemble-free projection, for exact joins across ensembles."""
        return (type(self).__name__,) + tuple(
            getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.compare and f.name != "ensemble"
        )

    def on(self, ensemble: EnsembleKey | str | Any) -> ObservableKey:
        """The same quantity on another ensemble."""
        return dataclasses.replace(self, ensemble=EnsembleKey.of(ensemble))

    def to_record(self) -> list:
        return [
            "key",
            type(self).__name__,
            [[f.name, canonical(getattr(self, f.name))] for f in dataclasses.fields(self) if f.compare],
        ]


@dataclass(frozen=True)
class NamedKey(ObservableKey):
    """A plain name and index: generic fit parameters and user-defined observables.

    ``component`` is the represented part (``"re"``/``"im"``) and ``contract`` the
    Sigmond estimation contract (``"s"`` simple, ``"n"`` nonsimple).
    """

    token: str
    index: int = 0
    component: str = "re"
    contract: str = "n"
    sector: Any = None

    def __str__(self) -> str:
        return f"{self.token} {self.index}"


@dataclass(frozen=True)
class InfoKey(ObservableKey):
    """Adapter key for an info class without a typed key yet.

    ``identity`` holds that class's identity fields with the ensemble description
    replaced by the ensemble key, so its equality matches the info's own equality
    apart from sample context. ``label`` is the native spelling, for display only.
    """

    kind: str
    identity: tuple
    label: str = field(default="", compare=False)

    def __str__(self) -> str:
        return self.label or f"{self.kind}({self.ensemble})"


# ---------------------------------------------------------------------------
# Estimate refs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EstimateRef:
    """One sampled output. Equality and hashing use only the digest.

    ``producer`` (``import``, ``samples``, ``derived``, ...) and ``inputs`` (the
    refs it was derived from) are provenance for inspection.
    """

    digest: str
    producer: str = field(default="samples", compare=False)
    inputs: tuple[EstimateRef, ...] = field(default=(), compare=False, repr=False)

    @property
    def short(self) -> str:
        return self.digest[:12]

    def __str__(self) -> str:
        return f"{self.producer}:{self.short}"


def import_ref(fingerprint: Mapping[str, Any], group: str | None, native: Any) -> EstimateRef:
    """Ref of a record read from a file: artifact fingerprint, group and native key."""
    return EstimateRef(
        digest(dict(producer="import", artifact=dict(fingerprint), group=group, native=native)),
        "import",
    )


def buffer_digest(buffer: np.ndarray) -> str:
    """SHA-256 over a buffer's dtype, shape and bytes."""
    array = np.ascontiguousarray(buffer)
    h = hashlib.sha256()
    h.update(f"{array.dtype.str}|{array.shape}|".encode())
    h.update(array.tobytes())
    return h.hexdigest()


def samples_ref(buffer: np.ndarray, key: Any, context: Any) -> EstimateRef:
    """Ref of caller-supplied samples: their buffer, key(s) and sample context."""
    return EstimateRef(
        digest(dict(producer="samples", key=key, context=context, buffer=buffer_digest(buffer))),
        "samples",
    )


def derived_ref(
    operation: str,
    inputs: Sequence[EstimateRef],
    params: Any = None,
    selector: Any = None,
) -> EstimateRef:
    """Ref of a deterministic operation: its name, input refs, parameters and output."""
    inputs = tuple(inputs)
    return EstimateRef(
        digest(dict(producer="derived", operation=operation, inputs=[r.digest for r in inputs],
                    params=params, selector=selector)),
        "derived",
        inputs,
    )


def artifact_fingerprint(path: str | os.PathLike) -> dict[str, Any]:
    """The fingerprint import refs hash for the file at ``path``.

    An HDF5 file carrying :data:`ARTIFACT_ATTR` is fingerprinted by that revision
    ID (so a moved or byte-copied file keeps its refs). Any other file uses its
    absolute path, size and modification time, so a copy at another path or a
    file regenerated in place gets new refs.
    """
    path = os.path.abspath(os.fspath(path))
    try:
        import h5py

        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as f:
                revision = f.attrs.get(ARTIFACT_ATTR)
            if revision is not None:
                if isinstance(revision, bytes):
                    revision = revision.decode("utf-8")
                return {"revision": str(revision)}
    except (ImportError, OSError):
        pass
    stat = os.stat(path)
    return {"path": path, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def duplicate_key_error(key: ObservableKey, estimates: Iterable[EstimateRef]) -> ValueError:
    shown = ", ".join(str(e) for e in estimates)
    return ValueError(f"duplicate observable key {key}: competing estimates {shown}")
