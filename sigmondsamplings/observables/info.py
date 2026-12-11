"""Observable metadata, composed info roles and the observable-kind registry."""

from dataclasses import fields, replace
from typing import Any

from .context import INDEP_ENSEMBLE, EnsembleInfo, SectorInfo, normalize_sector, sector_from_attrs
from .identity import EnsembleKey, InfoKey, NamedKey, ObservableKey, forbid_snapshot_edit

# ---------------------------------------------------------------------------
# Observable kind registry
# ---------------------------------------------------------------------------
# ``obs_kind`` is the discriminator persisted to HDF5 (in the ``ObsMeta`` table)
# so a read can rebuild the concrete ObservableInfo subclass rather than guess
# it from the dataset name. Subclasses opt in with :func:`register_obs_kind`,
# which records the canonical tag plus any legacy/short aliases; the loader then
# dispatches through :func:`obs_kind_class` with no knowledge of the subclasses.
#
# Query filters use the boolean facets (``is_energy``, ``is_single_hadron``)
# instead, since those compose across the hierarchy - an SH energy is an energy.
_OBS_KIND_REGISTRY: dict[str, type["ObservableInfo"]] = {}
_OBS_KIND_ALIASES: dict[str, str] = {}


def register_obs_kind(kind: str, *aliases: str):
    """
    Class decorator registering an ObservableInfo subclass under a kind tag.

    Parameters
    ----------
    kind : str
        Canonical tag; becomes the class's ``obs_kind`` and is what gets written
        to HDF5.
    *aliases : str
        Additional tags accepted on read and in query filters, for legacy files
        and short spellings. They are never written.

    Returns
    -------
    callable
        The decorator, which sets ``obs_kind`` on the class and returns it.
    """

    def decorate(cls):
        cls.obs_kind = kind
        for tag in (kind, *aliases):
            _OBS_KIND_REGISTRY[tag] = cls
            _OBS_KIND_ALIASES[tag] = kind
        return cls

    return decorate


# Modules whose import populates the registry. Imported on first lookup rather than
# at module scope: they import this one, and the package exposes them lazily, so a
# caller may reach the registry before anything has pulled them in.
_OBS_KIND_SOURCES = (
    "sigmondsamplings.energy.levels",
    "sigmondsamplings.correlators.observables",
    "sigmondsamplings.observables.series",
    "sigmondsamplings.arithmetic",
)


def _ensure_obs_kinds_registered() -> None:
    """Import the modules that register obs kinds (a no-op once they are loaded)."""
    import importlib

    for module in _OBS_KIND_SOURCES:
        importlib.import_module(module)


def obs_kind_class(kind: Any) -> "type[ObservableInfo] | None":
    """Class registered for an ``obs_kind`` tag or alias, or ``None`` if unknown."""
    if kind is None:
        return None
    _ensure_obs_kinds_registered()
    return _OBS_KIND_REGISTRY.get(str(kind))


def canonical_obs_kind(kind: Any) -> Any:
    """Resolve an ``obs_kind`` tag or alias to its canonical tag, unchanged if unknown."""
    _ensure_obs_kinds_registered()
    return _OBS_KIND_ALIASES.get(str(kind), kind)


def obs_kinds() -> list[str]:
    """Every registered ``obs_kind`` tag, aliases included."""
    _ensure_obs_kinds_registered()
    return sorted(_OBS_KIND_REGISTRY)


# ---------------------------------------------------------------------------
# Composed infos
# ---------------------------------------------------------------------------
# A composed info is an ObservableInfo built around a stored typed key: the key,
# an analysis association (the family descriptor of a point, the derivation of
# an arithmetic result) and presentation. A role, registered per key type by the
# module that owns the key's metadata, supplies what depends on the key's type.
_INFO_ROLES: dict[type, Any] = {}


def register_info_role(key_type: type, role: Any) -> None:
    """Register how a composed :class:`ObservableInfo` around ``key_type`` behaves.

    ``role`` provides ``obs_kind``, ``validate``, ``name``, ``sector_info``,
    ``default_latex``, ``context`` and ``with_context`` (index, op_type, re_im),
    ``on_ensemble``, ``extras`` (name -> getter), ``eq``, ``hash``, ``repr``,
    ``to_attrs`` and ``public``.
    """
    _INFO_ROLES[key_type] = role


def _info_role(key: Any) -> Any:
    _ensure_obs_kinds_registered()
    for key_type in type(key).__mro__:
        if key_type in _INFO_ROLES:
            return _INFO_ROLES[key_type]
    return None


class ComposedInfoView(type):
    """Metaclass of a name for one composed form of :class:`ObservableInfo`.

    Such a name is not a subclass: calling it builds an ``ObservableInfo``
    (through the class's ``create``), and ``isinstance`` checks the info's
    stored key type (the class's ``key_type()``).
    """

    def __call__(cls, *args, **kwargs):
        return cls.create(*args, **kwargs)

    def __instancecheck__(cls, obj):
        return (isinstance(obj, ObservableInfo)
                and isinstance(obj.__dict__.get("_okey"), cls.key_type()))


class ObservableInfo:
    """Information about a specific observable.

    A plain info is a name, index, type and component on an ensemble, keyed by a
    :class:`~sigmondsamplings.observables.identity.NamedKey`. :meth:`of` builds the composed
    form around another stored key (a point of a family, a derived result) with
    its analysis association; ``PointObsInfo`` and ``DerivedObsInfo`` name those
    forms for construction and ``isinstance`` checks.
    """

    obs_kind = "observable"
    """str: Discriminator persisted to HDF5 so the loader can rebuild this type."""

    is_energy = False
    """bool: Whether this observable is an energy level."""

    is_single_hadron = False
    """bool: Whether this observable is a single hadron energy level."""

    _IDENTITY_ATTRS: frozenset[str] = frozenset()  # populated with the sector facets below
    """frozenset[str]: Attributes whose assignment changes :attr:`key`.

    Assigning one from user code raises :class:`SnapshotEditError`; use
    ``SigmondData.reinterpret`` or ``named`` instead. Subclasses extend it.
    """

    def _is_identity_attr(self, name: str) -> bool:
        """Whether assigning ``name`` changes :attr:`key`."""
        return name in self._IDENTITY_ATTRS

    def __setattr__(self, name: str, value: Any) -> None:
        role = self.__dict__.get("_role")
        if role is not None and name not in self._COMPOSED_SETTABLE:
            raise AttributeError(f"{role.repr(self)} has no settable attribute {name!r}")
        if self._is_identity_attr(name):
            forbid_snapshot_edit(
                f"{type(self).__name__}.{name} is part of the observable's key and cannot be "
                "set in place; use SigmondData.reinterpret(...) or .named(...), which return "
                "new snapshots"
            )
        elif name == "ensemble_info":
            old = getattr(self, "ensemble_info", None)
            if old is not None and getattr(old, "name", None) != getattr(value, "name", None):
                forbid_snapshot_edit(
                    f"moving a {type(self).__name__} to another ensemble changes the "
                    "observable's key; use SigmondData.reinterpret(ensemble_info=...)"
                )
        object.__setattr__(self, name, value)
        if role is not None and name == "ensemble_info":
            role.on_ensemble(self, EnsembleKey.of(value))

    _COMPOSED_SETTABLE = frozenset(("index", "op_type", "re_im", "name", "latex_str",
                                    "ensemble_info", "_latex_str"))

    def __getattr__(self, name: str) -> Any:
        # Only reached when normal lookup fails: a composed info's own fields.
        role = self.__dict__.get("_role")
        getter = None if role is None else role.extras.get(name)
        if getter is None:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return getter(self)

    @classmethod
    def of(cls, key: ObservableKey, *, association: Any = None,
           ensemble_info: EnsembleInfo | None = None, latex_str: str | None = None) -> "ObservableInfo":
        """The info of ``key``: the key, its analysis association and presentation.

        ``ensemble_info`` describes the samples and must name the key's ensemble;
        a key over several ensembles (or on ``indep``) is described by the
        ``indep`` placeholder, the default. A :class:`NamedKey` gives a plain info.
        """
        if cls is not ObservableInfo:
            raise TypeError("ObservableInfo.of builds ObservableInfo itself")
        ensemble = key.ensemble
        if ensemble_info is None:
            if ensemble.is_joint or ensemble == EnsembleKey.of(INDEP_ENSEMBLE):
                ensemble_info = INDEP_ENSEMBLE
            else:
                raise ValueError(f"an info on {ensemble} needs its ensemble_info")
        described = EnsembleKey.of(ensemble_info)
        if described != ensemble and not (ensemble.is_joint and ensemble_info.name == INDEP_ENSEMBLE.name):
            raise ValueError("the sample context's ensemble differs from the key's")
        if isinstance(key, NamedKey):
            if association is not None:
                raise TypeError("a named key has no analysis association")
            info = cls(key.token, key.index, key.contract, key.component, ensemble_info, latex_str,
                       sector_info=key.sector)
            info._join_ensembles(ensemble)
            return info
        role = _info_role(key)
        if role is None:
            raise TypeError(f"no composed info for {type(key).__name__}")
        info = object.__new__(cls)
        info.__dict__.update(_okey=key, _association=association, _role=role, ensemble_info=ensemble_info,
                             _latex_str=latex_str, obs_kind=role.obs_kind)
        role.validate(info)
        return info

    def _rekey(self, key: ObservableKey) -> None:
        """Replace a composed info's key (its role keeps it consistent)."""
        self.__dict__["_okey"] = key

    @property
    def association(self) -> Any:
        """The analysis association of a composed info (``None`` for a plain info)."""
        return self.__dict__.get("_association")

    @property
    def name(self) -> str:
        role = self.__dict__.get("_role")
        return self.__dict__.get("name") if role is None else role.name(self)

    @name.setter
    def name(self, value: str) -> None:
        role = self.__dict__.get("_role")
        if role is None:
            self.__dict__["name"] = value
        elif value != "" and value != role.name(self):
            raise ValueError(f"{role.repr(self)}: names are generated from keys")

    @property
    def op_type(self) -> str:
        role = self.__dict__.get("_role")
        return self.__dict__.get("op_type") if role is None else role.context(self)["op_type"]

    @op_type.setter
    def op_type(self, value: str) -> None:
        self._set_context("op_type", value)

    @property
    def re_im(self) -> str:
        role = self.__dict__.get("_role")
        return self.__dict__.get("re_im") if role is None else role.context(self)["re_im"]

    @re_im.setter
    def re_im(self, value: str) -> None:
        self._set_context("re_im", value)

    def _set_context(self, name: str, value: Any) -> None:
        role = self.__dict__.get("_role")
        if role is None:
            self.__dict__[name] = value
        else:
            role.with_context(self, **{name: value})

    @property
    def key(self) -> ObservableKey:
        """The immutable, hashable :class:`~sigmondsamplings.observables.identity.ObservableKey`.

        Holds the ensemble ID rather than its description, so rebinned copies of
        one quantity share a key. A plain info gives a ``NamedKey``; other info
        classes give an ``InfoKey`` over their identity fields until their typed
        keys land.
        """
        stored = self.__dict__.get("_okey")
        if stored is not None:
            return stored
        ensemble = self.ensemble_key
        if type(self) is ObservableInfo:
            return NamedKey(ensemble, self.name, self.index, self.re_im, self.op_type, self.sector_info)
        return InfoKey(ensemble, type(self).__name__, self._key_fields(), label=str(self))

    @property
    def ensemble_key(self) -> EnsembleKey:
        """The ensemble of :attr:`key`.

        The description's ID, or the joint key of a result over several ensembles
        (a fit or arithmetic result), which is described by the ``indep``
        placeholder. The joint key is used only while the description is that
        placeholder.
        """
        stored = self.__dict__.get("_okey")
        if stored is not None:
            return stored.ensemble
        joint = self.__dict__.get("_ensemble_key")
        if joint is not None and self.ensemble_info.name == INDEP_ENSEMBLE.name:
            return joint
        return EnsembleKey.of(self.ensemble_info)

    def _join_ensembles(self, ensemble: EnsembleKey | None) -> None:
        """Record the joint key of a result over several ensembles (``None`` clears it)."""
        if ensemble is not None and not ensemble.is_joint:
            ensemble = None
        role = self.__dict__.get("_role")
        if role is not None:
            if ensemble is not None and self.ensemble_info.name == INDEP_ENSEMBLE.name:
                role.on_ensemble(self, ensemble)
            return
        self.__dict__["_ensemble_key"] = ensemble

    def _key_fields(self) -> tuple:
        """Identity fields other than the ensemble; must agree with ``__eq__``."""
        return (self.name, self.index, self.op_type, self.re_im, self.sector_info)

    def __init__(
        self,
        name: str,
        index: int = 0,
        op_type: str = "n",
        re_im: str = "re",
        ensemble_info: EnsembleInfo = INDEP_ENSEMBLE,
        latex_str: str = None,
        *,
        sector_info: "SectorInfo | None" = None,
        irrep: str | None = None,
        psq: int | None = None,
    ):
        self.name = name
        self._index = int(index)
        self.op_type = op_type
        self.re_im = re_im
        self.ensemble_info = ensemble_info
        self._latex_str = latex_str  # used for plotting
        self._sector_info = normalize_sector(sector_info, irrep=irrep, psq=psq)

    @property
    def sector_info(self) -> "SectorInfo":
        role = self.__dict__.get("_role")
        return self._sector_info if role is None else role.sector_info(self)

    @sector_info.setter
    def sector_info(self, value: "SectorInfo"):
        if self.__dict__.get("_role") is not None:
            raise AttributeError("a composed info's sector comes from its key")
        if not isinstance(value, SectorInfo):
            raise TypeError("sector_info must be a SectorInfo")
        self._sector_info = value

    @property
    def isospin(self) -> str | None:
        from slat.sigmond_names import ISOSPINS

        return next((name for name, twoI in ISOSPINS.items() if twoI == self.twoI), None)

    def public_attributes(self) -> dict[str, Any]:
        """Public stored fields plus the physical facets used in analysis summaries."""
        names = {name for name in vars(self) if not name.startswith("_")}
        names.update(field.name for field in fields(SectorInfo))
        names.update(("sector_info", "strangeness", "isospin"))
        names.update(name for name in ("rot_idx", "obs_kind", "is_energy", "is_single_hadron")
                     if hasattr(self, name))
        role = self.__dict__.get("_role")
        if role is not None:
            names.update(role.public(self))
        return {name: getattr(self, name) for name in sorted(names)}

    def to_attrs(self) -> dict[str, Any]:
        role = self.__dict__.get("_role")
        if role is not None:
            return role.to_attrs(self)
        attrs = {"obs_kind": self.obs_kind, "sector_info": self.sector_info.to_dict()}
        joint = self.__dict__.get("_ensemble_key")
        if joint is not None:
            attrs["ensemble_key"] = list(joint.members)
        if self._latex_str is not None:
            attrs["latex_str"] = self._latex_str
        for name in ("irrep", "psq"):
            if getattr(self, name) is not None:
                attrs[name] = getattr(self, name)
        return attrs

    @classmethod
    def from_attrs(cls, base: "ObservableInfo", attrs) -> "ObservableInfo":
        composed = obs_kind_class(attrs.get("obs_kind"))
        if cls is ObservableInfo and isinstance(composed, ComposedInfoView):
            return composed.from_attrs(base, attrs)
        result = base.copy()
        result.sector_info = sector_from_attrs(attrs, default=base.sector_info)
        if attrs.get("latex_str") is not None:
            result.latex_str = attrs["latex_str"]
        return result

    @property
    def index(self):
        role = self.__dict__.get("_role")
        return self._index if role is None else role.context(self)["index"]

    @index.setter
    def index(self, value):
        if self.__dict__.get("_role") is not None:
            self._set_context("index", int(value))
        else:
            self._index = int(value)

    @property
    def latex_str(self) -> str:
        """LaTeX representation for plotting."""
        if self._latex_str is not None:
            return self._latex_str
        role = self.__dict__.get("_role")
        if role is not None:
            return role.default_latex(self)
        else:
            name = str(self.name).replace("_", r"\_")
            return rf"\text{{{name}}}"

    @latex_str.setter
    def latex_str(self, value: str):
        """Set LaTeX representation for plotting."""
        self._latex_str = value

    def replace(self, **fields: Any) -> "ObservableInfo":
        """A copy with ``fields`` changed; this info is untouched.

        The info-level counterpart of :meth:`SigmondData.reinterpret`, for
        building infos (``level.replace(energy_type="ecm")``). Identity fields
        cannot be set in place, so this is how a variant of an info is made.
        Fields are applied in the order given.
        """
        new = self.copy()
        for name, value in fields.items():
            if not hasattr(new, name):
                raise TypeError(f"{type(new).__name__} has no field {name!r}")
            setattr(new, name, value)
        return new

    def copy(self):
        """Return a shallow copy, bypassing __init__ validation."""
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        return new

    @classmethod
    def from_string(
        cls, obs_string: str, ensemble_info: EnsembleInfo = INDEP_ENSEMBLE
    ) -> "ObservableInfo":
        """
        Parse observable info from string format.

        Expected format: "name index op_type re_im"
        """
        parts = obs_string.strip().split()
        if len(parts) != 4:
            raise ValueError(f"Invalid observable string format: {obs_string}")

        name, index_str, op_type, re_im = parts
        try:
            index = int(index_str)
        except ValueError:
            raise ValueError(f"Invalid index in observable string: {index_str}")

        return cls(name, index, op_type, re_im, ensemble_info)

    def __eq__(self, other):
        if not isinstance(other, ObservableInfo):
            return False
        role = self.__dict__.get("_role")
        if role is not None or other.__dict__.get("_role") is not None:
            return role is other.__dict__.get("_role") and role.eq(self, other)
        return (
            self.name == other.name
            and self.index == other.index
            and self.op_type == other.op_type
            and self.re_im == other.re_im
            and self.ensemble_info == other.ensemble_info
            and self.sector_info == other.sector_info
        )

    def __hash__(self):
        """Make ObservableInfo hashable for use as dictionary keys."""
        role = self.__dict__.get("_role")
        if role is not None:
            return role.hash(self)
        return hash(
            (
                self.name,
                self.index,
                self.op_type,
                self.re_im,
                self.ensemble_info if self.ensemble_info else None,
                self.sector_info,
            )
        )

    def _repr_latex_(self):
        """LaTeX representation for Jupyter notebooks."""
        if self.latex_str:
            return f"${self.latex_str}$"
        else:
            return self.__str__()

    def __repr__(self):
        role = self.__dict__.get("_role")
        if role is not None:
            return role.repr(self)
        return f"ObservableInfo(name='{self.name}', index={self.index}, ensemble='{self.ensemble_info}', sector_info={self.sector_info!r})"

    def __str__(self):
        return f"{self.name} {self.index}"  # Simple MCObs string format


def _sector_facet(name):
    def get(info):
        return getattr(info.sector_info, name)

    def set_(info, value):
        info.sector_info = replace(info.sector_info, **{name: value})

    return property(get, set_)


for _field in fields(SectorInfo):
    setattr(ObservableInfo, _field.name, _sector_facet(_field.name))
ObservableInfo.strangeness = _sector_facet("S")
ObservableInfo._IDENTITY_ATTRS = frozenset(
    ("name", "index", "op_type", "re_im", "sector_info", "strangeness",
     *(_field.name for _field in fields(SectorInfo)))
)
