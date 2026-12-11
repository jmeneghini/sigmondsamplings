"""
ObservableCollection: A fast, queryable collection of observables.
"""

import copy as _copy
import importlib.util
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    TypeVar,
    cast,
    overload,
)

import lazy_loader as lazy
import numpy as np

from .data import SigmondData
from .observables.identity import derived_ref, duplicate_key_error, forbid_snapshot_edit
from .sampling import SigmondSampling

# ``pandas`` is only needed by ``to_dataframe``; defer it via lazy_loader so the
# info/unique/group/json query paths don't pay its ~0.2s import cost. Probe
# availability *before* ``lazy.load`` registers the lazy placeholder in
# ``sys.modules`` -- otherwise ``find_spec`` would trip the proxy and import it.
PANDAS_AVAILABLE = importlib.util.find_spec("pandas") is not None
pd = lazy.load("pandas")

if TYPE_CHECKING:
    from .stats import SamplingStats

    CollectionItem: TypeAlias = SigmondData
else:
    CollectionItem: TypeAlias = Any



def _by_key(items: Sequence[CollectionItem], values: Sequence[Any]) -> dict:
    """``{item.key: value}``, raising on a duplicate key with the competing estimates."""
    out: dict = {}
    for item, value in zip(items, values):
        key = item.key
        if key in out:
            competing = [i.estimate for i in items if i.key == key]
            raise duplicate_key_error(key, competing)
        out[key] = value
    return out


# TypeVar for fluent interface
T = TypeVar("T", bound="ObservableCollection")
ReturnType: TypeAlias = Literal["dict", "list", "numpy"]
ValuesInput: TypeAlias = Sequence[Any] | Mapping[Any, Any] | np.ndarray
ValueKey: TypeAlias = str | Callable[[CollectionItem], Any] | Sequence[Any]


def _is_membership_filter_value(value: Any, target_value: Any) -> bool:
    """Return whether ``value`` should be interpreted as a membership filter."""
    if isinstance(value, (list, set, frozenset)):
        return True
    return isinstance(value, tuple) and not isinstance(target_value, tuple)


class PandasExportMixin:
    """
    Mixin for exporting collection data to Pandas DataFrames.
    Separates I/O logic from the main collection.
    """

    dataframe_excluded_attrs: tuple[str, ...] = (
        "_latex_str",
        "op_type",
        "_index",
    )

    def to_dataframe(self, excluded_attrs: Iterable[str] | None = None) -> "pd.DataFrame":
        """
        Convert to pandas DataFrame dynamically.

        Args:
            excluded_attrs: Additional ObservableInfo attribute names to omit
                from the exported rows. These are merged with
                ``dataframe_excluded_attrs``.

        Returns:
            DataFrame with columns for ObsInfo attributes and data
        """
        if not PANDAS_AVAILABLE:
            raise ImportError(
                "pandas required for to_dataframe(). Install with: pip install pandas"
            )

        # Access _data from the main class
        data_source = getattr(self, "_data", [])

        if not data_source:
            return pd.DataFrame()

        excluded = set(self.dataframe_excluded_attrs)
        excluded.update(excluded_attrs or ())
        samp_val_attrs = ["full_sample_value", "mean", "error"]

        rows = []
        for s in data_source:
            # Base row with data value
            row = {"name": str(s.observable_info.name), "data_str": s.pdg_format()}
            for key in samp_val_attrs:
                if hasattr(s, key):
                    row[key] = getattr(s, key)
            sampling_info = getattr(s, "sampling_info", None)
            # Percentile intervals need real data and resamples (bootstrap or bins).
            if getattr(s, "is_complex", False) or (
                sampling_info is not None and sampling_info.method != "bootstrap"
            ):
                row["CI_lower"] = None
                row["CI_upper"] = None
            else:
                ci_lower, ci_upper = s.confidence_interval()
                row["CI_lower"] = ci_lower
                row["CI_upper"] = ci_upper
            # Dynamically add all available ObsInfo attributes
            # This replaces the hardcoded list of attributes
            obs_info = s.observable_info
            if hasattr(obs_info, "public_attributes"):
                attrs = obs_info.public_attributes()
            elif hasattr(obs_info, "__dict__"):
                attrs = vars(obs_info)
            elif hasattr(obs_info, "_asdict"):  # NamedTuple
                attrs = obs_info._asdict()
            else:
                # Fallback for other objects
                import dataclasses

                if dataclasses.is_dataclass(obs_info):
                    attrs = dataclasses.asdict(obs_info)
                else:
                    attrs = {}

            attrs = {key: value for key, value in attrs.items() if key not in excluded}
            # Display the ensemble by its slug rather than the EnsembleInfo repr.
            ensemble = attrs.get("ensemble_info")
            if ensemble is not None and hasattr(ensemble, "slug"):
                attrs["ensemble_info"] = ensemble.slug
            row.update(attrs)
            rows.append(row)

        return pd.DataFrame(rows)


class AttributeAccessor:
    """
    Provides safe, namespaced access to both properties (data) and methods (actions).

    Supports batch attribute writes two ways: replace() copies and returns a new
    collection, update() sets in place on the existing objects.

    Examples:
        # Reading (unchanged)
        names = collection.obs.name  # Returns ['n1', 'n2', ...]

        # Writing a copy (returns new collection)
        new_coll = collection.obs.replace(name='uniform_name')
        new_coll = collection.obs.replace(name=['n1', 'n2', ...])
        new_coll = collection.obs.replace(name=lambda obs: f'new_{obs.name}')

        # Writing in place (returns None, visible through every sharing collection)
        collection.filter(psq=0).obs.update(irrep='A1g')
    """

    def __init__(self, collection, target_extractor: Callable[[Any], Any]):
        self._collection = collection
        self._extractor = target_extractor

    @staticmethod
    def _is_numeric_value(value: Any) -> bool:
        """Fast numeric check for numpy-return optimization."""
        return isinstance(value, (int, float, np.number, bool))

    @staticmethod
    def _resolve_value(value: Any, idx: int, target: Any) -> Any:
        """Resolve one replace/update value for item *idx* against *target*."""
        if callable(value):
            return value(target)
        if isinstance(value, (list, tuple)):
            return value[idx]
        return value

    def _check_kwargs(self, kwargs: dict) -> None:
        """Reject empty kwargs and per-item lists that do not match the collection."""
        if not kwargs:
            raise ValueError("Must provide at least one attribute to set")
        for attr_name, value in kwargs.items():
            if isinstance(value, (list, tuple)) and len(value) != len(self._collection):
                raise ValueError(
                    f"List length for '{attr_name}' ({len(value)}) must match "
                    f"collection length ({len(self._collection)})"
                )

    def _edits(self, kwargs: dict) -> list[tuple[Any, Any]]:
        """Each row's (original target, edited clone), or an exception before any publish.

        Every value, callables included, is resolved against the *original* row,
        so the order of keyword arguments never matters. A setter that rejects a
        value raises here, while nothing has been changed.
        """
        self._check_kwargs(kwargs)
        edits = []
        for idx, sampling in enumerate(self._collection._data):
            target = self._extractor(sampling)
            values = {name: self._resolve_value(value, idx, target) for name, value in kwargs.items()}
            clone = target.copy() if callable(getattr(target, "copy", None)) else _copy.copy(target)
            for name, value in values.items():
                setattr(clone, name, value)
            edits.append((target, clone))
        return edits

    def replace(self, **kwargs) -> "ObservableCollection":
        """
        Replace one or more attributes and return a new collection.

        The originals are left untouched. Every value is resolved against the
        original row and validated for every row before the result is built, so a
        rejected value raises without producing a partial collection. A change of
        identity gives the row a new key and a ``reinterpret`` estimate ref; a
        presentation change keeps both. To put edited rows of a filtered scope back
        into the collection it came from, pass them to
        :meth:`ObservableCollection.rebind`.

        Args:
            **kwargs: Attribute-value pairs to replace. Values can be:
                - Scalar: Applied to all items
                - List/tuple: One per item (must match collection length)
                - Callable: Called with the original target object

        Returns:
            New ObservableCollection with replaced attribute values

        Raises:
            ValueError: If list length doesn't match collection length

        Examples:
            new_coll = collection.obs.replace(name='uniform_name')
            new_coll = collection.obs.replace(name=['n1', 'n2', ...])
            new_coll = collection.obs.replace(name=lambda obs: f'new_{obs.name}')
            new_coll = collection.obs.replace(name='test', index=99)
        """
        edits = self._edits(kwargs)
        new_samplings = []
        for sampling, (target, clone) in zip(self._collection._data, edits):
            if target is sampling.observable_info:
                # A metadata-only view, preserving concrete/lazy type.
                new_samplings.append(sampling.with_observable_info(clone))
            elif target is sampling:
                new_samplings.append(clone)
            elif target is sampling.sampling_info:
                new_sampling = sampling.copy()
                new_sampling.sampling_info = clone
                new_samplings.append(new_sampling)
            else:
                raise TypeError("replace supports the obs, samp and val namespaces")
        return self._collection._fast_load(new_samplings, self._collection._return_type)

    def update(self, **kwargs) -> None:
        """
        Set one or more attributes in place, on the existing objects.

        The in-place counterpart of :meth:`replace`, taking the same value forms.
        The whole batch is validated on copies first, so a rejected value leaves
        every row unchanged. Because ``filter`` returns a collection over the
        *same* observables, updating a filtered scope is visible in the collection
        it was filtered from.

        An update that would change an observable's key raises
        :class:`~sigmondsamplings.identity.SnapshotEditError` and changes nothing:
        every holder of that observable would see its identity change. Use
        ``parent.rebind(scope, scope.obs.replace(...))``, which returns a new
        collection and leaves the original intact. Presentation fields such as
        ``latex_str`` can still be updated in place.

        Args:
            **kwargs: Attribute-value pairs to set, as for :meth:`replace`.

        Raises:
            ValueError: If no attributes are given, or a list length doesn't match
                the collection length.
        """
        edits = self._edits(kwargs)
        rekeyed = []
        for sampling, (target, clone) in zip(self._collection._data, edits):
            if target is sampling.observable_info and clone.key != target.key:
                rekeyed.append((sampling, sampling.estimate, clone.key))
        if rekeyed:
            forbid_snapshot_edit(
                f"obs.update would change the key of {len(rekeyed)} observable(s) in place; use "
                "collection.rebind(scope, scope.obs.replace(...)), which returns a new collection",
                depth=2,
            )
        for target, clone in edits:
            if hasattr(clone, "__dict__"):
                target.__dict__.clear()
                target.__dict__.update(clone.__dict__)
            else:
                for name in kwargs:
                    setattr(target, name, getattr(clone, name))
        for sampling, estimate, key in rekeyed:
            sampling.__dict__["_estimate"] = derived_ref("reinterpret", [estimate], dict(key=key))

        self._collection.clear_shared_attr_cache()

    def __getattr__(self, name):
        # 1. Safety check on empty collection
        if not self._collection._data:
            if self._collection.return_type == "dict":
                return {}
            if self._collection.return_type == "numpy":
                return np.array([])
            return []

        # 2. Peek at the first item to check the type of the attribute
        first_item = self._collection._data[0]
        first_target = self._extractor(first_item)

        if not hasattr(first_target, name):
            raise AttributeError(f"'{type(first_target).__name__}' has no attribute '{name}'")

        sample_attr = getattr(first_target, name)

        # 3. CASE A: It is a Method/Callable -> Return a wrapper function
        if callable(sample_attr):

            def method_proxy(*args, **kwargs):
                results = []
                for item in self._collection._data:
                    target = self._extractor(item)
                    method = getattr(target, name)
                    results.append(method(*args, **kwargs))

                # Format return based on preference
                if self._collection.return_type == "dict":
                    return _by_key(self._collection._data, results)
                return results

            return method_proxy

        # 4. CASE B: It is a Property/Data -> Return the values immediately
        values = [getattr(self._extractor(item), name) for item in self._collection._data]

        if self._collection.return_type == "dict":
            return _by_key(self._collection._data, values)
        if self._collection.return_type == "numpy":
            if values and self._is_numeric_value(values[0]):
                arr = np.asarray(values)
                if arr.dtype != object:
                    return arr
        return values


class ObservableCollection(PandasExportMixin):
    """
    A queryable collection of observables with fast filtering and iteration.

    Provides convenient filtering, iteration, and conversion methods for observables.
    Uses __slots__ for memory efficiency and fast attribute access.
    """

    __slots__ = ("_data", "_return_type", "_shared_attr_cache", "_mutation_version")

    def __init__(self, data: Iterable[CollectionItem], return_type: ReturnType = "numpy"):
        """
        Initialize ObservableCollection, preserving order and every occurrence.

        Two estimates of one quantity (same key, different estimate refs) are
        both kept; so is the same object passed twice. :meth:`to_dict` and
        native export reject a duplicate key, naming the competing estimates.

        Args:
            data: List of SigmondSampling objects
            return_type: Return type for attribute access - 'dict', 'list', or 'numpy'
        """
        self._data = list(data)
        if any(getattr(item, "ndim", 0) for item in self._data):
            raise TypeError(
                "collections hold single observables; call .to_collection() on an N-D array"
            )

        # Validate and set return type
        if return_type not in ("dict", "list", "numpy"):
            raise ValueError("return_type must be 'dict', 'list', or 'numpy'")
        self._return_type = return_type
        self._shared_attr_cache = {}
        self._mutation_version = [0]

    @classmethod
    def _fast_load(cls: type[T], data: list[CollectionItem], return_type: ReturnType) -> T:
        """
        Internal constructor to bypass validation/deduplication for trusted data.
        Used by filter/sort methods to return new instances efficiently.
        """
        instance = cls.__new__(cls)
        instance._data = data
        instance._return_type = return_type
        instance._shared_attr_cache = {}
        instance._mutation_version = [0]
        return instance

    def _view(self: T, data: list[CollectionItem]) -> T:
        """Return a shallow view sharing only the underlying mutation version."""
        instance = self._fast_load(data, self._return_type)
        instance._mutation_version = self._mutation_version
        return instance

    def __getstate__(self) -> dict[str, Any]:
        """Drop transient cache entries when pickling collection subclasses."""
        state = {
            "_data": self._data,
            "_return_type": self._return_type,
            "_shared_attr_cache": {},
            "_mutation_version": [0],
        }
        instance_dict = getattr(self, "__dict__", None)
        if instance_dict is not None:
            state["__dict__"] = instance_dict.copy()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        instance_dict = state.pop("__dict__", None)
        self._data = state["_data"]
        self._return_type = state["_return_type"]
        self._shared_attr_cache = {}
        self._mutation_version = [0]
        if instance_dict is not None:
            self.__dict__.update(instance_dict)

    def copy(self: T) -> T:
        """Return a copy with each contained SigmondSampling copied independently."""
        return self._fast_load([s.copy() for s in self._data], self._return_type)

    def materialize(self: T) -> T:
        """
        Materialize any lazy observables in place and return this collection.

        Eager observables are left unchanged.
        """
        for sampling in self._data:
            materialize = getattr(sampling, "materialize", None)
            if materialize is not None:
                materialize()
        return self

    def as_energy_levels(
        self,
        *,
        skip_missing_particles: bool = True,
        return_type: str | None = None,
    ):
        """
        Return this collection as an energy-level collection.

        Conversion delegates to each observable's ``as_energy_level`` method and
        therefore remains metadata-only for lazy samplings.
        """
        from .energy.collection import (
            MultiEnsembleEnergyCollection,
            SingleEnsembleEnergyCollection,
        )
        from .ensemble_collection import MultiEnsembleCollection

        out_return_type = self._return_type if return_type is None else return_type
        collection_cls = (
            MultiEnsembleEnergyCollection
            if isinstance(self, MultiEnsembleCollection)
            else SingleEnsembleEnergyCollection
        )
        return collection_cls.from_collection(
            self,
            skip_missing_particles=skip_missing_particles,
            return_type=out_return_type,
        )

    @property
    def return_type(self) -> ReturnType:
        """Get the return type for attribute access ('dict' or 'list')."""
        return self._return_type

    @return_type.setter
    def return_type(self, value: ReturnType) -> None:
        if value not in ("dict", "list", "numpy"):
            raise ValueError("return_type must be 'dict', 'list', or 'numpy'")
        self._return_type = value

    @property
    def obs(self) -> AttributeAccessor:
        """
        Namespace for ObservableInfo attributes.
        Usage: collection.obs.irrep -> ['A1g', ...]
        """
        return AttributeAccessor(self, lambda s: s.observable_info)

    @property
    def samp(self) -> AttributeAccessor:
        """
        Namespace for SamplingInfo attributes.
        Usage: collection.samp.method -> ['bootstrap', ...]
        """
        return AttributeAccessor(self, lambda s: s.sampling_info)

    @property
    def val(self) -> AttributeAccessor:
        """
        Namespace for Data/Value attributes.
        Usage: collection.val.mean -> [0.5, 0.6, ...]
        """
        return AttributeAccessor(self, lambda s: s)

    def filter(
        self: T,
        predicate: Callable[[Any], bool] | None = None,
        **kwargs: Any,
    ) -> T:
        """
        Filter observables by attributes or direct object comparison.

        When both predicate and kwargs are provided, they are combined with AND logic
        (all conditions must be satisfied).

        Attribute values can be:
            - Single value: exact match (e.g., irrep="A1g")
            - List/tuple/set: membership test (e.g., irrep=["A1g", "T1u"])

        Examples:
            collection.filter(irrep="A1g", psq=0)  # Exact match
            collection.filter(irrep=["A1g", "T1u"], psq=[0, 1, 2])  # Membership
            collection.filter(ensemble_info=[ens1, ens2])  # Multiple ensembles
            collection.filter(predicate=lambda obs: obs.level_index < 5, irrep="A1g")  # Combined
        """
        # Return shallow copy if no filters provided
        if predicate is None and not kwargs:
            return self._view(self._data[:])

        if not self._data:
            return self._view([])

        # Prepare attribute-based criteria
        direct_checks, obs_filters, samp_filters = self._prepare_criteria(kwargs)

        filtered = [
            samp
            for samp in self._data
            if self._matches(samp, predicate, direct_checks, obs_filters, samp_filters)
        ]

        return self._view(filtered)

    def _normalize_values(
        self, values: ValuesInput
    ) -> list[Any]:
        """Normalize values input to a list aligned with _data ordering."""
        if isinstance(values, Mapping):
            value_mapping = cast(Mapping[Any, Any], values)
            try:
                values_list = [value_mapping[item.observable_info] for item in self._data]
            except KeyError as exc:
                raise ValueError(
                    "Mapping values must contain every collection observable_info key"
                ) from exc
        else:
            values_list = list(values)
        if len(values_list) != len(self._data):
            raise ValueError("Values length must match number of observables")
        return values_list

    def _resolve_values(
        self,
        key: ValueKey | None,
        values: ValuesInput | None,
    ) -> list[Any]:
        """Resolve a named, computed, or explicit value for every collection item."""
        if values is not None:
            return self._normalize_values(values)
        if key is None:
            raise ValueError("Provide key or values")
        if isinstance(key, str):
            return self._attr_values(key)
        if callable(key):
            key_func = cast(Callable[[CollectionItem], Any], key)
            return [key_func(item) for item in self._data]
        return self._normalize_values(key)

    def _attr_values(self, attr: str) -> list[Any]:
        """
        Collect attribute values from samplings or their metadata.

        Searches across namespaces in order: val, obs, samp.
        Returns a plain list (not formatted by return_type) for internal use.
        """
        if not self._data:
            return []

        # Try each accessor in order: val (SigmondSampling), obs (ObservableInfo), samp (SamplingInfo)
        accessors = [self.val, self.obs, self.samp]

        for accessor in accessors:
            try:
                result = getattr(accessor, attr)
                # AttributeAccessor returns formatted results based on return_type
                # We need to normalize back to a list for internal use
                if isinstance(result, dict):
                    # Dict return type - extract values in data order
                    return list(result.values())
                if isinstance(result, np.ndarray):
                    return result.tolist()
                if isinstance(result, list):
                    # Plain list (non-numeric AttributeAccessor return)
                    return result
            except AttributeError:
                # Attribute not found in this namespace, try next
                continue

        # Fallback: try observable_info with default None
        return [getattr(s.observable_info, attr, None) for s in self._data]

    def shared_attr(
        self,
        key: ValueKey | None = None,
        *,
        values: ValuesInput | None = None,
        default: Any = None,
        strict: bool = False,
        cache: bool = True,
    ) -> Any:
        """
        Return a shared attribute value if all entries match.
        After mutating data that could affect shared attributes,
        call this with strict=True and cache=False to validate and refresh cache.

        Args:
            key: Attribute name, callable mapping sampling -> value, or a values sequence.
                Use a callable or values for autocomplete-friendly access.
            values: Explicit values sequence (e.g., collection.obs.ensemble_info).
            default: Value to return if not shared (when strict=False).
            strict: If True, raise ValueError when values differ.
            cache: Cache results by key when possible.

        Examples:
            # Autocomplete-friendly
            collection.shared_attr(values=collection.obs.ensemble_info, strict=True)

            # Callable
            collection.shared_attr(lambda s: s.sampling_info, strict=True)

            # Attribute name
            collection.shared_attr("ensemble_info", default=None)
        """
        cache_key = None
        if values is None and cache and isinstance(key, str):
            cache_key = key
            cached = self._shared_attr_cache.get(cache_key)
            if cached is not None and cached[0] == self._mutation_version[0]:
                return cached[1]
        values_list = self._resolve_values(key, values)

        if not values_list:
            return default

        first_val = values_list[0]
        all_same = True
        for val in values_list[1:]:
            if isinstance(first_val, np.ndarray) or isinstance(val, np.ndarray):
                if not np.array_equal(first_val, val):
                    all_same = False
                    break
            elif val != first_val:
                all_same = False
                break

        if not all_same:
            if strict:
                raise ValueError("Values are not shared across the collection")
            if cache_key is not None:
                self._shared_attr_cache[cache_key] = (self._mutation_version[0], default)
            return default

        if cache_key is not None:
            self._shared_attr_cache[cache_key] = (self._mutation_version[0], first_val)
        return first_val

    def clear_shared_attr_cache(self) -> None:
        """Invalidate cached shared attributes across all shallow views."""
        self._shared_attr_cache.clear()
        self._mutation_version[0] += 1

    def group_by(
        self,
        key: ValueKey | None = None,
        *,
        values: ValuesInput | None = None,
    ) -> dict[Hashable, T]:
        """
        Group samplings by a key or provided values.

        Args:
            key: Attribute name, callable mapping sampling -> group key, or values sequence.
                Use a callable or values for autocomplete-friendly access.
            values: Explicit values sequence (e.g., collection.obs.ensemble_info).

        Returns:
            Dict mapping group key -> collection of the same type.

        Examples:
            # Group by an attribute string
            collection.group_by("ensemble_info")

            # Group by a tuple key
            collection.group_by(lambda s: (s.observable_info.ensemble_info, s.sampling_info))

            # Autocomplete-friendly
            collection.group_by(values=collection.obs.irrep)
        """
        values_list = self._resolve_values(key, values)

        groups: dict[Hashable, list[CollectionItem]] = {}
        for sampling, group_key in zip(self._data, values_list):
            try:
                hash(group_key)
            except TypeError as exc:
                raise TypeError("Group keys must be hashable") from exc
            group_key = cast(Hashable, group_key)
            groups.setdefault(group_key, []).append(sampling)

        return cast(
            dict[Hashable, T],
            {group_key: self._view(group) for group_key, group in groups.items()},
        )

    def unique(
        self,
        key: ValueKey | None = None,
        *,
        values: ValuesInput | None = None,
    ) -> list[Any] | np.ndarray:
        """
        Get unique values for a key or provided values.

        Works identically to group_by for extracting values, but returns only the
        unique values in the collection's return_type format.

        Args:
            key: Attribute name, callable mapping sampling -> value, or values sequence.
                Use a callable or values for autocomplete-friendly access.
            values: Explicit values sequence (e.g., collection.obs.ensemble_info).

        Returns:
            Unique values formatted according to return_type:
            - "list": List of unique values (order preserved)
            - "numpy": NumPy array of unique values

        Examples:
            # Get unique ensemble_info values
            collection.unique("ensemble_info")

            # Get unique irrep values using autocomplete
            collection.unique(values=collection.obs.irrep)

            # Get unique composite keys
            collection.unique(lambda s: (s.observable_info.irrep, s.observable_info.psq))
        """
        values_list = self._resolve_values(key, values)

        # Get unique values while preserving order
        seen = set()
        unique_values = []
        for value in values_list:
            # Handle unhashable types
            try:
                if value not in seen:
                    seen.add(value)
                    unique_values.append(value)
            except TypeError:
                # Value is unhashable, check manually
                if value not in unique_values:
                    unique_values.append(value)

        if len(unique_values) == 0:
            return []

        # Format return based on return_type
        # Sort with None-safe key (None values sort first)
        try:
            if self._return_type == "numpy":
                if unique_values and AttributeAccessor._is_numeric_value(unique_values[0]):
                    # For numpy with numeric values, use np.sort (handles None as NaN)
                    arr = np.array(unique_values)
                    return np.sort(arr)
            return sorted(unique_values, key=lambda x: (x is not None, x))
        except TypeError:
            # If still can't sort (e.g., mixed incompatible types), return unsorted
            return unique_values

    def find(
        self,
        predicate: Callable[[Any], bool] | None = None,
        **kwargs: Any,
    ) -> CollectionItem | None:
        """
        Find first sampling matching predicate or attribute criteria.

        When both predicate and kwargs are provided, they are combined with AND logic
        (all conditions must be satisfied).

        Examples:
            collection.find(irrep="A1g", psq=0)  # Find first matching attributes
            collection.find(predicate=lambda obs: obs.level_index < 5)  # Find by predicate
            collection.find(predicate=lambda obs: obs.level_index < 5, irrep="A1g")  # Combined
        """
        if not self._data:
            return None

        # Return first element if no filters
        if predicate is None and not kwargs:
            return self._data[0]

        # Prepare attribute-based criteria
        direct_checks, obs_filters, samp_filters = self._prepare_criteria(kwargs)

        for samp in self._data:
            if self._matches(samp, predicate, direct_checks, obs_filters, samp_filters):
                return samp

        return None

    def sort(
        self: T,
        key: str | Callable[[CollectionItem], Any] | Sequence[str] | None = None,
        *,
        values: ValuesInput | None = None,
        reverse: bool = False,
        nulls_last: bool = False,
    ) -> T:
        """
        Sort collection by key or provided values.
        Returns a NEW instance (Immutable).

        Args:
            key: Attribute name(s), callable, or values sequence.
                 Can be a string, list of strings, or callable.
            values: Explicit values sequence (e.g., collection.obs.psq).
            reverse: If True, sort in descending order.
            nulls_last: If True, None values sort last; if False (default), None values sort first.

        Returns:
            New sorted collection of the same type.

        Examples:
            # Sort by single attribute
            collection.sort(key="psq")

            # Sort by multiple attributes (psq first, then irrep)
            collection.sort(key=["psq", "irrep"])

            # Sort with None values last
            collection.sort(key="level_index", nulls_last=True)

            # Custom key function
            collection.sort(key=lambda s: s.observable_info.psq)

            # Autocomplete-friendly using values
            collection.sort(values=collection.obs.psq)
        """
        if values is None and key is None:
            raise ValueError("Provide key or values")

        if not self._data:
            return self._view([])

        # Determine the sort key function
        if values is not None:
            # Pair each sampling with its corresponding value
            values_list = self._normalize_values(values)
            paired = list(zip(self._data, values_list))

            # Sort with None-safe key
            def safe_sort_key(pair):
                val = pair[1]
                return self._none_safe_sort_value(val, nulls_last, reverse)

            sorted_pairs = sorted(paired, key=safe_sort_key, reverse=reverse)
            new_data = [s for s, _ in sorted_pairs]
        elif callable(key):
            # Custom function - wrap with None handling
            key_func = cast(Callable[[CollectionItem], Any], key)

            def safe_sort_key(s):
                return self._none_safe_sort_value(key_func(s), nulls_last, reverse)

            new_data = sorted(self._data, key=safe_sort_key, reverse=reverse)
        else:
            # String or list of strings - use existing composite key builder
            if key is None:
                raise ValueError("Provide key or values")
            attr_key = cast(str | Sequence[str], key)
            sort_key = self._build_composite_sort_key(
                attr_key,
                nulls_last=nulls_last,
                reverse=reverse,
            )
            new_data = sorted(self._data, key=sort_key, reverse=reverse)

        return self._view(new_data)

    @staticmethod
    def _matches(
        sampling: CollectionItem,
        predicate: Callable[[Any], bool] | None,
        direct_checks: Sequence[Callable[[CollectionItem], bool]],
        obs_filters: Sequence[tuple[str, Any]],
        samp_filters: Sequence[tuple[str, Any]],
    ) -> bool:
        """Return whether one item satisfies all collection filter criteria."""
        return (
            (predicate is None or predicate(sampling.observable_info))
            and all(check(sampling) for check in direct_checks)
            and all(
                getattr(sampling.observable_info, attr, None) == value
                for attr, value in obs_filters
            )
            and all(
                getattr(sampling.sampling_info, attr, None) == value
                for attr, value in samp_filters
            )
        )

    def _prepare_criteria(
        self,
        kwargs: dict[str, Any],
    ) -> tuple[
        list[Callable[[CollectionItem], bool]],
        list[tuple[str, Any]],
        list[tuple[str, Any]],
    ]:
        """
        Internal helper to parse kwargs into direct object checks and attribute filters.
        Routes attributes to ObservableInfo or SamplingInfo based on first item inspection.

        Supports list values for membership testing:
            - irrep="A1g" -> exact match
            - irrep=["A1g", "T1u"] -> membership test (any of these values)

        Returns:
            (direct_checks, obs_filters, samp_filters)
        """
        direct_checks = []
        obs_filters = []
        samp_filters = []

        # 1. Direct Object Matching (pop from kwargs so they aren't treated as attributes)
        if "sampling_info" in kwargs:
            target = kwargs.pop("sampling_info")
            direct_checks.append(lambda s, t=target: s.sampling_info == t)

        if "observable_info" in kwargs:
            target = kwargs.pop("observable_info")
            direct_checks.append(lambda s, t=target: s.observable_info == t)

        # If we have no data to inspect, we can't route attributes.
        # Return what we have; the caller handles the empty data case.
        if not self._data or not kwargs:
            return direct_checks, obs_filters, samp_filters

        # 2. Attribute Routing (Inspection Strategy)
        first_item = self._data[0]

        for k, v in kwargs.items():
            # Determine which object has this attribute
            if hasattr(first_item.observable_info, k):
                target_value = self._first_non_none_attr_value(k, namespace="obs")
                is_sequence = _is_membership_filter_value(v, target_value)
                if is_sequence:
                    val_set = set(v)
                    direct_checks.append(
                        lambda s, attr=k, vals=val_set: (
                            getattr(s.observable_info, attr, None) in vals
                        )
                    )
                else:
                    obs_filters.append((k, v))
            elif hasattr(first_item.sampling_info, k):
                target_value = self._first_non_none_attr_value(k, namespace="samp")
                is_sequence = _is_membership_filter_value(v, target_value)
                if is_sequence:
                    val_set = set(v)
                    direct_checks.append(
                        lambda s, attr=k, vals=val_set: getattr(s.sampling_info, attr, None) in vals
                    )
                else:
                    samp_filters.append((k, v))
            else:
                # Fallback: Assume it's an ObsInfo attribute
                is_sequence = isinstance(v, (list, set, frozenset))
                if is_sequence:
                    val_set = set(v)
                    direct_checks.append(
                        lambda s, attr=k, vals=val_set: (
                            getattr(s.observable_info, attr, None) in vals
                        )
                    )
                else:
                    obs_filters.append((k, v))

        return direct_checks, obs_filters, samp_filters

    def _first_non_none_attr_value(self, attr: str, *, namespace: str) -> Any:
        """Return the first non-None metadata attr value for type-sensitive filtering."""
        if namespace == "obs":
            def getter(sampling):
                return getattr(sampling.observable_info, attr, None)
        elif namespace == "samp":
            def getter(sampling):
                return getattr(sampling.sampling_info, attr, None)
        else:
            raise ValueError(f"Unknown namespace: {namespace}")

        first_value = None
        for sampling in self._data:
            value = getter(sampling)
            if first_value is None:
                first_value = value
            if value is not None:
                return value
        return first_value

    @staticmethod
    def _none_safe_sort_value(value: Any, nulls_last: bool, reverse: bool) -> tuple[bool, Any]:
        """Decorate a value so null placement stays fixed when order reverses."""
        is_none = value is None
        null_flag = is_none != reverse if nulls_last else is_none == reverse
        return null_flag, value

    def _build_composite_sort_key(
        self,
        by: str | Sequence[str],
        *,
        nulls_last: bool = False,
        reverse: bool = False,
    ) -> Callable[[CollectionItem], tuple[tuple[bool, Any], ...]]:
        """
        Internal helper to build a sort key function.
        Inspects the first item to find where attributes live.

        Args:
            by: Attribute name(s) to sort by
            nulls_last: If True, None values sort last; if False, None values sort first
        """
        if isinstance(by, str):
            by = [by]

        first_item = self._data[0]
        extractors = []

        for attr in by:
            # Priority 1: Check SigmondSampling itself
            if hasattr(first_item, attr):
                extractors.append(lambda s, a=attr: getattr(s, a))

            # Priority 2: Check ObservableInfo
            elif hasattr(first_item.observable_info, attr):
                extractors.append(lambda s, a=attr: getattr(s.observable_info, a))

            # Priority 3: Check SamplingInfo
            elif hasattr(first_item.sampling_info, attr):
                extractors.append(lambda s, a=attr: getattr(s.sampling_info, a))

            else:
                raise AttributeError(
                    f"Attribute '{attr}' not found in SigmondSampling, ObservableInfo, or SamplingInfo"
                )

        # Return optimized key function that handles None values
        # Using tuple (is_none, value) ensures None sorts first (False < True)
        # or last (True > False) depending on nulls_last
        def safe_key(sampling):
            return tuple(
                self._none_safe_sort_value(val, nulls_last, reverse)
                for val in (ex(sampling) for ex in extractors)
            )

        return safe_key

    def filter_data(
        self: T,
        predicate: Callable[[CollectionItem], bool] | None = None,
        min_val: Any = None,
        max_val: Any = None,
        **kwargs: Any,
    ) -> T:
        """
        Filter observables based on their data values (full_sample_value).

        When both predicate and other arguments are provided, they are combined with AND logic
        (all conditions must be satisfied).

        Args:
            predicate: Callable that takes a SigmondSampling and returns bool.
            min_val: Minimum value (inclusive). Can be float/int or another SigmondSampling.
            max_val: Maximum value (inclusive). Can be float/int or another SigmondSampling.
            **kwargs: Comparison operators:
                - gt: Greater than
                - lt: Less than
                - ge: Greater than or equal
                - le: Less than or equal
                - eq: Equal to
                - ne: Not equal to

        Returns:
            New ObservableCollection with filtered results

        Examples:
            # Filter by range
            collection.filter_data(min_val=0.5, max_val=1.5)

            # Filter using predicate function
            collection.filter_data(predicate=lambda s: s.full_sample_value > 0.5)

            # Filter using comparison operators
            collection.filter_data(gt=0.5)
            collection.filter_data(lt=1.5, gt=0.5)

            # Filter against another sampling's value
            collection.filter_data(gt=reference_sampling)

            # Combine predicate with other filters
            collection.filter_data(predicate=lambda s: s.mean > 0, min_val=0.5)
        """

        def get_value(val):
            return val.full_sample_value if isinstance(val, SigmondSampling) else val

        # Build list of check functions
        value_checks = []  # Checks on full_sample_value
        sampling_checks = []  # Checks on entire SigmondSampling

        # Add predicate check if provided
        if predicate is not None:
            sampling_checks.append(predicate)

        # Add min_val check
        if min_val is not None:
            v_min = get_value(min_val)
            value_checks.append(lambda v: v >= v_min)

        # Add max_val check
        if max_val is not None:
            v_max = get_value(max_val)
            value_checks.append(lambda v: v <= v_max)

        # Add comparison operator checks
        ops = {
            "gt": lambda t: lambda v: v > t,
            "lt": lambda t: lambda v: v < t,
            "ge": lambda t: lambda v: v >= t,
            "le": lambda t: lambda v: v <= t,
            "eq": lambda t: lambda v: v == t,
            "ne": lambda t: lambda v: v != t,
        }

        unknown_ops = set(kwargs).difference(ops)
        if unknown_ops:
            supported = ", ".join(sorted(ops))
            unknown = ", ".join(sorted(unknown_ops))
            raise ValueError(f"Unknown comparison operator(s): {unknown}. Supported: {supported}")

        for op, target in kwargs.items():
            target_val = get_value(target)
            value_checks.append(ops[op](target_val))

        # Apply all checks with AND logic
        filtered = [
            samp
            for samp in self._data
            if all(chk(samp) for chk in sampling_checks)
            and all(chk(samp.full_sample_value) for chk in value_checks)
        ]

        return self._view(filtered)

    def find_data(
        self,
        mode: Literal["min", "max", "closest"],
        target: Any = None,
        key: str | Callable[[CollectionItem], Any] | None = None,
    ) -> CollectionItem | None:
        """
        Find a single sampling based on data value criteria.

        Args:
            mode: Search mode (required) - 'min', 'max', 'closest'
                - 'min': Find sampling with minimum value (default: full_sample_value)
                - 'max': Find sampling with maximum value (default: full_sample_value)
                - 'closest': Find sampling closest to target value
            target: Target value for 'closest' mode. Can be float/int or SigmondSampling.
            key: Optional callable or attribute name to extract comparison value.
                 Default: 'full_sample_value'
                 Can be: 'mean', 'std', 'error', or custom function

        Returns:
            Single SigmondSampling object, or None if not found

        Examples:
            # Find min/max by full_sample_value
            collection.find_data(mode='min')
            collection.find_data(mode='max')

            # Find min/max by other attributes
            collection.find_data(mode='min', key='error')
            collection.find_data(mode='max', key=lambda s: s.mean / s.error)

            # Find closest to value
            collection.find_data(mode='closest', target=1.0)
            collection.find_data(mode='closest', target=reference_sampling)
        """
        if not self._data:
            return None

        def get_value(val):
            return val.full_sample_value if isinstance(val, SigmondSampling) else val

        if key is None:

            def key_func(s):
                return s.full_sample_value
        elif callable(key):
            key_func = cast(Callable[[CollectionItem], Any], key)
        else:

            def key_func(s):
                return getattr(s, key)

        if mode == "min":
            return min(self._data, key=key_func)
        elif mode == "max":
            return max(self._data, key=key_func)
        elif mode == "closest":
            if target is None:
                raise ValueError("target must be provided for mode='closest'")
            target_val = get_value(target)

            def distance(sampling: CollectionItem) -> float:
                return float(abs(key_func(sampling) - target_val))

            return min(self._data, key=distance)
        else:
            raise ValueError(f"Unknown mode '{mode}'. Options: 'min', 'max', 'closest'")

    def sort_data(
        self: T,
        key: str | Callable[[CollectionItem], Any] = "full_sample_value",
        reverse: bool = False,
    ) -> T:
        """
        Sort collection by data values.

        Args:
            key: Data attribute to sort by (default: 'full_sample_value').
                Options: 'full_sample_value', 'mean', 'std', 'error'
                Can also be a callable that takes SigmondSampling and returns sortable value.
            reverse: If True, sort in descending order (default: False)

        Returns:
            Copy of ObservableCollection sorted by specified data

        Examples:
            # Sort by full sample value (ascending)
            collection.sort_data()

            # Sort by mean (descending)
            collection.sort_data(key='mean', reverse=True)

            # Sort by error
            collection.sort_data(key='error')

            # Custom sort key
            collection.sort_data(key=lambda s: s.mean / s.error)

            # Method chaining
            collection.filter_data(gt=0.5).sort_data()
        """
        if not callable(key):
            valid_keys = ["full_sample_value", "mean", "std", "error"]
            if key not in valid_keys:
                raise ValueError(f"key must be one of {valid_keys} or a callable function")
        return self.sort(key=key, reverse=reverse)

    def rebind(self: T, scope: "ObservableCollection", replacement: Iterable[CollectionItem]) -> T:
        """A new collection with ``scope``'s rows replaced by ``replacement``'s.

        ``scope`` must be drawn from this collection (by :meth:`filter`,
        indexing, ...): its rows are matched to this collection's by object, in
        order, so ownership is explicit. ``replacement`` gives one row per scope
        row, usually ``scope.obs.replace(...)``. This collection is unchanged.

        Examples:
            >>> scope = levels.filter(psq=0)
            >>> levels = levels.rebind(scope, scope.obs.replace(irrep="A1g"))
        """
        replacement = list(replacement)
        scope_rows = list(scope)
        if len(replacement) != len(scope_rows):
            raise ValueError(
                f"replacement has {len(replacement)} rows for a scope of {len(scope_rows)}"
            )
        positions: dict[int, list[int]] = {}
        for i, row in enumerate(self._data):
            positions.setdefault(id(row), []).append(i)
        data = list(self._data)
        for row, new in zip(scope_rows, replacement):
            free = positions.get(id(row))
            if not free:
                raise ValueError(f"scope row {row.key} is not a row of this collection")
            data[free.pop(0)] = new
        return self._fast_load(data, self._return_type)

    def lookup(self, key, *, estimate=None) -> CollectionItem:
        """The unique row with observable ``key`` (and ``estimate``, when given).

        ``key`` is an :class:`~sigmondsamplings.identity.ObservableKey` or an
        info, whose key is used. Unlike :meth:`find`, which returns the first
        match, an ambiguous key raises, naming the competing estimates; pass
        ``estimate=`` to choose one.

        Raises:
            KeyError: If no row matches.
            ValueError: If rows with different estimates match.
        """
        from .observables.info import ObservableInfo

        if isinstance(key, ObservableInfo):
            key = key.key
        rows = [s for s in self._data if s.key == key and (estimate is None or s.estimate == estimate)]
        if not rows:
            raise KeyError(f"no observable with key {key}" + ("" if estimate is None else f" and estimate {estimate}"))
        estimates = list(dict.fromkeys(row.estimate for row in rows))
        if len(estimates) > 1:
            raise duplicate_key_error(key, estimates)
        return rows[0]

    def to_list(self) -> list[CollectionItem]:
        """Return list of SigmondSampling objects."""
        return self._data[:]

    def to_dict(self) -> dict:
        """Return a dictionary mapping each observable key to its observable.

        Keys are :class:`~sigmondsamplings.identity.ObservableKey` values, whose
        ``str`` is the native ``name index`` spelling. Raises ``ValueError`` if
        two rows share a key, naming their estimates.
        """
        return _by_key(self._data, self._data)

    def to_numpy(self) -> "np.ndarray":
        """Return NumPy array of data values.
        Shape: (N, M)
            where N is number of observables and M is the sample size
            (num_resamplings + 1 for SigmondSampling, num_bins for SigmondBins)."""
        if not self._data:
            return np.array([])
        try:
            self.shared_attr(lambda s: len(s.data), strict=True)
        except ValueError:
            raise ValueError(
                "All samplings must have the same sample length to convert to NumPy array."
            )
        return np.array([np.asarray(samp.data) for samp in self._data])

    def to_hdf5(
        self,
        filename: str,
        overwrite: bool = False,
        group: str = "data",
        mode: Literal["a", "w"] = "a",
        create_backups: bool = True,
    ) -> None:
        """
        Export collection data to HDF5 file in Sigmond format.

        If the collection holds ``SigmondSampling`` objects, the result is a Sigmond
        samplings file. If it holds ``SigmondBins`` objects, a Sigmond bins file is
        written instead. Mixed collections are rejected.

        Args:
            filename: Path to output HDF5 file
            overwrite: In ``"w"`` mode, replace an existing file. In ``"a"``
                mode, replace colliding observables.
            group: HDF5 root group to store data under (default: "data")
            mode: ``"w"`` writes a new file; ``"a"`` appends to an existing
                file, creating it when needed.
            create_backups: Create a numbered backup before changing an existing file.
        """
        from .bins import SigmondBins
        from .io.writer import SigmondWriter

        # Validate single-ensemble / shared sampling
        try:
            self.shared_attr(lambda item: item.ensemble_info, strict=True, cache=False)
            self.shared_attr(lambda item: item.sampling_info, strict=True, cache=False)
        except ValueError:
            raise ValueError(
                "All observables must belong to the same ensemble and have compatible "
                "sampling metadata to export to HDF5."
            )

        if not self._data:
            raise ValueError("Cannot export an empty collection to HDF5")

        all_bins = all(isinstance(s, SigmondBins) for s in self._data)
        all_samplings = all(isinstance(s, SigmondSampling) for s in self._data)
        if not (all_bins or all_samplings):
            raise ValueError(
                "Cannot export a mixed collection of SigmondBins and SigmondSampling "
                "to a single HDF5 file."
            )

        writer = SigmondWriter(create_backups=create_backups)
        if all_bins:
            bins = cast(list[SigmondBins], self._data)
            writer.write_bins_hdf5(
                filename, bins, group=group, overwrite=overwrite, mode=mode
            )
        else:
            samplings = cast(list[SigmondSampling], self._data)
            writer.write_hdf5(filename, samplings, group=group, overwrite=overwrite, mode=mode)

    def to_stats(self) -> "SamplingStats":
        """Return statistics for the collection."""
        from .stats import SamplingStats

        if not all(isinstance(item, SigmondSampling) for item in self._data):
            raise TypeError("SamplingStats requires SigmondSampling items, not raw bins")
        samplings = cast(list[SigmondSampling], self._data)
        return SamplingStats(samplings)

    def __iter__(self):
        """Iterate over SigmondSampling objects."""
        return iter(self._data)

    def __len__(self):
        """Return number of observables in collection."""
        return len(self._data)

    @overload
    def __getitem__(self, key: int) -> CollectionItem: ...

    @overload
    def __getitem__(self: T, key: slice | list[Any] | tuple[Any, ...] | np.ndarray) -> T: ...

    def __getitem__(
        self: T,
        key: int | slice | list[Any] | tuple[Any, ...] | np.ndarray,
    ) -> CollectionItem | T:
        """
        Get sampling by integer index or slice.
        """
        if isinstance(key, slice):
            # Return new collection for slices via fast path
            return self._view(self._data[key])

        if isinstance(key, (list, tuple, np.ndarray)):
            mask = None
            indices = None

            if isinstance(key, np.ndarray):
                if key.dtype == bool:
                    mask = key
                elif np.issubdtype(key.dtype, np.integer):
                    indices = key.tolist()
                else:
                    raise TypeError("Index array must be bool or int dtype")
            else:
                if key:
                    is_bool_mask = all(isinstance(k, (bool, np.bool_)) for k in key)
                    if is_bool_mask:
                        mask = key
                    else:
                        indices = key
                else:
                    indices = key

            if mask is not None:
                if len(mask) != len(self._data):
                    raise IndexError("Boolean mask length must match collection length")
                data = [s for s, keep in zip(self._data, mask) if keep]
            else:
                if indices is None:
                    raise TypeError("Index sequence could not be interpreted")
                data = [self._data[i] for i in indices]
            return self._view(data)

        return self._data[key]

    def __contains__(self, item):
        """
        Check if a SigmondSampling or ObsInfo exists in collection.
        """
        from .observables.identity import ObservableKey
        from .sampling import ObservableInfo

        if isinstance(item, SigmondData):
            return item in self._data
        elif isinstance(item, ObservableInfo):
            return any(samp.observable_info == item for samp in self._data)
        elif isinstance(item, ObservableKey):
            return any(samp.key == item for samp in self._data)
        else:
            return False

    def __repr__(self):
        return f"ObservableCollection({len(self)} observables)"

    def __bool__(self):
        """Return True if collection is non-empty."""
        return bool(self._data)

    def __add__(self: T, other: "ObservableCollection") -> T:
        if not isinstance(other, ObservableCollection):
            raise TypeError(
                f"unsupported operand type(s) for +: "
                f"'{type(self).__name__}' and '{type(other).__name__}'"
            )

        # Concatenate, keeping both operands' occurrences in order. An overlap
        # surfaces as a duplicate key on export rather than silently replacing rows.
        return self.__class__([*self._data, *other._data], return_type=self._return_type)

    def __sub__(self: T, other: "ObservableCollection") -> T:
        if not isinstance(other, ObservableCollection):
            raise TypeError(
                f"unsupported operand type(s) for -: "
                f"'{type(self).__name__}' and '{type(other).__name__}'"
            )

        # Remove rows whose (key, estimate) pair appears in other.
        other_rows = set(other._data)
        out_data = [s for s in self._data if s not in other_rows]

        return self.__class__(out_data, return_type=self._return_type)
