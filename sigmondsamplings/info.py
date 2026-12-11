"""Compatibility imports for observable metadata and sample context."""

import logging

from .observables import context as _context
from .observables import info as _info
from .observables.context import (
    INDEP_ENSEMBLE as INDEP_ENSEMBLE,
)
from .observables.context import (
    EnsembleInfo as EnsembleInfo,
)
from .observables.context import (
    KnownEnsembles as KnownEnsembles,
)
from .observables.context import (
    SamplingInfo as SamplingInfo,
)
from .observables.context import (
    SectorInfo as SectorInfo,
)
from .observables.context import (
    normalize_sector as normalize_sector,
)
from .observables.context import (
    parse_ensemble_element as parse_ensemble_element,
)
from .observables.context import (
    sector_from_attrs as sector_from_attrs,
)
from .observables.identity import (
    EnsembleKey as EnsembleKey,
)
from .observables.identity import (
    InfoKey as InfoKey,
)
from .observables.identity import (
    NamedKey as NamedKey,
)
from .observables.identity import (
    ObservableKey as ObservableKey,
)
from .observables.identity import (
    forbid_snapshot_edit as forbid_snapshot_edit,
)
from .observables.info import (
    ComposedInfoView as ComposedInfoView,
)
from .observables.info import (
    ObservableInfo as ObservableInfo,
)
from .observables.info import (
    canonical_obs_kind as canonical_obs_kind,
)
from .observables.info import (
    obs_kind_class as obs_kind_class,
)
from .observables.info import (
    obs_kinds as obs_kinds,
)
from .observables.info import (
    register_info_role as register_info_role,
)
from .observables.info import (
    register_obs_kind as register_obs_kind,
)

logger = logging.getLogger(__name__)


def __getattr__(name: str):
    # The original module also exposed private helpers from both groups.
    try:
        return getattr(_info, name)
    except AttributeError:
        pass
    try:
        return getattr(_context, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
