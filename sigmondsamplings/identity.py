"""Compatibility alias for :mod:`sigmondsamplings.observables.identity`."""

import sys
from typing import TYPE_CHECKING

from .observables import identity

if TYPE_CHECKING:
    from .observables.identity import *  # noqa: F403

sys.modules[__name__] = identity
