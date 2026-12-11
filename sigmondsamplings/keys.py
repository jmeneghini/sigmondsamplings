"""Compatibility alias for :mod:`sigmondsamplings.observables.keys`."""

import sys
from typing import TYPE_CHECKING

from .observables import keys

if TYPE_CHECKING:
    from .observables.keys import *  # noqa: F403

sys.modules[__name__] = keys
