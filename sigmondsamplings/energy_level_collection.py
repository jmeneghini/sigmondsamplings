"""Compatibility alias for :mod:`sigmondsamplings.energy.collection`."""

import sys
from typing import TYPE_CHECKING

from .energy import collection

if TYPE_CHECKING:
    from .energy.collection import *  # noqa: F403

sys.modules[__name__] = collection
