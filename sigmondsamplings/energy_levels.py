"""Compatibility alias for :mod:`sigmondsamplings.energy.levels`."""

import sys
from typing import TYPE_CHECKING

from .energy import levels

if TYPE_CHECKING:
    from .energy.levels import *  # noqa: F403

sys.modules[__name__] = levels
