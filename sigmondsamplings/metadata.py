"""Compatibility alias for :mod:`sigmondsamplings.observables.series`."""

import sys
from typing import TYPE_CHECKING

from .observables import series

if TYPE_CHECKING:
    from .observables.series import *  # noqa: F403

sys.modules[__name__] = series
