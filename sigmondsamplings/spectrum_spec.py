"""Compatibility alias for :mod:`sigmondsamplings.energy.spectrum_spec`."""

import sys
from typing import TYPE_CHECKING

from .energy import spectrum_spec

if TYPE_CHECKING:
    from .energy.spectrum_spec import *  # noqa: F403

sys.modules[__name__] = spectrum_spec
