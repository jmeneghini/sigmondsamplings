"""Compatibility alias for :mod:`sigmondsamplings.energy.kinematics`."""

import sys
from typing import TYPE_CHECKING

from .energy import kinematics

if TYPE_CHECKING:
    from .energy.kinematics import *  # noqa: F403

sys.modules[__name__] = kinematics
