"""Compatibility alias for :mod:`sigmondsamplings.correlators.native_keys`."""

import sys
from typing import TYPE_CHECKING

from . import native_keys

if TYPE_CHECKING:
    from .native_keys import *  # noqa: F403
    from .native_keys import CORRELATOR_TAG as CORRELATOR_TAG
    from .native_keys import VEV_TAG as VEV_TAG
    from .native_keys import KeyForm as KeyForm
    from .native_keys import key_tag as key_tag

sys.modules[__name__] = native_keys
