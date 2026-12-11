"""Compatibility alias for :mod:`sigmondsamplings.io.lazy`."""

import sys
from typing import TYPE_CHECKING

from .io import lazy

if TYPE_CHECKING:
    from .io.lazy import *  # noqa: F403
    from .io.lazy import LazyDataMixin as LazyDataMixin
    from .io.lazy import record_import_ref as record_import_ref

sys.modules[__name__] = lazy
