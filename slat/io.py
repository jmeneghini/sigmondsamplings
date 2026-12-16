"""Sigmond file loading under the public ``slat`` namespace (same objects)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._reexport import attach

_NAMES = dict.fromkeys(("SigmondLoader",), "sigmondsamplings.io.loader")

if TYPE_CHECKING:
    from sigmondsamplings.io.loader import SigmondLoader as SigmondLoader

__getattr__, __dir__, __all__ = attach(__name__, _NAMES)
