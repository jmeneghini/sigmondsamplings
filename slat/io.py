"""Sigmond file loading and writing under the public ``slat`` namespace (same objects)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._reexport import attach

_NAMES = {"SigmondLoader": "sigmondsamplings.io.loader",
          "SigmondWriter": "sigmondsamplings.io.writer"}

if TYPE_CHECKING:
    from sigmondsamplings.io.loader import SigmondLoader as SigmondLoader
    from sigmondsamplings.io.writer import SigmondWriter as SigmondWriter

__getattr__, __dir__, __all__ = attach(__name__, _NAMES)
