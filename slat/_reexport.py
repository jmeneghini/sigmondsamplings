"""Lazy re-export helper for the public ``slat`` namespaces.

Each ``slat`` submodule maps a public name to the existing implementation in
``sigmondsamplings``. The objects are the same: ``slat.correlators.SinglePivot
is sigmondsamplings.correlators.SinglePivot``. Names import on first access so
``import slat.correlators`` stays as cheap as the label tables.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping


def attach(module_name: str, names: Mapping[str, str]):
    """Return ``(__getattr__, __dir__, __all__)`` resolving ``names`` lazily."""

    def __getattr__(name: str):
        source = names.get(name)
        if source is None:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        value = getattr(importlib.import_module(source), name)
        globals_ = importlib.import_module(module_name).__dict__
        globals_[name] = value
        return value

    def __dir__():
        return sorted(names)

    return __getattr__, __dir__, sorted(names)
