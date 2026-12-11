"""Strict TOML recipes for explicitly mapped Sigmond correlator averages."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from slat import StrictModel


class SigmondAverageTermSpec(StrictModel):
    file: str
    group: str | None = None
    key_form: Literal["plain", "HermMat"] | None = None
    operators: dict[str, str] = Field(min_length=1)
    sample_ids: list[str] = Field(min_length=2)
    coefficients: dict[str, float | tuple[float, float]] = Field(default_factory=dict)


class SigmondAverageSpec(StrictModel):
    """Explicit result-label -> input-label maps, with actual sample identities.

    A complex coefficient is written as [real, imaginary] in TOML. The
    declaration of aligned conventions is a producer assertion, never a fit.
    """
    version: Literal[1] = 1
    kind: Literal["sigmond"]
    basis_convention: Literal["aligned"]
    result_operators: list[str] = Field(min_length=1)
    terms: list[SigmondAverageTermSpec] = Field(min_length=1)


def read_average_spec(path):
    import tomllib
    with Path(path).open("rb") as stream:
        data = tomllib.load(stream)
    if data.get("kind") == "sigmond":
        return SigmondAverageSpec.model_validate(data)
    raise ValueError("recipe kind must be sigmond")
