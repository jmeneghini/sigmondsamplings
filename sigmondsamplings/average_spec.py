"""Strict TOML recipes for Sigmond correlator averages."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt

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


class SigmondAverageSourceSpec(StrictModel):
    id: str = Field(min_length=1)
    file: str = Field(min_length=1)
    group: str | None = None
    key_form: Literal["plain", "HermMat"] | None = None
    config_ids: list[str] = Field(min_length=1)
    t0: list[StrictInt] | None = None


class SigmondSourceAverageSpec(StrictModel):
    """One replica of source-resolved BL configuration bins."""

    version: Literal[2]
    kind: Literal["sigmond"]
    replica: str = Field(min_length=1, pattern=r"^[^:\s]+$")
    phase: Literal["raw", "corrected"]
    nt: StrictInt | None = Field(default=None, gt=0)
    sources: list[SigmondAverageSourceSpec] = Field(min_length=1)


def read_average_spec(path):
    import tomllib
    with Path(path).open("rb") as stream:
        data = tomllib.load(stream)
    if data.get("kind") == "sigmond":
        if data.get("version") == 2:
            return SigmondSourceAverageSpec.model_validate(data)
        return SigmondAverageSpec.model_validate(data)
    raise ValueError("recipe kind must be sigmond")
