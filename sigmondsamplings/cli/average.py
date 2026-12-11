"""The ss average command: one front door to validated correlator averaging."""
from __future__ import annotations

import json
from pathlib import Path

import typer


def average(
    file: Path | None = typer.Argument(None, help="Input Sigmond bins/samplings file."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output Sigmond HDF5 file."),
    normalise: str = typer.Option(..., "--normalise", help="Required: sum or mean."),
    recipe: Path | None = typer.Option(None, "--recipe", help="Source-list or explicitly mapped Sigmond TOML recipe."),
    channel: str | None = typer.Option(None, "--channel", help="Averaged channel number or unique substring."),
    in_group: str | None = typer.Option(None, "--in-group", help="Input Sigmond HDF5 group."),
    spatial_info: bool = typer.Option(True, "--spatial-info/--no-spatial-info", help="Include constituent spatial types/IDs in averaged names."),
    irrep_info: bool = typer.Option(True, "--irrep-info/--no-irrep-info", help="Include constituent irreps in averaged names."),
    basis_policy: str = typer.Option("strict", "--basis-policy", help="strict or intersection (drop incomplete operators everywhere)."),
    time_policy: str = typer.Option("strict", "--time-policy", help="strict or intersection (drop whole incomplete times)."),
    diagonal_imag: str = typer.Option("zero", "--diagonal-imag", help="zero (Sigmond convention) or preserve."),
    key_form: str | None = typer.Option(None, "--key-form", help="Input correlator key form: plain or HermMat."),
    sampling: str | None = typer.Option(None, "--sampling", help="Resample averaged bins jointly: jackknife or bootstrap:N[:SEED]."),
    tmin: int | None = typer.Option(None, "--tmin", min=0, help="First separation, inclusive."),
    tmax: int | None = typer.Option(None, "--tmax", min=0, help="Last separation, inclusive."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing output file."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the metadata plan without reading correlator values or writing files."),
) -> None:
    """Average equivalent matrices within aligned bins or resampling draws."""
    from ..io.average import average_file

    try:
        report = average_file(
            file, output, normalise=normalise, recipe=recipe, channel=channel,
            in_group=in_group, spatial_info=spatial_info, irrep_info=irrep_info,
            basis_policy=basis_policy, time_policy=time_policy, diagonal_imag=diagonal_imag,
            key_form=key_form, tmin=tmin, tmax=tmax, overwrite=overwrite, dry_run=dry_run,
            sampling=sampling)
    except (ValueError, OSError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, indent=2))
