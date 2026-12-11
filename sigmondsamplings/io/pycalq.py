"""Read and write PyCalQ non-interacting-level assignments."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import yaml

from ..energy.levels import Particle

ShiftParticleKey = tuple[str, int, int]
ShiftParticleMap = dict[ShiftParticleKey, list[Particle]]

#: A sector key: an optional channel prefix (``isosinglet S=0``), the irrep with
#: an optional row suffix (``A1g_1``), then ``PSQ=n`` or a momentum ``P=(x,y,z)``.
_SECTOR_PATTERN = re.compile(
    r"^(?:.*\s)?(?P<irrep>\S+?)(?:_\d+)?\s+"
    r"(?:PSQ=(?P<psq>\d+)|P=\((?P<mom>-?\d+,-?\d+,-?\d+)\))$"
)


def _parse_sector_key(key: str) -> tuple[str, int] | None:
    """``(irrep, psq)`` of a PyCalQ sector key, or ``None`` if it is not one."""
    match = _SECTOR_PATTERN.fullmatch(key)
    if match is None:
        return None
    if match.group("psq") is not None:
        psq = int(match.group("psq"))
    else:
        psq = sum(int(c) ** 2 for c in match.group("mom").split(","))
    return match.group("irrep"), psq


def _as_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected a mapping for {context}, got {type(value).__name__}")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"Expected string keys for {context}")
    return value


def _find_named_mapping(node: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """Find a uniquely named nested mapping in a YAML document."""
    matches: list[Mapping[str, Any]] = []

    def visit(value: Any) -> None:
        if not isinstance(value, Mapping):
            return
        if name in value:
            matches.append(_as_mapping(value[name], name))
        for child in value.values():
            visit(child)

    visit(node)
    if len(matches) > 1:
        raise ValueError(f"Found multiple {name!r} mappings in PyCalQ YAML")
    return matches[0] if matches else None


def _looks_like_sector_mapping(node: Mapping[str, Any]) -> bool:
    return any(_parse_sector_key(key) for key in node)


def _find_sector_mapping(config: Mapping[str, Any]) -> Mapping[str, Any]:
    named = _find_named_mapping(config, "non_interacting_levels")
    if named is not None:
        return named

    current = config
    while not _looks_like_sector_mapping(current):
        if len(current) != 1:
            raise ValueError(
                "Could not locate a unique PyCalQ non_interacting_levels mapping"
            )
        current = _as_mapping(next(iter(current.values())), "PyCalQ YAML wrapper")
    return current


def read_shift_particles(
    yml_path: str | Path,
    *,
    allowed_sectors: Collection[tuple[int, str]] | None = None,
) -> ShiftParticleMap:
    """Read ``(irrep, psq, level_index) -> particles`` assignments from PyCalQ YAML."""
    with Path(yml_path).open() as handle:
        config = _as_mapping(yaml.safe_load(handle), "PyCalQ YAML root")

    sector_mapping = _find_sector_mapping(config)
    assignments: ShiftParticleMap = {}

    for sector_key, raw_levels in sector_mapping.items():
        parsed = _parse_sector_key(sector_key)
        if parsed is None:
            continue

        irrep, psq = parsed
        if allowed_sectors is not None and (psq, irrep) not in allowed_sectors:
            continue
        if not isinstance(raw_levels, Sequence) or isinstance(raw_levels, (str, bytes)):
            raise ValueError(f"Expected a level list for sector {sector_key!r}")

        for level_index, raw_particles in enumerate(raw_levels):
            if not isinstance(raw_particles, Sequence) or isinstance(
                raw_particles, (str, bytes)
            ):
                raise ValueError(
                    f"Expected a particle list for sector {sector_key!r}, level {level_index}"
                )
            if not all(isinstance(particle, str) for particle in raw_particles):
                raise ValueError(
                    f"Expected particle strings for sector {sector_key!r}, level {level_index}"
                )
            if not raw_particles:
                # PyCalQ uses empty entries to pad sparse level-index lists.
                continue
            particle_names = cast(Sequence[str], raw_particles)
            assignments[(irrep, psq, level_index)] = [
                Particle.from_string(particle) for particle in particle_names
            ]

    return assignments


def write_shift_particles(
    yml_path: str | Path,
    assignments: Mapping[ShiftParticleKey, Sequence[Particle]],
) -> None:
    """Write assignments using PyCalQ's ``non_interacting_levels`` structure."""
    sectors: dict[str, dict[int, list[str]]] = {}
    for (irrep, psq, level_index), particles in assignments.items():
        sector_key = f"{irrep} PSQ={psq}"
        sectors.setdefault(sector_key, {})[level_index] = [str(particle) for particle in particles]

    non_interacting_levels = {
        sector_key: [levels.get(index, []) for index in range(max(levels) + 1)]
        for sector_key, levels in sorted(sectors.items())
    }
    output = {"fit_spectrum": {"non_interacting_levels": non_interacting_levels}}

    with Path(yml_path).open("w") as handle:
        yaml.safe_dump(output, handle, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# PyCalQ fit_spectrum level files
# ---------------------------------------------------------------------------
#
# PyCalQ's ``3fit_spectrum`` task writes its fitted levels to
# ``data/samples/fit_spectrum_levels-*.hdf5`` in a layout of its own, which the
# Sigmond loader does not read:
#
#   Info/{FIdentifier,Header}                 header XML with ensemble + resampling info
#   <channel>/<mom>/<irrep>/<etype>_<n>[_ref]  one level per dataset, e.g.
#                                             isosinglet_S0/PSQ0/A1g/ecm_3 or
#                                             isosinglet_S0/P001/A1/dElab_2_ref
#   single_hadrons/<Name>(<psq>)[_ref]        single-hadron lab-frame energies
#   single_hadrons/ref                        the reference mass the ``_ref`` values divide by
#
# ``<mom>`` is ``PSQn`` (momentum-averaged) or ``Pxyz`` (one momentum, digits
# possibly ``m``-prefixed for negative components). Level ``n`` is the fit level
# index within its sector, and ``_ref`` datasets are the same quantity in units
# of the reference mass.

_PYCALQ_MOM = re.compile(r"^(?:PSQ(?P<psq>\d+)|P(?P<mom>(?:m?\d){3}))$")
_PYCALQ_LEVEL = re.compile(r"^(?P<etype>ecm|elab|dElab|dEcm)_(?P<level>\d+)(?P<ref>_ref)?$")
_PYCALQ_SINGLE_HADRON = re.compile(r"^(?P<name>[^()]+)\((?P<psq>\d+)\)(?P<ref>_ref)?$")
_PYCALQ_ENERGY_TYPES = {"ecm": "ecm", "elab": "elab", "dElab": "delab", "dEcm": "decm"}
_PYCALQ_RESERVED = ("Info", "single_hadrons")
_PYCALQ_CHANNEL = re.compile(r"^iso(?P<iso>singlet|doublet|triplet|quartet)_S(?P<s>m?-?\d+)$")
_TWO_I = {"singlet": 0, "doublet": 1, "triplet": 2, "quartet": 3}


def _pycalq_channel_sector(name: str):
    """The isospin/strangeness ``SectorInfo`` a channel group name encodes, if any."""
    from ..observables.context import SectorInfo

    match = _PYCALQ_CHANNEL.fullmatch(name)
    if match is None:
        return None
    strangeness = int(match.group("s").replace("m", "-"))
    return SectorInfo(twoI=_TWO_I[match.group("iso")], S=strangeness)


def _pycalq_psq(name: str) -> int | None:
    match = _PYCALQ_MOM.fullmatch(name)
    if match is None:
        return None
    if match.group("psq") is not None:
        return int(match.group("psq"))
    return sum(int(c) ** 2 for c in re.findall(r"m?(\d)", match.group("mom")))


def is_pycalq_levels_file(path: str | Path) -> bool:
    """Whether ``path`` is a PyCalQ ``fit_spectrum_levels`` HDF5 file."""
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            if "Info/Header" not in handle:
                return False
            ident = handle["Info/FIdentifier"][()] if "Info/FIdentifier" in handle else b""
            ident = ident.decode() if isinstance(ident, bytes) else str(ident)
            if "Values" in handle or any(
                isinstance(node, h5py.Group) and "Values" in node
                for node in handle.values()
            ):
                return False
            return "SinglePivotFile" in ident or "single_hadrons" in handle
    except OSError:
        return False


def _resolve_ref_particle(handle) -> str:
    """Name of the single hadron the ``ref`` dataset is a copy of, else ``'ref'``."""
    import numpy as np

    from slat import resolve_particle_name

    hadrons = handle.get("single_hadrons")
    if hadrons is None or "ref" not in hadrons:
        return "ref"
    ref = hadrons["ref"][()]
    for key in hadrons:
        match = _PYCALQ_SINGLE_HADRON.fullmatch(key)
        if match and not match.group("ref") and np.array_equal(hadrons[key][()], ref):
            return resolve_particle_name(match.group("name")) or "ref"
    return "ref"


def read_pycalq_levels(
    path: str | Path,
    *,
    ni_yml: str | Path | None = None,
    channel: str | None = None,
    include_single_hadrons: bool = True,
):
    """Read a PyCalQ ``fit_spectrum_levels`` HDF5 file as an energy collection.

    Parameters
    ----------
    path : str or Path
        The PyCalQ levels file.
    ni_yml : str or Path, optional
        PyCalQ YAML with the ``non_interacting_levels`` assignments, such as the
        ``logs/optimized_non_interacting_levels_*.yml`` written beside the fit.
        Each level gets its assigned constituents as ``ni_particles``. Shift
        levels (``dElab``/``dEcm``) need them and are skipped without it.
    channel : str, optional
        Top-level channel group to read (e.g. ``isosinglet_S0``). Required only
        when the file holds more than one.
    include_single_hadrons : bool, default True
        Also read ``single_hadrons/<Name>(<psq>)`` as lab-frame single-hadron levels.

    Returns
    -------
    SingleEnsembleEnergyCollection
        One sampling per level dataset, with irrep, psq, energy type, level index
        and (for ``_ref`` datasets) the reference particle set.
    """
    import logging

    import h5py

    from ..energy.collection import SingleEnsembleEnergyCollection
    from ..energy.levels import EnergyObsInfo, SHEnergyObsInfo
    from ..sampling import SigmondSampling
    from .loader import SigmondLoader

    logger = logging.getLogger(__name__)
    assignments = read_shift_particles(ni_yml) if ni_yml is not None else {}
    samplings = []
    skipped_shift = 0

    with h5py.File(path, "r") as handle:
        header = handle["Info/Header"][()]
        header = header.decode() if isinstance(header, bytes) else str(header)
        # The header is the samplings XML followed by other roots (the pivot
        # definition); only the first is the file header.
        end = header.find("</SigmondSamplingsFile>")
        if end >= 0:
            header = header[: end + len("</SigmondSamplingsFile>")]
        ensemble_info, sampling_info = SigmondLoader()._parse_header_xml(header)
        if sampling_info is None:
            raise ValueError(f"{path}: header has no resampling info")
        ref_particle = _resolve_ref_particle(handle)

        channels = [k for k in handle if k not in _PYCALQ_RESERVED]
        if channel is not None:
            if channel not in channels:
                raise ValueError(f"{path}: no channel {channel!r}; available: {channels}")
            channels = [channel]
        elif len(channels) > 1:
            raise ValueError(f"{path}: several channel groups, pass one of {channels}")

        def add(values, info):
            samplings.append(SigmondSampling(values, info, sampling_info))

        for chan in channels:
            chan_sector = _pycalq_channel_sector(chan)
            for mom_key, mom_group in handle[chan].items():
                psq = _pycalq_psq(mom_key)
                if psq is None:
                    logger.warning("skipping unrecognized momentum group %s/%s", chan, mom_key)
                    continue
                for irrep, irrep_group in mom_group.items():
                    for key in sorted(irrep_group):
                        match = _PYCALQ_LEVEL.fullmatch(key)
                        if match is None:
                            logger.warning("skipping unrecognized dataset %s", irrep_group[key].name)
                            continue
                        energy_type = _PYCALQ_ENERGY_TYPES[match.group("etype")]
                        level = int(match.group("level"))
                        particles = assignments.get((irrep, psq, level))
                        if energy_type in ("delab", "decm") and not particles:
                            skipped_shift += 1
                            continue
                        add(
                            irrep_group[key][()],
                            EnergyObsInfo(
                                index=len(samplings),
                                ensemble_info=ensemble_info,
                                sector_info=chan_sector,
                                irrep=irrep,
                                psq=psq,
                                energy_type=energy_type,
                                level_index=level,
                                ref_particle=ref_particle if match.group("ref") else None,
                                ni_particles=particles,
                            ),
                        )

        if include_single_hadrons and "single_hadrons" in handle:
            for key, dataset in handle["single_hadrons"].items():
                match = _PYCALQ_SINGLE_HADRON.fullmatch(key)
                if match is None:
                    continue  # the bare ``ref`` copy
                add(
                    dataset[()],
                    SHEnergyObsInfo(
                        index=len(samplings),
                        ensemble_info=ensemble_info,
                        psq=int(match.group("psq")),
                        energy_type="elab",
                        particle=match.group("name"),
                        ref_particle=ref_particle if match.group("ref") else None,
                    ),
                )

    if skipped_shift:
        logger.warning(
            "%s: skipped %d shift-energy datasets with no NI assignment%s",
            path,
            skipped_shift,
            "" if ni_yml else " (pass ni_yml)",
        )
    return SingleEnsembleEnergyCollection(samplings)


def convert_pycalq_levels(
    input_file: str | Path,
    output_file: str | Path,
    *,
    ni_yml: str | Path | None = None,
    channel: str | None = None,
    out_group: str = "data",
    overwrite: bool = False,
) -> Path:
    """Convert a PyCalQ ``fit_spectrum_levels`` file to a Sigmond samplings HDF5 file.

    See :func:`read_pycalq_levels` for the arguments. The output holds one root
    group, ``out_group``, with the energy metadata in ``ObsMeta``.
    """
    collection = read_pycalq_levels(input_file, ni_yml=ni_yml, channel=channel)
    collection.to_hdf5(
        str(output_file), overwrite=overwrite, group=out_group, mode="w", create_backups=False
    )
    return Path(output_file)
