"""Step 2 of the observable key design: canonical native records and one pairing routine.

Covers the accepted Sigmond key spellings, Re/Im pairing (lone components,
duplicate canonical components, metadata merging), eager/lazy agreement,
legacy attributes, metadata-only discovery and canonical writer collisions.
"""

from __future__ import annotations

import logging

import h5py
import numpy as np
import pytest

import sigmondsamplings.lazy as lazy_module
from sigmondsamplings.correlators import CorrelatorObsInfo
from sigmondsamplings.correlators.keys import CorrelatorAtTimeInfo, CorrelatorInfo, VEVInfo
from sigmondsamplings.correlators.observables import VEVObsInfo
from sigmondsamplings.correlators.operators import parse_operator
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo
from sigmondsamplings.io import obsmeta
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.native import (
    NativeKeyError,
    NativeObservableKey,
    NativeRow,
    native_key_for,
    pair_components,
)
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.sampling import SigmondSampling

ENSEMBLE = EnsembleInfo("ens_A", 100)
SAMPLING = SamplingInfo("bootstrap", 20, seed=42)
OP = "isosinglet P=(0,0,0) A1gp_1 SS_0"
GI = f"GI{{{OP}}}"
OPERATOR = parse_operator(OP)
CORR = CorrelatorAtTimeInfo(CorrelatorInfo(OPERATOR, OPERATOR), 3)
CONNECTED = CorrelatorAtTimeInfo(CorrelatorInfo(OPERATOR, OPERATOR), 3, subtract_vev=True)

NAMED = NativeObservableKey.named("T1up_Energy", 3, simple=True)


def sampling(value=1.0, name="obs_x", **info_kwargs) -> SigmondSampling:
    info = ObservableInfo(name, 0, ensemble_info=ENSEMBLE, **info_kwargs)
    return SigmondSampling(value + 0.01 * np.arange(21, dtype=float), info, SAMPLING)


def write(path, observables, **kwargs):
    SigmondWriter(create_backups=False).write_hdf5(str(path), list(observables), group="g", **kwargs)
    return path


def add_dataset(path, name, values, attrs=None, *, meta=True):
    """Add one Values dataset under a raw native key, as another writer might.

    ``/`` is HDF5's path separator, so it is stored as ``|``, as Sigmond does.
    """
    name = name.replace("/", "|")
    with h5py.File(path, "r+") as f:
        group = f["g"]
        dataset = group["Values"].create_dataset(name, data=np.asarray(values, dtype=float))
        for key, value in (attrs or {}).items():
            dataset.attrs[key] = value
        if meta:
            rows = obsmeta.read(group)
            rows[name] = obsmeta.fields_for(np.asarray(values, dtype=float), None)
            obsmeta.write(group, rows)


def drop_obsmeta(path):
    with h5py.File(path, "r+") as f:
        del f["g"][obsmeta.DATASET]


# -- spellings ------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "<MCObservable><Info>T1up_Energy 3 s re</Info></MCObservable>",
    "<MCObservable><Info>T1up_Energy 3 s re<|Info><|MCObservable>",  # HDF5-escaped
    "<MCObs><Info>T1up_Energy 3 s</Info></MCObs>",
    "<MCObsInfo><Info>  T1up_Energy   3 s  re </Info><Arg>Im</Arg></MCObsInfo>",  # Arg ignored
    "<MCObservable><ObsName>T1up_Energy</ObsName><Index>3</Index><Simple/></MCObservable>",
    "<MCObservable><ObsName>T1up_Energy</ObsName><Index>3</Index><Simple/><Arg>RealPart</Arg></MCObservable>",
])
def test_named_spellings_canonicalize(text):
    key = NativeObservableKey.parse(text)
    assert key == NAMED and key.is_primary is False and key.simple
    assert key.serialize() == "<MCObservable><Info>T1up_Energy 3 s re<|Info><|MCObservable>"


def test_named_defaults_follow_sigmond():
    key = NativeObservableKey.parse("<MCObservable><Info>obs_x</Info></MCObservable>")
    assert (key.name, key.index, key.simple, key.component) == ("obs_x", 0, False, "re")
    long = NativeObservableKey.parse("<MCObservable><ObsName>obs_x</ObsName><Arg>ImaginaryPart</Arg></MCObservable>")
    assert long == key.with_component("im")


@pytest.mark.parametrize("text, expected", [
    (f"<MCObservable><CorrT>{GI} {GI} time=3</CorrT><Arg>Re</Arg></MCObservable>",
     NativeObservableKey.correlator(CORR)),
    (f"<MCObservable><CorrT>{GI} {GI} SubVEV time=3</CorrT><Arg>ImaginaryPart</Arg></MCObservable>",
     NativeObservableKey.correlator(CONNECTED, "im")),
    (f"<MCObs><Correlator><Source><GIOperatorString>{OP}</GIOperatorString></Source>"
     f"<Sink><GIOperatorString>{OP}</GIOperatorString></Sink><TimeIndex>3</TimeIndex>"
     "<SubtractVEV/></Correlator><Arg>Im</Arg></MCObs>",
     NativeObservableKey.correlator(CONNECTED, "im")),
    (f"<MCObservable><VEV><GIOperatorString>{OP}</GIOperatorString></VEV><Arg>Re</Arg></MCObservable>",
     NativeObservableKey.vev(VEVInfo(OPERATOR))),
])
def test_primary_spellings_canonicalize(text, expected):
    key = NativeObservableKey.parse(text)
    assert key == expected and key.is_primary
    assert NativeObservableKey.parse(key.serialize()) == key


def test_classifications_are_independent():
    assert NativeObservableKey.correlator(CORR).simple
    assert not NativeObservableKey.correlator(CONNECTED).simple
    assert NativeObservableKey.vev(VEVInfo(OPERATOR)).simple
    vacuum = NativeObservableKey.parse("<MCObservable><Vacuum/></MCObservable>")
    assert vacuum.kind == "vacuum" and vacuum.simple and vacuum.is_primary
    assert NativeObservableKey.named("obs_x").simple is False  # named defaults to nonsimple


@pytest.mark.parametrize("text", ["plain_name", "<Foo/>", "<MCObservable/>", "<MCObservable><Arg>Re</Arg></MCObservable>"])
def test_non_keys_raise(text):
    with pytest.raises(NativeKeyError):
        NativeObservableKey.parse(text)


@pytest.mark.parametrize("text", [
    "<MCObservable><CorrT>not a key</CorrT><Arg>Re</Arg></MCObservable>",
    "<MCObservable><Info>obs_x 0 q re</Info></MCObservable>",
    "<MCObservable><Info>obs_x 0</Info><Arg>Sideways</Arg></MCObservable>",
    "<MCObservable><Correlator><Source><Operator><Isospin>x</Isospin></Operator></Source>"
    "<Sink><Operator/></Sink><TimeIndex>1</TimeIndex></Correlator></MCObservable>",
])
def test_malformed_known_keys_are_opaque_or_strict_errors(text):
    key = NativeObservableKey.parse(text)
    assert key.kind == "opaque" and key.error and key.sigmond_problems()
    with pytest.raises(NativeKeyError):
        NativeObservableKey.parse(text, strict=True)


def test_sigmond_name_limits():
    assert NativeObservableKey.named("pi").sigmond_problems()
    assert NativeObservableKey.named("CorrT").sigmond_problems()
    assert NativeObservableKey.named("x" * 65).sigmond_problems()
    assert not NativeObservableKey.named("PSQ0_pi").sigmond_problems()
    with pytest.raises(ValueError, match="without blanks"):
        NativeObservableKey.named("E cm")


def test_native_key_for_infos():
    assert native_key_for(ObservableInfo("obs_x", 2, "s", "im")) == NativeObservableKey.named("obs_x", 2, True, "im")
    corr = CorrelatorObsInfo(native_key=CONNECTED, ensemble_info=ENSEMBLE)
    assert native_key_for(corr, "im") == NativeObservableKey.correlator(CONNECTED, "im")
    vev = VEVObsInfo(native_key=VEVInfo(OPERATOR), ensemble_info=ENSEMBLE)
    assert native_key_for(vev).kind == "vev"


def test_correlator_op_type_is_derived_from_the_key():
    assert CorrelatorObsInfo(native_key=CORR, ensemble_info=ENSEMBLE).op_type == "s"
    assert CorrelatorObsInfo(native_key=CONNECTED, ensemble_info=ENSEMBLE).op_type == "n"
    assert VEVObsInfo(native_key=VEVInfo(OPERATOR), ensemble_info=ENSEMBLE).op_type == "s"


# -- pairing --------------------------------------------------------------------


def test_pairing_rejects_duplicate_canonical_components():
    rows = [NativeRow(NAMED, "spelling A"), NativeRow(NAMED, "spelling B")]
    with pytest.raises(ValueError, match="duplicate re component.*spelling A.*spelling B"):
        pair_components(rows, where="file:g")


def test_pairing_merges_metadata_and_rejects_conflicts():
    re, im = NAMED, NAMED.with_component("im")
    [record] = pair_components([NativeRow(re, "a", {"latex_str": "E"}), NativeRow(im, "b", {"shape": [21]})])
    assert record.is_complex and record.attrs == {"latex_str": "E"}
    with pytest.raises(ValueError, match="conflicting metadata 'latex_str'"):
        pair_components([NativeRow(re, "a", {"latex_str": "E"}), NativeRow(im, "b", {"latex_str": "F"})])
    with pytest.raises(ValueError, match="different shapes"):
        pair_components([NativeRow(re, "a", shape=(21,)), NativeRow(im, "b", shape=(20,))])


@pytest.mark.parametrize("lazy", [False, True])
def test_two_spellings_of_one_record_are_reported(tmp_path, lazy):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "T1up_Energy", op_type="s")])
    add_dataset(path, "<MCObservable><ObsName>T1up_Energy</ObsName><Index>0</Index><Simple|><|MCObservable>",
                np.ones(21))
    with pytest.raises(ValueError, match="duplicate re component"):
        SigmondLoader(str(path), lazy=lazy)


@pytest.mark.parametrize("lazy", [False, True])
def test_lone_imaginary_component_keeps_its_identity(tmp_path, lazy):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "obs_re")])
    add_dataset(path, NativeObservableKey.named("obs_im", 0, False, "im").serialize(), 2 * np.ones(21))
    loaded = {o.observable_info.name: o for o in SigmondLoader(str(path), lazy=lazy).observables}
    lone = loaded["obs_im"]
    assert lone.observable_info.re_im == "im" and not lone.is_complex
    np.testing.assert_array_equal(lone.data, 2 * np.ones(21))


def test_eager_and_lazy_reads_agree_on_mixed_spellings(tmp_path):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "obs_a")])
    re = "<MCObs><ObsName>obs_b</ObsName><Index>4</Index><Simple|><|MCObs>"
    im = "<MCObservable><Info>obs_b 4 s im<|Info><|MCObservable>"
    add_dataset(path, re, np.ones(21))
    add_dataset(path, im, 3 * np.ones(21))
    eager = list(SigmondLoader(str(path)).observables)
    lazy = list(SigmondLoader(str(path), lazy=True).observables)
    assert eager == lazy and len(eager) == 2
    pair = next(o for o in eager if o.observable_info.name == "obs_b")
    assert pair.is_complex and pair.observable_info.index == 4 and pair.observable_info.op_type == "s"
    np.testing.assert_array_equal(pair.data, np.ones(21) + 3j * np.ones(21))


# -- metadata -------------------------------------------------------------------


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_attrs_on_one_component_decode_for_the_pair(tmp_path, lazy):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "obs_a")])
    named = NativeObservableKey.named("obs_c", 0)
    add_dataset(path, named.serialize(), np.ones(21), {"latex_str": "E_c", "irrep": "A1g", "psq": 0})
    add_dataset(path, named.with_component("im").serialize(), np.ones(21))
    drop_obsmeta(path)  # a legacy file: per-dataset attributes only
    info = next(o.observable_info for o in SigmondLoader(str(path), lazy=lazy).observables
                if o.observable_info.name == "obs_c")
    assert info.latex_str == "E_c" and info.irrep == "A1g" and info.psq == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_discovery_and_identity_read_no_samples(tmp_path, monkeypatch, legacy):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "obs_a"), sampling(2.0, "obs_b")])
    if legacy:
        drop_obsmeta(path)

    def forbidden(*args, **kwargs):
        raise AssertionError("samples were read")

    getitem = h5py.Dataset.__getitem__

    def guarded(self, key):
        if "/Values/" in (self.name or ""):
            raise AssertionError(f"samples of {self.name} were read")
        return getitem(self, key)

    monkeypatch.setattr(lazy_module, "_read_record", forbidden)
    monkeypatch.setattr(lazy_module, "_read_into", forbidden)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
    loaded = SigmondLoader(str(path), lazy=True).observables
    assert len(loaded) == 2 and len({hash(o) for o in loaded}) == 2
    assert loaded[0] != loaded[1] and loaded.filter(name="obs_a")[0].num_samples == 21


# -- writer ---------------------------------------------------------------------


def test_writer_warns_for_keys_sigmond_rejects(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="sigmondsamplings.io.writer"):
        write(tmp_path / "f.hdf5", [sampling(1.0, "pi")])
    assert "Sigmond cannot read this key" in caplog.text


def test_writer_rejects_names_that_cannot_round_trip(tmp_path):
    with pytest.raises(ValueError, match="without blanks"):
        write(tmp_path / "f.hdf5", [sampling(1.0, "E cm")])


def test_append_collides_with_another_spelling_of_the_same_record(tmp_path):
    path = write(tmp_path / "f.hdf5", [sampling(1.0, "obs_a")])
    long = "<MCObs><ObsName>obs_z<|ObsName><Index>0<|Index><|MCObs>"
    add_dataset(path, long, np.ones(21))
    with pytest.raises(FileExistsError, match="obs_z"):
        write(path, [sampling(5.0, "obs_z")], mode="a")
    write(path, [sampling(5.0, "obs_z")], mode="a", overwrite=True)
    with h5py.File(path) as f:
        names = list(f["g/Values"].keys())
    assert long not in names and NativeObservableKey.named("obs_z").serialize() in names
    loaded = {o.observable_info.name: o for o in SigmondLoader(str(path)).observables}
    assert loaded["obs_z"].data[0] == 5.0
