"""The composed ObservableInfo (observable key design, step 5): one info class around a typed key."""
import copy
import pickle

import pytest

from sigmondsamplings import DerivedObsInfo
from sigmondsamplings.identity import EnsembleKey, NamedKey
from sigmondsamplings.info import EnsembleInfo, ObservableInfo, SamplingInfo
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter
from sigmondsamplings.keys import DerivedKey, PointKey
from sigmondsamplings.metadata import PointObsInfo, SeriesInfo
from sigmondsamplings.sampling import SigmondSampling

ENS = EnsembleInfo("composed", 3, spatial_extent=8, temporal_extent=32)
OTHER = EnsembleInfo("composed_b", 3, spatial_extent=8, temporal_extent=32)
BOOT = SamplingInfo("bootstrap", 2, seed=7)


def _scalar(name="a", ensemble=ENS, values=(2.0, 1.8, 2.2)):
    return SigmondSampling(list(values), ObservableInfo(name, ensemble_info=ensemble), BOOT)


def _point():
    return PointObsInfo.of(SeriesInfo("{}"), "time", 3, ensemble_info=ENS)


def _derived():
    return (_scalar("a") + _scalar("b")).observable_info


@pytest.mark.parametrize("make, view, key_type", [(_point, PointObsInfo, PointKey),
                                                  (_derived, DerivedObsInfo, DerivedKey)])
def test_points_and_derived_results_are_observable_infos_around_stored_keys(make, view, key_type):
    info = make()
    assert type(info) is ObservableInfo and isinstance(info, view)
    assert isinstance(info.key, key_type) and info.key is info.key
    assert not isinstance(ObservableInfo("plain"), view)
    rebuilt = ObservableInfo.of(info.key, association=info.association, ensemble_info=ENS)
    assert rebuilt == info and rebuilt.key == info.key and rebuilt.name == info.name


def test_the_view_names_are_not_subclasses():
    assert not issubclass(PointObsInfo, ObservableInfo)
    assert not issubclass(DerivedObsInfo, ObservableInfo)


def test_of_a_named_key_gives_a_plain_info():
    plain = ObservableInfo("a", 2, ensemble_info=ENS)
    info = ObservableInfo.of(plain.key, ensemble_info=ENS)
    assert info == plain and info.key == plain.key
    joint = ObservableInfo.of(NamedKey(EnsembleKey.joint("x", "y"), "a", sector=plain.sector_info))
    assert joint.key.ensemble == EnsembleKey.joint("x", "y")


def test_of_checks_the_sample_context_and_association():
    info = _point()
    with pytest.raises(ValueError, match="ensemble"):
        ObservableInfo.of(info.key, association=info.association, ensemble_info=OTHER)
    with pytest.raises(ValueError, match="needs its ensemble_info"):
        ObservableInfo.of(info.key, association=info.association)
    with pytest.raises(TypeError):
        ObservableInfo.of(info.key, association=None, ensemble_info=ENS)
    with pytest.raises(TypeError):
        ObservableInfo.of(NamedKey(EnsembleKey.of(ENS), "a"), association=info.association,
                          ensemble_info=ENS)


@pytest.mark.parametrize("make", [_point, _derived])
def test_composed_infos_pickle_and_copy(make):
    info = make()
    for clone in (pickle.loads(pickle.dumps(info)), copy.deepcopy(info), info.copy()):
        assert type(clone) is ObservableInfo and clone == info and clone.key == info.key
        assert clone.name == info.name and clone.latex_str == info.latex_str


@pytest.mark.parametrize("make", [_point, _derived])
def test_a_composed_info_has_no_free_attributes(make):
    info = make()
    with pytest.raises(AttributeError):
        info.anything = 1
    with pytest.raises(AttributeError):
        info.sector_info = info.sector_info
    with pytest.raises(AttributeError):
        info.missing  # noqa: B018


def test_a_joint_derived_result_keeps_its_key_through_a_file(tmp_path):
    total = _scalar("a", ENS) + _scalar("b", OTHER)
    info = total.observable_info
    assert isinstance(info, DerivedObsInfo)
    assert info.key.ensemble == EnsembleKey.joint("composed", "composed_b")
    path = tmp_path / "joint.hdf5"
    SigmondWriter(create_backups=False).write_hdf5(str(path), [total], group="g")
    for lazy in (False, True):
        (loaded,) = SigmondLoader(str(path), lazy=lazy).observables
        assert type(loaded.observable_info) is ObservableInfo and loaded.key == total.key
