"""Sigmond averaging CLI, atomic publication and independent native parity."""
import json
import subprocess
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest
import tomlkit
from test_correlator_average import ENS, matrices, terms
from typer.testing import CliRunner

from sigmondsamplings.bins import SigmondBins
from sigmondsamplings.cli.main import app
from sigmondsamplings.correlators import (
    BasicLapHOperator,
    CorrelatorAtTimeInfo,
    CorrelatorInfo,
    Hadron,
    average_matrices,
)
from sigmondsamplings.correlators.observables import observable_info_for
from sigmondsamplings.info import EnsembleInfo
from sigmondsamplings.io.average import average_file
from sigmondsamplings.io.loader import SigmondLoader
from sigmondsamplings.io.writer import SigmondWriter


def sigmond_input(tmp_path, **kwargs):
    index, _ = terms(**kwargs)
    path = tmp_path / "raw.hdf5"
    SigmondWriter(include_imaginary=True).write_bins_hdf5(
        str(path), list(index._by_key.values()), group="raw", overwrite=True)
    return path


def test_cli_dry_run_and_queryable_bins(tmp_path):
    file = sigmond_input(tmp_path)
    output = tmp_path / "out.hdf5"
    runner = CliRunner()
    dry = runner.invoke(app, ["average", str(file), "--normalise", "mean", "--dry-run", "-o", str(output)])
    assert dry.exit_code == 0, dry.output
    assert len(json.loads(dry.output)["plans"][0]["terms"]) == 3
    assert not output.exists()
    written = runner.invoke(app, ["average", str(file), "--normalise", "mean", "-o", str(output)])
    assert written.exit_code == 0, written.output
    query = runner.invoke(app, ["query", "corr", str(output), "--channels", "--format", "json"])
    assert query.exit_code == 0, query.output
    matrix = SigmondLoader(output).correlators
    assert matrix.is_bins and matrix.sample_length == 6
    again = runner.invoke(app, ["average", str(file), "--normalise", "mean", "-o", str(output)])
    assert again.exit_code != 0 and "already exists" in again.output
    with h5py.File(output) as handle:
        group = next(handle[g] for g in handle if isinstance(handle[g], h5py.Group)
                     and "AveragingManifest" in handle[g])
        manifest = json.loads(group["AveragingManifest"].asstr()[()])
        assert manifest["results"][0]["divisor"] == 3


def test_cli_requires_normalisation_and_distinct_output(tmp_path):
    file = sigmond_input(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["average", str(file), "--dry-run"]).exit_code != 0
    with pytest.raises(ValueError, match="differ"):
        average_file(file, file, normalise="sum", overwrite=True)


def test_channel_number_does_not_fall_back_to_label_matching(tmp_path):
    file = sigmond_input(tmp_path)
    with pytest.raises(ValueError, match="out of range"):
        average_file(file, normalise="mean", channel="1", dry_run=True)


def test_public_writer_rejects_duplicate_groups_and_keeps_old_output_on_failure(tmp_path):
    from sigmondsamplings import write_averaged_matrices
    index, _ = terms()
    _, ms = matrices(index)
    output = tmp_path / "average.hdf5"
    with pytest.raises(ValueError, match="unique"):
        write_averaged_matrices([("a", ms[0]), ("a", ms[1])], output, manifest={})
    assert not output.exists()
    output.write_bytes(b"previous result")

    class BrokenMatrix:
        def write(self, *args, **kwargs):
            raise RuntimeError("second group failed")

    with pytest.raises(RuntimeError, match="second group"):
        write_averaged_matrices([("a", ms[0]), ("b", BrokenMatrix())], output,
                                manifest={"source": "adapter"}, overwrite=True)
    assert output.read_bytes() == b"previous result"
    assert not list(tmp_path.glob(".*.partial"))


def test_recipe_selects_ambiguous_input_key_form(tmp_path):
    index, _ = terms()
    plan, ms = matrices(index)
    source = tmp_path / "both-forms.hdf5"
    SigmondWriter().write_bins_hdf5(str(source), [*index._by_key.values(),
                                   *(obs for m in ms for obs in m.to_collection())],
                                   group="input", overwrite=True)
    definition = dict(kind="sigmond", basis_convention="aligned",
                      result_operators=list(map(str, plan.result_operators)),
                      terms=[dict(file=str(source), group="input", key_form="plain",
                                  sample_ids=list(map(str, range(6))),
                                  operators={str(a): str(b) for a, b in
                                             zip(plan.result_operators, plan.terms[0].operators)})])
    recipe, output = tmp_path / "average.toml", tmp_path / "average.hdf5"
    recipe.write_text(tomlkit.dumps(definition))
    average_file(recipe=recipe, output=output, normalise="mean")
    loaded = SigmondLoader(output).correlators.matrix(plan.result_operators)
    expected = average_matrices(ms[:1], normalise="mean", result_operators=plan.result_operators,
                               sample_ids=[list(map(str, range(6)))])
    np.testing.assert_allclose(loaded.values.data, expected.matrix.values.data)


@pytest.mark.parametrize("sampling", ["jackknife", "bootstrap:10:17"])
def test_optional_sampling_is_joint_and_post_average(tmp_path, sampling):
    from sigmondsamplings.io.average import _resample
    file = sigmond_input(tmp_path)
    raw, output = tmp_path / "bins.hdf5", tmp_path / "samplings.hdf5"
    average_file(file, raw, normalise="mean")
    average_file(file, output, normalise="mean", sampling=sampling)
    index = SigmondLoader(raw).correlators
    expected = _resample(index.matrix(index.operators), sampling)
    loaded = SigmondLoader(output).correlators
    actual = loaded.matrix(loaded.operators)
    np.testing.assert_allclose(actual.values.data, expected.values.data)
    assert not actual.is_bins


def test_psq9_output_groups_roundtrip(tmp_path):
    a, _ = terms(rows=(1,), momentum=(3, 0, 0))
    b, _ = terms(rows=(1,), momentum=(2, 2, 1))
    file, output = tmp_path / "raw.hdf5", tmp_path / "out.hdf5"
    SigmondWriter().write_bins_hdf5(str(file), [*a._by_key.values(), *b._by_key.values()], group="raw", overwrite=True)
    report = average_file(file, output, normalise="mean")
    groups = [p["group"] for p in report["plans"]]
    assert len(set(groups)) == 2
    for group in groups:
        assert len(SigmondLoader(output, group=group).correlators.channels) == 1
    with pytest.raises(ValueError, match="explicit map"):
        average_file(output, normalise="sum", in_group=groups[0], dry_run=True)


def test_strict_coverage_and_transactional_failure(tmp_path):
    file = sigmond_input(tmp_path, missing=lambda row, t, i, j: row == 2 and t == 1 and i != j)
    output = tmp_path / "out.hdf5"
    output.write_bytes(b"previous result")
    with pytest.raises(ValueError, match="missing"):
        average_file(file, output, normalise="mean", overwrite=True)
    assert output.read_bytes() == b"previous result"
    result = average_file(file, output, normalise="mean", overwrite=True, time_policy="intersection")
    assert result["results"][0]["omitted_times"] == (1,)
    assert not list(tmp_path.glob("*.partial"))


def test_explicit_gi_recipe_aligns_maps_and_complex_coefficients(tmp_path):
    from dataclasses import replace

    file = sigmond_input(tmp_path)
    first, second = tmp_path / "a.hdf5", tmp_path / "b.hdf5"
    average_file(file, first, normalise="mean")
    original = SigmondLoader(first).correlators
    ops = tuple(original.operators)
    matrix = original.matrix(ops)
    # A separate GI file with reversed stored basis order.
    matrix.select(list(reversed(ops))).write(second, group="input", overwrite=True)
    targets = [replace(op, name="MAPPED" + op.name) for op in ops]
    definition = dict(kind="sigmond", basis_convention="aligned", result_operators=list(map(str, targets)),
                      terms=[dict(file=str(path), operators={str(a): str(b) for a, b in zip(targets, ops)},
                                  sample_ids=list(map(str, range(6))), coefficients={str(targets[0]): [0., 1.]})
                             for path in (first, second)])
    recipe, output = tmp_path / "mapped.toml", tmp_path / "mapped.hdf5"
    recipe.write_text(tomlkit.dumps(definition))
    average_file(recipe=recipe, output=output, normalise="mean")
    loaded = SigmondLoader(output).correlators.matrix(targets)
    scale = np.array([1j, 1])
    np.testing.assert_allclose(loaded.values.data,
                               matrix.values.data * scale[None, :, None, None] * scale.conj()[None, None, :, None])
    definition["terms"][1]["sample_ids"].reverse()
    recipe.write_text(tomlkit.dumps(definition))
    with pytest.raises(ValueError, match="sample order"):
        average_file(recipe=recipe, normalise="mean", dry_run=True)


SOURCE_TIMES = (0, 2, 5, 7)
SOURCE_FRAMES = (((1, 0, 0), (1, 2)), ((0, 1, 0), (1, 2)))
SOURCE_ORIGINS = ((14, 2, 15, 5), (0, 4, 2, 11))


def source_fixture(tmp_path, *, corrected=False, frames=SOURCE_FRAMES,
                   flavors=("nucleon", "pion"), defect=None):
    ensemble = EnsembleInfo("source_test", 10, spatial_extent=8, temporal_extent=16,
                            num_streams=1, num_bins=4,
                            tweak_info={"Omissions": "0 2 4 5 7 9", "rebin": 1})
    config_ids = ["r001:101", "r001:103", "r001:106", "r001:108"]
    recipe = dict(kind="sigmond", version=2, replica="r001",
                  phase="corrected" if corrected else "raw", sources=[])
    if not corrected:
        recipe["nt"] = 16
    expected = {}
    for s, origins in enumerate(SOURCE_ORIGINS):
        items = []
        direction = 1 if s == 0 else -1
        for flavor in flavors:
            antiperiodic = flavor in ("nucleon", "meson-baryon")
            irrep = "T1up" if flavor == "pion" else "G1g"
            for frame, (momentum, rows) in enumerate(frames):
                orbit = tuple(sorted(map(abs, momentum)))
                for row in rows:
                    if flavor in ("meson-baryon", "baryon-meson"):
                        pion = Hadron("pion", (0, 0, 0), "A1um", "SS")
                        pairs = [(pion, Hadron("nucleon", momentum, "G1g", "SS", i))
                                 for i in range(2)]
                        if flavor == "baryon-meson":
                            pairs = [pair[::-1] for pair in pairs]
                        ops = [BasicLapHOperator(pair, irrep, row, "doublet", backwards=s == 1)
                               for pair in pairs]
                    else:
                        ops = [BasicLapHOperator.single(flavor, momentum, irrep, row, "SS", i,
                                                        backwards=s == 1)
                               for i in range(2)]
                    term = np.zeros((len(SOURCE_TIMES), 2, 2, 4), dtype=complex)
                    for time_index, t in enumerate(SOURCE_TIMES):
                        factors = np.array([direction if 0 <= origin + direction * t < 16
                                            else -direction for origin in origins])
                        values = np.empty((2, 2, 4), dtype=complex)
                        for i, j in np.ndindex(2, 2):
                            bins = 40 * s + 20 * frame + 8 * row + 3 * i + j + t + np.arange(4) / 3
                            if (s, frame, row, t, i, j) == (0, 0, 1, 2, 0, 0):
                                bins = np.zeros(4)  # Measured real-only zero.
                            else:
                                bins = bins + 1j * (4 * i - 2 * j + s + np.arange(4) / 7)
                            values[i, j] = bins
                            if row == 2 and (i, j) == (1, 0):
                                continue
                            if defect and defect(s, frame, row, t, i, j):
                                continue
                            if antiperiodic and corrected:
                                bins = bins * factors
                            key = CorrelatorAtTimeInfo(CorrelatorInfo(ops[i], ops[j]), t)
                            info = observable_info_for(key.to_sigmond(), "re", ensemble)
                            items.append(SigmondBins(bins, info, is_complex=np.iscomplexobj(bins)))
                        if row == 2:
                            values[1, 0] = values[0, 1].conj()
                        assembled = (values + values.swapaxes(0, 1).conj()) / 2
                        term[time_index] = assembled * (factors if antiperiodic else 1)
                    expected.setdefault((orbit, irrep), []).append(term)
        # Exercise both group autodetection and explicit nested group selection.
        path = tmp_path / f"source-{s}.hdf5"
        SigmondWriter().write_bins_hdf5(str(path), items, group="bins/source", overwrite=True)
        entry = dict(id=f"hit{s}", file=path.name, config_ids=config_ids.copy())
        if s:
            entry.update(group="/bins/source/", key_form="plain")
        if not corrected:
            entry["t0"] = list(origins)
        recipe["sources"].append(entry)
    return recipe, expected


def _source_recipe(tmp_path, spec):
    path = tmp_path / "sources.toml"
    path.write_text(tomlkit.dumps(spec))
    return path


def _source_matrix(path, plan):
    index = SigmondLoader(path, group=plan["group"], lazy=True).correlators
    return index.matrix(plan["result_operators"])


def test_source_recipe_cli_phase_normalisation_and_joint_jackknife(tmp_path, monkeypatch):
    from sigmondsamplings.io import lazy

    spec, expected = source_fixture(tmp_path)
    recipe = _source_recipe(tmp_path, spec)
    output = tmp_path / "averaged.hdf5"
    cli = CliRunner()
    command = ["average", "--recipe", str(recipe), "-o", str(output), "--normalise", "mean",
               "--tmin", "1", "--tmax", "5"]

    def no_sample_reads(*args, **kwargs):
        pytest.fail("dry-run read correlator values")

    with monkeypatch.context() as patch:
        patch.setattr(lazy, "_read_record", no_sample_reads)
        patch.setattr(lazy, "materialize", no_sample_reads)
        dry = cli.invoke(app, [*command, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    plan = json.loads(dry.output)
    assert not output.exists()
    assert len(plan["plans"]) == 2
    assert [source["group"] for source in plan["sources"]] == ["bins/source"] * 2
    assert plan["sources"][1]["config_ids"] == spec["sources"][1]["config_ids"]
    assert plan["sources"][1]["t0"] == list(SOURCE_ORIGINS[1])
    for group in plan["plans"]:
        assert group["separations"] == [2, 5]
        assert group["term_count"] == group["divisor"] == 8
        assert {term["direction"] for term in group["source_terms"]} == {1, -1}
        expected_rule = "antiperiodic" if "_G1g_" in group["group"] else "as_stored"
        assert {term["phase_rule"] for term in group["source_terms"]} == {expected_rule}
    native = SigmondLoader(tmp_path / "source-0.hdf5").correlators.ensemble_info
    assert native.num_measurements == 10 and native.num_bins == 4
    assert native.tweak_info == {"omissions": "0 2 4 5 7 9", "rebin": 1}

    written = cli.invoke(app, command)
    assert written.exit_code == 0, written.output
    report = json.loads(written.output)
    assert report["plans"] == plan["plans"]
    summed, resampled = tmp_path / "sum.hdf5", tmp_path / "jackknife.hdf5"
    average_file(recipe=recipe, output=summed, normalise="sum", tmin=1, tmax=5)
    average_file(recipe=recipe, output=resampled, normalise="mean", tmin=1, tmax=5,
                 sampling="jackknife")
    corrected_dir = tmp_path / "corrected"
    corrected_dir.mkdir()
    corrected_spec, _ = source_fixture(corrected_dir, corrected=True)
    corrected = corrected_dir / "averaged.hdf5"
    average_file(recipe=_source_recipe(corrected_dir, corrected_spec), output=corrected,
                 normalise="mean", tmin=1, tmax=5)
    for group in plan["plans"]:
        irrep = group["group"].split("_")[1]
        contributions = np.stack(expected[((0, 0, 1), irrep)])[:, 1:3]
        direct = contributions.mean(axis=0)
        np.testing.assert_allclose(_source_matrix(output, group).values.data, direct)
        np.testing.assert_allclose(_source_matrix(corrected, group).values.data, direct)
        np.testing.assert_allclose(_source_matrix(summed, group).values.data,
                                   contributions.sum(axis=0))
        matrix = _source_matrix(resampled, group)
        jackknife = np.stack([direct.mean(axis=-1),
                              *(np.delete(direct, i, axis=-1).mean(axis=-1) for i in range(4))],
                             axis=-1)
        assert not matrix.is_bins
        assert matrix.values.ensemble_info.tweak_info == native.tweak_info
        np.testing.assert_allclose(matrix.values.data, jackknife)
        query = cli.invoke(app, ["query", "corr", str(output), "--group", group["group"],
                                 "--channels", "--format", "json"])
        assert query.exit_code == 0, query.output
        with h5py.File(output) as handle:
            assert json.loads(handle[group["group"]]["AveragingManifest"].asstr()[()]) == report


@pytest.mark.parametrize("case, message", [
    ("channel", r"hit1.*raw channels differ.*missing"),
    ("operator", r"hit1.*operator identities differ.*missing"),
    ("cell", r"hit1.*missing cell.*at separation 2"),
    ("separation", r"hit1.*missing separations.*2"),
    ("input", r"hit1.*repeated input file/group"),
    ("alias", r"hit1.*repeated input file/group"),
    ("source_id", "duplicate source ID"),
    ("order", r"hit1.*configuration ID order"),
    ("origins", r"hit1.*t0 must have one origin"),
    ("extent", "differs from ensemble Nt"),
    ("rebinned", "rebinned inputs"),
    ("samplings", "expected configuration bins"),
])
def test_source_recipe_rejects_invalid_metadata_in_dry_run(tmp_path, case, message):
    def defect(s, frame, row, t, i, j):
        if s != 1 or frame != 0 or row != 1:
            return False
        return (case == "channel" or (case == "operator" and 1 in (i, j))
                or (case == "separation" and t == 2)
                or (case == "cell" and t == 2 and i != j))

    spec, _ = source_fixture(tmp_path, flavors=("nucleon",), defect=defect)
    first, second = spec["sources"]
    path = tmp_path / first["file"]
    if case == "input":
        second["file"] = first["file"]
    elif case == "alias":
        with h5py.File(path, "r+") as handle:
            handle["second_name"] = handle["bins/source"]
        first["group"] = "bins/source"
        second.update(file=first["file"], group="second_name")
    elif case == "source_id":
        second["id"] = first["id"]
    elif case == "order":
        second["config_ids"].reverse()
    elif case == "origins":
        second["t0"].pop()
    elif case == "extent":
        spec["nt"] = 17
    elif case == "rebinned":
        with h5py.File(path, "r+") as handle:
            group = handle["bins/source"]
            header = group["Header"][()].replace(b"<Omissions>", b"<Rebin>2</Rebin><Omissions>")
            del group["Header"]
            group.create_dataset("Header", data=header)
    elif case == "samplings":
        sampling = tmp_path / "sampling.hdf5"
        spec["sources"] = [first]
        average_file(recipe=_source_recipe(tmp_path, spec), output=sampling,
                     normalise="mean", sampling="jackknife")
        first["file"] = sampling.name
    with pytest.raises(ValueError, match=message):
        average_file(recipe=_source_recipe(tmp_path, spec), normalise="mean", dry_run=True)


def test_source_recipe_keeps_distinct_psq9_orbits(tmp_path):
    frames = (((3, 0, 0), (1,)), ((2, 2, 1), (1, 2)), ((2, -1, 2), (1,)))
    spec, expected = source_fixture(tmp_path, corrected=True, frames=frames, flavors=("pion",))
    recipe = _source_recipe(tmp_path, spec)
    dry = average_file(recipe=recipe, normalise="mean", dry_run=True)
    assert {tuple(group["orbit"]): group["divisor"] for group in dry["plans"]} == {
        (0, 0, 3): 2, (1, 2, 2): 6,
    }
    output = tmp_path / "averaged.hdf5"
    report = average_file(recipe=recipe, output=output, normalise="mean")
    assert dry["plans"] == report["plans"]
    with h5py.File(output) as handle:
        for group in report["plans"]:
            orbit = tuple(group["orbit"])
            manifest = json.loads(handle[group["group"]]["AveragingManifest"].asstr()[()])
            assert manifest["plans"] == report["plans"]
            np.testing.assert_allclose(_source_matrix(output, group).values.data,
                                       np.mean(expected[(orbit, "T1up")], axis=0))
    for source in spec["sources"]:
        with pytest.raises(ValueError, match="overwrite a recipe input"):
            average_file(recipe=recipe, output=tmp_path / source["file"], normalise="mean",
                         overwrite=True)


@pytest.mark.parametrize("flavor, rule", [("meson-baryon", "antiperiodic"),
                                         ("baryon-meson", "as_stored")])
def test_source_recipe_phase_uses_constituent_order(tmp_path, flavor, rule):
    spec, expected = source_fixture(tmp_path, flavors=(flavor,))
    output = tmp_path / "averaged.hdf5"
    report = average_file(recipe=_source_recipe(tmp_path, spec), output=output, normalise="mean")
    plan, = report["plans"]
    assert {term["phase_rule"] for term in plan["source_terms"]} == {rule}
    np.testing.assert_allclose(_source_matrix(output, plan).values.data,
                               np.mean(expected[((0, 0, 1), "G1g")], axis=0))


def test_source_recipe_resolves_distinct_groups_in_one_file(tmp_path):
    spec, expected = source_fixture(tmp_path, flavors=("nucleon",))
    first, second = spec["sources"]
    with h5py.File(tmp_path / first["file"], "r+") as dest:
        with h5py.File(tmp_path / second["file"]) as source:
            source.copy("bins/source", dest, name="other_source")
    first["group"] = "bins/source"
    second.update(file=first["file"], group="other_source")
    output = tmp_path / "averaged.hdf5"
    report = average_file(recipe=_source_recipe(tmp_path, spec), output=output, normalise="mean")
    plan, = report["plans"]
    assert [source["group"] for source in report["sources"]] == ["bins/source", "other_source"]
    np.testing.assert_allclose(_source_matrix(output, plan).values.data,
                               np.mean(expected[((0, 0, 1), "G1g")], axis=0))


@pytest.mark.sigmond_oracle
def test_live_sigmond_matrix_superposition_and_native_read(tmp_path, sigmond_binary):
    from sigmond_oracle import parse_log
    index, _ = terms()
    plan, ms = matrices(index)
    # Export each assembled term, including the complex off-diagonals, then
    # ask Sigmond's real matrix-superposition task to form the reference sum.
    source = tmp_path / "input.hdf5"
    SigmondWriter(include_imaginary=True).write_bins_hdf5(
        str(source), [obs for m in ms for obs in m.to_collection()], group="input", overwrite=True)
    result = average_matrices(ms, normalise="sum", result_operators=plan.result_operators,
                              sample_ids=[list(map(str, range(6)))] * 3)
    # Also load an SS-produced file (including its extra manifest dataset) in
    # the native reader. Unit coefficients on a single GI term copy its bins.
    ours = tmp_path / "ours.hdf5"
    average_file(source, ours, normalise="sum")
    root = ET.Element("SigMonD")
    init = ET.SubElement(root, "Initialize")
    ET.SubElement(init, "ProjectName").text = "average_oracle"
    log = tmp_path / "log.xml"
    ET.SubElement(init, "LogFile").text = str(log)
    header = ET.fromstring(SigmondWriter()._generate_bins_header_xml(ENS))
    init.append(header.find("MCBinsInfo"))
    ET.SubElement(ET.SubElement(init, "MCSamplingInfo"), "Jackknife")
    files = ET.SubElement(ET.SubElement(init, "MCObservables"), "BinData")
    ET.SubElement(files, "FileName").text = f"{source}[input]"
    ET.SubElement(files, "FileName").text = f"{ours}[{plan.group_name}]"
    sequence = ET.SubElement(root, "TaskSequence")
    all_targets = {}
    for name, bases in (("copy", [plan.result_operators]), ("reference", [m.operators for m in ms])):
        task = ET.SubElement(sequence, "Task")
        for tag, text in dict(Action="DoObsFunction", Type="CorrelatorMatrixSuperposition",
                              Mode="bins", MinimumTimeSeparation="0", MaximumTimeSeparation="1").items():
            ET.SubElement(task, tag).text = text
        targets = plan.result_operators
        if name == "copy":
            from dataclasses import replace
            targets = tuple(replace(op, name="COPY" + op.name) for op in targets)
        all_targets[name] = targets
        ordered = ET.SubElement(task, "ResultOperatorOrderedList")
        for op in targets:
            ordered.append(op.to_xml())
        for basis in bases:
            ordered = ET.SubElement(task, "OperatorOrderedList")
            for op in basis:
                item = ET.SubElement(ordered, "Item")
                item.append(op.to_xml())
                ET.SubElement(item, "Coefficient").text = "1"
        ET.SubElement(task, "HermitianMatrix")
        write = ET.SubElement(task, "WriteToFile")
        for tag, text in dict(FileType="bins", FileFormat="hdf5", FileName=f"{tmp_path / (name + '.hdf5')}[output]").items():
            ET.SubElement(write, tag).text = text
    xml = tmp_path / "task.xml"
    ET.ElementTree(root).write(xml)
    proc = subprocess.run([sigmond_binary, str(xml)], capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    _, errors = parse_log(log)
    # This task reports Status=Done; the rotation harness expects Success.
    assert not [error for error in errors if error != "Done"], errors
    for name in ("reference", "copy"):
        native_index = SigmondLoader(tmp_path / (name + ".hdf5"), group="output").correlators
        ops = all_targets[name]
        native = native_index.matrix(ops)
        np.testing.assert_allclose(native.values.data, result.matrix.values.data, rtol=1e-13, atol=1e-13)
