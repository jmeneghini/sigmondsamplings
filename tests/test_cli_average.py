"""Sigmond averaging CLI, atomic publication and independent native parity."""
import json
import subprocess
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest
from test_correlator_average import ENS, matrices, terms
from typer.testing import CliRunner

from sigmondsamplings.cli.main import app
from sigmondsamplings.correlators import average_matrices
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
    import tomlkit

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

    import tomlkit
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
