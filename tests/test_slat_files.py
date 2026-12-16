"""``slat.files.atomic_replace``: failure isolation, cleanup, concurrency, fsync, encoding.

Set ``SLAT_ATOMIC_TEST_DIR`` to a directory on a shared filesystem to run the
multi-process test there instead of under pytest's local ``tmp_path``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import uuid
from pathlib import Path

import pytest

import slat.files as files
from slat.files import atomic_replace


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


# -- basic replacement -------------------------------------------------------


def test_creates_then_replaces(tmp_path):
    target = tmp_path / "status"
    assert atomic_replace(target, "one\n") == target
    assert target.read_text() == "one\n"
    atomic_replace(str(target), b"two")
    assert target.read_bytes() == b"two"
    assert _names(tmp_path) == ["status"]


def test_empty_content(tmp_path):
    target = tmp_path / "0003.done"
    atomic_replace(target, "")
    assert target.read_bytes() == b""


@pytest.mark.parametrize("hidden, prefix", [(True, ".out.json."), (False, "out.json.")])
def test_temp_name_is_private_and_in_destination_dir(tmp_path, monkeypatch, hidden, prefix):
    seen = {}
    real = files.tempfile.mkstemp

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(files.tempfile, "mkstemp", spy)
    atomic_replace(tmp_path / "out.json", "{}", hidden_temp=hidden)
    assert Path(seen["dir"]) == tmp_path
    assert seen["prefix"] == prefix and seen["suffix"] == ".tmp"


# -- failure before replace --------------------------------------------------


def _seed(tmp_path: Path) -> Path:
    target = tmp_path / "manifest.toml"
    target.write_bytes(b"original contents\n")
    return target


def test_failed_rename_leaves_target_and_no_temp(tmp_path, monkeypatch):
    target = _seed(tmp_path)

    def boom(src, dst):
        assert Path(src).read_bytes() == b"new contents"  # complete before the rename
        raise OSError("simulated rename failure")

    monkeypatch.setattr(files.os, "replace", boom)
    with pytest.raises(OSError, match="simulated"):
        atomic_replace(target, "new contents")
    assert target.read_bytes() == b"original contents\n"
    assert _names(tmp_path) == ["manifest.toml"]


def test_failed_write_leaves_target_and_no_temp(tmp_path, monkeypatch):
    target = _seed(tmp_path)
    real_fdopen = os.fdopen

    class Broken:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()
            return False

        def write(self, data):
            self._handle.write(data[: len(data) // 2])
            raise OSError("simulated ENOSPC")

    monkeypatch.setattr(files.os, "fdopen", lambda fd, mode: Broken(real_fdopen(fd, mode)))
    with pytest.raises(OSError, match="ENOSPC"):
        atomic_replace(target, "x" * 1000)
    assert target.read_bytes() == b"original contents\n"
    assert _names(tmp_path) == ["manifest.toml"]


def test_failed_fsync_leaves_target_and_no_temp(tmp_path, monkeypatch):
    target = _seed(tmp_path)

    def boom(fd):
        raise OSError("simulated EIO")

    monkeypatch.setattr(files.os, "fsync", boom)
    with pytest.raises(OSError, match="EIO"):
        atomic_replace(target, "new", fsync=True)
    assert target.read_bytes() == b"original contents\n"
    assert _names(tmp_path) == ["manifest.toml"]


def test_interrupt_cleans_up(tmp_path, monkeypatch):
    target = _seed(tmp_path)

    def interrupt(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(files.os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        atomic_replace(target, "new")
    assert target.read_bytes() == b"original contents\n"
    assert _names(tmp_path) == ["manifest.toml"]


def test_encoding_error_writes_nothing(tmp_path):
    target = _seed(tmp_path)
    with pytest.raises(UnicodeEncodeError):
        atomic_replace(target, "π", encoding="ascii")
    assert target.read_bytes() == b"original contents\n"
    assert _names(tmp_path) == ["manifest.toml"]


# -- parents -----------------------------------------------------------------


def test_missing_parent_raises_without_make_parents(tmp_path):
    with pytest.raises(FileNotFoundError):
        atomic_replace(tmp_path / "a" / "b" / "status", "x")
    assert _names(tmp_path) == []


def test_make_parents(tmp_path):
    target = tmp_path / "a" / "b" / "status"
    atomic_replace(target, "x", make_parents=True)
    assert target.read_text() == "x"
    assert _names(target.parent) == ["status"]


# -- fsync -------------------------------------------------------------------


@pytest.mark.parametrize("requested", [True, False])
def test_fsync_only_when_requested_and_before_rename(tmp_path, monkeypatch, requested):
    events: list[str] = []
    real_fsync, real_replace = files.os.fsync, files.os.replace

    def fsync(fd):
        events.append("fsync")
        real_fsync(fd)

    def replace(src, dst):
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(files.os, "fsync", fsync)
    monkeypatch.setattr(files.os, "replace", replace)
    target = tmp_path / "record.json"
    atomic_replace(target, '{"ok": true}\n', fsync=requested)
    assert events == (["fsync", "replace"] if requested else ["replace"])
    assert target.read_text() == '{"ok": true}\n'


# -- encoding ----------------------------------------------------------------


def test_str_is_utf8_regardless_of_locale(tmp_path, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    target = tmp_path / "label.txt"
    text = "ππ → ρ  Γ(ℓ=1)\n"
    atomic_replace(target, text)
    assert target.read_bytes() == text.encode("utf-8")


def test_no_newline_translation(tmp_path):
    target = tmp_path / "lines"
    atomic_replace(target, "a\r\nb\nc\r")
    assert target.read_bytes() == b"a\r\nb\nc\r"


def test_explicit_encoding(tmp_path):
    target = tmp_path / "latin"
    atomic_replace(target, "café", encoding="latin-1")
    assert target.read_bytes() == "café".encode("latin-1")


def test_bytes_like(tmp_path):
    target = tmp_path / "blob"
    atomic_replace(target, bytearray(b"\x00\xff"))
    assert target.read_bytes() == b"\x00\xff"


# -- concurrency -------------------------------------------------------------


def test_threads_to_one_target_all_succeed(tmp_path):
    """kbfit's regression shape: many writers, one status file, no failures."""
    import concurrent.futures as cf

    target = tmp_path / "status"

    def write(i):
        try:
            atomic_replace(target, f"status {i}\n")
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"
        return None

    with cf.ThreadPoolExecutor(max_workers=32) as pool:
        failures = [problem for problem in pool.map(write, range(256)) if problem]
    assert not failures, failures[:3]
    assert target.read_text().startswith("status ")
    assert _names(tmp_path) == ["status"]


_WRITER = textwrap.dedent(
    """
    import sys
    from slat.files import atomic_replace

    target, ident, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    body = bytes([65 + ident]) * 200_000
    for n in range(rounds):
        atomic_replace(target, b"%d:%d:" % (ident, n) + body + b":end", fsync=(n % 4 == 0))
    """
)


def _check_complete(data: bytes) -> None:
    head, _, rest = data.partition(b":")
    ident = int(head)
    _, _, rest = rest.partition(b":")
    assert rest == bytes([65 + ident]) * 200_000 + b":end", "torn or mixed file"


def test_processes_to_one_target_leave_one_complete_file(tmp_path):
    base = Path(os.environ.get("SLAT_ATOMIC_TEST_DIR") or tmp_path)
    workdir = base / f"slat-atomic-{uuid.uuid4().hex}"
    workdir.mkdir(parents=True)
    target = workdir / "status"
    target.write_bytes(b"0:0:" + b"A" * 200_000 + b":end")

    env = dict(os.environ)
    root = str(Path(files.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))

    stop = threading.Event()
    reads: list[int] = []
    errors: list[BaseException] = []

    def reader():
        while not stop.is_set():
            try:
                _check_complete(target.read_bytes())
                reads.append(1)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return

    thread = threading.Thread(target=reader)
    thread.start()
    writers = 6
    procs = [
        subprocess.Popen([sys.executable, "-c", _WRITER, str(target), str(i), "40"], env=env,
                         stderr=subprocess.PIPE)
        for i in range(writers)
    ]
    try:
        results = [(p.wait(timeout=300), p.stderr.read().decode()) for p in procs]
    finally:
        stop.set()
        thread.join()
    assert all(code == 0 for code, _ in results), [err for code, err in results if code]
    assert not errors, errors[0]
    assert reads, "reader never observed the file"
    _check_complete(target.read_bytes())
    assert _names(workdir) == ["status"]
    if os.environ.get("SLAT_ATOMIC_TEST_DIR"):
        target.unlink()
        workdir.rmdir()
