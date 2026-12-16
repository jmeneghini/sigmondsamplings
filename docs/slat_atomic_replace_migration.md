# `slat.files.atomic_replace`: caller migration note

fvspec redesign plan §16, step 3. The helper is in `slat/files.py`, with tests in
`tests/test_slat_files.py`. Neither caller uses it yet. The plan says to exercise both callers
against this slat revision before changing their imports. A separate session is
also editing fvspec's publication code.

## The helper

```python
from slat.files import atomic_replace

atomic_replace(path, data, *, encoding="utf-8", fsync=False,
               make_parents=False, hidden_temp=True) -> Path
```

- It writes to a private `tempfile.mkstemp` file in `path`'s directory, closes the file, then
  calls `os.replace`. The temp file is removed on any `BaseException`.
- `str` is encoded with `encoding` (UTF-8 by default, whatever the locale). There is no newline
  translation. `bytes` and `bytearray` data are written verbatim.
- `fsync=True` flushes and fsyncs the temp file before the rename. The directory is not fsynced.
  Both current callers have the same behavior.
- `make_parents=True` runs `mkdir(parents=True, exist_ok=True)` first.
- `hidden_temp` sets the temp file name: `.<name>.<rand>.tmp` (fvspec) or
  `<name>.<rand>.tmp` (kbfit).
- The new file has mode `0o600`, which comes from `mkstemp`. Both callers already behave this way.
- There is no no-replace or `publish_new` helper. That stays in fvspec (plan step 3.2).

## Side-by-side of the current writers

| | kbfit `project/run.py::_atomic_write` (Ernest `dev` `9e4114b`) | fvspec `publish.py::atomic_write` |
|---|---|---|
| temp name | `mkstemp(dir=parent, prefix=f"{name}.", suffix=".tmp")` | `mkstemp(dir=parent, prefix=f".{name}.", suffix=".tmp")` |
| data | `str` only, text mode, `encoding="utf-8"` | `str` (`.encode()` gives UTF-8) or `bytes` |
| parents | `mkdir(parents=True, exist_ok=True)` | not created |
| durability | no flush/fsync | flush + fsync |
| cleanup | unlink temp on `BaseException` | unlink in `_temporary` on write failure; `finally: unlink` after `os.replace` (a no-op on success) |

## Wrapper changes (do not apply yet)

### kbfit: `src/kbfit/project/run.py`

kbfit already imports `slat.toml_config` and pins `sigmondsamplings>=0.5.1,<0.6`. Before
switching, bump that pin to `>=0.5.2,<0.6`, the first release that ships `slat.files`.

```python
from slat.files import atomic_replace

def _atomic_write(path: Path, text: str) -> None:
    """<keep the existing docstring about the 128-wide array race>"""
    atomic_replace(path, text, make_parents=True, hidden_temp=False)
```

Keep the private `_atomic_write` name, because
`test_atomic_write_survives_concurrent_writers_to_one_target` imports it. `hidden_temp=False`
keeps temp names byte-identical (`status.<rand>.tmp`). The written bytes, run paths, hashes and
manifests are unchanged. After the switch, drop `import tempfile` if nothing else in `run.py`
uses it.

This change is out of scope, but should get its own patch: several other kbfit writers still use
a pid-named temp, `<name>.{os.getpid()}.tmp`. These are `execute/attempts.py:76` and
`execute/worker.py:227, 246, 287, 426, 450, 467`. The `_atomic_write` docstring says pids can
collide across nodes. Any of these whose target has more than one writer is a candidate for
`atomic_replace`. Line 426 (`results_h5`) is written by h5py into a path, so it needs a
different approach.

### fvspec: `fvspec/src/fvspec/publish.py`

```python
from slat.files import atomic_replace

def atomic_write(path: str | Path, data: str | bytes) -> None:
    """Replace ``path`` atomically with ``data``."""
    atomic_replace(path, data, fsync=True)
```

The default `hidden_temp=True` and default UTF-8 match the current behavior, and no parents are
created, also as now. Keep `_temporary`, `publish_new`, `claim_file`, `claim_dir` and
`dumps_json` in fvspec. `_temporary` is still needed by `publish_new`.

## Regression tests to run when switching

kbfit, against this slat revision (`PYTHONPATH=<sigmondsamplings checkout>`):

- `tests/python/test_distributed_execution.py::test_atomic_write_survives_concurrent_writers_to_one_target`.
  This test is present on Ernest.
- `tests/python/test_run_creation.py`. This file is missing on Ernest `9e4114b` and lives only
  in the Mac tree.
- `tests/python/test_run_registry.py::test_check_detects_config_tampering`. This file is also
  missing on Ernest `9e4114b` and Mac-only.
- On Ernest, also run the existing `tests/python/test_run_records.py`, `test_run_report.py` and
  `test_run_selectors.py`. They exercise the status, record and sentinel writes.

fvspec: `tests/test_publication.py` and `tests/test_run.py`.

## Evidence for this revision

All jobs ran on the green partition with `lqcd-ernest` unchanged and `PYTHONPATH` set to the
worktree. The job scripts and logs are in `/latticeQCD/raid3/jmeneghini/slat-atomic-replace/`.

- **Job 1934275** (`qcdcomp-0-21`, 2 CPUs, 4G) ran the tree at `6a238c2` plus the uncommitted
  `slat/files.py` and `tests/test_slat_files.py`. These are the same contents as the commit
  that adds them.
  - `tests/test_slat_files.py` on node-local `/tmp` (ext4): 19 passed.
  - The multi-process test with `SLAT_ATOMIC_TEST_DIR` on `/latticeQCD/raid3` (nfs4
    `qcdrai:/lqcdraid3`): 1 passed.
  - Baseline: `test_fitting_driver.py` and `test_slat_reexports.py` gave 65 passed. The five-file
    pivot, effective, average, from-data and pycalq-levels set gave 132 passed.
- **Cross-node writers on nfs4.** Jobs 1934276 and 1934281 each had 2 nodes with 1 task per
  node. One task per node replaced a single 1 MB file on raid3 (fsync on alternate writes). A
  reader on the batch node checked that every read was a complete file from one writer. See
  `logs/slat-atomic-xnode-<job>.out`.
  - Job 1934276 (`qcdcomp-0-[17,18]`): 300 writes per task, but the tasks overlapped only about
    1.5 s. All writes succeeded and there were 51,119 complete reads with no torn reads and no
    ESTALE.
  - Job 1934281 (`qcdcomp-0-[17,18]`): both tasks started at the same wall-clock time with 1500
    writes each, and they overlapped for 7 s. All 3000 replacements succeeded. The reader made
    61,331 complete reads with 0 torn reads and 0 ESTALE retries.
  - In both jobs, only `status` remained afterwards: no temp files.
  - These runs are evidence, not proof. The reader was on one client node, and NFS close-to-open
    consistency was not stressed beyond this.
