"""Atomic replacement of one file's contents (standard library only).

:func:`atomic_replace` writes the new contents to a private temporary file in
the destination directory and renames it over the destination with
:func:`os.replace`. Readers see either the old file or the complete new one.

The temporary name comes from :func:`tempfile.mkstemp` (``O_EXCL`` with a
random name), never from the destination alone. kbfit once used a fixed
``<name>.tmp``; on a 128-wide Slurm array two workers updating one status file
shared that name, the first rename consumed the second writer's file, and the
loser exited with ``ENOENT`` after its fit had succeeded. A pid suffix is not
enough either, because the shared filesystem spans nodes that can reuse pids.
Keeping the temporary file in the destination directory keeps the rename on one
filesystem, which is what makes it atomic.

This module only replaces. Publication that must refuse an existing
destination (link-into-place) stays with the application that needs it.
"""

from __future__ import annotations

import os
import tempfile
from os import PathLike
from pathlib import Path

__all__ = ["atomic_replace"]


def atomic_replace(
    path: str | PathLike[str],
    data: str | bytes,
    *,
    encoding: str = "utf-8",
    fsync: bool = False,
    make_parents: bool = False,
    hidden_temp: bool = True,
) -> Path:
    """Replace *path* with *data* atomically and return the destination path.

    Parameters
    ----------
    path
        Destination file. It is created if missing and replaced if present.
    data
        ``bytes`` are written verbatim. ``str`` is encoded with *encoding*;
        no newline translation is applied.
    encoding
        Encoding for ``str`` data (default UTF-8 on every platform, independent
        of the locale).
    fsync
        Flush and ``os.fsync`` the temporary file before the rename, so the
        renamed file's contents are durable. The directory entry itself is not
        fsynced.
    make_parents
        Create missing parent directories first. Otherwise a missing parent
        raises :class:`FileNotFoundError` and nothing is written.
    hidden_temp
        Name the temporary file ``.<name>.<random>.tmp`` (default) rather than
        ``<name>.<random>.tmp``. Either way it ends in ``.tmp`` and never ends
        with the destination's own suffix.

    On any failure (including encoding errors and interrupts) the temporary
    file is removed and the destination is left as it was. The new file has
    the :func:`tempfile.mkstemp` mode (``0o600``); callers that need other
    permissions set them on the destination after the call.
    """
    target = Path(path)
    payload = data.encode(encoding) if isinstance(data, str) else bytes(data)
    if make_parents:
        target.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".{target.name}." if hidden_temp else f"{target.name}."
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=prefix, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return target
