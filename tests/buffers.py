"""Test helper: the writable sample buffer behind an observable's read-only ``.data``.

Library users get read-only views and build new snapshots with ``with_data``.
Tests that fabricate fixtures in place write through this helper instead.
"""


def writable(obj):
    """The buffer that ``obj.data`` views (materializing a lazy record first)."""
    obj.data  # noqa: B018 - loads a lazy record
    if "_data_cache" in obj.__dict__:
        return obj.__dict__["_data_cache"]
    return obj._data
