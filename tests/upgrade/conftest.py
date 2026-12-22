"""Shared fixtures for the deployment upgrade tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _stamp_records_no_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the stamp writer see an unreleased build.

    Without it, the bytes a test's stamp holds would depend on whether the
    checkout sits on a release tag. Tests of the release resolution patch
    ``is_release`` back to True themselves.
    """
    import osprey.upgrade.stamp as stamp

    monkeypatch.setattr(stamp, "is_release", lambda: False)
