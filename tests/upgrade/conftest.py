"""Shared fixtures for the deployment upgrade tests."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator

import pytest

CORPUS_RELEASE = "OSPREY_CORPUS_RELEASE"
"""The variable naming the release, ``YYYY.M``, these tests judge as; unset, the running one."""


@pytest.fixture(scope="package", autouse=True)
def _judged_as_the_named_release() -> Iterator[None]:
    """Make the upgrade judge as the release :data:`CORPUS_RELEASE` names.

    Warning windows then fall as they will once that release is tagged. The
    scope is wider than a module because module fixtures upgrade deployments
    too. Only the date moves: the build stays an unreleased one, so no stamp
    records the named release.
    """
    named = os.environ.get(CORPUS_RELEASE)
    if named is None:
        yield
        return
    if not re.fullmatch(r"20\d\d\.([1-9]|1[0-2])", named):
        raise pytest.UsageError(f"{CORPUS_RELEASE}={named!r} is not a release; write YYYY.M")
    import osprey

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(osprey, "__version__", f"{named}.0")
        yield


@pytest.fixture(autouse=True)
def _stamp_records_no_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the stamp writer see an unreleased build.

    Without it, the bytes a test's stamp holds would depend on whether the
    checkout sits on a release tag. Tests of the release resolution patch
    ``is_release`` back to True themselves.
    """
    import osprey.upgrade.stamp as stamp

    monkeypatch.setattr(stamp, "is_release", lambda: False)
