"""The fake forge, as a fixture."""

from __future__ import annotations

import pytest

from tests.apps.panel_builder.fakes import FakeForge


@pytest.fixture
def project() -> FakeForge:
    return FakeForge()
