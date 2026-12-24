"""The packaged settings registry, read fresh for each module that checks it."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from osprey import settings_registry
from osprey.settings_registry import SettingsRegistry


@pytest.fixture(scope="module")
def packaged() -> Iterator[SettingsRegistry]:
    settings_registry.registry.cache_clear()
    try:
        yield settings_registry.registry()
    finally:
        settings_registry.registry.cache_clear()
