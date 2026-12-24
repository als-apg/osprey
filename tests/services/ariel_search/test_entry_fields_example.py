"""Writing and publishing through the service with the shared example entry-fields adapter."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from osprey.services.ariel_search.models import FacilityEntryCreateRequest, SyncStatus
from tests.fixtures.ariel_entry_fields import (  # noqa: F401 - fixtures used by name
    EXAMPLE_SOURCE_SYSTEM,
    dict_repository_fixture,
    example_config,
    example_entry_fields_fixture,
)


def _service(repository):
    from osprey.services.ariel_search.service import ARIELSearchService

    return ARIELSearchService(config=example_config(), pool=MagicMock(), repository=repository)


@pytest.mark.asyncio
async def test_supports_write_toggle(example_entry_fields, dict_repository):
    """With writes off the service refuses and nothing is recorded."""
    example_entry_fields.state.supports_write = False
    assert example_entry_fields.supports_write is False
    with pytest.raises(NotImplementedError):
        await _service(dict_repository).create_entry(
            FacilityEntryCreateRequest(subject="s", details="d")
        )
    assert example_entry_fields.state.created == []
    assert dict_repository.entries == {}


@pytest.mark.asyncio
async def test_write_then_publish_through_services(example_entry_fields, dict_repository):
    """A write through one service is read back and published by another."""
    request = FacilityEntryCreateRequest(
        subject="Beam lost", details="RF trip", author="op", tags=["rf"]
    )
    result = await _service(dict_repository).create_entry(request)
    assert result.entry_id == "example-1"
    assert result.source_system == EXAMPLE_SOURCE_SYSTEM
    assert result.sync_status == SyncStatus.PENDING_SYNC
    assert dict_repository.entries["example-1"]["author"] == "op"

    from osprey.services.ariel_search.entry_fields import EntryFieldError

    with pytest.raises(EntryFieldError, match="Book is required"):
        await _service(dict_repository).publish_entry("example-1", logbook="ops")

    published = await _service(dict_repository).publish_entry(
        "example-1", logbook="ops", fields={"book": "ops"}
    )
    assert published.entry_id == "example-2"
    sent = example_entry_fields.state.created[-1]
    assert sent.subject == "Beam lost"
    assert sent.author == "op"
    assert sent.tags == ["rf"]
    assert sent.logbook == "ops"
    assert sent.metadata["book"] == "ops"
