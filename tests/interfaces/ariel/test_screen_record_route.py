"""Tests of ``GET /api/entries/{entry_id}/screen-records/{n}``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from osprey.services.ariel_search.screen_record import digest, parse_record, write_record_list
from tests.interfaces.ariel._attachments import ATT_ID, attachment_entry
from tests.interfaces.ariel._routes_app import routes_app
from tests.services.ariel_search.test_screen_record import _bytes, _channel, _record, _widget

ENTRY_ID = "e-att"


def _screen_record(channel: str) -> Any:
    # 5e-7 is how the viewer writes it; Python would write 5e-07.
    data = _bytes(_record(_widget("w", _channel(channel, raw=0.123))))
    record = parse_record(data.replace(b"0.123", b"5e-7"))
    assert record is not None
    assert "5e-7" in record.text
    return record


RECORDS = [_screen_record("A"), _screen_record("B")]


@pytest.fixture(name="repository")
def repository_fixture() -> SimpleNamespace:
    """One entry with two screen records, their list file stored."""
    digests = [digest(r, n=n, attachment=ATT_ID) for n, r in enumerate(RECORDS, 1)]
    entries = {ENTRY_ID: attachment_entry([], metadata={"screen_records": digests})}
    files = {ATT_ID: {"filename": "screen-records.json", "data": write_record_list(RECORDS)}}
    return SimpleNamespace(
        entries=entries,
        files=files,
        get_entry=AsyncMock(side_effect=entries.get),
        get_attachment_original=AsyncMock(side_effect=files.get),
    )


@pytest.fixture(name="client")
def client_fixture(repository: SimpleNamespace) -> TestClient:
    return TestClient(routes_app(SimpleNamespace(repository=repository)))


def _url(n: object, entry_id: str = ENTRY_ID) -> str:
    return f"/api/entries/{entry_id}/screen-records/{n}"


@pytest.mark.parametrize("n", [1, 2])
def test_returns_the_numbered_record_as_the_viewer_wrote_it(client: TestClient, n: int) -> None:
    resp = client.get(_url(n))

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/json"
    assert resp.text == RECORDS[n - 1].text


@pytest.mark.parametrize("n", [-1, 0, 3])
def test_a_number_the_entry_lacks_is_404(
    client: TestClient, repository: SimpleNamespace, n: int
) -> None:
    assert client.get(_url(n)).status_code == 404
    repository.get_attachment_original.assert_not_awaited()


@pytest.mark.parametrize("metadata", [{}, None, {"screen_records": ["x"]}])
def test_an_entry_without_records_is_404(
    client: TestClient, repository: SimpleNamespace, metadata: Any
) -> None:
    repository.entries[ENTRY_ID]["metadata"] = metadata

    assert client.get(_url(1)).status_code == 404


def test_an_unknown_entry_is_404(client: TestClient, repository: SimpleNamespace) -> None:
    assert client.get(_url(1, "missing")).status_code == 404
    repository.get_attachment_original.assert_not_awaited()


def test_a_record_without_a_stored_copy_is_404(
    client: TestClient, repository: SimpleNamespace
) -> None:
    repository.files.clear()

    assert client.get(_url(1)).status_code == 404


def test_a_stored_file_that_lacks_the_record_is_404(
    client: TestClient, repository: SimpleNamespace
) -> None:
    repository.files[ATT_ID]["data"] = write_record_list(RECORDS[:1])

    assert client.get(_url(1)).status_code == 200
    assert client.get(_url(2)).status_code == 404

    repository.files[ATT_ID]["data"] = b"not a list file"

    assert client.get(_url(1)).status_code == 404


def test_a_failing_store_is_500(client: TestClient, repository: SimpleNamespace) -> None:
    repository.get_attachment_original.side_effect = RuntimeError("database down")

    assert client.get(_url(1)).status_code == 500
