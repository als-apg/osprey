"""The ``archiver_management`` health category asks the appliance how its instances are doing.

The connector is the real one; the appliance is the patched opener, answering
``getInstanceMetrics`` with the string-valued rows a real appliance sends.
"""

from __future__ import annotations

import json
import urllib.error
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from osprey.health.core import archiver_management as module
from osprey.health.core.archiver_management import archiver_management
from osprey.health.models import Status

pytest.importorskip("osprey_connectors.archiver._epics_archiver_connector")
from osprey_connectors.archiver._epics_archiver_connector import (
    EPICSArchiverConnector,
)

pytestmark = pytest.mark.skipif(
    not hasattr(EPICSArchiverConnector, "instance_status"),
    reason="installed osprey-connectors predates EPICSArchiverConnector.instance_status",
)

MGMT = "https://archiver.example:17665/mgmt/bpl"
WORKING = {
    "instance": "appliance0",
    "status": "Working",
    "pvCount": "74,816",
    "connectedPVCount": "28,628",
}


def _config(**settings: Any) -> dict[str, Any]:
    return {
        "archiver": {
            "type": "epics_archiver",
            "settings": {"url": "https://archiver.example", **settings},
        }
    }


@pytest.fixture
def appliance():
    """Answer every request with ``answer["reply"]``; record the URLs asked."""
    urls: list[str] = []
    answer: dict[str, Any] = {}

    def opened(req: Any, timeout: Any = None) -> Any:  # noqa: ARG001 - stands in for the opener
        urls.append(req.full_url)
        reply = answer["reply"]
        if isinstance(reply, Exception):
            raise reply
        response = MagicMock()
        response.read.return_value = json.dumps(reply).encode()
        response.__enter__ = lambda s: s
        response.__exit__ = MagicMock(return_value=False)
        return response

    with patch("urllib.request.OpenerDirector.open", side_effect=opened):
        yield urls, answer


@pytest.mark.parametrize(
    "config",
    [
        None,
        {},
        {"archiver": {"type": "mock_archiver"}},
        _config(),
        {"archiver": {"type": "mongodb_archiver", "settings": {"management_url": MGMT}}},
        {"archiver": {"type": "epics_archiver", "settings": "not a block"}},
    ],
)
async def test_no_rows_unless_an_appliance_names_its_management_interface(config, appliance):
    urls, _ = appliance

    assert await archiver_management(config)() == []
    assert urls == []


async def test_a_working_appliance_is_ok(appliance):
    urls, answer = appliance
    answer["reply"] = [WORKING]

    (row,) = await archiver_management(_config(management_url=MGMT))()

    assert (row.name, row.category, row.status) == (
        "archiver_management",
        "archiver_management",
        Status.OK,
    )
    assert row.value == "appliance0 Working, connected to 28628 of 74816 channels"
    assert row.message == f"management interface: {row.value}"
    assert row.probed is True
    assert urls == [f"{MGMT}/getInstanceMetrics"]


async def test_disconnected_channels_are_reported_and_not_graded(appliance):
    _, answer = appliance
    answer["reply"] = [{**WORKING, "connectedPVCount": "0"}]

    (row,) = await archiver_management(_config(management_url=MGMT))()

    assert row.status is Status.OK
    assert "connected to 0 of 74816 channels" in row.message


async def test_an_instance_that_is_not_working_warns(appliance):
    _, answer = appliance
    answer["reply"] = [WORKING, {"instance": "appliance1", "status": "Starting"}]

    (row,) = await archiver_management(_config(management_url=MGMT))()

    assert row.status is Status.WARNING
    assert "appliance1 Starting" in row.message
    assert "management_url" in row.details


async def test_an_unreachable_interface_warns_with_the_reason(appliance):
    _, answer = appliance
    answer["reply"] = urllib.error.URLError("connection refused")

    (row,) = await archiver_management(_config(management_url=MGMT))()

    assert row.status is Status.WARNING
    assert MGMT in row.message and "connection refused" in row.message
    assert row.probed is True


async def test_an_unexpected_reply_warns(appliance):
    _, answer = appliance
    answer["reply"] = {"error": "no such route"}

    (row,) = await archiver_management(_config(management_url=MGMT))()

    assert row.status is Status.WARNING
    assert "getInstanceMetrics" in row.message


async def test_a_slow_interface_warns_at_the_deadline(monkeypatch):
    import time

    monkeypatch.setattr(module, "TIMEOUT_S", 0.05)

    def slow(req: Any, timeout: Any = None) -> Any:  # noqa: ARG001 - stands in for the opener
        time.sleep(0.5)
        raise AssertionError("the answer is not waited for")

    with patch("urllib.request.OpenerDirector.open", side_effect=slow):
        (row,) = await archiver_management(_config(management_url=MGMT))()

    assert row.status is Status.WARNING
    assert "did not answer within 0.05 s" in row.message


async def test_a_block_the_connector_refuses_warns(appliance):
    urls, _ = appliance

    (row,) = await archiver_management(_config(management_url="archiver.example:17665"))()

    assert row.status is Status.WARNING
    assert "archiver.settings.management_url" in row.message
    assert urls == []


async def test_an_older_connector_skips(monkeypatch, appliance):
    urls, _ = appliance
    monkeypatch.delattr(EPICSArchiverConnector, "instance_status")

    (row,) = await archiver_management(_config(management_url=MGMT))()

    assert row.status is Status.SKIP
    assert urls == []
