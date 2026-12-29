"""The backend behind the web gate, over a machine and an archive of the test's own."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from machine_state_app import server
from machine_state_app.compare import ListedChannel
from machine_state_app.record import RECORD_NAME
from machine_state_app.shapes import AbsoluteLimit, Availability, Cell, ListEntry

from osprey.apps.sdk import CALLER_HEADER
from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER
from osprey.interfaces.web_auth import WebCredentials
from osprey_connectors.control_context import RECORD_FILENAME, ControlContext, NoTarget

LOGIN = "alice"
SECRET = "login-secret-" + "s" * 32
#: Admitted like the login's own, with no name set for it.
UNNAMED_SECRET = "unnamed-secret-" + "u" * 32

REAL = {"gateways": {"read_only": {"address": "machine.example", "port": 5064}}}
STANDIN = {"gateways": {"read_only": {"address": "127.0.0.1", "port": 5074}}}
#: The real machine is the default target, with a stand-in beside it.
DEFAULT_REAL = {"type": "epics", "connector": {"epics": REAL, "standin": STANDIN}}
AGENT = {CALLER_HEADER: "agent"}

EIGHT = "2026-01-05T08:00:00+00:00"
LISTED = (
    ListedChannel(
        entry=ListEntry(channel="TEST:FIELD", system="Magnets", limit=AbsoluteLimit(absolute=0.5)),
        name="Field",
        unit="A",
    ),
    ListedChannel(entry=ListEntry(channel="TEST:VALVE", system="Water"), name=None, unit=None),
    ListedChannel(entry=ListEntry(channel="TEST:LOOSE"), name=None, unit=None),
)
NOW = {"TEST:FIELD": 3.0, "TEST:VALVE": 1, "TEST:LOOSE": "on"}
THEN = {"TEST:FIELD": 2.0, "TEST:VALVE": 1, "TEST:LOOSE": "off"}

#: Writes the deployment's config with the given ``control_system`` section.
Configure = Callable[[Any], None]


def credentials() -> WebCredentials:
    """What the web gate admits: the login, and somebody it has no name for."""
    return WebCredentials(
        operator_secret="own-secret-" + "o" * 32,
        panel_token="panel-token-" + "p" * 32,
        roster_secrets=(SECRET, UNNAMED_SECRET),
        roster_owners=(LOGIN,),
    )


def record(tree: Path, target: str | None, login: str = LOGIN) -> Path:
    """*login*'s record, as its terminal writes it."""
    none = NoTarget(targets=("standin",)) if target is None else None
    context = ControlContext(target=target, generation=3, no_target=none)
    path = tree / login / RECORD_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(context.to_payload()), encoding="utf-8")
    return path


class Reader:
    """A reader that answers from ``values`` and keeps what it was asked.

    As the real ones do, it fails when no channel it was asked for answered.
    """

    def __init__(self, values: dict[str, Any], failure: type[Exception]) -> None:
        self.cells = {address: Cell(value=value, severity=0) for address, value in values.items()}
        self.failure = failure
        self.error: str | None = None
        self.availability = Availability(available=True)
        self.asked: list[list[str]] = []
        self.moments: list[datetime] = []
        self.closed = False
        #: Set by a test: the read ends only when this many run at once.
        self.together: asyncio.Barrier | None = None
        #: Set by a test: how long a read takes, in seconds.
        self.takes = 0.0
        self.ended: datetime | None = None

    async def read(self, channels: Iterable[str], at: datetime | None = None) -> dict[str, Cell]:
        addresses = list(channels)
        self.asked.append(addresses)
        if at is not None:
            self.moments.append(at)
        if self.together is not None:
            async with asyncio.timeout(5):
                await self.together.wait()
        if self.error is not None:
            raise self.failure(self.error)
        cells = {address: self.cells[address] for address in addresses}
        if all(cell.missing in ("no_answer", "archive_unclear") for cell in cells.values()):
            raise self.failure(f"None of the {len(cells)} channels answered")
        await asyncio.sleep(self.takes)
        self.ended = datetime.now(UTC)
        return cells

    async def close(self) -> None:
        self.closed = True


def serve(listed: tuple[ListedChannel, ...] = LISTED, **headers: str) -> TestClient:
    app = server.create_app(listed)
    app.state.web_credentials = credentials()
    asks = {OPERATOR_SECRET_HEADER: SECRET, CALLER_HEADER: "panel", **headers}
    return TestClient(app, headers=asks)


def files(states: Path) -> list[str]:
    return sorted(path.name for path in states.iterdir() if path.name != RECORD_NAME)


def lines(states: Path) -> list[dict[str, Any]]:
    path = states / RECORD_NAME
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
