"""The Machine state view of the Channels panel, as the ``machine_state`` recipe serves it.

The page and its files are the panel's own, and the comparison is the application's own.
The values are this module's: the example facility's channels before and after a shutdown.
The backend itself reads a real machine, which the example facility does not have.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from playwright.sync_api import Page

REPO_ROOT = Path(__file__).parent.parent.parent
APP_DIR = REPO_ROOT / "src/osprey/profiles/presets/apps/machine-state"
CHANNELS = REPO_ROOT / "src/osprey/templates/facilities/example/records/channels.yaml"
INTERFACES = REPO_ROOT / "src/osprey/interfaces"
PANEL = "/panel/channel-finder"

THEN = datetime(2026, 6, 28, 18, 0, tzinfo=UTC)
NOW = datetime(2026, 7, 20, 9, 30, tzinfo=UTC)

#: The list: system, addresses, how many of them, kind, limit, and the value before.
FAMILIES: list[tuple[str, str, int, str, dict[str, float] | None, Any]] = [
    ("Injector", "GTL:GUN:EGUN:{:02d}:PHASE:SP", 1, "setting", {"absolute": 0.1}, 0.0),
    ("Injector", "GTL:RF:SHB:{:02d}:PHASE:SP", 2, "setting", {"absolute": 0.1}, 45.0),
    ("Injector", "LN:RF:MASTER:{:02d}:PHASE:SP", 1, "setting", {"absolute": 0.1}, 12.0),
    ("Injection", "BR:MAG:KICKER:{:02d}:VOLTAGE:SP", 1, "setting", {"absolute": 0.05}, 25.0),
    ("Injection", "SR:MAG:SEPTUM:{:02d}:CURRENT:SP", 2, "setting", {"absolute": 1.0}, 3000.0),
    (
        "Storage ring RF",
        "SR:RF:CAVITY:{:02d}:FREQUENCY:SP",
        2,
        "setting",
        {"absolute": 1.0e-5},
        499.654,
    ),
    ("Storage ring RF", "SR:RF:CAVITY:{:02d}:VOLTAGE:SP", 2, "setting", {"absolute": 0.02}, 2.5),
    (
        "Storage ring magnets",
        "SR:MAG:QF:{:02d}:CURRENT:SP",
        24,
        "setting",
        {"relative": 0.001},
        82.4,
    ),
    (
        "Storage ring magnets",
        "SR:MAG:QD:{:02d}:CURRENT:SP",
        24,
        "setting",
        {"relative": 0.001},
        61.7,
    ),
    (
        "Storage ring magnets",
        "SR:MAG:HCM:{:02d}:CURRENT:SP",
        72,
        "setting",
        {"absolute": 0.02},
        1.25,
    ),
    (
        "Storage ring magnets",
        "SR:MAG:VCM:{:02d}:CURRENT:SP",
        72,
        "setting",
        {"absolute": 0.02},
        -0.8,
    ),
    ("Insertion devices", "SR:ID:{:02d}:FF:ENABLE", 14, "switch", None, "On"),
    ("Vacuum", "SR:VAC:VALVE:{:02d}:OPEN:SP", 24, "switch", None, "Open"),
    ("Beam", "SR:DIAG:DCCT:{:02d}:CURRENT:RB", 1, "reading", {"absolute": 1.0}, 500.1),
]

#: What came back with another value.
CHANGED: dict[str, Any] = {
    "LN:RF:MASTER:01:PHASE:SP": 8.5,
    "BR:MAG:KICKER:01:VOLTAGE:SP": 24.2,
    "SR:RF:CAVITY:01:FREQUENCY:SP": 499.6545,
    "SR:RF:CAVITY:02:VOLTAGE:SP": 0.0,
    "SR:MAG:QF:05:CURRENT:SP": 80.9,
    "SR:MAG:HCM:12:CURRENT:SP": 0.0,
    "SR:ID:04:FF:ENABLE": "Off",
    "SR:DIAG:DCCT:01:CURRENT:RB": 0.1,
}
#: The row whose details are shown.
SELECTED = "BR:MAG:KICKER:01:VOLTAGE:SP"
#: What gives no value on a side, and why.
MISSING_THEN = {"SR:VAC:VALVE:09:OPEN:SP": "not_archived"}
MISSING_NOW = {"SR:MAG:VCM:31:CURRENT:SP": "no_answer", "SR:MAG:VCM:32:CURRENT:SP": "no_answer"}


def select_row(page: Page) -> None:
    """Select one row that differs, so that its details are shown."""
    page.locator(f'.alarms-list tr[data-name="{SELECTED}"]').click()


def create_app() -> object:
    """Build an app that serves the panel's page and answers what the view asks for."""
    import yaml
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles

    # The application is deployment source, not an importable OSPREY module.
    sys.path.insert(0, str(APP_DIR))
    from machine_state_app.compare import ListedChannel, Moment, compare
    from machine_state_app.shapes import Cell, ComparedSide, ListEntry, SavedChannel, SavedState

    with CHANNELS.open(encoding="utf-8") as source:
        units = {
            record["id"]: record.get("unit")
            for record in yaml.load(source, Loader=yaml.CSafeLoader)  # the repository's own file
        }

    def cell(value: Any, at: datetime) -> Cell:
        if isinstance(value, str):
            return Cell(value=int(value in ("On", "Open")), label=value, at=at, severity=0)
        return Cell(value=value, at=at, severity=0)

    listed: list[ListedChannel] = []
    then: dict[str, Cell] = {}
    now: dict[str, Cell] = {}
    for system, addresses, count, kind, limit, value in FAMILIES:
        for number in range(1, count + 1):
            address = addresses.format(number)
            entry = ListEntry.model_validate(
                {"channel": address, "system": system, "kind": kind, "limit": limit}
            )
            # A channel the example facility does not have is a KeyError here.
            listed.append(ListedChannel(entry=entry, name=None, unit=units[address]))
            then[address] = cell(value, THEN - timedelta(hours=3))
            now[address] = cell(CHANGED.get(address, value), NOW - timedelta(minutes=4))
    then |= {address: Cell(missing=reason) for address, reason in MISSING_THEN.items()}
    now |= {address: Cell(missing=reason) for address, reason in MISSING_NOW.items()}

    def saved(
        state_id: str, name: str, at: datetime, source: str, person: str, by_agent: bool
    ) -> SavedState:
        values = then if at <= THEN else now
        return SavedState.model_validate(
            {
                "id": state_id,
                "name": name,
                "comment": "",
                "at": at,
                "source": source,
                "saved_at": at,
                "saved_by": person,
                "by_agent": by_agent,
                "missing_count": sum(each.absent for each in values.values()),
                "channels": {
                    each.entry.channel: SavedChannel(
                        entry=each.entry, unit=each.unit, cell=values[each.entry.channel]
                    )
                    for each in listed
                },
            }
        )

    reference = saved("a", "Last good beam", THEN, "archive", "alice", False)
    kept = [
        saved("c", "After RF work", NOW - timedelta(hours=17), "live", "bob", True),
        saved("b", "Start of shutdown", THEN - timedelta(hours=-13), "live", "carol", False),
        reference,
    ]
    summaries = [
        state.summary(reference=state is reference).model_dump(mode="json") for state in kept
    ]
    comparison = compare(
        listed,
        Moment(
            ComparedSide(
                side="reference",
                name=reference.name,
                at=THEN,
                source="archive",
                saved_by="alice",
                marked_by="alice",
                marked_at=THEN,
            ),
            reference,
        ),
        Moment(ComparedSide(side="now", at=NOW, source="live"), now),
    ).model_dump(mode="json")

    app = FastAPI()

    @app.get(f"{PANEL}/")
    def page() -> HTMLResponse:
        html = (INTERFACES / "channel_finder/static/index.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("<html ", '<html data-facility-timezone="UTC" ', 1))

    @app.get("/panel/machine-state/api/status")
    def status() -> dict[str, Any]:
        return {
            "available": True,
            "reason": None,
            "channel_count": len(listed),
            "systems": list(dict.fromkeys(each.entry.system for each in listed)),
            "archive": {"available": True, "reason": None},
            "reference": summaries[-1],
        }

    @app.get("/panel/machine-state/api/states")
    def states() -> list[dict[str, Any]]:
        return summaries

    @app.get("/panel/machine-state/api/compare")
    def compared() -> dict[str, Any]:
        return comparison

    # The page asks its own API beside itself or at the root.
    @app.get("/api/info")
    @app.get(f"{PANEL}/api/info")
    def info() -> dict[str, Any]:
        return {
            "pipeline_type": "graph",
            "metadata": {},
            "available_pipelines": ["graph"],
            "db_path": None,
            "directory": None,
            "machine_state": True,
        }

    for path, directory in (
        ("/static/fonts", "shared_fonts"),
        ("/static", "channel_finder/static"),
        ("/design-system", "design_system/static"),
    ):
        app.mount(path, StaticFiles(directory=INTERFACES / directory))
    return app
