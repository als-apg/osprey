"""Browser tests: the Channels panel's Machine state view, over a machine of the test's own.

The page is the Channels panel behind a live web terminal, so it reaches the
application as it does in a deployment: at ``/panel/machine-state/``, through the
terminal's proxy, which also rewrites the page it relays. The application's part is a
stub that serves the application's own routes, over its own store and its own
comparison. What the test sets is the machine: the list, the values now and at a past
time, and what refuses to answer.

Coverage, each in Chromium:

  (a) without the application the panel has no such view, and a link to it opens Explore.
  (b) ten differences are shown open, by system, with what is at zero now, the
      count of every group, both sides with their time and source, and the details.
  (c) more than a hundred start with every system closed.
  (d) what the view says without a saved state, without an archiver, when the
      archiver does not answer, when nothing differs, and off the real machine.
  (e) save, mark, remove the mark and delete; a refusal in the words of whoever refused.
  (f) a link opens the comparison it names, and the address follows the page.
  (g) a channel links to its page only where a channel directory is configured.

Run:
    .venv/bin/pytest tests/interfaces/channel_finder/test_machine_state_browser.py -m browser -v
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("osprey_connectors.service_answers")
pytest.importorskip("playwright.sync_api")

import yaml
from fastapi import FastAPI, HTTPException, Request
from machine_state_app import APP_NAME, routes
from machine_state_app.compare import ListedChannel
from machine_state_app.gate import login_on_real_machine
from machine_state_app.link import comparison_link
from machine_state_app.past import PastReadError
from machine_state_app.record import RECORD_NAME
from machine_state_app.shapes import (
    AbsoluteLimit,
    Availability,
    Cell,
    Kind,
    ListEntry,
    SavedChannel,
    Summary,
)
from machine_state_app.store import STATE_DIRS_ENV, StateStore
from playwright.sync_api import expect

from osprey.interfaces._serving import run_app_server
from osprey.interfaces.web_terminal.app import _load_panel_config
from osprey_connectors.factory import ConnectorFactory
from osprey_connectors.workspace import reset_config_cache
from tests._facility_file import write_facility_document
from tests.interfaces._browser import record_toasts, wait_for_toast
from tests.interfaces._hub import hub_server
from tests.interfaces._panel_host import PanelHost, open_panel_host
from tests.interfaces._panel_launch import publish_panel_urls
from tests.interfaces.channel_finder.test_directory_info import LABELLED, LabelledDirectory
from tests.interfaces.conftest import write_graph_config

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator

pytestmark = [pytest.mark.browser, pytest.mark.slow]

#: The page's clock is the facility's, whatever zone the browser is in.
FACILITY_ZONE = "Europe/Berlin"
BROWSER_ZONE = "Asia/Tokyo"

THEN = datetime(2026, 6, 30, 8, 0, tzinfo=UTC)
#: :data:`THEN` as the facility's clock reads, in the form a date field takes.
THEN_WALL_CLOCK = "2026-06-30T10:00:00"
#: When every value now was sampled.
SAMPLED = datetime(2026, 7, 20, 9, 30, tzinfo=UTC)

VIEW = '#cf-views button[data-view="machine-state"]'
SYSTEM = ".alarms-list tr.ms-sys"
ROW = ".alarms-list tr[data-name]"
TILE = ".alarms-band .alarms-tile"
DETAILS = ".alarms-inspector"
SAID = ".alarms-state .osprey-state-message"
WHY = ".alarms-state .osprey-state-detail"
SAVED = ".ms-side .ms-st"
SUBMIT = 'dialog [type="submit"]'
REFUSED = 'dialog [role="alert"] .osprey-banner-text'

#: Each check of the page waits this long: a loaded host is slow, and a change the page
#: finds by asking again takes it several seconds.
PAGE_TIMEOUT_MS = 30_000


@pytest.fixture(autouse=True)
def _patient_checks() -> Iterator[None]:
    expect.set_options(timeout=PAGE_TIMEOUT_MS)
    yield
    expect.set_options(timeout=None)


# -- the machine -----------------------------------------------------------------


@dataclass
class Machine:
    """A facility's list, its values now and then, and what does not answer."""

    listed: list[ListedChannel] = field(default_factory=list)
    now: dict[str, Cell] = field(default_factory=dict)
    then: dict[str, Cell] = field(default_factory=dict)
    #: The past moments the page asked for.
    moments: list[datetime] = field(default_factory=list)
    #: Why the login is refused, and why the archiver gives no answer.
    refusal: str | None = None
    archive_error: str | None = None
    #: Whether past moments can be asked for at all, as the past reader states it.
    availability: Availability = Availability(available=True)

    def add(
        self,
        system: str,
        address: str,
        then: Cell | float,
        now: Cell | float,
        *,
        kind: Kind = "setting",
        label: str | None = None,
        limit: float | None = None,
        unit: str | None = None,
    ) -> None:
        entry = ListEntry(
            channel=address,
            system=system,
            kind=kind,
            limit=None if limit is None else AbsoluteLimit(absolute=limit),
        )
        self.listed.append(ListedChannel(entry=entry, name=label, unit=unit))
        self.then[address] = then if isinstance(then, Cell) else Cell(value=then, at=THEN)
        self.now[address] = now if isinstance(now, Cell) else Cell(value=now, at=SAMPLED)

    async def read(self, channels: Iterable[str], at: datetime | None = None) -> dict[str, Cell]:
        """Both of the application's readers: now, and with *at* the archiver."""
        if at is None:
            return {address: self.now[address] for address in channels}
        self.moments.append(at)
        if self.archive_error is not None:
            raise PastReadError(self.archive_error)
        return {address: self.then[address] for address in channels}

    def restore(self) -> None:
        """Make the values now those of then."""
        self.now.update(self.then)


ON, OFF = Cell(value=1, label="On", at=THEN), Cell(value=0, label="Off", at=SAMPLED)


def _ten_differences() -> Machine:
    """Ten settings and switches that differ, and one or more channels of most other groups."""
    machine = Machine()
    add = machine.add
    add("Magnets", "TEST:MAG:01:SP", 82.5, 85.0, limit=0.5, unit="A", label="Quadrupole <1>")
    add("Magnets", "TEST:MAG:02:SP", 80.0, 0, limit=0.5, unit="A")
    add("Magnets", "TEST:MAG:03:SP", 75.0, 0, limit=0.5, unit="A")
    add("Magnets", "TEST:MAG:01:ON", ON, OFF, kind="switch")
    add("Magnets", "TEST:MAG:01:RB", 82.4, 85.1, kind="reading", limit=0.5, unit="A")
    add("RF", "TEST:RF:GAP:SP", 1.2, 1.35, limit=0.05, unit="MV")
    add("RF", "TEST:RF:FREQ:SP", 499_640_000.0, 499_640_500.0, unit="Hz")
    add("RF", "TEST:RF:TUNER:ON", ON, OFF, kind="switch")
    add("RF", "TEST:RF:PHASE:SP", Cell(missing="not_archived"), 12.0)
    add("RF", "TEST:RF:TUNE:SP", Cell(missing="no_value_then"), 0.2)
    for number in (1, 2, 3):
        add("Vacuum", f"TEST:VAC:VALVE:{number}", ON, OFF, kind="switch")
    add("Vacuum", "TEST:VAC:PUMP:SP", 3.0, Cell(missing="no_answer"))
    add("Vacuum", "TEST:VAC:GAUGE:SP", 1.0, Cell(value=1.0, at=SAMPLED, severity=3))
    for number in range(4):
        add("Water", f"TEST:WAT:{number}:SP", 20.0, 20.1, limit=0.5)
    return machine


#: The tiles of :func:`_ten_differences`, in their order.
TEN_TILES = [
    ("different", "10"),
    ("readings_different", "1"),
    ("no_answer", "1"),
    ("not_archived", "1"),
    ("no_value_then", "1"),
    ("not_comparable", "1"),
    ("not_in_list", "0"),
    ("same", "4"),
]


# -- the deployment --------------------------------------------------------------


@dataclass(frozen=True)
class Served:
    """The web terminal in front of the page and the stub, and what the stub keeps."""

    url: str
    machine: Machine
    states: Path

    def save(self, name: str, *, reference: bool = False) -> Summary:
        """A state of the machine then, saved before the page is opened."""
        store = StateStore(self.states)
        cells = self.machine.then
        saved = store.save(
            name=name,
            comment="",
            at=THEN,
            source="archive",
            channels={
                each.entry.channel: SavedChannel(
                    entry=each.entry, unit=each.unit, cell=cells[each.entry.channel]
                )
                for each in self.machine.listed
            },
            person="ann",
            by_agent=False,
        )
        if reference:
            store.mark_reference(saved.id, person="ann", by_agent=False)
        return saved

    def kept(self) -> dict[str | None, bool]:
        """The saved states on disk by name, newest first: whether each is the reference."""
        return {each.name: each.reference for each in StateStore(self.states).summaries()}


Serve = Callable[..., Served]


@pytest.fixture
def serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Serve]:
    """Serve the panel and the stub behind a web terminal, all of one render."""
    with ExitStack() as running:

        def served(
            machine: Machine,
            *,
            application: bool = True,
            directory: bool = False,
            writes: str = "allowed",
        ) -> Served:
            """
            Args:
                machine: What the application reads.
                application: Whether the login shows the machine-state application.
                directory: Whether a channel directory is configured.
                writes: The login's write tier.
            """
            states = tmp_path / "states"
            states.mkdir()
            monkeypatch.setenv(STATE_DIRS_ENV, str(states))
            stub_url = running.enter_context(run_app_server(_stub(machine, monkeypatch)))

            config_file = write_graph_config(tmp_path)
            config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
            config["system"] = {"timezone": FACILITY_ZONE}
            config["control_system"] = {
                "type": "epics",
                "writes": writes,
                "connector": {"epics": {"gateways": {}, "timeout_s": 5.0}},
            }
            if directory:
                config["channel_directory"] = LABELLED
                monkeypatch.setitem(
                    ConnectorFactory._service_backends["directory"], "labelled", LabelledDirectory
                )
            if application:
                config["web"] = {
                    "panels": {
                        APP_NAME: {
                            "enabled": True,
                            "door_only": True,
                            "app": APP_NAME,
                            "url": stub_url,
                        }
                    }
                }
            config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
            write_facility_document(
                tmp_path,
                {
                    "identity": {"code": "test", "name": "Test"},
                    "machine_state": [
                        each.entry.model_dump(mode="json", exclude_none=True)
                        for each in machine.listed
                    ],
                },
            )
            monkeypatch.setenv("OSPREY_CONFIG", str(config_file))
            monkeypatch.setenv("CONFIG_FILE", str(config_file))
            monkeypatch.chdir(tmp_path)
            reset_config_cache()
            running.callback(reset_config_cache)

            panel_url = running.enter_context(run_app_server(_channels_panel(monkeypatch)))
            watched = tmp_path / "watched"
            watched.mkdir()
            _, custom_panels, _ = _load_panel_config()
            url, _hub = running.enter_context(
                hub_server(
                    watched,
                    enabled_panels=("channel-finder",),
                    custom_panels=custom_panels,
                    launch=publish_panel_urls({"channel_finder": panel_url}),
                    config_path=str(config_file),
                )
            )
            return Served(url, machine, states)

        yield served


def _stub(machine: Machine, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """The application's routes over *machine*, with its refusal in place of the gate's."""

    def login(_request: Request) -> str:
        if machine.refusal is not None:
            raise HTTPException(status_code=403, detail=machine.refusal)
        return "ann"

    monkeypatch.setattr(routes, "login_on_real_machine", login)
    app = FastAPI()
    app.dependency_overrides[login_on_real_machine] = login
    routes.add_routes(app, listed=machine.listed, live=machine, past=machine)  # type: ignore[arg-type]
    return app


def _channels_panel(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    from osprey.interfaces.channel_finder import app as app_module
    from tests.interfaces.channel_finder.graph_fixture import demo_context

    monkeypatch.setattr(app_module, "_make_graph_context", demo_context)
    return app_module.create_app(project_cwd=str(Path.cwd()))


# -- the page --------------------------------------------------------------------


@pytest.fixture
def open_view(chromium_browser: Browser) -> Iterator[Callable[..., PanelHost]]:
    """Open the panel at *link*, by default the view itself; no script on it may fail."""
    failures: list[str] = []

    def opened(served: Served, link: str = "/panel/channel-finder/#/machine-state") -> PanelHost:
        page = chromium_browser.new_page(
            viewport={"width": 1440, "height": 900}, timezone_id=BROWSER_ZONE, locale="en-GB"
        )
        page.on("pageerror", lambda error: failures.append(str(error)))
        record_toasts(page)
        host = open_panel_host(page, served.url + link)
        host.wait_for_selector("#cf-views button[data-view]")
        return host

    yield opened
    assert failures == []


def _hash(host: PanelHost) -> str:
    return host.evaluate("location.hash")


def _side(host: PanelHost, key: str) -> Locator:
    return host.locator(f'.ms-compare [data-action="pick-{key}"]')


def _saved(host: PanelHost, name: str) -> Locator:
    return host.locator(SAVED).filter(has=host.locator(".ms-st-name", has_text=name))


def _actions(host: PanelHost, name: str) -> None:
    """Open the menu of a saved state, whose button shows when the state is pointed at."""
    state = _saved(host, name)
    state.hover()
    state.locator(".ms-st-more").click()


def _act(host: PanelHost, name: str, action: str) -> Locator:
    """The dialog of *action* on the saved state *name*."""
    _actions(host, name)
    host.locator(f'#ms-menu [data-act="{action}"]').click()
    dialog = host.locator(f'dialog[data-dialog="{action}"]')
    expect(dialog).to_be_visible()
    return dialog


def _tiles(host: PanelHost) -> list[tuple[str, str]]:
    found = host.eval_on_selector_all(
        TILE,
        "tiles => tiles.map(t => [t.dataset.group, t.querySelector('.alarms-tile-n').textContent])",
    )
    return [(group, count) for group, count in found]


def _rows(host: PanelHost) -> list[str]:
    return host.eval_on_selector_all(ROW, "rows => rows.map(row => row.dataset.name)")


# -- the view and its rows -------------------------------------------------------


def test_without_the_application_there_is_no_view(serve: Serve, open_view) -> None:
    served = serve(_ten_differences(), application=False)
    host = open_view(served)
    expect(host.locator('#cf-views button[aria-pressed="true"]')).to_have_text("Explore")
    expect(host.locator(VIEW)).to_have_count(0)
    expect(host.locator(".ms")).to_have_count(0)


def test_ten_differences_are_shown_open_by_system(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    host = open_view(served)

    expect(host.locator(VIEW)).to_have_text("Machine state")
    expect(host.locator(SYSTEM)).to_have_text(
        ["Magnets4 differ · 2 are at zero now", "RF3 differ", "Vacuum3 differ"]
    )
    assert _rows(host) == [
        "TEST:MAG:01:ON",
        "TEST:MAG:02:SP",
        "TEST:MAG:03:SP",
        "TEST:MAG:01:SP",
        "TEST:RF:TUNER:ON",
        "TEST:RF:GAP:SP",
        "TEST:RF:FREQ:SP",
        "TEST:VAC:VALVE:1",
        "TEST:VAC:VALVE:2",
        "TEST:VAC:VALVE:3",
    ]
    expect(host.locator("#cf-result-count")).to_have_text("10 of 19 differ")
    assert _tiles(host) == TEN_TILES

    # The reference is compared with now, each with its time and its source.
    expect(_side(host, "a")).to_contain_text("Good beam")
    expect(_side(host, "a")).to_contain_text("archiver")
    expect(_side(host, "a")).to_contain_text("30/06/2026, 10:00:00")
    expect(_side(host, "b")).to_contain_text("Now")
    expect(_side(host, "b")).to_contain_text("live")

    # The label where the facility gives one, as it is written; else the address alone.
    cells = host.locator(f'{ROW[:-1]}="TEST:MAG:01:SP"] td')
    expect(cells).to_have_text(
        ["TEST:MAG:01:SPQuadrupole <1>", "82.5 A", "85 A", "+2.5", "> 0.5 A"]
    )
    unlabelled = host.locator(f'{ROW[:-1]}="TEST:MAG:02:SP"] td')
    expect(unlabelled.first).to_have_text("TEST:MAG:02:SP")
    # A change of 500 Hz at 500 MHz can be read off the two values.
    expect(host.locator(f'{ROW[:-1]}="TEST:RF:FREQ:SP"] td')).to_have_text(
        ["TEST:RF:FREQ:SP", "499640000 Hz", "499640500 Hz", "+500", "any change"]
    )

    cells.first.click()
    details = host.locator(DETAILS)
    expect(details.locator("h2")).to_have_text("TEST:MAG:01:SP")
    expect(details).to_contain_text("Quadrupole <1> · Magnets · setting")
    expect(details).to_contain_text("20/07/2026, 11:30:00")  # when the value now was sampled


def test_a_tile_shows_the_rows_of_its_group(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    host = open_view(served)

    for group, address, said in [
        ("readings_different", "TEST:MAG:01:RB", "reading"),
        ("no_answer", "TEST:VAC:PUMP:SP", "The channel did not answer when it was read."),
        ("not_archived", "TEST:RF:PHASE:SP", "The archiver does not hold this channel."),
        ("no_value_then", "TEST:RF:TUNE:SP", "gave no value for that time"),
        ("not_comparable", "TEST:VAC:GAUGE:SP", "calls the value of “Now” invalid"),
    ]:
        host.locator(f'{TILE}[data-group="{group}"]').click()
        expect(host.locator(ROW)).to_have_count(1)
        assert _rows(host) == [address]
        expect(host.locator(DETAILS)).to_contain_text(said)
        assert _hash(host).endswith(f"&show={group}")

    host.locator(f'{TILE}[data-group="not_in_list"]').click()
    expect(host.locator(".alarms-list .osprey-state-message")).to_have_text("No channels here")


def test_an_unclear_archive_has_a_tile_only_when_there_is_one(serve: Serve, open_view) -> None:
    machine = _ten_differences()
    machine.add("Water", "TEST:WAT:9:SP", Cell(missing="archive_unclear"), 20.0)
    served = serve(machine)
    served.save("Good beam", reference=True)
    host = open_view(served)
    expect(host.locator(ROW)).to_have_count(10)
    assert _tiles(host) == [*TEN_TILES[:5], ("archive_unclear", "1"), *TEN_TILES[5:]]


def test_more_than_a_hundred_start_with_closed_systems(serve: Serve, open_view) -> None:
    machine = Machine()
    systems = ["Magnets", "RF", "Vacuum", "Water"]
    for number in range(120):
        now = 0 if number < 20 else 11.0 + number
        machine.add(systems[number // 30], f"TEST:SETTING:{number:03d}", 10.0 + number, now)
    served = serve(machine)
    served.save("Good beam", reference=True)
    host = open_view(served)

    expect(host.locator(SYSTEM)).to_have_text(
        [
            "Magnets30 differ · 20 are at zero now",
            "RF30 differ",
            "Vacuum30 differ",
            "Water30 differ",
        ]
    )
    expect(host.locator("#cf-result-count")).to_have_text("120 of 120 differ")
    expect(host.locator(ROW)).to_have_count(0)

    fold = host.locator('.ms-fold[data-fold="RF"]')
    fold.click()
    expect(host.locator(ROW)).to_have_count(30)
    assert set(_rows(host)) == {f"TEST:SETTING:{number:03d}" for number in range(30, 60)}
    expect(fold).to_have_attribute("aria-expanded", "true")
    fold.click()
    expect(host.locator(ROW)).to_have_count(0)

    # What the filter leaves is few enough to be shown at once.
    host.locator("#cf-search").fill("setting:09")
    expect(host.locator(ROW)).to_have_count(10)
    expect(host.locator(SYSTEM)).to_have_text(["Water10 differ"])


# -- what the view says in place of rows -----------------------------------------


def test_without_a_saved_state_the_view_says_what_can_be_done(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    host = open_view(served)
    expect(host.locator(SAID)).to_have_text("No saved state to compare with")
    expect(host.locator(WHY)).to_have_text(
        "Save the state now, or compare with a past time from the archiver."
    )
    expect(host.locator(".ms-none")).to_have_text("No saved states")
    expect(host.locator(TILE)).to_have_count(0)

    # A state saved elsewhere, by the agent or another login, appears and is compared.
    served.save("Good beam")
    expect(host.locator(ROW)).to_have_count(10)
    expect(_side(host, "a")).to_contain_text("Good beam")


def test_a_past_time_is_read_in_the_facilitys_clock(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    host = open_view(served)
    expect(host.locator(SAID)).to_be_visible()
    _side(host, "a").click()
    host.locator('.ms-at input[type="datetime-local"]').fill(THEN_WALL_CLOCK)
    expect(host.locator(".ms-zone")).to_have_text("CEST")
    host.locator(".ms-at button").click()

    expect(host.locator(ROW)).to_have_count(10)
    assert served.machine.moments == [THEN]
    expect(_side(host, "a")).to_contain_text("Archiver")
    expect(_side(host, "a")).to_contain_text("30/06/2026, 10:00:00")


def test_an_archiver_that_does_not_answer_is_named(serve: Serve, open_view) -> None:
    machine = _ten_differences()
    machine.archive_error = "The archive could not be read: no answer within 30 s"
    served = serve(machine)
    host = open_view(served, comparison_link(f"at:{THEN.isoformat()}", "now"))
    expect(host.locator(SAID)).to_have_text("The comparison cannot be read")
    expect(host.locator(WHY)).to_have_text(machine.archive_error)

    machine.archive_error = None
    host.locator(".alarms-state button").click()
    expect(host.locator(ROW)).to_have_count(10)


def test_without_an_archiver_no_past_time_is_offered(serve: Serve, open_view) -> None:
    machine = _ten_differences()
    machine.availability = Availability(
        available=False, reason="Past moments are not available: there is no archiver."
    )
    served = serve(machine)
    host = open_view(served)
    expect(host.locator(WHY)).to_have_text("Save the state now.")
    expect(host.locator(".ms-past")).to_have_text(machine.availability.reason or "")
    _side(host, "a").click()
    expect(host.locator("#ms-menu .ms-at")).to_have_text(machine.availability.reason or "")
    expect(host.locator("#ms-menu input")).to_have_count(0)


def test_when_nothing_differs_the_view_says_how_much_was_compared(serve: Serve, open_view) -> None:
    machine = _ten_differences()
    machine.restore()
    served = serve(machine)
    served.save("Good beam", reference=True)
    host = open_view(served)
    expect(host.locator(".alarms-list .osprey-state-message")).to_have_text(
        "No setting or switch differs"
    )
    detail = host.locator(".alarms-list .osprey-state-detail")
    expect(detail).to_contain_text("16 of 18 settings and switches were compared.")
    expect(detail).to_contain_text(
        "2 of 19 channels could not be compared: 1 not archived, 1 no value then."
    )
    expect(host.locator("#cf-result-count")).to_have_text("0 of 19 differ")


def test_the_view_follows_the_login_to_and_from_the_real_machine(serve: Serve, open_view) -> None:
    machine = _ten_differences()
    machine.refusal = "Machine states exist for the real machine only; this login is on another."
    served = serve(machine)
    served.save("Good beam", reference=True)
    host = open_view(served)
    expect(host.locator(SAID)).to_have_text("Machine states are not available")
    expect(host.locator(WHY)).to_have_text(machine.refusal)
    expect(host.locator('[data-action="save"]')).to_be_disabled()
    expect(host.locator(SAVED)).to_have_count(0)

    refusal, machine.refusal = machine.refusal, None
    expect(host.locator(ROW)).to_have_count(10)
    expect(host.locator('[data-action="save"]')).to_be_enabled()

    machine.refusal = refusal
    expect(host.locator(SAID)).to_have_text("Machine states are not available")
    expect(host.locator(".alarms-body")).to_be_hidden()
    expect(host.locator(SAVED)).to_have_count(0)


# -- save, mark and delete -------------------------------------------------------


def test_a_state_is_saved_and_a_name_in_use_refused(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    host = open_view(served)
    expect(host.locator(ROW)).to_have_count(10)

    host.locator('[data-action="save"]').click()
    dialog = host.locator('dialog[data-dialog="save"]')
    expect(dialog).to_contain_text("Reads the 19 channels of the list now")
    dialog.locator('[name="name"]').fill("Good beam")
    host.locator(SUBMIT).click()
    expect(host.locator(REFUSED)).to_have_text("A saved state is already named 'Good beam'")
    assert served.kept() == {"Good beam": True}

    dialog.locator('[name="name"]').fill("Evening")
    dialog.locator('[name="comment"]').fill("Before the access")
    dialog.locator('[name="reference"]').check()
    host.locator(SUBMIT).click()
    expect(dialog).to_have_count(0)
    # The pump does not answer, and the person is told.
    wait_for_toast(host, "“Evening” is saved. 1 channel gave no value.", kind="warning")
    expect(host.locator(f"{SAVED} .ms-st-name")).to_have_text(["Eveningreference", "Good beam"])
    assert served.kept() == {"Evening": True, "Good beam": False}
    [saved] = [each for each in StateStore(served.states).summaries() if each.name == "Evening"]
    assert (saved.comment, saved.source, saved.by_agent) == ("Before the access", "live", False)

    # The rows are still those of the state that was the reference, and the page says so.
    expect(host.locator(".ms-moved")).to_have_text(
        "The reference is now “Evening”. The rows are compared with “Good beam”."
    )
    host.locator('[data-action="read"]').click()
    expect(host.locator(".ms-moved")).to_have_count(0)
    expect(_side(host, "a")).to_contain_text("Evening")
    expect(host.locator("#cf-result-count")).to_have_text("0 of 19 differ")


def test_a_past_moment_on_the_page_can_be_saved(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    host = open_view(served, comparison_link(f"at:{THEN.isoformat()}", "now"))
    expect(host.locator(ROW)).to_have_count(10)
    host.locator('[data-action="save"]').click()
    dialog = host.locator('dialog[data-dialog="save"]')
    dialog.get_by_label("from the archiver").check()
    dialog.locator('[name="name"]').fill("Last user run")
    host.locator(SUBMIT).click()
    expect(_saved(host, "Last user run")).to_have_count(1)
    [saved] = StateStore(served.states).summaries()
    assert (saved.at, saved.source, saved.missing_count) == (THEN, "archive", 2)


def test_the_reference_is_marked_and_unmarked(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    served.save("Evening")
    host = open_view(served)
    expect(host.locator(f"{SAVED} .ms-tag")).to_have_count(1)

    dialog = _act(host, "Evening", "mark")
    expect(dialog).to_contain_text("“Evening” becomes the reference for every login.")
    expect(dialog).to_contain_text("“Good beam” is the reference now.")
    dialog.locator("[data-dialog-cancel]").click()
    expect(dialog).to_have_count(0)
    assert served.kept() == {"Evening": False, "Good beam": True}

    _act(host, "Evening", "mark")
    host.locator(SUBMIT).click()
    wait_for_toast(host, "“Evening” is the reference now.", kind="success")
    expect(_saved(host, "Evening").locator(".ms-tag")).to_have_text("reference")
    assert served.kept() == {"Evening": True, "Good beam": False}

    dialog = _act(host, "Evening", "unmark")
    expect(dialog).to_contain_text("“Evening” stays saved.")
    host.locator(SUBMIT).click()
    expect(host.locator(f"{SAVED} .ms-tag")).to_have_count(0)
    assert served.kept() == {"Evening": False, "Good beam": False}


def test_a_mark_that_moved_meanwhile_is_not_taken(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    other = served.save("Evening")
    host = open_view(served)
    _act(host, "Good beam", "unmark")
    StateStore(served.states).mark_reference(other.id, person="bob", by_agent=False)
    host.locator(SUBMIT).click()
    expect(host.locator(REFUSED)).to_have_text(
        "This state is not the reference; 'Evening' is marked now"
    )
    assert served.kept() == {"Evening": True, "Good beam": False}


def test_a_state_is_deleted_after_a_confirmation_that_names_it(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    served.save("Evening")
    host = open_view(served)

    _actions(host, "Good beam")
    entry = host.locator('#ms-menu [data-act="delete"]')
    expect(entry).to_have_attribute("aria-disabled", "true")
    expect(entry).to_contain_text("This state is the reference. Mark another one, or none, first.")
    entry.click(force=True)
    expect(host.locator("dialog")).to_have_count(0)
    host.keyboard.press("Escape")
    expect(host.locator("#ms-menu")).to_be_hidden()

    dialog = _act(host, "Evening", "delete")
    expect(dialog).to_contain_text("“Evening” of 30/06/2026, 10:00:00 is deleted for every login.")
    host.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    assert served.kept() == {"Evening": False, "Good beam": True}

    _act(host, "Evening", "delete")
    host.locator(SUBMIT).click()
    wait_for_toast(host, "“Evening” is deleted.", kind="success")
    expect(host.locator(f"{SAVED} .ms-st-name")).to_have_text(["Good beamreference"])
    assert served.kept() == {"Good beam": True}


def test_the_terminals_refusal_is_shown_as_it_is_written(serve: Serve, open_view) -> None:
    """A login that may not write is refused by the terminal, in plain text."""
    served = serve(_ten_differences(), writes="never")
    served.save("Good beam", reference=True)
    record = (served.states / RECORD_NAME).read_bytes()
    host = open_view(served)
    expect(host.locator(ROW)).to_have_count(10)
    host.locator('[data-action="save"]').click()
    host.locator('dialog [name="name"]').fill("Evening")
    host.locator(SUBMIT).click()
    expect(host.locator(REFUSED)).to_have_text(
        "POST refused: this login does not arm application 'machine-state' for writes"
    )
    # What was typed is still there, and nothing was saved.
    expect(host.locator('dialog [name="name"]')).to_have_value("Evening")
    assert (served.states / RECORD_NAME).read_bytes() == record


# -- links -----------------------------------------------------------------------


def test_a_link_opens_the_comparison_it_names(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    earlier = served.save("Earlier")
    link = comparison_link(
        f"state:{earlier.id}", "now", systems=["Vacuum", "RF"], show="not_comparable"
    )
    host = open_view(served, link)
    expect(host.locator(ROW)).to_have_count(1)
    assert _rows(host) == ["TEST:VAC:GAUGE:SP"]
    expect(_side(host, "a")).to_contain_text("Earlier")
    expect(host.locator(f'{TILE}[aria-pressed="true"]')).to_have_attribute(
        "data-group", "not_comparable"
    )
    expect(host.locator(".ms-systems")).to_contain_text("Only Vacuum, RF")
    expect(host.locator("#cf-result-count")).to_have_text("6 of 10 differ")
    assert _hash(host) == link.partition("/panel/channel-finder/")[2]


def test_the_address_of_the_page_opens_the_same_comparison(serve: Serve, open_view) -> None:
    served = serve(_ten_differences())
    served.save("Good beam", reference=True)
    served.save("Evening")
    host = open_view(served)
    expect(host.locator(ROW)).to_have_count(10)
    _saved(host, "Evening").locator(".ms-st-main").click()
    expect(_side(host, "a")).to_contain_text("Evening")
    host.locator('[data-action="swap"]').click()
    expect(_side(host, "a")).to_contain_text("Now")
    host.locator(f'{TILE}[data-group="same"]').click()
    expect(host.locator(ROW)).to_have_count(4)

    shown = _hash(host), _rows(host), _tiles(host)
    again = open_view(served, f"/panel/channel-finder/{_hash(host)}")
    expect(again.locator(ROW)).to_have_count(4)
    expect(_side(again, "a")).to_contain_text("Now")
    expect(_side(again, "b")).to_contain_text("Evening")
    assert (_hash(again), _rows(again), _tiles(again)) == shown


@pytest.mark.parametrize("directory", [False, True])
def test_a_channel_links_to_its_page_only_with_a_directory(
    serve: Serve, open_view, directory: bool
) -> None:
    served = serve(_ten_differences(), directory=directory)
    served.save("Good beam", reference=True)
    host = open_view(served)
    expect(host.locator(ROW)).to_have_count(10)
    expect(host.locator(DETAILS)).to_contain_text("TEST:MAG:01:ON")
    links = host.eval_on_selector_all(
        ".alarms-body a[href]", "links => links.map(link => link.getAttribute('href'))"
    )
    if directory:
        assert len(links) == 11  # each row's, and the details'
        assert links[0] == links[-1] == "#/channel/TEST%3AMAG%3A01%3AON"
    else:
        assert links == []
