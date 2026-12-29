"""Browser tests: the Channels panel beside a channel directory, end to end.

One real build of the demo preset with the simulator's section only: the
``channel_directory`` block names no ``type`` and replays the packaged alarm feed, so
on the ``va`` target the directory is the build's simulator view (its channels,
status and IOC health PVs) and the roster is the facility file, which lists the
channels and none of the simulator's own PVs. The simulator is served in
process, inside the value child the panel supervises: every current value on
these pages is a real read through that child.

Coverage, each in Chromium:

  (a) the view switch reads Curated · <directory label> · Alarms · Archive (no Feedback
      under the graph paradigm); All PVs
      holds the toolbar search and result count and draws its filters in the
      shared sidebar, and no ``nav`` header contribution is sent.
  (b) a word search lists curated (◆) and control-system-only (◇) rows, the
      IOC health PVs among the ◇ ones, with current values read.
  (c) a filter narrows the rows, and the result count follows it; the address
      bar carries it, so Back from a PV page restores it.
  (d) a PV page shows its cards in order, the live alarm state (severity,
      latched, acknowledged) and the current value; no alarm history, and put
      history is one dashed line, since the section configures neither; the
      logbook is not available on this target. The latched channel carries the
      MAJOR banner with its guidance and its displays as text.
  (e) ``#/channel/<name>`` and ``#/server/<name>`` open their pages; the IOC page says
      alive once its heartbeat advances, and links to the IOC's PVs.
  (f) without the section the switch is Explore alone and ``#/channel/<name>``
      shows Explore.
  (g) at the panel width a 1600 px window leaves beside the agent pane, every
      column is reachable by scrolling the table area alone.
  (h) the Alarm facet's MAJOR narrows the rows to the latched channel, and the
      result count follows it.

Run:
    .venv/bin/pytest tests/interfaces/channel_finder/test_all_channels_browser.py -m browser -v
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import pytest

pytest.importorskip("osprey_connectors.service_answers")

import yaml
from click.testing import CliRunner

from osprey.interfaces._serving import run_app_server
from osprey.interfaces.channel_finder.directory_values_ipc import OUTCOME_FOUND
from osprey.runtime.session_env import FORBIDDEN_ENV
from osprey.services.channel_directory import _connectors
from osprey_connectors import posture_store
from osprey_connectors.identity import AUDIT_IDENTITY_ENV, TERMINAL_USER_ENV
from tests._builds import _built_once, copy_build, init_project
from tests._control_system import IN_PROCESS
from tests.interfaces._browser import wait_for_page_ready
from tests.interfaces._panel_host import PanelHost, open_panel_host
from tests.interfaces.conftest import use_process_web_credentials

if TYPE_CHECKING:
    from collections.abc import Iterator

    from playwright.sync_api import Browser

pytestmark = [pytest.mark.browser, pytest.mark.slow]

VIEWPORT = {"width": 1280, "height": 800}

#: The demo's simulator-only section: no ``type``, the packaged alarm replay.
SECTION = {"alarm_state": {"replay_file": "demo:example-alarms"}}

#: A curated channel the replay holds latched and unacknowledged.
LATCHED_CHANNEL = "SR:RF:CAVITY:01:TEMPERATURE:RB"
#: The storage ring's simulation IOC, and the IOC health PVs it serves.
IOC = "sim-SR"
HEALTH_CHANNELS = ("erf:SIM:SR:ENGINEER", "erf:SIM:SR:HEARTBEAT", "erf:SIM:SR:UPTIME")

ROWS = ".channels-table tbody tr[data-name]"
#: A word in the descriptions of a few curated channels and of every UPTIME
#: IOC health PV, so one page holds both origins.
WORD = "since"
#: The IOC page's second HEARTBEAT read comes 2 s after the first.
ALIVE_TIMEOUT_MS = 30_000
#: How long the value child gets to import, start the simulator and answer once.
FIRST_VALUE_TIMEOUT_S = 90.0

_STATIC = Path(__file__).parents[3] / "src/osprey/interfaces"


def _agent_pane_panel_width(window: int) -> int:
    """The width a service tile gets beside the agent pane in a *window* px wide web terminal.

    The sidebar takes ``--wt-sidebar-width``, a service opened beside the agent
    pane ``SERVICE_SHARE`` of the rest, less the ``--wt-gutter`` its card pads.
    """
    tokens = (_STATIC / "design_system/static/css/tokens.css").read_text(encoding="utf-8")
    dock = (_STATIC / "web_terminal/static/js/dock-open.js").read_text(encoding="utf-8")

    def token(name: str) -> int:
        return int(re.search(rf"--{name}:\s*(\d+)px", tokens).group(1))  # type: ignore[union-attr]

    share = float(re.search(r"SERVICE_SHARE = ([\d.]+);", dock).group(1))  # type: ignore[union-attr]
    return int((window - token("wt-sidebar-width")) * share) - token("wt-gutter")


def _build(parent: Path) -> Path:
    """The demo repo built with :data:`SECTION` and the simulator served in process."""
    from osprey.cli.build_cmd import build

    repo = init_project(parent, "demo", "channels")
    profile_file = repo / "profile.yml"
    profile = yaml.safe_load(profile_file.read_text(encoding="utf-8"))
    profile["config"]["channel_directory"] = SECTION
    profile["config"]["control_system.connector.virtual_accelerator.serving"] = IN_PROCESS
    profile_file.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    result = CliRunner().invoke(build, ["--repo", str(repo), "--skip-deps", "--skip-lifecycle"])
    assert result.exit_code == 0, result.output
    return repo


@pytest.fixture(scope="module")
def render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The render root of the module's own copy of the repo, which is built once per run.

    Its ``config.yml`` carries the section.
    """
    built = _built_once(tmp_path_factory, "all-channels", "all-channels.pickle", _build)
    render = copy_build(built, tmp_path_factory.mktemp("all_channels")) / "build"
    config = yaml.safe_load((render / "config.yml").read_text(encoding="utf-8"))
    assert config["channel_directory"] == SECTION
    assert _connectors.has_simulator(config)
    off = {key: value for key, value in config.items() if key != "channel_directory"}
    (render / "config-off.yml").write_text(yaml.safe_dump(off, sort_keys=False), encoding="utf-8")
    return render


@contextmanager
def _serve(render: Path, config_name: str, state_dir: Path) -> Iterator[tuple[str, Any]]:
    """The Channel Finder over ``render/config_name``, with the value child's inherited env."""
    from osprey.interfaces.channel_finder import app as app_module
    from tests.interfaces.channel_finder.graph_fixture import demo_context

    with pytest.MonkeyPatch.context() as patch:
        config_file = render / config_name
        patch.chdir(render)
        patch.setenv("OSPREY_CONFIG", str(config_file))
        patch.setenv("CONFIG_FILE", str(config_file))
        state_dir.mkdir(parents=True, exist_ok=True)
        patch.setenv(posture_store.CONTROL_CONTEXT_DIR_ENV_VAR, str(state_dir))
        patch.setenv(AUDIT_IDENTITY_ENV, "test-operator")
        patch.delenv(TERMINAL_USER_ENV, raising=False)
        for name in list(os.environ):
            if name in FORBIDDEN_ENV or name.startswith("OSPREY_CONTROL_TARGET"):
                patch.delenv(name)
        # The graph store is not dialled: the curated tab reads the demo corpus.
        patch.setattr(app_module, "_make_graph_context", demo_context)
        app = app_module.create_app(project_cwd=str(render))
        with run_app_server(app) as base_url:
            yield base_url, app


def _wait_for_a_first_value(app: Any) -> None:
    """Wait until the value child has read one channel.

    The child starts the simulator in its own process, which on a busy host takes
    longer than the panel waits for a read. The reads run in a thread of their own:
    Playwright's event loop occupies this one.
    """
    supervisor = app.state.directory_values
    deadline = time.monotonic() + FIRST_VALUE_TIMEOUT_S
    with ThreadPoolExecutor(max_workers=1) as reader:
        while True:
            (row,) = reader.submit(asyncio.run, supervisor.read([LATCHED_CHANNEL])).result()
            if row.outcome == OUTCOME_FOUND:
                return
            if time.monotonic() >= deadline:
                pytest.fail(
                    f"the value process read no value of {LATCHED_CHANNEL} within "
                    f"{FIRST_VALUE_TIMEOUT_S:g} s; its last answer: {row.outcome} ({row.reason})"
                )
            time.sleep(0.2)


@pytest.fixture(scope="module")
def panel_server(
    render: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[str, Any]]:
    """The panel beside the section, its value child reading the in-process simulator.

    Module-scoped: one value child, and one simulator, for every test, handed
    over once the child has read a value.
    """
    with _serve(render, "config.yml", tmp_path_factory.mktemp("control_target")) as served:
        _wait_for_a_first_value(served[1])
        yield served


@pytest.fixture()
def panel_url(panel_server: tuple[str, Any]) -> str:
    """The shared panel's URL, its gate on this test's credentials."""
    url, app = panel_server
    use_process_web_credentials(app)
    return url


@pytest.fixture()
def bare_panel_url(render: Path, tmp_path: Path) -> Iterator[str]:
    """The same panel with no ``channel_directory`` section."""
    with _serve(render, "config-off.yml", tmp_path / "control_target") as (url, _app):
        yield url


def _open(browser: Browser, url: str, route: str, viewport: dict[str, int] = VIEWPORT) -> PanelHost:
    page = browser.new_page(viewport=viewport)
    host = open_panel_host(page, f"{url}/{route}")
    host.wait_for_selector("#cf-views button[data-view]")
    return host


def _tabs(host: PanelHost) -> list[str]:
    """The view switch's labels, without the Alarms tab's count pill."""
    return host.eval_on_selector_all(
        "#cf-views button[data-view]",
        """buttons => buttons.map(b => [...b.childNodes]
            .filter(n => n.nodeType === Node.TEXT_NODE)
            .map(n => n.textContent).join('').trim())""",
    )


def _pressed(host: PanelHost) -> str | None:
    return host.locator('#cf-views button[aria-pressed="true"]').get_attribute("data-view")


def _rows(host: PanelHost) -> list[dict[str, Any]]:
    return host.eval_on_selector_all(
        ROWS,
        """rows => rows.map(r => ({
            name: r.dataset.name,
            mark: r.querySelector('.mark').textContent,
            value: r.querySelector('.channels-value').textContent,
        }))""",
    )


def _count(host: PanelHost) -> int:
    text = host.locator("#cf-result-count strong").inner_text()
    return int(text.replace(",", ""))


def _search(host: PanelHost, words: str) -> None:
    host.locator("#cf-search").fill(words)
    host.wait_for_function(
        "words => document.querySelector('.channels-searched')?.textContent.includes(words)"
        " && document.querySelector('.channels-table tbody tr[data-name]') !== null",
        arg=words,
    )


def _search_no_match(host: PanelHost, words: str) -> None:
    host.locator("#cf-search").fill(words)
    state = host.locator(".channels-body .osprey-state[role=status] .osprey-state-message")
    state.filter(has_text="No match").wait_for()
    assert host.locator(ROWS).count() == 0
    assert host.locator("#cf-result-count").is_hidden()


def _values_read(host: PanelHost) -> None:
    host.wait_for_function(
        "() => [...document.querySelectorAll('.channels-table .channels-value')]"
        ".every(cell => cell.textContent !== '…')"
    )


def _sections(host: PanelHost) -> list[str]:
    return host.eval_on_selector_all(
        ".channel-page .chp-card", "els => els.map(e => e.dataset.section)"
    )


def _facts(host: PanelHost, section: str) -> dict[str, str]:
    return host.eval_on_selector_all(
        f'.chp-card[data-section="{section}"] .chp-facts > dt',
        "dts => Object.fromEntries(dts.map(dt => [dt.textContent, dt.nextElementSibling.innerText]))",
    )


def test_all_channels_holds_the_toolbar_and_the_shared_sidebar(
    chromium_browser: Browser, panel_url: str
):
    host = _open(chromium_browser, panel_url, "#/channels")
    host.wait_for_selector(ROWS)
    assert _tabs(host) == ["Curated", "All PVs", "Alarms", "Archive"]
    assert _pressed(host) == "channels"

    assert host.locator("#cf-search").is_enabled()
    assert host.locator("#cf-result-count").is_visible()
    assert _count(host) > 0
    sidebar = host.locator(".channels .osprey-panel-sidebar.channels-facets")
    sidebar.locator('[data-facet="origin"]').first.wait_for()
    assert host.locator("#cf-sidebar-toggle").is_enabled()

    assert not [
        item
        for contribution in host.contributions()
        for item in contribution.get("items", [])
        if item.get("kind") == "nav"
    ]


def test_a_word_search_lists_curated_and_control_system_only_rows(
    chromium_browser: Browser, panel_url: str
):
    host = _open(chromium_browser, panel_url, "#/channels")
    _search(host, WORD)
    _values_read(host)
    rows = {row["name"]: row for row in _rows(host)}
    assert _count(host) == len(rows)
    health = {name for name in rows if name.startswith("erf:SIM:")}
    assert {f"erf:SIM:{ioc}:UPTIME" for ioc in ("BR", "BTS", "LTB", "SR", "texture")} == health
    for name, row in rows.items():
        assert row["mark"] == ("◇" if name in health else "◆"), row
        assert row["value"] not in ("…", "—", "no answer"), row

    _search_no_match(host, "zzzz-no-such-word")


def test_a_filter_narrows_the_rows_and_the_count_follows(chromium_browser: Browser, panel_url: str):
    host = _open(chromium_browser, panel_url, "#/channels")
    _search(host, WORD)
    total = _count(host)

    facet = host.locator('.channels-facet[data-facet="origin"][data-value="directory"]')
    expected = int(facet.locator(".channels-facet-n").inner_text())
    assert 0 < expected < total
    facet.click()
    host.wait_for_function(
        "n => document.querySelector('#cf-result-count strong')?.textContent === String(n)"
        " && document.querySelectorAll('.channels-table tbody tr[data-name]').length === n",
        arg=expected,
    )
    assert facet.get_attribute("aria-pressed") == "true"
    rows = _rows(host)
    assert len(rows) == expected == _count(host)
    assert {row["mark"] for row in rows} == {"◇"}


def test_back_from_a_channel_page_restores_the_filter(chromium_browser: Browser, panel_url: str):
    host = _open(chromium_browser, panel_url, "#/channels")
    _search(host, WORD)
    facet = host.locator('.channels-facet[data-facet="origin"][data-value="directory"]')
    expected = int(facet.locator(".channels-facet-n").inner_text())
    facet.click()
    host.wait_for_function("() => location.hash.includes('origin=directory')")
    assert f"q={WORD}" in host.evaluate("location.hash")
    host.wait_for_function(
        "n => document.querySelectorAll('.channels-table tbody tr[data-name]').length === n",
        arg=expected,
    )

    host.locator(f"{ROWS} td.name a").first.click()
    host.wait_for_selector(".channel-page .chp-name")
    # Back inside the frame: the host page sees no navigation of its own to wait for.
    host.evaluate("history.back()")
    host.wait_for_selector(
        '.channels-facet[data-facet="origin"][data-value="directory"][aria-pressed="true"]'
    )
    host.wait_for_function(
        "n => document.querySelector('#cf-result-count strong')?.textContent === String(n)",
        arg=expected,
    )


def test_a_channel_page_shows_its_cards_alarm_state_and_value(
    chromium_browser: Browser, panel_url: str
):
    host = _open(chromium_browser, panel_url, f"#/channel/{quote(LATCHED_CHANNEL, safe='')}")
    host.wait_for_selector(".channel-page .chp-name")
    assert host.locator(".chp-name").inner_text() == LATCHED_CHANNEL
    assert host.locator(".chp-mark").inner_text() == "◆"
    assert _pressed(host) == "channels"

    assert _sections(host) == ["value", "alarm", "directory", "archive", "logbook"]
    assert host.locator('.chp-card[data-section="alarm"] [data-part="history"]').count() == 0

    alarm = _facts(host, "alarm")
    assert alarm["Alarm server"].startswith("MAJOR"), alarm
    assert alarm["Latched"] == "yes", alarm
    assert alarm["Acknowledged"] == "no", alarm

    host.wait_for_selector('.chp-card[data-section="value"] .chp-bigval')
    float(host.locator(".chp-bigval").evaluate("el => el.firstChild.textContent"))

    logbook = host.locator('.chp-card[data-section="logbook"] [data-slot="logbook"]')
    host.wait_for_function(
        """() => document.querySelector('.chp-card[data-section="logbook"] [data-slot="logbook"]')
                  ?.textContent !== 'Reading…'"""
    )
    # Every control target is offered the logbook, va included; a panel opened
    # outside the web terminal has no logbook search to run.
    assert logbook.inner_text().lower() == "unavailable: logbook needs the web terminal"


def test_the_latched_channel_shows_its_banner_displays_and_unconfigured_put_history(
    chromium_browser: Browser, panel_url: str
):
    host = _open(chromium_browser, panel_url, f"#/channel/{quote(LATCHED_CHANNEL, safe='')}")
    host.wait_for_selector(".channel-page .chp-banner")
    banner = host.locator(".chp-banner")
    assert "chp-banner--major" in (banner.get_attribute("class") or "")
    assert banner.locator(".chp-banner-alarm").inner_text().startswith("MAJOR")
    assert banner.locator(".chp-banner-guidance strong").inner_text().strip() == "Response."
    displays = _facts(host, "alarm")["Displays"]
    assert " ".join(displays.split()) == "RF cavity 1 rf/cavity_01.bob"
    assert "[object Object]" not in host.locator(".channel-page").inner_text()
    assert host.locator(".chp-off").all_inner_texts() == ["Put history · not configured"]


def test_deep_links_open_the_channel_and_server_pages(chromium_browser: Browser, panel_url: str):
    host = _open(chromium_browser, panel_url, f"#/server/{quote(IOC, safe='')}")
    host.wait_for_selector(".cf-server-page .cf-server-name")
    assert host.locator(".cf-server-name").inner_text() == IOC
    pvs = host.eval_on_selector_all(
        '[data-card="health"] .cf-server-channel', "els => els.map(e => e.textContent)"
    )
    assert set(HEALTH_CHANNELS) <= set(pvs), pvs
    alive = host.locator('.cf-server-head .osprey-chip[data-role="alive"]')
    host.wait_for_selector(
        '.cf-server-head .osprey-chip[data-alive="yes"]', timeout=ALIVE_TIMEOUT_MS
    )
    assert alive.inner_text() == "alive: yes"
    link = host.locator(".cf-server-link")
    assert link.get_attribute("href") == f"#/channels?server={quote(IOC, safe='')}"

    link.click()
    host.wait_for_selector(ROWS)
    assert (
        host.locator(f'.channels-facet[data-facet="server"][data-value="{IOC}"]').get_attribute(
            "aria-pressed"
        )
        == "true"
    )

    host.goto(f"{panel_url}/#/channel/{quote('erf:SIM:SR:HEARTBEAT', safe='')}")
    wait_for_page_ready(host.frame)
    host.wait_for_selector(".channel-page .chp-name")
    assert host.locator(".chp-name").inner_text() == "erf:SIM:SR:HEARTBEAT"
    assert host.locator(".chp-mark").inner_text() == "◇"
    assert host.locator(".chp-server").inner_text() == IOC


def test_without_the_section_the_tabs_are_todays_and_a_channel_link_shows_explore(
    chromium_browser: Browser, bare_panel_url: str
):
    host = _open(chromium_browser, bare_panel_url, f"#/channel/{quote(LATCHED_CHANNEL, safe='')}")
    host.wait_for_function(
        "() => document.querySelector('#cf-views button[aria-pressed=\"true\"]')"
        "?.dataset.view === 'explore'"
    )
    assert _tabs(host) == ["Explore"]
    host.wait_for_selector("#graph-finder-table")
    assert host.locator(".channel-page").count() == 0


def test_every_column_is_reachable_at_1600_px_with_the_agent_pane_open(
    chromium_browser: Browser, panel_url: str
):
    viewport = {"width": _agent_pane_panel_width(1600), "height": 1000}
    host = _open(chromium_browser, panel_url, f"#/channels?q={WORD}", viewport)
    host.wait_for_selector(ROWS)
    host.wait_for_selector(".channels-table thead th:text-is('Alarm')")
    _values_read(host)

    assert host.evaluate(
        "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    # The operator scrolls the table area itself: it is a scroll container, not a clip.
    assert host.evaluate(
        "() => ['auto', 'scroll'].includes("
        "getComputedStyle(document.querySelector('.channels-body')).overflowX)"
    )
    headers = host.evaluate(
        """() => {
            const area = document.querySelector('.channels-body');
            const heads = [...document.querySelectorAll('.channels-table thead th')]
                .filter(th => th.textContent.trim());
            return heads.map(th => {
                th.scrollIntoView({ block: 'nearest', inline: 'nearest' });
                const box = th.getBoundingClientRect();
                const frame = area.getBoundingClientRect();
                const scrolled = [];
                for (let el = area.parentElement; el; el = el.parentElement) {
                    if (el.scrollLeft) scrolled.push(el.className || el.tagName);
                }
                return {
                    name: th.textContent.trim(),
                    inside: box.left >= frame.left - 1 && box.right <= frame.right + 1
                        && box.left >= 0 && box.right <= document.documentElement.clientWidth,
                    scrolled,
                    pageX: window.scrollX,
                };
            });
        }"""
    )
    host.locator(f"{ROWS} input[type=checkbox]").first.check()
    host.wait_for_selector(".channels-selection-bar")
    assert host.evaluate(
        "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    ), "the selection bar widens the panel"
    names = [header["name"] for header in headers]
    # Arch. is on: the demo's own store is the ``va`` target's archive, reachable or not.
    assert names == ["Name", "Description", "Value", "Alarm", "Record", "IOC", "Arch."], names
    for header in headers:
        assert header["inside"], header
        assert header["scrolled"] == [] and header["pageX"] == 0, header


def test_the_alarm_facet_narrows_the_rows_to_the_alarm_and_the_count_follows(
    chromium_browser: Browser, panel_url: str
):
    host = _open(chromium_browser, panel_url, "#/channels")
    host.wait_for_selector(ROWS)
    major = host.locator('.channels-facet[data-facet="alarm"][data-value="MAJOR"]')
    major.wait_for()
    assert major.locator(".channels-facet-n").inner_text() == "1"
    major.click()
    host.wait_for_function(
        "() => document.querySelector('#cf-result-count strong')?.textContent === '1'"
        " && document.querySelectorAll('.channels-table tbody tr[data-name]').length === 1"
    )
    assert [row["name"] for row in _rows(host)] == [LATCHED_CHANNEL]
    assert "alarm=MAJOR" in host.evaluate("location.hash")
