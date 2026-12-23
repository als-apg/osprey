"""Logging a screen into the logbook, on a deployed demo stack.

The operator presses "Log this screen" in a screen's menu: the logbook panel opens
a draft with one picture and one screen record. On a second screen "Add to open
draft" makes it two of each. The sent entry shows a section per record, is found
by a channel of either screen, and serves both records as the screens showed them.

A personal draft screen can be logged too, "Add to open draft" is absent without an
open draft, and a login without the logbook panel has no log action at all.

``fixtures/screen-record-landing-b.json`` is the record route's answer for the first
record of such an entry, plus a final newline. The restore tests read it; this module
checks that it still names the same screen. To renew it, save that answer again.

The stack, the operator and the scripted agent are this directory's shared
fixtures (``conftest.py``). The module runs off the hosted CI lanes
(``E2E_OFF_CI`` in ``scripts/repo_checks.py``), under ``-p no_skips``.

CONTAINER SAFETY: see ``conftest.py``. One test redeploys the lane's own project
with ``osprey build`` and ``osprey up``; nothing here removes a container.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote

import jsonschema
import pytest

from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV
from osprey.integrations.canopy.stage import PAYLOAD_ENV
from tests.e2e._deploy_support import RUNTIME, find_osprey_console_script
from tests.e2e.browser.conftest import (
    _SCRUBBED_ENV,
    CANOPY,
    OPERATOR,
    OPERATOR_PASSWORD,
    DemoStack,
    Operator,
    _real_home,
    _verb,
    scripted_agent,
)
from tests.interfaces.conftest import _DISMISS_TOUR

pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.model_free,
    pytest.mark.harness_benchmark,
]

_REPO = Path(__file__).resolve().parents[3]
SCHEMA = json.loads(
    (_REPO / "src/osprey/services/ariel_search/screen-record.schema.json").read_text()
)
LANDING_B = Path(__file__).parent / "fixtures" / "screen-record-landing-b.json"

#: The first screen has setpoint entries, which the restore tests need.
FIRST = "library/storage-ring/rf-phoebus/storage-ring-rf"
SECOND = "library/storage-ring/orbit-feedback"
PERSONAL = "drafts/screen-log-test"

LOG = "Log this screen"
ADD = "Add to open draft"
ARIEL_FRAME = 'iframe.panel-iframe[data-panel-id="ariel"]'
CANOPY_FRAME = f'iframe.panel-iframe[data-panel-id="{CANOPY}"]'
#: A picture is rendered in the browser and a record is checked in full.
LOG_TIMEOUT_MS = 90_000

#: The shared login whose lists hold no logbook panel, and its tier file's panel list.
NO_LOGBOOK = "channel-finder"
_PANELS = "\nweb_panels:\n  - channel-finder"


# --------------------------------------------------------------------------- #
# The operator's window
# --------------------------------------------------------------------------- #


def _open_window(operator: Operator) -> None:
    """Open the operator's window without the first-visit tour, which covers the page."""
    operator.context.add_init_script(_DISMISS_TOUR)
    operator.open_screens()
    _discard_screen_drafts(operator)


def _show(operator: Operator, ref: str) -> dict[str, Any]:
    """Open *ref* in the operator's window by the agent; return what the page mounts."""
    from playwright.sync_api import expect

    # The logbook may have opened over the screens, and the agent opens a screen
    # only in a window that shows them.
    frame = operator.page.locator(CANOPY_FRAME)
    if not frame.is_visible():
        operator.page.click(f'.panel-rail-button[data-panel-id="{CANOPY}"]')
    expect(frame).to_be_visible()
    call = {
        "name": f"mcp__{CANOPY}__set_workspace",
        "input": {"commands": [{"cmd": "open", "args": {"ref": ref}}]},
    }
    with scripted_agent(operator.stack, [call]) as run:
        events = operator.chat("Open the screen.")
    assert [e for e in events if e.get("type") == "permission_request"] == []
    try:
        return operator.page_record(ref.partition("/")[2])
    except AssertionError as error:
        raise AssertionError(
            f"{error}; the agent was told: {[c.texts for c in run.calls]}"
        ) from None


def _open_menu(frame: Any, ref: str) -> None:
    head = frame.locator(f'.workspace__screen[data-tab-key="{ref}"] [data-testid="page-head"]')
    head.get_by_role("button", name="More", exact=True).click()


def _item(frame: Any, label: str) -> Any:
    return frame.get_by_role("menuitem", name=label, exact=True)


def _open_log_menu(operator: Operator, ref: str) -> str | None:
    """Open the menu of *ref*; return the open draft the host named for it."""
    from playwright.sync_api import expect

    with operator.page.expect_response(
        lambda r: r.url.endswith("/panel/canopy/screen-log") and r.request.method == "GET"
    ) as asked:
        _open_menu(operator.canopy, ref)
    assert asked.value.ok, asked.value.text()
    draft = asked.value.json()["draft"]
    # Two frames, so that the menu has drawn the answer.
    operator.canopy.evaluate(
        "() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())))"
    )
    expect(_item(operator.canopy, LOG)).to_be_visible()
    return draft


def _press(operator: Operator, label: str) -> str:
    """Press *label* in the open menu; return the id of the draft the host answers with."""
    with operator.page.expect_response(
        lambda r: r.url.endswith("/panel/canopy/screen-log") and r.request.method == "POST",
        timeout=LOG_TIMEOUT_MS,
    ) as sent:
        _item(operator.canopy, label).click()
    assert sent.value.ok, sent.value.text()
    post = sent.value.json()["post"]
    assert (post["type"], post["panel"]) == ("osprey:navigate", "ariel"), post
    return post["url"].partition("#create?draft=")[2]


def _ariel(operator: Operator, path: str, **request: Any) -> Any:
    """A JSON answer of the operator's logbook."""
    url = f"{operator.stack.terminal}/panel/ariel/api/{path}"
    response = operator.context.request.fetch(url, timeout=60_000, **request)
    assert response.ok, f"{url}: {response.status} {response.text()}"
    return response.json()


def _discard_screen_drafts(operator: Operator) -> None:
    """Discard the drafts earlier tests left, which "Add to open draft" would name."""
    base = f"{operator.stack.terminal}/panel"
    for _ in range(20):
        asked = operator.context.request.get(f"{base}/canopy/screen-log")
        assert asked.ok, asked.text()
        draft = asked.json()["draft"]
        if draft is None:
            return
        gone = operator.context.request.delete(f"{base}/ariel/api/drafts/{draft}")
        assert gone.ok, gone.text()
    raise AssertionError("the open drafts do not end")


def _draft_holds(operator: Operator, draft: str, count: int) -> Any:
    """Assert that the logbook panel shows *draft* with *count* pictures and records."""
    from playwright.sync_api import expect

    ariel = operator.page.frame_locator(ARIEL_FRAME)
    expect(ariel.locator("#ariel-compose")).to_be_visible(timeout=60_000)
    preview = ariel.locator("#file-preview")
    expect(preview.locator(".card")).to_have_count(2 * count, timeout=60_000)
    expect(preview.locator(".card img")).to_have_count(count)
    form = ariel.locator("#create-entry-form")
    expect(form).not_to_have_attribute("inert", re.compile(".*"), timeout=30_000)

    held = _ariel(operator, f"drafts/{draft}")["attachment_paths"]
    assert Counter(Path(p).suffix for p in held) == {".png": count, ".json": count}, held
    return ariel


def _send(operator: Operator, ariel: Any) -> str:
    """Submit the open draft as it is; return the id of the entry."""
    with operator.page.expect_response(
        lambda r: r.url.endswith("/api/entries/upload") and r.request.method == "POST",
        timeout=LOG_TIMEOUT_MS,
    ) as sent:
        ariel.locator("#create-entry-form button[type=submit]").click()
    assert sent.value.ok, sent.value.text()
    return sent.value.json()["entry_id"]


# --------------------------------------------------------------------------- #
# Records and entries
# --------------------------------------------------------------------------- #


def _channels(record: dict[str, Any]) -> set[str]:
    """The machine channels a record lists."""
    return {
        channel["name"]
        for widget in record["widgets"]
        for channel in widget["channels"]
        if not channel["local"]
    }


def _same_screen(record: dict[str, Any], mounted: dict[str, Any]) -> None:
    """Assert that *record* is valid and shows the screen of *mounted*; values may differ."""
    jsonschema.Draft202012Validator(SCHEMA).validate(record)
    for key in ("category", "id", "rev", "title"):
        assert record["screen"][key] == mounted["screen"][key], key
    assert {w["key"] for w in record["widgets"]} == {w["key"] for w in mounted["widgets"]}
    assert _channels(record) == _channels(mounted)


def _record_text(operator: Operator, entry: str, n: int) -> str:
    url = f"{operator.stack.terminal}/panel/ariel/api/entries/{entry}/screen-records/{n}"
    response = operator.context.request.get(url, timeout=60_000)
    assert response.ok, response.text()
    return response.text()


def _filtered(operator: Operator, channel: str) -> list[str]:
    filters = quote(json.dumps({"channel": [channel]}))
    return [e["entry_id"] for e in _ariel(operator, f"entries?filters={filters}")["entries"]]


def _searched(operator: Operator, channel: str) -> list[str]:
    body = {"query": channel, "mode": "keyword"}
    answer = _ariel(operator, "search", method="POST", data=body)
    return [e["entry_id"] for e in answer["entries"]]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_two_screens_go_into_one_entry(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_window(operator)

    first = _show(operator, FIRST)
    assert _open_log_menu(operator, FIRST) is None
    expect(_item(operator.canopy, ADD)).to_have_count(0)
    draft = _press(operator, LOG)
    ariel = _draft_holds(operator, draft, 1)
    expect(ariel.locator("#entry-subject")).to_have_value(first["screen"]["title"])

    second = _show(operator, SECOND)
    assert _open_log_menu(operator, SECOND) == draft
    assert _press(operator, ADD) == draft
    ariel = _draft_holds(operator, draft, 2)

    entry = _send(operator, ariel)
    sections = ariel.locator("[data-screen-record]")
    expect(sections).to_have_count(2, timeout=30_000)
    for section, mounted in zip((sections.nth(0), sections.nth(1)), (first, second), strict=True):
        expect(section.locator("[data-record-title]")).to_have_text(mounted["screen"]["title"])
        writes = section.locator("[data-record-writes]")
        expect(writes).to_contain_text("No writes recorded", timeout=30_000)

    text = _record_text(operator, entry, 1)
    records = [json.loads(text), json.loads(_record_text(operator, entry, 2))]
    _same_screen(records[0], first)
    _same_screen(records[1], second)

    only_first = min(_channels(records[0]) - _channels(records[1]))
    only_second = min(_channels(records[1]) - _channels(records[0]))
    for channel in (only_first, only_second):
        assert entry in _filtered(operator, channel), channel
        assert entry in _searched(operator, channel), channel
    assert entry not in _filtered(operator, "NO:SUCH:CHANNEL")

    # The same two ways in the panel.
    frame = operator.page.query_selector(ARIEL_FRAME).content_frame()
    row = ariel.locator(f'#ariel-list [data-entry-id="{entry}"]')
    by_filter = "f=" + quote(json.dumps({"channel": [only_second]}, separators=(",", ":")))
    by_name = f"q={quote(only_first)}&mode=keyword"
    for state in (by_filter, by_name):
        frame.evaluate("(hash) => { location.hash = hash; }", state)
        expect(row).to_be_visible(timeout=30_000)

    stored = LANDING_B.read_text(encoding="utf-8")
    assert stored.endswith("}\n"), "the stored record is the route's answer plus one newline"
    _same_screen(json.loads(stored), records[0])


def _store_personal_screen(operator: Operator) -> None:
    """Put a small screen into the operator's personal store, as the agent's tools keep it."""
    screen_id = PERSONAL.partition("/")[2]
    size = {"width": 400, "height": 120}
    document = {
        "schemaVersion": "1.0",
        "kind": "screen",
        "id": screen_id,
        "metadata": {"title": "Beam current", "source": {"type": "hand-written"}, "size": size},
        "macros": [],
        "root": {
            "id": "canvas",
            "type": "absolute-canvas",
            "props": size,
            "geometry": {"x": 0, "y": 0, **size},
            "children": [
                {
                    "id": "current",
                    "type": "pv-label",
                    "props": {"pv": "SR:DIAG:DCCT:01:CURRENT:RB", "showUnits": True},
                    "geometry": {"x": 20, "y": 20, "width": 200, "height": 30},
                }
            ],
        },
    }
    script = (
        "import sys\n"
        "from osprey.integrations.canopy import PERSONAL_SUBPATH\n"
        "from osprey_connectors.workspace import resolve_shared_data_root\n"
        "path = resolve_shared_data_root().joinpath(*PERSONAL_SUBPATH, 'screens', sys.argv[1])\n"
        "path.parent.mkdir(parents=True, exist_ok=True)\n"
        "path.write_text(sys.stdin.read(), encoding='utf-8')\n"
    )
    stack = operator.stack
    command = [RUNTIME, "exec", "-i", stack.web_container, stack.container_python, "-c", script]
    stored = subprocess.run(
        [*command, f"{screen_id}.screen.json"],
        input=json.dumps(document),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert stored.returncode == 0, stored.stderr


def test_a_personal_draft_screen_can_be_logged(operator: Operator) -> None:
    from playwright.sync_api import expect

    _store_personal_screen(operator)
    _open_window(operator)

    mounted = _show(operator, PERSONAL)
    assert mounted["screen"]["category"] == "drafts"
    assert _open_log_menu(operator, PERSONAL) is None
    draft = _press(operator, LOG)
    ariel = _draft_holds(operator, draft, 1)
    entry = _send(operator, ariel)

    section = ariel.locator("[data-screen-record]")
    expect(section).to_have_count(1, timeout=30_000)
    expect(section.locator("[data-record-title]")).to_have_text("Beam current")
    expect(section.locator("[data-record-notice]")).to_contain_text("Personal draft screen")
    _same_screen(json.loads(_record_text(operator, entry, 1)), mounted)


@pytest.fixture(scope="module")
def no_logbook_terminal(demo_stack: DemoStack) -> str:
    """The terminal of a login that has the CANOPY panel and not the logbook's.

    The demo has no such login. This adds the CANOPY panel to the shared login
    whose own lists hold no logbook panel, and deploys the stack again.
    """
    tier = demo_stack.repo / "tiers" / f"{NO_LOGBOOK}.yml"
    text = tier.read_text(encoding="utf-8")
    assert text.count(_PANELS) == 1, f"{tier} no longer lists its panels as expected"
    assert "- ariel" not in text
    tier.write_text(text.replace(_PANELS, f"{_PANELS}\n  - {CANOPY}"), encoding="utf-8")

    base = demo_stack.repo.parent
    env = {k: v for k, v in os.environ.items() if k not in _SCRUBBED_ENV}
    env.setdefault("DOCKER_CONFIG", str(_real_home() / ".docker"))
    env.update(
        {
            "HOME": str(base / "home"),
            CLAUDE_CONFIG_DIR_ENV: str(base / "claude-config"),
            PAYLOAD_ENV: str(Path(os.environ[PAYLOAD_ENV]).expanduser()),
            "CONTAINER_RUNTIME": RUNTIME,
        }
    )
    osprey = find_osprey_console_script()
    _verb(osprey, ["build", "--dev"], demo_stack.repo, env)
    _verb(osprey, ["up", "-d", "--dev"], demo_stack.repo, env)
    return f"{demo_stack.origin}/u/{NO_LOGBOOK}"


def _screen_menu(operator: Operator, terminal: str) -> tuple[Any, dict[str, Any]]:
    """The second screen with its menu open on *terminal*, and the panel's settings there."""
    from playwright.sync_api import expect

    page = operator.context.new_page()
    page.goto(  # page-ready: the viewer is CANOPY's page, not one OSPREY dresses
        f"{terminal}/panel/canopy/embed/{SECOND}", wait_until="load"
    )
    expect(page.get_by_test_id("page-head").first).to_be_visible(timeout=60_000)
    _open_menu(page, SECOND)
    expect(page.get_by_role("menuitem").first).to_be_visible()
    config = operator.context.request.get(f"{terminal}/panel/canopy/config.json")
    assert config.ok, config.text()
    return page, config.json()


def test_a_login_without_the_logbook_has_no_log_action(
    no_logbook_terminal: str, operator: Operator
) -> None:
    from playwright.sync_api import expect

    page = operator.context.new_page()
    page.goto(  # page-ready: signs in only; the panel is opened below
        f"{no_logbook_terminal}/", wait_until="load"
    )
    if page.locator("#password").count():
        if page.locator("#username").count():
            page.fill("#username", OPERATOR)
        page.fill("#password", OPERATOR_PASSWORD)
        with page.expect_navigation():
            page.click("button.login-submit")
    deadline = time.monotonic() + 120
    config_url = f"{no_logbook_terminal}/panel/canopy/config.json"
    while not (answer := operator.context.request.get(config_url)).ok:
        assert time.monotonic() < deadline, f"{answer.status} {answer.text()}"
        time.sleep(2)

    # The operator's own terminal, with the logbook, has the action on this page.
    page, config = _screen_menu(operator, operator.stack.terminal)
    assert config["screenLog"] == {"path": "screen-log"}
    expect(_item(page, LOG)).to_be_visible()

    page, config = _screen_menu(operator, no_logbook_terminal)
    assert "screenLog" not in config
    expect(_item(page, LOG)).to_have_count(0)
    expect(_item(page, ADD)).to_have_count(0)
    refused = operator.context.request.get(f"{no_logbook_terminal}/panel/canopy/screen-log")
    assert refused.status == 404, refused.text()
