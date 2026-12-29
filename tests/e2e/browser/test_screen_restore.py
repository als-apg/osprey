"""Restoring a logged screen's setpoints from its logbook entry, on a deployed demo stack.

The operator logs a screen, changes its setpoints, opens the entry and presses
"Restore setpoints": the screen comes back as it was recorded, with its macros and
its tab, and a dialog offers the recorded values. After the confirm the machine has
received the rows left selected and nothing else, neither a deselected row nor a
push button's channel. What was written is read from the audit trail the deployment
keeps, not from the page.

A record can only put back what its screen writes on the target it was taken on: a
channel the screen does not have is offered nowhere, another target is refused, and
a control for one bit leaves the channel's other bits as they are. A record of an
earlier release (``fixtures/screen-record-landing-b.json``), one the agent attached
and each of two in one entry restore alike.

No screen of the demo has macros and tabs, so the module adds one of its own
(:data:`_CORRECTORS`) to the library of its own stack. Every write goes to the demo
stack's simulated target.

The stack, the operator and the scripted agent are this directory's shared fixtures
(``conftest.py``). The module runs off the hosted CI lanes (``E2E_OFF_CI`` in
``scripts/repo_checks.py``), under ``-p no_skips``.

CONTAINER SAFETY: see ``conftest.py``. This module only runs commands inside the
operator's own web-terminal container.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import time
import uuid
from typing import Any

import pytest

from osprey.interfaces.common_middleware import FORM_UPLOAD_HEADER
from tests.e2e._deploy_support import RUNTIME
from tests.e2e.browser.conftest import CANOPY, DemoStack, Operator, scripted_agent
from tests.e2e.browser.test_screen_log import (
    ADD,
    ARIEL_FRAME,
    CANOPY_FRAME,
    FIRST,
    LANDING_B,
    LOG,
    SECOND,
    _draft_holds,
    _open_log_menu,
    _open_window,
    _press,
    _record_text,
    _send,
    _show,
)

pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.model_free,
    pytest.mark.harness_benchmark,
]

#: FIRST, a converted Phoebus screen, sets these four channels.
VOLTAGE_1, TUNER_1 = "SR:RF:CAVITY:01:VOLTAGE:SP", "SR:RF:CAVITY:01:TUNER:SP"
VOLTAGE_2, TUNER_2 = "SR:RF:CAVITY:02:VOLTAGE:SP", "SR:RF:CAVITY:02:TUNER:SP"

#: The demo's sample stage: a checkbox on bit 3 of the target, and a push button.
STAGE = "library/end-station/sample-stage"
POSITION = "ES1:MOT:STAGE:01:POSITION:SP"
MOVE = "ES1:MOT:STAGE:01:MOVE:SP"

#: This module's own screen, opened with another corrector than its default one.
CORRECTORS = "library/restore-test/correctors"
MACROS = {"N": "05"}
HCM, VCM = "SR:MAG:HCM:05:CURRENT:SP", "SR:MAG:VCM:05:CURRENT:SP"
#: The demo's simulated target, the only one these tests write to.
SIMULATED = "va"
#: What a write's dialog calls it.
SIMULATED_NAME = "Virtual"
STAGE_PAGE, CORRECTOR_PAGE = "Stage", "Correctors"


# --------------------------------------------------------------------------- #
# The module's own screen
# --------------------------------------------------------------------------- #


def _node(node_id: str, node_type: str, y: int, **props: Any) -> dict[str, Any]:
    box = {"x": 10, "y": y, "width": 200, "height": 28}
    return {"id": node_id, "type": node_type, "props": props, "geometry": box}


def _page(node_id: str, *children: dict[str, Any]) -> dict[str, Any]:
    box = {"x": 0, "y": 30, "width": 400, "height": 170}
    return {
        "id": node_id,
        "type": "group",
        "props": {"layoutMode": "absolute"},
        "geometry": box,
        "children": list(children),
    }


_SIZE = {"width": 400, "height": 200}
_CORRECTORS = {
    "schemaVersion": "1.1",
    "kind": "screen",
    "id": CORRECTORS.partition("/")[2],
    "metadata": {"title": "Restore test", "source": {"type": "native"}, "size": _SIZE},
    "macros": [{"name": "N", "default": "02"}],
    "formulas": [],
    "root": {
        "id": "root",
        "type": "absolute-canvas",
        "props": _SIZE,
        "geometry": {"x": 0, "y": 0, **_SIZE},
        "children": [
            {
                "id": "pages",
                "type": "group",
                "props": {"layoutMode": "absolute", "tabs": [STAGE_PAGE, CORRECTOR_PAGE]},
                "geometry": {"x": 0, "y": 0, **_SIZE},
                "children": [
                    _page(
                        "stage-page",
                        _node("target", "pv-text-input", 10, pv=POSITION, kind="number"),
                    ),
                    _page(
                        "corrector-page",
                        _node(
                            "h",
                            "pv-text-input",
                            10,
                            pv="SR:MAG:HCM:${N}:CURRENT:SP",
                            kind="number",
                        ),
                        _node(
                            "v",
                            "pv-text-input",
                            50,
                            pv="SR:MAG:VCM:${N}:CURRENT:SP",
                            kind="number",
                        ),
                        _node(
                            "move",
                            "pv-button",
                            90,
                            pv=MOVE,
                            buttonType="push",
                            label="Move",
                            pressValue=1,
                        ),
                    ),
                ],
            }
        ],
    },
}

#: The terminal runs in the root of its deployment, which holds the library.
_STORE_SCREEN = """
import pathlib, sys
from osprey.integrations.canopy import LIBRARY_SUBPATH
path = pathlib.Path(LIBRARY_SUBPATH, "screens", sys.argv[1])
assert path.parent.parent.is_dir(), f"no library at {path.parent.parent.absolute()}"
path.parent.mkdir(exist_ok=True)
path.write_text(sys.stdin.read(), encoding="utf-8")
"""


@pytest.fixture(scope="module")
def correctors(demo_stack: DemoStack) -> str:
    """The module's own screen, stored in the library the operator's terminal serves."""
    name = f"{_CORRECTORS['id']}.screen.json"
    _in_container(demo_stack, _STORE_SCREEN, name, stdin=json.dumps(_CORRECTORS))
    return CORRECTORS


# --------------------------------------------------------------------------- #
# What was written
# --------------------------------------------------------------------------- #


def _in_container(stack: DemoStack, script: str, *args: str, stdin: str = "") -> str:
    """Run *script* in the operator's container; return what it printed."""
    command = [RUNTIME, "exec", "-i", stack.web_container, stack.container_python, "-c", script]
    done = subprocess.run(
        [*command, *args], input=stdin, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


#: Prints the audit entries of the login's own CANOPY writes, oldest first, once
#: everything it wrote so far is served.
_AUDIT = """
import json
from osprey.agent_record.contract import Drain
from osprey.mcp_server.session import record_client
answer = record_client().recent_audit(surface="canopy", written_by="self", wait=Drain())
assert answer.available and answer.complete and not answer.more, answer
rows = [item["body"] for item in answer.data]
print(json.dumps([r for r in rows if r.get("subject") == "canopy_write"][::-1]))
"""


def _audit(stack: DemoStack) -> list[dict[str, Any]]:
    return json.loads(_in_container(stack, _AUDIT).splitlines()[-1])


def _writes(rows: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """The channel and value of each write that was let through, in order.

    A write files a ``write_attempt`` record before the machine is asked and one more
    with its outcome. A row that was not allowed is a refusal, which must not occur.
    """
    written = []
    for row in rows:
        assert row["decision"] == "allowed", row
        if row["reason"] == "write_attempt":
            channel = re.search(r"channel=(\S+)", row["detail"])[1]
            assert " confirmed=yes " in row["detail"], row
            written.append((channel, float(json.loads(row["detail"].partition(" value=")[2]))))
    return written


# --------------------------------------------------------------------------- #
# The operator at a screen
# --------------------------------------------------------------------------- #


def _open_writable(operator: Operator) -> None:
    """Open the operator's window, with writes to the simulated target on.

    The operator turns them on in the control-target chip. ``asked`` has every write
    confirmed; the other targets stay off, so nothing here can reach them.
    """
    from playwright.sync_api import expect

    _open_window(operator)
    page = operator.page
    page.locator("#control-target-chip").click()
    asked = page.locator(f'.ctc-position[data-target="{SIMULATED}"][data-position="asked"]')
    expect(asked).to_be_visible(timeout=30_000)
    if asked.get_attribute("aria-checked") != "true":
        asked.click()
        page.locator(".posture-modal-overlay:not([data-closing]) .posture-modal-confirm").click()
    expect(asked).to_have_attribute("aria-checked", "true", timeout=30_000)
    armed = page.locator('.ctc-position[aria-checked="true"]:not([data-position="off"])')
    expect(armed).to_have_count(1)
    page.keyboard.press("Escape")
    expect(asked).to_be_hidden()


def _screen_id(ref: str) -> str:
    return ref.partition("/")[2]


def _raw(record: dict[str, Any], channel: str) -> set[Any]:
    """The values *record* holds for *channel*, one per widget that differs."""
    return {c.get("raw") for w in record["widgets"] for c in w["channels"] if c["name"] == channel}


def _holds(operator: Operator, ref: str, channel: str, value: float) -> None:
    """Wait until the open screen *ref* shows *value* on *channel*."""
    deadline = time.monotonic() + 30
    held: set[Any] = set()
    while time.monotonic() < deadline:
        held = _raw(operator.page_record(_screen_id(ref)), channel)
        if held == {value}:
            return
        time.sleep(0.3)
    raise AssertionError(f"{channel} holds {held}, not {value}")


#: The notice of a write the window refused because its screen had just changed.
_REFUSED = "screen just changed, nothing sent"


def _dialog(operator: Operator) -> Any:
    return operator.canopy.locator('[data-testid="canopy-write-dialog"]:visible')


def _run_ends(operator: Operator, dialog: Any) -> None:
    """Confirm *dialog* and wait for the summary its run ends with."""
    from playwright.sync_api import expect

    expect(dialog.locator(".canopy-write-target")).to_have_text(SIMULATED_NAME)
    toasts = operator.canopy.get_by_test_id("canopy-write-toast")
    # A summary of an earlier run would end the wait below at once.
    expect(toasts).to_have_count(0, timeout=60_000)
    dialog.get_by_test_id("canopy-write-confirm").click()
    expect(toasts).to_have_count(1, timeout=60_000)
    expect(toasts).to_have_attribute("data-outcome", "confirmed")


def _set(operator: Operator, ref: str, channel: str, value: float) -> None:
    """Enter *value* in the text input of *channel*, as an operator does, and confirm it."""
    from playwright.sync_api import expect

    field = operator.canopy.locator(f'[data-pv~="{channel}"] input:visible')
    field.fill(str(value))
    field.press("Enter")
    # For a moment after a screen changed the window sends nothing and says so;
    # the operator then enters the value again.
    refused = operator.canopy.get_by_test_id("canopy-write-toast").filter(has_text=_REFUSED)
    expect(_dialog(operator).or_(refused).first).to_be_visible()
    if refused.count():
        expect(refused).to_have_count(0, timeout=60_000)
        field.fill(str(value))
        field.press("Enter")
    _run_ends(operator, _dialog(operator))
    _holds(operator, ref, channel, value)


def _show_correctors(operator: Operator, page: str) -> str:
    """Open the module's own screen with :data:`MACROS` on *page*; return its tab's key."""
    from playwright.sync_api import expect

    frame = operator.page.locator(CANOPY_FRAME)
    if not frame.is_visible():
        operator.page.click(f'.panel-rail-button[data-panel-id="{CANOPY}"]')
    expect(frame).to_be_visible()
    command = {"cmd": "open", "args": {"ref": CORRECTORS, "macros": MACROS}}
    call = {"name": f"mcp__{CANOPY}__set_workspace", "input": {"commands": [command]}}
    with scripted_agent(operator.stack, [call]):
        events = operator.chat("Open the screen.")
    assert [e for e in events if e.get("type") == "permission_request"] == []
    operator.page_record(_screen_id(CORRECTORS))
    _turn_to(operator, page)
    return f"{CORRECTORS}?N={MACROS['N']}"


def _turn_to(operator: Operator, page: str) -> None:
    operator.canopy.get_by_role("tab", name=page, exact=True).click()
    _on_page(operator, page)


def _on_page(operator: Operator, page: str) -> None:
    from playwright.sync_api import expect

    tab = operator.canopy.get_by_role("tab", name=page, exact=True)
    expect(tab).to_have_attribute("aria-selected", "true", timeout=30_000)


def _log(operator: Operator, tab_key: str) -> str:
    """Log the open screen of *tab_key* and send the draft; return the entry's id."""
    _open_log_menu(operator, tab_key)
    draft = _press(operator, LOG)
    return _send(operator, _draft_holds(operator, draft, 1))


# --------------------------------------------------------------------------- #
# The operator at an entry
# --------------------------------------------------------------------------- #


def _entry_of(operator: Operator, record: dict[str, Any]) -> str:
    """The id of a new entry that holds *record*, sent on the logbook's upload route."""
    file = {
        "name": "screen.json",
        "mimeType": "application/json",
        "buffer": json.dumps(record).encode(),
    }
    url = f"{operator.stack.terminal}/panel/ariel/api/entries/upload"
    form = {"subject": "A logged screen", "details": "Its setpoints", "files": file}
    # What the logbook's page sends with a form.
    headers = {"Origin": operator.stack.origin, FORM_UPLOAD_HEADER: "1"}
    sent = operator.context.request.post(url, multipart=form, headers=headers)
    assert sent.ok, sent.text()
    return sent.json()["entry_id"]


def _card(operator: Operator, entry: str, n: int = 1) -> Any:
    """Open *entry* in the logbook panel; return the section of its record *n*."""
    from playwright.sync_api import expect

    frame = operator.page.locator(ARIEL_FRAME)
    if not frame.count() or not frame.is_visible():
        operator.page.click('.panel-rail-button[data-panel-id="ariel"]')
    expect(frame).to_be_visible(timeout=60_000)
    ariel = operator.page.frame_locator(ARIEL_FRAME)
    expect(ariel.locator("#ariel-list")).to_be_attached(timeout=60_000)
    operator.page.query_selector(ARIEL_FRAME).content_frame().evaluate(
        "(id) => { location.hash = 'sel=' + encodeURIComponent(id); }", entry
    )
    card = ariel.locator(f'[data-screen-record="{n}"]')
    expect(card).to_be_visible(timeout=60_000)
    return card


def _open_restore(operator: Operator, entry: str, n: int = 1) -> Any:
    """Press "Restore setpoints" on record *n*, then the screen's own button; the dialog."""
    from playwright.sync_api import expect

    before = _audit(operator.stack)
    _card(operator, entry, n).locator('[data-record-action="restore"]').click(timeout=60_000)
    # The reader navigates the panel, which may give it a new document.
    operator.canopy = operator.page.wait_for_selector(CANOPY_FRAME).content_frame()
    bar = operator.canopy.locator('[data-testid="canopy-restore-bar"]:visible')
    expect(bar).to_contain_text(f"Setpoints recorded in {n}-{entry}", timeout=60_000)
    bar.get_by_test_id("canopy-restore").click(timeout=60_000)
    dialog = _dialog(operator)
    expect(dialog).to_be_visible(timeout=30_000)
    assert _audit(operator.stack) == before, "a write was sent before the confirm"
    return dialog


def _rows(dialog: Any) -> set[str]:
    """The writes *dialog* offers, each with a checkbox."""
    boxes = dialog.get_by_role("checkbox")
    names = boxes.evaluate_all("(all) => all.map((box) => box.labels[0].textContent)")
    return {name.strip().removeprefix("Write ") for name in names}


def _confirm(operator: Operator, dialog: Any) -> list[tuple[str, float]]:
    """Confirm *dialog*; return every write from then to the end of the run."""
    before = len(_audit(operator.stack))
    _run_ends(operator, dialog)
    return _writes(_audit(operator.stack)[before:])


def _deselect(dialog: Any, row: str) -> None:
    from playwright.sync_api import expect

    # Carbon draws the box in the label, over the input.
    box = dialog.get_by_role("checkbox", name=f"Write {row}", exact=True)
    box.uncheck(force=True)
    expect(box).not_to_be_checked()


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_a_converted_screen_restores_only_the_selected_rows(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_writable(operator)
    _show(operator, FIRST)
    _set(operator, FIRST, VOLTAGE_1, 2.1)
    _set(operator, FIRST, VOLTAGE_2, 2.2)
    entry = _log(operator, FIRST)
    _show(operator, FIRST)
    _set(operator, FIRST, VOLTAGE_1, 2.6)
    _set(operator, FIRST, VOLTAGE_2, 2.7)

    dialog = _open_restore(operator, entry)
    tab = operator.canopy.locator(f'.workspace__screen[data-tab-key="{FIRST}"]')
    expect(tab).to_have_count(1)
    assert _rows(dialog) == {VOLTAGE_1, TUNER_1, VOLTAGE_2, TUNER_2}
    _deselect(dialog, VOLTAGE_2)

    record = json.loads(_record_text(operator, entry, 1))
    (tuner_1,), (tuner_2,) = _raw(record, TUNER_1), _raw(record, TUNER_2)
    # In any order, but each once.
    assert sorted(_confirm(operator, dialog)) == sorted(
        [(VOLTAGE_1, 2.1), (TUNER_1, tuner_1), (TUNER_2, tuner_2)]
    )
    _holds(operator, FIRST, VOLTAGE_1, 2.1)
    _holds(operator, FIRST, VOLTAGE_2, 2.7)


@pytest.mark.parametrize("still_open", [True, False], ids=["tab-open", "tab-closed"])
def test_a_native_screen_comes_back_with_its_macros_and_tab(
    operator: Operator, correctors: str, still_open: bool
) -> None:
    from playwright.sync_api import expect

    _open_writable(operator)
    key = _show_correctors(operator, CORRECTOR_PAGE)
    _set(operator, correctors, HCM, 1.5)
    _set(operator, correctors, VCM, 2.5)
    entry = _log(operator, key)
    recorded = json.loads(_record_text(operator, entry, 1))
    assert recorded["screen"]["macros"] == MACROS
    assert list(recorded["view"]["tabs"].values()) == [1]
    assert _raw(recorded, MOVE), "the push button's channel is not in the record"

    _show_correctors(operator, CORRECTOR_PAGE)
    _set(operator, correctors, HCM, 3.5)
    _set(operator, correctors, VCM, 4.5)
    tab = operator.canopy.locator(f'.workspace__screen[data-tab-key="{key}"]')
    if still_open:
        _turn_to(operator, STAGE_PAGE)
    else:
        strip = operator.canopy.locator(f'[data-tab-key="{key}"]:not(.workspace__screen)')
        strip.get_by_role("button", name=re.compile("^Close ")).click()
        expect(tab).to_have_count(0)

    dialog = _open_restore(operator, entry)
    expect(tab).to_have_count(1)
    _on_page(operator, CORRECTOR_PAGE)
    mounted = operator.page_record(_screen_id(correctors))
    assert mounted["screen"]["macros"] == MACROS
    assert mounted["view"] == recorded["view"]

    assert _rows(dialog) == {HCM, VCM}
    expect(dialog).not_to_contain_text(MOVE)
    _deselect(dialog, HCM)
    assert _confirm(operator, dialog) == [(VCM, 2.5)]
    _holds(operator, correctors, HCM, 3.5)
    _holds(operator, correctors, VCM, 2.5)


def test_a_bit_row_changes_only_its_bit_of_the_present_word(
    operator: Operator, correctors: str
) -> None:
    from playwright.sync_api import expect

    _open_writable(operator)
    # 9 has the bits 0 and 3, so bit 3 is on in the record.
    _show_correctors(operator, STAGE_PAGE)
    _set(operator, correctors, POSITION, 9)
    _show(operator, STAGE)
    _holds(operator, STAGE, POSITION, 9)
    entry = _log(operator, STAGE)
    # 6 has the bits 1 and 2.
    _show_correctors(operator, STAGE_PAGE)
    _set(operator, correctors, POSITION, 6)

    dialog = _open_restore(operator, entry)
    assert _rows(dialog) == {f"{POSITION} bit 3"}
    expect(dialog).not_to_contain_text(MOVE)
    assert _confirm(operator, dialog) == [(POSITION, 14)]
    _holds(operator, STAGE, POSITION, 14)


def _stored() -> dict[str, Any]:
    return json.loads(LANDING_B.read_text(encoding="utf-8"))


def test_a_record_of_an_earlier_release_restores(operator: Operator) -> None:
    stored = _stored()
    expected = {}
    for channel in (VOLTAGE_1, TUNER_1, VOLTAGE_2, TUNER_2):
        (expected[channel],) = _raw(stored, channel)

    _open_writable(operator)
    _show(operator, FIRST)
    _set(operator, FIRST, VOLTAGE_1, 2.9)
    entry = _entry_of(operator, stored)
    dialog = _open_restore(operator, entry)
    assert _rows(dialog) == set(expected)
    assert sorted(_confirm(operator, dialog)) == sorted(expected.items())
    _holds(operator, FIRST, VOLTAGE_1, expected[VOLTAGE_1])


def test_a_channel_the_screen_does_not_have_is_not_offered(operator: Operator) -> None:
    from playwright.sync_api import expect

    foreign = "SR:MAG:HCM:01:CURRENT:SP"
    record = _stored()
    renamed = 0
    for widget in record["widgets"]:
        for channel in widget["channels"]:
            if channel["name"] == VOLTAGE_1:
                channel["name"] = foreign
                renamed += 1
    assert renamed

    _open_writable(operator)
    entry = _entry_of(operator, record)
    dialog = _open_restore(operator, entry)
    assert _rows(dialog) == {TUNER_1, VOLTAGE_2, TUNER_2}
    refused = dialog.get_by_test_id("canopy-write-not-restorable")
    expect(refused).to_have_count(1)
    expect(refused).to_contain_text(foreign)
    expect(refused).to_contain_text("No control on this screen")
    assert {channel for channel, _ in _confirm(operator, dialog)} == {TUNER_1, VOLTAGE_2, TUNER_2}


def test_a_record_of_another_target_is_refused(operator: Operator) -> None:
    from playwright.sync_api import expect

    record = copy.deepcopy(_stored())
    record["target"] = {"label": "Elsewhere", "binding": "elsewhere@0"}
    _open_window(operator)
    entry = _entry_of(operator, record)

    card = _card(operator, entry)
    expect(card).to_contain_text("Recorded on Elsewhere, not the current control target")
    expect(card.locator('[data-record-action="reopen"]')).to_have_count(1)
    expect(card.locator('[data-record-action="restore"]')).to_have_count(0)
    # The host refuses the values too, whoever asks for them.
    url = f"{operator.stack.terminal}/panel/canopy/record-restore/1-{entry}"
    answer = operator.context.request.get(url)
    assert answer.ok, answer.text()
    assert answer.json()["refused"] == "other_target"
    assert "values" not in answer.json()


#: One chat turn that allows the calls the operator is asked about.
_ALLOWING_CHAT_JS = """
async ({prompt, chat_id}) => {
  const post = (path, body) => fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'Accept': 'text/event-stream'},
    body: JSON.stringify(body),
  });
  const response = await post('api/chat?stream=true', {prompt, chat_id});
  if (!response.ok) return {error: await response.text(), asked: []};
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const asked = [];
  let buffer = '';
  for (;;) {
    const {value, done} = await reader.read();
    if (done) return {error: 'the turn ended without a result', asked};
    buffer += decoder.decode(value, {stream: true});
    const lines = buffer.split('\\n');
    buffer = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      let event;
      try { event = JSON.parse(line.slice(5)); } catch { continue; }
      if (event.type === 'permission_request') {
        asked.push(event.tool_name_raw);
        await post(`api/chat/${chat_id}/permission`, {request_id: event.request_id, allow: true});
      }
      if (event.type === 'result') {
        await reader.cancel();
        return {error: null, asked};
      }
    }
  }
}
"""


def test_a_record_the_agent_attached_offers_the_same_restore(operator: Operator) -> None:
    _open_writable(operator)
    _show(operator, FIRST)
    _set(operator, FIRST, VOLTAGE_1, 2.3)
    shot = {"name": f"mcp__{CANOPY}__screenshot", "input": {"id": FIRST}}
    with scripted_agent(operator.stack, [shot]) as run:
        events = operator.chat("Take a picture of the screen.")
    assert [e for e in events if e.get("type") == "permission_request"] == []
    (call,) = run.calls
    capture = next(o["capture"] for o in call.objects() if "recordBytes" in o)

    create = {
        "name": "mcp__ariel__entry_create",
        "input": {
            "subject": "The RF screen",
            "details": "Its present state",
            "file_paths": [capture["record_path"], capture["image_path"]],
        },
    }
    with scripted_agent(operator.stack, [create]) as run:
        turn = operator.driver.evaluate(
            _ALLOWING_CHAT_JS, {"prompt": "Log the screen.", "chat_id": str(uuid.uuid4())}
        )
    assert turn == {"error": None, "asked": [create["name"]]}
    (call,) = run.calls
    (answer,) = call.objects()
    draft = json.loads(answer["result"])["draft_id"]
    entry = _send(operator, _draft_holds(operator, draft, 1))
    recorded = json.loads(_record_text(operator, entry, 1))
    assert recorded["origin"] != "window"

    _show(operator, FIRST)
    _set(operator, FIRST, VOLTAGE_1, 2.8)
    dialog = _open_restore(operator, entry)
    assert _rows(dialog) == {VOLTAGE_1, TUNER_1, VOLTAGE_2, TUNER_2}
    for row in (TUNER_1, VOLTAGE_2, TUNER_2):
        _deselect(dialog, row)
    assert _confirm(operator, dialog) == [(VOLTAGE_1, 2.3)]


def test_two_records_of_one_entry_each_restore_their_own_screen(operator: Operator) -> None:
    from playwright.sync_api import expect

    _open_writable(operator)
    _show(operator, FIRST)
    assert _open_log_menu(operator, FIRST) is None
    draft = _press(operator, LOG)
    _draft_holds(operator, draft, 1)
    _show(operator, SECOND)
    assert _open_log_menu(operator, SECOND) == draft
    assert _press(operator, ADD) == draft
    entry = _send(operator, _draft_holds(operator, draft, 2))

    offered = []
    for n, ref in ((1, FIRST), (2, SECOND)):
        dialog = _open_restore(operator, entry, n)
        shown = operator.canopy.locator(".workspace__screen:visible")
        expect(shown).to_have_attribute("data-tab-key", ref)
        record = json.loads(_record_text(operator, entry, n))
        assert record["screen"]["id"] == _screen_id(ref)
        assert _rows(dialog) == {
            c["name"] for w in record["widgets"] for c in w["channels"] if c["write"] == "setpoint"
        }
        offered.append(_rows(dialog))
        dialog.get_by_test_id("canopy-write-decline").click()
        expect(dialog).to_have_count(0)
    assert offered[0] and offered[1] and not offered[0] & offered[1]
