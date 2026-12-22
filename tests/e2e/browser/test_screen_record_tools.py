"""The agent's screen-record tools against the real viewer of a deployed demo stack.

The operator's agent, scripted, reads two demo screens the way it is told to: the
screenshot with its inline record, then the held capture page by page to its end.
For a native screen and a converted Phoebus screen, both records agree with what
the operator's page mounts for the same screen, the paged record is the capture
file byte for byte as received, a record above the inline bound arrives cut with
the screenshot and whole in pages, the Phoebus record names its source file, and
no record holds a write-password hash.

The agent's window read, with the operator's page showing a screen, returns that
screen's record without a permission prompt and leaves one activity row; with no
page open it is told so, and the row says that too.

The stack, the operator and the scripted agent are this directory's shared
fixtures (``conftest.py``). The module runs off the hosted CI lanes
(``E2E_OFF_CI`` in ``scripts/repo_checks.py``), under ``-p no_skips``.

CONTAINER SAFETY: see ``conftest.py``; nothing here starts or removes a container.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from tests.e2e.browser.conftest import (
    CANOPY,
    RECORD_TOOL,
    DemoStack,
    Operator,
    ToolCall,
    container_file,
    scripted_agent,
)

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
#: The bound of every record returned inline and of every reply of the record tool.
INLINE_BYTES = 16_384
SCREENSHOT = f"mcp__{CANOPY}__screenshot"
SET_WORKSPACE = f"mcp__{CANOPY}__set_workspace"

NATIVE = "library/facility/overview"
PHOEBUS = "library/storage-ring/rf-phoebus/storage-ring-rf"
PHOEBUS_SOURCE = "storage-ring/rf-phoebus/storage-ring-rf.bob"

#: What a password hash looks like in text: bcrypt, argon2, pbkdf2, a tagged
#: SHA digest, or a bare 256-bit hex digest.
_HASH = re.compile(r"\$2[aby]\$\d\d\$|\$argon2|pbkdf2|sha(?:256|512)[:$]|\b[0-9a-f]{64}\b", re.I)


def _screen_id(ref: str) -> str:
    return ref.removeprefix("library/")


def _open(ref: str) -> dict[str, Any]:
    return {"name": SET_WORKSPACE, "input": {"commands": [{"cmd": "open", "args": {"ref": ref}}]}}


def _no_prompt(events: list[dict[str, Any]]) -> None:
    prompts = [e for e in events if e.get("type") == "permission_request"]
    assert prompts == [], f"the turn asked the operator: {prompts}"
    assert any(e.get("type") == "result" for e in events), f"the turn did not end: {events}"


def _show(operator: Operator, stack: DemoStack, ref: str) -> dict[str, Any]:
    """Open *ref* in the operator's window by the agent; return what the page mounts."""
    with scripted_agent(stack, [_open(ref)]):
        _no_prompt(operator.chat("Open the screen."))
    return operator.page_record(_screen_id(ref))


def _assemble(calls: Iterable[ToolCall]) -> tuple[dict[str, Any], list[str]]:
    """The record and the channel names, put back together from the capture's pages."""
    header: dict[str, Any] | None = None
    parts: dict[str, list[Any]] = {"channels": [], "widgets": [], "writes": []}
    pieces: list[str] = []
    for call in calls:
        assert call.name in (RECORD_TOOL, SCREENSHOT), call.name
        replies = call.objects()
        if "capture" not in call.input:
            header = next((r["header"] for r in replies if r.get("header")), header)
            continue
        (reply,) = replies
        part = reply["part"]
        if "chunk" in reply:
            pieces.append(reply["text"])
            if reply["chunk"] + 1 < reply["chunks"]:
                continue
            value, pieces = json.loads("".join(pieces)), []
            if part == "header":
                header = value
            else:
                parts[part].append(value)
        elif part == "header":
            header = reply["header"]
        else:
            parts[part].extend(reply["items"])
    assert header is not None, "no page carried the header"
    assert pieces == [], "a chunked item was left unfinished"
    assert len(parts["widgets"]) == header["widgetCount"]
    assert len(parts["writes"]) == header["writeCount"]
    assert len(parts["channels"]) == header["channelCount"]
    counts = ("widgetCount", "writeCount", "channelCount")
    record = {k: v for k, v in header.items() if k not in counts}
    record["widgets"], record["writes"] = parts["widgets"], parts["writes"]
    return record, parts["channels"]


def _widget_keys(record: dict[str, Any]) -> set[str]:
    return {widget["key"] for widget in record["widgets"]}


def _channel_names(record: dict[str, Any]) -> set[str]:
    return {channel["name"] for widget in record["widgets"] for channel in widget["channels"]}


def _keys(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _holds_no_password_hash(text: str) -> None:
    record = json.loads(text)
    named = [key for key in _keys(record) if re.search(r"password|hash", key, re.I)]
    assert named == [], f"the record names password fields: {named}"
    # ``screen.rev`` is the screen file's content revision, a digest by design.
    if isinstance(record, dict) and isinstance(record.get("screen"), dict):
        record["screen"] = {**record["screen"], "rev": None}
    found = _HASH.search(json.dumps(record))
    assert found is None, f"the record holds what looks like a hash: {found and found.group()}"


def _valid(record: dict[str, Any]) -> None:
    jsonschema.Draft202012Validator(SCHEMA).validate(record)


@pytest.mark.parametrize(
    ("ref", "source", "above_bound"),
    [
        pytest.param(NATIVE, None, True, id="native"),
        pytest.param(PHOEBUS, PHOEBUS_SOURCE, None, id="phoebus"),
    ],
)
def test_the_screenshot_record_and_its_pages_agree_with_the_page(
    demo_stack: DemoStack,
    operator: Operator,
    ref: str,
    source: str | None,
    above_bound: bool | None,
) -> None:
    operator.open_screens()
    mounted = _show(operator, demo_stack, ref)

    with scripted_agent(demo_stack, [{"name": SCREENSHOT, "input": {"id": ref}}], page=True) as run:
        _no_prompt(operator.chat("Take a picture of the screen and read its record."))

    shot, *pages = run.calls
    assert shot.name == SCREENSHOT and shot.image, shot
    inline = next((t for t in shot.texts if '"canopy-screen-record"' in t), None)
    assert inline is not None, f"the screenshot carried no record: {[t[:400] for t in shot.texts]}"
    info = next(o for o in shot.objects() if "recordBytes" in o)
    full_bytes = container_file(demo_stack, info["capture"]["record_path"])
    full = json.loads(full_bytes)
    assert len(full_bytes) == info["recordBytes"]

    record, channels = _assemble(pages)
    assert record == full, "the pages do not add up to the capture"
    _valid(full)
    _valid(json.loads(inline))

    assert full["screen"]["category"] == "library"
    assert full["screen"]["id"] == _screen_id(ref)
    assert _widget_keys(full) == _widget_keys(mounted)
    assert _channel_names(full) == set(channels) == _channel_names(mounted)

    if len(full_bytes) > INLINE_BYTES:
        cut = json.loads(inline)
        assert len(inline.encode("utf-8")) <= INLINE_BYTES
        assert cut["truncated"] is not None and cut["truncated"]["maxBytes"] == INLINE_BYTES
        assert _widget_keys(cut) <= _widget_keys(full)
        assert full["truncated"] is None
    else:
        assert inline == full_bytes.decode("utf-8")
    if above_bound:
        assert len(full_bytes) > INLINE_BYTES, f"{ref} no longer exceeds the inline bound"
    if source is not None:
        assert (full["screen"]["source"] or {}).get("sourceFile") == source

    for text in (inline, full_bytes.decode("utf-8"), json.dumps(mounted)):
        _holds_no_password_hash(text)


def test_the_window_read_returns_the_open_screen_without_a_prompt(
    demo_stack: DemoStack, operator: Operator
) -> None:
    operator.open_screens()
    mounted = _show(operator, demo_stack, PHOEBUS)
    before = len(operator.record_rows())

    with scripted_agent(demo_stack, [{"name": RECORD_TOOL, "input": {}}], page=True) as run:
        _no_prompt(operator.chat("What does the open screen show?"))

    first = run.calls[0].objects()[0]
    assert first["available"] is True, first
    record, channels = _assemble(run.calls)
    _valid(record)
    assert record["origin"] == "window"
    assert record["screen"]["id"] == _screen_id(PHOEBUS)
    assert record["screen"]["source"]["sourceFile"] == PHOEBUS_SOURCE
    assert _widget_keys(record) == _widget_keys(mounted)
    assert set(channels) == _channel_names(mounted)
    _holds_no_password_hash(json.dumps(record))

    rows = operator.record_rows()
    assert len(rows) == before + 1, rows[: len(rows) - before]
    assert rows[0]["status"] == "read", rows[0]
    assert rows[0]["screen"]["id"] == _screen_id(PHOEBUS), rows[0]


def test_with_no_screen_open_the_window_read_says_so(
    demo_stack: DemoStack, operator: Operator
) -> None:
    before = len(operator.record_rows())

    with scripted_agent(demo_stack, [{"name": RECORD_TOOL, "input": {}}]) as run:
        _no_prompt(operator.chat("What does the open screen show?"))

    (call,) = run.calls
    assert call.objects() == [{"available": False, "reason": "no_window"}]
    rows = operator.record_rows()
    assert len(rows) == before + 1, rows[: len(rows) - before]
    assert rows[0]["status"] == "unavailable" and rows[0]["reason"] == "no_window", rows[0]
