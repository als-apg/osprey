"""The ``entry_open`` MCP tool: show an entry, and optionally a picture, in the ARIEL panel.

Runs against the keyset harness: one entry with a viewable PNG and a skipped
PDF, plus an entry with no attachments. The web terminal is never reached; the
panel open request is captured at the op helper, ``panel_op``.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from osprey.services.ariel_search.attachments import attachment_id_for
from tests.mcp_server.ariel.conftest import (
    KEYSET_ENTRY_ID,
    KEYSET_SECOND_ENTRY_ID,
    get_tool_fn,
    keyset_entries,
)
from tests.mcp_server.conftest import assert_raises_error

_PNG, _PDF = keyset_entries()[0]["attachments"]
PNG_ID = attachment_id_for(KEYSET_ENTRY_ID, _PNG)
PDF_ID = attachment_id_for(KEYSET_ENTRY_ID, _PDF)


#: What ``panel_op`` returns when the dock client applied the open.
APPLIED = {"ok": True, "status": 200, "layout": None, "popouts": [], "rev": 1}


async def _open(**kwargs):
    from osprey.mcp_server.ariel.tools.entry import entry_open

    with patch("osprey.mcp_server.http.panel_op", return_value=APPLIED) as focus:
        raw = await get_tool_fn(entry_open)(**kwargs)
    return json.loads(raw), focus


@pytest.fixture(autouse=True)
def _panel_base(monkeypatch):
    monkeypatch.delenv("ARIEL_WEB_URL", raising=False)


async def test_opens_the_entry_and_focuses_the_panel(keyset_harness):  # noqa: ARG001
    result, focus = await _open(entry_id=KEYSET_SECOND_ENTRY_ID, attachment_id=None)

    url = f"/panel/ariel/#sel={KEYSET_SECOND_ENTRY_ID}"
    assert result["url"] == url
    assert result["opened"] == "entry"
    assert result["entry_id"] == KEYSET_SECOND_ENTRY_ID
    assert result["attachment_id"] is None
    assert url in result["message"]
    focus.assert_called_once_with("open", {"member": "ariel", "url": url})


async def test_opens_a_viewable_picture_enlarged(keyset_harness):  # noqa: ARG001
    result, focus = await _open(entry_id=KEYSET_ENTRY_ID, attachment_id=PNG_ID)

    url = f"/panel/ariel/#sel={KEYSET_ENTRY_ID}&att={PNG_ID}"
    assert result["url"] == url
    assert result["opened"] == "entry_and_picture"
    assert result["attachment_id"] == PNG_ID
    focus.assert_called_once_with("open", {"member": "ariel", "url": url})


async def test_opened_without_a_picture_the_result_names_the_viewable_ones(keyset_harness):  # noqa: ARG001
    """A call that left out the picture under discussion learns its id, and can repeat."""
    result, _ = await _open(entry_id=KEYSET_ENTRY_ID, attachment_id=None)

    assert result["opened"] == "entry"
    assert [p["attachment_id"] for p in result["pictures"]] == [PNG_ID]
    assert PNG_ID in result["message"]
    assert PDF_ID not in result["message"]
    assert "call entry_open again" in result["message"]


async def test_an_entry_with_no_pictures_carries_no_repeat_hint(keyset_harness):  # noqa: ARG001
    result, _ = await _open(entry_id=KEYSET_SECOND_ENTRY_ID, attachment_id=None)

    assert result["pictures"] == []
    assert "entry_open again" not in result["message"]


async def test_opened_with_its_picture_the_result_carries_no_repeat_hint(keyset_harness):  # noqa: ARG001
    result, _ = await _open(entry_id=KEYSET_ENTRY_ID, attachment_id=PNG_ID)

    assert [p["attachment_id"] for p in result["pictures"]] == [PNG_ID]
    assert "entry_open again" not in result["message"]


async def test_the_attachment_id_is_required_and_nullable():
    """Every call decides on the picture: an id, or null when none came up."""
    from osprey.mcp_server.ariel.server import mcp

    schema = (await mcp.get_tool("entry_open")).parameters
    assert set(schema["required"]) == {"entry_id", "attachment_id"}
    kinds = {branch.get("type") for branch in schema["properties"]["attachment_id"]["anyOf"]}
    assert kinds == {"string", "null"}


async def test_a_picture_that_is_not_viewable_opens_the_entry_only(keyset_harness):  # noqa: ARG001
    result, focus = await _open(entry_id=KEYSET_ENTRY_ID, attachment_id=PDF_ID)

    url = f"/panel/ariel/#sel={KEYSET_ENTRY_ID}"
    assert result["url"] == url
    assert result["opened"] == "entry"
    assert "not viewable" in result["message"]
    focus.assert_called_once_with("open", {"member": "ariel", "url": url})


async def test_the_entry_id_is_url_encoded(keyset_harness, monkeypatch):
    odd = "elog/42 #1&x=2"
    entry = {**keyset_entries()[1], "entry_id": odd}

    async def get_entry(entry_id):
        return entry if entry_id == odd else None

    monkeypatch.setattr(keyset_harness.repository, "get_entry", get_entry)
    result, _ = await _open(entry_id=odd, attachment_id=None)

    assert result["url"] == "/panel/ariel/#sel=elog%2F42%20%231%26x%3D2"


async def test_ariel_web_url_sets_the_base(keyset_harness, monkeypatch):  # noqa: ARG001
    monkeypatch.setenv("ARIEL_WEB_URL", "https://ariel.example")
    result, _ = await _open(entry_id=KEYSET_SECOND_ENTRY_ID, attachment_id=None)

    assert result["url"] == f"https://ariel.example/#sel={KEYSET_SECOND_ENTRY_ID}"


@pytest.mark.parametrize("attachment", [None, PNG_ID])
async def test_the_url_is_admitted_as_a_navigation_of_the_ariel_panel(keyset_harness, attachment):  # noqa: ARG001
    """The host's panel-navigate guard admits the built URL for ARIEL's mount, unchanged."""
    from osprey.interfaces.panel_urls import member_navigation_url

    result, _ = await _open(entry_id=KEYSET_ENTRY_ID, attachment_id=attachment)

    admitted, refusal = member_navigation_url(result["url"], mount="/panel/ariel", upstream=None)
    assert refusal is None
    assert admitted == result["url"]


async def test_without_a_web_terminal_the_result_carries_the_address_for_the_operator(
    keyset_harness,  # noqa: ARG001
):
    """``panel_op`` failing is not an error: the address goes to the operator."""
    from osprey.mcp_server.ariel.tools.entry import entry_open

    with patch("osprey.mcp_server.http.panel_op", side_effect=OSError("refused")):
        result = json.loads(
            await get_tool_fn(entry_open)(entry_id=KEYSET_SECOND_ENTRY_ID, attachment_id=None)
        )

    assert result["operator_link"] == f"/panel/ariel/#sel={KEYSET_SECOND_ENTRY_ID}"


async def test_an_applied_open_says_the_logbook_panel_shows_the_entry(keyset_harness):  # noqa: ARG001
    result, _ = await _open(entry_id=KEYSET_SECOND_ENTRY_ID, attachment_id=None)

    assert result["shown"] is True
    assert "status" not in result
    assert result["message"].startswith(f"The Logbook panel shows entry {KEYSET_SECOND_ENTRY_ID}.")
    assert "ARIEL" not in result["message"]


_UNCONFIRMED = [
    pytest.param(
        {
            "return_value": {
                "ok": False,
                "status": 409,
                "reason": "no_dock_client",
                "detail": "no dock client is showing the workspace",
            }
        },
        "no_dock_client",
        id="refused",
    ),
    pytest.param(
        {
            "return_value": {
                "ok": False,
                "status": None,
                "reason": "no_web_terminal",
                "detail": "Web Terminal is not running.",
            }
        },
        "no_web_terminal",
        id="no-web-terminal",
    ),
    pytest.param({"side_effect": OSError("connection refused")}, "error", id="raised"),
    pytest.param({"return_value": None}, "unconfirmed", id="no-answer"),
]


@pytest.mark.parametrize(("op", "reason"), _UNCONFIRMED)
async def test_an_unconfirmed_open_never_claims_the_entry_is_on_screen(
    keyset_harness,  # noqa: ARG001
    caplog,
    op,
    reason,
):
    """The tool reports what happened: an op the dock did not confirm is ``not_shown``."""
    from osprey.mcp_server.ariel.tools.entry import entry_open

    url = f"/panel/ariel/#sel={KEYSET_SECOND_ENTRY_ID}"
    with caplog.at_level("WARNING"), patch("osprey.mcp_server.http.panel_op", **op):
        result = json.loads(
            await get_tool_fn(entry_open)(entry_id=KEYSET_SECOND_ENTRY_ID, attachment_id=None)
        )

    assert result["shown"] is False
    assert result["status"] == "not_shown"
    assert result["reason"] == reason
    assert result["operator_link"] == url
    assert "url" not in result
    assert "shows entry" not in result["message"]
    assert "not on screen" in result["message"]
    assert "calls entry_open again" in result["message"]
    assert url not in result["message"]
    assert "open_panel" not in result["message"]
    assert any("Logbook panel" in r.getMessage() for r in caplog.records), caplog.text


async def test_unknown_entry_is_not_found(keyset_harness):  # noqa: ARG001
    from osprey.mcp_server.ariel.tools.entry import entry_open

    with (
        patch("osprey.mcp_server.http.panel_op") as focus,
        assert_raises_error(error_type="not_found"),
    ):
        await get_tool_fn(entry_open)(entry_id="no-such-entry", attachment_id=None)
    focus.assert_not_called()


async def test_an_attachment_of_another_entry_is_not_found(keyset_harness):  # noqa: ARG001
    from osprey.mcp_server.ariel.tools.entry import entry_open

    with (
        patch("osprey.mcp_server.http.panel_op") as focus,
        assert_raises_error(error_type="not_found"),
    ):
        await get_tool_fn(entry_open)(entry_id=KEYSET_SECOND_ENTRY_ID, attachment_id=PNG_ID)
    focus.assert_not_called()


@pytest.mark.parametrize("bad_id", ["", "att-xyz", "../att-0123456789ab", "<script>"])
async def test_malformed_attachment_id_is_validation_error_without_echo(keyset_harness, bad_id):  # noqa: ARG001
    from osprey.mcp_server.ariel.tools.entry import entry_open

    with assert_raises_error(error_type="validation_error") as ctx:
        await get_tool_fn(entry_open)(entry_id=KEYSET_ENTRY_ID, attachment_id=bad_id)
    if bad_id:
        assert bad_id not in json.dumps(ctx["envelope"])


@pytest.mark.parametrize("bad_entry", ["", "   "])
async def test_missing_entry_id_is_validation_error(keyset_harness, bad_entry):  # noqa: ARG001
    from osprey.mcp_server.ariel.tools.entry import entry_open

    with assert_raises_error(error_type="validation_error"):
        await get_tool_fn(entry_open)(entry_id=bad_entry, attachment_id=None)


@pytest.mark.parametrize("keyset_harness", [{"view_enabled": False}], indirect=True)
async def test_view_off_still_opens_a_picture_in_the_panel(keyset_harness):  # noqa: ARG001
    """The switch governs what reaches the model; the panel shows pictures either way."""
    result, _ = await _open(entry_id=KEYSET_ENTRY_ID, attachment_id=PNG_ID)

    assert result["opened"] == "entry_and_picture"


def test_registered_allowed_and_offered_to_the_main_agent():
    import inspect

    from osprey.cli.templates.claude_code import (
        _ARIEL_TOOLS_THE_MAIN_AGENT_MAY_CALL,
        _ariel_read_tools,
    )
    from osprey.mcp_server.ariel import server
    from osprey.registry.mcp import FRAMEWORK_SERVERS

    assert "entry," in inspect.getsource(server.create_server)
    assert "entry_open" in FRAMEWORK_SERVERS["ariel"].permissions_allow
    assert "entry_open" not in FRAMEWORK_SERVERS["ariel"].permissions_ask
    assert "entry_open" in _ARIEL_TOOLS_THE_MAIN_AGENT_MAY_CALL
    assert "entry_open" not in _ariel_read_tools({})


def test_the_description_asks_for_the_picture_under_discussion():
    from osprey.mcp_server.ariel.tools.entry import entry_open

    description = " ".join(
        (getattr(entry_open, "description", None) or get_tool_fn(entry_open).__doc__).split()
    )
    assert (
        "The `attachment_id` of this entry's picture whenever this conversation holds one "
        "(a picture viewed, or one a subagent's reply listed next to the entry id), even when "
        "the operator asks only for the entry; null only when no picture of this entry came up."
    ) in description
