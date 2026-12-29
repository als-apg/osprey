"""A ``channel_unreachable`` envelope says when the directory does not list the name.

A name that does not answer is either a channel that is down or a name that is
not a channel. The active target's channel directory tells the two apart, so the
envelope asks it: a listed name reads as before; an unlisted one is stated as
unlisted and offered the listed names that end with it.
"""

from __future__ import annotations

from typing import Any

import pytest

from osprey.mcp_server.control_system import server_context
from osprey.mcp_server.control_system.error_handling import (
    LOOK_IT_UP,
    connector_error_handler,
)
from osprey.mcp_server.control_system.server_context import MCPServerConfig
from osprey.services.channel_directory.service import Listing
from osprey_connectors.errors import ChannelUnreachableError
from tests.mcp_server.conftest import assert_raises_error

LABEL = "Rehearsal — nothing moves"
CHANNEL = "SR:BPM1:X"
REPORT = (
    f"Report that {CHANNEL} did not answer and that whether the {LABEL} is answering is unmeasured."
)


class _Manager:
    def active_target(self) -> str:
        return "va"

    def display_metadata(self) -> dict[str, dict]:
        return {"va": {"label": LABEL}}


class _Directory:
    """The directory service's two reads the envelope makes."""

    def __init__(self, answer: Any, target: str = "va") -> None:
        self._answer = answer
        self._target = target
        self.asked: list[tuple[str, int]] = []

    async def target(self) -> str:
        return self._target

    async def listing(self, name: str, *, limit: int) -> Any:
        self.asked.append((name, limit))
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer


class _Context:
    def __init__(self, directory: _Directory) -> None:
        self.config = MCPServerConfig(raw={"control_system": {"type": "mock"}})
        self.connector_hosts = _Manager()
        self.channel_directory = directory


def _serve(monkeypatch: pytest.MonkeyPatch, answer: Any, target: str = "va") -> _Directory:
    directory = _Directory(answer, target)
    context = _Context(directory)
    monkeypatch.setattr(server_context, "get_server_context", lambda: context)
    return directory


async def _envelope(tool: str = "channel_read", connector_name: str = "control_system") -> dict:
    with assert_raises_error(error_type="channel_unreachable") as captured:
        async with connector_error_handler(tool, connector_name=connector_name):
            raise ChannelUnreachableError(CHANNEL, f"{CHANNEL} timed out")
    return captured["envelope"]


async def _unasked() -> dict:
    """The envelope of the same failure with no directory to ask."""
    with pytest.MonkeyPatch.context() as patch:
        _serve(patch, None)
        return await _envelope()


async def test_a_listed_name_reads_as_before(monkeypatch):
    plain = await _unasked()
    directory = _serve(monkeypatch, Listing(listed=True))

    envelope = await _envelope()

    assert directory.asked == [(CHANNEL, 5)]
    assert envelope["error_message"] == plain["error_message"]
    assert envelope["suggestions"] == plain["suggestions"] == [REPORT]
    assert envelope["details"] == plain["details"]


async def test_an_unlisted_name_is_stated_and_offered_the_names_ending_with_it(monkeypatch):
    plain = await _unasked()
    ending = ("A:SR:BPM1:X", "B:SR:BPM1:X")
    _serve(monkeypatch, Listing(listed=False, ending=ending))

    envelope = await _envelope()

    assert envelope["error_message"] == (
        f"{plain['error_message']} The channel directory of the active target does not list "
        f"{CHANNEL}. Listed names ending with it: A:SR:BPM1:X, B:SR:BPM1:X."
    )
    assert envelope["suggestions"] == [
        "If one of the listed names is the channel meant, use that name.",
        REPORT,
    ]
    assert envelope["details"]["channel_directory"] == {
        "listed": False,
        "names_ending_with_it": list(ending),
        "more": False,
    }


async def test_an_unlisted_name_nothing_ends_with_is_offered_nothing(monkeypatch):
    plain = await _unasked()
    _serve(monkeypatch, Listing(listed=False))

    envelope = await _envelope()

    assert envelope["error_message"] == (
        f"{plain['error_message']} The channel directory of the active target does not list "
        f"{CHANNEL}, and no listed name ends with it."
    )
    assert envelope["suggestions"] == [LOOK_IT_UP, REPORT]
    assert envelope["details"]["channel_directory"] == {
        "listed": False,
        "names_ending_with_it": [],
        "more": False,
    }


async def test_names_past_the_cap_are_counted_as_more(monkeypatch):
    ending = tuple(f"{prefix}:SR:BPM1:X" for prefix in "ABCDE")
    _serve(monkeypatch, Listing(listed=False, ending=ending, more=True))

    envelope = await _envelope()

    assert envelope["error_message"].endswith(
        f"Listed names ending with it, the first 5: {', '.join(ending)}."
    )
    assert envelope["details"]["channel_directory"]["more"] is True


@pytest.mark.parametrize("tool", ["channel_write", "channel_monitor"])
async def test_every_tool_of_the_control_system_shares_the_statement(monkeypatch, tool):
    _serve(monkeypatch, Listing(listed=False))

    envelope = await _envelope(tool)

    assert f"does not list {CHANNEL}" in envelope["error_message"]


@pytest.mark.parametrize(
    "answer", [None, RuntimeError("directory broke")], ids=["cannot-say", "raises"]
)
async def test_a_directory_that_cannot_say_claims_nothing(monkeypatch, answer):
    plain = await _unasked()
    _serve(monkeypatch, answer)

    envelope = await _envelope()

    assert envelope == plain
    assert "channel_directory" not in envelope["details"]


async def test_a_directory_on_another_target_is_not_asked(monkeypatch):
    directory = _serve(monkeypatch, Listing(listed=False), target="live")

    envelope = await _envelope()

    assert directory.asked == []
    assert "channel_directory" not in envelope["details"]


async def test_the_archiver_asks_no_directory(monkeypatch):
    directory = _serve(monkeypatch, Listing(listed=False))

    envelope = await _envelope(connector_name="archiver")

    assert directory.asked == []
    assert "channel_directory" not in envelope["details"]
