"""The chat's queue: what happens to a message sent while a turn runs.

Driven through the real ``OperatorSession`` on the scripted SDK client the
browser lane uses (``_chat_server._FakeSDKClient``), which holds a prompt
written mid-response the way the CLI does: it is taken in after a tool call
ends, or answered in a response of its own when none follows.
"""

from __future__ import annotations

import asyncio

import pytest

from osprey.interfaces.web_terminal import chat_queue_store
from osprey.interfaces.web_terminal.operator_session import (
    QUEUE_HELD,
    QUEUE_WAITING,
    OperatorSession,
)
from tests._live import async_wait_until
from tests.interfaces.web_terminal import _chat_server as fake
from tests.interfaces.web_terminal._fakes import sdk_seam, start_turn, started_session, unnumbered

_WRITE = "mcp__controls__channel_write"
_KEY = "aaaaaaaa-1111-2222-3333-444444444444"


@pytest.fixture(autouse=True)
def _fresh_fake():
    fake._reset_fake_state()
    yield
    fake._reset_fake_state()


async def _until(probe, what: str):
    return await async_wait_until(probe, timeout=3.0, interval=0.01, what=what)


def _types(frames) -> list[str]:
    return [frame["type"] for frame in frames]


def _drain(feed: asyncio.Queue) -> list[dict]:
    frames = []
    while not feed.empty():
        frames.append(unnumbered(feed.get_nowait()))
    return frames


def _says(frames, text: str) -> int:
    """Where *frames* carry the agent's text *text*."""
    return next(
        index
        for index, frame in enumerate(frames)
        if frame["type"] == "text" and frame.get("content") == text
    )


async def _in_turn(session: OperatorSession, plan: list[tuple], prompt: str = "go"):
    """Start *prompt*'s turn and wait until the agent has it."""
    fake.PLANS[prompt] = plan
    task, frames = start_turn(session, prompt)
    await _until(lambda: fake.DELIVERED_PROMPTS == [prompt], "the agent to take the prompt in")
    return task, frames


class TestDelivery:
    async def test_a_queued_message_reaches_the_agent_after_the_running_tool_call(self):
        plan = [("tool_use", "Bash"), ("gate",), ("text", "done"), ("result",)]
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            task, frames = await _in_turn(session, plan)

            item = await session.enqueue("also check the BPMs")

            assert item["state"] == QUEUE_WAITING
            assert session.queued == [item]
            # Written to the agent process, not yet taken in by the agent.
            assert fake.OBSERVED_PROMPTS == ["go", "also check the BPMs"]
            assert fake.DELIVERED_PROMPTS == ["go"]

            fake._RELEASE_GATE.set()
            await asyncio.wait_for(task, timeout=3.0)

        assert fake.DELIVERED_PROMPTS == ["go", "also check the BPMs"]
        drawn = [unnumbered(frame) for frame in frames]
        delivered = {
            "type": "queue",
            "items": [],
            "delivered": {"id": item["id"], "text": "also check the BPMs"},
        }
        # Inside the same turn: after the tool call, before the rest of the answer.
        assert delivered in drawn
        assert drawn.index(delivered) < _says(drawn, "done")
        assert _types(drawn).count("result") == 1
        assert session.queued == []

    async def test_a_message_queued_after_the_last_tool_call_gets_a_turn_of_its_own(self):
        fake.PLANS["and then?"] = [("text", "the follow-up answer"), ("result",)]
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            task, frames = await _in_turn(session, [("text", "writing"), ("wait",), ("result",)])
            feed, _hello = session.subscribe()
            item = await session.enqueue("and then?")

            fake._RELEASE_GATE.set()
            await asyncio.wait_for(task, timeout=3.0)
            # The first turn ended with the message still waiting.
            assert all("delivered" not in frame for frame in frames)
            await _until(lambda: not session.in_flight and not session.queued, "the queued turn")
            followed = _drain(feed)

        assert fake.DELIVERED_PROMPTS == ["go", "and then?"]
        own_turn = followed[_types(followed).index("turn_start") :]
        assert own_turn[0] == {"type": "turn_start", "prompt": None}
        assert {
            "type": "queue",
            "items": [],
            "delivered": {"id": item["id"], "text": "and then?"},
        } in own_turn
        assert _says(own_turn, "the follow-up answer")
        assert own_turn[-1]["type"] == "result"

    async def test_a_message_queued_at_a_pending_approval_does_not_answer_it(self, tmp_path):
        (tmp_path / "config.yml").write_text("control_system:\n  writes: allowed\n")
        ask = ("ask", _WRITE, {"channel": "SR:C01:HCM1:SP", "value": 9.5})
        fake.PLANS["go"] = [ask, ("text", "after"), ("result",)]
        session = OperatorSession(cwd=str(tmp_path), session_key=_KEY)
        with sdk_seam(fake._FakeSDKClient):
            await session.start()
            try:
                task, _frames = start_turn(session, "go")
                await _until(lambda: session._permissions, "the approval request")

                await session.enqueue("use 9.0 instead")

                await asyncio.sleep(0.05)
                # The card still waits, and the agent has not seen the message.
                assert len(session._permissions) == 1
                assert fake.ASK_RESULTS == []
                assert fake.DELIVERED_PROMPTS == ["go"]

                (request_id,) = session._permissions
                await session.resolve_permission(request_id, allow=False)
                await asyncio.wait_for(task, timeout=3.0)
            finally:
                await session.stop()

        assert fake.DELIVERED_PROMPTS == ["go", "use 9.0 instead"]
        assert session.queued == []


class TestTakeBack:
    async def test_a_message_taken_back_never_reaches_the_agent(self):
        plan = [("tool_use", "Bash"), ("gate",), ("result",)]
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            task, _frames = await _in_turn(session, plan)
            feed, _hello = session.subscribe()
            item = await session.enqueue("never mind")

            assert await session.take_back(item["id"]) == item
            assert session.queued == []
            assert _drain(feed)[-1] == {"type": "queue", "items": []}
            # A second take-back, from another tab, finds nothing.
            assert await session.take_back(item["id"]) is None

            fake._RELEASE_GATE.set()
            await asyncio.wait_for(task, timeout=3.0)

        assert fake.DELIVERED_PROMPTS == ["go"]
        assert chat_queue_store.read(_KEY) == []

    async def test_a_message_the_agent_has_cannot_be_taken_back(self):
        plan = [("tool_use", "Bash"), ("gate",), ("wait",), ("result",)]
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            task, _frames = await _in_turn(session, plan)
            item = await session.enqueue("too late")
            fake._RELEASE_GATE.set()
            await asyncio.wait_for(task, timeout=3.0)

            assert await session.take_back(item["id"]) is None

        assert fake.DELIVERED_PROMPTS == ["go", "too late"]


class TestStop:
    async def test_a_stop_holds_the_queued_message_back(self):
        plan = [("await_interrupt",), ("result", True)]
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            task, _frames = await _in_turn(session, plan)
            item = await session.enqueue("next question")

            await session.interrupt()
            await asyncio.wait_for(task, timeout=3.0)
            await asyncio.sleep(0.05)

            assert session.queued == [{**item, "state": QUEUE_HELD}]
            assert not session.turn_running
            assert fake.DELIVERED_PROMPTS == ["go"]
            # Held, it is still the operator's to take back.
            assert await session.take_back(item["id"]) == {**item, "state": QUEUE_HELD}

    async def test_an_interrupt_that_sends_starts_the_queued_message_next(self):
        plan = [("await_interrupt",), ("result", True)]
        fake.PLANS["next question"] = [("text", "the next answer"), ("result",)]
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            task, frames = await _in_turn(session, plan)
            feed, _hello = session.subscribe()
            await session.enqueue("next question")

            await session.interrupt(send_queued=True)
            await asyncio.wait_for(task, timeout=3.0)
            await _until(lambda: not session.in_flight and not session.queued, "the queued turn")
            followed = _drain(feed)

        # The interrupted turn ended, and the message was answered in its own.
        assert frames[-1]["type"] == "result" and frames[-1]["is_error"] is True
        assert fake.DELIVERED_PROMPTS == ["go", "next question"]
        assert _says(followed, "the next answer")


class TestKept:
    """A message the agent never took in is kept, and shown as not sent."""

    async def test_the_agent_process_ending_holds_what_it_never_took_in(self):
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            task, frames = await _in_turn(session, [("wait",)])  # ends with no result
            item = await session.enqueue("lost?")

            fake._RELEASE_GATE.set()
            await asyncio.wait_for(task, timeout=3.0)

            assert frames[-1]["error_type"] == "AgentExited"
            held = {**item, "state": QUEUE_HELD}
            assert {"type": "queue", "items": [held]} in [unnumbered(f) for f in frames]
            assert session.queued == [held]

    async def test_a_restart_shows_the_message_as_not_sent(self):
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as session:
            await _in_turn(session, [("hang",)])
            item = await session.enqueue("survive the restart")
        # The agent was stopped (a hand-off, a logout, the server going down).
        held = {**item, "state": QUEUE_HELD}
        assert session.queued == [held]

        # A new server process builds a new session for the key from the store.
        async with started_session(fake._FakeSDKClient, session_key=_KEY) as restarted:
            _feed, hello = restarted.subscribe()
            assert hello["queued"] == [held]
            assert await restarted.take_back(item["id"]) == held

        assert chat_queue_store.read(_KEY) == []
        assert "survive the restart" not in fake.DELIVERED_PROMPTS

    async def test_another_operator_has_a_queue_of_their_own(self, monkeypatch):
        """The store sits under the acting operator's own state directory."""
        from osprey_connectors.identity import IDENTITY_ENV_LADDER

        monkeypatch.setenv(IDENTITY_ENV_LADDER[0], "alice")
        chat_queue_store.write(_KEY, [{"id": "m1", "text": "alice's message"}])
        alice_path = chat_queue_store.store_path()

        monkeypatch.setenv(IDENTITY_ENV_LADDER[0], "bob")
        assert chat_queue_store.store_path() != alice_path
        assert chat_queue_store.read(_KEY) == []
        assert OperatorSession(cwd="/tmp", session_key=_KEY).queued == []

        monkeypatch.setenv(IDENTITY_ENV_LADDER[0], "alice")
        assert OperatorSession(cwd="/tmp", session_key=_KEY).queued == [
            {"id": "m1", "text": "alice's message", "state": QUEUE_HELD}
        ]
