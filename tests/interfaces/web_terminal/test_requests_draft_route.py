"""``POST /api/terminal/requests/{id}/draft``: a receiver's tracker draft (D14, D21).

The route gathers the thread, the attached session and the duplicates, sends
one completion read from ``app.state`` (a stub here) and answers the parsed
draft. It writes nothing on any path. The apps, the folding fake record and its
session and duplicates reads are the request routes' own
(:mod:`tests.interfaces.web_terminal.test_requests_routes`).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from osprey.agent_record import contract as c
from osprey.agent_record.client import ClientAnswer
from osprey.interfaces.web_terminal.routes import requests as routes
from osprey.requests import drafting, submit
from osprey.requests import state as st
from tests.interfaces.web_terminal.test_requests_routes import (
    BASE,
    DUPLICATES,
    SESSION_KEY,
    _config,
    _filed,
    terminal,
)
from tests.requests.test_submit import ALICE, BOB, CAROL, spool_lines

ANSWER = {
    "title": "RF trips at 3 MV",
    "body": "Seen twice during conditioning.",
    "labels": ["rf"],
    "duplicate_of": DUPLICATES[0]["url"],
}


class Completion:
    """A completion stub on ``app.state``: records each prompt, answers *answer*."""

    def __init__(self, answer: Any = None, *, raises: BaseException | None = None) -> None:
        self.answer = json.dumps(ANSWER) if answer is None else answer
        self.raises = raises
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.raises is not None:
            raise self.raises
        return self.answer


@pytest.fixture(autouse=True)
def _record_on(monkeypatch):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)
    monkeypatch.setattr(submit, "READ_BACK_PAUSE_S", 0.0)


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "spool"


@pytest.fixture
def config(tmp_path) -> Path:
    return _config(tmp_path)


@pytest.fixture
def filed(root, config) -> dict[str, Any]:
    alice, _ = terminal(root, ALICE, config=config)
    return _filed(alice, text="for the conditioning run")


@pytest.fixture
def attached(root, config, monkeypatch) -> dict[str, Any]:
    monkeypatch.setattr(routes, "_session_is_mine", lambda app, tid: tid == SESSION_KEY)
    alice, _ = terminal(root, ALICE, config=config)
    return _filed(alice, attach_session=True, session_key=SESSION_KEY)


def receiver(root, config, completion: Completion | None = None, *, login: str = CAROL):
    client, record = terminal(root, login, config=config)
    record.tracker = True
    completion = completion if completion is not None else Completion()
    client.app.state.request_draft_completion = completion
    return client, record, completion


def _draft(client, request_id: str, note: str | None = None):
    body = {} if note is None else {"note": note}
    return client.post(f"{BASE}/{request_id}/draft", json=body)


def _nothing_written(root) -> bool:
    return spool_lines(root / CAROL) == []


# -- the draft -----------------------------------------------------------------


def test_a_receiver_gets_the_parsed_draft(root, config, filed):
    carol, _, completion = receiver(root, config)
    response = _draft(carol, filed["id"])
    assert response.status_code == 200, response.text
    assert response.json() == ANSWER
    assert len(completion.calls) == 1
    assert _nothing_written(root)


def test_the_route_needs_no_body(root, config, filed):
    carol, _, _ = receiver(root, config)
    assert carol.post(f"{BASE}/{filed['id']}/draft").status_code == 200


def test_the_prompt_carries_the_thread_and_the_duplicates(root, config, filed):
    carol, _, completion = receiver(root, config)
    carol.post(f"{BASE}/{filed['id']}/reply", json={"text": "Which cavity?"})
    _draft(carol, filed["id"])
    system, user = completion.calls[0]
    assert system == drafting.SYSTEM_PROMPT
    assert "Write the RF setpoint" in user
    assert "for the conditioning run" in user
    assert "Which cavity?" in user
    assert DUPLICATES[0]["url"] in user
    assert "No session attached." in user


def test_the_prompt_carries_the_admins_note(root, config, filed):
    carol, _, completion = receiver(root, config)
    _draft(carol, filed["id"], note="Label it for the RF group")
    assert "Label it for the RF group" in completion.calls[0][1]


def test_the_prompt_carries_the_attached_session(root, config, attached):
    carol, record, completion = receiver(root, config)
    assert _draft(carol, attached["id"]).status_code == 200
    assert record.calls_to("request_session") == [{"request_id": attached["id"], "wait": None}]
    assert "user: set it" in completion.calls[0][1]


def test_a_long_session_is_truncated_newest_kept_and_the_prompt_says_so(root, config, attached):
    carol, record, completion = receiver(root, config)
    turns = [{"role": "user", "text": f"turn {i} " + "x" * 2_000, "at": ""} for i in range(40)]
    record.request_session = lambda request_id, **_: ClientAnswer(
        data={"turns": turns, "truncated": False, "steps": 0}, complete=True
    )
    assert _draft(carol, attached["id"]).status_code == 200
    user = completion.calls[0][1]
    assert "turn 39 " in user
    assert "turn 0 " not in user
    assert "truncated" in user
    assert len(user) < drafting.SESSION_BUDGET_CHARS + 5_000


def test_a_duplicate_the_search_did_not_return_is_dropped(root, config, filed):
    answer = json.dumps({**ANSWER, "duplicate_of": "https://elsewhere/9"})
    carol, _, _ = receiver(root, config, Completion(answer))
    assert _draft(carol, filed["id"]).json()["duplicate_of"] is None


# -- who and when --------------------------------------------------------------


@pytest.mark.parametrize("login", [ALICE, BOB])
def test_a_non_receiver_gets_404(root, config, filed, login):
    client, _, completion = receiver(root, config, login=login)
    assert _draft(client, filed["id"]).status_code == 404
    assert completion.calls == []


def test_an_unknown_request_is_404(root, config):
    carol, _, _ = receiver(root, config)
    assert _draft(carol, "sp:alice:nope").status_code == 404


def test_requests_off_is_404(root, tmp_path, filed):
    carol, _, _ = receiver(root, _config(tmp_path, enabled=False))
    assert _draft(carol, filed["id"]).status_code == 404


def _refused(response, status: int, reason: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["detail"]["reason"] == reason


def test_no_tracker_is_409(root, config, filed):
    carol, record, completion = receiver(root, config)
    record.tracker = False
    _refused(_draft(carol, filed["id"]), 409, routes.NO_TRACKER)
    assert completion.calls == []


def test_a_closed_thread_is_409(root, config, filed):
    carol, _, completion = receiver(root, config)
    carol.post(f"{BASE}/{filed['id']}/close", json={"cause": "closed", "text": "done"})
    _refused(_draft(carol, filed["id"]), 409, "closed")
    assert completion.calls == []


def test_a_notice_is_409(root, config):
    carol, _, completion = receiver(root, config)
    notice = _filed(carol, kind=st.KIND_NOTICE, subject_key=None, origin="form")
    _refused(_draft(carol, notice["id"]), 409, "notice_not_answered")
    assert completion.calls == []


def test_a_live_issue_is_409(root, config, filed):
    carol, _, completion = receiver(root, config)
    issued = carol.post(f"{BASE}/{filed['id']}/issue", json={"title": "RF trips"})
    assert issued.status_code == 200, issued.text
    _refused(_draft(carol, filed["id"]), 409, "has_issue")
    assert completion.calls == []


def test_the_issue_refusal_is_has_live_issue(root, config, filed, monkeypatch):
    """An issue that failed for good is no live issue: Draft again is allowed."""
    carol, _, _ = receiver(root, config)
    carol.post(f"{BASE}/{filed['id']}/issue", json={"title": "RF trips"})
    monkeypatch.setattr(routes, "has_live_issue", lambda request: False)
    assert _draft(carol, filed["id"]).status_code == 200


def test_a_record_that_cannot_be_asked_is_503(root, config, attached):
    carol, record, completion = receiver(root, config)
    record.request_session = lambda request_id, **_: ClientAnswer.failed("down")
    assert _draft(carol, attached["id"]).status_code == 503
    assert completion.calls == []


# -- the model gave no draft: 503 with a reason, nothing written ----------------


@pytest.mark.parametrize(
    ("completion", "reason"),
    [
        (Completion(raises=RuntimeError("provider down")), routes.MODEL_FAILED),
        (
            Completion(raises=HTTPException(503, detail="No provider configured")),
            routes.MODEL_FAILED,
        ),
        (Completion("I cannot help with that."), routes.UNPARSABLE),
        (Completion(json.dumps({"body": "no title"})), routes.UNPARSABLE),
    ],
)
def test_a_draft_the_model_did_not_give_is_503_and_writes_nothing(
    root, config, filed, completion, reason
):
    carol, _, _ = receiver(root, config, completion)
    response = _draft(carol, filed["id"])
    _refused(response, 503, reason)
    assert response.json()["detail"]["detail"]
    assert _nothing_written(root)


def test_a_slow_model_times_out_503_and_writes_nothing(root, config, filed, monkeypatch):
    monkeypatch.setattr(drafting, "DRAFT_TIMEOUT_S", 0.05)

    async def slow(*_: str) -> str:
        await asyncio.sleep(5)
        return json.dumps(ANSWER)

    carol, _, _ = receiver(root, config)
    carol.app.state.request_draft_completion = slow
    _refused(_draft(carol, filed["id"]), 503, routes.TIMEOUT)
    assert _nothing_written(root)


def test_the_default_completion_resolves_like_logbook_compose(monkeypatch):
    """Unstubbed, the route calls logbook compose's provider and model, no tools."""
    import osprey.interfaces.artifacts.logbook as logbook
    import osprey.models.completion as completion

    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> str:
        seen.update(kwargs)
        return "{}"

    monkeypatch.setattr(logbook, "_resolve_composition_model", lambda model: ("cborg", "m-1"))
    monkeypatch.setattr(completion, "aget_chat_completion", fake)
    assert asyncio.run(routes._draft_completion("sys", "usr")) == "{}"
    assert (seen["provider"], seen["model_id"]) == ("cborg", "m-1")
    assert [m.content for m in seen["chat_request"].messages] == ["sys", "usr"]
    assert set(seen) == {"chat_request", "provider", "model_id"}
