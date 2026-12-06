"""The drafting call's prompt and the reading of its answer (D14)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from osprey.requests import drafting
from osprey.requests import state as st
from osprey.requests.drafting import Draft, DraftUnparsable, parse_draft, session_excerpt

AT = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
URL = "https://tracker/1"


def _request(**overrides) -> st.Request:
    fields = {
        "id": "sp:alice:e1",
        "kind": st.KIND_PROBLEM,
        "title": "RF trips at 3 MV",
        "text": "Twice this morning.",
        "sender": "alice",
        "filed_at": AT,
        "origin": "form",
        "facts": {"cavity": "C2"},
        "subject_key": None,
        "client_token": None,
        "state": st.STATE_OPEN,
        "cause": None,
        "closed_by": None,
        "closed_at": None,
        "close_text": None,
        "thread": (st.Message(author="carol", at=AT, text="Which cavity?"),),
        "seeded": False,
    }
    fields.update(overrides)
    return st.Request(**fields)


def _session(*texts: str, truncated: bool = False) -> dict:
    turns = [{"role": "user", "text": t, "at": "2026-12-01T09:00:00Z"} for t in texts]
    return {"turns": turns, "truncated": truncated, "steps": 0}


# -- the session excerpt -------------------------------------------------------


def test_no_session_is_empty_and_not_cut():
    assert session_excerpt(None) == ("", False)


def test_a_short_session_is_kept_whole():
    text, cut = session_excerpt(_session("set it", "done"))
    assert "user: set it" in text and "user: done" in text
    assert cut is False


def test_a_long_session_keeps_the_newest_characters():
    text, cut = session_excerpt(_session("old " + "a" * 100, "new " + "b" * 100), budget=120)
    assert cut is True
    assert len(text) == 120
    assert text.endswith("b" * 100)
    assert "old" not in text


def test_a_session_the_record_cut_is_reported_cut():
    assert session_excerpt(_session("x", truncated=True))[1] is True


# -- the prompt ----------------------------------------------------------------


def test_the_prompt_carries_request_thread_duplicates_and_note():
    prompt = drafting.user_prompt(
        _request(),
        session=_session("set it"),
        duplicates=[{"title": "RF trips", "url": URL, "state": "open"}],
        note="Keep it short",
    )
    for part in (
        "RF trips at 3 MV",
        "Twice this morning.",
        '"cavity": "C2"',
        "carol: Which cavity?",
        "user: set it",
        URL,
        "Keep it short",
    ):
        assert part in prompt


def test_the_prompt_says_when_the_session_was_truncated():
    prompt = drafting.user_prompt(
        _request(), session=_session("z" * 500), duplicates=[], note=None, budget=100
    )
    assert "truncated" in prompt
    assert "Admin's note" not in prompt


def test_the_prompt_without_session_or_duplicates_says_so():
    prompt = drafting.user_prompt(_request(thread=()), session=None, duplicates=[], note="  ")
    assert "No session attached." in prompt
    assert "None found." in prompt
    assert "No replies." in prompt
    assert "Admin's note" not in prompt


def test_the_system_prompt_asks_for_json_and_forbids_pasting_the_session():
    assert '"duplicate_of"' in drafting.SYSTEM_PROMPT
    assert "Do not quote it" in drafting.SYSTEM_PROMPT
    assert "retell its turns" in drafting.SYSTEM_PROMPT
    assert "never the session" in drafting.SYSTEM_PROMPT


def test_the_system_prompt_asks_for_control_room_words_and_the_facts_to_reproduce():
    prompt = " ".join(drafting.SYSTEM_PROMPT.split())
    assert '"channel" for a process variable (never "PV")' in prompt
    assert '"setpoint" for a value written, "readback" for a value read' in prompt
    assert "State the problem or the change asked for" in prompt
    assert "the facts needed to reproduce it" in prompt


# -- the answer ----------------------------------------------------------------


def _answer(**overrides) -> str:
    data = {"title": "RF trips", "body": "Seen twice.", "labels": ["rf"], "duplicate_of": URL}
    data.update(overrides)
    return json.dumps(data)


def test_a_json_answer_is_a_draft():
    assert parse_draft(_answer(), duplicate_urls=[URL]) == Draft(
        title="RF trips", body="Seen twice.", labels=("rf",), duplicate_of=URL
    )


def test_a_fenced_answer_with_preamble_is_read():
    text = "Here it is:\n```json\n" + _answer() + "\n```"
    assert parse_draft(text.split("\n", 1)[1], duplicate_urls=[URL]).title == "RF trips"
    assert parse_draft("Sure. " + _answer(), duplicate_urls=[]).title == "RF trips"


def test_a_duplicate_not_from_the_search_is_dropped():
    assert parse_draft(_answer(), duplicate_urls=[]).duplicate_of is None
    assert parse_draft(_answer(duplicate_of=None), duplicate_urls=[URL]).duplicate_of is None


def test_blank_labels_are_dropped_and_missing_fields_default():
    draft = parse_draft(json.dumps({"title": " RF\ntrips "}), duplicate_urls=[])
    assert draft == Draft(title="RF trips", body="", labels=(), duplicate_of=None)
    assert parse_draft(_answer(labels=["rf", " ", "beam"]), duplicate_urls=[]).labels == (
        "rf",
        "beam",
    )


def test_as_json_is_the_route_answer():
    assert parse_draft(_answer(), duplicate_urls=[URL]).as_json() == {
        "title": "RF trips",
        "body": "Seen twice.",
        "labels": ["rf"],
        "duplicate_of": URL,
    }


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        "[1, 2]",
        _answer(title=""),
        _answer(title=None),
        _answer(body=3),
        _answer(labels="rf"),
        _answer(labels=[1]),
        None,
    ],
)
def test_an_answer_that_is_not_the_object_asked_for_is_unparsable(text):
    with pytest.raises(DraftUnparsable):
        parse_draft(text, duplicate_urls=[])
