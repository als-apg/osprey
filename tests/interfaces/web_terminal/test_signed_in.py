"""Who started a session on a shared login: the value the web terminal stamps.

A shared login's container holds the roster's people (``OSPREY_TERMINAL_OPENERS``)
beside its own name (``OSPREY_TERMINAL_USER``, ``OSPREY_WEB_APP_NAME``); the
request that starts a session says which person signed in. A person's own login
is described by its container alone and gets no stamp.
"""

from __future__ import annotations

import json

import pytest

from osprey.interfaces.web_terminal.operator_session import build_operator_child_env
from osprey.interfaces.web_terminal.pty_manager import env_fingerprint
from osprey.interfaces.web_terminal.signed_in import (
    SIGNED_IN_ENV,
    openers_value,
    signed_in,
    signed_in_env,
)

SUBJECT = "x-osprey-auth-subject"

ALICE = {"name": "alice", "display_name": "Alice Example", "description": "accelerator physicist"}

OWN = {
    "OSPREY_TERMINAL_USER": "alice",
    "OSPREY_WEB_APP_NAME": "Alice Example",
    "OSPREY_TERMINAL_PERSON": "Alice Example",
    "OSPREY_TERMINAL_DESCRIPTION": "accelerator physicist",
}

SHARED = {
    "OSPREY_TERMINAL_USER": "ops",
    "OSPREY_WEB_APP_NAME": "Operations",
    "OSPREY_TERMINAL_OPENERS": openers_value([("alice@example.org", ALICE)]),
}


def test_outside_a_roster_login_nothing_is_stamped() -> None:
    assert signed_in({SUBJECT: "alice"}, {}) is None
    assert signed_in_env({SUBJECT: "alice"}, {}) == {}


def test_own_login_gets_no_stamp_and_reads_no_header() -> None:
    """A person's own container already names them; the request is not consulted."""
    assert signed_in({SUBJECT: "someone-else"}, OWN) is None
    assert signed_in_env({SUBJECT: "someone-else"}, OWN) == {}


def test_shared_login_names_the_roster_person_whose_subject_was_forwarded() -> None:
    value = signed_in({SUBJECT: "alice@example.org"}, SHARED)

    assert value == {
        "login": {"name": "ops", "display_name": "Operations"},
        "person": ALICE,
    }


@pytest.mark.parametrize(
    "headers",
    [None, {}, {SUBJECT: "mallory@example.org"}, {SUBJECT: "bad\x01value"}],
    ids=["no-request", "no-subject", "not-on-roster", "unsafe-subject"],
)
def test_shared_login_without_a_recognised_person_names_nobody(headers) -> None:
    value = signed_in(headers, SHARED)

    assert value == {"login": {"name": "ops", "display_name": "Operations"}, "person": None}


def test_the_forwarded_subject_never_reaches_the_agent() -> None:
    for subject in ("alice@example.org", "mallory@example.org"):
        stamped = signed_in_env({SUBJECT: subject}, SHARED)[SIGNED_IN_ENV]
        assert "example.org" not in stamped


def test_a_malformed_openers_table_still_marks_the_login_shared() -> None:
    env = {**SHARED, "OSPREY_TERMINAL_OPENERS": "not json"}

    value = signed_in({SUBJECT: "alice@example.org"}, env)

    assert value == {
        "login": {"name": "ops", "display_name": "Operations"},
        "person": None,
    }


def test_the_sdk_child_env_carries_who_is_signed_in(tmp_path, monkeypatch) -> None:
    for name, value in SHARED.items():
        monkeypatch.setenv(name, value)

    env = build_operator_child_env(str(tmp_path), headers={SUBJECT: "alice@example.org"})

    assert json.loads(env[SIGNED_IN_ENV])["person"] == ALICE


def test_who_is_signed_in_never_respawns_a_pooled_child() -> None:
    """Two people may continue one session on a shared login; the second one's
    connection must not kill the agent the first one is running."""
    base = {"OSPREY_SESSION_ID": "k"}

    assert env_fingerprint({**base, SIGNED_IN_ENV: '{"a":1}'}) == env_fingerprint(
        {**base, SIGNED_IN_ENV: '{"b":2}'}
    )
