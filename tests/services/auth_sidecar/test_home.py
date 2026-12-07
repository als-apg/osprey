"""The landing page behind sign-in: ``landing.visibility: signed_in``.

The sidecar serves ``/`` (nginx proxies it to ``/auth/home``) only when the
build named a landing context. Without a session the answer is a redirect to
the card-less sign-in and carries nothing about the roster; with one it is the
landing page, each card the session does not open marked locked by ``/verify``'s
own per-entry check. A session that opens no card gets one sign-in button and
no redirect, so an identity provider's own session cannot undo a logout.

Under the same switch the card logins answer one way for every name, and a
card-less sign-in drops a return-to naming a terminal it did not open.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from osprey.services.auth_sidecar.app import create_app
from osprey.services.auth_sidecar.passwords import hash_password
from osprey.services.auth_sidecar.routes import entry, home
from osprey.services.auth_sidecar.sessions import SESSION_COOKIE_NAME
from tests.services.auth_sidecar.test_own_terminal_entry import (
    ALICE_PASSWORD,
    OIDC_ENV,
)
from tests.services.auth_sidecar.test_own_terminal_entry import PASSWORD_ENV as ENTRY_ENV
from tests.services.auth_sidecar.test_verify import (
    ALICE_HASH,
    ROTATED_ALICE_HASH,
    _mint,
    _unlocked,
)
from tests.services.auth_sidecar.test_verify import PASSWORD_ENV as VERIFY_ENV

BOB_HASH = hash_password("bob-password")

CONTEXT: dict[str, Any] = {
    "facility_name": "Example Facility",
    "favicon": "",
    "theme_blocks": [],
    "notices": [{"id": "safety", "title": "Working safely", "body_html": "<p>Be careful.</p>"}],
    "footer": "Example footer",
    "groups": [
        {
            "label": "Users",
            "items": [
                {"label": "alice", "url": "/u/alice/", "card": "alice", "token_login": False},
                {"label": "bob", "url": "/u/bob/", "card": "bob", "token_login": False},
            ],
        },
        {
            "label": "Facility",
            "items": [{"label": "Elog", "url": "https://elog.example.org"}],
        },
    ],
}


@pytest.fixture
def context_path(tmp_path: Path) -> str:
    path = tmp_path / "landing-context.json"
    path.write_text(json.dumps(CONTEXT), encoding="utf-8")
    return str(path)


def _client(context_path: str | None, env: dict[str, str] | None = None) -> TestClient:
    env = dict(VERIFY_ENV if env is None else env)
    if context_path is not None:
        env["OSPREY_AUTH_LANDING_CONTEXT"] = context_path
    return TestClient(create_app(env), base_url="https://testserver")


def _home(client: TestClient, cookie: str | None = None):
    headers = {} if cookie is None else {"Cookie": f"{SESSION_COOKIE_NAME}={cookie}"}
    return client.get(home.HOME_PATH, headers=headers, follow_redirects=False)


def _card_classes(body: str, card: str) -> str:
    """The class attribute of the card linking to ``/u/<card>/``."""
    marker = f'href="/u/{card}/"'
    tag_start = body.rindex("<a ", 0, body.index(marker))
    return body[tag_start : body.index(">", tag_start)]


def test_a_public_landing_page_has_no_sidecar_route() -> None:
    assert _home(_client(None)).status_code == 404


def test_no_cookie_is_sent_to_sign_in_and_told_nothing(context_path: str) -> None:
    response = _home(_client(context_path))

    assert response.status_code == 302
    assert response.headers["location"] == "/auth/enter?next=%2F"
    for leaked in ("alice", "bob", "Elog", "Example footer"):
        assert leaked not in response.text


def test_a_forged_cookie_is_sent_to_sign_in(context_path: str) -> None:
    forged = _mint(_unlocked("alice"), secret="not-the-secret")

    response = _home(_client(context_path), forged)

    assert response.status_code == 302
    assert response.headers["location"] == "/auth/enter?next=%2F"


def test_a_signed_in_browser_sees_every_card_and_the_closed_ones_locked(
    context_path: str,
) -> None:
    response = _home(_client(context_path), _mint(_unlocked("alice")))

    assert response.status_code == 200
    body = response.text
    assert "landing-card-locked" not in _card_classes(body, "alice")
    assert "landing-card-locked" in _card_classes(body, "bob")
    assert 'href="https://elog.example.org"' in body
    assert "Example footer" in body
    assert "Working safely" in body
    assert response.headers["cache-control"] == "no-store"


def test_locked_means_what_verify_answers(context_path: str) -> None:
    """An entry ``/verify`` would refuse (a rotated password) shows locked."""
    env = {
        **VERIFY_ENV,
        "OSPREY_AUTH_PW_HASH_ALICE": ROTATED_ALICE_HASH,
        "OSPREY_AUTH_PW_HASH_BOB": BOB_HASH,
    }
    cookie = _mint(_unlocked("alice", stored=ALICE_HASH), _unlocked("bob", stored=BOB_HASH))

    body = _home(_client(context_path, env), cookie).text

    assert "landing-card-locked" in _card_classes(body, "alice")
    assert "landing-card-locked" not in _card_classes(body, "bob")


def test_a_session_that_opens_nothing_gets_one_button_and_no_names(context_path: str) -> None:
    """After logging out of the last card: no redirect, so the IdP cannot sign them back in."""
    expired = _mint(_unlocked("alice", ttl=-1.0))

    response = _home(_client(context_path), expired)

    assert response.status_code == 200
    assert 'class="landing-sign-in" href="/auth/enter?next=%2F"' in response.text
    for leaked in ("/u/alice/", "/u/bob/", "Elog", "Example footer", "Working safely"):
        assert leaked not in response.text


@pytest.mark.parametrize("name", ["alice", "nobody-on-the-roster"])
def test_a_card_login_answers_the_same_for_every_name(context_path: str, name: str) -> None:
    response = _client(context_path).get(
        "/auth/login", params={"user": name, "next": "/u/alice/"}, follow_redirects=False
    )

    assert response.status_code == 302
    assert response.headers["location"] == "/auth/enter?next=%2Fu%2Falice%2F"


@pytest.mark.parametrize("name", ["alice", "nobody-on-the-roster"])
def test_an_oidc_card_login_answers_the_same_for_every_name(context_path: str, name: str) -> None:
    response = _client(context_path, OIDC_ENV).get(
        "/auth/oidc/login", params={"user": name}, follow_redirects=False
    )

    assert response.status_code == 302
    assert response.headers["location"] == "/auth/enter"


def test_a_public_page_keeps_the_card_login_refusal_for_an_unknown_name() -> None:
    response = _client(None).get(
        "/auth/login", params={"user": "nobody-on-the-roster"}, follow_redirects=False
    )

    assert response.status_code == 404


def test_a_card_less_sign_in_drops_a_return_to_it_did_not_open() -> None:
    """Returning to a terminal the sign-in did not open would loop through sign-in."""
    client = TestClient(create_app(ENTRY_ENV), base_url="https://testserver")

    response = client.post(
        entry.ENTRY_PATH,
        data={"username": "alice", "password": ALICE_PASSWORD, "next": "/u/bob/"},
        headers={"Origin": ENTRY_ENV["OSPREY_AUTH_EXTERNAL_ORIGIN"]},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/u/alice/"


def test_a_card_less_sign_in_keeps_a_return_to_it_opened() -> None:
    client = TestClient(create_app(ENTRY_ENV), base_url="https://testserver")

    response = client.post(
        entry.ENTRY_PATH,
        data={"username": "alice", "password": ALICE_PASSWORD, "next": "/"},
        headers={"Origin": ENTRY_ENV["OSPREY_AUTH_EXTERNAL_ORIGIN"]},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/"


@pytest.mark.parametrize(
    ("target", "opened", "kept"),
    [
        ("/u/alice/", ("alice",), "/u/alice/"),
        ("/u/alice/panel/x", ("alice",), "/u/alice/panel/x"),
        ("/u/bob/", ("alice",), ""),
        ("/u/alice-two/", ("alice",), ""),
        ("/", (), "/"),
        ("", ("alice",), ""),
    ],
)
def test_next_within(target: str, opened: tuple[str, ...], kept: str) -> None:
    assert entry.next_within(target, opened) == kept
