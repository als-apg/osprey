"""The viewer's saved value sets, served by the terminal that hosts the viewer.

The viewer keeps a screen's saved values with its host. The terminal answers
``/panel/canopy/value-sets/<id>`` from the store of the control target it is
on, and tells the viewer the route in the ``config.json`` it relays.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from osprey.integrations.canopy import value_sets
from osprey.interfaces.web_terminal.routes import proxy
from osprey.interfaces.web_terminal.routes.proxy import _PANEL_STATE_MAP
from osprey.profiles.sidecar_panels import CANOPY_PANEL_ID

from ._proxy_fakes import panel_app

UPSTREAM = "http://127.0.0.1:9999"

#: What the viewer's own server answers for its configuration.
VIEWER_CONFIG = {"apiUrl": "api", "confirmWrites": True}


@pytest.fixture
def target(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The control target the terminal is on, movable by a test."""
    now = {"target": "va"}
    monkeypatch.setattr(proxy, "served_target", lambda: now["target"])
    return now


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target):  # noqa: ARG001
    monkeypatch.setattr(value_sets, "_repo_root", lambda: tmp_path)
    workspace = tmp_path / "_agent_data"
    workspace.mkdir()
    for app, test_client in panel_app(workspace, []):
        setattr(app.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], UPSTREAM)
        test_client.upstream = _upstream(app)
        test_client.app_state = app.state
        yield test_client


def _upstream(app):
    """The viewer's server: answers ``config.json`` and records every request."""

    async def fake_request(*, method, url, headers, content, follow_redirects=True):  # noqa: ARG001
        if mock.reply is not None:
            return mock.reply
        return httpx.Response(
            status_code=200,
            content=json.dumps(VIEWER_CONFIG).encode(),
            headers={"content-type": "application/json"},
        )

    mock = AsyncMock(side_effect=fake_request)
    mock.reply = None
    app.state.proxy_client.request = mock
    return mock


SET = {"name": "DEV:4-user", "values": {"DEV:4:GAP:SET": 12.5, "DEV:4:MODE:SET": "user"}}


def test_a_first_save_is_created_and_reads_back(client) -> None:
    saved = client.put("/panel/canopy/value-sets/dev-4-user", json=SET)

    assert saved.status_code == 201
    assert saved.json()["id"] == "dev-4-user"
    assert saved.json()["name"] == "DEV:4-user"
    assert saved.json()["values"] == SET["values"]

    read = client.get("/panel/canopy/value-sets/dev-4-user")
    assert read.status_code == 200
    assert read.json() == saved.json()
    assert client.upstream.await_count == 0


def test_a_second_save_replaces_the_set(client) -> None:
    client.put("/panel/canopy/value-sets/s", json={"name": "s", "values": {"A": 1, "B": 2}})

    replaced = client.put("/panel/canopy/value-sets/s", json={"name": "s", "values": {"B": 3}})

    assert replaced.status_code == 200
    assert client.get("/panel/canopy/value-sets/s").json()["values"] == {"B": 3}


def test_a_set_never_saved_is_not_found_with_a_sentence(client) -> None:
    missing = client.get("/panel/canopy/value-sets/nothing-here")

    assert missing.status_code == 404
    assert isinstance(missing.json()["detail"], str)


def test_a_set_saved_on_one_target_is_not_served_on_another(client, target) -> None:
    client.put("/panel/canopy/value-sets/s", json={"name": "s", "values": {"A": 1}})

    target["target"] = "live"

    assert client.get("/panel/canopy/value-sets/s").status_code == 404
    target["target"] = "va"
    assert client.get("/panel/canopy/value-sets/s").status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        json.dumps({"name": "s"}).encode(),
        json.dumps({"name": "s", "values": {"A": [1]}}).encode(),
        json.dumps({"name": "s", "values": {"A": True}}).encode(),
        b'{"name": "s", "values": {"A": NaN}}',
    ],
)
def test_a_body_that_is_no_set_is_refused_with_a_sentence(client, body: bytes) -> None:
    refused = client.put(
        "/panel/canopy/value-sets/s", content=body, headers={"content-type": "application/json"}
    )

    assert refused.status_code == 422
    assert isinstance(refused.json()["detail"], str)
    assert client.get("/panel/canopy/value-sets/s").status_code == 404


def test_an_id_outside_the_grammar_is_refused(client) -> None:
    for method in (client.get, lambda url: client.put(url, json=SET)):
        refused = method("/panel/canopy/value-sets/Not_An_Id")
        assert refused.status_code == 422
        assert isinstance(refused.json()["detail"], str)


def test_an_oversized_body_is_refused_unread(client) -> None:
    body = b'{"name": "s", "values": {"A": "' + b"x" * proxy.VALUE_SET_MAX_BODY_BYTES + b'"}}'

    refused = client.put(
        "/panel/canopy/value-sets/s", content=body, headers={"content-type": "application/json"}
    )

    assert refused.status_code == 413
    assert isinstance(refused.json()["detail"], str)


def test_a_store_that_cannot_be_used_answers_with_a_sentence(client, monkeypatch) -> None:
    def no_root():
        raise value_sets.ValueSetStoreError("Saved values need the deployment's state directory.")

    monkeypatch.setattr(value_sets, "_repo_root", no_root)

    for answer in (
        client.get("/panel/canopy/value-sets/s"),
        client.put("/panel/canopy/value-sets/s", json=SET),
    ):
        assert answer.status_code == 503
        assert answer.json() == {"detail": "Saved values need the deployment's state directory."}


def test_a_terminal_without_the_viewer_serves_no_sets(client) -> None:
    setattr(client.app_state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], None)

    assert client.get("/panel/canopy/value-sets/s").status_code == 404
    assert client.put("/panel/canopy/value-sets/s", json=SET).status_code == 404
    assert client.get("/panel/canopy/config.json").status_code == 404


def test_the_viewers_config_names_the_route(client) -> None:
    config = client.get("/panel/canopy/config.json")

    assert config.status_code == 200
    assert config.json() == {**VIEWER_CONFIG, "valueSets": {"path": "value-sets"}}
    assert client.upstream.await_count == 1
    assert client.upstream.await_args.kwargs["url"] == f"{UPSTREAM}/config.json"


def test_the_config_is_asked_for_whole_and_never_from_a_cache(client) -> None:
    client.upstream.reply = httpx.Response(
        status_code=200,
        json=VIEWER_CONFIG,
        headers={"etag": '"abc"', "last-modified": "Tue, 01 Dec 2026 00:00:00 GMT"},
    )

    config = client.get(
        "/panel/canopy/config.json",
        headers={"if-none-match": '"abc"', "if-modified-since": "Tue, 01 Dec 2026 00:00:00 GMT"},
    )

    sent = {key.lower() for key in client.upstream.await_args.kwargs["headers"]}
    assert not sent & {"if-none-match", "if-modified-since"}
    assert config.status_code == 200
    assert not {"etag", "last-modified"} & set(config.headers)
    assert config.headers["cache-control"] == "no-store"


def test_the_config_names_no_route_the_host_cannot_serve(client, monkeypatch) -> None:
    def no_root():
        raise value_sets.ValueSetStoreError("no deployment")

    monkeypatch.setattr(value_sets, "_repo_root", no_root)

    config = client.get("/panel/canopy/config.json")

    assert config.status_code == 200
    assert config.json() == VIEWER_CONFIG


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(status_code=401, content=b"no", headers={"content-type": "text/plain"}),
        httpx.Response(
            status_code=200, content=b"[1]", headers={"content-type": "application/json"}
        ),
        httpx.Response(
            status_code=200, content=b"{nope", headers={"content-type": "application/json"}
        ),
    ],
)
def test_an_answer_that_is_no_config_is_relayed_as_it_came(client, reply) -> None:
    client.upstream.reply = reply

    config = client.get("/panel/canopy/config.json")

    assert config.status_code == reply.status_code
    assert config.content == reply.content
