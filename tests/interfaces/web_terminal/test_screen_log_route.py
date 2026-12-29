"""The viewer's "Log this screen", answered by the terminal that hosts the viewer.

The terminal passes the picture and the record of a screen to the logbook's
draft routes as the caller. The logbook here is its real draft router behind an
ASGI transport, so what a draft holds is read from the logbook itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import osprey.interfaces.ariel.api.drafts as drafts_mod
from osprey.integrations.canopy import screen_log, value_sets
from osprey.interfaces.ariel.api.drafts import draft_router
from osprey.interfaces.common_middleware import (
    FORM_UPLOAD_HEADER,
    OPERATOR_SECRET_HEADER,
    OWNER_STATE_KEY,
    WebAuthMiddleware,
)
from osprey.interfaces.web_auth import WebCredentials, get_web_credentials
from osprey.interfaces.web_terminal.routes import proxy
from osprey.interfaces.web_terminal.routes.proxy import _PANEL_STATE_MAP
from osprey.profiles.sidecar_panels import CANOPY_PANEL_ID
from tests.services.ariel_search.test_screen_record import _bytes
from tests.services.ariel_search.test_screen_record import _record as record_document

from ._proxy_fakes import _lower, panel_app

VIEWER = "http://127.0.0.1:9999"
LOGBOOK = "http://127.0.0.1:9998"
ROUTE = "/panel/canopy/screen-log"
CONFIG = "/panel/canopy/config.json"
TOOL_RECORDS = Path(__file__).parents[2] / "services/ariel_search/fixtures/tool-records"
PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 24


def _record(title: str = "RF overview", **changes: Any) -> bytes:
    screen = record_document()["screen"] | {"title": title}
    return _bytes(record_document(screen=screen, **changes))


@pytest.fixture
def logbook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """The logbook's draft routes, told the caller by the header the panel hop mints."""
    monkeypatch.setattr(drafts_mod, "_drafts_dir", lambda: tmp_path / "drafts")
    app = FastAPI()

    @app.middleware("http")
    async def name_the_caller(request: Request, call_next):
        setattr(request.state, OWNER_STATE_KEY, request.headers.get("x-osprey-owner"))
        return await call_next(request)

    app.include_router(draft_router)
    return app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logbook):
    """The terminal with the viewer and the logbook behind it, driven by alice."""
    monkeypatch.setattr(value_sets, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(proxy, "served_target", lambda: "va")
    monkeypatch.setattr(proxy, "get_facility_timezone", lambda: ZoneInfo("America/Los_Angeles"))
    workspace = tmp_path / "_agent_data"
    workspace.mkdir()
    for app, test_client in panel_app(workspace, []):
        setattr(app.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], VIEWER)
        setattr(app.state, _PANEL_STATE_MAP["ariel"], LOGBOOK)
        test_client.state = app.state
        test_client.upstream = _upstream(app, logbook)
        test_client.drafts = TestClient(logbook)
        _drive_as(monkeypatch, "alice")
        yield test_client


def _drive_as(monkeypatch: pytest.MonkeyPatch, account: str) -> None:
    monkeypatch.setattr(proxy, "acting_identity", lambda: account)


def _upstream(app, logbook):
    """The viewer's server and the logbook behind the proxy client, every request recorded."""

    async def request(*, method, url, headers, content, follow_redirects=True):  # noqa: ARG001
        if not url.startswith(LOGBOOK):
            return httpx.Response(200, json={"apiUrl": "api"})
        if isinstance(mock.reply, Exception):
            raise mock.reply
        if mock.reply is not None:
            return mock.reply
        transport = httpx.ASGITransport(app=logbook, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport) as direct:
            return await direct.request(method, url, headers=headers, content=content)

    mock = AsyncMock(side_effect=request)
    mock.reply = None
    app.state.proxy_client.request = mock
    return mock


def _log(client, *, record: bytes | None = None, image: bytes = PNG, draft: str | None = None):
    return client.post(
        ROUTE,
        files={
            "record": ("screen-record.json", _record() if record is None else record),
            "image": ("rf-overview.png", image, "image/png"),
        },
        data={} if draft is None else {"draft": draft},
    )


def _draft_of(response) -> str:
    assert response.status_code == 200, response.text
    post = response.json()["post"]
    assert (post["type"], post["panel"]) == ("osprey:navigate", "ariel")
    base, _, draft_id = post["url"].partition("#create?draft=")
    assert base == "/panel/ariel/"
    return draft_id


def _draft(client, draft_id: str) -> dict[str, Any]:
    return client.drafts.get(f"/api/drafts/{draft_id}").json()


def _files(client, draft_id: str) -> list[bytes]:
    return [
        client.drafts.get(f"/api/drafts/{draft_id}/attachments/{Path(path).name}").content
        for path in _draft(client, draft_id)["attachment_paths"]
    ]


def _refusal(response) -> tuple[int, str]:
    detail = response.json()["detail"]
    assert isinstance(detail["detail"], str) and detail["detail"]
    return response.status_code, detail["code"]


def test_a_logged_screen_becomes_a_draft_with_picture_and_record(client) -> None:
    record = _record("Übersicht RF")
    draft_id = _draft_of(_log(client, record=record))

    assert _files(client, draft_id) == [PNG, record]
    draft = _draft(client, draft_id)
    assert draft["subject"] == "Übersicht RF"
    assert draft["details"] == (
        "Screen: Übersicht RF\nControl target: Production\nCaptured: 2026-12-21 08:05:12 PST"
    )


def test_a_logged_tool_becomes_a_draft_with_picture_and_record(client) -> None:
    record = (TOOL_RECORDS / "waveform.json").read_bytes()
    draft_id = _draft_of(_log(client, record=record))

    assert _files(client, draft_id) == [PNG, record]
    draft = _draft(client, draft_id)
    assert draft["subject"] == "Waveform: Orbit X, SR01:BPM:ORBIT:Y"
    assert draft["details"].startswith(
        "Tool: Waveform (Orbit)\nControl target: Production\nData: 2026-12-21 08:01:40 PST"
    )


def test_a_tool_and_a_screen_share_one_draft(client) -> None:
    record = (TOOL_RECORDS / "waveform.json").read_bytes()
    draft_id = _draft_of(_log(client))

    assert _draft_of(_log(client, record=record, draft=draft_id)) == draft_id

    assert _files(client, draft_id) == [PNG, _record(), PNG, record]
    assert _draft(client, draft_id)["subject"] == "RF overview"


def test_the_checks_before_the_logbook_hold_for_a_tool(client) -> None:
    record = (TOOL_RECORDS / "waveform.json").read_bytes()
    large = record + b" " * screen_log.MAX_RECORD_BYTES

    assert _refusal(_log(client, record=large)) == (413, "invalid_record")
    assert _refusal(_log(client, record=record, image=b"<svg/>")) == (422, "invalid_image")
    assert client.upstream.await_count == 0


def test_the_logbook_is_asked_as_the_caller(client) -> None:
    client.post(
        ROUTE,
        files={"record": ("r.json", _record()), "image": ("s.png", PNG)},
        headers={"X-Osprey-Owner": "mallory", "Origin": str(client.base_url)},
    )

    (call,) = client.upstream.await_args_list
    sent = _lower(call.kwargs["headers"])
    assert sent["x-osprey-owner"] == "alice"
    assert sent["x-osprey-caller"] == "panel"
    # The logbook's gate refuses a multipart body without it.
    assert sent[FORM_UPLOAD_HEADER.lower()]
    assert "cookie" not in sent and "origin" not in sent
    assert call.kwargs["follow_redirects"] is False


def test_a_second_screen_in_the_open_draft_gives_four_files(client) -> None:
    draft_id = _draft_of(_log(client))
    second = _record("Vacuum")

    assert _draft_of(_log(client, record=second, image=PNG + b"2", draft=draft_id)) == draft_id

    assert _files(client, draft_id) == [PNG, _record(), PNG + b"2", second]
    # The text the operator may have edited stays.
    assert _draft(client, draft_id)["subject"] == "RF overview"


def test_a_second_log_without_a_draft_starts_a_new_one(client) -> None:
    assert _draft_of(_log(client)) != _draft_of(_log(client))


def test_the_lookup_names_the_callers_open_draft_or_none(client, monkeypatch) -> None:
    assert client.get(ROUTE).json() == {"draft": None}

    draft_id = _draft_of(_log(client))
    assert client.get(ROUTE).json() == {"draft": draft_id}

    _drive_as(monkeypatch, "bob")
    assert client.get(ROUTE).json() == {"draft": None}


def test_a_screen_without_a_live_target_says_so(client) -> None:
    draft_id = _draft_of(_log(client, record=_record(target=None, valueSource="mock")))

    assert "Control target: none\n" in _draft(client, draft_id)["details"]


@pytest.mark.parametrize(
    "record",
    [
        b"not json",
        b"[]",
        b'{"screen": {}}',
        _record(capturedAt="yesterday"),
        # Enough for the draft's text, but no record: the logbook refuses it.
        _record(format="something-else"),
        b'{"kind": "tool"}',
        # The same for a tool, whose record has no such field.
        (TOOL_RECORDS / "waveform.json").read_bytes().replace(b'"mode"', b'"modes"', 1),
    ],
)
def test_an_invalid_record_is_refused_and_leaves_no_draft(client, record: bytes) -> None:
    assert _refusal(_log(client, record=record)) == (422, "invalid_record")
    assert client.get(ROUTE).json() == {"draft": None}


def test_an_invalid_record_is_not_added_to_a_draft(client) -> None:
    draft_id = _draft_of(_log(client))

    assert _refusal(_log(client, record=b"{}", draft=draft_id)) == (422, "invalid_record")
    assert len(_files(client, draft_id)) == 2


def test_a_picture_that_is_no_png_is_refused(client) -> None:
    assert _refusal(_log(client, image=b"<svg/>")) == (422, "invalid_image")
    assert client.upstream.await_count == 0


def test_sizes_above_the_limits_are_refused(client, monkeypatch) -> None:
    large = _record("x" * screen_log.MAX_RECORD_BYTES)
    assert _refusal(_log(client, record=large)) == (413, "invalid_record")
    monkeypatch.setattr(proxy, "SCREEN_LOG_MAX_BODY_BYTES", 1024)
    assert _refusal(_log(client, image=PNG + b"\x00" * 2048)) == (413, "bad_request")
    assert client.upstream.await_count == 0


def test_a_picture_above_the_logbooks_limit_is_refused_by_the_logbook(client) -> None:
    refused = _log(client, image=PNG + b"\x00" * (10 * 1024 * 1024))

    assert _refusal(refused) == (400, "bad_request")
    assert "10 MB" in refused.json()["detail"]["detail"]


@pytest.mark.parametrize(
    "request_body",
    [
        {"json": {}},
        {"files": {"record": ("r.json", b"{}")}},
        {"data": {"record": "{}", "image": "x"}},
        {"content": b"--broken", "headers": {"content-type": "multipart/form-data"}},
        {
            "content": b"--b\r\nno colon\r\n\r\nx\r\n--b--\r\n",
            "headers": {"content-type": "multipart/form-data; boundary=b"},
        },
        {
            "content": b"--other\r\n\r\nx\r\n--other--\r\n",
            "headers": {"content-type": "multipart/form-data; boundary=b"},
        },
    ],
)
def test_a_request_without_both_parts_is_refused(client, request_body) -> None:
    assert _refusal(client.post(ROUTE, **request_body)) == (422, "bad_request")
    assert client.upstream.await_count == 0


def test_a_sent_draft_is_refused(client) -> None:
    draft_id = _draft_of(_log(client))
    # Sending an entry deletes its draft.
    client.drafts.delete(f"/api/drafts/{draft_id}")

    assert _refusal(_log(client, draft=draft_id)) == (404, "draft_gone")
    assert client.get(ROUTE).json() == {"draft": None}


def test_the_draft_of_another_account_is_refused(client, monkeypatch) -> None:
    draft_id = _draft_of(_log(client))
    _drive_as(monkeypatch, "bob")

    assert _refusal(_log(client, draft=draft_id)) == (404, "draft_gone")
    assert len(_files(client, draft_id)) == 2


def test_a_ninth_record_is_refused(client) -> None:
    draft_id = _draft_of(_log(client))
    for _ in range(7):
        _draft_of(_log(client, draft=draft_id))

    assert _refusal(_log(client, draft=draft_id)) == (409, "too_many")


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ConnectError("down"),
        httpx.Response(500, text="Internal Server Error"),
        httpx.Response(302, headers={"location": "/login"}),
        httpx.Response(200, json=["no draft"]),
    ],
)
def test_a_logbook_without_a_usable_answer_is_a_refusal(client, reply) -> None:
    client.upstream.reply = reply

    assert _refusal(_log(client)) == (502, "logbook_unavailable")


@pytest.mark.no_auth_seam
def test_the_logbooks_own_gate_admits_the_caller(client, monkeypatch) -> None:
    """Behind the real gate, which takes the account from the secret the terminal sends.

    Without the seam: it would replace that secret with the logbook's own.
    """
    secret = get_web_credentials(client.app).operator_secret
    client.headers[OPERATOR_SECRET_HEADER] = secret
    gated = FastAPI()
    gated.include_router(draft_router)
    gated.state.web_credentials = WebCredentials(
        operator_secret="the-logbooks-own-secret",
        panel_token="the-logbooks-panel-token",
        roster_secrets=(secret,),
        roster_owners=("alice",),
    )
    gated.add_middleware(WebAuthMiddleware)
    _upstream(client.app, gated)
    # The header names somebody else: the gate drops it.
    _drive_as(monkeypatch, "bob")
    second = _record("Vacuum")

    draft_id = _draft_of(_log(client))
    assert _draft_of(_log(client, record=second, draft=draft_id)) == draft_id
    assert client.get(ROUTE).json() == {"draft": draft_id}

    assert _files(client, draft_id) == [PNG, _record(), PNG, second]
    _drive_as(monkeypatch, "alice")
    _upstream(client.app, client.drafts.app)
    assert client.get(ROUTE).json() == {"draft": draft_id}


def test_the_viewer_is_told_the_route(client) -> None:
    assert client.get(CONFIG).json()["screenLog"] == {"path": "screen-log"}


@pytest.mark.parametrize("without", ["no logbook", "withheld logbook"])
def test_without_the_logbook_panel_there_is_neither_key_nor_route(client, without: str) -> None:
    if without == "no logbook":
        setattr(client.state, _PANEL_STATE_MAP["ariel"], None)
    else:
        client.state.custom_panels = [{"id": "ariel", "url": LOGBOOK, "access": ["user:bob"]}]

    assert "screenLog" not in client.get(CONFIG).json()
    client.upstream.reset_mock()
    assert client.get(ROUTE).status_code == 404
    assert _log(client).status_code == 404
    assert client.upstream.await_count == 0


def test_without_the_viewer_there_is_no_route(client) -> None:
    setattr(client.state, _PANEL_STATE_MAP[CANOPY_PANEL_ID], None)

    assert client.get(ROUTE).status_code == 404
    assert _log(client).status_code == 404
