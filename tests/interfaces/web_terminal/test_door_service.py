"""The terminal's server-side call to a door service.

A route on a bare app calls :func:`call_door_service` for a stub service declared
as a panel on loopback and reached in-process through the shared proxy client. The
stub records every call that reaches it and the credential headers it carried. A
middleware stands in for the gate: a request carrying ``x-panel: 1`` is marked as
admitted on the panel token, any other is a browser session.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.testclient import TestClient

from osprey.interfaces.web_auth import WebCredentials
from osprey.interfaces.web_terminal.door_service import (
    Answer,
    NoService,
    PanelTokenRefused,
    Unreachable,
    call_door_service,
)
from osprey.interfaces.web_terminal.routes.proxy import TERMINAL_SECRET_HEADER
from tests.interfaces.web_terminal.conftest import PanelAdmission, bare_route_app

SERVICE = "stub-door"
SECRET = "terminal-secret-" + "s" * 32
LOOPBACK_URL = "http://127.0.0.1:8299"
REMOTE_URL = "http://door.example.org:8299"


def stub_service() -> tuple[FastAPI, list[dict[str, Any]]]:
    """A door service recording each call: method, path, body and headers."""
    app = FastAPI()
    seen: list[dict[str, Any]] = []

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def anything(path: str, request: Request) -> Any:
        raw = await request.body()
        seen.append(
            {
                "method": request.method,
                "path": "/" + path,
                "body": raw.decode() if raw else None,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "terminal_secrets": request.headers.getlist(TERMINAL_SECRET_HEADER),
            }
        )
        if path == "text":
            return PlainTextResponse("not json")
        if path == "down":
            return JSONResponse({"detail": "not set up"}, status_code=503)
        return {"ok": True, "detail": {"code": "fine"}}

    return app, seen


def _caller() -> APIRouter:
    router = APIRouter()

    @router.api_route("/probe/{path:path}", methods=["GET", "POST"])
    async def probe(path: str, request: Request) -> Any:
        raw = await request.body()
        payload = None if not raw else await request.json()
        try:
            answer = await call_door_service(request, SERVICE, request.method, "/" + path, payload)
        except PanelTokenRefused:
            return {"raised": "PanelTokenRefused"}
        except NoService:
            return {"raised": "NoService"}
        except Unreachable as exc:
            return {"raised": "Unreachable", "reached": exc.reached}
        return {"status": answer.status, "body": answer.body, "detail": answer.detail}

    return router


def terminal(
    transport: httpx.AsyncBaseTransport | None,
    *,
    url: str | None = LOOPBACK_URL,
) -> TestClient:
    """The terminal; ``url`` declares the service, ``transport`` gives the shared client."""
    state: dict[str, Any] = {
        "web_credentials": WebCredentials(
            operator_secret=SECRET,
            panel_token="terminal-panel-" + "p" * 32,
            roster_secrets=(),
            roster_owners=(),
        )
    }
    if url is not None:
        state["custom_panels"] = [{"id": SERVICE, "url": url, "configDefined": True}]
    if transport is not None:
        state["proxy_client"] = httpx.AsyncClient(transport=transport, trust_env=False)
    app = bare_route_app(_caller(), **state)
    app.add_middleware(PanelAdmission)
    return TestClient(app)


def _raising(exc: type[httpx.HTTPError]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc("no answer", request=request)

    return httpx.MockTransport(handler)


class TestPanelToken:
    def test_a_panel_token_request_never_reaches_the_service(self) -> None:
        service, seen = stub_service()
        client = terminal(httpx.ASGITransport(app=service))
        got = client.post("/probe/act", json={"x": 1}, headers={"x-panel": "1"})
        assert got.json() == {"raised": "PanelTokenRefused"}
        assert seen == []

    def test_the_refusal_comes_before_the_service_is_even_resolved(self) -> None:
        client = terminal(None, url=None)
        got = client.get("/probe/health", headers={"x-panel": "1"})
        assert got.json() == {"raised": "PanelTokenRefused"}

    def test_a_browser_session_request_reaches_the_service(self) -> None:
        service, seen = stub_service()
        client = terminal(httpx.ASGITransport(app=service))
        got = client.post("/probe/act", json={"x": 1})
        assert got.json() == {
            "status": 200,
            "body": {"ok": True, "detail": {"code": "fine"}},
            "detail": {"code": "fine"},
        }
        assert [(call["method"], call["path"]) for call in seen] == [("POST", "/act")]
        assert seen[0]["body"] == '{"x":1}'


class TestCredentials:
    def test_the_terminal_secret_goes_to_a_backend_that_earns_it(self) -> None:
        service, seen = stub_service()
        terminal(httpx.ASGITransport(app=service)).get("/probe/health")
        assert seen[0]["headers"][TERMINAL_SECRET_HEADER.lower()] == SECRET

    def test_an_inbound_terminal_secret_is_not_forwarded(self) -> None:
        service, seen = stub_service()
        terminal(httpx.ASGITransport(app=service)).get(
            "/probe/health", headers={TERMINAL_SECRET_HEADER: "forged"}
        )
        assert seen[0]["terminal_secrets"] == [SECRET]

    def test_a_backend_off_loopback_is_never_called(self) -> None:
        service, seen = stub_service()
        got = terminal(httpx.ASGITransport(app=service), url=REMOTE_URL).get("/probe/health")
        assert got.json() == {"raised": "Unreachable", "reached": False}
        assert seen == []


class TestAnswers:
    def test_an_undeclared_service_is_no_service(self) -> None:
        service, seen = stub_service()
        got = terminal(httpx.ASGITransport(app=service), url=None).get("/probe/health")
        assert got.json() == {"raised": "NoService"}
        assert seen == []

    def test_no_shared_client_is_unreachable_and_not_reached(self) -> None:
        got = terminal(None).get("/probe/health")
        assert got.json() == {"raised": "Unreachable", "reached": False}

    @pytest.mark.parametrize(
        ("exc", "reached"),
        [
            pytest.param(httpx.ConnectError, False, id="refused-connection"),
            pytest.param(httpx.ConnectTimeout, False, id="connect-timeout"),
            # The request left, so a lost answer may have been acted on.
            pytest.param(httpx.ReadTimeout, True, id="lost-answer"),
        ],
    )
    def test_no_answer_says_whether_the_service_may_have_been_reached(
        self, exc: type[httpx.HTTPError], reached: bool
    ) -> None:
        got = terminal(_raising(exc)).get("/probe/health")
        assert got.json() == {"raised": "Unreachable", "reached": reached}

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            pytest.param("text", {"status": 200, "body": None, "detail": None}, id="not-json"),
            # A service that is not set up has answered: that is not NoService.
            pytest.param(
                "down",
                {"status": 503, "body": {"detail": "not set up"}, "detail": "not set up"},
                id="not-set-up-is-an-answer",
            ),
        ],
    )
    def test_an_answer_carries_its_status_body_and_detail(
        self, path: str, expected: dict[str, Any]
    ) -> None:
        service, _ = stub_service()
        got = terminal(httpx.ASGITransport(app=service)).get(f"/probe/{path}")
        assert got.json() == expected


@pytest.mark.parametrize(
    ("body", "detail"),
    [({"detail": {"code": "x"}}, {"code": "x"}), (["detail"], None), (None, None)],
)
def test_detail_is_read_only_from_an_object(body: Any, detail: Any) -> None:
    assert Answer(200, body).detail == detail
