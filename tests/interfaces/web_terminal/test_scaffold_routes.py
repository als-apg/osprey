"""Tests for scaffold gallery routes — exception→HTTP translation contracts.

Each read route wraps a ScaffoldGalleryService call and maps the service's typed
exceptions (KeyError/FileNotFoundError) onto the right status code. The service
is mocked so these tests pin the route layer's translation rather than the
service internals (covered elsewhere). The gallery is read-only: the verbs that
once wrote must not reach any handler.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal.routes import router as full_router
from osprey.interfaces.web_terminal.routes.scaffold import router

from .conftest import bare_route_app

_SVC = "osprey.interfaces.web_terminal.routes.scaffold.ScaffoldGalleryService"


@pytest.fixture
def app(tmp_path):
    return bare_route_app(router, project_cwd=str(tmp_path))


@pytest.fixture
def client(app):
    return TestClient(app)


@pytest.fixture
def svc():
    """A mock service; patched in for every request via the class constructor."""
    service = MagicMock()
    with patch(_SVC, return_value=service):
        yield service


class TestListScaffold:
    def test_summary_counts_by_status(self, client, svc):
        svc.list_artifacts.return_value = [
            {"status": "framework"},
            {"status": "framework"},
            {"status": "user-owned"},
        ]
        resp = client.get("/api/scaffold")
        assert resp.status_code == 200
        data = resp.json()
        assert data["summary"] == {"total": 3, "framework": 2, "user_owned": 1}


class TestUntracked:
    def test_list_untracked_reports_count(self, client, svc):
        svc.scan_untracked.return_value = [{"canonical_name": "rules/x"}]
        resp = client.get("/api/scaffold/untracked")
        assert resp.json() == {"untracked": [{"canonical_name": "rules/x"}], "count": 1}


class TestFrameworkAndDiff:
    def test_get_framework_success(self, client, svc):
        svc.get_framework_content.return_value = "rendered"
        resp = client.get("/api/scaffold/rules/x/framework")
        assert resp.status_code == 200
        data = resp.json()
        assert data == {"name": "rules/x", "content": "rendered", "source": "framework"}


_RULES_X = "/api/scaffold/rules/x"


@pytest.mark.parametrize(
    ("svc_method", "error", "url", "status"),
    [
        pytest.param(
            "get_framework_content",
            KeyError("unknown"),
            f"{_RULES_X}/framework",
            404,
            id="get_framework_unknown_404",
        ),
        pytest.param(
            "compute_diff",
            KeyError("unknown"),
            f"{_RULES_X}/diff",
            404,
            id="diff_unknown_artifact_404",
        ),
        pytest.param(
            "compute_diff",
            FileNotFoundError("not owned"),
            f"{_RULES_X}/diff",
            404,
            id="diff_not_user_owned_404",
        ),
    ],
)
def test_a_service_error_maps_to_its_status(client, svc, svc_method, error, url, status):
    """Each route turns the service's refusal into the status the browser reads."""
    getattr(svc, svc_method).side_effect = error
    assert client.get(url).status_code == status


class TestRetiredWriteVerbs:
    """The verbs that once wrote reach no handler and leave the project untouched.

    Each answers 404, never 405: a 405 would say the path still serves some
    other method, and a retired surface says it is gone.
    """

    # (method, url, request body)
    REQUESTS = [
        ("post", "/api/scaffold/create", {"category": "rules", "name": "x", "content": "x"}),
        ("post", "/api/scaffold/untracked/register", {"name": "rules/x"}),
        ("delete", "/api/scaffold/untracked/rules/x", None),
        ("post", "/api/scaffold/rules/x/claim", None),
        ("put", "/api/scaffold/rules/x/override", {"content": "new"}),
        ("delete", "/api/scaffold/rules/x/override", None),
        ("post", "/api/scaffold", {}),
        ("patch", "/api/scaffold/rules/x", {}),
    ]

    @pytest.mark.parametrize(("method", "url", "body"), REQUESTS)
    def test_the_request_reaches_no_handler_and_writes_nothing(
        self, client, svc, tmp_path, method, url, body
    ):
        before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))

        kwargs = {"json": body} if body is not None else {}
        resp = getattr(client, method)(url, **kwargs)

        assert resp.status_code == 404, resp.text
        assert svc.method_calls == []
        assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


class TestGetScaffold:
    def test_get_content_stamps_name(self, client, svc):
        svc.get_content.return_value = {"content": "body", "source": "framework"}
        resp = client.get("/api/scaffold/rules/x")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "rules/x"
        assert data["content"] == "body"

    def test_get_content_unknown_404(self, client, svc):
        svc.get_content.side_effect = KeyError("unknown")
        resp = client.get("/api/scaffold/rules/x")
        assert resp.status_code == 404


class TestRouteTable:
    """The aggregate router serves exactly the scaffold route table.

    Read from the app's OpenAPI schema rather than ``router.routes``: since
    Starlette 1.0, ``include_router`` stores opaque wrappers on the parent
    router, and the schema is the public, version-stable view of what is served.
    Path converters such as ``{name:path}`` read as ``{name}``.
    """

    EXPECTED = {
        "/api/scaffold": {"GET"},
        "/api/scaffold/untracked": {"GET"},
        "/api/scaffold/{name}": {"GET"},
        "/api/scaffold/{name}/diff": {"GET"},
        "/api/scaffold/{name}/framework": {"GET"},
    }

    def test_the_aggregate_router_serves_the_scaffold_table(self):
        app = FastAPI()
        app.include_router(full_router)
        paths = {
            path: {method.upper() for method in operations}
            for path, operations in app.openapi()["paths"].items()
        }

        scaffold = {p: m for p, m in paths.items() if p.startswith("/api/scaffold")}
        assert scaffold == self.EXPECTED
