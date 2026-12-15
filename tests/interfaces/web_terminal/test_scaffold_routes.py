"""Tests for scaffold gallery routes — exception→HTTP translation contracts.

Each route wraps a ScaffoldGalleryService call and maps the service's typed
exceptions (KeyError/FileNotFoundError/FileExistsError/ValueError) onto the
right status code. The two refusals shared across the write routes —
ScaffoldClaimError and OwnershipStoreError — are translated by app-level
handlers instead, so the fixture app registers those the same way create_app()
does. The service is mocked so these tests pin the route layer's translation
rather than the service internals (covered elsewhere).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.cli.scaffold_cmd import ScaffoldClaimError
from osprey.interfaces.web_terminal.app import create_app, register_scaffold_conflict_handlers
from osprey.interfaces.web_terminal.ownership import OwnershipStoreError
from osprey.interfaces.web_terminal.routes import router as full_router
from osprey.interfaces.web_terminal.routes.scaffold import router
from tests.interfaces._hub import single_user_config

from .conftest import bare_route_app

_SVC = "osprey.interfaces.web_terminal.routes.scaffold.ScaffoldGalleryService"


@pytest.fixture
def app(tmp_path):
    application = bare_route_app(router, project_cwd=str(tmp_path), scaffold_write_enabled=True)
    register_scaffold_conflict_handlers(application)
    return application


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

    def test_register_success(self, client, svc):
        svc.register_untracked.return_value = {"status": "registered"}
        resp = client.post("/api/scaffold/untracked/register", json={"name": "rules/x"})
        assert resp.status_code == 200
        svc.register_untracked.assert_called_once_with("rules/x")


class TestCreateArtifact:
    def test_create_success(self, client, svc):
        svc.create_artifact.return_value = {"status": "created"}
        resp = client.post(
            "/api/scaffold/create",
            json={"category": "rules", "name": "my-rule", "content": "x"},
        )
        assert resp.status_code == 200
        svc.create_artifact.assert_called_once_with("rules", "my-rule", "x")


class TestFrameworkAndDiff:
    def test_get_framework_success(self, client, svc):
        svc.get_framework_content.return_value = "rendered"
        resp = client.get("/api/scaffold/rules/x/framework")
        assert resp.status_code == 200
        data = resp.json()
        assert data == {"name": "rules/x", "content": "rendered", "source": "framework"}


class TestClaimAndOverride:
    def test_save_override_success(self, client, svc):
        svc.save_override.return_value = {"status": "saved"}
        resp = client.put("/api/scaffold/rules/x/override", json={"content": "new"})
        assert resp.status_code == 200
        svc.save_override.assert_called_once_with("rules/x", "new")

    @pytest.mark.parametrize(
        ("url", "delete_file"),
        [
            pytest.param("/api/scaffold/rules/x/override", False, id="default-keeps-file"),
            pytest.param(
                "/api/scaffold/rules/x/override?delete_file=true", True, id="delete-file-flag"
            ),
        ],
    )
    def test_delete_override_passes_the_delete_file_flag(self, client, svc, url, delete_file):
        svc.unoverride.return_value = {"status": "removed"}
        resp = client.delete(url)
        assert resp.status_code == 200
        svc.unoverride.assert_called_once_with("rules/x", delete_file=delete_file)


_RULES_X = "/api/scaffold/rules/x"


@pytest.mark.parametrize(
    ("svc_method", "error", "http_method", "url", "body", "status"),
    [
        pytest.param(
            "register_untracked",
            FileNotFoundError("gone"),
            "post",
            "/api/scaffold/untracked/register",
            {"name": "rules/x"},
            404,
            id="register_missing_file_404",
        ),
        pytest.param(
            "register_untracked",
            FileExistsError("dup"),
            "post",
            "/api/scaffold/untracked/register",
            {"name": "rules/x"},
            409,
            id="register_already_exists_409",
        ),
        pytest.param(
            "delete_untracked",
            FileNotFoundError("gone"),
            "delete",
            "/api/scaffold/untracked/rules/x",
            None,
            404,
            id="delete_untracked_missing_404",
        ),
        pytest.param(
            "delete_untracked",
            ValueError("is framework"),
            "delete",
            "/api/scaffold/untracked/rules/x",
            None,
            400,
            id="delete_untracked_framework_artifact_400",
        ),
        pytest.param(
            "create_artifact",
            ValueError("bad category"),
            "post",
            "/api/scaffold/create",
            {"category": "bogus", "name": "x"},
            400,
            id="create_invalid_category_400",
        ),
        pytest.param(
            "create_artifact",
            FileExistsError("exists"),
            "post",
            "/api/scaffold/create",
            {"category": "rules", "name": "x"},
            409,
            id="create_conflict_409",
        ),
        pytest.param(
            "get_framework_content",
            KeyError("unknown"),
            "get",
            f"{_RULES_X}/framework",
            None,
            404,
            id="get_framework_unknown_404",
        ),
        pytest.param(
            "compute_diff",
            KeyError("unknown"),
            "get",
            f"{_RULES_X}/diff",
            None,
            404,
            id="diff_unknown_artifact_404",
        ),
        pytest.param(
            "compute_diff",
            FileNotFoundError("not owned"),
            "get",
            f"{_RULES_X}/diff",
            None,
            404,
            id="diff_not_user_owned_404",
        ),
        pytest.param(
            "scaffold_override",
            KeyError("unknown"),
            "post",
            f"{_RULES_X}/claim",
            None,
            404,
            id="claim_unknown_404",
        ),
        pytest.param(
            "scaffold_override",
            FileExistsError("owned"),
            "post",
            f"{_RULES_X}/claim",
            None,
            409,
            id="claim_already_owned_409",
        ),
        pytest.param(
            "save_override",
            FileNotFoundError("not owned"),
            "put",
            f"{_RULES_X}/override",
            {"content": "new"},
            404,
            id="save_override_not_owned_404",
        ),
        pytest.param(
            "unoverride",
            KeyError("unknown"),
            "delete",
            f"{_RULES_X}/override",
            None,
            404,
            id="delete_override_unknown_404",
        ),
    ],
)
def test_a_service_error_maps_to_its_status(
    client, svc, svc_method, error, http_method, url, body, status
):
    """Each route turns the service's refusal into the status the browser reads."""
    getattr(svc, svc_method).side_effect = error
    send = getattr(client, http_method)
    resp = send(url) if body is None else send(url, json=body)
    assert resp.status_code == status


class TestConflictHandlers:
    """The two shared refusals reach the browser as 409s from every write route.

    The routes name neither exception, so what is pinned here is the
    app-level translation — including that the operator-facing message survives
    into ``detail`` rather than being stripped by a bare 500.
    """

    # (method, url, service attribute, request body)
    ROUTES = [
        ("post", "/api/scaffold/untracked/register", "register_untracked", {"name": "rules/x"}),
        ("post", "/api/scaffold/create", "create_artifact", {"category": "rules", "name": "x"}),
        ("post", "/api/scaffold/rules/x/claim", "scaffold_override", None),
        ("put", "/api/scaffold/rules/x/override", "save_override", {"content": "new"}),
        ("delete", "/api/scaffold/rules/x/override", "unoverride", None),
    ]

    @pytest.mark.parametrize(("method", "url", "attr", "body"), ROUTES)
    @pytest.mark.parametrize("exc_type", [ScaffoldClaimError, OwnershipStoreError])
    def test_refusal_is_a_409_with_the_reason(self, client, svc, method, url, attr, body, exc_type):
        getattr(svc, attr).side_effect = exc_type("that profile cannot be reached")

        kwargs = {"json": body} if body is not None else {}
        resp = getattr(client, method)(url, **kwargs)

        assert resp.status_code == 409, resp.text
        assert resp.json()["detail"] == "that profile cannot be reached"

    def test_the_shipped_app_translates_a_claim_refusal_to_409(self, tmp_path):
        """``create_app`` wires the same translation, driven by a real refusal.

        Claiming the generated hook config is refused by the service itself, so
        the 409 and its text can only come from the handler the shipped app
        registers. The config opens gallery writes, which are off without it.
        """
        watch = tmp_path / "_agent_data"
        watch.mkdir()
        with patch(
            "osprey.interfaces.web_terminal.app._load_web_config",
            return_value={"watch_dir": str(watch)},
        ):
            application = create_app(
                config_path=str(single_user_config(tmp_path / "_config")),
                shell_command="echo",
                project_dir=str(tmp_path),
            )
            with TestClient(application) as shipped:
                resp = shipped.post("/api/scaffold/hooks/hook-config/claim")

        assert resp.status_code == 409, resp.text
        assert "generated, not authored" in resp.json()["detail"]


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
    Path converters such as ``{name:path}`` read as ``{name}``, and the override
    path carries both PUT and DELETE, so 11 handlers make 10 paths.
    """

    EXPECTED = {
        "/api/scaffold": {"GET"},
        "/api/scaffold/create": {"POST"},
        "/api/scaffold/untracked": {"GET"},
        "/api/scaffold/untracked/register": {"POST"},
        "/api/scaffold/untracked/{name}": {"DELETE"},
        "/api/scaffold/{name}": {"GET"},
        "/api/scaffold/{name}/claim": {"POST"},
        "/api/scaffold/{name}/diff": {"GET"},
        "/api/scaffold/{name}/framework": {"GET"},
        "/api/scaffold/{name}/override": {"PUT", "DELETE"},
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
