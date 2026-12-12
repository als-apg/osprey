"""Route-table completeness for the server-side admin gate.

``web.config_panel.enabled: false`` is enforced by hand-wired call sites:
``_require_config_panel`` (the admin gate) in each admin-only handler. The suite
that pins it (``test_config_panel_gate.py``) drives a hand-maintained literal
table of requests, which is the right shape for asserting *how* each refusal
behaves but cannot answer the question a reviewer actually has: is the table
still the whole surface? A route nobody listed is a route nobody tested.

So this module does not carry a list. It walks ``app.openapi()["paths"]`` — the
same public, version-stable enumeration
``test_scaffold_routes.py::TestRouteTable`` uses, and the only view of the app that
grows automatically when a handler is added — and requires that:

* every mutating verb under ``/api/safety-switches`` refuses with 403 when this
  is not the admin login (the read stays open: every login sees which safety
  features run, and whether it may change them), and
* every verb under ``/api/audit`` refuses with 403 when this is not the admin
  login, and
* every verb under ``/api/settings`` is walked too — the settings page is a
  viewer every login reads, so its reads are recorded as deliberately open and
  any route added there is a decision someone has to write down — and so is
  every verb under ``/api/live-switches``, whose history read answers an empty
  list off the admin login rather than a refusal —

except the routes named in :data:`DELIBERATELY_UNGATED`, which must be
*exactly* the ones that do not refuse.

That last clause is the part that makes this a gate test rather than a headcount.
Adding a route without gating it fails here; deciding a route should stay
ungated is possible, but only by writing the decision and its reason down.

The requests are synthesized from each operation's own OpenAPI schema, so a new
route needs no fixture here — and a body that is schema-valid keeps a 422 from
masquerading as a passed gate. The gate runs first in every handler, so a valid
body is never actually read.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal.routes import router
from osprey.interfaces.web_terminal.routes.agent_activity import ACTIVITY_BUFFER_MAX
from osprey.interfaces.web_terminal.routes.live_switches import router as live_switch_router
from osprey.interfaces.web_terminal.routes.safety_switches import router as safety_switch_router
from osprey.interfaces.web_terminal.routes.settings_page import router as settings_page_router

#: Verbs that author. Everything else under a mutating-only prefix is a read,
#: which the gate deliberately leaves open.
MUTATING_VERBS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

#: Prefixes whose *mutating* verbs must be gated. The safety-switch listing
#: stays open.
MUTATING_ONLY_PREFIXES = ("/api/safety-switches",)

#: Prefixes where EVERY verb must be gated, reads included. ``/api/audit`` is
#: reads-only: the ledger names every safety decision the deployment made, its
#: subjects and its sessions, so only the admin login reads it. ``/api/settings``
#: and ``/api/live-switches`` are walked so that every route under them is either
#: gated or recorded below.
ALL_VERB_PREFIXES = ("/api/audit", "/api/settings", "/api/live-switches")

#: Routes inside the walked surface that are intentionally NOT gated, each with
#: the reason it is safe for them to answer a disabled tier. Asserted to be
#: exactly the set of non-403 routes: an ungated route that is not written here
#: fails, and so does an entry here that has since been gated.
DELIBERATELY_UNGATED: dict[tuple[str, str], str] = {
    ("GET", "/api/settings"): (
        "the settings page's first screen: every login reads what governs its own "
        "session, nothing is written, and secret-marked values are refused"
    ),
    ("GET", "/api/settings/{section}"): (
        "one settings section's detail, read-only and shown to every login; an "
        "unknown section answers 404"
    ),
    ("GET", "/api/settings/channel-limits/not-listed"): (
        "pages through channel names, units and descriptions the channel database "
        "already publishes to every login; read-only"
    ),
    ("GET", "/api/live-switches/history"): (
        "the admin's own switch moves, served only by the admin's own terminal "
        "process; every other process answers an empty list, so a regular login's "
        "page reads no history rather than a refusal; read-only"
    ),
}

#: Floor on how many routes the walk must find, so an empty or truncated
#: OpenAPI document cannot green this file by finding nothing to check.
#: Two gated routes today: ``POST /api/safety-switches/{name}`` and ``GET
#: /api/audit/recent``. BUMP THIS DELIBERATELY when a route is added, as a
#: second, human acknowledgement that the surface grew.
MIN_GATED_ROUTES = 2

#: Stand-in for any ``{param}`` in a path. The gate runs ahead of the handler
#: body, so nothing ever resolves it.
_DUMMY_PARAM = "x"

_PARAM = re.compile(r"\{[^}]+\}")

BASE_CONFIG = {
    "project_name": "tier-gate-completeness",
    "control_system": {"writes_enabled": False},
    "claude_code": {"default_model": "claude-sonnet-5"},
}


# ---- app + walk ---- #


@pytest.fixture
def project_dir(tmp_path):
    """A project directory carrying a parseable ``config.yml``."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "config.yml").write_text(yaml.safe_dump(BASE_CONFIG, sort_keys=False))
    return project


def _app(project_dir) -> FastAPI:
    """The full route surface on a login that is not the admin login."""
    app = FastAPI()
    app.include_router(router)
    # The app mounts the safety-switch routes beside the shared router, not in it.
    app.include_router(safety_switch_router)
    app.include_router(live_switch_router)
    app.include_router(settings_page_router)
    app.state.config_path = project_dir / "config.yml"
    app.state.project_cwd = str(project_dir)
    app.state.agent_activity_buffer = deque(maxlen=ACTIVITY_BUFFER_MAX)
    app.state.config_panel_enabled = False
    return app


@pytest.fixture
def disabled_client(project_dir):
    """Client for the non-admin app.

    ``raise_server_exceptions=False`` so an *ungated* route that then blows up
    on the junk request is reported as its status code rather than exploding
    the walk. A crash is not a refusal, and this file's job is to say so.
    """
    with TestClient(_app(project_dir), raise_server_exceptions=False) as client:
        yield client


def _resolve(ref: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve a local ``#/components/schemas/Name`` pointer."""
    node: Any = schema
    for part in ref.lstrip("#/").split("/"):
        node = node[part]
    return node


def _dummy(node: dict[str, Any], schema: dict[str, Any], depth: int = 0) -> Any:
    """A minimal schema-valid value for *node*.

    Enough to clear FastAPI's request validation so the response reflects the
    gate rather than the body. Depth-capped because a recursive schema would
    otherwise recur forever.
    """
    if depth > 4:
        return None
    if "$ref" in node:
        return _dummy(_resolve(node["$ref"], schema), schema, depth + 1)
    if "const" in node:
        return node["const"]
    if node.get("enum"):
        return node["enum"][0]
    for combinator in ("anyOf", "oneOf", "allOf"):
        options = [opt for opt in node.get(combinator, []) if opt.get("type") != "null"]
        if options:
            return _dummy(options[0], schema, depth + 1)
    kind = node.get("type", "object")
    if kind == "object":
        properties = node.get("properties", {})
        return {
            name: _dummy(sub, schema, depth + 1)
            for name, sub in properties.items()
            if name in node.get("required", properties)
        }
    return {
        "string": "x",
        "integer": 1,
        "number": 1.0,
        "boolean": False,
        "array": [],
        "null": None,
    }.get(kind, "x")


def _body(operation: dict[str, Any], schema: dict[str, Any]) -> Any | None:
    """The JSON body to send for *operation*, or ``None`` when it takes none."""
    content = operation.get("requestBody", {}).get("content", {})
    json_schema = content.get("application/json", {}).get("schema")
    return None if json_schema is None else _dummy(json_schema, schema)


def _walk(client: TestClient) -> list[tuple[str, str, Any]]:
    """Every route this file governs, as ``(METHOD, path, body)``.

    Derived from the served OpenAPI document, never from a literal list — that
    is the entire point of the module.
    """
    schema = client.app.openapi()
    found: list[tuple[str, str, Any]] = []
    for path, operations in sorted(schema["paths"].items()):
        for verb, operation in operations.items():
            method = verb.upper()
            if path.startswith(ALL_VERB_PREFIXES) or (
                path.startswith(MUTATING_ONLY_PREFIXES) and method in MUTATING_VERBS
            ):
                found.append((method, path, _body(operation, schema)))
    return found


def _statuses(client: TestClient) -> dict[tuple[str, str], int]:
    """Status code each walked route answers a disabled tier with."""
    results: dict[tuple[str, str], int] = {}
    for method, path, body in _walk(client):
        url = _PARAM.sub(_DUMMY_PARAM, path)
        response = client.request(method, url, json=body)
        results[method, path] = response.status_code
    return results


# ---- the assertions ---- #


class TestWalkIsLoadBearing:
    """Guards against the walk itself going quiet."""

    def test_walk_finds_at_least_the_known_route_floor(self, disabled_client):
        gated = [route for route in _statuses(disabled_client) if route not in DELIBERATELY_UNGATED]
        assert len(gated) >= MIN_GATED_ROUTES, (
            f"walk found only {len(gated)} gated routes, expected at least "
            f"{MIN_GATED_ROUTES}: {sorted(gated)}"
        )

    def test_every_route_in_the_allowlist_still_exists(self, disabled_client):
        walked = {(method, path) for method, path, _ in _walk(disabled_client)}
        stale = sorted(set(DELIBERATELY_UNGATED) - walked)
        assert stale == [], f"DELIBERATELY_UNGATED names routes that no longer exist: {stale}"

    def test_allowlist_entries_carry_a_reason(self):
        blank = sorted(route for route, why in DELIBERATELY_UNGATED.items() if not why.strip())
        assert blank == [], f"allowlisted routes with no reason: {blank}"


class TestEveryWalkedRouteIsGated:
    """The completeness claim itself."""

    def test_gated_routes_all_refuse_with_403(self, disabled_client):
        statuses = _statuses(disabled_client)
        open_routes = {
            route: status
            for route, status in statuses.items()
            if status != 403 and route not in DELIBERATELY_UNGATED
        }
        assert open_routes == {}, (
            "routes answered a disabled tier without a 403 — either gate them, or "
            f"add them to DELIBERATELY_UNGATED with a reason: {open_routes}"
        )

    def test_ungated_routes_are_exactly_the_allowlist(self, disabled_client):
        statuses = _statuses(disabled_client)
        ungated = {route for route, status in statuses.items() if status != 403}
        assert ungated == set(DELIBERATELY_UNGATED), (
            "the set of routes outside the gate has drifted from the recorded "
            f"decision: found {sorted(ungated)}, recorded {sorted(DELIBERATELY_UNGATED)}"
        )


class TestWalkCatchesADroppedCallSite:
    """The mutation twins.

    A completeness test that cannot fail is worth nothing, and the failure it
    has to catch is precise: ONE handler losing its gate call while every other
    handler keeps it. Both twins simulate exactly that, by swapping the gate for
    one that refuses everything except a single chosen method-and-path.
    """

    @staticmethod
    def _gate_except(method: str, path: str, detail: str):
        """A gate that skips its refusal for one route and refuses all others."""

        def gate(request: Request) -> None:
            if request.method == method and request.url.path == path:
                return
            raise HTTPException(status_code=403, detail=detail)

        return gate

    def test_a_dropped_admin_gate_call_site_is_reported(self, disabled_client):
        target = ("GET", "/api/audit/recent")
        with patch(
            "osprey.interfaces.web_terminal.routes.audit._require_config_panel",
            self._gate_except(*target, "not the admin login"),
        ):
            statuses = _statuses(disabled_client)

        ungated = {route for route, status in statuses.items() if status != 403}
        assert target in ungated, "walk failed to notice an ungated /api/audit route"
        assert ungated == set(DELIBERATELY_UNGATED) | {target}

    def test_a_dropped_safety_switch_gate_call_site_is_reported(self, disabled_client):
        target = ("POST", "/api/safety-switches/{name}")
        with patch(
            "osprey.interfaces.web_terminal.routes.safety_switches._require_config_panel",
            self._gate_except(target[0], f"/api/safety-switches/{_DUMMY_PARAM}", "not admin"),
        ):
            statuses = _statuses(disabled_client)

        ungated = {route for route, status in statuses.items() if status != 403}
        assert target in ungated, "walk failed to notice an ungated /api/safety-switches write"
        assert ungated == set(DELIBERATELY_UNGATED) | {target}
