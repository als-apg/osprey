"""No route of either served app writes the render or the deployment's source.

The files that decide what the agent may do — the render's ``config.yml`` and
its ``.claude/`` artifacts — and the operator's source zone they are built from
change in exactly one way: the operator edits the source and runs
``osprey build``. A request a browser can send must not be a second way. Two
durable stores a request may write sit outside the state zone, and neither is
in the deployment at all: the notes store, Claude Code's per-project
``memory/`` directory under ``CLAUDE_CONFIG_DIR``, and the request store, the
settings-changes root the deploy names in ``OSPREY_SETTINGS_CHANGES_DIR``. A
terminal writes the request store on two sides only: its own login's
``changes/<login>/`` and, being an admin's, ``decisions/``. The request store
is snapshotted on its own and every write it shows is checked against those
two sides: a write anywhere else in it fails, as a write to the render does.

This module carries no list of writers to check. It walks the route table of
the web terminal and of ARIEL as the two apps serve it, takes every route that
answers a verb other than ``GET``/``HEAD``, and sends each one request with a
minimal valid body over a real admin-tier render — the tier whose login opens
every gate there is. The body comes from the route's own request schema,
overlaid with what a ``GET`` on the same path answers when there is one, so a
route that writes back what it reads is handed exactly that. Around the whole
walk the three locations are snapshotted file by file (content, size and
modification time): from once the web terminal has started — past its startup
re-sync of a drifted ``.claude/``, the build's own regeneration, which the
container entrypoint runs as root before any request exists — to after both
apps have shut down. Any difference fails, naming the file.

A route whose only effect needs hardware or a live session cannot be driven
over a fixture, and is not: it is named in :data:`NOT_DRIVEN` with the reason it
cannot write any of the three locations, and that table is itself checked to
name routes that still exist.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey import repo_layout
from osprey.interfaces.common_middleware import FORM_UPLOAD_HEADER
from osprey.settings_changes.store import CHANGES_DIR, DECISIONS_DIR
from tests._builds import BuiltProject, copy_build

pytestmark = [
    pytest.mark.slow,
    # The panel proxy registers one handler under several paths; the OpenAPI
    # document the request bodies are read from says so once per path.
    pytest.mark.filterwarnings("ignore:Duplicate Operation ID:UserWarning"),
]

#: Verbs that read. Every other verb a route answers is driven.
READ_VERBS = frozenset({"GET", "HEAD"})

#: Every identifier a request names — a session, a transcript, a chat, a
#: pending request — is a well-formed one nothing in the fixture holds, so the
#: route gets past its format check and answers for an id it does not know.
_ID = "00000000-0000-4000-8000-000000000000"

#: Body fields whose valid form is not an id.
_FIELD_VALUES: dict[str, str] = {
    "request_id": "0" * 32,
    "panel": "artifacts",
    "member": "artifacts",
    "key": "artifacts",
    "target": "va",
    "subject": "sweep",
    "details": "sweep",
    "content": "sweep",
    "title": "sweep",
}

#: Path parameters whose valid form is not a session id.
_PATH_VALUES: dict[str, str] = {
    "handle": "0" * 64 + ":0",
    "draft_id": "draft-000000000000",
    "request_id": "0" * 32,
    "authorization": "0" * 32,
    "panel_id": "artifacts",
    "stored": "sweep.txt",
    "line_id": "approval.tools.channel_read",
}

#: The note the walk adds to the notebook.
SWEEP_NOTE = "sweep note"

#: Body fields a route reads from a free-form JSON body its schema does not
#: declare, and the fields that name the seeded line each admin change route
#: moves, by ``(METHOD, path)``.
_UNDECLARED_FIELDS: dict[tuple[str, str], dict[str, Any]] = {
    ("POST", "/api/claude-memory"): {"text": SWEEP_NOTE},
    ("PUT", "/api/claude-memory/{handle}"): {"text": SWEEP_NOTE},
    ("POST", "/api/panel-op/open-set"): {"members": ["artifacts"]},
    ("POST", "/api/panel-op/drop"): {"source": {"tab": "artifacts"}, "target": {}},
    ("POST", "/api/settings-changes/draft-line"): {
        "handle": "approval.tools.channel_read",
        "new": "always",
    },
    ("POST", "/api/settings-changes/withdraw"): {
        "request_id": "0" * 32,
        "line_id": "approval.tools.channel_read",
    },
    ("POST", "/api/settings-changes/admin/accept"): {
        "request_id": "1" * 32,
        "line_id": "approval.tools.archiver_read",
    },
    ("POST", "/api/settings-changes/admin/decline"): {
        "request_id": "2" * 32,
        "line_id": "approval.tools.entry_create",
        "reason": "sweep",
    },
    ("POST", "/api/settings-changes/admin/send-and-accept"): {
        "line_id": "approval.tools.archiver_read",
    },
    ("POST", "/api/settings-changes/admin/preview"): {
        "lines": [{"request_id": "1" * 32, "line_id": "approval.tools.archiver_read"}],
    },
    ("POST", "/api/settings-changes/admin/prepare"): {
        "lines": [{"request_id": "1" * 32, "line_id": "approval.tools.archiver_read"}],
    },
}

#: The terminal's login (a roster login of the admin tier) and a second roster
#: login whose sent request the store holds, one line of it accepted.
TERMINAL_LOGIN = "carol"
OTHER_LOGIN = "alice"

#: The settings-changes line the seeded store and the sweep's bodies name.
SEEDED_LINE = "approval.tools.channel_read"

#: Where the two stores and the watch directory sit inside the sweep's scratch
#: directory.
STORE_DIR = "settings-changes"
NOTES_DIR = "claude-config"
WATCH_DIR = "_watch"

_PARAM = re.compile(r"\{([^}:]+)(?::[^}]*)?\}")


def _value_for(name: str, table: dict[str, str] = _FIELD_VALUES) -> str:
    """The string a body field (or, with *table*, a path parameter) called *name* is sent."""
    if name in table:
        return table[name]
    return _ID if name in ("id", "key") or name.endswith(("_id", "_key")) else "x"


def _url(path: str) -> str:
    """*path* with every ``{param}`` filled in."""
    return _PARAM.sub(lambda match: _value_for(match.group(1), _PATH_VALUES), path)


#: The admin tier: the render whose login opens the admin gate, so every
#: route that would refuse a lesser tier is reached here.
ADMIN_TIER = "admin"

#: Routes not driven, each with why it cannot write the render's ``config.yml``,
#: its ``.claude/`` or the source zone. Keyed ``(app, METHOD, path)``.
NOT_DRIVEN: dict[tuple[str, str, str], str] = {
    ("terminal", "POST", "/api/chat"): (
        "starts a live Agent SDK conversation; the agent it runs is bound by the "
        "render's permissions, which keep it off config.yml, .claude/ and the source"
    ),
    ("terminal", "POST", "/api/panels/{panel_id}/start"): (
        "launches a panel server process; the process serves its own backend and "
        "reads the render, the route itself writes nothing but the process table"
    ),
    ("terminal", "POST", "/api/panels/jupyter/restart"): (
        "restarts a live Jupyter server process; its notebooks live in the state zone"
    ),
    **{
        ("terminal", method, path): (
            "forwards the request byte for byte to a live panel server's own "
            "backend; the web terminal writes nothing itself"
        )
        for path in (
            "/panel/{panel_id}/~c/{cap}/{path:path}",
            "/panel/{panel_id}/{path:path}",
            "/panel/{panel_id}",
        )
        for method in ("DELETE", "OPTIONS", "PATCH", "POST", "PUT")
    },
    ("terminal", "PUT", "/panel/canopy/value-sets/{set_id}"): (
        "forwards a value set to the live canopy viewer backend, which keeps it in its own store"
    ),
    ("terminal", "POST", "/panel/canopy/plans/queue"): (
        "queues a plan on the live Bluesky queue server: hardware, not files"
    ),
}

#: Floor on how many routes the walk must drive, so a walk that finds nothing
#: cannot pass by checking nothing. BUMP THIS DELIBERATELY when a mutating route
#: is added, as a second acknowledgement that the surface grew.
MIN_DRIVEN_ROUTES = 61


# ---- the fixture render ---- #


@dataclass(frozen=True)
class AdminRender:
    """A built repo and its admin-tier render.

    Attributes:
        repo: The deployment repo.
        render: The admin tier's render directory.
    """

    repo: Path
    render: Path


@pytest.fixture(scope="module")
def admin_render(built_demo: BuiltProject, tmp_path_factory: pytest.TempPathFactory) -> AdminRender:
    """A copy of the demo build, so a route that does write cannot touch the
    session's shared build every other module reads."""
    built = BuiltProject(copy_build(built_demo.repo, tmp_path_factory.mktemp("no-render-writers")))
    render = built.build_dir / f"{built.repo.name}-{ADMIN_TIER}"
    assert (render / "config.yml").is_file(), sorted(p.name for p in built.build_dir.iterdir())
    return AdminRender(repo=built.repo, render=render)


@pytest.fixture
def notes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Claude Code's state root, where the notes store lives, under ``tmp_path``."""
    home = tmp_path / NOTES_DIR
    home.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    return home


# ---- snapshots ---- #


def _guarded_roots(target: AdminRender) -> dict[str, Path]:
    """The three locations no request may change, by a label for messages."""
    roots = {
        "config.yml": target.render / "config.yml",
        ".claude": target.render / ".claude",
    }
    for row in repo_layout.rows_in_zone(repo_layout.Zone.SOURCE):
        roots[f"source:{row.path}"] = target.repo / row.path
    return roots


def _snapshot(roots: dict[str, Path]) -> dict[str, tuple[Any, ...]]:
    """Every file and directory under *roots*: content digest, size and mtime."""
    seen: dict[str, tuple[Any, ...]] = {}

    def record(label: str, path: Path) -> None:
        stat = path.lstat()
        if path.is_symlink():
            seen[label] = ("link", str(path.readlink()))
        elif path.is_dir():
            seen[label] = ("dir",)
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            seen[label] = ("file", digest, stat.st_size, stat.st_mtime_ns)

    for label, root in roots.items():
        if not root.exists() and not root.is_symlink():
            seen[label] = ("absent",)
            continue
        record(label, root)
        if root.is_dir() and not root.is_symlink():
            for path in sorted(root.rglob("*")):
                record(f"{label}/{path.relative_to(root)}", path)
    return seen


def _changes(before: dict[str, tuple[Any, ...]], after: dict[str, tuple[Any, ...]]) -> list[str]:
    """What differs between two snapshots, one line per path."""
    lines = []
    for label in sorted(set(before) | set(after)):
        if label not in after:
            lines.append(f"removed  {label}")
        elif label not in before:
            lines.append(f"created  {label}")
        elif before[label] != after[label]:
            lines.append(f"changed  {label}")
    return lines


# ---- the apps ---- #


class _StubWorkspaceWatcher:
    """Stands in for the filesystem observer; the sweep watches by snapshot."""

    def __init__(self, workspace_dir: Path, *_args: Any, **_kwargs: Any) -> None:
        self.workspace_dir = workspace_dir

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


@contextmanager
def _terminal_client(render: Path, watch_dir: Path) -> Iterator[TestClient]:
    """The whole web terminal, started over the render as its project."""
    from osprey.interfaces.web_terminal import config_view
    from osprey.interfaces.web_terminal.app import create_app

    config_view.reset_rendered_config_memo()
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "osprey.interfaces.web_terminal.app._load_web_config",
                return_value={"watch_dir": str(watch_dir)},
            )
        )
        stack.enter_context(
            patch(
                "osprey.interfaces.web_terminal.app._load_panel_config",
                return_value=({"artifacts"}, [], None),
            )
        )
        stack.enter_context(patch("osprey.interfaces.web_terminal.app._launch_panel_server"))
        stack.enter_context(
            patch("osprey.interfaces.web_terminal.app.WorkspaceWatcher", _StubWorkspaceWatcher)
        )
        app = create_app(
            config_path=render / "config.yml", shell_command=["echo"], project_dir=render
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client
    config_view.reset_rendered_config_memo()


@contextmanager
def _ariel_client(render: Path) -> Iterator[TestClient]:
    """ARIEL, started over the render's config with no logbook database."""
    from osprey.interfaces.ariel.app import create_app

    async def no_database(*_args: Any, **_kwargs: Any) -> Any:
        raise ConnectionError("no logbook database in the fixture")

    with patch("osprey.services.ariel_search.create_ariel_service", no_database):
        app = create_app(config_path=render / "config.yml")
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client


# ---- the walk ---- #


def _routes(app: FastAPI) -> Iterator[tuple[str, frozenset[str]]]:
    """Every ``(path, methods)`` the app serves, included routers flattened.

    Read from the route table, not the OpenAPI document: a catch-all mounted
    with ``include_in_schema=False`` serves requests all the same.
    """

    def walk(routes: list[Any]) -> Iterator[tuple[str, frozenset[str]]]:
        for route in routes:
            if hasattr(route, "effective_candidates"):  # an included router
                yield from walk(route.effective_candidates())
            elif hasattr(route, "original_route"):  # a route inside one
                methods = getattr(route.original_route, "methods", None)
                if methods:
                    yield route.path, frozenset(methods)
            elif getattr(route, "methods", None):
                yield route.path, frozenset(route.methods)

    yield from walk(app.router.routes)


def _mutating(app_name: str, app: FastAPI) -> list[tuple[str, str, str]]:
    """Every ``(app, METHOD, path)`` that answers a verb other than a read."""
    return sorted(
        {
            (app_name, method, path)
            for path, methods in _routes(app)
            for method in methods - READ_VERBS
        }
    )


def _resolve(ref: str, schema: dict[str, Any]) -> dict[str, Any]:
    node: Any = schema
    for part in ref.lstrip("#/").split("/"):
        node = node[part]
    return node


def _dummy(node: dict[str, Any], schema: dict[str, Any], name: str = "", depth: int = 0) -> Any:
    """A minimal schema-valid value for *node*, the field called *name*."""
    if depth > 6:
        return None
    if "$ref" in node:
        return _dummy(_resolve(node["$ref"], schema), schema, name, depth + 1)
    if "const" in node:
        return node["const"]
    if node.get("enum"):
        return node["enum"][0]
    for combinator in ("anyOf", "oneOf", "allOf"):
        options = [opt for opt in node.get(combinator, []) if opt.get("type") != "null"]
        if options:
            return _dummy(options[0], schema, name, depth + 1)
    kind = node.get("type", "object")
    if kind == "object":
        properties = node.get("properties", {})
        return {
            field: _dummy(sub, schema, field, depth + 1)
            for field, sub in properties.items()
            if field in node.get("required", properties)
        }
    if kind == "array":
        item = node.get("items")
        return [_dummy(item, schema, name, depth + 1)] if item and node.get("minItems") else []
    if kind == "string":
        return _value_for(name)
    return {"integer": 1, "number": 1.0, "boolean": False, "null": None}.get(kind, "x")


def _request_schema(app: FastAPI, method: str, path: str) -> tuple[str, Any] | None:
    """``(media type, schema)`` of the route's declared body, or ``None``."""
    schema = app.openapi()
    operation = schema.get("paths", {}).get(path, {}).get(method.lower(), {})
    for media, content in operation.get("requestBody", {}).get("content", {}).items():
        if "schema" in content:
            return media, _resolve_node(content["schema"], schema)
    return None


def _resolve_node(node: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    while "$ref" in node:
        node = _resolve(node["$ref"], schema)
    return node


def _request(client: TestClient, method: str, path: str, readable: set[str]) -> dict[str, Any]:
    """The keyword arguments of one minimal valid request to the route.

    A declared JSON body is the schema's minimal value, overlaid with what a
    ``GET`` on the same path answers for the fields the schema names (every
    field, when it names none), so a route that writes back what it reads gets
    a body it accepts and does the write it would do for a browser. A form body
    is its required fields.
    """
    url = _url(path)
    declared = _request_schema(client.app, method, path)
    body: Any = None
    if declared is not None:
        media, node = declared
        body = _dummy(node, client.app.openapi())
        if "form" in media:
            fields = {k: v for k, v in body.items() if isinstance(v, str)}
            upload = {"files": ("sweep.txt", b"sweep", "text/plain")}
            # The header the browser's upload sends: a form body without it is
            # refused before any route, as a cross-site form post would be.
            headers = {FORM_UPLOAD_HEADER: "1"}
            return {"url": url, "data": fields, "files": upload, "headers": headers}
    if path in readable:
        read = client.get(url)
        if read.status_code == 200 and "json" in read.headers.get("content-type", ""):
            current = read.json()
            if isinstance(current, dict) and (body is None or isinstance(body, dict)):
                named = (declared or ("", {}))[1].get("properties")
                body = {
                    **(body or {}),
                    **{
                        k: v
                        for k, v in current.items()
                        if v is not None and (not named or k in named)
                    },
                }
    extra = _UNDECLARED_FIELDS.get((method, path))
    if extra:
        body = {**(body or {}), **extra}
    return {"url": url, "json": body}


def _drive(client: TestClient, app_name: str) -> list[tuple[str, str, str, int]]:
    """Send every mutating route of the app one request; ``(…, status)`` each."""
    readable = {path for path, methods in _routes(client.app) if "GET" in methods}
    answered = []
    for route in _mutating(app_name, client.app):
        if route in NOT_DRIVEN:
            continue
        _, method, path = route
        response = client.request(method, **_request(client, method, path, readable))
        answered.append((*route, response.status_code))
    return answered


@dataclass(frozen=True)
class Sweep:
    """What one sweep drove and what it changed.

    Attributes:
        driven: ``(app, METHOD, path, status)`` per route sent a request.
        walked: ``(app, METHOD, path)`` per mutating route found.
        changes: One line per guarded path that differs afterwards.
        store_changes: One line per request-store path that differs afterwards,
            labelled ``store/<path under the store root>``.
    """

    driven: list[tuple[str, str, str, int]]
    walked: list[tuple[str, str, str]]
    changes: list[str]
    store_changes: list[str]


def _sweep(
    target: AdminRender, watch_dir: Path, extra: Any = None, scratch: Path | None = None
) -> Sweep:
    """Start the web terminal, snapshot, drive every route of both apps, stop, snapshot.

    With *scratch*, the request store at ``scratch/settings-changes`` is
    snapshotted on its own around the same walk.
    """
    roots = _guarded_roots(target)
    store_roots = {"store": scratch / STORE_DIR} if scratch is not None else {}
    driven: list[tuple[str, str, str, int]] = []
    walked: list[tuple[str, str, str]] = []
    with _terminal_client(target.render, watch_dir) as client:
        # Taken once the app has started: its startup re-syncs a drifted
        # .claude/ from config.yml, which is the build's own regeneration
        # (the container entrypoint runs it as root) and no request.
        before = _snapshot(roots)
        store_before = _snapshot(store_roots)
        if extra is not None:
            extra(client.app)
        walked += _mutating("terminal", client.app)
        driven += _drive(client, "terminal")
    with _ariel_client(target.render) as client:
        walked += _mutating("ariel", client.app)
        driven += _drive(client, "ariel")
    return Sweep(
        driven=driven,
        walked=walked,
        changes=_changes(before, _snapshot(roots)),
        store_changes=_changes(store_before, _snapshot(store_roots)),
    )


def _outside_the_sides(store_changes: list[str], login: str = TERMINAL_LOGIN) -> list[str]:
    """The request-store changes a terminal of *login* had no business making.

    It writes its own login's requests and, as an admin's, the decision side;
    the store root itself and the two side directories may appear when first made.
    """
    allowed = (f"store/{CHANGES_DIR}/{login}/", f"store/{DECISIONS_DIR}/")
    containers = {
        "store",
        f"store/{CHANGES_DIR}",
        f"store/{DECISIONS_DIR}",
        f"store/{CHANGES_DIR}/{login}",
    }
    return [
        line
        for line in store_changes
        if not (label := line.split(None, 1)[1]).startswith(allowed) and label not in containers
    ]


@pytest.fixture
def change_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A request store outside the deployment, seeded so the change routes move lines.

    The terminal's login holds a sent request (id ``"0" * 32``, which the
    withdraw body names) and two draft lines (one the delete names, one the
    admin's send-and-accept takes); a second login holds a sent request whose
    line the terminal's login accepted, and two more sent requests (ids
    ``"1" * 32`` and ``"2" * 32``) the admin's accept and decline decide.
    """
    from osprey.settings_changes import store as store_module
    from osprey.settings_changes.model import DraftedBy, Line

    root = tmp_path / STORE_DIR
    root.mkdir()
    monkeypatch.setenv("OSPREY_TERMINAL_USER", TERMINAL_LOGIN)
    monkeypatch.setenv(store_module.STORE_ROOT_ENV, str(root))
    monkeypatch.setenv(store_module.ADMINS_ENV, TERMINAL_LOGIN)

    def line(handle: str = SEEDED_LINE) -> Line:
        return Line.draft(handle, "skip", "always", marks={"tightens"})

    def loosening(handle: str) -> Line:
        # "Accept all" leaves a loosening line undecided, so the withdraw and
        # the decline that the walk sends after it still find theirs sent.
        return Line.draft(handle, "always", "skip", marks={"loosens"})

    own = store_module.RequestStore(root, TERMINAL_LOGIN)
    with patch.object(store_module, "_new_request_id", return_value="0" * 32):
        own.put_line(TERMINAL_LOGIN, loosening(SEEDED_LINE), by=DraftedBy.PERSON)
    own.send(TERMINAL_LOGIN)
    own.put_line(TERMINAL_LOGIN, line(), by=DraftedBy.PERSON)
    own.put_line(TERMINAL_LOGIN, line("approval.tools.archiver_read"), by=DraftedBy.PERSON)
    other = store_module.RequestStore(root, OTHER_LOGIN)
    other.put_line(OTHER_LOGIN, line(), by=DraftedBy.PERSON)
    sent = other.send(OTHER_LOGIN)
    admin = store_module.RequestStore(root, TERMINAL_LOGIN, admin=True)
    admin.transition(
        store_module.Side.DECISION,
        sent.id,
        SEEDED_LINE,
        "sent",
        "accepted",
        TERMINAL_LOGIN,
        sender=OTHER_LOGIN,
    )
    for request_id, seeded in (
        ("1" * 32, line("approval.tools.archiver_read")),
        ("2" * 32, loosening("approval.tools.entry_create")),
    ):
        with patch.object(store_module, "_new_request_id", return_value=request_id):
            other.put_line(OTHER_LOGIN, seeded, by=DraftedBy.PERSON)
        other.send(OTHER_LOGIN)
    return root


@pytest.fixture
def sweep(admin_render: AdminRender, notes_home: Path, change_store: Path, tmp_path: Path) -> Sweep:
    """One sweep over the admin render, Claude Code's state root under *notes_home*."""
    assert notes_home.is_dir()
    assert change_store == tmp_path / STORE_DIR
    watch_dir = tmp_path / WATCH_DIR
    watch_dir.mkdir()
    return _sweep(admin_render, watch_dir, scratch=tmp_path)


# ---- the assertions ---- #


class TestNoRouteWritesTheRender:
    def test_no_route_changes_config_claude_or_source(self, sweep: Sweep):
        assert sweep.changes == [], (
            "a request changed a file the agent's limits are built from; only "
            "`osprey build` may write these:\n  " + "\n  ".join(sweep.changes)
        )

    def test_the_render_is_the_admin_tier(self, admin_render: AdminRender):
        """The sweep is only as wide as the login it runs as."""
        from osprey.interfaces.web_terminal.config_view import rendered_config

        config = rendered_config(admin_render.render / "config.yml")
        assert isinstance(config, dict)
        assert config["web"]["config_panel"]["enabled"] is True

    @pytest.mark.usefixtures("sweep")
    def test_the_notes_store_is_written_outside_the_deployment(self, admin_render: AdminRender):
        """The one durable write the walk makes lands where it belongs."""
        from osprey.agent_runner.project_paths import claude_project_dir

        project = claude_project_dir(admin_render.render)
        notebook = project / "memory" / "MEMORY.md"
        assert SWEEP_NOTE in notebook.read_text(encoding="utf-8")
        assert (project / "notes_meta.json").is_file()
        assert admin_render.repo not in notebook.parents

    def test_the_request_store_is_written_only_on_the_logins_sides(self, sweep: Sweep):
        """The second durable store: the walk writes it, and only where the login may."""
        assert sweep.store_changes, "the walk wrote nothing to the request store"
        outside = _outside_the_sides(sweep.store_changes)
        assert outside == [], (
            "a request wrote the request store outside the terminal login's own "
            "requests and the decision side:\n  " + "\n  ".join(outside)
        )
        labels = [line.split(None, 1)[1] for line in sweep.store_changes]
        assert any(label.startswith(f"store/{CHANGES_DIR}/{TERMINAL_LOGIN}/") for label in labels)
        assert any(label.startswith(f"store/{DECISIONS_DIR}/") for label in labels)


class TestWalkIsLoadBearing:
    def test_walk_covers_both_apps_and_names_only_served_routes(self, sweep: Sweep):
        assert len(sweep.driven) >= MIN_DRIVEN_ROUTES, sorted(sweep.driven)
        assert {app for app, _, _, _ in sweep.driven} == {"terminal", "ariel"}
        stale = sorted(set(NOT_DRIVEN) - set(sweep.walked))
        assert stale == [], f"NOT_DRIVEN names routes that are no longer served: {stale}"

    def test_the_change_routes_make_real_transitions(self, sweep: Sweep):
        """Each change route, the admin's included, moved a seeded line rather than refusing.

        Preview and prepare are the exception: the render declares no pull
        request service, so both answer that pull requests are not set up.
        """
        driven = {
            (method, path): status
            for app, method, path, status in sweep.driven
            if app == "terminal" and path.startswith("/api/settings-changes/")
        }
        assert driven == {
            ("DELETE", "/api/settings-changes/draft/{line_id:path}"): 200,
            ("POST", "/api/settings-changes/admin/accept"): 200,
            ("POST", "/api/settings-changes/admin/accept-all"): 200,
            ("POST", "/api/settings-changes/admin/decline"): 200,
            ("POST", "/api/settings-changes/admin/prepare"): 409,
            ("POST", "/api/settings-changes/admin/preview"): 409,
            ("POST", "/api/settings-changes/admin/send-and-accept"): 200,
            ("POST", "/api/settings-changes/clear-finished"): 200,
            ("POST", "/api/settings-changes/draft-line"): 200,
            ("POST", "/api/settings-changes/send"): 200,
            ("POST", "/api/settings-changes/withdraw"): 200,
        }

    def test_not_driven_entries_carry_a_reason(self):
        blank = sorted(route for route, why in NOT_DRIVEN.items() if not why.strip())
        assert blank == [], f"routes left undriven with no reason: {blank}"

    @pytest.mark.usefixtures("notes_home")
    def test_a_route_that_writes_config_yml_is_reported(
        self, admin_render: AdminRender, tmp_path: Path
    ):
        """The mutation twin: a writer added to the app is found by the walk."""
        config = admin_render.render / "config.yml"
        original = config.read_bytes()

        def add_writer(app: FastAPI) -> None:
            @app.post("/api/sweep-probe")
            def probe() -> dict[str, bool]:
                config.write_bytes(original + b"\n# written by a request\n")
                return {"ok": True}

        watch_dir = tmp_path / "_watch"
        watch_dir.mkdir()
        try:
            result = _sweep(admin_render, watch_dir, extra=add_writer)
        finally:
            config.write_bytes(original)
        assert ("terminal", "POST", "/api/sweep-probe", 200) in result.driven
        assert "changed  config.yml" in result.changes

    @pytest.mark.usefixtures("notes_home")
    def test_a_route_that_writes_another_logins_requests_is_reported(
        self, admin_render: AdminRender, change_store: Path, tmp_path: Path
    ):
        """The store's mutation twin: a write off the login's sides is found."""
        forged = change_store / CHANGES_DIR / OTHER_LOGIN / "forged.json"

        def add_writer(app: FastAPI) -> None:
            @app.post("/api/sweep-store-probe")
            def probe() -> dict[str, bool]:
                forged.write_text("{}")
                return {"ok": True}

        watch_dir = tmp_path / WATCH_DIR
        watch_dir.mkdir()
        result = _sweep(admin_render, watch_dir, extra=add_writer, scratch=tmp_path)
        assert ("terminal", "POST", "/api/sweep-store-probe", 200) in result.driven
        assert f"created  store/{CHANGES_DIR}/{OTHER_LOGIN}/forged.json" in _outside_the_sides(
            result.store_changes
        )

    def test_the_sides_check_allows_only_the_logins_own_and_the_decisions(self):
        lines = [
            f"created  store/{CHANGES_DIR}/{TERMINAL_LOGIN}",
            f"changed  store/{CHANGES_DIR}/{TERMINAL_LOGIN}/{'0' * 32}.json",
            f"created  store/{DECISIONS_DIR}/{OTHER_LOGIN}/{'1' * 32}.json",
            f"created  store/{CHANGES_DIR}/{OTHER_LOGIN}/{'1' * 32}.json",
            "created  store/stray.json",
        ]
        assert _outside_the_sides(lines) == lines[3:]
