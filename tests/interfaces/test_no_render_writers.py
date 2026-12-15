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

The request store is a second store, not a second build. What the build writes
for the pinned deployments is therefore what it wrote before the store existed,
apart from declared deltas. Six are named by path in :data:`_DECLARED_FILES`:
the ``watchdogs_off`` section of a render's ``settings-sources.json``; the draft
tool's allow row in an image's ``.claude/settings.json``; the request store's
group-join block in every ``entrypoint.sh``; the commented ``change_proposals``
block in an image's ``profile.yml``; and the forge client's move to
``osprey.apps.sdk.forge``, which changes the panel-builder app an image copies,
its wheels and the preset base naming it; and the notebook's shared note
definition, ``.claude/hooks/osprey_notes_entries.py``, at the render root, in
every per-login render dir and in an image's build. A seventh delta is declared
per deployment, by exact path, in :data:`_LIVE_SWITCHES_FILES`: the
live-switches service the build adds to a roster deployment with an admin
access level — its compose output, template copies, ``Dockerfile`` copies and
service config, the ``config.yml`` copies that name the service and its panel
entry, the labels override, and the services compose it starts.
An eighth delta, (h) in :data:`_DECLARED_FILES`, is the dispatch worker's
generated env file: its compose output ``services/dispatch_worker/docker-compose.yml``
and the template copies ``services/dispatch_worker/docker-compose.yml.j2`` and
``.image/<name>/build/services/dispatch_worker/docker-compose.yml.j2``, which name
``.env.dispatch-worker`` in place of the env chain and carry its digest label.
A ninth delta, (i) in :data:`_DECLARED_FILES`, is the memory guard asking before a
note is saved: ``.claude/hooks/osprey_memory_guard.py`` at the render root, in every
per-login render dir and in an image's build, and the ``.claude/settings.json`` of
the render root and every per-login render dir, which wires the guard's
``PostToolUse`` step.
A tenth delta, (j) in :data:`_DECLARED_FILES`, is the operator-secret line of
``.env.example`` at the render root, in every per-login render dir and in an
image's build, which names the live-switches and change-proposals services the
start mints ``OSPREY_TERMINAL_SECRET`` for.
An eleventh delta, (k) in :data:`_DECLARED_FILES`, is the instruction text cut
into pieces. At the render root, in every per-login render dir and in an image's
build it moves ``CLAUDE.md``, the removed ``.claude/rules/*.md``, every file under
``.claude/skills/``, the helpers ``.claude/agents/*.md``, the output style
``.claude/output-styles/*.md``, the error hook ``.claude/hooks/osprey_error_guidance.py``
that now points at the ``diagnose`` skill, the ``config.yml`` that names no rules,
the pieces record ``instruction-pieces.json`` and the removed
``docker/web-terminal-context/**``; it moves the ``services/<name>/config.yml``
copies of that config; and in an image's sources it moves the preset and tier
files that listed rules (``.osprey/preset-base/presets/*.yml`` and the
``channel-finder``, ``knowledge`` and ``logbook`` tiers, in ``tiers/`` and in the
preset base), the shared base text ``agent/context/base.md``, the operator's rule
``agent/rules/*.md`` and the image's ``README.md``, which lists ``agent/rules/``
as the operator's own.
:class:`TestTheBuildMovesOnlyByItsDeclaredDeltas` holds the person-layer golden
to that: every digest outside the declared files is compared with the one
recorded before the store and the pieces. What each of the first two deltas adds is checked by
stripping it elsewhere, over real builds: ``tests/cli/test_watchdogs_off_fact.py``
and ``tests/cli/test_draft_tool_reach.py``.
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
from tests._builds import build_demo
from tests.cli.test_person_layer_baseline import DEPLOYMENTS, MANIFEST_NAME, load_golden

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
def admin_render(tmp_path_factory: pytest.TempPathFactory) -> AdminRender:
    """A demo build of its own, so a route that does write cannot touch the
    session's shared build every other module reads."""
    built = build_demo(tmp_path_factory.mktemp("no-render-writers"))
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

    def test_the_draft_tool_reaches_only_the_draft_line_and_the_draftable_list(self):
        """The panel token's only ways into settings changes are the draft tool's two."""
        from osprey.interfaces import web_auth

        reached = {
            (method, path)
            for method, path in web_auth.panel_tier_routes()
            if path.startswith("/api/settings-changes")
        }
        assert reached == {
            ("POST", "/api/settings-changes/draft-line"),
            ("GET", "/api/settings-changes/draftable"),
        }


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


#: The files of the declared deltas (a)–(f) and (h)–(k), each by path. A manifest beside one of
#: them is left out with it (:func:`_is_declared`).
_DECLARED_FILES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        # (a) the watchdogs_off section of a render's sources file.
        r"^(?:.+/)?settings-sources\.json$",
        # (b) the draft tool's allow row in an image's settings file.
        r"^\.image/[^/]+/build/\.claude/settings\.json$",
        # (c) the request store's group-join block in every render's and image's entrypoint.
        r"^(?:[^/]+/)?entrypoint\.sh$",
        r"^\.image/[^/]+/build/entrypoint\.sh$",
        # (d) the commented change_proposals block in an image's profile.
        r"^\.image/[^/]+/profile\.yml$",
        # (e) the forge client's move to osprey.apps.sdk.forge: the panel-builder app
        # copied into an image, its wheels and the preset base naming it.
        r"^\.image/[^/]+/apps/panel-builder/\.provenance$",
        r"^\.image/[^/]+/apps/panel-builder/panel_builder_app/(?:forge|proposal|server)\.py$",
        r"^\.image/[^/]+/\.osprey/preset-base/apps\.yml$",
        r"^(?:\.image/[^/]+/)?osprey-deployment-packages/panel_builder-0\.1\.0-py3-none-any\.whl$",
        # (f) the notebook's shared note definition, beside the hooks of every render
        # root, every per-login render dir and every image's build.
        r"^(?:[^/]+/)?\.claude/hooks/osprey_notes_entries\.py$",
        r"^\.image/[^/]+/build/\.claude/hooks/osprey_notes_entries\.py$",
        # (h) the dispatch worker's generated env file: its compose output and the
        # template copies of the services tree and an image's build.
        r"^(?:\.image/[^/]+/build/)?services/dispatch_worker/docker-compose\.yml(?:\.j2)?$",
        # (i) the memory guard asking before a note is saved: the guard itself at every
        # render root, per-login render dir and image's build, and the settings file of
        # every render root and per-login render dir, which wires its PostToolUse step
        # (an image's build settings file is (b)).
        r"^(?:[^/]+/)?\.claude/hooks/osprey_memory_guard\.py$",
        r"^\.image/[^/]+/build/\.claude/hooks/osprey_memory_guard\.py$",
        r"^(?:[^/]+/)?\.claude/settings\.json$",
        # (j) the operator-secret line of the env example at every render root,
        # per-login render dir and image's build.
        r"^(?:[^/]+/)?\.env\.example$",
        r"^\.image/[^/]+/build/\.env\.example$",
        # (k) the instruction text cut into pieces. In every render root, per-login render
        # dir and image's build: the always-on file, the removed rules, the skills, the
        # helpers, the output style, the error hook's pointer, the config naming no
        # rules, and the pieces record; the removed web-terminal context; the services'
        # config copies; and the sources an image copies: preset and tier files, the
        # shared base text, the operator's rule and the image's README.
        r"^(?:[^/]+/)?CLAUDE\.md$",
        r"^\.image/[^/]+/build/CLAUDE\.md$",
        r"^(?:[^/]+/)?\.claude/rules/[^/]+\.md$",
        r"^\.image/[^/]+/build/\.claude/rules/[^/]+\.md$",
        r"^(?:[^/]+/)?\.claude/skills/[^/]+/.+$",
        r"^\.image/[^/]+/build/\.claude/skills/[^/]+/.+$",
        r"^(?:[^/]+/)?\.claude/agents/[^/]+\.md$",
        r"^\.image/[^/]+/build/\.claude/agents/[^/]+\.md$",
        r"^(?:[^/]+/)?\.claude/output-styles/[^/]+\.md$",
        r"^\.image/[^/]+/build/\.claude/output-styles/[^/]+\.md$",
        r"^(?:[^/]+/)?\.claude/hooks/osprey_error_guidance\.py$",
        r"^\.image/[^/]+/build/\.claude/hooks/osprey_error_guidance\.py$",
        r"^(?:[^/]+/)?config\.yml$",
        r"^\.image/[^/]+/build/config\.yml$",
        r"^services/[^/]+/config\.yml$",
        r"^(?:[^/]+/)?instruction-pieces\.json$",
        r"^\.image/[^/]+/build/instruction-pieces\.json$",
        r"^(?:[^/]+/)?docker/web-terminal-context/.+$",
        r"^\.image/[^/]+/build/docker/web-terminal-context/.+$",
        r"^\.image/[^/]+/\.osprey/preset-base/presets/[^/]+\.yml$",
        r"^\.image/[^/]+/(?:\.osprey/preset-base/)?tiers/(?:channel-finder|knowledge|logbook)\.yml$",
        r"^\.image/[^/]+/agent/context/base\.md$",
        r"^\.image/[^/]+/agent/rules/[^/]+\.md$",
        r"^\.image/[^/]+/README\.md$",
    )
)

#: (g) The live-switches service, which the build adds to a roster deployment with
#: an admin access level, by deployment and each by exact path: its compose
#: output, template and ``Dockerfile`` copies and service config; the
#: ``config.yml`` copies that name the service and its door-only panel entry
#: (the deployment's, its image's, its services', and each render that carries
#: the entry); the labels override that lists it; and, where it is the first
#: service, the services compose. hello-world is single-user and moves by none.
_LIVE_SWITCHES_FILES: dict[str, frozenset[str]] = {
    "demo": frozenset(
        {
            ".image/demo-admin/build/config.yml",
            ".image/demo/build/config.yml",
            ".image/demo/build/services/live_switches/.dockerignore",
            ".image/demo/build/services/live_switches/.osprey-layer-anchor",
            ".image/demo/build/services/live_switches/Dockerfile",
            ".image/demo/build/services/live_switches/docker-compose.yml.j2",
            "config.yml",
            "demo-admin/config.yml",
            "osprey-labels.override.yml",
            "services/archive/config.yml",
            "services/archiver_recorder/config.yml",
            "services/bluesky/config.yml",
            "services/bluesky_web/config.yml",
            "services/event_dispatcher/config.yml",
            "services/graphdb/config.yml",
            "services/live_switches/.dockerignore",
            "services/live_switches/.osprey-layer-anchor",
            "services/live_switches/Dockerfile",
            "services/live_switches/config.yml",
            "services/live_switches/docker-compose.yml",
            "services/live_switches/docker-compose.yml.j2",
            "services/mongodb/config.yml",
            "services/panel-builder/config.yml",
            "services/postgresql/config.yml",
            "services/qmd/config.yml",
            "services/server_fleet/config.yml",
            "services/virtual_accelerator/config.yml",
        }
    ),
    "person-layer-fixture": frozenset(
        {
            ".image/pl-readonly/build/config.yml",
            ".image/pl/build/config.yml",
            ".image/pl/build/services/live_switches/.dockerignore",
            ".image/pl/build/services/live_switches/.osprey-layer-anchor",
            ".image/pl/build/services/live_switches/Dockerfile",
            ".image/pl/build/services/live_switches/docker-compose.yml.j2",
            "config.yml",
            "osprey-labels.override.yml",
            "pl-readonly/config.yml",
            "services/docker-compose.yml",
            "services/live_switches/.dockerignore",
            "services/live_switches/.osprey-layer-anchor",
            "services/live_switches/Dockerfile",
            "services/live_switches/config.yml",
            "services/live_switches/docker-compose.yml",
            "services/live_switches/docker-compose.yml.j2",
        }
    ),
}

#: Per deployment, the fingerprint of every golden path and digest outside the
#: declared deltas (:func:`_outside_the_deltas`), as the build recorded them at the
#: sync of main into the instruction pieces' base (d69bcc6ea5). The deltas cover every
#: path the request store and the instruction pieces write, so these equal the build
#: before both on that base. Changing one declares another delta: name it in the module docstring and
#: PLAN.md's Guards line. :func:`_record` says how to recompute both records.
_OUTSIDE_THE_DELTAS_BEFORE_THE_STORE: dict[str, str] = {
    "hello-world": "07226db482f5fc12297f3b5e292c82ca99dafc3ab5770ce842ee950c86b54bf4",
    "demo": "fe62dfe1621889c14a53daaa63bb3291680202e09b00d3674beb5d363857f46e",
    "person-layer-fixture": "5adaa6358e04db111cf03c6a099b881c743cc404f42a98f3efcf683122452793",
}

#: The same digests per area (:func:`_area`), so a failure names where the build moved.
_AREAS_BEFORE_THE_STORE: dict[str, dict[str, str]] = {
    "hello-world": {
        ".claude": "9b2567713693",
        ".dockerignore": "64338d2bc260",
        ".gitignore": "f11a141b2fcf",
        ".image/hello-world": "4de0e2861508",
        ".mcp.json": "dc27f7c1a909",
        "Dockerfile": "b45a3935d6ba",
        "README.md": "d7a04aa78e11",
        "_mcp_servers": "cee98627487e",
        "data": "5723ae5276c8",
        "env-chain.json": "76c7ee6445a8",
        "facility.json": "d0a6f80999ff",
        "osprey-labels.override.yml": "d50b9a301a2c",
        "services": "ee62bb553868",
        "web_terminals": "049df41a8919",
    },
    "demo": {
        ".claude": "cda49b503d39",
        ".dockerignore": "64338d2bc260",
        ".gitignore": "f11a141b2fcf",
        ".image/demo": "b2b0a5917261",
        ".image/demo-admin": "485b401beb85",
        ".image/demo-channel-finder": "6910b75ee980",
        ".image/demo-knowledge": "27b1cd685a13",
        ".image/demo-logbook": "c8a5e208ede1",
        ".image/demo-readonly": "609f184226b7",
        ".image/demo-readwrite": "60b0ea30f7d6",
        ".mcp.json": "d0681df23390",
        "Dockerfile": "2853dc604521",
        "README.md": "4ba8be3b120f",
        "data": "fa1afaf99af6",
        "demo-admin": "9afb4d5b21ab",
        "demo-channel-finder": "64e24a2abc73",
        "demo-knowledge": "88b7151fe3ce",
        "demo-logbook": "858892a9aa98",
        "demo-readonly": "f1a667369494",
        "demo-readwrite": "ce0db4cd7e46",
        "env-chain.json": "e37e0d44d6e4",
        "facility.json": "a97ace693af1",
        "osprey-deployment-packages": "97a5ea521ec0",
        "services": "e6ef227b2ffd",
        "triggers.yml": "07d7fb000125",
        "web_terminals": "ebbc81d3604e",
    },
    "person-layer-fixture": {
        ".claude": "9b2567713693",
        ".dockerignore": "64338d2bc260",
        ".gitignore": "f11a141b2fcf",
        ".image/pl": "0951cde7e4bf",
        ".image/pl-readonly": "ba2285d6b4cb",
        ".mcp.json": "dc27f7c1a909",
        "Dockerfile": "3498fa434a1b",
        "README.md": "d96e47ae94f8",
        "data": "6845148f9588",
        "env-chain.json": "8070e54eb8aa",
        "facility.json": "d9de259a2a86",
        "pl-readonly": "3756d26b0f65",
        "services": "32477c19e5c1",
    },
}


def _is_declared(path: str, files: dict[str, str]) -> bool:
    """Whether ``path`` is a declared delta's file, or the manifest beside one.

    A manifest is judged by its place, not by what moved: it pins the files beside
    it, so it moves whenever a declared file there does, and every neighbour outside
    the declared files is compared on its own.
    """
    if any(pattern.match(path) for pattern in _DECLARED_FILES):
        return True
    folder, _, name = path.rpartition("/")
    if name != MANIFEST_NAME:
        return False
    return any(
        other.rpartition("/")[0] == folder and any(p.match(other) for p in _DECLARED_FILES)
        for other in files
    )


def _area(path: str) -> str:
    """Where a path sits: its top-level entry, or an image's ``.image/<name>``."""
    parts = path.split("/")
    return "/".join(parts[:2]) if parts[0] == ".image" and len(parts) > 2 else parts[0]


def _fingerprint(entries: list[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for path, value in sorted(entries):
        digest.update(f"{path}\0{value}\n".encode())
    return digest.hexdigest()


def _outside(files: dict[str, str], deployment: str | None = None) -> list[tuple[str, str]]:
    exact = _LIVE_SWITCHES_FILES.get(deployment or "", frozenset())
    return [
        (path, value)
        for path, value in files.items()
        if path not in exact and not _is_declared(path, files)
    ]


def _outside_the_deltas(files: dict[str, str], deployment: str | None = None) -> str:
    """One fingerprint of every path and digest that no declared delta may move."""
    return _fingerprint(_outside(files, deployment))


def _areas(files: dict[str, str], deployment: str | None = None) -> dict[str, str]:
    """A short fingerprint of the paths outside the deltas, per area."""
    grouped: dict[str, list[tuple[str, str]]] = {}
    for path, value in _outside(files, deployment):
        grouped.setdefault(_area(path), []).append((path, value))
    return {area: _fingerprint(entries)[:12] for area, entries in sorted(grouped.items())}


def _record(golden: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Both records of the build before the store, from a golden.

    Regenerate the golden at the recorded commit in a detached worktree under
    ``.claude/scratch/``, read the records from it, then remove the worktree::

        git worktree add --detach .claude/scratch/golden-d69bcc6 d69bcc6ea5
        cd .claude/scratch/golden-d69bcc6 && \\
            PYTHONPATH=src:.:packages/osprey-connectors/tests \\
            <this tree>/.venv/bin/python tests/cli/test_person_layer_baseline.py
        cd <this tree> && ./.venv/bin/python -c "import json; \\
            from tests.interfaces.test_no_render_writers import _record; \\
            print(_record(json.load(open(\\
            '.claude/scratch/golden-d69bcc6/tests/cli/golden/person_layer_baseline.json'))))"
        git worktree remove --force .claude/scratch/golden-d69bcc6
    """
    deployments = golden["deployments"]
    return (
        {name: _outside_the_deltas(d["files"], name) for name, d in deployments.items()},
        {name: _areas(d["files"], name) for name, d in deployments.items()},
    )


def _moved_areas(before: dict[str, str], now: dict[str, str]) -> list[str]:
    return sorted(area for area in before.keys() | now.keys() if before.get(area) != now.get(area))


class TestTheBuildMovesOnlyByItsDeclaredDeltas:
    @pytest.mark.parametrize("deployment", DEPLOYMENTS)
    def test_nothing_outside_the_declared_deltas_moved(self, deployment: str):
        files = load_golden()["deployments"][deployment]["files"]
        moved = _moved_areas(_AREAS_BEFORE_THE_STORE[deployment], _areas(files, deployment))
        assert (
            _outside_the_deltas(files, deployment)
            == _OUTSIDE_THE_DELTAS_BEFORE_THE_STORE[deployment]
        ), (
            f"{deployment}: files outside the declared deltas are added, removed or built "
            f"differently than before the request store, under: {', '.join(moved) or '?'}. "
            "Regenerate the golden at d69bcc6ea5 (see _OUTSIDE_THE_DELTAS_BEFORE_THE_STORE) "
            "and diff it with golden/person_layer_baseline.json for the files."
        )

    def test_the_record_covers_every_deployment_the_golden_records(self):
        assert set(_OUTSIDE_THE_DELTAS_BEFORE_THE_STORE) == set(DEPLOYMENTS)
        assert set(_AREAS_BEFORE_THE_STORE) == set(DEPLOYMENTS)

    def test_only_the_declared_files_and_their_manifests_are_left_out(self):
        declared = [
            "settings-sources.json",
            "alice/settings-sources.json",
            ".image/alice/build/.claude/settings.json",
            "entrypoint.sh",
            "alice/entrypoint.sh",
            ".image/alice/build/entrypoint.sh",
            ".image/alice/profile.yml",
            ".image/alice/apps/panel-builder/.provenance",
            ".image/alice/apps/panel-builder/panel_builder_app/forge.py",
            ".image/alice/apps/panel-builder/panel_builder_app/proposal.py",
            ".image/alice/apps/panel-builder/panel_builder_app/server.py",
            ".image/alice/.osprey/preset-base/apps.yml",
            "osprey-deployment-packages/panel_builder-0.1.0-py3-none-any.whl",
            ".image/alice/osprey-deployment-packages/panel_builder-0.1.0-py3-none-any.whl",
            ".claude/hooks/osprey_notes_entries.py",
            "alice/.claude/hooks/osprey_notes_entries.py",
            ".image/alice/build/.claude/hooks/osprey_notes_entries.py",
            "services/dispatch_worker/docker-compose.yml",
            "services/dispatch_worker/docker-compose.yml.j2",
            ".image/alice/build/services/dispatch_worker/docker-compose.yml.j2",
            ".claude/hooks/osprey_memory_guard.py",
            "alice/.claude/hooks/osprey_memory_guard.py",
            ".image/alice/build/.claude/hooks/osprey_memory_guard.py",
            ".claude/settings.json",
            "alice/.claude/settings.json",
            ".env.example",
            "alice/.env.example",
            ".image/alice/build/.env.example",
            "CLAUDE.md",
            "alice/CLAUDE.md",
            ".image/alice/build/CLAUDE.md",
            ".claude/rules/safety.md",
            "alice/.claude/rules/safety.md",
            ".image/alice/build/.claude/rules/safety.md",
            ".claude/skills/diagnose/SKILL.md",
            "alice/.claude/skills/canopy-screens/references/examples/a.screen.json",
            ".image/alice/build/.claude/skills/setup-mode/SKILL.md",
            ".claude/agents/logbook-search.md",
            "alice/.claude/agents/logbook-search.md",
            ".image/alice/build/.claude/agents/logbook-search.md",
            ".claude/output-styles/control-operator.md",
            "alice/.claude/output-styles/control-operator.md",
            ".image/alice/build/.claude/output-styles/control-operator.md",
            ".claude/hooks/osprey_error_guidance.py",
            "alice/.claude/hooks/osprey_error_guidance.py",
            ".image/alice/build/.claude/hooks/osprey_error_guidance.py",
            "config.yml",
            "alice/config.yml",
            ".image/alice/build/config.yml",
            "services/dispatch_worker/config.yml",
            "instruction-pieces.json",
            "alice/instruction-pieces.json",
            ".image/alice/build/instruction-pieces.json",
            "docker/web-terminal-context/base.md",
            "docker/web-terminal-context/alice/.gitkeep",
            "alice/docker/web-terminal-context/base.md",
            ".image/alice/build/docker/web-terminal-context/base.md",
            ".image/alice/.osprey/preset-base/presets/demo.yml",
            ".image/alice/.osprey/preset-base/tiers/knowledge.yml",
            ".image/alice/tiers/channel-finder.yml",
            ".image/alice/tiers/logbook.yml",
            ".image/alice/agent/context/base.md",
            ".image/alice/agent/rules/facility.md",
            ".image/alice/README.md",
            MANIFEST_NAME,
            f"alice/{MANIFEST_NAME}",
            f".image/alice/build/{MANIFEST_NAME}",
        ]
        compared = [
            ".claude/hooks/osprey_approval.py",
            "alice/.claude/agents/settings.json",
            ".image/alice/.claude/hooks/osprey_memory_guard.py",
            ".image/alice/build/Dockerfile",
            ".image/alice/.env.example",
            ".image/alice/build/.claude/hooks/entrypoint.sh",
            ".image/alice/.claude/hooks/osprey_notes_entries.py",
            ".image/alice/tiers/profile.yml",
            ".image/alice/apps/panel-builder/panel_builder_app/__init__.py",
            ".image/alice/apps/other/.provenance",
            "apps/panel-builder/panel_builder_app/server.py",
            ".osprey/preset-base/apps.yml",
            "osprey-deployment-packages/other-0.1.0-py3-none-any.whl",
            f"services/archive/{MANIFEST_NAME}",
            "services/event_dispatcher/docker-compose.yml",
            "README.md",
            "data/canopy/config.yml",
            ".claude/skills/README.md",
            ".claude/agents/logbook-search/settings.json",
            ".image/alice/CLAUDE.md",
            ".image/alice/.claude/skills/diagnose/SKILL.md",
            ".image/alice/.claude/rules/safety.md",
            ".image/alice/config.yml",
            ".image/alice/tiers/admin.yml",
            ".image/alice/.osprey/preset-base/tiers/readonly.yml",
            ".image/alice/agent/context/alice/extra.md",
            ".image/alice/agent/mcp_servers/server.yml",
            ".image/alice/build/README.md",
            "web_terminals/alice/instruction-pieces.json",
        ]
        files = dict.fromkeys(declared + compared, "0" * 64)
        assert sorted(path for path in files if not _is_declared(path, files)) == sorted(compared)

    def test_the_live_switches_delta_leaves_out_its_paths_in_its_deployment_only(self):
        files = {
            "osprey-labels.override.yml": "0" * 64,
            "services/live_switches/Dockerfile": "0" * 64,
        }
        moved = {
            "osprey-labels.override.yml": "1" * 64,
            "services/live_switches/Dockerfile": "1" * 64,
        }
        assert _outside_the_deltas(moved, "demo") == _outside_the_deltas(files, "demo")
        assert _outside_the_deltas(moved, "hello-world") != _outside_the_deltas(
            files, "hello-world"
        )
        assert _outside_the_deltas(moved) != _outside_the_deltas(files)
        assert "osprey-labels.override.yml" not in _LIVE_SWITCHES_FILES.get(
            "hello-world", frozenset()
        )

    def test_a_move_outside_the_deltas_changes_the_fingerprint_and_one_inside_does_not(self):
        files = {"entrypoint.sh": "0" * 64, MANIFEST_NAME: "0" * 64, "Dockerfile": "0" * 64}
        before = _outside_the_deltas(files)
        assert _outside_the_deltas({**files, "entrypoint.sh": "1" * 64}) == before
        assert _outside_the_deltas({**files, MANIFEST_NAME: "1" * 64}) == before
        assert _outside_the_deltas({**files, "Dockerfile": "1" * 64}) != before
        assert _outside_the_deltas({**files, "forge.py": "0" * 64}) != before
        assert _outside_the_deltas({"entrypoint.sh": "0" * 64, MANIFEST_NAME: "0" * 64}) != before

    def test_a_failure_names_the_areas_that_moved(self):
        files = {
            "Dockerfile": "0" * 64,
            ".image/alice/build/Dockerfile": "0" * 64,
            ".image/bob/build/Dockerfile": "0" * 64,
            "entrypoint.sh": "0" * 64,
        }
        before = _areas(files)
        assert ".image/alice" in before and "entrypoint.sh" not in before
        now = {**files, ".image/bob/build/Dockerfile": "1" * 64, "entrypoint.sh": "1" * 64}
        del now["Dockerfile"]
        now["services/new.j2"] = "0" * 64
        assert _moved_areas(before, _areas(now)) == [".image/bob", "Dockerfile", "services"]


#: The paths each later declared delta writes, by the pattern that declares them: the
#: notebook's note definition (f), the dispatch worker's compose (h), the memory
#: guard (i), the env example (j) and the instruction pieces (k), kind by kind. Each is
#: held to the golden below, so a delta cannot be declared for files the build no
#: longer writes, nor leave a file of the build undeclared.
_DELTA_FILES: dict[str, re.Pattern[str]] = {
    "notes entries": re.compile(r"(?:^|/)\.claude/hooks/osprey_notes_entries\.py$"),
    "dispatch worker compose": re.compile(r"(?:^|/)services/dispatch_worker/docker-compose\.yml"),
    "memory guard": re.compile(r"(?:^|/)\.claude/hooks/osprey_memory_guard\.py$"),
    "env example": re.compile(r"(?:^|/)\.env\.example$"),
    "always-on file": re.compile(r"(?:^|/)CLAUDE\.md$"),
    "skills": re.compile(r"(?:^|/)\.claude/skills/[^/]+/.+$"),
    "helpers": re.compile(r"(?:^|/)\.claude/agents/[^/]+\.md$"),
    "output style": re.compile(r"(?:^|/)\.claude/output-styles/[^/]+\.md$"),
    "error hook": re.compile(r"(?:^|/)\.claude/hooks/osprey_error_guidance\.py$"),
    "config naming no rules": re.compile(r"(?:^|/)config\.yml$"),
    "pieces record": re.compile(r"(?:^|/)instruction-pieces\.json$"),
    "image instruction sources": re.compile(
        r"^\.image/[^/]+/(?:\.osprey/preset-base/presets/[^/]+\.yml"
        r"|(?:\.osprey/preset-base/)?tiers/(?:channel-finder|knowledge|logbook)\.yml"
        r"|agent/context/base\.md|agent/rules/[^/]+\.md|README\.md)$"
    ),
}

#: The deltas a deployment writes no file of, each with why.
_DELTA_ABSENT: dict[tuple[str, str], str] = {
    ("dispatch worker compose", "hello-world"): "only the demo deploys the dispatch worker",
    (
        "dispatch worker compose",
        "person-layer-fixture",
    ): "only the demo deploys the dispatch worker",
    ("helpers", "hello-world"): "only the demo renders helpers",
    ("helpers", "person-layer-fixture"): "only the demo renders helpers",
    ("image instruction sources", "person-layer-fixture"): (
        "the fixture's images copy no preset, tier, base text or rule"
    ),
}

#: The files delta (k) removes from every render: the rules the pieces replace and the
#: web-terminal context the per-login build replaces. The golden holds none of them,
#: so stripping them is the golden itself; :data:`_DECLARED_FILES` still declares them,
#: as the build before the pieces wrote them.
_REMOVED_BY_THE_PIECES: dict[str, re.Pattern[str]] = {
    "rules": re.compile(r"(?:^|/)\.claude/rules/"),
    "web-terminal context": re.compile(r"(?:^|/)docker/web-terminal-context/"),
}

_SETUP_SKILL = re.compile(r"(?:^|/)\.claude/skills/setup-mode/SKILL\.md$")


def _golden_files(deployment: str) -> dict[str, str]:
    return load_golden()["deployments"][deployment]["files"]


class TestTheLaterDeltasAreStrippedAndTheSetupSkillIsPinned:
    @pytest.mark.parametrize("delta", sorted(_DELTA_FILES))
    @pytest.mark.parametrize("deployment", DEPLOYMENTS)
    def test_stripping_a_delta_leaves_the_pinned_fingerprint(self, delta: str, deployment: str):
        files = _golden_files(deployment)
        pattern = _DELTA_FILES[delta]
        held = {path for path in files if pattern.search(path)}
        absent = _DELTA_ABSENT.get((delta, deployment))
        if absent:
            assert not held, absent
            return
        assert held, f"{deployment} records no {delta} file"
        assert all(_is_declared(path, files) for path in held), sorted(held)
        stripped = {path: value for path, value in files.items() if path not in held}
        assert _outside_the_deltas(stripped, deployment) == _outside_the_deltas(files, deployment)
        assert (
            _outside_the_deltas(stripped, deployment)
            == _OUTSIDE_THE_DELTAS_BEFORE_THE_STORE[deployment]
        )

    @pytest.mark.parametrize("deployment", DEPLOYMENTS)
    def test_a_moved_delta_file_never_moves_the_fingerprint(self, deployment: str):
        files = _golden_files(deployment)
        before = _outside_the_deltas(files, deployment)
        for pattern in _DELTA_FILES.values():
            moved = {
                path: ("1" * 64 if pattern.search(path) else value) for path, value in files.items()
            }
            assert _outside_the_deltas(moved, deployment) == before

    @pytest.mark.parametrize("removed", sorted(_REMOVED_BY_THE_PIECES))
    @pytest.mark.parametrize("deployment", DEPLOYMENTS)
    def test_the_files_the_pieces_remove_are_gone_and_declared(self, removed: str, deployment: str):
        pattern = _REMOVED_BY_THE_PIECES[removed]
        assert not [path for path in _golden_files(deployment) if pattern.search(path)]
        examples = {
            "rules": (".claude/rules/safety.md", "alice/.claude/rules/timezone.md"),
            "web-terminal context": (
                "docker/web-terminal-context/base.md",
                ".image/alice/build/docker/web-terminal-context/bob/.gitkeep",
            ),
        }[removed]
        assert all(pattern.search(path) and _is_declared(path, {}) for path in examples)

    def test_the_setup_mode_skill_moves_only_as_the_pieces_delta(self):
        """The setup-mode skill was compared on its own; the pieces rewrite it, so it is
        declared with every skill, and the golden pins its text in both admin renders."""
        files = _golden_files("demo")
        skills = sorted(path for path in files if _SETUP_SKILL.search(path))
        assert skills == [
            ".image/demo-admin/build/.claude/skills/setup-mode/SKILL.md",
            "demo-admin/.claude/skills/setup-mode/SKILL.md",
        ]
        assert all(_is_declared(path, files) for path in skills), skills
        before = _outside_the_deltas(files, "demo")
        assert before == _OUTSIDE_THE_DELTAS_BEFORE_THE_STORE["demo"]
        for path in skills:
            assert _outside_the_deltas({**files, path: "1" * 64}, "demo") == before, path
