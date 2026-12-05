"""App factories for the multi-user pages the screenshot registry captures.

Each factory takes no argument and returns an ASGI app a
``standalone_interface`` recipe boots: the page a deployment serves, built by
the code that serves it, on state that never changes between runs.

* :func:`landing_app` and :func:`sign_in_app` — the landing page and the
  password sign-in page of the ``demo`` preset. Both come from one throwaway
  ``osprey init`` + ``osprey build`` (:func:`demo_web_tier`): the landing page
  is the one the build renders, and the sign-in service runs on the environment
  the build gives it. No container starts.
* :func:`history_app` — the history page on a canned agent record, behind a
  stand-in for the web tier that signs the request in as ``alice``.

The context managers here are ``hermetic_hub`` recipes: :func:`activity_hub`,
the web terminal with one recorded session behind its Activity page, and
:func:`requests_receiver_hub` / :func:`requests_person_hub`, carol's and
alice's terminals over one record holding the demo's seeded requests, and
:func:`requests_problem_receiver_hub`, carol's terminal over the same record
and alice's Problem with its session attached, on a deployment naming a
tracker, drafting through a stub completion.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

from docs.screenshots.recipes import ACTIVITY_SESSION, HISTORY_SESSION

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from docs.screenshots.contact_sheet import HermeticHub
    from fastapi import FastAPI

# The demo pins the light theme; a theme family lets both pages follow the
# browser's colour scheme, so one build serves the light and the dark capture.
_THEME_FAMILY = "main"
_PROJECT_NAME = "docshots-pages"


@dataclass(frozen=True)
class WebTier:
    """What the demo build renders for its web tier."""

    landing_html: str
    auth_env: Mapping[str, str]
    """The sign-in service's environment, as its compose entry carries it."""
    config: Mapping[str, Any] | None = None
    """The config the build wrote (``build/config.yml``): roster, request standing."""


@cache
def demo_web_tier() -> WebTier:
    """Render the demo preset's web tier once per run, in a throwaway repo.

    Raises :class:`~docs.screenshots.capture.ScreenshotSkip` when the
    ``osprey`` CLI is missing or a step fails.
    """
    import yaml
    from docs.screenshots.capture import ScreenshotSkip, _run_stack_step

    from osprey.deployment.web_terminals.artifacts import resolve_render_inputs
    from osprey.deployment.web_terminals.render import render_web_terminals

    build_root = Path(tempfile.mkdtemp(prefix="osprey-docshot-pages-"))
    project_dir = build_root / _PROJECT_NAME
    try:
        _run_stack_step(
            [
                "osprey",
                "init",
                str(project_dir),
                "--preset",
                "demo",
                "--no-git",
                "--set",
                f"config.web.theme={_THEME_FAMILY}",
            ],
            cwd=None,
            what="create the demo repo",
        )
        _run_stack_step(
            ["osprey", "build", "--skip-deps", "--dev"], cwd=project_dir, what="build the demo"
        )
        config = yaml.safe_load((project_dir / "build" / "config.yml").read_text(encoding="utf-8"))
        rendered = render_web_terminals(config, **resolve_render_inputs(config, project_dir))
    finally:
        shutil.rmtree(build_root, ignore_errors=True)

    compose = yaml.safe_load(rendered["docker-compose.web.yml"]) or {}
    auth = (compose.get("services") or {}).get("auth") or {}
    auth_env = dict(pair.split("=", 1) for pair in auth.get("environment") or [] if "=" in pair)
    if not auth_env:
        raise ScreenshotSkip("the demo build rendered no sign-in service")
    return WebTier(landing_html=rendered["nginx/landing.html"], auth_env=auth_env, config=config)


def landing_app() -> FastAPI:
    """Serve the landing page the demo build renders, at ``/``."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    html = demo_web_tier().landing_html
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def landing() -> str:
        return html

    return app


def sign_in_app() -> FastAPI:
    """The sign-in service on the demo build's environment.

    The build leaves the signing secret to the deployment's ``.env.auth``; the
    page needs one to be served, and no capture signs in with it.
    """
    from osprey.interfaces.web_auth import mint_secret
    from osprey.services.auth_sidecar.app import ENV_SESSION_SECRET, create_app

    return create_app({**demo_web_tier().auth_env, ENV_SESSION_SECRET: mint_secret()})


# ---------------------------------------------------------------------------
# The history page, on a canned record
# ---------------------------------------------------------------------------

_PERSON = "alice"
_PROMPT = "BPM 5 reads high in x. Is it the orbit or the monitor? Fix it if it is the orbit."
_ANSWER = (
    "BPM 5 reads 0.41 mm in x while BPM 4 and BPM 6 read 0.02 mm and 0.03 mm, so the offset "
    "is local to BPM 5. The 14 A corrector step that would cancel it is outside the "
    "channel's limits (-12 A to 12 A) and was refused. Nothing was written."
)


def _node(kind: str, second: int, body: Any, **extra: Any) -> dict[str, Any]:
    ts = f"2026-01-15T10:15:{second:02d}+00:00"
    return {
        "key": f"{kind}-{second:02d}-{extra.pop('suffix', '')}",
        "kind": kind,
        "ts": ts,
        "person": _PERSON,
        "identity": _PERSON,
        "session_id": HISTORY_SESSION,
        "body": body,
        "incomplete": False,
        "decision": None,
        "result": None,
        "subagent": None,
        **extra,
    }


def _call(
    second: int,
    name: str,
    tool_input: dict[str, Any],
    result: str,
    *,
    decision: str = "accept",
    source: str = "config",
) -> dict[str, Any]:
    return _node(
        "tool_call",
        second,
        {"id": f"toolu-{second:02d}", "name": name, "input": tool_input},
        decision=_node("decision", second, {"decision": decision, "source": source}),
        result=_node(
            "tool_result",
            second,
            {"tool_use_id": f"toolu-{second:02d}", "content": [{"type": "text", "text": result}]},
        ),
    )


def _read(second: int, channel: str, value: str) -> dict[str, Any]:
    return _call(second, "mcp__controls__channel_read", {"channel": channel}, value)


def _timeline() -> list[dict[str, Any]]:
    return [
        _node("prompt", 0, {"text": _PROMPT}),
        _node(
            "thinking",
            2,
            {
                "text": "Read BPM 5 first, then its neighbours. A bump shows on several "
                "monitors; one monitor reading alone points at the monitor."
            },
        ),
        _read(4, "SR:DIAG:BPM:05:POSITION:X", "0.41 mm"),
        _node(
            "tool_call",
            5,
            {
                "id": "toolu-05",
                "name": "Agent",
                "input": {"description": "Read the neighbouring BPMs"},
            },
            decision=_node("decision", 5, {"decision": "accept", "source": "config"}),
            result=_node("subagent", 9, {"agent_id": "a-1", "status": "completed"}),
            subagent={
                "agent_id": "a-1",
                "timeline": [
                    _node("thinking", 6, {"text": "BPM 4 and BPM 6 bracket BPM 5."}, suffix="a"),
                    _read(7, "SR:DIAG:BPM:04:POSITION:X", "0.02 mm"),
                    _read(8, "SR:DIAG:BPM:06:POSITION:X", "0.03 mm"),
                ],
            },
        ),
        _call(
            10,
            "mcp__controls__channel_write",
            {"channel": "SR:MAG:HCM:05:CURRENT:SP", "value": 14.0},
            "refused: 14.0 A is outside the limits [-12.0, 12.0] A",
            decision="reject",
        ),
        _node("answer", 12, {"text": _ANSWER}),
    ]


class _CannedRecord:
    """The record reads the history page makes, answered from :func:`_timeline`."""

    def list_sessions(self, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        nodes = _timeline()
        row = {
            "session_id": HISTORY_SESSION,
            "persons": [_PERSON],
            "identities": [_PERSON],
            "first_ts": nodes[0]["ts"],
            "last_ts": nodes[-1]["ts"],
            "entries": len(nodes),
            "prompt": _PROMPT,
            "run_ids": [],
            "terminal_session": "",
        }
        return ClientAnswer(data=[row], complete=True)

    def session_users(self, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        user = {"person": _PERSON, "sessions": 1, "last_ts": _timeline()[-1]["ts"]}
        return ClientAnswer(data=[user], complete=True)

    def timeline(self, session_id: str, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        nodes = _timeline() if session_id == HISTORY_SESSION else []
        return ClientAnswer(data=nodes, complete=True)


def history_app() -> Any:
    """The history page under ``/history``, signed in as ``alice`` (own sessions).

    The wrapper does what the web tier does in a deployment: strips the
    ``/history`` prefix and adds the sign-in service's answer as headers.
    """
    from osprey.history import viewer
    from osprey.history.app import create_app

    app = create_app(env={}, client_for=lambda _viewer: _CannedRecord())
    prefix = viewer.ROOT_PATH
    signed_in = {
        viewer.PERSON_HEADER: _PERSON,
        viewer.SCOPE_HEADER: "own",
        viewer.VIEW_HEADER: f"own:{_PERSON}",
        viewer.ENTRY_HEADER: _PERSON,
        viewer.CHOICES_HEADER: f"{_PERSON}={_PERSON}",
    }
    headers = [(name.lower().encode(), value.encode()) for name, value in signed_in.items()]

    async def web_tier(scope: Any, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if scope["type"] == "http" and (path == prefix or path.startswith(f"{prefix}/")):
            kept = [
                h for h in scope["headers"] if not h[0].lower().startswith(b"x-osprey-history-")
            ]
            scope = dict(scope, path=path[len(prefix) :] or "/", headers=kept + headers)
        await app(scope, receive, send)

    return web_tier


# ---------------------------------------------------------------------------
# The Activity page, on one recorded session
# ---------------------------------------------------------------------------

ACTIVITY_FIXTURE = Path(__file__).parent / "activity_session.json"
"""One session of the ``demo`` preset as its agent record answered it: a
Bluesky grid scan on the virtual accelerator, with one operator approval, one
failed call and a plotting subagent. ``timeline`` is the record's joined
timeline without its debug entries; a result longer than the Activity route
keeps is cut one character past that cap, so the route still marks it cut.
A usage entry's key ends in a counter where the record has a hash.
``artifacts`` are the index rows of what the session saved, without the files."""


@cache
def activity_fixture() -> dict[str, Any]:
    """The recorded session: ``{session, artifacts, timeline}``."""
    fixture = json.loads(ACTIVITY_FIXTURE.read_text(encoding="utf-8"))
    if fixture["session"]["id"] != ACTIVITY_SESSION:
        raise ValueError(f"{ACTIVITY_FIXTURE.name} is not the session the recipe opens")
    return fixture


class _ActivityRecord:
    """The record reads the Activity page causes, answered from the fixture."""

    def list_sessions(self, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        fixture = activity_fixture()
        nodes = fixture["timeline"]
        person = fixture["session"]["identity"]
        asked = next(n for n in nodes if n["kind"] == "prompt")
        row = {
            "session_id": ACTIVITY_SESSION,
            "persons": [person],
            "identities": [person],
            "first_ts": nodes[0]["ts"],
            "last_ts": nodes[-1]["ts"],
            "message_count": len(nodes),
            "prompt": asked["body"]["text"],
            "run_ids": [],
            "terminal_session": "",
            "truncated": False,
        }
        return ClientAnswer(data=[row], complete=True)

    def timeline(self, session_id: str, **_: Any) -> Any:
        from osprey.agent_record.client import ClientAnswer

        nodes = activity_fixture()["timeline"] if session_id == ACTIVITY_SESSION else []
        return ClientAnswer(data=nodes, complete=True)


def seed_activity(project_dir: Path, session_dir: Path) -> None:  # noqa: ARG001 - the hub's seed signature
    """Give the hub what it keeps beside the record: ledger row, title, artifacts.

    The two artifacts are saved through the store under the ids, times and
    saving calls the session's own had; the files are stand-ins, since the page
    lists artifacts and never opens one.
    """
    from osprey.interfaces.web_terminal import session_meta
    from osprey.stores import session_ledger
    from osprey.stores.artifact_store import ArtifactStore

    fixture = activity_fixture()
    started = datetime.fromisoformat(fixture["timeline"][0]["ts"])
    state_dir = session_meta.ledger_state_dir()
    meta_path = session_meta.store_path()
    if state_dir is None or meta_path is None:
        raise RuntimeError("the hub's agent-data root is not stamped")
    state_dir.mkdir(parents=True, exist_ok=True)
    session_ledger.append(state_dir, ACTIVITY_SESSION, ACTIVITY_SESSION, started)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    titled = {"title": fixture["session"]["title"], "title_source": "auto"}
    meta_path.write_text(
        json.dumps(
            {
                "sessions": {ACTIVITY_SESSION: titled},
                "last_active": None,
                "naming_since": started.isoformat(),
            }
        ),
        encoding="utf-8",
    )

    store = ArtifactStore(workspace_root=project_dir, auto_launch=False)
    for row in fixture["artifacts"]:
        store.save_file(
            b"{}",
            row["filename"],
            row["artifact_type"],
            row["title"],
            mime_type=row["mime_type"],
            tool_source=row["tool_source"],
            metadata={"call_id": row["call_id"]},
            session_id=ACTIVITY_SESSION,
            at=datetime.fromisoformat(row["timestamp"]),
            entry_id=row["id"],
        )


@contextmanager
def activity_hub() -> Iterator[HermeticHub]:
    """The hermetic web terminal with the recorded session behind its Activity page.

    The hub runs as the session's operator, and its session routes read
    :class:`_ActivityRecord` in place of the hub's own embedded record: the
    route, its reading of the timeline and the page are the product's.
    """
    from docs.screenshots.contact_sheet import hermetic_hub

    from osprey_connectors.identity import AUDIT_IDENTITY_ENV

    person = activity_fixture()["session"]["identity"]
    record = _ActivityRecord()
    with (
        mock.patch.dict(os.environ, {AUDIT_IDENTITY_ENV: person}),
        hermetic_hub(seed=seed_activity) as hub,
        mock.patch(
            "osprey.interfaces.web_terminal.routes.session.record_client", new=lambda: record
        ),
    ):
        yield hub


# ---------------------------------------------------------------------------
# Requests: carol's and alice's terminals over one record
# ---------------------------------------------------------------------------

#: The demo's one admin login, who receives requests.
REQUESTS_RECEIVER = "carol"
#: A demo login who files requests and reads their answers.
REQUESTS_PERSON = "alice"

#: The host identity the screenshots' deployment records, the person who runs
#: its host. A build stamps the OS account it ran under, which would put whoever
#: captured the screenshots in the picture.
REQUESTS_HOST = "dave"

#: The facility scenario whose ``requests`` a demo deployment seeds on first start.
_REQUESTS_SCENARIO = "demo-history"
_REQUESTS_SCENARIO_FILE = (
    Path(__file__).resolve().parents[2]
    / "src/osprey/templates/facilities/example/simulation/scenarios/demo-history.yaml"
)

#: Query parameters of the hub page: ``click`` names, in order, the selectors
#: clicked after boot, and ``show`` the one element scrolled into view once it
#: is shown after them (see :data:`_DRIVE_SCRIPT`); the attribute is set when
#: both are done.
DRIVE_PARAM = "click"
SHOW_PARAM = "show"
DRIVEN_SELECTOR = "html[data-docshot-driven]"

# Injected into the hub page's <head>: dismiss the first-run tour (as
# ``capture_hub_view`` does), then click each ``?click=`` selector in order, each
# once it is shown, the way a person opens the Requests row and its form; then
# scroll the ``?show=`` element, once shown, to the bottom of its scroll area,
# the way a person scrolls down to what they are about to press. The page's
# session pointer (session-pointer.js, scoped as storage-scope.js scopes it) is
# set to ``{session}`` first, so the page resumes a session with a conversation,
# as a person's page does once they have talked to the agent.
_DRIVE_SCRIPT = (
    "<script>(function () {"
    "try { localStorage.setItem('osprey-tour-dismissed-v2', '1');"
    " var scope = document.documentElement.getAttribute('data-osprey-storage-scope');"
    " localStorage.setItem('osprey-pty-session' + (scope ? '--' + scope : ''), '{session}');"
    " } catch (e) {}"
    "var query = new URLSearchParams(location.search);"
    f"var steps = query.getAll('{DRIVE_PARAM}').filter(Boolean);"
    f"var show = query.get('{SHOW_PARAM}');"
    "function shown(sel) { var el = document.querySelector(sel);"
    " return el && !el.hidden && el.getClientRects().length ? el : null; }"
    "function done() { document.documentElement.setAttribute('data-docshot-driven', ''); }"
    "function reveal() { if (!show) { done(); return; }"
    " var el = shown(show);"
    " if (!el) { setTimeout(reveal, 100); return; }"
    " el.scrollIntoView({ block: 'end' }); setTimeout(done, 300); }"
    "function step(i) { if (i >= steps.length) { reveal(); return; }"
    " var el = shown(steps[i]);"
    " if (!el) { setTimeout(function () { step(i); }, 100); return; }"
    " el.click(); setTimeout(function () { step(i + 1); }, 300); }"
    "window.addEventListener('load', function () { step(0); });"
    "})();</script>"
)


def drive_page(app: Any) -> Any:
    """Wrap the hub so its page (``GET /``) carries :data:`_DRIVE_SCRIPT`.

    Only the page's HTML changes; every route, script and style is the
    product's. The request goes in without ``Accept-Encoding`` so the page
    comes back as plain text the script can be added to. The session the page
    resumes is the hermetic hub's seeded one (``DEMO_SESSION_ID``).
    """
    from docs.screenshots.contact_sheet import DEMO_SESSION_ID

    script = _DRIVE_SCRIPT.replace("{session}", DEMO_SESSION_ID).encode()

    async def asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"] != "/" or scope["method"] != "GET":
            await app(scope, receive, send)
            return
        headers = [(k, v) for k, v in scope["headers"] if k.lower() != b"accept-encoding"]
        start: dict[str, Any] = {}
        body = bytearray()

        async def capture(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                start.update(message)
                return
            body.extend(message.get("body", b""))
            if message.get("more_body"):
                return
            content = bytes(body)
            kept = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
            if b"text/html" in dict(kept).get(b"content-type", b""):
                content = content.replace(b"</head>", script + b"</head>", 1)
            kept.append((b"content-length", str(len(content)).encode()))
            await send({**start, "headers": kept})
            await send({"type": "http.response.body", "body": content})

        await app(dict(scope, headers=headers), receive, capture)

    return asgi


def _token(login: str) -> str:
    return f"docshot-token-of-{login}-0123456789"


def _b64(text: str) -> str:
    import base64

    return base64.b64encode(text.encode()).decode()


def _scenario_requests(_project_dir: Path) -> dict[str, Any]:
    """The scenario view's answer, for the one scenario the demo seeds requests from."""
    import yaml

    raw = yaml.safe_load(_REQUESTS_SCENARIO_FILE.read_text(encoding="utf-8"))
    return {_REQUESTS_SCENARIO: {"requests": raw["requests"]}}


#: The Problem :func:`requests_problem_receiver_hub` adds to the demo's: alice's
#: report filed from the Requests form with her session attached, under a fixed
#: entry id, the deployment naming a tracker so carol can draft an issue.
PROBLEM_ENTRY_ID = "5e1d0c2b9a8f4e7d6c5b4a39281706f5"
_PROBLEM_SESSION = "7c2e9a40-0000-4000-8000-000000000002"
_PROBLEM_TITLE = "BPM 5 reads 0.4 mm high in x since this morning"
_PROBLEM_TEXT = (
    "BPM 5 reads 0.4 mm high in x since the injection at 08:00. Its neighbours "
    "BPM 4 and BPM 6 do not move, so it looks like the monitor, not the orbit."
)
#: The attached session, oldest first: what carol reads under Attached session.
_PROBLEM_TURNS = (
    ("user", "BPM 5 reads high in x. Is it the orbit or the monitor?"),
    (
        "assistant",
        "BPM 5 reads +0.41 mm in x; BPM 4 reads +0.02 mm and BPM 6 reads -0.01 mm. "
        "No corrector changed since 08:00. A local bump that large would move its "
        "neighbours, so the monitor is the likelier cause.",
    ),
)
#: The deployment's tracker, so the dialog offers Draft; nothing is posted to it.
_TRACKER_URL = "https://git.example-facility.org/controls/requests"
_TRACKER_TOKEN_ENV = "REQUESTS_TRACKER_TOKEN"  # noqa: S105 -- a variable name, not a secret
#: What the stub completion drafts from alice's Problem (D21: the completion is
#: read from ``app.state``, so no provider is called).
_DRAFTED = {
    "title": "BPM 5 x reading offset by 0.4 mm since 08:00",
    "body": (
        "BPM 5 reads +0.41 mm in x since the injection at 08:00. BPM 4 and BPM 6 "
        "do not move and no corrector changed, so the monitor is the likely cause.\n\n"
        "Reported by alice from the terminal, session attached."
    ),
    "labels": ["diagnostics", "bpm"],
    "duplicate_of": None,
}


class _Tracker:
    """The tracker the record service builds (its injectable factory): finds nothing, posts nowhere."""

    def __call__(self, _tracker: Any, _token: str) -> _Tracker:
        return self

    def search(self, _text: str, _limit: int = 5) -> list[dict[str, str]]:
        return []

    def open_item(self, *_: Any) -> str:
        raise RuntimeError("the screenshot hub posts no issue")

    def close(self) -> None:
        return None


async def _draft_completion(_system: str, _user: str) -> str:
    """The draft's completion on the receiving terminal: always :data:`_DRAFTED`."""
    return json.dumps(_DRAFTED)


def _with_host(config: Mapping[str, Any]) -> dict[str, Any]:
    """*config* recording :data:`REQUESTS_HOST` as its host identity."""
    import copy

    pinned = copy.deepcopy(dict(config))
    pinned["deployment"] = {**dict(pinned.get("deployment") or {}), "host_identity": REQUESTS_HOST}
    return pinned


def _with_tracker(config: Mapping[str, Any]) -> dict[str, Any]:
    """*config* naming :data:`_TRACKER_URL` and the variable holding its token."""
    import copy

    tracked = copy.deepcopy(dict(config))
    block = dict(tracked.get("requests") or {})
    block["tracker"] = {"url": _TRACKER_URL, "token_env": _TRACKER_TOKEN_ENV}
    tracked["requests"] = block
    return tracked


def _file_problem(root: Path, backend: Any) -> str:
    """Append alice's session to *backend* and file her Problem with it attached; its id."""
    from datetime import timedelta

    from osprey.agent_record import contract as c
    from osprey.requests import filing
    from osprey.requests.state import KIND_PROBLEM

    filed_at = datetime.now().astimezone() - timedelta(hours=1)
    start = filed_at - timedelta(minutes=len(_PROBLEM_TURNS) + 1)
    backend.append(
        [
            c.Entry(
                key=f"cc:{REQUESTS_PERSON}:{_PROBLEM_SESSION}:u{n}:0",
                kind=c.KIND_PROMPT if role == "user" else c.KIND_ANSWER,
                ts=start + timedelta(minutes=n),
                identity=REQUESTS_PERSON,
                body={"text": text},
                session_id=_PROBLEM_SESSION,
            )
            for n, (role, text) in enumerate(_PROBLEM_TURNS)
        ]
    )
    return filing.file(
        KIND_PROBLEM,
        _PROBLEM_TITLE,
        _PROBLEM_TEXT,
        origin="form",
        facts={},
        session_id=_PROBLEM_SESSION,
        target=filing.Target(
            spool_dir=root / "var" / "spool" / REQUESTS_PERSON,
            ts=filed_at,
            entry_id=PROBLEM_ENTRY_ID,
        ),
    )


@contextmanager
def requests_record(
    root: Path, config: Mapping[str, Any], *, problem: bool = False
) -> Iterator[str]:
    """The agent-record service of *config*, seeded as a demo's first start seeds it.

    The service runs on the embedded backend and ingests the spools under
    ``<root>/var/spool``; the seeding is the product's own
    (:func:`osprey.requests.seeding.seed_scenario_requests`) over the demo
    scenario's ``requests``, so the requests, threads and answers are the ones
    a fresh demo stack shows. With *problem*, *config* names a tracker whose
    client is a stub (:class:`_Tracker`), and alice's Problem with its session
    attached is filed too (:func:`_file_problem`). Yields the service URL once
    every login's list reads back whole.
    """
    from osprey.agent_record import contract as c
    from osprey.agent_record import credentials as creds
    from osprey.agent_record import identities as ids
    from osprey.agent_record import service
    from osprey.agent_record.backends.embedded import EmbeddedBackend
    from osprey.agent_record.client import RecordClient
    from osprey.interfaces._serving import run_app_server
    from osprey.requests.seeding import seed_scenario_requests

    record_dir = root / "record-service"
    (record_dir / "archive").mkdir(parents=True, mode=0o700)
    spool_root = root / "var" / "spool"
    lines = "".join(
        creds.verifier_line(login, _token(login)) + "\n" for login in ids.credential_table(config)
    )
    env = {
        creds.VERIFIER_ENV: _b64(lines),
        creds.SECRETS_ENV: _b64(json.dumps(["docshot-secret-value-0123456789"])),
        service.SPOOL_ROOT_ENV: str(spool_root),
        service.RECORD_DIR_ENV: str(record_dir / "record"),
        service.TRANSCRIPTS_DIR_ENV: str(record_dir / "transcripts"),
        service.ARCHIVE_DIR_ENV: str(record_dir / "archive"),
    }
    extra: dict[str, Any] = {}
    if problem:
        config = _with_tracker(config)
        env[_TRACKER_TOKEN_ENV] = "docshot-tracker-token-0123456789"
        extra["tracker_factory"] = _Tracker()
    with mock.patch.dict(os.environ):
        os.environ.pop(c.RECORD_OFF_ENV, None)
        with mock.patch("osprey.simulation.apply.view_scenarios", _scenario_requests):
            # Anchored at capture time on purpose: the dialog labels a row by the
            # browser's clock (time today, weekday within six days, else a date),
            # so a fixed anchor would age into dates. The weekday labels change
            # between captures; the interface does not.
            seeded = seed_scenario_requests(
                config, root, [_REQUESTS_SCENARIO], datetime.now().astimezone()
            )
        if not seeded:
            raise RuntimeError("the demo scenario seeded no requests")
        with EmbeddedBackend(record_dir / "record.duckdb") as backend:
            if problem:
                _file_problem(root, backend)
            app = service.create_app(config=dict(config), backend=backend, env=env, **extra)
            with run_app_server(app) as url:
                for login in ids.terminal_identities(config):
                    answer = RecordClient(url, login, _token(login)).requests_list(wait=c.Drain())
                    if not answer.available:
                        raise RuntimeError(f"the record answered no list for {login}")
                yield url


def _seed_session(_project_dir: Path, session_dir: Path) -> None:
    """Write the transcript of the session :func:`drive_page`'s page resumes."""
    from docs.screenshots.contact_sheet import _write_fake_session

    _write_fake_session(session_dir)


@contextmanager
def requests_hub(login: str, *, problem: bool = False) -> Iterator[HermeticHub]:
    """*login*'s web terminal of the demo build, over a record holding its requests.

    The hub is served under ``/u/<login>`` as a deployment serves it, so the
    page names the login, and is given *login*'s record client and spool after
    start-up as a host running several logins in one process gives them
    (``_request_seams``). With *problem* the record also holds alice's Problem
    (:func:`requests_record`) and the terminal drafts with
    :func:`_draft_completion`. Its page carries :func:`drive_page`'s clicks.
    """
    from docs.screenshots.contact_sheet import hermetic_hub

    from osprey.agent_record.client import RecordClient
    from osprey.interfaces.web_terminal.routes.requests import (
        DRAFT_COMPLETION_STATE,
        count_keeper,
    )

    built = demo_web_tier().config
    if not built:
        raise RuntimeError("the demo build wrote no config")
    config = _with_host(built)
    root = Path(tempfile.mkdtemp(prefix="osprey-docshot-requests-")).resolve()
    try:
        with (
            requests_record(root, config, problem=problem) as url,
            hermetic_hub(url_prefix=f"/u/{login}", wrap=drive_page, seed=_seed_session) as hub,
        ):
            hub.app.state.record_client = RecordClient(url, login, _token(login))
            hub.app.state.request_spool_dir = root / "var" / "spool" / login
            if problem:
                setattr(hub.app.state, DRAFT_COMPLETION_STATE, _draft_completion)
            count_keeper(hub.app).poke()
            yield hub
    finally:
        shutil.rmtree(root, ignore_errors=True)


@contextmanager
def requests_receiver_hub() -> Iterator[HermeticHub]:
    """carol's terminal: the requests waiting for her, and the notice she posted."""
    with requests_hub(REQUESTS_RECEIVER) as hub:
        yield hub


@contextmanager
def requests_person_hub() -> Iterator[HermeticHub]:
    """alice's terminal: her requests, open and closed."""
    with requests_hub(REQUESTS_PERSON) as hub:
        yield hub


@contextmanager
def requests_problem_receiver_hub() -> Iterator[HermeticHub]:
    """carol's terminal, alice's Problem with its session attached and a tracker to draft for."""
    with requests_hub(REQUESTS_RECEIVER, problem=True) as hub:
        yield hub
