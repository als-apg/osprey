"""A request that carries a credential to the deployment never goes through a proxy.

The HTTP clients of the standard library and ``httpx`` take a proxy from the
environment unless told otherwise. For an ``http://`` address the proxy is handed
the whole request, its credential included.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import osprey
from tests._by_path import load_module

_SOURCE = Path(osprey.__file__).parent
_HOOKS = _SOURCE / "templates" / "claude_code" / "claude" / "hooks"

_CREDENTIAL = "the-credential"
_BASIC = base64.b64encode(f"reader:{_CREDENTIAL}".encode()).decode()


@contextmanager
def _recorder() -> Iterator[tuple[str, list[str]]]:
    """An HTTP server that answers ``{}`` to everything: its URL, and the heads it was sent."""
    heard: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            heard.append(f"{self.requestline}\n{self.headers}")
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = do_PATCH = do_DELETE = _answer

        def log_message(self, *_args: object) -> None:
            """Keep the request log out of the test's output."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}", heard
        finally:
            server.shutdown()


def _port(url: str) -> int:
    return int(url.rpartition(":")[2])


# --- one call per client ---------------------------------------------------------


async def _drain_stream(url: str) -> None:
    from osprey.dispatch.worker_client import proxy_worker_stream

    async for _chunk in proxy_worker_stream(url, _CREDENTIAL, "r1"):
        pass


def _worker_dispatch(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.dispatch.worker_client import dispatch_to_worker

    asyncio.run(dispatch_to_worker(url, "prompt", [], _CREDENTIAL))


def _worker_runs(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.dispatch.worker_client import fetch_worker_runs

    asyncio.run(fetch_worker_runs(url, _CREDENTIAL))


def _worker_cancel(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.dispatch.worker_client import cancel_worker_run

    asyncio.run(cancel_worker_run(url, _CREDENTIAL, "r1"))


def _worker_stream(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    asyncio.run(_drain_stream(url))


def _dispatcher_health(url: str, mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.health.core import dispatch

    mp.setenv("EVENT_DISPATCHER_TOKEN", _CREDENTIAL)
    config = {"services": {"event_dispatcher": {"port": _port(url)}}}
    asyncio.run(dispatch.dispatch(config, None)())


def _agent_record(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.agent_record.client import RecordClient

    RecordClient(url, "reader", _CREDENTIAL).health_sources()


def _agent_record_store(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.agent_record.backends.clickhouse import ClickHouseBackend

    with ClickHouseBackend(url, _CREDENTIAL) as store:
        store._post("SELECT 1", "a probe")


def _bluesky_tools(url: str, mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.mcp_server.bluesky import server_context

    context = SimpleNamespace(bridge_url_for=lambda _lane: url)
    mp.setattr(server_context, "get_server_context", lambda: context)
    headers = {"X-Launch-Token": _CREDENTIAL}
    server_context._http_post_json("/queue", {}, headers=headers)
    server_context._http_patch_json("/draft", {}, headers=headers)
    server_context._http_delete_json("/draft", headers=headers)


def _sidecar_client(module: str) -> Callable[[str, pytest.MonkeyPatch, Path], None]:
    def call(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
        import importlib

        app = importlib.import_module(module).app

        async def send() -> None:
            async with app.router.lifespan_context(app):
                await app.state.client.post(url, headers={"X-Launch-Token": _CREDENTIAL})

        asyncio.run(send())

    return call


def _panel_tools(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.mcp_server import http
    from osprey.mcp_server.workspace.tools import settings_draft

    http.post_json(f"{url}/api/focus", {})
    http._post_json_with_response(f"{url}/api/focus", {})
    http.fetch_panels()
    settings_draft._request("GET", "/api/settings")


def _application_tools(module: str, call: str) -> Callable[[str, pytest.MonkeyPatch, Path], None]:
    def send(_url: str, mp: pytest.MonkeyPatch, _tmp: Path) -> None:
        import importlib

        mp.syspath_prepend(str(_SOURCE / "apps" / "scaffold-app"))
        tools = importlib.import_module(module)
        arguments = ("/api/state", {}) if call == "_panel_get" else ("GET", "/api/state")
        asyncio.run(getattr(tools, call)(*arguments))

    return send


def _launcher_probe(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.infrastructure.server_launcher import ServerLauncher

    launcher = ServerLauncher("panel", lambda: ("127.0.0.1", 0), lambda: False, lambda: None)
    assert launcher._probe_status("127.0.0.1", _port(url), _CREDENTIAL) == 200


def _notebook_sidecar(url: str, _mp: pytest.MonkeyPatch, tmp: Path) -> None:
    from osprey.interfaces.web_terminal import jupyter_sidecar

    jupyter_sidecar.kernel_notebook_path(url, {"Authorization": f"token {_CREDENTIAL}"}, "k1")
    sidecar = jupyter_sidecar.JupyterSidecar(tmp, "", None)
    sidecar._token = _CREDENTIAL
    assert sidecar._answers(_port(url))


def _canopy_sidecar(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.integrations.canopy.sidecar import CanopySidecar

    spawned = SimpleNamespace(url=url, auth_headers={"X-Access": _CREDENTIAL})
    assert CanopySidecar.warm(spawned) is not None  # type: ignore[arg-type]


def _hook(name: str, run: Callable[..., object]) -> Callable[[str, pytest.MonkeyPatch, Path], None]:
    def call(url: str, mp: pytest.MonkeyPatch, tmp: Path) -> None:
        mp.syspath_prepend(str(_HOOKS))
        mp.setattr("sys.stdin", io.StringIO("{}"))
        run(load_module(f"direct_{name}", _HOOKS / f"{name}.py"), url, tmp)

    return call


def _submission(hook, url: str, tmp: Path) -> None:
    path = tmp / "submission.json"
    path.write_text("{}", encoding="utf-8")
    assert hook._post_submission(str(path), _port(url))


#: Each client that sends a credential to a server of the deployment, and the
#: number of requests its call makes with one.
_SENDERS: dict[str, tuple[Callable[[str, pytest.MonkeyPatch, Path], None], int]] = {
    "worker dispatch": (_worker_dispatch, 1),
    "worker runs": (_worker_runs, 1),
    "worker cancel": (_worker_cancel, 1),
    "worker stream": (_worker_stream, 1),
    "dispatcher health": (_dispatcher_health, 1),
    "agent record": (_agent_record, 1),
    "agent record store": (_agent_record_store, 1),
    "Bluesky tools": (_bluesky_tools, 3),
    "Bluesky panel": (_sidecar_client("osprey.interfaces.bluesky_web.app"), 1),
    "optimizer panel": (_sidecar_client("osprey.interfaces.optimizer_web.app"), 1),
    "panel tools": (_panel_tools, 4),
    "scaffold application": (_application_tools("scaffold_app.tools", "_panel_call"), 1),
    "lattice": (_application_tools("lattice_app.tools", "_panel_get"), 1),
    "machine state": (_application_tools("machine_state_app.tools", "_call"), 1),
    "panel builder": (_application_tools("panel_builder_app.tools", "_panel_call"), 1),
    "launcher probe": (_launcher_probe, 1),
    "notebook sidecar": (_notebook_sidecar, 2),
    "CANOPY sidecar": (_canopy_sidecar, 1),
    "approval hook": (
        _hook(
            "osprey_approval",
            lambda hook, url, _tmp: (
                hook._focus_artifact(url, "a1"),
                hook._app_state({"state_path": "/s", "panel_id": "p"}, time.monotonic() + 10),
            ),
        ),
        2,
    ),
    "code review hook": (
        _hook("osprey_code_review", lambda hook, _url, _tmp: hook.notify_activity("t", "k", "d")),
        1,
    ),
    "notebook hook": (
        _hook("osprey_notebook_update", lambda hook, _url, _tmp: hook.notify_notebook_edit("d")),
        1,
    ),
    "panels hook": (_hook("osprey_panels_context", lambda hook, _url, _tmp: hook.main()), 1),
    "turn state hook": (
        _hook(
            "osprey_turn_state", lambda hook, url, _tmp: hook.report_turn_state({}, str(_port(url)))
        ),
        1,
    ),
    "workspace hook": (
        _hook(
            "osprey_workspace_delta",
            lambda hook, _url, _tmp: (hook._rebuilt_line("s1"), hook._fetch_state()),
        ),
        2,
    ),
    "watchdog hook": (_hook("osprey_watchdog_trigger", _submission), 1),
}


@pytest.mark.parametrize("sender", _SENDERS)
def test_the_proxy_hears_nothing_and_the_server_gets_the_credential(
    sender: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    send, requests = _SENDERS[sender]
    # ``urlopen`` keeps the opener it built first, and the proxy it read then.
    monkeypatch.setattr(urllib.request, "_opener", None)
    for name in ("HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    with _recorder() as (url, served), _recorder() as (proxy, overheard):
        monkeypatch.setenv("HTTP_PROXY", proxy)
        monkeypatch.setenv("http_proxy", proxy)
        monkeypatch.setenv("OSPREY_WEB_PORT", str(_port(url)))
        monkeypatch.setenv("OSPREY_PANEL_TOKEN", _CREDENTIAL)
        try:
            send(url, monkeypatch, tmp_path)
        except SystemExit as done:
            assert not done.code
    assert [head for head in overheard if _CREDENTIAL in head or _BASIC in head] == []
    assert overheard == []
    carried = [head for head in served if _CREDENTIAL in head or _BASIC in head]
    assert len(carried) == requests


# --- the guard ---------------------------------------------------------------------

_VERBS = {"get", "post", "put", "patch", "delete", "head", "options", "request", "stream"}
_CLASSES = {"httpx.Client", "httpx.AsyncClient", "requests.Session"}
_CALLS = (
    {f"{library}.{verb}" for library in ("httpx", "requests") for verb in _VERBS}
    | {"urllib.request.urlopen", "urllib.request.urlretrieve", "urllib.request.build_opener"}
    | _CLASSES
)

#: Directories whose clients call services off site, which a site may reach only
#: through its proxy. The chat bridges follow ``BRIDGE_TRUST_ENV``.
_OFF_SITE_DIRECTORIES = ("bridges/", "models/", "templates/services/teams_bridge/")

#: The other clients that take the environment's proxy, by the function that
#: builds them. One that carries a credential to a server of the deployment does
#: not belong here.
_MAY_USE_A_PROXY = {
    # Off site.
    "apps/sdk/forge.py:_Api.raw",
    "infrastructure/proxy/app.py:create_proxy_app",
    "interfaces/vendor.py:_fetch_one",
    "services/ariel_search/enhancement/image_caption/module.py:ImageCaptionModule._ollama_health",
    # Sends no credential.
    "deployment/web_terminals/postup_hooks.py:",
    "health/core/ariel.py:_fetch_health",
    "health/core/service_capabilities.py:_bluesky_rows",
    "health/core/web_panels.py:_probe",
    "health/core/web_terminals.py:_probe",
    "health/probes/http.py:run",
    "infrastructure/server_launcher.py:ServerLauncher._is_running",
    "integrations/canopy/sidecar.py:CanopySidecar._answers",
    "interfaces/channel_finder/app.py:_create_lifespan.lifespan",
    "mcp_server/optimizer/server_context.py:request",
    "server_fleet_connection.py:fetch_snapshot",
    "templates/claude_code/claude/hooks/osprey_approval.py:_bridge_get_json",
    "templates/claude_code/claude/hooks/osprey_approval.py:_bridge_post_json",
}


def _clients_that_may_use_a_proxy(source: str) -> set[str]:
    """The functions of *source* that build or call an HTTP client without refusing the proxy."""
    tree = ast.parse(source)
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                names[name.asname or name.name.partition(".")[0]] = (
                    name.name if name.asname else name.name.partition(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            names |= {name.asname or name.name: f"{node.module}.{name.name}" for name in node.names}

    def spelled(node: ast.AST) -> str:
        if not isinstance(node, ast.Name | ast.Attribute):
            return ""
        head, _, rest = ast.unparse(node).partition(".")
        return ".".join(filter(None, (names.get(head, head), rest)))

    def refuses(call: ast.Call) -> bool:
        if spelled(call.func) == "urllib.request.build_opener":
            return any(ast.unparse(arg).endswith("ProxyHandler({})") for arg in call.args)
        return any(
            keyword.arg == "trust_env" and ast.unparse(keyword.value) == "False"
            for keyword in call.keywords
        )

    found: set[str] = set()

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        called = spelled(node.func) if isinstance(node, ast.Call) else ""
        if called in _CALLS:
            if not refuses(node):  # type: ignore[arg-type]
                found.add(".".join(scope))
            children = [*node.args, *node.keywords]  # type: ignore[attr-defined]
        else:
            # A class named without a call is an annotation; a function is handed on.
            if spelled(node) in _CALLS - _CLASSES:
                found.add(".".join(scope))
            children = list(ast.iter_child_nodes(node))
        for child in children:
            visit(child, scope)

    visit(tree, ())
    return found


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("import httpx\ndef f(): httpx.Client()", {"f"}),
        ("import httpx\ndef f(): httpx.Client(trust_env=False)", set()),
        ("import httpx\ndef f(cfg): httpx.Client(trust_env=cfg.trust_env)", {"f"}),
        ("import httpx\ndef f(client: httpx.Client): client.get(u)", set()),
        ("import httpx\ndef f(): send(httpx.post, u)", {"f"}),
        ("from httpx import AsyncClient as C\nclass A:\n  async def f(self): C()", {"A.f"}),
        ("import requests\ndef f(): requests.get(u)", {"f"}),
        ("import urllib.request\nurllib.request.urlopen(u)", {""}),
        ("from urllib.request import urlopen\ndef f(): urlopen(u)", {"f"}),
        ("import urllib.request as r\nr.build_opener(H())", {""}),
        ("import urllib.request as r\nr.build_opener(H(), r.ProxyHandler({}))", set()),
    ],
)
def test_the_guard_sees_every_spelling(source: str, found: set[str]) -> None:
    assert _clients_that_may_use_a_proxy(source) == found


def test_every_other_client_refuses_the_proxy() -> None:
    found = {
        f"{name}:{function}"
        for path in _SOURCE.rglob("*.py")
        if not (name := path.relative_to(_SOURCE).as_posix()).startswith(_OFF_SITE_DIRECTORIES)
        for function in _clients_that_may_use_a_proxy(path.read_text(encoding="utf-8"))
    }
    assert found == _MAY_USE_A_PROXY
