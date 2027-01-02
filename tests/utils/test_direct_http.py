"""A request to a service of the deployment never goes through a proxy.

The HTTP clients of the standard library and ``httpx`` take a proxy from the
environment unless told otherwise. For an ``http://`` address the proxy is handed
the whole request, its credential included, and writes the answer: what a person
is shown before an approval, or what a check concludes.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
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


def _bridge_core(url: str):
    """A chat bridge's config on a site whose bridge reaches the chat through a proxy."""
    from osprey.bridges.core.config import CoreConfig

    return CoreConfig(
        dispatcher_url=url,
        worker_url=url,
        event_dispatcher_token=_CREDENTIAL,
        dispatch_worker_token=_CREDENTIAL,
        trust_env=True,
    )


def _bridge_dispatch(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.bridges.core.dispatch_client import DispatchClient

    client = DispatchClient(_bridge_core(url))
    with suppress(Exception):
        client.fire("a question")
    client.status("r1")


def _bridge_prior_artifact(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.bridges.core.pipeline import _default_fetch_prior_artifact

    assert _default_fetch_prior_artifact(_bridge_core(url), "r1", {"entry_id": "a1"}, 1000)


def _google_chat_files(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.bridges.google_chat import gcs
    from osprey.bridges.google_chat.config import GoogleChatBridgeConfig
    from osprey.bridges.google_chat.ops import build_prior_artifact_fetcher

    cfg = GoogleChatBridgeConfig(core=_bridge_core(url), gcs_bucket="bucket")
    gcs.publish_artifacts(cfg, "r1", ["a1"], client_factory=lambda *_: object())
    build_prior_artifact_fetcher()(cfg.core, "r1", {"entry_id": "a1"}, 1000)


def _slack_files(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.bridges.slack.config import SlackBridgeConfig
    from osprey.bridges.slack.events import BotIdentity
    from osprey.bridges.slack.ops import SlackOps

    identity = BotIdentity(bot_user_id="U1", bot_id="B1", team_id="T1")
    ops = SlackOps(SlackBridgeConfig(core=_bridge_core(url)), SimpleNamespace(), identity)
    artifacts = [{"artifact_id": "a1", "filename": "a.pdf", "mime": "application/pdf"}]
    ops.deliver_files(
        {"sl_channel": "C1", "sl_ts": "1.2", "sl_thread_ts": "1.2"},
        {"run_id": "r1", "artifacts": artifacts},
    )


def _teams_files(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.bridges.core import fetch_artifact
    from osprey.bridges.teams.config import TeamsBridgeConfig
    from osprey.bridges.teams.ops import TeamsOps

    ops = TeamsOps(TeamsBridgeConfig(core=_bridge_core(url)), client=SimpleNamespace())
    assert fetch_artifact(ops._http, ops._cfg.core, "r1", "a1")


def _nextcloud_files(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.bridges.core import fetch_artifact
    from osprey.bridges.nextcloud_talk.config import NextcloudBridgeConfig
    from osprey.bridges.nextcloud_talk.ops import NextcloudTalkOps

    client = SimpleNamespace(list_participants=None)
    ops = NextcloudTalkOps(
        NextcloudBridgeConfig(core=_bridge_core(url)), client=client, rooms=SimpleNamespace()
    )
    assert fetch_artifact(ops._http, ops._cfg.core, "r1", "a1")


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
    "bridge dispatch": (_bridge_dispatch, 2),
    "bridge prior artifact": (_bridge_prior_artifact, 1),
    "Google Chat files": (_google_chat_files, 2),
    "Slack files": (_slack_files, 1),
    "Teams files": (_teams_files, 1),
    "Nextcloud files": (_nextcloud_files, 1),
}


# --- clients that send no credential, and whose answer decides or is shown -------


def _optimizer_tools(url: str, mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.mcp_server.optimizer import server_context

    mp.setenv("OPTIMIZER_URL", url)
    mp.setattr(server_context, "load_osprey_config", dict)
    asyncio.run(server_context.request("GET", "/runs"))


def _server_fleet(url: str, mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.server_fleet_connection import fetch_snapshot

    mp.setenv("SERVER_FLEET_URL", url)
    asyncio.run(fetch_snapshot({"channel_directory": {"fleet": {}}}, "machine"))


def _launcher_health(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.infrastructure.server_launcher import ServerLauncher

    launcher = ServerLauncher("panel", lambda: ("127.0.0.1", 0), lambda: False, lambda: None)
    assert launcher._is_running("127.0.0.1", _port(url))


def _canopy_readiness(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.integrations.canopy.sidecar import CanopySidecar

    assert CanopySidecar._answers(SimpleNamespace(), url, 200)  # type: ignore[arg-type]


def _model_solver(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.simulation import model_request

    script = model_request._SERVICE_CLIENT.format(
        url=repr(url), body=repr("{}"), tag=repr("result"), timeout="10.0"
    )
    subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, timeout=60)


def _bridge_checks(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.bridges.core.capabilities import pair_supports
    from osprey.bridges.core.health_gate import gate_open

    assert not gate_open(_bridge_core(url))
    assert not pair_supports(_bridge_core(url), "input_files")


def _health_rows(url: str, mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.health.core import ariel, service_capabilities, web_panels, web_terminals

    mp.delenv("BLUESKY_BRIDGE_URL", raising=False)

    async def probe() -> None:
        await ariel._fetch_health(url, None)
        await service_capabilities._bluesky_rows({"bluesky": {"bridge_url": url}}, None)
        await web_panels._probe(web_panels._Target("p", "P", url, contract=True), None)
        await web_terminals._probe(web_terminals._Target("t", "T", url, "alice"), None)

    asyncio.run(probe())


def _deployed_page(url: str, _mp: pytest.MonkeyPatch, _tmp: Path) -> None:
    from osprey.deployment.web_terminals import postup_hooks

    assert postup_hooks._host_port_answers(url, 1, 0)


#: Each client that reads a server of the deployment without a credential, and
#: the number of requests its call makes.
_READERS: dict[str, tuple[Callable[[str, pytest.MonkeyPatch, Path], None], int]] = {
    "approval prompt": (
        _hook(
            "osprey_approval",
            lambda hook, url, _tmp: (
                hook._bridge_get_json(url, "/queue"),
                hook._bridge_post_json(url, "/preflight", {}, 10),
            ),
        ),
        2,
    ),
    "optimizer tools": (_optimizer_tools, 1),
    "server fleet": (_server_fleet, 1),
    "launcher health": (_launcher_health, 1),
    "CANOPY readiness": (_canopy_readiness, 1),
    "model solver": (_model_solver, 1),
    "bridge checks": (_bridge_checks, 2),
    "health rows": (_health_rows, 4),
    "deployed page": (_deployed_page, 1),
}


@pytest.fixture
def heard(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, list[str], list[str]]]:
    """A server and the environment's proxy: the server's URL, and what each was sent."""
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
        yield url, served, overheard


@pytest.mark.parametrize("sender", _SENDERS)
def test_the_proxy_hears_nothing_and_the_server_gets_the_credential(
    sender: str,
    heard: tuple[str, list[str], list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    send, requests = _SENDERS[sender]
    url, served, overheard = heard
    try:
        send(url, monkeypatch, tmp_path)
    except SystemExit as done:
        assert not done.code
    assert [head for head in overheard if _CREDENTIAL in head or _BASIC in head] == []
    assert overheard == []
    carried = [head for head in served if _CREDENTIAL in head or _BASIC in head]
    assert len(carried) == requests


@pytest.mark.parametrize("reader", _READERS)
def test_an_answer_comes_from_the_server_and_not_from_the_proxy(
    reader: str,
    heard: tuple[str, list[str], list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    read, requests = _READERS[reader]
    url, served, overheard = heard
    read(url, monkeypatch, tmp_path)
    assert overheard == []
    assert len(served) == requests


# --- the guard ---------------------------------------------------------------------
#
# A client that talks to a service of the deployment goes direct: what it sends may
# be a credential, and what it hears may feed an approval, a check or a later call
# that carries one. So every client that may take the environment's proxy is named
# here, with the address it talks to.

_VERBS = {"get", "post", "put", "patch", "delete", "head", "options", "request", "stream"}

#: Each name a client of the environment's proxy is built or called by.
_TAKES_A_PROXY = (
    {f"{library}.{verb}" for library in ("httpx", "requests") for verb in _VERBS}
    | {"httpx.Client", "httpx.AsyncClient"}
    | {"requests.Session", "requests.session", "requests.sessions.Session"}
    | {
        f"urllib.request.{name}"
        for name in (
            "urlopen",
            "urlretrieve",
            "build_opener",
            "install_opener",
            "OpenerDirector",
            "ProxyHandler",
        )
    }
    | {
        "mcp.client.sse.sse_client",
        "mcp.client.streamable_http.streamable_http_client",
        "mcp.client.streamable_http.streamablehttp_client",
        "fastmcp.client.transports.SSETransport",
        "fastmcp.client.transports.StreamableHttpTransport",
    }
)

#: ``aiohttp`` takes the environment's proxy only when told to.
_ASKS_FOR_A_PROXY = {"aiohttp.ClientSession", "aiohttp.request"}

_LIBRARIES = {"httpx", "requests", "urllib.request", "aiohttp"}

#: Directories whose clients call off site: the model providers, and the relay a site
#: runs in its own Azure subscription.
_OFF_SITE_DIRECTORIES = ("models/", "templates/services/teams_bridge/")

#: The clients that go off site, which a site may reach only through its proxy.
_OFF_SITE = {
    "apps/sdk/forge.py:_Api.raw",
    "infrastructure/proxy/app.py:create_proxy_app",
    "interfaces/vendor.py:_fetch_one",
    "services/ariel_search/enhancement/image_caption/module.py:ImageCaptionModule._ollama_health",
    # A chat's own API and, in the gate, the alert host: BRIDGE_TRUST_ENV.
    "bridges/core/health_gate.py:gate_open",
    "bridges/google_chat/ops.py:_fetch_public",
    "bridges/nextcloud_talk/client.py:TalkClient.__init__",
    "bridges/slack/client.py:SlackWebClient.__init__",
    "bridges/teams/client.py:ConnectorClient.__init__",
    "bridges/teams/client.py:TokenSource.__init__",
    "bridges/teams/graph.py:GraphFiles.__init__",
}

#: The health checks a facility configures with any address, on site or off. The
#: result is shown and decides nothing, and the request carries no credential.
_CONFIGURED_CHECKS = {
    "health/probes/http.py:run",
    "health/probes/mcp.py:run",
}

#: The tool servers of the applications. ``web_terminal_url`` is an ``http://``
#: address, so they have no certificate to verify and refuse the proxy themselves.
_APPLICATIONS = {
    "apps/scaffold-app/scaffold_app/tools.py:_panel_call",
    "profiles/presets/apps/lattice/lattice_app/tools.py:_panel_get",
    "profiles/presets/apps/machine-state/machine_state_app/tools.py:_call",
    "profiles/presets/apps/panel-builder/panel_builder_app/tools.py:_panel_call",
}


def _names(tree: ast.AST) -> dict[str, str]:
    """What each name *tree* imports stands for, spelled in full."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                head = name.name.partition(".")[0]
                names[name.asname or head] = name.name if name.asname else head
        elif isinstance(node, ast.ImportFrom) and node.module:
            names |= {name.asname or name.name: f"{node.module}.{name.name}" for name in node.names}
    return names


def _keyword(call: ast.Call, name: str) -> str | None:
    """The source of *call*'s keyword *name*, or ``None``."""
    return next((ast.unparse(k.value) for k in call.keywords if k.arg == name), None)


def _children(node: ast.AST) -> Iterator[ast.AST]:
    """The children of *node* that are run, not the types written beside them."""
    for field, value in ast.iter_fields(node):
        typed = field in {"annotation", "returns"} or (
            isinstance(node, ast.Subscript) and field == "slice"
        )
        if not typed:
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    yield child


def _clients_that_may_use_a_proxy(source: str) -> set[str]:
    """The functions of *source* that name a client which may take the environment's proxy.

    Naming one is enough: a class is subclassed, and a class or a function is handed
    on, without a call.
    """
    tree = ast.parse(source)
    names = _names(tree)
    found: set[str] = set()

    def spelled(node: ast.AST) -> str:
        if not isinstance(node, ast.Name | ast.Attribute):
            return ""
        head, _, rest = ast.unparse(node).partition(".")
        return ".".join(filter(None, (names.get(head, head), rest)))

    def refuses(call: ast.Call, called: str) -> bool:
        if called in _ASKS_FOR_A_PROXY:
            return _keyword(call, "trust_env") in {None, "False"} and all(
                keyword.arg for keyword in call.keywords
            )
        if called == "urllib.request.build_opener":
            return any(
                isinstance(arg, ast.Call)
                and spelled(arg.func) == "urllib.request.ProxyHandler"
                and [ast.unparse(a) for a in arg.args] == ["{}"]
                for arg in call.args
            )
        return called.startswith("httpx.") and _keyword(call, "trust_env") == "False"

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        called = spelled(node.func) if isinstance(node, ast.Call) else ""
        if isinstance(node, ast.Call) and called in _TAKES_A_PROXY | _ASKS_FOR_A_PROXY:
            if refuses(node, called):
                # An opener's empty ProxyHandler is the refusal itself.
                if called != "urllib.request.build_opener":
                    for child in (*node.args, *node.keywords):
                        visit(child, scope)
                return
            found.add(".".join(scope))
        elif spelled(node) in _TAKES_A_PROXY | _ASKS_FOR_A_PROXY or (
            isinstance(node, ast.ImportFrom)
            and node.module in _LIBRARIES
            and any(name.name == "*" for name in node.names)
        ):
            found.add(".".join(scope))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # A program handed to another interpreter as text.
            if "import " in node.value and "urlopen(" in node.value:
                found.add(".".join(scope))
        for child in _children(node):
            visit(child, scope)

    visit(tree, ())
    return found


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("import httpx\ndef f(): httpx.Client()", {"f"}),
        ("import httpx\ndef f(): httpx.Client(trust_env=False)", set()),
        ("import httpx\ndef f(cfg): httpx.Client(trust_env=cfg.trust_env)", {"f"}),
        ("import httpx\ndef f(c: httpx.Client) -> httpx.Client: c.get(u)", set()),
        ("import httpx\nF = Callable[[httpx.Client], int]", set()),
        ("import httpx\ndef f(): send(httpx.post, u)", {"f"}),
        ("import httpx\ndef f(): serve(factory=httpx.AsyncClient)", {"f"}),
        ("import httpx\nclass C(httpx.Client): pass", {"C"}),
        ("from httpx import AsyncClient as C\nclass A:\n  async def f(self): C()", {"A.f"}),
        ("from httpx import *", {""}),
        ("import requests\ndef f(): requests.get(u)", {"f"}),
        ("import requests\ndef f(): requests.session()", {"f"}),
        ("import urllib.request\nurllib.request.urlopen(u)", {""}),
        ("from urllib import request\nrequest.urlopen(u)", {""}),
        ("from urllib.request import urlopen\ndef f(): urlopen(u)", {"f"}),
        ("import urllib.request as r\nr.build_opener(H())", {""}),
        ("import urllib.request as r\nr.build_opener(H(), r.ProxyHandler({}))", set()),
        ("import urllib.request as r\nr.build_opener(r.ProxyHandler({'http': p}))", {""}),
        ("import aiohttp\ndef f(): aiohttp.ClientSession(connector=c)", set()),
        ("import aiohttp\ndef f(): aiohttp.ClientSession(trust_env=True)", {"f"}),
        ("import aiohttp\ndef f(**o): aiohttp.ClientSession(**o)", {"f"}),
        (
            "from mcp.client.streamable_http import streamablehttp_client\n"
            "def f(): streamablehttp_client(u)",
            {"f"},
        ),
        ("S = 'import urllib.request\\nurllib.request.urlopen(u)'", {""}),
    ],
)
def test_the_guard_sees_every_spelling(source: str, found: set[str]) -> None:
    assert _clients_that_may_use_a_proxy(source) == found


def _sources() -> Iterator[tuple[str, str]]:
    for path in _SOURCE.rglob("*.py"):
        yield path.relative_to(_SOURCE).as_posix(), path.read_text(encoding="utf-8")


def test_every_client_that_may_use_a_proxy_is_named() -> None:
    found = {
        f"{name}:{function}"
        for name, source in _sources()
        if name != "utils/direct_httpx.py" and not name.startswith(_OFF_SITE_DIRECTORIES)
        for function in _clients_that_may_use_a_proxy(source)
    }
    assert found == _OFF_SITE | _CONFIGURED_CHECKS


def test_only_the_applications_refuse_the_proxy_themselves() -> None:
    """``trust_env=False`` also drops the site's certificate authority: see ``DirectClient``."""
    found = set()
    for name, source in _sources():
        if name == "utils/direct_httpx.py" or "trust_env" not in source:
            continue
        for function in ast.walk(ast.parse(source)):
            if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef) and any(
                isinstance(node, ast.Call) and _keyword(node, "trust_env") == "False"
                for node in ast.walk(function)
            ):
                found.add(f"{name}:{function.name}")
    assert found == _APPLICATIONS


@pytest.mark.parametrize("check", sorted(_CONFIGURED_CHECKS))
def test_a_configured_check_sends_no_credential(check: str) -> None:
    path, _, function = check.partition(":")
    tree = ast.parse((_SOURCE / path).read_text(encoding="utf-8"))
    (body,) = (n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == function)
    given = {k.arg for call in ast.walk(body) if isinstance(call, ast.Call) for k in call.keywords}
    assert given.isdisjoint({"auth", "cookies", "headers", None})
