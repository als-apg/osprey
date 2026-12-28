"""The browser lane's demo stack: CANOPY deployed, an operator signed in, a scripted agent.

One ``osprey init`` + ``build`` + ``up`` of the demo preset per session, with the
CANOPY payload ``OSPREY_CANOPY_PAYLOAD`` names, on a compose project, port block and
simulator of its own (never the stack on port 10000). Every module of this directory
reuses it: the screen-record tools, the logbook and the restore lanes.

The agent under test is the real one: the operator's chat in the deployed web
terminal of ``alice``, which reaches CANOPY through the terminal's own panel proxy
with the panel token only that terminal's children hold. Its model is a scripted
endpoint (:mod:`tests.e2e.scripted_model`) run inside that container: the web
terminals use the host network, so the container's loopback is where the
deployment's ``ALS_APG_BASE_URL`` points, on any container host. A turn's script
names its calls up front, and may page the capture the last of them made by
following each reply's ``next`` (:data:`_RUNNER`), so a test reads a whole record
the way the agent is told to.

A run without the payload, or whose build left the CANOPY panel out, fails; it
never skips.

CONTAINER SAFETY: every docker invocation names this project's own containers by
exact name or by their compose labels, read-only. Teardown is ``osprey down``
followed by the project-scoped volume sweep (``tests/e2e/_volumes.py``); never a
prune, never a wildcard, never a system-wide operation.
"""

from __future__ import annotations

import contextlib
import json
import os
import pwd
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV
from osprey.deployment.compose_generator import resolve_project_name
from osprey.integrations.canopy.stage import CHECK_ENV, PAYLOAD_ENV
from osprey.port_layout import default_port, layout_ports
from tests.e2e import scripted_model
from tests.e2e._deploy_support import (
    RUNTIME,
    env_from_example,
    find_osprey_console_script,
    format_failure,
    host_stack_lock,
    wait_for_health,
)
from tests.e2e._volumes import remove_project_volumes
from tests.e2e.profile_edits import e2e_scenario_pin, set_pairs
from tests.e2e.scripted_model import SCRIPTED_AUTH_TOKEN

#: This lane's compose project. A compose project is addressed by name, so no
#: other e2e module may deploy under it (``tests/deployment/test_e2e_project_names.py``).
PROJECT_NAME = "osprey-e2e-browser-canopy"
#: This lane's port block (``deployment.port_base``); no other e2e module uses it.
PORT_BASE = 17000
#: Where the scripted model listens inside the operator's web-terminal container:
#: the last port of the block, which no layout slot takes.
SCRIPTED_PORT = PORT_BASE + 999
#: The simulator's Channel Access and pvAccess ports. ``port_base`` does not move
#: them, and at their defaults, 5064 and 5075, the web terminals, which share the
#: host's network, would reach another stack's simulator. Not neighbours: Docker
#: lists neighbouring ports as one range, which the port check of a second
#: ``osprey up`` does not read, so it would take the stack's own ports for busy.
CA_PORT, PVA_PORT = PORT_BASE + 998, PORT_BASE + 996
#: One deployment of this lane per host at a time.
STACK_LOCK = Path(tempfile.gettempdir()) / f"osprey-{PROJECT_NAME}.lock"
#: The operator: demo's roster, whose passwords are the user names.
OPERATOR = "alice"
OPERATOR_PASSWORD = "alice"
#: A shared login of the demo whose own lists hold no logbook panel.
NO_LOGBOOK = "channel-finder"
#: The CANOPY panel's id, which names the agent's tools ``mcp__canopy__<tool>``.
CANOPY = "canopy"

#: ``osprey init`` and ``build`` render and stage; ``up`` builds the images first.
VERB_TIMEOUT_S = 3600
HEALTH_TIMEOUT_S = 600.0
#: One agent turn, from the prompt to the result frame.
TURN_TIMEOUT_MS = 180_000

#: Variables a developer shell or an earlier test may carry that change what a
#: spawned ``osprey`` verb resolves. The payload check is set off for every test
#: run (``tests/conftest.py``); this build must stage the payload.
_SCRUBBED_ENV = (
    "CLAUDECODE",
    CHECK_ENV,
    "OSPREY_TERMINAL_SESSION",
    "OSPREY_TERMINAL_USER",
    "OSPREY_E2E_PROXY_BASE_URL",
)


@dataclass
class DemoStack:
    """The deployed demo stack, as the tests reach it."""

    repo: Path
    #: The nginx gateway, which serves the sign-in and every user's terminal.
    origin: str
    #: The operator's terminal behind the gateway.
    terminal: str
    #: The operator's web-terminal container, by exact name.
    web_container: str
    #: The interpreter that runs OSPREY inside that container.
    container_python: str
    #: The environment the stack's own ``osprey`` verbs run in.
    env: dict[str, str] = field(repr=False)


def _real_home() -> Path:
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def _payload() -> Path:
    raw = os.environ.get(PAYLOAD_ENV, "").strip()
    if not raw:
        pytest.fail(
            f"{PAYLOAD_ENV} is not set: this lane deploys CANOPY and needs a payload "
            "built at the pinned commits (canopy scripts/build-payload.sh)"
        )
    payload = Path(raw).expanduser()
    if not (payload / "STAGED.json").is_file():
        pytest.fail(f"{PAYLOAD_ENV}={payload} holds no STAGED.json: not a built payload")
    return payload


def _run(cmd: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=VERB_TIMEOUT_S
    )


def _verb(osprey: Path, args: list[str], repo: Path, env: dict[str, str]) -> None:
    result = _run([str(osprey), *args], repo, env)
    if result.returncode != 0:
        pytest.fail(format_failure(f"osprey {' '.join(args)}", result))


def _runtime(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [RUNTIME, *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def _web_container(repo: Path) -> str:
    """The operator's web-terminal container, found by this project's compose labels."""
    config = yaml.safe_load((repo / "build" / "config.yml").read_text(encoding="utf-8")) or {}
    project = resolve_project_name(config)
    listed = _runtime(
        "ps",
        "--filter",
        f"label=com.docker.compose.project={project}",
        "--filter",
        f"label=com.docker.compose.service=web-{OPERATOR}",
        "--format",
        "{{.Names}}",
    )
    names = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    assert len(names) == 1, f"web-{OPERATOR} containers of {project}: {names} {listed.stderr}"
    return names[0]


def _container_python(container: str) -> str:
    """The interpreter beside the container's ``osprey`` console script."""
    found = _runtime("exec", container, "sh", "-c", "command -v osprey")
    osprey = found.stdout.strip()
    assert found.returncode == 0 and osprey, format_failure("command -v osprey", found)
    return str(Path(osprey).parent / "python")


@pytest.fixture(scope="session")
def demo_stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DemoStack]:
    """The demo preset deployed with CANOPY on this lane's own project and ports."""
    payload = _payload()
    assert not {SCRIPTED_PORT, CA_PORT, PVA_PORT} & set(layout_ports(PORT_BASE).values())
    base = tmp_path_factory.mktemp("browser-canopy")
    repo = base / PROJECT_NAME
    home, config_dir = base / "home", base / "claude-config"
    home.mkdir()
    config_dir.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in _SCRUBBED_ENV}
    env.setdefault("DOCKER_CONFIG", str(_real_home() / ".docker"))
    env.update(
        {
            "HOME": str(home),
            CLAUDE_CONFIG_DIR_ENV: str(config_dir),
            PAYLOAD_ENV: str(payload),
            "CONTAINER_RUNTIME": RUNTIME,
        }
    )
    osprey = find_osprey_console_script()
    with host_stack_lock(STACK_LOCK):
        remove_project_volumes(PROJECT_NAME, runtime=RUNTIME)
        try:
            # The als-apg provider names its endpoint by a variable the web
            # terminals receive (``.env.users``), so the deployment's agent can be
            # pointed at the scripted model; its key is the scripted token.
            init = _run(
                [
                    str(osprey),
                    "init",
                    str(repo),
                    "--preset",
                    "demo",
                    "--no-git",
                    *e2e_scenario_pin("demo"),
                    *set_pairs(
                        {
                            "port_base": PORT_BASE,
                            "provider": "als-apg",
                            "virtual_accelerator": {"port": CA_PORT, "pva_port": PVA_PORT},
                        }
                    ),
                ],
                base,
                env,
            )
            if init.returncode != 0:
                pytest.fail(format_failure("osprey init", init))
            (repo / ".env").write_text(
                f"{env_from_example(repo)}"
                f"ALS_APG_API_KEY={SCRIPTED_AUTH_TOKEN}\n"
                f"ALS_APG_BASE_URL=http://127.0.0.1:{SCRIPTED_PORT}\n"
                f"{PAYLOAD_ENV}={payload}\n"
            )
            _verb(osprey, ["build", "--dev"], repo, env)
            staged = repo / "build" / "canopy_payload" / "STAGED.json"
            if not staged.is_file():
                pytest.fail(f"the build left the CANOPY panel out: no {staged}")
            _verb(osprey, ["up", "-d", "--dev"], repo, env)
            nginx = default_port("nginx", base=PORT_BASE)
            web = default_port("web", base=PORT_BASE)
            wait_for_health(f"http://127.0.0.1:{web}/health", HEALTH_TIMEOUT_S)
            origin = f"http://127.0.0.1:{nginx}"
            container = _web_container(repo)
            yield DemoStack(
                repo=repo,
                origin=origin,
                terminal=f"{origin}/u/{OPERATOR}",
                web_container=container,
                container_python=_container_python(container),
                env=env,
            )
        finally:
            down = _run([str(osprey), "down"], repo, env) if repo.is_dir() else None
            if down is not None and down.returncode != 0:
                print(format_failure("osprey down", down))
            remove_project_volumes(PROJECT_NAME, runtime=RUNTIME)
            shutil.rmtree(repo / "build" / ".venv", ignore_errors=True)


@pytest.fixture(scope="session")
def no_logbook_terminal(demo_stack: DemoStack) -> str:
    """The terminal of a login that has the CANOPY panel and not the logbook's.

    The demo has no such login. This adds the CANOPY panel to :data:`NO_LOGBOOK`
    and deploys the stack again, unless an earlier module did.
    """
    tier = demo_stack.repo / "tiers" / f"{NO_LOGBOOK}.yml"
    text = tier.read_text(encoding="utf-8")
    panels = yaml.safe_load(text)["web_panels"]
    assert "ariel" not in panels, f"{tier} has the logbook panel"
    if CANOPY not in panels:
        listed = f"\nweb_panels:\n  - {NO_LOGBOOK}"
        assert text.count(listed) == 1, f"{tier} no longer lists its panels as expected"
        tier.write_text(text.replace(listed, f"{listed}\n  - {CANOPY}"), encoding="utf-8")
        osprey = find_osprey_console_script()
        _verb(osprey, ["build", "--dev"], demo_stack.repo, demo_stack.env)
        _verb(osprey, ["up", "-d", "--dev"], demo_stack.repo, demo_stack.env)
    return f"{demo_stack.origin}/u/{NO_LOGBOOK}"


# --------------------------------------------------------------------------- #
# The operator's browser
# --------------------------------------------------------------------------- #


@dataclass
class Operator:
    """A signed-in operator: the browser context and its pages."""

    stack: DemoStack
    context: Any
    #: A page of the terminal's origin that is no operator window: the chat is
    #: driven from here, so that a turn needs no CANOPY page open.
    driver: Any
    #: The terminal page with the SCREENS panel, once :meth:`open_screens` ran.
    page: Any = None
    canopy: Any = None

    def open_screens(self) -> Any:
        """Open the terminal with its SCREENS panel; return the CANOPY frame."""
        from tests.interfaces._browser import wait_for_page_ready

        self.page = self.context.new_page()
        self.page.goto(f"{self.stack.terminal}/", wait_until="domcontentloaded")
        wait_for_page_ready(self.page)
        self.page.click(f'.panel-rail-button[data-panel-id="{CANOPY}"]', timeout=30_000)
        frame = self.page.wait_for_selector(
            f'iframe.panel-iframe[data-panel-id="{CANOPY}"]', state="attached", timeout=60_000
        ).content_frame()
        assert frame is not None, "the SCREENS panel holds no frame"
        # Polled on a timer: the default polls on animation frames, which a frame
        # that is still coming into view may not get.
        frame.wait_for_function(
            "() => !!(window.__canopy && window.__canopy.screenRecord)",
            timeout=60_000,
            polling=250,
        )
        self.canopy = frame
        return frame

    def page_record(self, screen_id: str, timeout_s: float = 60.0) -> dict[str, Any]:
        """The record the operator's page mounts for *screen_id*, once it is drawn."""
        assert self.canopy is not None, "no SCREENS panel is open"
        deadline = time.monotonic() + timeout_s
        last: Any = None
        while time.monotonic() < deadline:
            answer = self.canopy.evaluate("() => window.__canopy.screenRecord()")
            if answer:
                last = json.loads(answer["full"])
                if last["screen"]["id"] == screen_id and last["status"] == "drawn":
                    return last
            time.sleep(0.5)
        raise AssertionError(f"the page never drew {screen_id}; last record: {last}")

    def chat(self, prompt: str) -> list[dict[str, Any]]:
        """One chat turn of the operator's agent: every frame up to its result.

        Ends early on a ``permission_request`` frame, which the caller asserts on:
        a prompt left open would hold the turn until its silence deadline.
        """
        answer = self.driver.evaluate(_CHAT_JS, {"prompt": prompt, "chat_id": str(uuid.uuid4())})
        assert answer["status"] == 200, f"the chat refused the turn: {answer}"
        return answer["events"]

    def activity(self) -> list[dict[str, Any]]:
        """The operator's agent-activity history, newest first."""
        url = f"{self.stack.terminal}/api/agent-activity/recent?limit=200"
        response = self.context.request.get(url)
        assert response.ok, response.text()
        return response.json()["events"]

    def record_rows(self) -> list[dict[str, Any]]:
        """The history rows of the agent's window reads on CANOPY, newest first."""
        return [
            row["target"]["record"]
            for row in self.activity()
            if row.get("tool") == "get_screen_record"
            and isinstance(row.get("target"), dict)
            and row["target"].get("panel") == CANOPY
            and "record" in row["target"]
        ]


#: Posts one turn to the chat from inside the page, so the session cookie and the
#: page's origin go with it as they do for the operator's own chat, and reads the
#: SSE frames until the result or a permission prompt.
_CHAT_JS = """
async ({prompt, chat_id}) => {
  const response = await fetch('api/chat?stream=true', {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'Accept': 'text/event-stream'},
    body: JSON.stringify({prompt, chat_id}),
  });
  if (!response.ok) return {status: response.status, text: await response.text(), events: []};
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const events = [];
  let buffer = '';
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, {stream: true});
    let cut;
    while ((cut = buffer.indexOf('\\n')) >= 0) {
      const line = buffer.slice(0, cut).trim();
      buffer = buffer.slice(cut + 1);
      if (!line.startsWith('data:')) continue;
      let event;
      try { event = JSON.parse(line.slice(5)); } catch { continue; }
      events.push(event);
      if (event.type === 'permission_request' || event.type === 'result') {
        await reader.cancel();
        return {status: 200, events};
      }
    }
  }
  return {status: 200, events};
}
"""


def sign_in(page: Any, terminal: str) -> None:
    """Open *terminal* in *page* and sign in as the operator."""
    from tests.interfaces._browser import wait_for_page_ready

    page.goto(f"{terminal}/", wait_until="load")
    wait_for_page_ready(page)
    # An own card states the user and asks only for the password; a shared card
    # also asks the opener's name.
    if page.locator("#username").count():
        page.fill("#username", OPERATOR)
    page.fill("#password", OPERATOR_PASSWORD)
    with page.expect_navigation():
        page.click("button.login-submit")


@pytest.fixture
def operator(demo_stack: DemoStack) -> Iterator[Operator]:
    """``alice`` signed in at the gateway, with a driver page on her terminal."""
    from playwright.sync_api import sync_playwright

    from tests._playwright import chromium_available
    from tests.interfaces.conftest import _DISMISS_TOUR

    if not chromium_available():
        pytest.fail("Playwright Chromium is not installed; this lane needs it")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            sign_in(page, demo_stack.terminal)
            # The lane is served over HTTP/1.1, where a browser holds six connections
            # to a host. BLUESKY keeps two streams open: with the hub's, CANOPY's and
            # the chat's they take all six, and the window cannot answer the agent.
            # The hub may open BLUESKY by itself when it starts.
            context.route("**/panel/bluesky/**", lambda route: route.abort())
            # The first-visit tour covers the page 700 ms after it loads; no test
            # here is about it, and a click that comes later would never land.
            context.add_init_script(_DISMISS_TOUR)
            # The driver: a same-origin page of the terminal that opens no window.
            page.goto(  # page-ready: /health is a JSON document, not a page OSPREY dresses
                f"{demo_stack.terminal}/health", wait_until="load"
            )
            yield Operator(stack=demo_stack, context=context, driver=page)
        finally:
            browser.close()


# --------------------------------------------------------------------------- #
# The scripted agent
# --------------------------------------------------------------------------- #

#: The record tool, as the agent names it.
RECORD_TOOL = f"mcp__{CANOPY}__get_screen_record"

#: Appended to :mod:`tests.e2e.scripted_model`'s own source and run inside the
#: operator's container: its endpoint, bound where the deployment points the
#: agent, with a script read from argv. Since the last plain prompt of the
#: conversation it delivers ``calls`` in order, one per turn; with ``page`` it
#: then pages the capture the last call made, part by part (header, channels,
#: widgets, writes), following every ``next``. It serves until stdin closes and
#: then prints what it saw: the conversation of the last agent request (images
#: dropped), whether every request carried the scripted token, and what it refused.
_RUNNER = r'''

import sys as _sys

_PORT = int(_sys.argv[1])
_PLAN = json.loads(_sys.argv[2])
_PARTS = ["header", "channels", "widgets", "writes"]


def _texts(content):
    if isinstance(content, str):
        return [content]
    return [b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"]


def _objects(texts):
    found = []
    for text in texts:
        try:
            value = json.loads(text)
        except ValueError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


def _since_prompt(messages):
    """The (tool_use, tool_result texts) pairs since the last plain prompt."""
    start = 0
    for index, message in enumerate(messages):
        content = message.get("content")
        if message.get("role") == "user" and not (
            isinstance(content, list)
            and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
        ):
            start = index + 1
    uses, results = [], {}
    for message in messages[start:]:
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                uses.append(block)
            elif block.get("type") == "tool_result":
                results[block.get("tool_use_id")] = _texts(block.get("content"))
    return [(use, results.get(use.get("id"), [])) for use in uses]


def _page_after(use, texts):
    replies = _objects(texts)
    args = use.get("input") or {}
    capture = args.get("capture")
    if capture is not None:
        nxt = next((r["next"] for r in replies if r.get("next")), None)
        if nxt:
            return {"capture": capture, **nxt}
        later = _PARTS.index(args["part"]) + 1
        return {"capture": capture, "part": _PARTS[later]} if later < len(_PARTS) else None
    held = next((r["capture"]["id"] for r in replies if isinstance(r.get("capture"), dict)), None)
    if held is None:
        return None
    header_whole = any(r.get("header") is not None for r in replies if "header" in r)
    return {"capture": held, "part": "channels" if header_whole else "header"}


def _next_call(messages):
    done = _since_prompt(messages)
    calls = _PLAN["calls"]
    if len(done) < len(calls):
        return calls[len(done)]
    if not _PLAN.get("page") or not done:
        return None
    args = _page_after(*done[-1])
    return None if args is None else {"name": _PLAN["record_tool"], "input": args}


class _Agent(ScriptedModel):
    def __init__(self):
        super().__init__([[ScriptedCall("unused")]])
        self.conversation = []

    def note_unexpected(self, method, path):
        # The hub names each chat session in one OpenAI-protocol completion on
        # the same provider (osprey.services.session_naming). That is no agent
        # turn; refused, the session keeps its first-prompt title.
        if method == "POST" and path.split("?")[0].endswith("/chat/completions"):
            return
        super().note_unexpected(method, path)

    def start(self):
        self._server = ThreadingHTTPServer(("127.0.0.1", _PORT), _handler_for(self))
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def answer(self, body, credential):
        messages = [m for m in body.get("messages") or [] if isinstance(m, dict)]
        tools = [t.get("name", "") for t in body.get("tools") or [] if isinstance(t, dict)]
        with self._lock:
            self.requests.append(RecordedRequest(tools, [], credential, len(messages) if tools else None))
        if not tools:
            return [{"type": "text", "text": FINAL_TEXT}], "end_turn"
        self.conversation = messages
        call = _next_call(messages)
        if call is None:
            return [{"type": "text", "text": FINAL_TEXT}], "end_turn"
        block = {
            "type": "tool_use",
            "id": f"toolu_scripted_{uuid.uuid4().hex[:16]}",
            "name": call["name"],
            "input": call["input"],
        }
        return [block], "tool_use"


def _strip(messages):
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("content"), list):
                block["content"] = [
                    {"type": "image"} if isinstance(b, dict) and b.get("type") == "image" else b
                    for b in block["content"]
                ]
    return messages


_agent = _Agent()
_agent.start()
print("READY", flush=True)
_sys.stdin.read()
_agent.stop()
print(json.dumps({
    "conversation": _strip(_agent.conversation),
    "credentials_ok": all(r.credential == SCRIPTED_AUTH_TOKEN for r in _agent.requests),
    "unexpected": _agent.unexpected,
}))
'''


@dataclass
class ToolCall:
    """One call the agent made in a turn and the text blocks its result carried."""

    name: str
    input: dict[str, Any]
    texts: list[str]
    #: Whether the result carried an image (the screenshot's picture).
    image: bool = False

    def objects(self) -> list[dict[str, Any]]:
        """Every text block that is a JSON object, parsed."""
        found = []
        for text in self.texts:
            with contextlib.suppress(ValueError):
                value = json.loads(text)
                if isinstance(value, dict):
                    found.append(value)
        return found


@dataclass
class AgentRun:
    """What the scripted model saw of one turn, read once the turn is over."""

    calls: list[ToolCall] = field(default_factory=list)

    def load(self, report: dict[str, Any]) -> None:
        assert report["unexpected"] == [], f"requests the scripted model refused: {report}"
        assert report["credentials_ok"], "a scripted request presented another credential"
        uses: list[dict[str, Any]] = []
        results: dict[str, Any] = {}
        for message in report["conversation"]:
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    uses.append(block)
                elif block.get("type") == "tool_result":
                    results[block.get("tool_use_id")] = block.get("content")
        for use in uses:
            content = results.get(use["id"])
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            blocks = blocks or []
            self.calls.append(
                ToolCall(
                    name=use["name"],
                    input=use.get("input") or {},
                    texts=[b.get("text", "") for b in blocks if b.get("type") == "text"],
                    image=any(b.get("type") == "image" for b in blocks),
                )
            )


@contextlib.contextmanager
def scripted_agent(
    stack: DemoStack, calls: list[dict[str, Any]], *, page: bool = False
) -> Iterator[AgentRun]:
    """The scripted model of one turn, served in the operator's container.

    Args:
        stack: The deployed stack.
        calls: ``{"name", "input"}`` of each call, delivered in order.
        page: Then page the capture the last call made, to its end.

    Yields:
        The run, filled in once the block ends and the endpoint has stopped.
    """
    source = Path(scripted_model.__file__).read_text(encoding="utf-8")
    plan = {"calls": calls, "page": page, "record_tool": RECORD_TOOL}
    process = subprocess.Popen(
        [
            RUNTIME,
            "exec",
            "-i",
            stack.web_container,
            stack.container_python,
            "-c",
            source + _RUNNER,
            str(SCRIPTED_PORT),
            json.dumps(plan),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready = process.stdout.readline() if process.stdout else ""
    if ready.strip() != "READY":
        process.kill()
        _out, err = process.communicate(timeout=30)
        raise AssertionError(f"the scripted model did not start in the container: {ready}{err}")
    run = AgentRun()
    try:
        yield run
    finally:
        out, err = process.communicate(input="", timeout=60)
        lines = [line for line in out.splitlines() if line.strip()]
        assert process.returncode == 0 and lines, f"the scripted model failed: {err}"
        run.load(json.loads(lines[-1]))


def container_file(stack: DemoStack, path: str) -> bytes:
    """A file of the operator's container, read by exact container name."""
    result = subprocess.run(
        [RUNTIME, "exec", stack.web_container, "cat", path],
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return result.stdout
