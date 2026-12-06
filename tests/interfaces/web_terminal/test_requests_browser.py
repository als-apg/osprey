"""Browser test: Requests between signed-in logins over one real record.

Every login runs its own in-process web terminal, reached under ``/u/<login>/``
behind the nginx stand-in the other non-container browser suites use, so the
page names its login from its prefix exactly as a deployment's does. The apps
share one real agent-record service (the embedded backend, served over HTTP)
whose spool root is where each terminal writes: what one login sends, another
login's terminal reads back folded, with the record's own standing and access
rules. Each login gets its own browser context.

Pinned flows:

  * alice's refused write offers a limit request; she sends it with her
    session attached, and carol's count rises without a reload; carol reads
    the session up to the filing, a decline without a reason is refused in the
    dialog and by the route, and with one it reaches alice;
  * a Problem with its session attached: carol drafts an issue (the completion
    is a stub), edits it and confirms, and the record holds the ``issue``;
  * a filing made after ``/clear`` attaches the conversation the operator is
    in, and the receiver reads that one, not the one before the clear;
  * with no tracker configured the receiver sees no Draft control;
  * a Notice offers no answers, counts until opened and stops once withdrawn;
  * bob files Access from the form and can open nothing of alice's;
  * one case per filing origin -- the refusal chips, the interface switch, the
    answer report, the form, the CANOPY share, the agent's filing and the
    scenario seed -- each filed through its own writer and read by carol with
    its origin line.

The seams (D21): an attached session's record entries are appended to the
embedded backend, as the tailer would have written them; the record service
builds its tracker from an injected factory (a stub that posts nowhere); the
draft's completion is a stub on the receiving terminal's ``app.state``.

The dialog's 200-request wall-clock bound lives in ``test_requests_wallclock.py``
and runs serially, outside the parallel browser lane.

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from osprey.agent_record import contract as c
from osprey.agent_record import credentials as creds
from osprey.agent_record import identities as ids
from osprey.agent_record import service
from osprey.agent_record.backends.embedded import EmbeddedBackend
from osprey.agent_record.client import RecordClient
from osprey.interfaces._serving import run_app_server
from osprey.interfaces.web_terminal import app as app_module
from osprey.requests import filing, submit
from osprey.requests import state as st
from tests.agent_record.test_identities import _config as _identities_config
from tests.interfaces._browser import wait_for_page_ready
from tests.interfaces._hub import LONG_LIVED_SHELL, hub_app
from tests.interfaces.web_terminal._user_terminal import nginx_stand_in

pytestmark = [pytest.mark.browser, pytest.mark.slow]

try:
    from playwright.sync_api import Browser, Page, expect

    _PLAYWRIGHT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PLAYWRIGHT_AVAILABLE = False

needs_playwright = pytest.mark.skipif(not _PLAYWRIGHT_AVAILABLE, reason="playwright not installed")

ALICE, BOB, CAROL = "alice", "bob", "carol"
LOGINS = (ALICE, BOB, CAROL)
#: carol receives requests; alice and bob are persons.
RECEIVERS = frozenset({CAROL})

#: A change in one terminal shows in another within this (PLAN bound: 10 s).
#: A bound is a time, so it is held in ``test_requests_wallclock.py``, which
#: runs alone; this file runs in the parallel browser lane, where a loaded host
#: can stretch one count poll past it, so a count here waits up to SETTLE_MS.
COUNT_BOUND_MS = 10_000
#: The ceiling of every other wait: a page settling, a write landing, a count
#: reaching another terminal.
SETTLE_MS = 20_000
#: A first page load: a fresh terminal serves every module cold, and the
#: parallel browser lane loads the host, so it gets more than Playwright's 30 s.
LOAD_MS = 60_000

WRITE = "mcp__controls__channel_write"
#: The write a login whose tier writes nothing can still try: the Python
#: executor is read/write mixed, so a never tier keeps it and the writes check
#: refuses its write-mode call ``tier_never``. The channel write tool itself is
#: removed from such a login's agent and is never refused.
EXECUTE = "mcp__python__execute"
CHANNEL = "SR:QF:SP"
TIER_PROMPT = "Write 12.5 to SR:QF:SP."
LIMITS_PROMPT = "Set SR:QF:SP to 12.5 now."
#: The deployment's built limits: 12.5 is above the maximum, so a limit
#: request for it is checkable at a start and answered with Decline.
LIMITS = {CHANNEL: {"writable": True, "min_value": 0.0, "max_value": 10.0}}

TRACKER_URL = "https://github.com/acme/requests"
TRACKER_TOKEN_ENV = "REQUESTS_TRACKER_TOKEN"
POSTED_URL = f"{TRACKER_URL}/issues/7"

#: The detail's origin line per filing origin (requests-client.js ORIGIN_LINES).
ORIGIN_LINES = {
    "chip": "Filed from a refused tool call",
    "limits": "Filed from a refused write",
    "interface": "Filed from the terminal",
    "turn": "Filed from an agent answer",
    "feedback": "Filed from Feedback",
    "canopy": "Filed from a CANOPY share",
    "form": "Filed from Requests",
    "agent": "Filed by the agent, approved by the sender",
    "scenario": "Seeded by the scenario",
}

#: requests-client.js: the attach switch, its line, the dialog's label and line.
ATTACH_LABEL = "Attach this session (recommended)"
ATTACH_SAYS = "Admins can read this session up to now."
ATTACH_NONE = "No session yet."
ATTACHED_LABEL = "Attached session"
ATTACHED_SAYS = "Admins can read this session up to the filing."
SAY_DECLINE = "Decline needs a reason."
SAY_NOTICE = "Notices come from the deployment admins and go to every login."
SAY_NOTICE_RECEIVER = "Withdraw takes this notice down for every login."

DIALOG = ".osprey-list-detail"
ROWS = f"{DIALOG} [role='option']"
ROW_BUTTON = "#panel-requests-btn"
BADGE = "#panel-requests-badge"
DRAFT = f"{DIALOG} .osprey-detail .rq-draft"


@pytest.fixture(autouse=True)
def _record_on(monkeypatch):
    monkeypatch.delenv(c.RECORD_OFF_ENV, raising=False)


# ---------------------------------------------------------------------------
# One real record
# ---------------------------------------------------------------------------


def _token(login: str) -> str:
    return f"token-of-{login}-0123456789"


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def deployment_config(project_root: Path, *, tracker: bool) -> dict[str, Any]:
    """Terminals alice, bob and carol; carol receives requests.

    With *tracker*, ``requests.tracker`` names one and its token variable is
    set in the service env, so drafts and issues are offered.
    """
    config = copy.deepcopy(_identities_config(workers=1))
    config["modules"]["web_terminals"]["users"] = list(LOGINS)
    config["deployment"]["request_standing"] = {
        login: {"person": True, "request_receiver": login in RECEIVERS} for login in LOGINS
    }
    if tracker:
        config["requests"] = {"tracker": {"url": TRACKER_URL, "token_env": TRACKER_TOKEN_ENV}}
    config["project_root"] = str(project_root)
    return config


class StubTracker:
    """The tracker the record service builds (D16, D15): finds nothing, posts nowhere."""

    def __init__(self) -> None:
        self.opened: list[tuple[str, str, tuple[str, ...]]] = []

    def __call__(self, _tracker: Any, _token: str) -> StubTracker:
        return self

    def search(self, _text: str, _limit: int = 5) -> list[dict[str, str]]:
        return []

    def open_item(self, title: str, body: str, labels: Any = ()) -> str:
        self.opened.append((title, body, tuple(labels)))
        return POSTED_URL

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class Record:
    """The served record service, its backend and the spool root every terminal writes under."""

    url: str
    spool_root: Path
    backend: EmbeddedBackend
    tracker: StubTracker | None

    def client(self, login: str) -> RecordClient:
        return RecordClient(self.url, login, _token(login))

    def spool(self, login: str) -> Path:
        return self.spool_root / login

    def file(self, login: str, **fields: Any) -> dict[str, Any]:
        """File through the real send sequence as *login*; the request as it landed."""
        body: dict[str, Any] = {
            "kind": st.KIND_ACCESS,
            "title": "Write the RF setpoint",
            "text": "for the conditioning run",
            "origin": "form",
            "facts": {},
        }
        body.update(fields)
        sent = submit.submit(self.client(login), spool_dir=self.spool(login), **body)
        return dict(sent.request)

    def get(self, login: str, request_id: str) -> dict[str, Any] | None:
        answer = self.client(login).request_get(request_id, wait=c.Drain())
        assert answer.available, answer.unavailable
        return answer.data

    def listed(self, login: str) -> list[dict[str, Any]]:
        answer = self.client(login).requests_list(wait=c.Drain())
        assert answer.available, answer.unavailable
        return list(answer.data["requests"])

    def session(self, login: str, session_id: str, turns: list[tuple[str, str]]) -> None:
        """Append *login*'s transcript entries of *session_id*, as the tailer would.

        *turns* are ``(role, text)`` pairs, oldest first, stamped a minute
        before now, so every one is before a filing that follows.
        """
        start = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=1)
        entries = []
        for n, (role, text) in enumerate(turns):
            when = start + timedelta(seconds=n)
            entries.append(
                c.Entry(
                    key=f"cc:{login}:{session_id}:u{n}:0",
                    kind=c.KIND_PROMPT if role == "user" else c.KIND_ANSWER,
                    ts=when,
                    identity=login,
                    body={"text": text},
                    session_id=session_id,
                )
            )
        self.backend.append(entries)


@contextmanager
def record_service(
    tmp_path: Path, seed: list[c.Entry] | None = None, *, tracker: bool = False
) -> Iterator[Record]:
    """The agent-record service on the embedded backend, served over HTTP."""
    root = tmp_path / "record-service"
    root.mkdir()
    (root / "archive").mkdir(mode=0o700)
    config = deployment_config(tmp_path / "deploy", tracker=tracker)
    lines = "".join(
        creds.verifier_line(login, _token(login)) + "\n" for login in ids.credential_table(config)
    )
    env = {
        creds.VERIFIER_ENV: _b64(lines),
        creds.SECRETS_ENV: _b64(json.dumps(["s3cr3t-token-value-0123456789"])),
        service.SPOOL_ROOT_ENV: str(root / "spool"),
        service.RECORD_DIR_ENV: str(root / "record"),
        service.TRANSCRIPTS_DIR_ENV: str(root / "transcripts"),
        service.ARCHIVE_DIR_ENV: str(root / "archive"),
    }
    stub = StubTracker() if tracker else None
    if tracker:
        env[TRACKER_TOKEN_ENV] = "tracker-token-0123456789"
    with EmbeddedBackend(root / "record.duckdb") as backend:
        if seed:
            backend.append(seed)
        extra = {} if stub is None else {"tracker_factory": stub}
        app = service.create_app(config=config, backend=backend, env=env, **extra)
        with run_app_server(app) as url:
            yield Record(url=url, spool_root=root / "spool", backend=backend, tracker=stub)


# ---------------------------------------------------------------------------
# One terminal per login
# ---------------------------------------------------------------------------


def _tier_deny() -> str:
    from osprey_connectors.refusals import refusal_text

    return refusal_text("tier_never", "real")


def _limits_deny() -> str:
    """The limits hook's deny for one refused write, as the CLI hands it back."""
    import osprey.templates.claude_code.claude.hooks.osprey_limits as limits_hook
    from osprey_connectors.errors import ChannelLimitsViolationError

    exc = ChannelLimitsViolationError(
        channel_address=CHANNEL,
        value=12.5,
        violation_type="MAX_EXCEEDED",
        violation_reason="Value 12.5 above maximum 10.0",
        min_value=0.0,
        max_value=10.0,
    )
    reason = limits_hook._deny_reason(
        [f"  {CHANNEL}=12.5: {exc}"], [limits_hook._refused_write(CHANNEL, 12.5, exc)]
    )
    return f"PreToolUse:{WRITE} hook error: [python3 .claude/hooks/osprey_limits.py]: " + reason


#: The transcript a ``/clear`` moves the chat child to; its result names it.
CLEARED_TO = str(uuid.uuid4())


def _chat_patches(home: Path) -> list[Any]:
    """The SDK seam of ``live_chat_server``, with a client that can refuse a write.

    The shared fake has no tool-result step, so the scripted child is this
    suite's own subclass. Like a real child it reports the transcript it is on
    in every result: the one it was started on, until a ``/clear`` moves it to
    :data:`CLEARED_TO`. For the two refusal prompts it yields the write, its
    refused result and a closing line; any other prompt answers one line.
    """
    from claude_agent_sdk import TextBlock, ToolResultBlock, ToolUseBlock

    from tests.interfaces.web_terminal import _chat_server as chat
    from tests.interfaces.web_terminal._fakes import (
        assistant_message,
        result_message,
        user_message,
    )

    calls = {
        TIER_PROMPT: (EXECUTE, {"code": f"caput('{CHANNEL}', 12.5)", "execution_mode": "write"}),
        LIMITS_PROMPT: (WRITE, {"channel": CHANNEL, "value": 12.5}),
    }
    denies = {TIER_PROMPT: _tier_deny(), LIMITS_PROMPT: _limits_deny()}

    class SessionClient(chat._FakeSDKClient):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            options = self.options
            self.transcript = (
                (getattr(options, "resume", None) or getattr(options, "session_id", None))
                if options is not None
                else None
            ) or "sdk-session"

        async def receive_response(self):
            prompt = await self._pending.get()
            deny = denies.get(prompt)
            if prompt == "/clear":
                self.transcript = CLEARED_TO
            elif deny is None:
                yield assistant_message([TextBlock("ok")])
            else:
                tool, tool_input = calls[prompt]
                use = ToolUseBlock("tu_write", tool, tool_input)
                yield assistant_message([use])
                yield user_message([ToolResultBlock("tu_write", deny, is_error=True)])
                yield assistant_message([TextBlock("The write was refused.")])
            yield result_message(session_id=self.transcript)

    chat._reset_fake_state()
    seam = chat._SEAM
    return [
        patch.dict(
            os.environ,
            {
                "CLAUDE_CONFIG_DIR": str(home / "claude"),
                "OSPREY_AGENT_DATA_ROOT": str(home / "agent_data"),
            },
        ),
        patch(f"{seam}.HAS_SDK", True),
        patch("osprey.interfaces.web_terminal.routes.chat.HAS_SDK", True),
        patch(chat._CLIENT, SessionClient),
        patch(
            f"{seam}.build_system_prompt", return_value={"type": "preset", "preset": "claude_code"}
        ),
        patch(f"{seam}.get_facility_timezone", return_value=None),
    ]


@dataclass
class DraftStub:
    """The draft's completion (D21): answers *answer* and keeps every prompt it was sent."""

    answer: dict[str, Any]
    prompts: list[str] = field(default_factory=list)

    async def __call__(self, _system: str, user: str) -> str:
        self.prompts.append(user)
        return json.dumps(self.answer)


@dataclass(frozen=True)
class Terminal:
    """One login's served terminal: its base URL and its project directory."""

    url: str
    project: Path


@contextmanager
def terminal(
    tmp_path: Path,
    record: Record,
    login: str,
    *,
    draft: DraftStub | None = None,
    writes: bool = False,
) -> Iterator[Terminal]:
    """*login*'s web terminal, served under ``/u/<login>``.

    The app self-addresses under the prefix (``compute_url_prefix`` answers it
    while the factory runs), so the page's ``loginFromPrefix`` names *login*.
    After start-up the app is given *login*'s record client and spool, as a host
    that runs several logins in one process does (``_request_seams``), and the
    draft completion stub when one is given. The rendered config names a
    limits database, so a limit request is judged against built limits.
    The render carries no write tier, so the login writes nothing (tier
    ``never``); *writes* renders it at the tier ``asked`` instead.
    """
    from osprey.interfaces.web_terminal.routes.requests import (
        DRAFT_COMPLETION_STATE,
        count_keeper,
    )
    from tests.interfaces.web_terminal._chat_server import _write_turn_hook_settings

    home = tmp_path / f"terminal-{login}"
    project = home / "project"
    project.mkdir(parents=True)
    (home / "_agent_data").mkdir()
    _write_turn_hook_settings(project)
    database = home / "channel_limits.json"
    database.write_text(json.dumps(LIMITS))
    config = project / "config.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "project_name": f"requests-{login}",
                "requests": {"enabled": True},
                "control_system": {
                    "limits_checking": {"database_path": str(database)},
                    **({"writes": "asked"} if writes else {}),
                },
            }
        )
    )
    prefix = f"/u/{login}"
    with hub_app(
        home / "_agent_data",
        patch.object(app_module, "compute_url_prefix", return_value=prefix),
        *_chat_patches(home),
        shell_command=LONG_LIVED_SHELL,
        config_path=str(config),
        project_dir=project,
    ) as app:
        with run_app_server(nginx_stand_in(app, prefix)) as server_url:
            app.state.record_client = record.client(login)
            app.state.request_spool_dir = record.spool(login)
            if draft is not None:
                setattr(app.state, DRAFT_COMPLETION_STATE, draft)
            count_keeper(app).poke()
            yield Terminal(url=f"{server_url}{prefix}", project=project)


@contextmanager
def deployment(
    tmp_path: Path,
    logins: tuple[str, ...],
    seed: list[c.Entry] | None = None,
    *,
    tracker: bool = False,
    draft: DraftStub | None = None,
    writes: tuple[str, ...] = (),
):
    """One record and a terminal for each of *logins*: ``(record, {login: Terminal})``.

    *draft*, when given, is the receiver's draft completion. Every page
    :func:`open_terminal` opened is closed before the servers stop.
    """
    with ExitStack() as stack:
        record = stack.enter_context(record_service(tmp_path, seed, tracker=tracker))
        terminals = {
            login: stack.enter_context(
                terminal(
                    tmp_path,
                    record,
                    login,
                    draft=draft if login in RECEIVERS else None,
                    writes=login in writes,
                )
            )
            for login in logins
        }
        try:
            yield record, terminals
        finally:
            # Pages go before their servers: a page still polling, or holding
            # the terminal's WebSocket, keeps a server's shutdown waiting.
            while _CONTEXTS:
                _CONTEXTS.pop().close()


# ---------------------------------------------------------------------------
# Page helpers
# ---------------------------------------------------------------------------


#: The browser contexts the running deployment's pages live in.
_CONTEXTS: list[Any] = []


def open_terminal(browser: Browser, here: Terminal) -> Page:
    """A page of its own browser context, with the Requests row on screen."""
    context = browser.new_context()
    _CONTEXTS.append(context)
    page = context.new_page()
    page.goto(here.url, wait_until="domcontentloaded", timeout=LOAD_MS)
    wait_for_page_ready(page)
    expect(page.locator(ROW_BUTTON)).to_be_visible(timeout=SETTLE_MS)
    page.evaluate("() => { window.__requestsNoReload = true; }")
    return page


def not_reloaded(page: Page) -> bool:
    return page.evaluate("() => window.__requestsNoReload === true")


def open_requests(page: Page) -> None:
    page.locator(ROW_BUTTON).click()
    expect(page.locator(DIALOG)).to_be_visible(timeout=SETTLE_MS)


def close_requests(page: Page) -> None:
    page.locator(f"{DIALOG} [data-list-detail-close]").click()
    expect(page.locator(DIALOG)).to_have_count(0, timeout=SETTLE_MS)


def row(page: Page, title: str):
    return page.locator(ROWS).filter(has_text=title)


def select(page: Page, title: str) -> None:
    """Select the row titled *title* and wait for its detail."""
    expect(row(page, title)).to_have_count(1, timeout=SETTLE_MS)
    row(page, title).click()
    expect(page.locator(f"{DIALOG} .rq-detail-title")).to_have_text(title, timeout=SETTLE_MS)


def state_of(page: Page):
    return page.locator(f"{DIALOG} .osprey-detail .rq-meta .rq-state")


def say(page: Page):
    """The foot's lines; the first is the one a refused action flashes."""
    return page.locator(f"{DIALOG} .osprey-detail-foot .rq-say")


def action(page: Page, name: str):
    return page.locator(f"{DIALOG} .osprey-detail-foot button[data-action='{name}']")


def foot_buttons(page: Page):
    return page.locator(f"{DIALOG} .osprey-detail-foot button")


def reply_field(page: Page):
    return page.locator(f"{DIALOG} .osprey-detail-foot input.rq-reply")


def session_turns(page: Page):
    return page.locator(f"{DIALOG} .osprey-detail .rq-session .rq-turn-text")


def attach_switch(page: Page):
    return page.locator(f"{DIALOG} .rq-form-attach input[type='checkbox']")


def send_form(page: Page, title: str | None = None) -> None:
    """Fill the open filing form's title when given, send it, wait for the detail."""
    title_box = page.locator(f"{DIALOG} input.rq-form-title")
    expect(title_box).to_be_visible(timeout=SETTLE_MS)
    if title is not None:
        title_box.fill(title)
    sent_title = title_box.input_value()
    page.locator(f"{DIALOG} .rq-form-actions button[data-action='send']").click()
    expect(page.locator(f"{DIALOG} .rq-detail-title")).to_have_text(sent_title, timeout=SETTLE_MS)


def new_request(page: Page, kind: str) -> None:
    """Open the filing form from the dialog's head and pick *kind*."""
    open_requests(page)
    page.locator(f"{DIALOG} button[data-do='new-request']").click()
    page.locator(f"{DIALOG} .rq-kind[data-kind='{kind}']").click()


def api(page: Page, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    """Call a terminal route from inside *page*, as its own scripts do."""
    answer = page.evaluate(
        """async ([method, path, body]) => {
            const init = { method, headers: { 'Content-Type': 'application/json' } };
            if (body !== null) init.body = JSON.stringify(body);
            const res = await fetch(window.__OSPREY_PREFIX__ + path, init);
            let json = null;
            try { json = await res.json(); } catch (e) { json = null; }
            return { status: res.status, body: json };
        }""",
        [method, path, body],
    )
    return answer["status"], answer["body"]


def page_module(page: Page) -> str:
    """The prefix a page's own modules are served under, for an ``import()``
    that must reach the same module instance the page runs."""
    return page.evaluate("() => window.__OSPREY_PREFIX__")


def send_prompt(page: Page, text: str) -> None:
    box = page.locator('#operator-container textarea[aria-label="Message the agent"]')
    expect(box).to_be_enabled(timeout=SETTLE_MS)
    box.fill(text)
    box.press("Enter")
    expect(box).to_have_value("", timeout=SETTLE_MS)


def chat_turn(page: Page, prompt: str, *, answer: str = "ok") -> None:
    """Send *prompt* and wait until its answer is drawn."""
    send_prompt(page, prompt)
    expect(page.locator("#operator-container").get_by_text(answer, exact=True).last).to_be_visible(
        timeout=SETTLE_MS
    )


def clear(page: Page) -> None:
    """Send ``/clear`` as a message; Escape first closes the slash-command list,
    which would otherwise take the Enter as picking the command."""
    box = page.locator('#operator-container textarea[aria-label="Message the agent"]')
    expect(box).to_be_enabled(timeout=SETTLE_MS)
    box.fill("/clear")
    box.press("Escape")
    box.press("Enter")
    expect(box).to_have_value("", timeout=SETTLE_MS)


def session_key(page: Page) -> str:
    """The session key the page is on: the pointer its chat sends every turn with."""
    key = page.evaluate(
        """async (prefix) => {
            const m = await import(prefix + '/static/js/session-pointer.js');
            return m.getPointer();
        }""",
        page_module(page),
    )
    assert isinstance(key, str) and key, key
    return key


def refused_write_offer(page: Page, prompt: str, label: str):
    """Send *prompt*, whose scripted turn is a refused write; the offer's button."""
    send_prompt(page, prompt)
    offer = page.locator(".op-tool-refusal .op-tool-refusal-offer button").filter(has_text=label)
    expect(offer).to_be_visible(timeout=SETTLE_MS)
    return offer


# ---------------------------------------------------------------------------
# A limit request with the session attached, declined with a reason
# ---------------------------------------------------------------------------


@needs_playwright
def test_a_limit_request_carries_the_session_and_a_decline_needs_a_reason(
    tmp_path, chromium_browser
):
    with deployment(tmp_path, (ALICE, CAROL)) as (record, terminals):
        carol = open_terminal(chromium_browser, terminals[CAROL])
        expect(carol.locator(BADGE)).to_be_hidden()

        alice = open_terminal(chromium_browser, terminals[ALICE])
        offer = refused_write_offer(alice, LIMITS_PROMPT, "Request a limit change")
        key = session_key(alice)
        record.session(
            ALICE, key, [("user", LIMITS_PROMPT), ("assistant", "The write was refused.")]
        )

        offer.click()
        expect(alice.locator(f"{DIALOG} .rq-form-attach")).to_contain_text(ATTACH_LABEL)
        expect(alice.locator(f"{DIALOG} .rq-form-attach-says")).to_have_text(ATTACH_SAYS)
        expect(attach_switch(alice)).to_be_checked()
        send_form(alice, "Raise the SR:QF:SP limit to 12.5")
        expect(state_of(alice)).to_have_text("open")

        expect(carol.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
        assert not_reloaded(carol), "the count must rise without a reload"
        [filed] = record.listed(CAROL)
        assert filed["sender"] == ALICE
        assert filed["origin"] == "limits"
        assert filed["kind"] == st.KIND_MACHINE_DATA
        assert filed["session_attached"] is True
        assert filed["checkable"] == st.CHECK_START

        open_requests(carol)
        select(carol, "Raise the SR:QF:SP limit to 12.5")
        expect(carol.locator(f"{DIALOG} .osprey-detail .rq-section").first).to_be_visible()
        expect(carol.locator(f"{DIALOG} .rq-session-says")).to_have_text(ATTACHED_SAYS)
        expect(session_turns(carol)).to_have_text(
            [LIMITS_PROMPT, "The write was refused."], timeout=SETTLE_MS
        )
        expect(action(carol, "close")).to_have_count(0)

        action(carol, "decline").click()
        expect(say(carol).first).to_have_text(SAY_DECLINE)
        status, body = api(
            carol,
            "POST",
            f"/api/terminal/requests/{filed['id']}/close",
            {"cause": "declined", "text": ""},
        )
        assert status == 409 and body["detail"]["reason"] == "reason_required", body
        assert record.get(CAROL, filed["id"])["state"] == st.STATE_OPEN

        reply_field(carol).fill("The QF supply is rated to 10 A")
        action(carol, "decline").click()
        expect(state_of(carol)).to_have_text("closed", timeout=SETTLE_MS)
        standing = record.get(CAROL, filed["id"])
        assert standing["cause"] == st.CAUSE_DECLINED
        assert standing["closed_by"] == CAROL
        assert standing["close_text"] == "The QF supply is rated to 10 A"

        expect(alice.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
        assert not_reloaded(alice)
        close_requests(alice)
        open_requests(alice)
        select(alice, "Raise the SR:QF:SP limit to 12.5")
        expect(state_of(alice)).to_have_text("closed")
        answer = alice.locator(f"{DIALOG} .rq-thread .rq-msg").last
        expect(answer.locator(".rq-msg-who")).to_contain_text(CAROL)
        expect(answer.locator(".rq-msg-text")).to_have_text("The QF supply is rated to 10 A")
        expect(foot_buttons(alice)).to_have_count(0)


# ---------------------------------------------------------------------------
# A Problem drafted into a tracker issue
# ---------------------------------------------------------------------------

PROBLEM_PROMPT = "The archiver panel shows no stored current for SR:DCCT."
PROBLEM_TITLE = "Archiver panel shows no stored current"
DRAFTED = {
    "title": "Archiver panel: no stored current for SR:DCCT",
    "body": "The archiver panel shows no stored beam current.",
    "labels": ["archiver"],
    "duplicate_of": None,
}


@needs_playwright
def test_a_problem_with_its_session_is_drafted_edited_and_confirmed_into_an_issue(
    tmp_path, chromium_browser
):
    stub = DraftStub(DRAFTED)
    with deployment(tmp_path, (ALICE, CAROL), tracker=True, draft=stub) as (record, terminals):
        alice = open_terminal(chromium_browser, terminals[ALICE])
        chat_turn(alice, PROBLEM_PROMPT)
        record.session(ALICE, session_key(alice), [("user", PROBLEM_PROMPT), ("assistant", "ok")])

        new_request(alice, st.KIND_PROBLEM)
        expect(attach_switch(alice)).to_be_checked()
        send_form(alice, PROBLEM_TITLE)
        [filed] = record.listed(ALICE)
        assert filed["kind"] == st.KIND_PROBLEM and filed["session_attached"] is True
        # The sender is offered no draft: drafting is a receiver's.
        expect(alice.locator(DRAFT)).to_have_count(0)

        carol = open_terminal(chromium_browser, terminals[CAROL])
        open_requests(carol)
        select(carol, PROBLEM_TITLE)
        expect(session_turns(carol)).to_have_text([PROBLEM_PROMPT, "ok"], timeout=SETTLE_MS)

        draft = carol.locator(DRAFT)
        expect(draft).to_be_visible()
        draft.locator("textarea[data-draft-field='note']").fill("Label it for the archiver team")
        draft.locator("button[data-draft='draft']").click()
        title = draft.locator("input[data-draft-field='title']")
        expect(title).to_have_value(DRAFTED["title"], timeout=SETTLE_MS)
        expect(draft.locator("textarea[data-draft-field='body']")).to_have_value(DRAFTED["body"])
        expect(draft.locator("input[data-draft-field='labels']")).to_have_value("archiver")
        [prompt] = stub.prompts
        assert "Label it for the archiver team" in prompt
        assert PROBLEM_PROMPT in prompt, "the draft is fed the attached session"
        assert record.get(CAROL, filed["id"])["issue"] is None, "a draft writes nothing"

        title.fill("Archiver: SR:DCCT current not stored")
        draft.locator("input[data-draft-field='labels']").fill("archiver, data")
        draft.locator("button[data-draft='confirm']").click()

        expect(carol.locator(DRAFT)).to_have_count(0, timeout=SETTLE_MS)
        issue = record.get(CAROL, filed["id"])["issue"]
        assert issue is not None
        assert issue["title"] == "Archiver: SR:DCCT current not stored"
        assert issue["body"] == DRAFTED["body"]
        assert issue["labels"] == ["archiver", "data"]
        assert issue["by"] == CAROL
        assert record.get(CAROL, filed["id"])["state"] == st.STATE_OPEN


@needs_playwright
def test_without_a_tracker_the_receiver_sees_no_draft_control(tmp_path, chromium_browser):
    stub = DraftStub(DRAFTED)
    with deployment(tmp_path, (CAROL,), draft=stub) as (record, terminals):
        filed = record.file(ALICE, kind=st.KIND_PROBLEM, title=PROBLEM_TITLE)
        carol = open_terminal(chromium_browser, terminals[CAROL])
        open_requests(carol)
        select(carol, PROBLEM_TITLE)
        expect(action(carol, "close")).to_be_visible()
        expect(carol.locator(DRAFT)).to_have_count(0)
        expect(carol.locator(f"{DIALOG} [data-draft]")).to_have_count(0)
        expect(carol.locator(f"{DIALOG} .rq-session-none")).to_be_visible()

        status, body = api(carol, "POST", f"/api/terminal/requests/{filed['id']}/draft", {})
        assert status == 409 and body["detail"]["reason"] == "no_tracker", body
        assert stub.prompts == []


# ---------------------------------------------------------------------------
# A filing after /clear attaches the conversation the operator is in
# ---------------------------------------------------------------------------


@needs_playwright
def test_a_filing_after_clear_attaches_the_conversation_after_the_clear(tmp_path, chromium_browser):
    with deployment(tmp_path, (ALICE, CAROL)) as (record, terminals):
        alice = open_terminal(chromium_browser, terminals[ALICE])
        chat_turn(alice, "What is the RF cavity voltage?")
        key = session_key(alice)
        clear(alice)
        chat_turn(alice, "Which BPMs are noisy today?")
        assert session_key(alice) == key, "a /clear keeps the page's key"
        record.session(ALICE, key, [("user", "What is the RF cavity voltage?")])
        record.session(ALICE, CLEARED_TO, [("user", "Which BPMs are noisy today?")])

        new_request(alice, st.KIND_ENVIRONMENT)
        expect(attach_switch(alice)).to_be_checked()
        send_form(alice, "Install the BPM noise tool")

        carol = open_terminal(chromium_browser, terminals[CAROL])
        open_requests(carol)
        select(carol, "Install the BPM noise tool")
        expect(session_turns(carol)).to_have_text(
            ["Which BPMs are noisy today?"], timeout=SETTLE_MS
        )


# ---------------------------------------------------------------------------
# Who sees what
# ---------------------------------------------------------------------------


@needs_playwright
def test_a_page_with_no_conversation_yet_files_with_nothing_attached(tmp_path, chromium_browser):
    """Before the first turn there is no session to attach: the switch says so
    and the request is filed without one."""
    with deployment(tmp_path, (ALICE, CAROL)) as (record, terminals):
        alice = open_terminal(chromium_browser, terminals[ALICE])
        new_request(alice, st.KIND_ACCESS)
        expect(attach_switch(alice)).to_be_disabled()
        expect(alice.locator(f"{DIALOG} .rq-form-attach-says")).to_have_text(ATTACH_NONE)
        send_form(alice, "Read the injector BPMs")
        [filed] = record.listed(CAROL)
        assert filed["session_attached"] is False


@needs_playwright
def test_bob_files_access_and_can_open_nothing_of_alices(tmp_path, chromium_browser):
    with deployment(tmp_path, (BOB, CAROL)) as (record, terminals):
        alices = record.file(ALICE, title="Alice needs the RF tool")
        bob = open_terminal(chromium_browser, terminals[BOB])
        open_requests(bob)
        expect(bob.locator(ROWS)).to_have_count(0)
        bob.locator(f"{DIALOG} button[data-do='new-request']").click()
        bob.locator(f"{DIALOG} .rq-kind[data-kind='access']").click()
        send_form(bob, "Bob needs the orbit tool")
        expect(bob.locator(ROWS)).to_have_count(1, timeout=SETTLE_MS)
        expect(row(bob, "Alice needs the RF tool")).to_have_count(0)

        status, _ = api(bob, "GET", f"/api/terminal/requests/{alices['id']}")
        assert status == 404
        status, _ = api(bob, "GET", f"/api/terminal/requests/{alices['id']}/session")
        assert status == 404
        status, listing = api(bob, "GET", "/api/terminal/requests")
        assert status == 200
        assert [r["sender"] for r in listing["requests"]] == [BOB]
        status, _ = api(
            bob, "POST", f"/api/terminal/requests/{alices['id']}/reply", {"text": "me too"}
        )
        assert status == 404

        [bobs] = [r for r in record.listed(CAROL) if r["sender"] == BOB]
        assert bobs["kind"] == st.KIND_ACCESS
        assert bobs["origin"] == "form"


# ---------------------------------------------------------------------------
# Write access for a login whose tier writes nothing: two real paths, one request
# ---------------------------------------------------------------------------

WRITE_ACCESS_SWITCH = f"{DIALOG} .rq-form-subject"
INTERNAL_WORDS = ("mcp__", "tier_never", "checkable")


def _no_internal_words(page: Page) -> None:
    text = page.locator(DIALOG).inner_text()
    values = page.evaluate(
        """(dialog) => [...document.querySelectorAll(dialog + ' input, ' + dialog + ' textarea')]
            .map((el) => el.value).join(' ')""",
        DIALOG,
    )
    for word in INTERNAL_WORDS:
        assert word not in text and word not in values, word


def _write_access_thread(record: Record, title: str) -> dict[str, Any]:
    [filed] = [r for r in record.listed(CAROL) if r["title"] == title]
    assert filed["kind"] == st.KIND_ACCESS
    assert filed["subject_key"] == st.SUBJECT_WRITE_ACCESS
    assert filed["facts"] == {}
    assert filed["checkable"] == st.CHECK_START
    return filed


@needs_playwright
def test_a_login_that_never_writes_asks_for_write_access_from_the_form(tmp_path, chromium_browser):
    with deployment(tmp_path, (ALICE, CAROL)) as (record, terminals):
        alice = open_terminal(chromium_browser, terminals[ALICE])
        new_request(alice, st.KIND_ACCESS)
        switch = alice.locator(WRITE_ACCESS_SWITCH)
        expect(switch).to_contain_text("Write access for this login", timeout=SETTLE_MS)
        switch.click()
        title = f"Write access for login {ALICE}"
        expect(alice.locator(f"{DIALOG} input.rq-form-title")).to_have_value(title)
        _no_internal_words(alice)
        send_form(alice)
        assert _write_access_thread(record, title)["origin"] == "form"

        carol = open_terminal(chromium_browser, terminals[CAROL])
        open_requests(carol)
        select(carol, title)
        expect(carol.locator(f"{DIALOG} .rq-origin")).to_have_text(ORIGIN_LINES["form"])
        _no_internal_words(carol)


@needs_playwright
def test_a_login_whose_tier_writes_is_not_offered_write_access(tmp_path, chromium_browser):
    with deployment(tmp_path, (ALICE,), writes=(ALICE,)) as (_record, terminals):
        alice = open_terminal(chromium_browser, terminals[ALICE])
        new_request(alice, st.KIND_ACCESS)
        expect(alice.locator(f"{DIALOG} input.rq-form-title")).to_be_visible(timeout=SETTLE_MS)
        expect(alice.locator(WRITE_ACCESS_SWITCH)).to_have_count(0)


@needs_playwright
def test_a_write_refused_for_the_tier_offers_the_same_write_access_request(
    tmp_path, chromium_browser
):
    with deployment(tmp_path, (ALICE, CAROL)) as (record, terminals):
        alice = open_terminal(chromium_browser, terminals[ALICE])
        refused_write_offer(alice, TIER_PROMPT, "Request access").click()
        title = f"Write access for login {ALICE}"
        expect(alice.locator(f"{DIALOG} input.rq-form-title")).to_have_value(
            title, timeout=SETTLE_MS
        )
        expect(alice.locator(f"{WRITE_ACCESS_SWITCH} input")).to_be_checked()
        _no_internal_words(alice)
        send_form(alice)
        assert _write_access_thread(record, title)["origin"] == "chip"


@needs_playwright
def test_a_notice_offers_no_answers_counts_until_opened_and_stops_once_withdrawn(
    tmp_path, chromium_browser
):
    with deployment(tmp_path, (ALICE, BOB, CAROL)) as (record, terminals):
        carol = open_terminal(chromium_browser, terminals[CAROL])
        alice = open_terminal(chromium_browser, terminals[ALICE])
        bob = open_terminal(chromium_browser, terminals[BOB])

        open_requests(carol)
        carol.locator(f"{DIALOG} button[data-do='new-notice']").click()
        expect(carol.locator(f"{DIALOG} .rq-form-attach")).to_have_count(0)
        send_form(carol, "Beam studies until 18:00")
        expect(say(carol).first).to_have_text(SAY_NOTICE_RECEIVER)
        expect(foot_buttons(carol)).to_have_count(1)
        expect(action(carol, "withdraw")).to_be_visible()
        expect(reply_field(carol)).to_have_count(0)
        expect(carol.locator(DRAFT)).to_have_count(0)

        for page in (alice, bob):
            expect(page.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
            assert not_reloaded(page)

        open_requests(alice)
        select(alice, "Beam studies until 18:00")
        expect(say(alice).first).to_have_text(SAY_NOTICE)
        expect(foot_buttons(alice)).to_have_count(0)
        expect(reply_field(alice)).to_have_count(0)
        [notice] = record.listed(ALICE)
        for path, body in (("reply", {"text": "noted"}), ("withdraw", None)):
            status, _ = api(alice, "POST", f"/api/terminal/requests/{notice['id']}/{path}", body)
            assert status == 409, path
        close_requests(alice)
        expect(alice.locator(BADGE)).to_be_hidden(timeout=SETTLE_MS)
        expect(bob.locator(BADGE)).to_have_text("1")

        action(carol, "withdraw").click()
        expect(state_of(carol)).to_have_text("closed", timeout=SETTLE_MS)
        expect(bob.locator(BADGE)).to_be_hidden(timeout=SETTLE_MS)
        assert not_reloaded(bob)
        [notice] = record.listed(BOB)
        assert notice["state"] == st.STATE_CLOSED
        assert notice["cause"] == st.CAUSE_WITHDRAWN


# ---------------------------------------------------------------------------
# One case per filing origin
# ---------------------------------------------------------------------------

TURN_ENTRY_ID = "reportedturn1"


def _turn_entry() -> c.Entry:
    """An answer of alice's agent, in the record before the report names it."""
    return c.Entry(
        key=c.spool_key(ALICE, TURN_ENTRY_ID),
        kind=c.KIND_ANSWER,
        ts=datetime.now(UTC).replace(microsecond=0),
        identity=ALICE,
        body={"text": "SR:QF:SP is at 9.8 A."},
    )


def _file_from_chip(page: Page, _record: Record, _title: str) -> None:
    """Write access for this login: the server titles it by the login."""
    refused_write_offer(page, TIER_PROMPT, "Request access").click()
    send_form(page)


def _file_from_limits(page: Page, _record: Record, title: str) -> None:
    refused_write_offer(page, LIMITS_PROMPT, "Request a limit change").click()
    send_form(page, title)


def _file_from_interface(page: Page, _record: Record, title: str) -> None:
    """The safety switch's admin offer, drawn by its own module and clicked."""
    page.evaluate(
        """async (prefix) => {
            const m = await import(prefix + '/static/js/safety-switches.js');
            const sw = { name: 'write_guard', label: 'Write guard', on: true };
            const offer = m.adminRequestOffer(m.switchPrefill(sw));
            offer.id = 'requests-test-offer';
            document.body.append(offer);
        }""",
        page_module(page),
    )
    page.locator("#requests-test-offer button").click()
    send_form(page, title)


def _file_from_turn(page: Page, _record: Record, title: str) -> None:
    """The answer report's form, as the message menu opens it."""
    key = c.spool_key(ALICE, TURN_ENTRY_ID)
    page.evaluate(
        """async ([prefix, key]) => {
            const menus = await import(prefix + '/static/js/chat-menus.js');
            const form = await import(prefix + '/static/js/requests-form.js');
            form.openRequestForm(menus.reportPrefill(key));
        }""",
        [page_module(page), key],
    )
    send_form(page, title)


def _file_from_form(page: Page, _record: Record, title: str) -> None:
    new_request(page, st.KIND_ENVIRONMENT)
    send_form(page, title)


def _file_from_canopy(_page: Page, record: Record, title: str) -> None:
    """The CANOPY share's hook step files through the hooks' own emitter."""
    import osprey.templates.claude_code.claude.hooks.osprey_canopy_request as canopy

    hook_input = {"tool_use_id": "toolu_push_1", "session_id": "conv-1"}
    panel = title.removeprefix(canopy.TITLE_PREFIX)
    with patch.dict(os.environ, {c.SPOOL_DIR_ENV: str(record.spool(ALICE))}):
        entry_id = canopy.emit_request_filed(
            hook_input,
            canopy.PUBLISH_KIND,
            canopy.TITLE_PREFIX + panel,
            "RF overview, used every shift",
            origin=canopy.CANOPY_ORIGIN,
            facts={canopy.PANEL_FACT: panel},
            subject_key="rf-overview-subject",
        )
    assert entry_id


def _file_from_agent(_page: Page, record: Record, title: str) -> None:
    """The agent's filing tool's send sequence, under alice's login."""
    from osprey.mcp_server.workspace.tools import request_file

    with (
        patch.object(request_file, "record_client", lambda: record.client(ALICE)),
        patch.object(request_file, "spool_dir", lambda: record.spool(ALICE)),
    ):
        request_file._file(st.KIND_MACHINE_DATA, title, "the agent asked", {}, None)


def _file_from_scenario(_page: Page, record: Record, title: str) -> None:
    """A first-start seed, as the scenario seeder writes one."""
    from osprey.requests.seeding import ORIGIN_SCENARIO, seeded_entry_id

    filing.file(
        st.KIND_ENVIRONMENT,
        title,
        "seeded with the demo",
        origin=ORIGIN_SCENARIO,
        facts={},
        target=filing.Target(
            spool_dir=record.spool(ALICE),
            ts=datetime.now(UTC),
            entry_id=seeded_entry_id("requests-browser", 0, "filed"),
            seeded=True,
        ),
    )


FILERS = {
    "chip": _file_from_chip,
    "limits": _file_from_limits,
    "interface": _file_from_interface,
    "turn": _file_from_turn,
    "form": _file_from_form,
    "canopy": _file_from_canopy,
    "agent": _file_from_agent,
    "scenario": _file_from_scenario,
}


#: Origins the dialog reads but no writer files: Feedback hands a Problem to
#: the Requests form, so a ``feedback`` origin is only ever seeded.
READ_ONLY_ORIGINS = frozenset({"feedback"})


def test_every_filing_origin_has_a_case():
    assert set(FILERS) == set(ORIGIN_LINES) - READ_ONLY_ORIGINS


@needs_playwright
@pytest.mark.parametrize("origin", sorted(FILERS))
def test_each_filing_origin_reaches_the_receiver_with_its_origin_line(
    tmp_path, chromium_browser, origin
):
    title = f"Panel: from {origin}" if origin == "canopy" else f"Filed from {origin}"
    # The chip's offer asks write access for this login, which the server
    # titles by the login whatever title the form sends.
    shown = f"Write access for login {ALICE}" if origin == "chip" else title
    with deployment(tmp_path, (ALICE, CAROL), seed=[_turn_entry()]) as (record, terminals):
        alice = open_terminal(chromium_browser, terminals[ALICE])
        FILERS[origin](alice, record, title)

        carol = open_terminal(chromium_browser, terminals[CAROL])
        expect(carol.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
        open_requests(carol)
        select(carol, shown)
        expect(carol.locator(f"{DIALOG} .rq-origin")).to_have_text(ORIGIN_LINES[origin])
        [filed] = [r for r in record.listed(CAROL) if r["title"] == shown]
        assert filed["sender"] == ALICE
        assert filed["origin"] == origin
