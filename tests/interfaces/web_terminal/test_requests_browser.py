"""Browser test: Requests between two and three signed-in logins over one real record.

Every login runs its own in-process web terminal, reached under ``/u/<login>/``
behind the nginx stand-in the other non-container browser suites use, so the
page names its login from its prefix exactly as a deployment's does. The apps
share one real agent-record service (the embedded backend, served over HTTP)
whose spool root is where each terminal writes: what one login sends, another
login's terminal reads back folded, with the record's own standing and access
rules. Each login gets its own browser context.

Pinned flows:

  * alice's refused write (a scripted chat turn) offers a request; she sends it
    from the form the offer opens, and carol's Requests count rises without a
    reload, within the 10 s the count promises;
  * a decline without a reason is refused, in the dialog and by the route; with
    a reason it reaches alice, whose count shows the answer;
  * accept, then Mark live; alice reads it live;
  * a second receiver's late answer is told the request was already answered;
  * bob files Access from the form and can open nothing of alice's;
  * a Notice counts until it is opened and stops counting once withdrawn;
  * one case per filing origin -- the refusal chips, the interface switch, the
    answer report, the form, Feedback, the CANOPY share, the agent's filing and
    the scenario seed -- each filed through its own writer and read by carol
    with its origin line.

The dialog's 200-request wall-clock bound lives in ``test_requests_wallclock.py``
and runs serially, outside the parallel browser lane.

Skips cleanly when the chromium headless binary is not installed.
"""

from __future__ import annotations

import base64
import copy
import json
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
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

ALICE, BOB, CAROL, DAVE = "alice", "bob", "carol", "dave"
LOGINS = (ALICE, BOB, CAROL, DAVE)
#: carol and dave receive requests; alice and bob are persons.
RECEIVERS = frozenset({CAROL, DAVE})

#: A change in one terminal shows in another within this (PLAN bound: 10 s).
#: A bound is a time, so it is held in ``test_requests_wallclock.py``, which
#: runs alone; this file runs in the parallel browser lane, where a loaded host
#: can stretch one count poll past it, so a count here waits up to SETTLE_MS.
COUNT_BOUND_MS = 10_000
#: The ceiling of every other wait: a page settling, a write landing, a count
#: reaching another terminal.
SETTLE_MS = 20_000

WRITE = "mcp__controls__channel_write"
TIER_PROMPT = "Write 12.5 to SR:QF:SP."
LIMITS_PROMPT = "Set SR:QF:SP to 12.5 now."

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

SAY_DECLINE_NEEDS_REASON = "A decline needs a reason. Write it in the reply field."

DIALOG = ".osprey-list-detail"
ROWS = f"{DIALOG} [role='option']"
ROW_BUTTON = "#panel-requests-btn"
BADGE = "#panel-requests-badge"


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


def deployment_config(project_root: Path) -> dict[str, Any]:
    """Terminals alice, bob, carol and dave; carol and dave receive requests."""
    config = copy.deepcopy(_identities_config(workers=1))
    config["modules"]["web_terminals"]["users"] = list(LOGINS)
    config["deployment"]["request_standing"] = {
        login: {"person": True, "request_receiver": login in RECEIVERS} for login in LOGINS
    }
    config["project_root"] = str(project_root)
    return config


@dataclass(frozen=True)
class Record:
    """The served record service and the spool root every terminal writes under."""

    url: str
    spool_root: Path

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


@contextmanager
def record_service(tmp_path: Path, seed: list[c.Entry] | None = None) -> Iterator[Record]:
    """The agent-record service on the embedded backend, served over HTTP."""
    root = tmp_path / "record-service"
    root.mkdir()
    (root / "archive").mkdir(mode=0o700)
    config = deployment_config(tmp_path / "deploy")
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
    with EmbeddedBackend(root / "record.duckdb") as backend:
        if seed:
            backend.append(seed)
        app = service.create_app(config=config, backend=backend, env=env)
        with run_app_server(app) as url:
            yield Record(url=url, spool_root=root / "spool")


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
        channel_address="SR:QF:SP",
        value=12.5,
        violation_type="MAX_EXCEEDED",
        violation_reason="Value 12.5 above maximum 10.0",
        min_value=0.0,
        max_value=10.0,
    )
    reason = limits_hook._deny_reason(
        [f"  SR:QF:SP=12.5: {exc}"], [limits_hook._refused_write("SR:QF:SP", 12.5, exc)]
    )
    return f"PreToolUse:{WRITE} hook error: [python3 .claude/hooks/osprey_limits.py]: " + reason


def _chat_patches(home: Path) -> list[Any]:
    """The SDK seam of ``live_chat_server``, with a client that can refuse a write.

    The shared fake has no tool-result step, so the scripted refusal is this
    suite's own subclass: for the two refusal prompts it yields the write, its
    refused result and a closing line; any other prompt replays as the shared
    fake does.
    """
    from claude_agent_sdk import TextBlock, ToolResultBlock, ToolUseBlock

    from tests.interfaces.web_terminal import _chat_server as chat
    from tests.interfaces.web_terminal._fakes import (
        assistant_message,
        result_message,
        user_message,
    )

    denies = {TIER_PROMPT: _tier_deny(), LIMITS_PROMPT: _limits_deny()}

    class RefusingClient(chat._FakeSDKClient):
        async def receive_response(self):
            prompt = await self._pending.get()
            deny = denies.get(prompt)
            if deny is None:
                yield assistant_message([TextBlock("ok")])
            else:
                use = ToolUseBlock("tu_write", WRITE, {"channel": "SR:QF:SP", "value": 12.5})
                yield assistant_message([use])
                yield user_message([ToolResultBlock("tu_write", deny, is_error=True)])
                yield assistant_message([TextBlock("The write was refused.")])
            yield result_message()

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
        patch(chat._CLIENT, RefusingClient),
        patch(
            f"{seam}.build_system_prompt", return_value={"type": "preset", "preset": "claude_code"}
        ),
        patch(f"{seam}.get_facility_timezone", return_value=None),
    ]


@contextmanager
def terminal(tmp_path: Path, record: Record, login: str) -> Iterator[str]:
    """*login*'s web terminal, served under ``/u/<login>``; yields its base URL.

    The app self-addresses under the prefix (``compute_url_prefix`` answers it
    while the factory runs), so the page's ``loginFromPrefix`` names *login*.
    After start-up the app is given *login*'s record client and spool, as a host
    that runs several logins in one process does (``_request_seams``).
    """
    from osprey.interfaces.web_terminal.routes.requests import count_keeper
    from tests.interfaces.web_terminal._chat_server import _write_turn_hook_settings

    home = tmp_path / f"terminal-{login}"
    project = home / "project"
    project.mkdir(parents=True)
    (home / "_agent_data").mkdir()
    _write_turn_hook_settings(project)
    config = project / "config.yml"
    config.write_text(
        yaml.safe_dump({"project_name": f"requests-{login}", "requests": {"enabled": True}})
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
            count_keeper(app).poke()
            yield f"{server_url}{prefix}"


@contextmanager
def deployment(tmp_path: Path, logins: tuple[str, ...], seed: list[c.Entry] | None = None):
    """One record and a terminal for each of *logins*: ``(record, {login: url})``."""
    with ExitStack() as stack:
        record = stack.enter_context(record_service(tmp_path, seed))
        urls = {login: stack.enter_context(terminal(tmp_path, record, login)) for login in logins}
        yield record, urls


# ---------------------------------------------------------------------------
# Page helpers
# ---------------------------------------------------------------------------


def open_terminal(browser: Browser, base_url: str) -> Page:
    """A page of its own browser context, with the Requests row on screen."""
    page = browser.new_context().new_page()
    page.goto(base_url, wait_until="domcontentloaded")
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
    return page.locator(f"{DIALOG} .osprey-detail-foot .rq-say")


def action(page: Page, name: str):
    return page.locator(f"{DIALOG} .osprey-detail-foot button[data-action='{name}']")


def reply_field(page: Page):
    return page.locator(f"{DIALOG} .osprey-detail-foot input.rq-reply")


def send_form(page: Page, title: str | None = None) -> None:
    """Fill the open filing form's title when given, send it, wait for the detail."""
    title_box = page.locator(f"{DIALOG} input.rq-form-title")
    expect(title_box).to_be_visible(timeout=SETTLE_MS)
    if title is not None:
        title_box.fill(title)
    sent_title = title_box.input_value()
    action(page, "send").click()
    expect(page.locator(f"{DIALOG} .rq-detail-title")).to_have_text(sent_title, timeout=SETTLE_MS)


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


def send_prompt(page: Page, text: str) -> None:
    box = page.locator('#operator-container textarea[aria-label="Message the agent"]')
    expect(box).to_be_enabled(timeout=SETTLE_MS)
    box.fill(text)
    box.press("Enter")
    expect(box).to_have_value("", timeout=SETTLE_MS)


def refused_write_offer(page: Page, prompt: str, label: str):
    """Send *prompt*, whose scripted turn is a refused write; the offer's button."""
    send_prompt(page, prompt)
    offer = page.locator(".op-tool-refusal .op-tool-refusal-offer button").filter(has_text=label)
    expect(offer).to_be_visible(timeout=SETTLE_MS)
    return offer


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------


@needs_playwright
def test_a_refused_write_offers_a_request_and_the_receiver_count_rises_without_a_reload(
    tmp_path, chromium_browser
):
    with deployment(tmp_path, (ALICE, CAROL)) as (record, urls):
        carol = open_terminal(chromium_browser, urls[CAROL])
        expect(carol.locator(BADGE)).to_be_hidden()

        alice = open_terminal(chromium_browser, urls[ALICE])
        offer = refused_write_offer(alice, TIER_PROMPT, "Request access")
        offer.click()
        expect(alice.locator(f"{DIALOG} .rq-kind[data-kind='access']")).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(alice.locator(f"{DIALOG} input.rq-form-title")).to_have_value(f"Access to {WRITE}")
        send_form(alice)
        expect(state_of(alice)).to_have_text("waiting")

        expect(carol.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
        assert not_reloaded(carol), "the count must rise without a reload"
        [filed] = record.listed(CAROL)
        assert filed["sender"] == ALICE
        assert filed["origin"] == "chip"
        assert filed["facts"]["tool"] == WRITE


@needs_playwright
def test_a_decline_needs_a_reason_and_the_reason_reaches_the_sender(tmp_path, chromium_browser):
    with deployment(tmp_path, (ALICE, CAROL)) as (record, urls):
        filed = record.file(ALICE, title="Write the RF setpoint")
        carol = open_terminal(chromium_browser, urls[CAROL])
        alice = open_terminal(chromium_browser, urls[ALICE])
        expect(alice.locator(BADGE)).to_be_hidden()

        open_requests(carol)
        select(carol, "Write the RF setpoint")
        action(carol, "decline").click()
        expect(say(carol)).to_have_text(SAY_DECLINE_NEEDS_REASON)
        status, body = api(
            carol,
            "POST",
            f"/api/terminal/requests/{filed['id']}/decision",
            {"outcome": "declined", "reason": ""},
        )
        assert status == 409 and body["detail"]["reason"] == "reason_required", body
        assert record.get(CAROL, filed["id"])["state"] == st.STATE_WAITING

        reply_field(carol).fill("RF writes stay with the RF group")
        action(carol, "decline").click()
        expect(state_of(carol)).to_have_text("declined", timeout=SETTLE_MS)

        expect(alice.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
        assert not_reloaded(alice)
        open_requests(alice)
        select(alice, "Write the RF setpoint")
        expect(state_of(alice)).to_have_text("declined")
        expect(alice.locator(f"{DIALOG} .rq-thread .rq-ev").last).to_contain_text("carol declined")
        answer = alice.locator(f"{DIALOG} .rq-thread .rq-msg").last
        expect(answer.locator(".rq-msg-who")).to_contain_text("carol")
        expect(answer.locator(".rq-msg-text")).to_have_text("RF writes stay with the RF group")


@needs_playwright
def test_accept_then_mark_live_reaches_the_sender(tmp_path, chromium_browser):
    with deployment(tmp_path, (ALICE, CAROL)) as (record, urls):
        filed = record.file(ALICE, title="Read the BPM history")
        carol = open_terminal(chromium_browser, urls[CAROL])
        open_requests(carol)
        select(carol, "Read the BPM history")
        action(carol, "accept").click()
        expect(state_of(carol)).to_have_text("accepted", timeout=SETTLE_MS)
        action(carol, "live").click()
        expect(state_of(carol)).to_have_text("live", timeout=SETTLE_MS)
        assert record.get(ALICE, filed["id"])["state"] == st.STATE_LIVE

        alice = open_terminal(chromium_browser, urls[ALICE])
        open_requests(alice)
        select(alice, "Read the BPM history")
        expect(state_of(alice)).to_have_text("live")


@needs_playwright
def test_a_second_receivers_late_answer_is_told_it_was_already_answered(tmp_path, chromium_browser):
    with deployment(tmp_path, (CAROL, DAVE)) as (record, urls):
        filed = record.file(ALICE, title="Open the injector panel")
        carol = open_terminal(chromium_browser, urls[CAROL])
        dave = open_terminal(chromium_browser, urls[DAVE])
        for page in (carol, dave):
            open_requests(page)
            select(page, "Open the injector panel")
            expect(action(page, "accept")).to_be_visible()

        action(carol, "accept").click()
        expect(state_of(carol)).to_have_text("accepted", timeout=SETTLE_MS)

        reply_field(dave).fill("Not on this shift")
        action(dave, "decline").click()
        expect(say(dave)).to_have_text(
            "Already answered: carol accepted it first.", timeout=SETTLE_MS
        )
        expect(state_of(dave)).to_have_text("accepted")
        standing = record.get(DAVE, filed["id"])
        assert standing["state"] == st.STATE_ACCEPTED
        assert standing["decided_by"] == CAROL


@needs_playwright
def test_bob_files_access_and_can_open_nothing_of_alices(tmp_path, chromium_browser):
    with deployment(tmp_path, (BOB, CAROL)) as (record, urls):
        alices = record.file(ALICE, title="Alice needs the RF tool")
        bob = open_terminal(chromium_browser, urls[BOB])
        open_requests(bob)
        expect(bob.locator(ROWS)).to_have_count(0)
        bob.locator(f"{DIALOG} button[data-do='new-request']").click()
        bob.locator(f"{DIALOG} .rq-kind[data-kind='access']").click()
        send_form(bob, "Bob needs the orbit tool")
        expect(bob.locator(ROWS)).to_have_count(1, timeout=SETTLE_MS)
        expect(row(bob, "Alice needs the RF tool")).to_have_count(0)

        status, _ = api(bob, "GET", f"/api/terminal/requests/{alices['id']}")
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


@needs_playwright
def test_a_notice_counts_until_opened_and_stops_counting_once_withdrawn(tmp_path, chromium_browser):
    with deployment(tmp_path, (ALICE, BOB, CAROL)) as (record, urls):
        carol = open_terminal(chromium_browser, urls[CAROL])
        alice = open_terminal(chromium_browser, urls[ALICE])
        bob = open_terminal(chromium_browser, urls[BOB])

        open_requests(carol)
        carol.locator(f"{DIALOG} button[data-do='new-notice']").click()
        send_form(carol, "Beam studies until 18:00")

        for page in (alice, bob):
            expect(page.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
            assert not_reloaded(page)

        open_requests(alice)
        select(alice, "Beam studies until 18:00")
        close_requests(alice)
        expect(alice.locator(BADGE)).to_be_hidden(timeout=SETTLE_MS)
        expect(bob.locator(BADGE)).to_have_text("1")

        action(carol, "withdraw").click()
        expect(state_of(carol)).to_have_text("withdrawn", timeout=SETTLE_MS)
        expect(bob.locator(BADGE)).to_be_hidden(timeout=SETTLE_MS)
        assert not_reloaded(bob)
        [notice] = record.listed(BOB)
        assert notice["state"] == st.STATE_WITHDRAWN


# ---------------------------------------------------------------------------
# A prepared limit change (D35)
# ---------------------------------------------------------------------------

PREPARED_TITLE = "Raise the SR:HCM1:SP limit"
PREPARED_URL = "https://github.com/acme/machine/pull/1"


def _prepared_seed() -> list[c.Entry]:
    """alice's waiting Machine data request and the record service's prepared change."""
    filed_at = datetime.now(UTC).replace(microsecond=0)
    request_id = c.spool_key(ALICE, "limitreq1")
    filed = c.Entry(
        key=request_id,
        kind=c.KIND_REQUEST,
        ts=filed_at,
        identity=ALICE,
        body={
            c.REQUEST_EVENT_FIELD: c.REQUEST_FILED,
            "kind": st.KIND_MACHINE_DATA,
            "title": PREPARED_TITLE,
            "text": "for the orbit correction study",
            "origin": "limits",
            "facts": {"channel": "SR:HCM1:SP", "attempted_value": 14.0},
            c.REQUEST_SUBJECT_KEY_FIELD: "SR:HCM1:SP",
            c.STANDING_FIELD: st.STANDING_PERSON,
        },
    )
    change = c.Entry(
        key=c.record_service_key("change-limitreq1"),
        kind=c.KIND_REQUEST,
        ts=filed_at,
        identity=c.RECORD_SERVICE_IDENTITY,
        body={
            c.REQUEST_EVENT_FIELD: c.REQUEST_CHANGE,
            c.REQUEST_ID_FIELD: request_id,
            "prepared": PREPARED_URL,
            "field": "max_value",
            "old": 12.0,
            "new": 14.0,
        },
    )
    return [filed, change]


@needs_playwright
def test_a_prepared_change_offers_open_and_decline_not_accept(tmp_path, chromium_browser):
    with deployment(tmp_path, (ALICE, CAROL), seed=_prepared_seed()) as (record, urls):
        alice = open_terminal(chromium_browser, urls[ALICE])
        open_requests(alice)
        select(alice, PREPARED_TITLE)
        mine = alice.locator(f"{DIALOG} .osprey-detail .rq-change")
        expect(mine).to_contain_text("A change is prepared for the admins to review.")
        expect(mine.locator("a[data-action='open']")).to_have_attribute("href", PREPARED_URL)
        expect(action(alice, "withdraw")).to_be_visible()

        carol = open_terminal(chromium_browser, urls[CAROL])
        open_requests(carol)
        expect(row(carol, PREPARED_TITLE)).to_contain_text("change prepared", timeout=SETTLE_MS)
        select(carol, PREPARED_TITLE)

        block = carol.locator(f"{DIALOG} .osprey-detail .rq-change")
        expect(block).to_contain_text("max_value of SR:HCM1:SP: 12 → 14")
        expect(block).to_contain_text(
            "Merge it, then run osprey build and osprey up -d on the host. The start marks this request live."
        )
        open_link = carol.locator(f"{DIALOG} .osprey-detail-foot a[data-action='open']")
        expect(open_link).to_have_attribute("href", PREPARED_URL)
        expect(open_link).to_have_attribute("rel", "noopener noreferrer")
        expect(open_link).to_have_attribute("target", "_blank")
        expect(action(carol, "accept")).to_have_count(0)
        expect(action(carol, "live")).to_have_count(0)

        [request] = record.listed(CAROL)
        status, body = api(
            carol,
            "POST",
            f"/api/terminal/requests/{request['id']}/decision",
            {"outcome": "accepted", "reason": ""},
        )
        assert status == 409 and body["detail"]["reason"] == "change_prepared", body

        reply_field(carol).fill("Raise it in the next limits review")
        action(carol, "decline").click()
        expect(state_of(carol)).to_have_text("declined", timeout=SETTLE_MS)
        standing = record.get(CAROL, request["id"])
        assert standing["state"] == st.STATE_DECLINED
        assert standing["reason"] == "Raise it in the next limits review"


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


def _file_from_chip(page: Page, _record: Record, title: str) -> None:
    refused_write_offer(page, TIER_PROMPT, "Request access").click()
    send_form(page, title)


def _file_from_limits(page: Page, _record: Record, title: str) -> None:
    refused_write_offer(page, LIMITS_PROMPT, "Request a limit change").click()
    send_form(page, title)


def _file_from_interface(page: Page, _record: Record, title: str) -> None:
    """The safety switch's admin offer, drawn by its own module and clicked."""
    page.evaluate(
        """async () => {
            const m = await import('/static/js/safety-switches.js');
            const sw = { name: 'write_guard', label: 'Write guard', on: true };
            const offer = m.adminRequestOffer(m.switchPrefill(sw));
            offer.id = 'requests-test-offer';
            document.body.append(offer);
        }"""
    )
    page.locator("#requests-test-offer button").click()
    send_form(page, title)


def _file_from_turn(page: Page, _record: Record, title: str) -> None:
    """The answer report's form, as the message menu opens it."""
    key = c.spool_key(ALICE, TURN_ENTRY_ID)
    page.evaluate(
        """async (key) => {
            const menus = await import('/static/js/chat-menus.js');
            const form = await import('/static/js/requests-form.js');
            form.openRequestForm(menus.reportPrefill(key));
        }""",
        key,
    )
    send_form(page, title)


def _file_from_form(page: Page, _record: Record, title: str) -> None:
    open_requests(page)
    page.locator(f"{DIALOG} button[data-do='new-request']").click()
    page.locator(f"{DIALOG} .rq-kind[data-kind='environment']").click()
    send_form(page, title)


def _file_from_feedback(page: Page, _record: Record, title: str) -> None:
    status, body = api(
        page, "POST", "/api/feedback", {"text": title, "channel": "local", "include_context": False}
    )
    assert status == 200, body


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
    "feedback": _file_from_feedback,
    "canopy": _file_from_canopy,
    "agent": _file_from_agent,
    "scenario": _file_from_scenario,
}


def test_every_filing_origin_has_a_case():
    assert set(FILERS) == set(ORIGIN_LINES)


@needs_playwright
@pytest.mark.parametrize("origin", sorted(FILERS))
def test_each_filing_origin_reaches_the_receiver_with_its_origin_line(
    tmp_path, chromium_browser, origin
):
    title = f"Panel: from {origin}" if origin == "canopy" else f"Filed from {origin}"
    with deployment(tmp_path, (ALICE, CAROL), seed=[_turn_entry()]) as (record, urls):
        alice = open_terminal(chromium_browser, urls[ALICE])
        FILERS[origin](alice, record, title)

        carol = open_terminal(chromium_browser, urls[CAROL])
        expect(carol.locator(BADGE)).to_have_text("1", timeout=SETTLE_MS)
        open_requests(carol)
        select(carol, title)
        expect(carol.locator(f"{DIALOG} .rq-origin")).to_have_text(ORIGIN_LINES[origin])
        [filed] = [r for r in record.listed(CAROL) if r["title"] == title]
        assert filed["sender"] == ALICE
        assert filed["origin"] == origin
