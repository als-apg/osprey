"""Reading and answering the deployment's requests from the host.

``osprey requests`` is the host's door to what people send from their web
terminals. A request is a thread, open or closed; a closed one says how it
closed. ``list`` and ``show`` read; ``reply`` adds to a thread; ``decline``
(with a reason) closes a thread a start or the CANOPY host review checks, and
``close`` (with a note) one nothing checks; ``notice`` posts a Notice to
everyone and ``withdraw`` takes one down. A Notice takes no other answer.

**Reads (D6).** Every verb reads with the operator login, whose scope is the
whole record, so the record answers every request, and waits on a drain first
so a line still pending in a spool is in the answer. With no stack and no host
session up, the read holds a lease on the host-local agent record for as long
as the verb runs, the way ``osprey feedback`` does.

**Writes (D2, D7).** An answer is one ``request`` entry written through
:mod:`osprey.requests.filing` into the host identity's own spool, marked
``via: "host"``. The record stamps that spool's lines with the host standing,
and the fold gives the host a receiver's rights for every event. The rule each
answer needs is checked against the request as just read; a broken rule
stops the verb non-zero and names the reason, and nothing is written. A write
counts only once it reads back from the record.

**Limits (D35, D36).** ``prepare`` moves the bound of the deployment's limits
source file that excludes a Machine data request's asked value
(:func:`~osprey.requests.limit_change.prepare_limit_change`) and prints the
commands that commit it; it runs no git. ``answered`` closes ``lifted`` each
open request the build now lifts, and marks ``stale`` an Access request whose
check can no longer fire (:func:`~osprey.requests.answered.start_findings`):
Machine data by the built limits (``data/channel_limits.json`` of the render,
the limits the stack runs with), Access by the built roster tiers.
:func:`answer_after_start` runs the same step after ``osprey up`` and
``osprey restart`` without ever failing the start.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import click
from rich.text import Text

from osprey.cli.output import fail, machine_mode, note, report, table, warn
from osprey.cli.record_access import Deployment as _Deployment
from osprey.cli.record_access import find_build
from osprey.cli.repo_resolver import repo_option
from osprey.cli.styles import Styles, data_table
from osprey.requests.config import requests_enabled
from osprey.requests.filing import VIA_HOST
from osprey.requests.state import (
    CAUSE_CLOSED,
    CAUSE_DECLINED,
    CAUSE_EXPIRED,
    CAUSE_LIBRARY_ADDED,
    CAUSE_LIBRARY_REJECTED,
    CAUSE_LIFTED,
    CAUSE_WITHDRAWN,
    CHANGE_CLOSED,
    CHANGE_ERROR,
    CHANGE_PREPARED,
    CHANGE_SKIPPED,
    CHECK_CANOPY,
    CHECK_START,
    KIND_NOTICE,
    KINDS,
    NOTICE_LIFETIME,
    STATE_CLOSED,
    STATE_OPEN,
    STATES,
)
from osprey_connectors.config import load_project_config
from osprey_facility.errors import FacilityError

__all__ = ["NOTICE_ORIGIN", "answer_after_start", "requests"]

#: The ``origin`` of a Notice posted from the host.
NOTICE_ORIGIN = "host"

#: Stands in for a table cell the request does not fill in.
_UNKNOWN = "-"
#: How much of a title the listing shows before cutting it.
_TITLE_WIDTH = 60


# ---------------------------------------------------------------------------
# The deployment, the record and the host spool
# ---------------------------------------------------------------------------


@contextmanager
def _requests_session(repo: Path | None, *, announce: bool = True) -> Iterator[_Deployment]:
    """Resolve the deployment repo, then run one requests verb against it.

    :param repo: Value of ``--repo``, or ``None`` to walk up from the working
        directory.
    :param announce: Print the banner naming the repo; off under ``--json``.
    :yields: The repo root and the loaded rendered config.
    :raises click.Abort: If the repo has no build, or the verb failed.
    """
    action = click.get_current_context().info_name or "requests"
    build = find_build(
        repo, "Requests are read from the agent record the rendered config describes."
    )
    if build is None:
        raise click.Abort()
    repo_root, config_path = build
    if announce:
        report(f"Requests: {action} in {repo_root}")
    config = load_project_config(str(config_path))
    if not requests_enabled(config):
        fail(
            "Requests are off in this deployment",
            "requests.enabled is false in the rendered config.",
            "set requests.enabled to true in profile.yml and run `osprey build`",
        )
        raise click.Abort()
    try:
        yield _Deployment(root=repo_root, config=config)
    except (click.Abort, click.ClickException, FacilityError):
        raise
    except KeyboardInterrupt:
        warn("Operation cancelled by user")
        raise click.Abort() from None
    except Exception as exc:
        cause = str(exc)
        if os.environ.get("DEBUG"):
            import traceback

            cause = f"{cause}\n{traceback.format_exc()}"
        fail(f"{action} failed", cause)
        raise click.Abort() from None


@contextmanager
def _record_client(deployment: _Deployment) -> Iterator[Any]:
    """An operator record client, holding a host-local record while it reads.

    The same client ``osprey feedback`` reads with: the operator login sees
    every request.
    """
    from osprey.cli.feedback_cmd import _record_client as operator_client

    with operator_client(deployment) as client:
        yield client


def _host_spool(deployment: _Deployment) -> Path:
    """The host identity's spool directory, created when it is not there yet.

    :raises click.Abort: When the build recorded no host identity.
    """
    from osprey.agent_record.identities import host_identity
    from osprey.deployment.compose_generator import spool_identity_dir

    identity = host_identity(deployment.config)
    if identity is None:
        fail(
            "No host identity in the build",
            "deployment.host_identity is not set in build/config.yml.",
            "run `osprey build` first",
        )
        raise click.Abort()
    directory: Path = spool_identity_dir(deployment.root, identity)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _listing(client: Any) -> Any:
    """Every request, after draining every spool."""
    from osprey.agent_record.contract import Drain
    from osprey.requests.submit import RecordUnavailable, read_listing

    try:
        return read_listing(client, wait=Drain())
    except RecordUnavailable as exc:
        fail("The agent record did not answer", str(exc))
        raise click.Abort() from None


def _emit_json(document: Any) -> None:
    """Write *document* to stdout: under ``--json`` stdout is the document alone."""
    sys.stdout.write(json.dumps(document, indent=2, default=str))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _rows(listing: Any) -> list[Mapping[str, Any]]:
    data = listing.data.get("requests") if isinstance(listing.data, Mapping) else None
    return [item for item in data or () if isinstance(item, Mapping)]


def _find(listing: Any, request_id: str) -> Any:
    """The listed request with *request_id*; stops the verb when there is none."""
    request = listing.find(request_id)
    if request is None:
        fail(f"No request {request_id}", "`osprey requests list` names every request.")
        raise click.Abort()
    return request


def _when(raw: Any) -> str:
    """Render an ISO time as its UTC minute."""
    if not isinstance(raw, str) or not raw:
        return _UNKNOWN
    try:
        moment = dt.datetime.fromisoformat(raw)
    except ValueError:
        return raw
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=dt.UTC)
    return moment.astimezone(dt.UTC).strftime("%Y-%m-%d %H:%M")


def _marks(item: Mapping[str, Any]) -> str:
    """The marks a listing row carries: seeded, stale, session, issue, change prepared."""
    marks = []
    if item.get("seeded") is True:
        marks.append("seeded")
    if item.get("state") == STATE_OPEN and item.get("stale"):
        marks.append("stale")
    if item.get("session_attached") is True:
        marks.append("session")
    if isinstance(item.get("issue"), Mapping):
        marks.append("issue")
    change = item.get("change")
    if (
        item.get("state") == STATE_OPEN
        and isinstance(change, Mapping)
        and change.get(CHANGE_PREPARED)
        and not change.get(CHANGE_CLOSED)
    ):
        marks.append("change prepared")
    return ", ".join(marks)


#: What a start or ``osprey requests answered`` needs to close a thread (D12).
START_LINE = (
    "a start that lifts the refusal: osprey up -d --build, "
    "or osprey requests answered after a build"
)
#: What closes a Publish thread the CANOPY host review checks.
CANOPY_LINE = "the CANOPY host review: accept adds it to the library, reject closes it"
#: What closes a thread no check reads.
NOTHING_LINE = "nothing closes this on its own; a receiver closes it with a note"


#: Who an event the host identity wrote reads as: the host, never its OS login.
HOST_NAME = "the host"


def _by(item: Mapping[str, Any]) -> str:
    """Who closed a thread: ``the host`` for a host close, else the closing login."""
    if item.get("closed_via") == VIA_HOST:
        return HOST_NAME
    return str(item.get("closed_by") or _UNKNOWN)


def _with_text(line: str, item: Mapping[str, Any]) -> str:
    text = item.get("close_text")
    return f"{line}: {text}" if text else line


def cause_line(item: Mapping[str, Any]) -> str:
    """How a closed thread closed, in one line; ``""`` for an open one."""
    if item.get("state") != STATE_CLOSED:
        return ""
    cause = item.get("cause")
    if cause == CAUSE_LIFTED:
        return _with_text("lifted by a start", item)
    if cause == CAUSE_LIBRARY_ADDED:
        return "added to the library in the host review"
    if cause == CAUSE_LIBRARY_REJECTED:
        return _with_text("rejected in the host review", item)
    if cause == CAUSE_DECLINED:
        return _with_text(f"declined by {_by(item)}", item)
    if cause == CAUSE_CLOSED:
        return _with_text(f"closed by {_by(item)}", item)
    if cause == CAUSE_WITHDRAWN:
        if item.get("kind") == KIND_NOTICE:
            return f"withdrawn by {_by(item)}"
        return "withdrawn by its sender"
    if cause == CAUSE_EXPIRED:
        return f"expired after {NOTICE_LIFETIME.days} days"
    return str(cause or _UNKNOWN)


def closes_line(item: Mapping[str, Any]) -> str:
    """What closes an open thread, in one line; ``""`` for a closed one."""
    if item.get("state") != STATE_OPEN:
        return ""
    if item.get("kind") == KIND_NOTICE:
        return (
            f"a receiver or the host withdraws it; it ends {NOTICE_LIFETIME.days} days "
            "after it was posted"
        )
    check = item.get("checkable")
    if check == CHECK_START:
        return START_LINE
    if check == CHECK_CANOPY:
        return CANOPY_LINE
    return NOTHING_LINE


def _issue_line(item: Mapping[str, Any]) -> str | None:
    """The ``Issue`` line of ``show``: the posted link, the failure, or not yet posted."""
    issue = item.get("issue")
    if not isinstance(issue, Mapping):
        return None
    posted = item.get("posted")
    if isinstance(posted, Mapping):
        if posted.get("url"):
            return str(posted["url"])
        if posted.get("error"):
            kind = "not posted" if posted.get("permanent") is True else "not posted yet"
            return f"{kind}: {posted['error']}"
    return f"confirmed by {issue.get('by') or _UNKNOWN}, not posted yet"


def _change_line(change: Any) -> str | None:
    """The ``Change`` line of ``show``; ``None`` when the request has no change.

    A closed change shows what closing found, a failed attempt its error, a
    prepared one its URL and the bound it moves, and a skipped one why.
    """
    if not isinstance(change, Mapping):
        return None
    url = change.get(CHANGE_PREPARED)
    if url and change.get(CHANGE_CLOSED):
        return f"{change[CHANGE_CLOSED]}: {url}"
    if change.get(CHANGE_ERROR):
        failed = f"failed: {change[CHANGE_ERROR]}"
        return f"{failed} ({url})" if url else failed
    if url:
        return f"{url} ({change.get('field')}: {change.get('old')} -> {change.get('new')})"
    if change.get(CHANGE_SKIPPED):
        return f"not prepared: {change[CHANGE_SKIPPED]}"
    return None


def _short(text: Any, width: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= width:
        return collapsed or _UNKNOWN
    return collapsed[: width - 3].rstrip() + "..."


def _state_cell(item: Mapping[str, Any]) -> str:
    """``open``, or ``closed`` with its cause."""
    state = str(item.get("state") or _UNKNOWN)
    cause = item.get("cause")
    return f"{state} ({cause})" if state == STATE_CLOSED and cause else state


def _render_list(rows: list[Mapping[str, Any]]) -> None:
    listing = data_table()
    listing.add_column("ID", style=Styles.ACCENT, no_wrap=True)
    listing.add_column("Kind", no_wrap=True)
    listing.add_column("State", no_wrap=True)
    listing.add_column("Sender")
    listing.add_column("Filed (UTC)", no_wrap=True)
    listing.add_column("Title")
    listing.add_column("Marks")
    for item in rows:
        listing.add_row(
            Text(str(item.get("id") or _UNKNOWN)),
            Text(str(item.get("kind") or _UNKNOWN)),
            Text(_state_cell(item)),
            Text(str(item.get("sender") or _UNKNOWN)),
            Text(_when(item.get("filed_at"))),
            Text(_short(item.get("title"), _TITLE_WIDTH)),
            Text(_marks(item)),
        )
    table(listing)


def _render_request(item: Mapping[str, Any]) -> None:
    """Print one request: its facts, how it closes or closed, its text and its thread."""
    report(f"{item.get('title') or _UNKNOWN}")
    lines = [
        ("ID", item.get("id")),
        ("Kind", item.get("kind")),
        ("State", item.get("state")),
        ("Sender", item.get("sender")),
        ("Filed (UTC)", _when(item.get("filed_at"))),
        ("Origin", item.get("origin")),
    ]
    if item.get("state") == STATE_CLOSED:
        lines.append(("Closed", cause_line(item)))
        lines.append(("Closed (UTC)", _when(item.get("closed_at"))))
    else:
        if item.get("stale"):
            lines.append(("Stale", item.get("stale")))
        lines.append(("Closing", closes_line(item)))
    if item.get("session_attached") is True:
        lines.append(("Session", "attached; receivers can read it up to the filing"))
    issue = _issue_line(item)
    if issue is not None:
        lines.append(("Issue", issue))
    change = _change_line(item.get("change"))
    if change is not None:
        lines.append(("Change", change))
    if item.get("seeded") is True:
        lines.append(("Seeded", "yes"))
    facts = item.get("facts")
    if isinstance(facts, Mapping):
        for key, value in facts.items():
            shown = value if isinstance(value, str) else json.dumps(value, default=str)
            lines.append((f"Fact {key}", _short(shown, 120)))
    facts_table = data_table()
    facts_table.add_column("Field", style=Styles.ACCENT, no_wrap=True)
    facts_table.add_column("Value")
    for label, value in lines:
        facts_table.add_row(Text(label), Text(str(value if value not in (None, "") else _UNKNOWN)))
    table(facts_table)
    if item.get("text"):
        report(str(item["text"]))
    thread = [m for m in item.get("thread") or () if isinstance(m, Mapping)]
    if not thread:
        note("No replies yet.")
        return
    messages = data_table()
    messages.add_column("At (UTC)", no_wrap=True)
    messages.add_column("Author", no_wrap=True)
    messages.add_column("Message")
    for message in thread:
        if message.get("via") == VIA_HOST:
            author = HOST_NAME
        else:
            author = str(message.get("author") or _UNKNOWN)
        messages.add_row(
            Text(_when(message.get("at"))), Text(author), Text(str(message.get("text") or ""))
        )
    table(messages)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _write(
    client: Any,
    request_id: str,
    act: Callable[[], Any],
    until: Callable[[Mapping[str, Any]], bool],
) -> Mapping[str, Any]:
    """Run one filing call, then read *request_id* back until *until* holds.

    A broken rule, a write the spool did not store, and a write that never
    showed in the record each stop the verb non-zero.
    """
    from osprey.requests.errors import RequestNotWritten, RequestRefused
    from osprey.requests.submit import NotConfirmed, read_back

    try:
        written = act()
    except RequestRefused as exc:
        fail(f"Refused: {exc.reason}", exc.detail or None)
        raise click.Abort() from None
    except RequestNotWritten as exc:
        fail("The answer was not written", str(exc))
        raise click.Abort() from None
    shown_id = written if isinstance(written, str) else request_id
    try:
        return read_back(client, shown_id, until)
    except NotConfirmed:
        fail(
            "The answer did not show in the agent record",
            f"It was written to the host spool, but request {shown_id} did not show it in time.",
            "run `osprey requests show` to check before answering again",
        )
        raise click.Abort() from None


def _closed(data: Mapping[str, Any]) -> bool:
    """Read-back condition of a close: the thread is no longer open."""
    return data.get("state") != STATE_OPEN


def _report_close(data: Mapping[str, Any], host: str, cause: str) -> None:
    """Say how the thread now reads, and when another close came first."""
    if data.get("cause") == cause and data.get("closed_by") == host:
        report(f"Request {data.get('id')} is closed: {cause_line(data)}.")
        return
    fail(
        f"Request {data.get('id')} was closed first",
        f"It is {cause_line(data) or data.get('state')}; this answer does not count.",
    )
    raise click.Abort()


def _answer_verb(repo: Path | None, request_id: str, run: Callable[..., None]) -> None:
    """Resolve the deployment, read the request, and hand both to *run*."""
    from osprey.requests.filing import Target

    with _requests_session(repo) as deployment, _record_client(deployment) as client:
        spool = _host_spool(deployment)
        request = _find(_listing(client), request_id)
        run(client, request, Target(spool_dir=spool), spool.name)


# ---------------------------------------------------------------------------
# The command group
# ---------------------------------------------------------------------------


@click.group()
def requests() -> None:
    """Read and answer the requests people send from their web terminals.

    A request is a thread, open or closed. 'list' and 'show' read every
    request in this deployment; 'show' says how a thread closed, or what
    closes it. 'reply', 'decline' and 'close' answer one under the rules a
    receiver's terminal follows, and the answer shows in the sender's
    terminal marked as given on the host:

    \b
      decline  a thread a start or the CANOPY host review checks; reason required
      close    a thread nothing checks, or one marked stale; note required

    'notice' posts a Notice every person reads, and 'withdraw' takes one
    down; a Notice takes no other answer. 'prepare' edits the limits file
    for a Machine data request. 'answered' closes what the current build
    lifts, the step 'osprey up -d --build' runs after a start.

    When no stack and no host session is up, the agent record is started on
    this machine for the verb and stopped again afterwards.

    Examples:

    \b
      $ osprey requests list --state open
      $ osprey requests show sp:alice:3f2a9c1e
      $ osprey requests decline sp:alice:3f2a9c1e --reason "Use the test lane"
      $ osprey requests close sp:bob:91d0e2aa --note "Panel added to the shared set"
      $ osprey requests prepare sp:alice:3f2a9c1e --dry-run
      $ osprey requests answered

    Run 'osprey requests VERB --help' for the options a single verb takes.
    """


@requests.command("list")
@repo_option
@click.option("--state", type=click.Choice(STATES), help="Only requests in this state.")
@click.option("--kind", type=click.Choice(KINDS), help="Only requests of this kind.")
@click.option("--json", "as_json", is_flag=True, help="Print one JSON document on stdout.")
def list_requests(repo: Path | None, state: str | None, kind: str | None, as_json: bool) -> None:
    """Show one line per request, newest filed first.

    Each row names the request id, its kind, its state (a closed one with
    its cause), who sent it, when (UTC), its title, and its marks:

    \b
      seeded           a scenario wrote it at first start
      stale            the check on it can no longer fire
      session          the sender attached the session they filed from
      issue            a receiver confirmed a tracker issue for it
      change prepared  a limits change is open for it

    Examples:

    \b
      $ osprey requests list
      $ osprey requests list --state open --kind access
      $ osprey requests list --json
    """
    with (
        _requests_session(repo, announce=not as_json) as deployment,
        machine_mode() if as_json else nullcontext(),
        _record_client(deployment) as client,
    ):
        rows = [
            item
            for item in _rows(_listing(client))
            if (state is None or item.get("state") == state)
            and (kind is None or item.get("kind") == kind)
        ]
        if as_json:
            _emit_json({"requests": rows})
            return
        if not rows:
            note("No requests match." if state or kind else "No requests have been sent yet.")
            return
        _render_list(rows)


@requests.command("show")
@repo_option
@click.argument("request_id", metavar="ID")
@click.option("--json", "as_json", is_flag=True, help="Print one JSON document on stdout.")
def show(repo: Path | None, request_id: str, as_json: bool) -> None:
    """Show one request with its thread.

    A closed thread shows how it closed and who closed it. An open one shows
    what closes it: a start that lifts the refusal, the CANOPY host review,
    or nothing (a receiver closes it with a note). It also shows whether a
    session is attached, the tracker issue and any limits change.

    Examples:

    \b
      $ osprey requests show sp:alice:3f2a9c1e
      $ osprey requests show sp:alice:3f2a9c1e --json
    """
    from osprey.agent_record.contract import Drain
    from osprey.requests.submit import RecordUnavailable, read_request

    with (
        _requests_session(repo, announce=not as_json) as deployment,
        machine_mode() if as_json else nullcontext(),
        _record_client(deployment) as client,
    ):
        try:
            item = read_request(client, request_id, wait=Drain())
        except RecordUnavailable as exc:
            fail("The agent record did not answer", str(exc))
            raise click.Abort() from None
        if item is None:
            fail(f"No request {request_id}", "`osprey requests list` names every request.")
            raise click.Abort()
        if as_json:
            _emit_json(dict(item))
            return
        _render_request(item)


@requests.command("reply")
@repo_option
@click.argument("request_id", metavar="ID")
@click.argument("text")
def reply(repo: Path | None, request_id: str, text: str) -> None:
    """Add a message to an open thread, as the host.

    A Notice takes no reply.

    Examples:

    \b
      $ osprey requests reply sp:alice:3f2a9c1e "Which lane do you need?"
    """
    from osprey.requests import filing

    if not text.strip():
        raise click.BadParameter("a reply needs some text", param_hint="TEXT")

    def run(client: Any, request: Any, target: Any, _host: str) -> None:
        before = len(request.thread)
        _write(
            client,
            request.id,
            lambda: filing.reply(request, text, via=filing.VIA_HOST, target=target),
            lambda data: len(data.get("thread") or ()) > before,
        )
        report(f"Replied on request {request.id}.")

    _answer_verb(repo, request_id, run)


def _close_verb(repo: Path | None, request_id: str, cause: str, text: str) -> None:
    from osprey.requests import filing

    def run(client: Any, request: Any, target: Any, host: str) -> None:
        data = _write(
            client,
            request.id,
            lambda: filing.close(
                request,
                cause,
                text,
                # The host has a receiver's rights for every event (D2).
                caller_is_receiver=True,
                caller=host,
                via=filing.VIA_HOST,
                target=target,
            ),
            _closed,
        )
        _report_close(data, host, cause)

    _answer_verb(repo, request_id, run)


@requests.command("decline")
@repo_option
@click.argument("request_id", metavar="ID")
@click.option("--reason", required=True, help="Why; the sender reads it. Required.")
def decline(repo: Path | None, request_id: str, reason: str) -> None:
    """Decline an open thread a start or the CANOPY host review checks.

    Refused on a thread nothing checks: close that one with a note.

    Examples:

    \b
      $ osprey requests decline sp:alice:3f2a9c1e --reason "Use the test lane"
    """
    _close_verb(repo, request_id, CAUSE_DECLINED, reason)


@requests.command("close")
@repo_option
@click.argument("request_id", metavar="ID")
@click.option(
    "--note", "note_text", required=True, help="What was done; the sender reads it. Required."
)
def close(repo: Path | None, request_id: str, note_text: str) -> None:
    """Close an open thread nothing checks, or one marked stale.

    Refused on a thread a start or the CANOPY host review checks: decline
    that one, or let the check close it.

    Examples:

    \b
      $ osprey requests close sp:bob:91d0e2aa --note "Panel added to the shared set"
    """
    _close_verb(repo, request_id, CAUSE_CLOSED, note_text)


@requests.command("withdraw")
@repo_option
@click.argument("request_id", metavar="ID")
def withdraw(repo: Path | None, request_id: str) -> None:
    """Withdraw an open Notice, as the host.

    The Notice leaves every login. A person's request is withdrawn by its
    sender, from their terminal; this verb refuses it.

    Examples:

    \b
      $ osprey requests withdraw sp:host:7c1d02ab
    """
    from osprey.requests import filing

    def run(client: Any, request: Any, target: Any, host: str) -> None:
        if request.kind != KIND_NOTICE:
            _refuse(
                f"Request {request.id} is not a Notice",
                "A person's request is withdrawn by its sender.",
            )
        data = _write(
            client,
            request.id,
            lambda: filing.withdraw(
                request,
                caller=host,
                # The host has a receiver's rights for every event (D2).
                caller_is_receiver=True,
                via=filing.VIA_HOST,
                target=target,
            ),
            _closed,
        )
        _report_close(data, host, CAUSE_WITHDRAWN)

    _answer_verb(repo, request_id, run)


@requests.command("notice")
@repo_option
@click.argument("title")
@click.option("--text", default="", help="The body of the Notice.")
def notice(repo: Path | None, title: str, text: str) -> None:
    """Post a Notice every person reads, from the host.

    A Notice takes no reply, decline or close. It ends 30 days after it is
    posted, or when a receiver withdraws it, or the host with 'osprey
    requests withdraw'.

    Examples:

    \b
      $ osprey requests notice "Beam studies Tuesday" --text "No writes 08:00-16:00."
    """
    from osprey.requests import filing

    if not title.strip():
        raise click.BadParameter("a Notice needs a title", param_hint="TITLE")
    with _requests_session(repo) as deployment, _record_client(deployment) as client:
        target = filing.Target(spool_dir=_host_spool(deployment))
        data = _write(
            client,
            "",
            lambda: filing.file(
                KIND_NOTICE, title, text, origin=NOTICE_ORIGIN, facts={}, target=target
            ),
            lambda _data: True,
        )
        report(f"Posted Notice {data.get('id')}.")


# ---------------------------------------------------------------------------
# Limits: the source file, prepare, answered, and the step after a start
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LimitsSource:
    """The limits file the deployment builds from.

    ``repository`` is the directory of the repository that owns the file:
    the deployment itself, or the mounted machine repository.
    """

    path: Path
    repository: Path
    mounted: bool


def _limits_source(root: Path) -> _LimitsSource:
    """Where this deployment's ``limits.yaml`` is authored, as ``osprey build`` resolves it.

    With ``machine:`` in the profile the file is the machine root's, and the
    machine repository owns it: the nearest directory up from the machine
    root holding a ``.git`` entry, short of the deployment root.
    """
    from osprey.cli.facility_cmd import _facility_roots, _main_profile
    from osprey_facility import source_tree

    roots = _facility_roots(_main_profile(root)[0], root)
    path = roots.machine / source_tree.path("limits")
    if not roots.mounted:
        return _LimitsSource(path=path, repository=root, mounted=False)
    return _LimitsSource(path=path, repository=_repository_of(roots.machine, root), mounted=True)


def _repository_of(machine: Path, root: Path) -> Path:
    """The machine repository's directory: the first one up from *machine* with ``.git``."""
    for directory in (machine, *machine.parents):
        if directory == root:
            break
        if (directory / ".git").exists():
            return directory
    return machine.parent


def _shown_path(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def _refuse(summary: str, cause: str | None = None) -> NoReturn:
    fail(summary, cause)
    raise click.Abort()


@requests.command("prepare")
@repo_option
@click.argument("request_id", metavar="ID")
@click.option("--dry-run", is_flag=True, help="Print the edit as a diff and write nothing.")
def prepare(repo: Path | None, request_id: str, dry_run: bool) -> None:
    """Edit the limits file so it admits a Machine data request's value.

    The bound of the request's channel that excludes the asked value moves
    to that value, in the limits file this deployment builds from. Every
    other line of the file is kept. Prints the change and the commands that
    commit it; runs no git. After the commit, 'osprey up -d --build' (or
    'osprey requests answered' after a build) closes the request, lifted.

    With a machine repository mounted (machine: in profile.yml), the file is
    the machine repository's: it is edited there, and the commit belongs in
    that repository, then the submodule commit in this one.

    Refused when the request is not an open Machine data request, names no
    channel or numeric value, the limits already admit the value, or the
    record service has already prepared a change for it.

    Examples:

    \b
      $ osprey requests prepare sp:alice:3f2a9c1e --dry-run
      $ osprey requests prepare sp:alice:3f2a9c1e
    """
    import difflib

    from osprey.requests.changes import asked_value
    from osprey.requests.config import requests_settings
    from osprey.requests.limit_change import LimitChange, prepare_limit_change
    from osprey.requests.state import KIND_MACHINE_DATA

    with _requests_session(repo) as deployment, _record_client(deployment) as client:
        listing = _listing(client)
        request = _find(listing, request_id)
        if request.kind != KIND_MACHINE_DATA:
            _refuse(
                f"Request {request.id} is not a Machine data request",
                f"Its kind is {request.kind}.",
            )
        if request.state != STATE_OPEN:
            _refuse(f"Request {request.id} is closed", "Only an open request is prepared.")
        change = request.change
        prepared = change.get(CHANGE_PREPARED) if isinstance(change, Mapping) else None
        if prepared and requests_settings(deployment.config).changes.repository is not None:
            _refuse(f"A change is already prepared for request {request.id}", str(prepared))
        channel = request.subject_key
        if not channel:
            _refuse("Not preparable", "the request names no channel")
        value = asked_value(request)
        if value is None:
            _refuse("Not preparable", "the request carries no numeric asked value")

        source = _limits_source(deployment.root)
        try:
            before = source.path.read_text(encoding="utf-8")
        except OSError as exc:
            _refuse("The limits file could not be read", f"{source.path}: {exc.strerror or exc}")
        edit = prepare_limit_change(before, channel, value)
        if not isinstance(edit, LimitChange):
            _refuse("Not preparable", edit.reason)

        shown = _shown_path(source.path, source.repository)
        if dry_run:
            diff = difflib.unified_diff(
                before.splitlines(keepends=True),
                edit.text.splitlines(keepends=True),
                fromfile=f"a/{shown}",
                tofile=f"b/{shown}",
            )
            for line in diff:
                report(line.rstrip("\n"))
            note("Dry run: nothing was written.")
            return

        source.path.write_text(edit.text, encoding="utf-8")
        report(f"{edit.field} of {channel}: {edit.old} -> {edit.new}")
        report(f"file: {source.path}")
        _commit_epilogue(deployment.root, source, shown, channel, edit, request.id)


def _commit_epilogue(
    root: Path, source: _LimitsSource, shown: str, channel: str, edit: Any, request_id: str
) -> None:
    """The commands that commit the edited file and start the deployment from it."""
    import shlex

    from osprey.requests.changes import commit_message

    repository = shlex.quote(str(source.repository))
    message = shlex.quote(commit_message(channel, edit))
    path = shlex.quote(shown)
    if source.mounted:
        report(f"the file belongs to the machine repository {source.repository}; commit it there:")
    else:
        report("commit it:")
    report(f"  git -C {repository} diff -- {path}")
    report(f"  git -C {repository} commit -m {message} -- {path}")
    if source.mounted:
        report("push that commit, then commit the new submodule commit in this deployment:")
        try:
            mount = shlex.quote(source.repository.relative_to(root).as_posix())
        except ValueError:
            report(f"  {source.repository} is outside this deployment; update its pin here")
        else:
            deployment = shlex.quote(str(root))
            bump = shlex.quote(f"Update {source.repository.name}: {commit_message(channel, edit)}")
            report(f"  git -C {deployment} add -- {mount}")
            report(f"  git -C {deployment} commit -m {bump} -- {mount}")
    report("then: osprey up -d --build, or osprey requests answered after a build")
    report(f"that closes request {request_id}, lifted, once the built limits admit {edit.new}")


class _LimitsUnreadable(Exception):
    """The built limits database is there but could not be read; ``str()`` says why."""


def _built_limits(root: Path) -> Mapping[str, Any] | None:
    """The limits database the stack runs with, by channel; ``None`` when the build wrote none.

    The render's ``data/channel_limits.json``, read by the write limits' own
    loader, so a request is judged as the next write would be.

    Raises:
        _LimitsUnreadable: The file is there but is not a limits database.
    """
    from osprey.cli.build_injectors import LIMITS_DATABASE_PATH
    from osprey_connectors.control_system import LIMITS_DATABASE_CONFIG_KEY, LimitsValidator
    from osprey_connectors.workspace import rendered_config_path

    config_path = rendered_config_path(root)
    if not (config_path.parent / LIMITS_DATABASE_PATH).is_file():
        return None

    def lookup(key: str, default: object = None) -> object:
        # The build's own path, whatever the render's config says about checking.
        return LIMITS_DATABASE_PATH if key == LIMITS_DATABASE_CONFIG_KEY else default

    loaded, reason = LimitsValidator.load_configured_database(
        config_lookup=lookup, config_path=str(config_path)
    )
    if loaded is None:
        raise _LimitsUnreadable(reason)
    return loaded[0]


def _write_finding(client: Any, finding: Any, target: Any) -> str | None:
    """Write one start finding as the host and read it back; why not, or ``None``."""
    from osprey.requests import filing
    from osprey.requests.answered import FINDING_LIFTED
    from osprey.requests.errors import RequestNotWritten, RequestRefused
    from osprey.requests.state import CAUSE_LIFTED, STATE_OPEN
    from osprey.requests.submit import NotConfirmed, read_back

    request = finding.request
    try:
        if finding.outcome == FINDING_LIFTED:
            filing.close_by_host(request, CAUSE_LIFTED, finding.text, target=target)
            data = read_back(client, request.id, lambda data: data.get("state") != STATE_OPEN)
            if data.get("cause") != CAUSE_LIFTED:
                by = f" by {_by(data)}" if data.get("closed_by") else ""
                return f"it is now closed {data.get('cause')}{by}"
        else:
            filing.mark_stale(request, finding.text, target=target)
            read_back(
                client,
                request.id,
                lambda data: bool(data.get("stale")) or data.get("state") != STATE_OPEN,
            )
    except RequestRefused as exc:
        return f"refused: {exc.reason}"
    except RequestNotWritten as exc:
        return f"not written: {exc}"
    except NotConfirmed:
        return "the answer did not show in the agent record in time"
    return None


def _built_roster(root: Path, config: Mapping[str, Any]) -> Any:
    """The built deployment's roster facts the Access check reads (D7).

    The login tiers are ``build_login_tiers`` of the published build, the
    tiers the started stack enforces; who is on the roster and whose tier a
    sign-in decides are read from the rendered roster directly, never from
    absence in the tier map.
    """
    from osprey.deployment.web_terminals.login_tiers import build_login_tiers
    from osprey.deployment.web_terminals.roster import (
        as_dict,
        authored_people,
        is_app_entry,
        roster_entries,
        sign_in_decides_tier,
    )
    from osprey.requests.answered import Roster

    web_terminals = as_dict(as_dict(config.get("modules")).get("web_terminals"))
    people = {
        entry["name"]
        for entry in roster_entries(web_terminals, strict=False)
        if not is_app_entry(entry) and isinstance(entry.get("name"), str)
    }
    signed_in: set[str] = set()
    for raw in authored_people(web_terminals):
        name = raw if isinstance(raw, str) else raw.get("name") if isinstance(raw, dict) else None
        if not isinstance(name, str) or not name:
            continue
        # A card the lenient normalizer drops is still authored: never stale for that.
        people.add(name)
        if sign_in_decides_tier(raw, web_terminals):
            signed_in.add(name)
    tiers = build_login_tiers(dict(config), root, layer_root=None)
    return Roster(tiers=dict(tiers), people=frozenset(people), signed_in=frozenset(signed_in))


@dataclass(frozen=True)
class _StepOutcome:
    """What the start step did: threads written, and the built limits' read failure."""

    written: int
    limits_unreadable: str | None


def _start_step(
    root: Path,
    config: Mapping[str, Any],
    client: Any,
    spool: Path,
    *,
    say: Callable[[str], None],
) -> _StepOutcome:
    """Check every open, start-checkable request against the build; one step (D12).

    The one step ``osprey up``, ``osprey restart`` and ``osprey requests
    answered`` run. Machine data is judged by the built limits and Access by
    the built roster (:func:`~osprey.requests.answered.start_findings`); a
    build with no limits file still has its Access threads checked, and a
    fact that cannot be read is one warning that leaves its threads as they
    are. Each thread closed ``lifted`` or marked ``stale`` is one line through
    *say*; each write that did not land is one warning, and the others are
    still written.

    Raises:
        RecordUnavailable: The record could not be read.
    """
    from osprey.agent_record.contract import Drain
    from osprey.requests.answered import FINDING_LIFTED, start_findings
    from osprey.requests.filing import Target
    from osprey.requests.submit import read_listing

    unreadable: str | None = None
    try:
        limits = _built_limits(root)
    except _LimitsUnreadable as exc:
        limits, unreadable = None, str(exc)
        warn(f"limit requests not checked: the built limits could not be read ({exc})")
    try:
        roster = _built_roster(root, config)
    except Exception as exc:  # an unreadable roster leaves Access threads checkable
        roster = None
        warn(f"access requests not checked: the built roster could not be read ({exc})")

    listing = read_listing(client, wait=Drain())
    target = Target(spool_dir=spool)
    written = 0
    for finding in start_findings(listing.requests, limits=limits, roster=roster):
        request_id = finding.request.id
        why_not = _write_finding(client, finding, target)
        if finding.outcome == FINDING_LIFTED:
            if why_not is not None:
                warn(f"request {request_id}: not closed lifted: {why_not}")
                continue
            say(f"request {request_id}: {finding.text}; closed lifted")
        else:
            if why_not is not None:
                warn(f"request {request_id}: not marked stale: {why_not}")
                continue
            say(f"request {request_id}: {finding.text}; marked stale")
        written += 1
    return _StepOutcome(written=written, limits_unreadable=unreadable)


@requests.command("answered")
@repo_option
def answered(repo: Path | None) -> None:
    """Close every request the current build lifts, as a start does.

    The same step 'osprey up -d --build' and 'osprey restart' run after a
    start. It reads what 'osprey build' wrote, never the source files: an
    edit to limits.yaml or the roster counts once it is built. A Machine
    data request refused by the limits closes 'lifted' once the built limits
    admit its value on its channel. An Access request refused for its tier
    closes 'lifted' once the sender's built tier writes; it is marked stale,
    so a receiver closes it with a note, when the sender is off the roster
    or their tier is decided at sign-in. Access requests are checked with or
    without a limits file.

    Examples:

    \b
      $ osprey requests answered
    """
    from osprey.requests.submit import RecordUnavailable

    with _requests_session(repo) as deployment, _record_client(deployment) as client:
        spool = _host_spool(deployment)
        try:
            outcome = _start_step(deployment.root, deployment.config, client, spool, say=report)
        except RecordUnavailable as exc:
            _refuse("The agent record did not answer", str(exc))
        if outcome.limits_unreadable is not None:
            _refuse("The built limits could not be read", outcome.limits_unreadable)
        if not outcome.written:
            note("No request is closed by this build.")


@contextmanager
def _start_record_client(root: Path, config: Mapping[str, Any]) -> Iterator[Any]:
    """An operator record client that raises where :func:`_record_client` prints and aborts.

    Waits, bounded, for the stack's record to answer, as every host verb does.
    """
    from osprey.agent_record import credentials as creds
    from osprey.agent_record import identities as ids
    from osprey.agent_record.client import URL_ENV, RecordClient
    from osprey.agent_record.host import ensure_host_record
    from osprey_connectors.workspace import rendered_config_path

    login = ids.login_for(ids.OPERATOR_IDENTITY)
    token = creds.read_login(root / creds.login_file(login), login)
    if token is None:
        raise LookupError("the build holds no operator login")
    url = (os.environ.get(URL_ENV) or "").strip()
    if url:
        yield RecordClient(url, login, token)
        return
    with ensure_host_record(root, config, config_path=rendered_config_path(root)) as record:
        yield RecordClient(record.url, login, token)


def answer_after_start(root: Path) -> None:
    """After a successful start, close what the build lifts (D12). Never raises.

    Only where Requests are on. Runs the step ``osprey requests answered``
    runs (:func:`_start_step`) against the build the stack was started from:
    its limits database and its roster, never the source files. Prints one
    line per thread closed or marked stale and nothing when there is none;
    any failure is one line on stderr naming ``osprey requests answered``,
    and the start's exit status is unchanged.
    """
    try:
        from osprey.agent_record.identities import host_identity
        from osprey.deployment.compose_generator import spool_identity_dir
        from osprey_connectors.workspace import rendered_config_path

        config_path = rendered_config_path(root)
        if not config_path.is_file():
            return
        config = load_project_config(str(config_path))
        if not requests_enabled(config):
            return
        identity = host_identity(config)
        if identity is None:
            raise LookupError("the build recorded no host identity")
        spool = Path(spool_identity_dir(root, identity))
        spool.mkdir(parents=True, exist_ok=True)
        with _start_record_client(root, config) as client:
            _start_step(root, config, client, spool, say=report)
    except Exception as exc:  # the start never fails on its requests
        warn(
            f"requests not checked against the build ({type(exc).__name__}: {exc}); "
            "run `osprey requests answered`"
        )
