"""Reading and answering the deployment's requests from the host.

``osprey requests`` is the host's door to what people send from their web
terminals: ``list`` and ``show`` read, ``reply``, ``accept``, ``decline`` and
``live`` answer one request, and ``notice`` posts a Notice to everyone.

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
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import click
from rich.text import Text

from osprey.cli.output import fail, machine_mode, note, report, table, warn
from osprey.cli.record_access import Deployment as _Deployment
from osprey.cli.record_access import find_build
from osprey.cli.repo_resolver import repo_option
from osprey.cli.styles import Styles, data_table
from osprey.requests.config import requests_enabled
from osprey.requests.state import KINDS, MIRROR_FAILED, STATES
from osprey_connectors.config import load_project_config
from osprey_facility.errors import FacilityError

__all__ = ["NOTICE_ORIGIN", "requests"]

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
    """The marks a listing row carries: seeded, mirror failed."""
    marks = []
    if item.get("seeded") is True:
        marks.append("seeded")
    mirror = item.get("mirror")
    if isinstance(mirror, Mapping) and mirror.get("status") == MIRROR_FAILED:
        marks.append("mirror failed")
    return ", ".join(marks)


def _short(text: Any, width: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= width:
        return collapsed or _UNKNOWN
    return collapsed[: width - 3].rstrip() + "..."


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
            Text(str(item.get("state") or _UNKNOWN)),
            Text(str(item.get("sender") or _UNKNOWN)),
            Text(_when(item.get("filed_at"))),
            Text(_short(item.get("title"), _TITLE_WIDTH)),
            Text(_marks(item)),
        )
    table(listing)


def _render_request(item: Mapping[str, Any]) -> None:
    """Print one request: its facts, its text and its thread."""
    report(f"{item.get('title') or _UNKNOWN}")
    lines = [
        ("ID", item.get("id")),
        ("Kind", item.get("kind")),
        ("State", item.get("state")),
        ("Sender", item.get("sender")),
        ("Filed (UTC)", _when(item.get("filed_at"))),
        ("Origin", item.get("origin")),
    ]
    if item.get("decided_by"):
        lines.append(("Decided by", f"{item['decided_by']} at {_when(item.get('decided_at'))}"))
    if item.get("reason"):
        lines.append(("Reason", item.get("reason")))
    if item.get("closed_at"):
        lines.append(("Closed (UTC)", _when(item.get("closed_at"))))
    mirror = item.get("mirror")
    if isinstance(mirror, Mapping):
        if mirror.get("status") == MIRROR_FAILED:
            lines.append(("Mirror", f"failed: {mirror.get('error') or _UNKNOWN}"))
        elif mirror.get("url"):
            lines.append(("Mirror", str(mirror.get("url"))))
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
        author = str(message.get("author") or _UNKNOWN)
        if message.get("via"):
            author = f"{author} ({message['via']})"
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


def _decided(data: Mapping[str, Any]) -> bool:
    """Read-back condition of a decision: the request is no longer waiting."""
    return data.get("state") != "waiting"


def _report_outcome(data: Mapping[str, Any], host: str, outcome: str) -> None:
    """Say how the request now reads, and when another answer came first."""
    if data.get("state") == outcome and data.get("decided_by") == host:
        report(f"Request {data.get('id')} is {outcome}.")
        return
    fail(
        f"Request {data.get('id')} was answered first",
        f"It is {data.get('state')}"
        + (f" by {data.get('decided_by')}" if data.get("decided_by") else "")
        + "; this answer does not count.",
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

    'list' and 'show' read every request in this deployment. 'reply',
    'accept', 'decline' and 'live' answer one, under the same rules a
    receiver's terminal follows, and the answer shows in the sender's
    terminal marked as given on the host. 'notice' posts a Notice.

    When no stack and no host session is up, the agent record is started on
    this machine for the verb and stopped again afterwards.

    Examples:

    \b
      $ osprey requests list --state waiting
      $ osprey requests show sp:alice:3f2a9c1e
      $ osprey requests accept sp:alice:3f2a9c1e
      $ osprey requests decline sp:alice:3f2a9c1e --reason "Use the test lane"

    Run 'osprey requests VERB --help' for the options a single verb takes.
    """


@requests.command("list")
@repo_option
@click.option("--state", type=click.Choice(STATES), help="Only requests in this state.")
@click.option("--kind", type=click.Choice(KINDS), help="Only requests of this kind.")
@click.option("--json", "as_json", is_flag=True, help="Print one JSON document on stdout.")
def list_requests(repo: Path | None, state: str | None, kind: str | None, as_json: bool) -> None:
    """Show one line per request, newest filed first.

    Each row names the request id, its kind and state, who sent it, when
    (UTC), its title, and its marks: 'seeded' for a request a scenario wrote
    at first start, 'mirror failed' when the tracker mirror could not post it.

    Examples:

    \b
      $ osprey requests list
      $ osprey requests list --state waiting --kind access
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
    """Add a message to a request's thread, as the host.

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


def _decision_verb(repo: Path | None, request_id: str, outcome: str, reason: str | None) -> None:
    from osprey.requests import filing

    def run(client: Any, request: Any, target: Any, host: str) -> None:
        data = _write(
            client,
            request.id,
            lambda: filing.decide(
                request,
                outcome,
                reason,
                # The host has a receiver's rights for every event (D2).
                caller_is_receiver=True,
                via=filing.VIA_HOST,
                target=target,
            ),
            _decided,
        )
        _report_outcome(data, host, outcome)

    _answer_verb(repo, request_id, run)


@requests.command("accept")
@repo_option
@click.argument("request_id", metavar="ID")
@click.option("--reason", help="A note the sender reads with the acceptance.")
def accept(repo: Path | None, request_id: str, reason: str | None) -> None:
    """Accept a waiting request.

    Examples:

    \b
      $ osprey requests accept sp:alice:3f2a9c1e
      $ osprey requests accept sp:alice:3f2a9c1e --reason "Granted until Friday"
    """
    _decision_verb(repo, request_id, "accepted", reason)


@requests.command("decline")
@repo_option
@click.argument("request_id", metavar="ID")
@click.option("--reason", required=True, help="Why; the sender reads it. Required.")
def decline(repo: Path | None, request_id: str, reason: str) -> None:
    """Decline a waiting request, saying why.

    Examples:

    \b
      $ osprey requests decline sp:alice:3f2a9c1e --reason "Use the test lane"
    """
    _decision_verb(repo, request_id, "declined", reason)


@requests.command("live")
@repo_option
@click.argument("request_id", metavar="ID")
def live(repo: Path | None, request_id: str) -> None:
    """Say an accepted request is now in effect.

    Examples:

    \b
      $ osprey requests live sp:alice:3f2a9c1e
    """
    from osprey.requests import filing

    def run(client: Any, request: Any, target: Any, _host: str) -> None:
        _write(
            client,
            request.id,
            lambda: filing.mark_live(
                request,
                # The host has a receiver's rights for every event (D2).
                caller_is_receiver=True,
                via=filing.VIA_HOST,
                target=target,
            ),
            lambda data: data.get("state") == "live",
        )
        report(f"Request {request.id} is live.")

    _answer_verb(repo, request_id, run)


@requests.command("notice")
@repo_option
@click.argument("title")
@click.option("--text", default="", help="The body of the Notice.")
def notice(repo: Path | None, title: str, text: str) -> None:
    """Post a Notice every person reads, from the host.

    A Notice stays open for 30 days unless a receiver withdraws it.

    Examples:

    \b
      $ osprey requests notice "Beam studies Tuesday" --text "No writes 08:00-16:00."
    """
    from osprey.requests import filing
    from osprey.requests.state import KIND_NOTICE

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
