"""Seeding: write a scenario's ``requests`` once, on a deployment's first start.

**What is seeded (D19).** A facility scenario may narrate requests people filed
before it starts. When a deployment's first start activates its default
scenarios on the history target, and Requests are on for its roster, every
request of the activated set is written as the events a person would have
written: the ``filed`` event by its sender and each thread message by its
author. Its outcome, how the thread closed, is written by the host identity
(``via: host``) as one ``closed`` event with the outcome's cause (D24): the
outcome is the scenario's account of how the thread ended, so the record
counts the host's close of it whatever the cause, and a scenario names no
person for it. A request without an outcome stays open and is checked as a
filed one with the same facts and subject: a start closes a seeded
write-access thread once the sender's login writes, and a seeded Machine data
thread once the built limits admit its value. Nothing else seeds requests: a later start finds the set already
active and activates nothing, and ``osprey sim apply`` never calls this
module, so neither adds nor removes a seeded request.

**How it is written (D7).** Each event goes through :mod:`osprey.requests.filing`
into the spool of the login that authored it, provisioned first, so the record
attributes it to that login exactly as a live write. The :class:`~osprey.requests.filing.Target`
carries the time the scenario states (resolved against the persisted scenario
anchor), an entry id derived stably from scenario, position and event, and the
``seeded`` mark on the ``filed`` event. A request whose scenario states a
``subject`` carries it as its subject key, and is titled the way a live filing
of that subject is (:func:`~osprey.requests.submit.write_access_title`); like
any open thread with that subject, it is what a later filing of it finds.

**A request is checked whole.** Before any of its events is written, every
login it names must be on the roster (or be the host identity), a Notice's
sender must receive requests (the host does), and a request with an outcome
needs the deployment's host identity to write it. A request that fails
is skipped with one log line and nothing of it is written. Seeding never raises:
a failure is logged and the next request is tried.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from osprey.requests import filing
from osprey.requests.errors import RequestNotWritten, RequestRefused
from osprey.requests.state import KIND_NOTICE, STATE_OPEN, SUBJECT_WRITE_ACCESS, Request

if TYPE_CHECKING:
    from osprey_facility.scenario_requests import ScenarioRequest

__all__ = [
    "ORIGIN_SCENARIO",
    "SEEDED_REQUESTS_NS",
    "seed_scenario_requests",
    "seeded_entry_id",
]

logger = logging.getLogger(__name__)

#: Namespace of every seeded entry id: ``uuid5`` names under it, derived from
#: scenario, position and event, so one scenario derives the same ids every time.
SEEDED_REQUESTS_NS = uuid.UUID("3b9e5d1c-7a24-5f86-b0c1-4e2d8f6a9c37")

#: The ``origin`` of a seeded request whose scenario states none.
ORIGIN_SCENARIO = "scenario"

#: How long after the last earlier event an outcome without a time is given.
_OUTCOME_GAP = timedelta(minutes=1)

#: The entry-id event name of a seeded request's close.
_CLOSED_EVENT = "closed"


def seeded_entry_id(scenario: str, index: int, event: str) -> str:
    """The stable entry id of event *event* of request *index* of *scenario*."""
    return uuid.uuid5(SEEDED_REQUESTS_NS, f"{scenario}/{index}/{event}").hex


@dataclass(frozen=True)
class _Standing:
    """Who may appear in a seeded request: the roster, its receivers, the host."""

    logins: frozenset[str]
    receivers: frozenset[str]
    host: str | None

    @classmethod
    def of(cls, config: Mapping[str, Any]) -> _Standing:
        from osprey.agent_record.identities import (
            host_identity,
            request_standing,
            terminal_identities,
        )

        roster = terminal_identities(config)
        host = host_identity(config)
        receivers = {login for login in roster if request_standing(config, login)[1]}
        if host:
            receivers.add(host)
        return cls(
            logins=frozenset({*roster, *([host] if host else [])}),
            receivers=frozenset(receivers),
            host=host,
        )


def _refusal(request: ScenarioRequest, standing: _Standing) -> str | None:
    """Why *request* cannot be seeded; ``None`` when it can."""
    named = [request.sender, *(m.author for m in request.thread)]
    unknown = sorted({login for login in named if login not in standing.logins})
    if unknown:
        return f"not on the roster: {', '.join(unknown)}"
    if request.kind == KIND_NOTICE and request.sender not in standing.receivers:
        return f"the notice's sender {request.sender} receives no requests"
    if request.outcome is not None and not standing.host:
        return "its outcome is written by the host identity, and the deployment names none"
    return None


def _title(request: ScenarioRequest) -> str:
    """The seeded request's title: its scenario's, or its subject's."""
    if request.subject == SUBJECT_WRITE_ACCESS:
        from osprey.requests.submit import write_access_title

        return write_access_title(request.sender)
    return request.title or ""


def _spool(project_dir: Path, login: str, provisioned: dict[str, Path]) -> Path:
    """*login*'s spool directory under *project_dir*, provisioned on first use.

    Raises:
        OSError: The directory could not be provisioned.
    """
    if login in provisioned:
        return provisioned[login]
    from osprey.deployment.compose_generator import ensure_spool_dir, spool_identity_dir

    directory: Path = spool_identity_dir(project_dir, login)
    ensure_spool_dir(project_dir, login, relative_to=project_dir)
    if not directory.is_dir():
        raise OSError(f"the spool directory {directory} could not be provisioned")
    provisioned[login] = directory
    return directory


def _seed_one(
    scenario: str,
    index: int,
    request: ScenarioRequest,
    anchor: datetime,
    project_dir: Path,
    standing: _Standing,
    provisioned: dict[str, Path],
) -> str:
    """Write one checked request's events; its request id."""
    from osprey_connectors.relative_time import resolve_relative_timestamp

    filed_at = resolve_relative_timestamp(request.when, anchor)
    messages = [(m, resolve_relative_timestamp(m.when, anchor)) for m in request.thread]
    # Provision every author's spool before the first write, so a spool that
    # cannot be made skips the request whole.
    authors = [request.sender, *(m.author for m, _ in messages)]
    if request.outcome is not None and standing.host:
        authors.append(standing.host)
    for login in authors:
        _spool(project_dir, login, provisioned)

    def target(login: str, at: datetime, event: str, *, seeded: bool = False) -> filing.Target:
        return filing.Target(
            spool_dir=provisioned[login],
            ts=at,
            entry_id=seeded_entry_id(scenario, index, event),
            seeded=seeded,
        )

    def via(login: str) -> str | None:
        return filing.VIA_HOST if login == standing.host else None

    title = _title(request)
    request_id = filing.file(
        request.kind,
        title,
        request.text,
        origin=request.origin or ORIGIN_SCENARIO,
        facts=request.facts,
        subject_key=request.subject,
        target=target(request.sender, filed_at, "filed", seeded=True),
    )
    folded = Request(
        id=request_id,
        kind=request.kind,
        title=title,
        text=request.text,
        sender=request.sender,
        filed_at=filed_at,
        origin=request.origin or ORIGIN_SCENARIO,
        facts=MappingProxyType(dict(request.facts)),
        subject_key=request.subject,
        client_token=None,
        state=STATE_OPEN,
        cause=None,
        closed_by=None,
        closed_at=None,
        close_text=None,
        thread=(),
        seeded=True,
    )
    last = filed_at
    for position, (message, at) in enumerate(messages):
        filing.reply(
            folded,
            message.text,
            via=via(message.author),
            target=target(message.author, at, f"reply/{position}"),
        )
        last = max(last, at)

    outcome = request.outcome
    if outcome is None or standing.host is None:
        return request_id
    at = (
        resolve_relative_timestamp(outcome.when, anchor)
        if outcome.when is not None
        else last + _OUTCOME_GAP
    )
    filing.close_by_host(
        folded,
        outcome.state,
        outcome.reason if outcome.reason is not None else outcome.note,
        target=target(standing.host, at, _CLOSED_EVENT),
    )
    return request_id


def seed_scenario_requests(
    config: Mapping[str, Any],
    project_dir: Path | str,
    active: Sequence[str],
    anchor: datetime,
) -> list[str]:
    """Write the ``requests`` of every scenario in *active*; never raise.

    Does nothing unless Requests are on (``requests.enabled``) and the roster
    renders a terminal. Each request is checked whole and skipped, with one log
    line, when it cannot be seeded; a request whose writing fails part-way is
    logged and the next is tried.

    Args:
        config: The deployment's loaded config, its ``deployment`` block
            stamped by the build (host identity, request standing).
        project_dir: The deployment repo root; spools are under ``var/spool``.
        active: The activated scenario set, in order.
        anchor: The persisted scenario anchor; must be timezone-aware.

    Returns:
        The ids of the requests written whole, in scenario and block order.
    """
    from osprey.agent_record.identities import terminal_identities
    from osprey.requests.config import requests_enabled

    written: list[str] = []
    try:
        if not requests_enabled(config) or not terminal_identities(config):
            return written
        if anchor.tzinfo is None or anchor.utcoffset() is None:
            raise ValueError(f"the scenario anchor must be timezone-aware, got {anchor!r}")
        from osprey.simulation.apply import view_scenarios
        from osprey_facility.scenario_requests import parse_requests

        project_dir = Path(project_dir)
        scenarios = view_scenarios(project_dir) or {}
        standing = _Standing.of(config)
        provisioned: dict[str, Path] = {}
        for name in active:
            raw = (scenarios.get(name) or {}).get("requests")
            if not raw:
                continue
            try:
                requests = parse_requests(raw, prefix=f"{name}.requests")
            except ValueError as e:
                logger.warning("Scenario %s: requests not seeded: %s", name, e)
                continue
            for index, request in enumerate(requests):
                where = f"{name}.requests[{index}]"
                why = _refusal(request, standing)
                if why is not None:
                    logger.warning("Request %s (%r) not seeded: %s", where, request.title, why)
                    continue
                try:
                    written.append(
                        _seed_one(name, index, request, anchor, project_dir, standing, provisioned)
                    )
                except (OSError, ValueError, RequestRefused, RequestNotWritten) as e:
                    logger.warning(
                        "Request %s (%r) not seeded: %s: %s",
                        where,
                        request.title,
                        type(e).__name__,
                        e,
                    )
    except Exception as e:
        logger.warning("Scenario requests not seeded: %s: %s", type(e).__name__, e)
    return written
