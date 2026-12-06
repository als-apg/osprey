"""MCP tool: request_file.

Files a request for the person in this session: something the agent could not
do itself and a person on the deployment's side has to (access, machine data,
an environment change, a problem it hit). It files exactly one thing; it cannot
reply to a request, close or withdraw one, or post a Notice. It attaches no
session: only the terminal's filing form shows the attach line, so only it
attaches (D10).

Bounds:
    * Registered only where the render offers it
      (:func:`osprey.registry.mcp.request_tool_offered`): Requests are on and
      the build knows a person can be behind the login.
    * Standing comes from the record (D5). The record's ``requests_list`` for
      this login is read first, and a login it says no person is behind files
      nothing.
    * The input is bounded so that a prompt can show all of it (D20): a title
      and a text with length caps, an optional subject key, and facts as a
      short flat list of name and scalar value. Anything larger is refused,
      never cut.
    * A Machine data request about a value the limits exclude names the
      channel as ``subject_key`` and the asked value as the fact
      ``attempted_value``, a finite number: the names a refused write's offer
      uses (:mod:`osprey.requests.origins`), and what a limit change is
      prepared from (D31). One without ``attempted_value`` (a channel to add to
      the limits) is filed as it is.
    * Such a request is classified at filing (D8): the built limits this
      process's config names (:func:`built_limits`) are asked, through
      :func:`osprey.requests.submit.classify_limit`, whether a change to them
      can lift the refusal of that value. The channel and the classification
      are filed as the facts ``channel`` and ``violation_type``, the names a
      refused write's offer uses, so the request is checkable at a start
      exactly when the limits refuse the value in a way a start can find
      lifted. A value the limits admit, or no limits file, files no
      ``violation_type``; nothing closes that request on its own. A
      ``violation_type`` the agent passes is never filed: the classification
      is the server's.
    * Write access on the person's own login is an ``access`` request with
      ``subject_key`` :data:`WRITE_ACCESS` and no facts: the same request a
      refused write and the filing form file, which a start closes once the
      sender's roster tier writes
      (:data:`osprey.requests.state.SUBJECT_WRITE_ACCESS`). One carrying facts
      (a channel, a value, a tier) is refused, never filed with them. Its
      title is the server's, ``Write access for login <login>``; a title the
      agent passes for it is not filed.
    * A person confirms every call (D20). The approval hook puts the call's
      whole input to the person and stamps the answer; the tool recomputes the
      digest over the input it received and files nothing unless the stamp for
      this call names a person and that digest (:func:`confirmation_refusal`).
      The caps below are the hook prompt's limits over the widest escape
      (``osprey_prompt_render.REQUEST_INPUT_CAPS``), so a call within them is
      shown whole.
    * The request is filed through :func:`osprey.requests.submit.submit`, under
      this process's acting identity (its spool), with origin ``agent``; an
      open request of the same kind and subject key is answered instead of a
      second filing.

Contract:
    * Returns JSON ``{request_id, kind, title, state, duplicate, say}`` once
      the record shows the request. ``say`` is what the agent tells the
      person (:func:`say_line`): what was filed, or that the same request was
      already open, and what closes it, the record's
      :func:`osprey.requests.state.checkable` read per kind (:func:`closes_line`).
    * Write access for a login that already writes is refused
      (``already_writes``), never filed: a start would close it at once. The
      tier is the one this terminal's render gives its login
      (:func:`osprey.requests.submit.roster_writes`).
    * A request that does not show in the record within the read-back bound is
      an error the agent must relay: the person is told it was not confirmed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
from typing import Any

from fastmcp.exceptions import ToolError

from osprey.agent_record.client import RecordClient
from osprey.mcp_server.approval_record import Refusal
from osprey.mcp_server.errors import make_error
from osprey.requests import submit
from osprey.requests.errors import REASON_ALREADY_WRITES, RequestNotWritten, RequestRefused
from osprey.requests.state import (
    CHECK_CANOPY,
    CHECK_START,
    FACT_ASKED_VALUE,
    FACT_CHANNEL,
    FACT_VIOLATION,
    KIND_ACCESS,
    KIND_MACHINE_DATA,
    KIND_NOTICE,
    KINDS,
    SUBJECT_WRITE_ACCESS,
)

logger = logging.getLogger("osprey.mcp_server.tools.request_file")

#: The registered name of the tool.
TOOL_NAME = "request_file"

#: The origin every request this tool files carries.
ORIGIN_AGENT = "agent"

#: The kinds the agent may file: every kind but a Notice, which a receiver posts.
AGENT_KINDS: tuple[str, ...] = tuple(kind for kind in KINDS if kind != KIND_NOTICE)

#: The input caps, restated from the approval prompt's ``REQUEST_INPUT_CAPS``
#: (a hook script this package cannot import);
#: ``tests/hooks/test_request_tool_confirmation.py`` pins them equal.
MAX_TITLE = 200
MAX_TEXT = 4_000
MAX_SUBJECT_KEY = 200
MAX_FACTS = 12
MAX_FACT_NAME = 40
MAX_FACT_VALUE = 200

_FACT_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")

#: The fact a Machine data request names the asked value by, as a refused
#: write's offer spells it (``osprey.requests.origins``).
ATTEMPTED_VALUE_FACT = FACT_ASKED_VALUE

#: The subject key of an ``access`` request for write access on this login.
WRITE_ACCESS = SUBJECT_WRITE_ACCESS

#: What closes a filed request, said to the person: by kind for a request a
#: start checks, else by what checks it; ``None`` is a receiver's close.
CLOSES_BY_START: dict[str, str] = {
    KIND_ACCESS: (
        "It closes on its own at the next deployment start that gives this login write access."
    ),
    KIND_MACHINE_DATA: (
        "It closes on its own at the next deployment start whose limits admit the asked value."
    ),
}
CLOSES_BY_REVIEW = "It closes when the host reviews the share."
CLOSES_BY_RECEIVER = "A deployment admin closes it with a note."

#: Each kind as the Requests dialog names it.
KIND_WORDS: dict[str, str] = {
    "publish": "Publish",
    "access": "Access",
    "machine_data": "Machine data",
    "environment": "Environment",
    "problem": "Problem",
    "agent": "Agent",
}

#: The approved field that binds the call to the input its prompt showed,
#: and every input field it is computed over (``osprey.registry.mcp``).
CONFIRM_FIELD = "approved_request_sha256"
CONFIRM_OVER: tuple[str, ...] = ("kind", "title", "text", "subject_key", "facts")

_RELAY = "Tell the person the request was not filed, and why."


def record_client() -> RecordClient:
    """The record client this process's environment configures, resolved per call."""
    return RecordClient.from_env(os.environ)


def spool_dir():
    """The acting identity's spool: the login the request is filed for."""
    from osprey.agent_record.writer import spool_dir as acting_spool

    return acting_spool()


def built_limits(
    config_lookup: Any = None, config_path: str | None = None
) -> dict[str, Any] | None:
    """The built limits by channel address, or ``None`` when there are none to ask (D8).

    Read through the one loader every surface uses
    (:meth:`~osprey_connectors.control_system.LimitsValidator.load_configured_database`),
    from the config this process runs under unless *config_lookup* names
    another. No configured limits file, an unreadable one, or no config at all
    is ``None``: a request filed then is classified as not liftable, never
    refused.
    """
    from osprey_connectors.control_system import LimitsValidator

    try:
        loaded, reason = LimitsValidator.load_configured_database(
            config_lookup=config_lookup, config_path=config_path
        )
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        logger.info("request_file: no config to read the limits from (%s)", exc)
        return None
    if loaded is None:
        logger.info("request_file: no built limits to classify against (%s)", reason)
        return None
    return dict(loaded[0])


# ---------------------------------------------------------------------------
# Input bounds
# ---------------------------------------------------------------------------


def _refuse(message: str, suggestion: str, **details: Any) -> None:
    make_error("invalid_input", message, [suggestion], details=details or None)


def _checked_text(name: str, value: Any, cap: int, *, required: bool) -> str:
    if not isinstance(value, str):
        _refuse(f"{name} must be text.", f"Pass {name} as a string.", field=name)
    value = value.strip()
    if required and not value:
        _refuse(f"{name} is empty.", f"Give the request a {name}.", field=name)
    if len(value) > cap:
        _refuse(
            f"{name} is {len(value)} characters; at most {cap} are allowed.",
            f"Shorten {name} to {cap} characters or fewer; nothing is cut for you.",
            field=name,
            limit=cap,
        )
    return str(value)


def _checked_facts(facts: Any) -> dict[str, Any]:
    if facts is None:
        return {}
    if not isinstance(facts, dict):
        _refuse("facts must be a flat mapping of name to value.", "Pass facts as an object.")
    if len(facts) > MAX_FACTS:
        _refuse(
            f"{len(facts)} facts; at most {MAX_FACTS} are allowed.",
            f"Keep the {MAX_FACTS} facts that matter most.",
            field="facts",
            limit=MAX_FACTS,
        )
    checked: dict[str, Any] = {}
    for name, value in facts.items():
        if not isinstance(name, str) or len(name) > MAX_FACT_NAME or not _FACT_NAME.match(name):
            _refuse(
                f"Fact name {name!r} is not a short lowercase name.",
                f"Name facts with lowercase letters, digits and underscores, "
                f"at most {MAX_FACT_NAME} characters.",
                field="facts",
            )
        if value is None or isinstance(value, bool):
            pass
        elif isinstance(value, int):
            if len(str(value)) > MAX_FACT_VALUE:
                _refuse(
                    f"Fact {name!r} is longer than {MAX_FACT_VALUE} characters.",
                    "Pass a shorter number, or put the detail in the text.",
                    field="facts",
                    limit=MAX_FACT_VALUE,
                )
        elif isinstance(value, float):
            if not math.isfinite(value):
                _refuse(f"Fact {name!r} is not a finite number.", "Pass a finite number.")
        elif isinstance(value, str):
            if len(value) > MAX_FACT_VALUE:
                _refuse(
                    f"Fact {name!r} is {len(value)} characters; at most "
                    f"{MAX_FACT_VALUE} are allowed.",
                    "Shorten the value, or put the detail in the text.",
                    field="facts",
                    limit=MAX_FACT_VALUE,
                )
        else:
            _refuse(
                f"Fact {name!r} is not a single value.",
                "Facts are flat: each value is text, a number, true/false or null.",
                field="facts",
            )
        checked[name] = value
    return checked


def _checked_machine_data(facts: dict[str, Any], subject_key: str | None) -> None:
    """A Machine data request with an asked value names it as a number, for one channel."""
    if ATTEMPTED_VALUE_FACT not in facts:
        return
    value = facts[ATTEMPTED_VALUE_FACT]
    if isinstance(value, bool) or not isinstance(value, int | float):
        _refuse(
            f"Fact {ATTEMPTED_VALUE_FACT!r} is not a number.",
            f"Pass {ATTEMPTED_VALUE_FACT} as a number, not text, e.g. 14.5.",
            field="facts",
        )
    if subject_key is None:
        _refuse(
            f"A machine_data request with {ATTEMPTED_VALUE_FACT} names no channel.",
            "Pass the channel address as subject_key.",
            field="subject_key",
        )


def _classified(facts: dict[str, Any], subject_key: str | None) -> dict[str, Any]:
    """The facts a Machine data request is filed with, classified against the limits (D8).

    The caller's ``violation_type`` is dropped. With an asked value, the
    channel is filed as the fact ``channel`` and the built limits'
    classification, when they refuse the value liftably, as ``violation_type``.
    """
    filed = {name: value for name, value in facts.items() if name != FACT_VIOLATION}
    if ATTEMPTED_VALUE_FACT not in filed or subject_key is None:
        return filed
    filed[FACT_CHANNEL] = subject_key
    violation = submit.classify_limit(built_limits(), subject_key, filed[ATTEMPTED_VALUE_FACT])
    if violation is not None:
        filed[FACT_VIOLATION] = violation
    return filed


def _checked_write_access(facts: dict[str, Any]) -> None:
    """Write access is asked for by its subject alone; it carries no facts."""
    if facts:
        _refuse(
            "A write access request carries no facts.",
            "Call request_file again with kind access, subject_key write_access, no "
            "facts, and what the person needs write access for in the text.",
            field="facts",
        )


def closes_line(request: Any) -> str:
    """The sentence of what closes *request* (the record's JSON), for the person."""
    check = request.get("checkable")
    if check == CHECK_START:
        return CLOSES_BY_START.get(str(request.get("kind")), CLOSES_BY_RECEIVER)
    if check == CHECK_CANOPY:
        return CLOSES_BY_REVIEW
    return CLOSES_BY_RECEIVER


def say_line(request: Any, *, duplicate: bool) -> str:
    """What the agent tells the person: what was filed and what closes it."""
    kind = KIND_WORDS.get(str(request.get("kind")), str(request.get("kind")))
    title = request.get("title") or ""
    if duplicate:
        filed = f'Your {kind} request "{title}" was already open, so no second one was filed.'
    else:
        filed = f'Filed your {kind} request "{title}".'
    return f"{filed} {closes_line(request)}"


def _checked_kind(kind: Any) -> str:
    if kind == KIND_NOTICE:
        make_error(
            "not_permitted",
            "The agent cannot post a Notice; a receiver posts Notices.",
            [f"File one of: {', '.join(AGENT_KINDS)}."],
        )
    if kind not in AGENT_KINDS:
        _refuse(
            f"Unknown kind {kind!r}.",
            f"Use one of: {', '.join(AGENT_KINDS)}.",
            field="kind",
        )
    return str(kind)


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


def confirmation_refusal(arguments: dict[str, Any]) -> Refusal | None:
    """Why the call with *arguments* is not confirmed by a person, or ``None``.

    The digest is computed over the input exactly as received, before any
    check or trim, so it equals the one the prompt was bound to only when the
    call files what the person was shown.
    """
    from osprey.apps.sdk import input_digest
    from osprey.mcp_server.approval_record import require_confirm_record
    from osprey.registry.mcp import REQUEST_TOOL_FULL_NAME

    try:
        digest = input_digest(arguments, CONFIRM_OVER)
    except (TypeError, ValueError):
        digest = ""
    return require_confirm_record(REQUEST_TOOL_FULL_NAME, {CONFIRM_FIELD: digest})


def _file(
    kind: str,
    title: str,
    text: str,
    facts: dict[str, Any],
    subject_key: str | None,
) -> submit.Sent:
    """The send sequence, blocking: the login's standing is read before anything is filed.

    A Machine data request is classified here, after the input was confirmed,
    so the limits are read only for a call that files.
    """
    if kind == KIND_MACHINE_DATA:
        facts = _classified(facts, subject_key)
    return submit.submit(
        record_client(),
        spool_dir=spool_dir(),
        kind=kind,
        title=title,
        text=text,
        origin=ORIGIN_AGENT,
        facts=facts,
        subject_key=subject_key,
        config=rendered_config(),
    )


def rendered_config() -> Any:
    """This process's rendered config, read as the terminal's routes read theirs.

    The file is the one every lookup here resolves (``CONFIG_FILE``, else the
    project's render); it is parsed by
    :func:`osprey.interfaces.web_terminal.config_view.rendered_config`, the
    reader behind the routes' render, so :func:`osprey.requests.submit.roster_writes`
    answers the same here as on a direct filing. ``get_full_configuration()`` is
    not that render: it is the framework's projection (models, services,
    execution) and carries no ``control_system`` or ``modules`` section.
    ``None`` or ``UNREADABLE`` when it cannot be read.
    """
    try:
        from osprey.interfaces.web_terminal.config_view import rendered_config as read_render
        from osprey_connectors.config import get_config_builder

        return read_render(get_config_builder().config_path)
    except Exception:  # an unreadable render is a login that does not write
        logger.debug("The rendered config could not be read", exc_info=True)
        return None


async def request_file(
    kind: str,
    title: str = "",
    text: str = "",
    facts: dict[str, str | int | float | bool | None] | None = None,
    subject_key: str | None = None,
    approved_request_sha256: str | None = None,
) -> str:
    """File a request for the person in this session.

    Use it when something must be done by a person on the deployment's side and
    you cannot do it yourself: access to a system, a channel's machine data, an
    environment change, a problem you hit, or anything else for the agent's
    maintainers. The person is shown every field before it is filed. The
    request stays open until it is closed; you cannot reply to it, close it,
    withdraw it, or post a Notice, and no session is attached to it.

    For write access on this login (the person's tier does not write), file
    kind access with subject_key "write_access", no facts and no title (the
    server names it by the login), and in the text what the person needs it
    for, in their words.
    It asks for write access, not for one value: never put a channel, a value
    or a tier in it. A start that gives this login write access closes it. A
    login that already writes cannot ask for it: the call is refused.

    For machine_data about a value the limits exclude, pass the channel as
    subject_key and the asked value as the fact ``attempted_value``, a number
    (not text); an ``attempted_value`` without a subject_key is refused. The
    server checks that value against the built limits: when they refuse it,
    the next start that admits it closes the request on its own. A
    machine_data request with no asked value, such as a channel to add to the
    limits, needs neither, and a receiver closes it.

    Args:
        kind: One of publish, access, machine_data, environment, problem, agent.
        title: One line naming what is needed (at most 200 characters). Not
            needed for write access: the server titles it.
        text: What you were trying to do and why it needs a person (at most
            4000 characters).
        facts: At most 12 facts of what you were trying to do, each a name
            and one value (text up to 200 characters, a number, true/false or
            null). A fact name is lowercase letters, digits and underscores,
            starting with a letter, at most 40 characters: ``attempted_value``,
            never ``Attempted Value``. Larger input is refused, never cut.
        subject_key: What the request is about, when it has one: the channel
            address, for machine_data; "write_access" for write access on this
            login. An open request of the same kind and subject is answered
            instead of a second one.

        approved_request_sha256: Set by the confirmation prompt; leave it out.

    Returns:
        JSON with request_id, kind, title, state, duplicate and say. say
        tells the person what was filed and what closes it: a deployment start
        on its own, or a receiver closes it with a note. Tell the person that
        in your words; the other fields are for you.
    """
    received = {
        "kind": kind,
        "title": title,
        "text": text,
        "subject_key": subject_key,
        "facts": facts,
    }
    del approved_request_sha256  # the stamp, not the call, holds what was confirmed
    kind = _checked_kind(kind)
    if subject_key is not None:
        subject_key = _checked_text("subject_key", subject_key, MAX_SUBJECT_KEY, required=False)
        subject_key = subject_key or None
    write_access = kind == KIND_ACCESS and subject_key == WRITE_ACCESS
    title = _checked_text("title", title, MAX_TITLE, required=not write_access)
    text = _checked_text("text", text, MAX_TEXT, required=False)
    checked_facts = _checked_facts(facts)
    if kind == KIND_MACHINE_DATA:
        _checked_machine_data(checked_facts, subject_key)
    if write_access:
        _checked_write_access(checked_facts)
    refusal = confirmation_refusal(received)
    if refusal is not None:
        make_error(
            "not_confirmed_by_person",
            f"The request was not filed: {refusal.message}",
            [
                "Call request_file again so the person is asked; a request is filed "
                "only after they confirm it.",
            ],
            details={"reason": refusal.error_type},
        )

    try:
        sent = await asyncio.to_thread(_file, kind, title, text, checked_facts, subject_key)
    except ToolError:
        raise
    except submit.NotAPerson:
        make_error(
            "not_a_person",
            "No person is signed in behind this login, so there is nobody to file a request for.",
            ["Say that requests can only be filed from a person's own terminal."],
        )
    except submit.RecordUnavailable as exc:
        make_error(
            "record_unavailable",
            f"The record cannot be reached, so the request was not filed ({exc}).",
            [_RELAY, "It can be filed again once the record answers."],
        )
    except RequestRefused as exc:
        if exc.reason == REASON_ALREADY_WRITES:
            make_error(
                "already_writes",
                "This login already writes, so no write access request was filed.",
                [
                    "Tell the person this login already writes; a write that is refused "
                    "is refused for another reason, and that refusal says which.",
                ],
            )
        make_error("refused", f"The request was refused: {exc}.", [_RELAY])
    except RequestNotWritten as exc:
        make_error("not_written", f"The request was not written ({exc}).", [_RELAY])
    except submit.NotConfirmed as exc:
        make_error(
            "not_confirmed",
            f"The request was written but did not show in the record, so it is not "
            f"confirmed as filed (id {exc.request_id}).",
            [
                "Tell the person the request is not confirmed: it may still appear in "
                "their Requests, or they can file it themselves.",
            ],
            details={"request_id": exc.request_id},
        )
    except Exception as exc:
        logger.exception("request_file failed")
        make_error("internal_error", f"Failed to file the request: {exc}", [_RELAY])

    request = sent.request
    return json.dumps(
        {
            "request_id": request.get("id"),
            "kind": request.get("kind"),
            "title": request.get("title"),
            "state": request.get("state"),
            "duplicate": sent.duplicate,
            "say": say_line(request, duplicate=sent.duplicate),
        }
    )


def register(server: Any) -> None:
    """Add ``request_file`` to *server*; nothing else is touched."""
    server.tool(request_file, name=TOOL_NAME)
