"""The requester's settings-changes routes: this login's tray and its sent requests.

Every path is under ``/api/settings-changes/``:

- ``POST /draft-line`` stages one line in the login's tray (handle, new value and
  optional reason in the body). It is the one judged write of the tray, served
  to the page's stage action and to the draft tool alike: the line is judged
  against the login's render, its marks are computed here and returned, and a
  value equal to the one the person first saw removes the line. A reason is
  never required. Every write broadcasts a :data:`REFRESH_FRAME` frame.
- ``GET /draftable`` lists the rows this login may propose (handle, label,
  type, allowed values, current value), built by the page's own payload
  functions.
- ``GET /draft`` lists the tray; ``DELETE /draft/{line_id}`` drops one line.
  Every list of lines serves an instruction text's line as its line-by-line
  diff and a few words of its size, never the two whole texts.
- ``POST /send`` sends the tray: every line is judged again and records its
  source fact and the verdict it was sent with; a line without a reason is
  sent as it is.
- ``POST /withdraw`` withdraws one sent line; ``GET /mine`` lists the login's
  sent requests with each line's state; ``POST /clear-finished`` removes the
  finished lines.

The admin login's routes are under ``/api/settings-changes/admin/``, each behind
:func:`~osprey.interfaces.web_terminal.routes.admin_gate._require_config_panel`
first and refused to a write the gate admitted on the panel token:

- ``GET /admin/incoming`` lists every login's sent requests, each line with its
  state, who drafted it, the name to type when
  accepting it needs one, whether accept all skips it, and why it cannot be
  accepted when it cannot.
- ``POST /admin/accept`` accepts one sent line: judged with
  :func:`~osprey.settings_changes.judge.judge_at_accept` (what its sender's
  render said, never this render), a strict line only with its name typed, a
  deployment-scoped line checked against this render's base (a moved base is
  answered with the base and the recomputed marks, and accepted only once the
  admin confirms that base), and never a second accepted line on one setting.
  The decision records the base fact and the recomputed marks.
- ``POST /admin/decline`` declines one sent line, with an optional reason.
- ``POST /admin/accept-all`` accepts every sent line accept would accept
  without a typed name or a confirmation, leaving the lines whose marks are in
  ``change_rules.accept_all_skips`` and every text line; it names each line it
  left, with its marks.
- ``POST /admin/send-and-accept`` takes one line of the admin's own tray
  straight to accepted, with the same typed name, conflict key
  and base check, judged with the full
  :func:`~osprey.settings_changes.judge.judge_change` against this render.
- ``POST /admin/preview`` answers, for the named lines, the file each lands
  in, whether it is added or replaced, the base on the forge, whether that
  base moved and the marks recomputed against it.
- ``POST /admin/prepare`` opens one pull request for the named accepted lines.
  Lines left ``preparing`` past the stale threshold are resolved first, each
  group through the branch its decisions record; then the selection moves
  ``accepted → preparing`` (a compare-and-set recording the branch and
  ``preparing_since``) before the service is called, and lands
  ``in_pull_request`` with its URL, back in ``accepted`` when nothing was
  opened, or back in ``sent`` (its decision void) when the base moved.

The pull request service is the ``change-proposals`` panel the deployment
declares in admin renders, reached through the proxy's panel resolution with
the credentials the proxy injects for it. When it is configured, accept,
accept all and send-and-accept check every line against the forge's base
through its preview instead of this render's; a moved line is answered with
that base and its recomputed marks and accepted only once confirmed. A service
that is not declared, or answers that it is not set up, counts as none: the
accept routes check against this render, and preview and prepare answer the
one "not set up" sentence. A service that is set up but does not answer
refuses the accept, and nothing is recorded.

Exactly two pairs are in ``web_auth.PANEL_TIER_ROUTES``: ``POST /draft-line``
and ``GET /draftable``, the draft tool's only ways in. Every other route here
is operator tier, so the panel token reaches no send, withdraw, list or delete.

The sender is always the terminal's own login (``app.state.terminal_user``),
never a body field. Who drafted a line comes from the admission credential: a
write the gate admitted on the panel token is the assistant's, any other is the
person's, and the store keeps a line the assistant touched marked so. Every
route refuses with one sentence when this terminal has no tray, and every
refusal is one sentence that names no setting key, file or tool.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import logging
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from osprey.interfaces.change_proposals import (
    NOT_SET_UP_STATUS,
    PREPARE_BUDGET_S,
    PREVIEW_ROUTE,
    PROPOSALS_ROUTE,
    SERVICE_NAME,
)
from osprey.interfaces.change_proposals.prepare import text_diff
from osprey.interfaces.common_middleware import PANEL_ADMISSION_STATE_KEY
from osprey.interfaces.web_terminal.door_service import (
    Answer,
    NoService,
    Unreachable,
    call_door_service,
)
from osprey.interfaces.web_terminal.routes.admin_gate import _require_config_panel
from osprey.interfaces.web_terminal.settings_page import payload
from osprey.interfaces.web_terminal.settings_page.payload import SecretValueRefused
from osprey.interfaces.web_terminal.settings_page.render_reader import (
    RenderFacts,
    change_facts,
    lookup,
    read_render,
)
from osprey.settings_changes.handles import (
    LIMITS,
    WATCHDOG,
    BaseSource,
    FileKind,
    base_source_of,
    handle_of,
    text_handle_of,
)
from osprey.settings_changes.judge import (
    LIMITS_MODE,
    ChangeFacts,
    Refusal,
    conflict_key,
    judge_at_accept,
    judge_change,
    left_by_accept_all,
    needs_typed_name,
    refusal_of_verdict,
    verdict_of,
)
from osprey.settings_changes.line_words import (
    LineWords,
    line_words,
    text_target,
    typed_matches,
)
from osprey.settings_changes.marks import (
    MarkContext,
    handle_fields,
    mark_of,
    mark_of_limit,
)
from osprey.settings_changes.model import (
    UNCHECKED,
    ChangeModelError,
    DecisionState,
    DraftedBy,
    Line,
    RequesterState,
    dump_request,
    line_hash,
    pull_request_url,
)
from osprey.settings_changes.model import Request as Request_
from osprey.settings_changes.store import (
    Filed,
    RequestStore,
    Side,
    StoreError,
    StoreRefused,
    admins_from,
    store_root,
    tray_available,
)
from osprey.settings_registry import CHANGE_MARKS, Scope, registry
from osprey_connectors.types import LIMITS_MODE_EXCLUSIVE

__all__ = ["PREFIX", "REFRESH_FRAME", "router"]

logger = logging.getLogger(__name__)

router = APIRouter()

#: The path prefix of every route here.
PREFIX: Final = "/api/settings-changes"

#: The broadcast frame type sent after every write to a tray.
REFRESH_FRAME: Final = "settings_changes"

#: The sentence for each store refusal; none names a key, file or tool.
_STORE_SENTENCES: Final[Mapping[str, str]] = {
    "empty": "There is nothing to send.",
    "not_found": "That change is not among your requests.",
    "decided": "That change has been decided and can no longer be withdrawn.",
    "conflict": "That change moved on meanwhile; reload and try again.",
    "bad_move": "That change is no longer in a state that allows this.",
}
_NOT_YOURS: Final = "That change is not one of yours."
_UNREADABLE: Final = "Your proposed changes could not be read."
_HIDDEN_VALUE: Final = "This setting holds a secret and cannot be proposed here."
_NOT_ADMIN: Final = "Only the admin login may decide proposed changes."
_ASSISTANT_REFUSED: Final = "Only the admin, not the assistant, may decide proposed changes."
_TYPE_NAME: Final = "Type the setting's name to accept this change."
_CONFLICT: Final = (
    "Another accepted change already sets this; decline one of them before accepting this one."
)
_MOVED: Final = (
    "This setting changed since the request; check the value it now has and accept again."
)

#: The decision states in which a line holds its setting (no second may join it).
_HOLDING: Final = frozenset({DecisionState.ACCEPTED, DecisionState.PREPARING})

_UNREACHABLE: Final = (
    "The pull request service did not answer, so nothing was decided; try again shortly."
)
_UNCHECKABLE: Final = "The pull request service could not check these changes; nothing was decided."
_NOTHING_NAMED: Final = "Choose at least one accepted change."
_NOT_ACCEPTED: Final = "Only accepted changes can be prepared; reload and choose again."
_NOT_PREPARED: Final = "The pull request could not be prepared; the changes are accepted again."
#: The sentence for each kind of preparation the service refuses with no line verdict.
_PREPARE_REFUSED: Final[Mapping[str, str]] = {
    "machine_limits": (
        "Channel limits are kept in the machine repository, so a limits change is made "
        "there; the changes are accepted again."
    ),
    "build_refused": "The build refuses these changes; the changes are accepted again.",
    "refused": "A change could not be written; the changes are accepted again.",
    "timed_out": "Preparing the pull request took too long; the changes are accepted again.",
}
_BAD_LINK: Final = (
    "The pull request service answered without a web address for the pull request; "
    "the changes are accepted again."
)
_STILL_PREPARING: Final = (
    "The pull request is still being prepared; reload in a few minutes to see it."
)
_PREPARE_MOVED: Final = (
    "A setting changed since it was accepted; those changes are back in the incoming "
    "list to accept again, and nothing was prepared."
)

#: The prefix of every branch a preparation records.
BRANCH_PREFIX: Final = "settings-changes/"

#: How long one ``/proposals`` call may take, past the service's own budget.
_CALL_TIMEOUT: Final = httpx.Timeout(PREPARE_BUDGET_S + 10.0, connect=5.0)

#: How old ``preparing_since`` must be before another prepare takes the group
#: over: past any call this or another tab may still have in flight.
STALE_AFTER: Final = timedelta(seconds=PREPARE_BUDGET_S + 30.0)


# -- refusals -------------------------------------------------------------------


def _words() -> dict[str, Any]:
    return payload.change_words()


def _refuse(status: int, sentence: str) -> HTTPException:
    return HTTPException(status_code=status, detail=sentence)


def _fault(refusal: Refusal) -> HTTPException:
    return _refuse(400, _words()["faults"][refusal.fault_id.value])


def _store_refused(exc: StoreRefused) -> HTTPException:
    sentence = _STORE_SENTENCES.get(exc.code)
    if sentence is None:
        return _refuse(403, _NOT_YOURS)
    return _refuse(404 if exc.code == "not_found" else 409, sentence)


@contextlib.contextmanager
def _store_errors() -> Iterator[None]:
    """A store refusal answered with its sentence; an unreadable store with a 500."""
    try:
        yield
    except StoreRefused as exc:
        raise _store_refused(exc) from None
    except StoreError:
        raise _refuse(500, _UNREADABLE) from None


# -- the login, its tray and its render -----------------------------------------


def _login(request: Request) -> str:
    return (getattr(request.app.state, "terminal_user", "") or "").strip()


def _store(request: Request) -> tuple[RequestStore, str]:
    """This terminal's store and login; refused when there is no tray here."""
    login = _login(request)
    if not tray_available(os.environ, login):
        raise _refuse(409, _words()["no_tray"])
    try:
        store = RequestStore(store_root(os.environ), login)
    except StoreRefused:
        raise _refuse(409, _words()["no_tray"]) from None
    return store, login


def _by(request: Request) -> DraftedBy:
    """Who writes: the assistant when the gate admitted the panel token."""
    admitted = getattr(request.state, PANEL_ADMISSION_STATE_KEY, False) is True
    return DraftedBy.ASSISTANT if admitted else DraftedBy.PERSON


def _facts(request: Request) -> RenderFacts:
    return read_render(Path(request.app.state.project_cwd), _login(request))


def _broadcast(request: Request) -> None:
    broadcaster = getattr(request.app.state, "broadcaster", None)
    if broadcaster is None:
        return
    try:
        broadcaster.broadcast({"type": REFRESH_FRAME})
    except Exception:  # a lost refresh frame never fails the write
        logger.warning("settings-changes refresh broadcast failed", exc_info=True)


# -- draftable rows -------------------------------------------------------------


def _changes_in(
    node: Any, label: str | None = None
) -> Iterator[tuple[str | None, Mapping[str, Any]]]:
    """Every row of a payload that carries a ``change`` object, with the row's label."""
    if isinstance(node, Mapping):
        own = node.get("label") or node.get("name") or label
        if isinstance(node.get("change"), Mapping):
            yield own, node
        for key, child in node.items():
            if key != "change":
                yield from _changes_in(child, own if isinstance(own, str) else label)
    elif isinstance(node, list):
        for child in node:
            yield from _changes_in(child, label)


#: The section builders carrying draftable rows, permissions first.
_SECTIONS: Final = ("permissions", "checks", "channel_limits", "assistant")

#: The builder of each page section a config key's family is shown in.
_BUILDER_OF_PAGE: Final = {
    "permissions": "permissions",
    "checks": "checks",
    "channel-limits": "channel_limits",
    "assistant": "assistant",
}


def _sections_of(handle: str) -> tuple[str, ...]:
    """The section builders whose payload can carry ``handle``'s row.

    A handle names its section by its kind; a config key reads its family's
    page, through the map key above it when it has no row of its own. A key
    no section claims is looked for in every section.
    """
    found = handle_of(handle)
    if found is not None:
        if found[0] is LIMITS:
            return ("channel_limits",)
        if found[0] is WATCHDOG:
            return ("checks",)
        return ("assistant",)
    segments = handle.split(".")
    for depth in (len(segments), len(segments) - 1):
        try:
            page = registry().family_of(".".join(segments[:depth])).page
        except KeyError:
            continue
        builder = _BUILDER_OF_PAGE.get(page) if page is not None else None
        return (builder,) if builder is not None else _SECTIONS
    return _SECTIONS


def _sections(
    facts: RenderFacts, login: str, names: Sequence[str] = _SECTIONS
) -> dict[str, dict[str, Any]]:
    """Builder name -> its section payload, for the builders named, in order."""
    return {name: getattr(payload, name)(facts, login=login, environ=os.environ) for name in names}


def _draftable(facts: RenderFacts, login: str) -> dict[str, dict[str, Any]]:
    """Handle -> the row this login may propose, as the page builds it."""
    return _draftable_in(_sections(facts, login), _text_words(facts))


def _draftable_in(
    sections: Mapping[str, dict[str, Any]], texts: TextWords | None = None
) -> dict[str, dict[str, Any]]:
    """Handle -> the row this login may propose, in the sections given.

    With ``texts``, a text row is served under its line words (label,
    readers, section and reach), never under its piece name.
    """
    rows: dict[str, dict[str, Any]] = {}
    for section in sections.values():
        for label, row in _changes_in(section):
            change = row["change"]
            handle = change.get("handle")
            if change.get("may_propose") is True and isinstance(handle, str):
                words = texts(handle) if texts is not None else None
                rows.setdefault(
                    handle,
                    {
                        "handle": handle,
                        "label": label,
                        "type": change.get("type"),
                        "values": change.get("values") or [],
                        "current": change.get("current"),
                        **(words.view() if words is not None else {}),
                    },
                )
    return rows


#: The line words of a handle, ``None`` for a handle that names no text.
TextWords = Callable[[str], LineWords | None]


def _text_words(facts: RenderFacts | None) -> TextWords:
    """The line words of each text handle, from the render's pieces record.

    A handle the record has no row for (another login's own text, a piece this
    render does not place) is worded from OSPREY's catalog.
    """
    rows = (
        {}
        if facts is None
        else {text_target(piece): piece for piece in facts.instructions if piece.kind == "authored"}
    )
    found: dict[str, LineWords | None] = {}

    def of(handle: str) -> LineWords | None:
        if text_handle_of(handle) is None:
            return None
        if handle not in found:
            found[handle] = line_words(handle, rows.get(handle))
        return found[handle]

    return of


def _readable_facts(request: Request) -> RenderFacts | None:
    """This terminal's render facts; ``None`` when the render cannot be read.

    Its readers only decorate lines (their words, their flags); a line still
    prints without them.
    """
    try:
        return _facts(request)
    except Exception:  # a lost decoration never fails the read
        logger.warning("settings-changes render unavailable for line decorations", exc_info=True)
        return None


def _texts_for(request: Request) -> TextWords:
    """This terminal's line words; catalog words alone when the render cannot be read."""
    return _text_words(_readable_facts(request))


def _value_words_in(
    sections: Mapping[str, dict[str, Any]],
) -> dict[str, Callable[[Any], str | None]]:
    """Handle -> the words its row shows for a value, in the sections given.

    A permission row reads its policy in the words the permissions section
    serves for each policy value; any other row has only the word it shows for
    its current value. A value no row has a word for reads ``None``.
    """
    permissions = sections.get("permissions") or {}
    served: Mapping[str, str] = permissions.get("policy_words") or {}

    def policy(value: Any) -> str | None:
        return served.get(value) if isinstance(value, str) else None

    words: dict[str, Callable[[Any], str | None]] = {}
    for _label, found in _changes_in(permissions):
        handle = (found.get("change") or {}).get("handle")
        if isinstance(handle, str):
            words.setdefault(handle, policy)
    for name, section in sections.items():
        if name == "permissions":
            continue
        for _label, found in _changes_in(section):
            change = found.get("change") or {}
            handle, shown = change.get("handle"), found.get("value")
            if isinstance(handle, str) and isinstance(shown, str):
                words.setdefault(handle, _shown_at(change.get("current"), shown))
    return words


def _shown_at(current: Any, shown: str) -> Callable[[Any], str | None]:
    """The words ``shown`` for the value ``current`` and none for any other."""

    def word(value: Any) -> str | None:
        return shown if value == current else None

    return word


def _words_for(request: Request, login: str) -> dict[str, Callable[[Any], str | None]]:
    """This terminal's value words; none when the render cannot be read."""
    try:
        return _value_words_in(_sections(_facts(request), login))
    except Exception:  # the words decorate the lines; raw values still print
        logger.warning("settings-changes value words unavailable", exc_info=True)
        return {}


def _row(
    facts: RenderFacts, login: str, handle: str, sections: Mapping[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """The draftable row of ``handle`` in ``sections``.

    A channel the limits table lacks is looked up by its exact name: a database
    channel, or one single name the database does not have, is a new limits
    entry; a name that makes several channels is no row.
    """
    found = _draftable_in(sections).get(handle)
    if found is not None:
        return found
    target = handle_of(handle)
    if target is None or target[0] is not LIMITS:
        return None
    row = payload.unlisted_channel(facts, target[1], login=login, environ=os.environ)
    change = (row or {}).get("change") or {}
    if row is None or change.get("handle") != handle or change.get("may_propose") is not True:
        return None
    return {"handle": handle, "label": row["name"], "current": change.get("current")}


#: The unknown-channel flag of a handle, ``None`` for any handle but a limits
#: entry of a channel neither the limits table nor the channel database has.
ChannelFlags = Callable[[str], str | None]


def _channel_flags(facts: RenderFacts | None) -> ChannelFlags:
    """Each limits handle's unknown-channel flag over ``facts``; none without a render."""

    def flag(handle: str) -> str | None:
        found = handle_of(handle)
        if facts is None or found is None or found[0] is not LIMITS:
            return None
        row = payload.unlisted_channel(facts, found[1])
        return None if row is None else row["unknown"]

    return flag


# -- marks and facts ------------------------------------------------------------


def _marks(facts: RenderFacts, handle: str, old: Any, new: Any, values: Any) -> list[str]:
    """The server-computed marks of changing ``handle`` from ``old`` to ``new``."""
    found = handle_of(handle)
    if found is None:
        fields = registry().change_fields(handle)
        marks = mark_of(fields, old, new, MarkContext(tuple(values or ())))
    elif found[0] is LIMITS:
        mode = lookup(facts.config, LIMITS_MODE.split("."))
        marks = mark_of_limit(old, new, mode if isinstance(mode, str) else LIMITS_MODE_EXCLUSIVE)
    else:
        marks = mark_of(handle_fields(*found), old, new, MarkContext())
    return [mark for mark in CHANGE_MARKS if mark in marks]


def _source_fact(judged: ChangeFacts, handle: str, current: Any) -> dict[str, Any]:
    """The fact of ``handle``'s base value this login's render records at send.

    An instruction text's fact is the base fact of its ``current``, the piece's
    source from the pieces record: the record's ``source_hash``, by the same
    one function the proposals service applies to the deployment file.
    """
    found = handle_of(handle)
    if found is None:
        return {"value": current, "sources": list(judged.sources.get(handle, ()))}
    if found[0] is LIMITS:
        return {"entry": current}
    if found[0].file is FileKind.AGENT:
        from osprey.cli.templates.claude_code import base_fact

        return {"text": base_fact(current) if isinstance(current, str) else None}
    return {"on": current is True}


def _lines_view(
    request: Request_,
    words: Mapping[str, Callable[[Any], str | None]],
    states: Mapping[str, str] | None = None,
    texts: TextWords | None = None,
    flags: ChannelFlags | None = None,
) -> list[dict[str, Any]]:
    """The request's lines as JSON, each with its state when ``states`` is given.

    Each line carries ``old_word`` and ``new_word``: its values in the words
    the page's row shows, ``None`` where the row has no word for one. An
    instruction text's line carries ``diff`` in place of its ``old`` and
    ``new`` (both ``None``; the bodies stay in the store): the one-column,
    line-by-line change of :func:`~osprey.interfaces.change_proposals.prepare.text_diff`
    summed up in the served ``diff`` words;
    and its line words (``label``, ``readers``, ``section``, ``reach``).
    With ``flags``, a limits line carries ``unknown``: the unknown-channel
    flag of a channel neither the table nor the channel database has, else
    ``None``.
    """
    texts = texts or _text_words(None)
    diff_words = _words()["diff"]
    views = []
    for view, line in zip(dump_request(request)["lines"], request.lines, strict=True):
        if FileKind(line.file_kind) is FileKind.AGENT:
            view["diff"] = text_diff(line.old, line.new, diff_words)
            view["old"] = view["new"] = None
            text = texts(line.handle)
            if text is not None:
                view.update(text.view())
        word = words.get(line.handle)
        view["old_word"] = word(view["old"]) if word is not None else None
        view["new_word"] = (
            word(view["new"]) if word is not None and view["new"] is not None else None
        )
        if flags is not None and FileKind(line.file_kind) is FileKind.LIMITS:
            view["unknown"] = flags(line.handle)
        if states is not None:
            view["state"] = states[line.id]
        views.append(view)
    return views


def _request_view(request: Request_, texts: TextWords) -> dict[str, Any]:
    """A request as JSON; its lines as :func:`_lines_view` serves them.

    An instruction text's bodies stay in the store: its line serves its diff
    and its line words.
    """
    return {**dump_request(request), "lines": _lines_view(request, {}, texts=texts)}


# -- routes ---------------------------------------------------------------------


class DraftLineBody(BaseModel):
    """One line to stage: the page handle, the value proposed, and an optional reason."""

    handle: str
    new: Any
    reason: str = ""


class WithdrawBody(BaseModel):
    """One sent line to withdraw."""

    request_id: str
    line_id: str


@router.get(f"{PREFIX}/draftable")
async def get_draftable(request: Request) -> dict[str, Any]:
    """The rows this login may propose a change to."""
    _, login = _store(request)
    try:
        rows = _draftable(_facts(request), login)
    except SecretValueRefused:
        raise _refuse(500, _HIDDEN_VALUE) from None
    return {"rows": list(rows.values())}


@router.post(f"{PREFIX}/draft-line")
async def post_draft_line(body: DraftLineBody, request: Request) -> dict[str, Any]:
    """Stage one judged line in this login's tray, returned with its marks."""
    store, login = _store(request)
    by = _by(request)
    facts = _facts(request)
    try:
        sections = _sections(facts, login, _sections_of(body.handle))
        row = _row(facts, login, body.handle, sections)
    except SecretValueRefused:
        raise _refuse(500, _HIDDEN_VALUE) from None
    if row is None:
        raise _refuse(400, _words()["faults"]["not_proposable"])
    with _store_errors():
        staged = store.draft(login)
    existing = staged.line(body.handle) if staged is not None else None
    old = existing.old if existing is not None else row["current"]
    if body.new == old:
        removed = store.remove_line(login, body.handle)
        if removed:
            _broadcast(request)
        return {"line": None, "removed": removed}
    try:
        marks = _marks(facts, body.handle, old, body.new, row.get("values"))
        line = Line.draft(
            body.handle, old, body.new, marks=marks, by=by, reason=body.reason.strip()
        )
    except (ChangeModelError, ValueError):
        raise _refuse(400, _words()["faults"]["not_in_domain"]) from None
    refusal = judge_change(registry(), change_facts(facts, login, os.environ), login, line)
    if refusal is not None:
        raise _fault(refusal)
    with _store_errors():
        written = store.put_line(login, line, by=by)
    _broadcast(request)
    if written is None:
        return {"line": None, "removed": True}
    tray = store.draft(login)
    assert tray is not None
    words = _value_words_in(sections)
    view = next(
        v
        for v in _lines_view(tray, words, texts=_text_words(facts), flags=_channel_flags(facts))
        if v["id"] == written.id
    )
    return {"line": view, "removed": False}


@router.get(f"{PREFIX}/draft")
async def get_draft(request: Request) -> dict[str, Any]:
    """This login's tray: its lines, each with its marks."""
    store, login = _store(request)
    with _store_errors():
        staged = store.draft(login)
    if staged is None:
        return {"lines": []}
    facts = _readable_facts(request)
    return {
        "lines": _lines_view(
            staged,
            _words_for(request, login),
            texts=_text_words(facts),
            flags=_channel_flags(facts),
        )
    }


@router.delete(f"{PREFIX}/draft/{{line_id:path}}")
async def delete_draft_line(line_id: str, request: Request) -> dict[str, Any]:
    """Drop one line from this login's tray."""
    store, login = _store(request)
    with _store_errors():
        removed = store.remove_line(login, line_id)
    if not removed:
        raise _refuse(404, _STORE_SENTENCES["not_found"])
    _broadcast(request)
    return {"removed": True}


@router.post(f"{PREFIX}/send")
async def post_send(request: Request) -> dict[str, Any]:
    """Send this login's tray, every line judged again and its base recorded."""
    store, login = _store(request)
    words = _words()
    if not admins_from(os.environ):
        raise _refuse(409, words["no_admin"])
    with _store_errors():
        staged = store.draft(login)
    if staged is None or not staged.lines:
        raise _refuse(409, _STORE_SENTENCES["empty"])
    facts = _facts(request)
    judged = change_facts(facts, login, os.environ)
    try:
        rows = _draftable(facts, login)
    except SecretValueRefused:
        raise _refuse(500, _HIDDEN_VALUE) from None
    recorded = {}
    for line in staged.lines:
        row = rows.get(line.handle)
        current = row["current"] if row is not None else line.old
        refusal = judge_change(registry(), judged, login, line)
        recorded[line.id] = (_source_fact(judged, line.handle, current), verdict_of(refusal))
    with _store_errors():
        sent = store.send(login, facts=recorded)
    _broadcast(request)
    return {"request": _request_view(sent, _text_words(facts))}


@router.post(f"{PREFIX}/withdraw")
async def post_withdraw(body: WithdrawBody, request: Request) -> dict[str, Any]:
    """Withdraw one sent line of this login's; refused once a decision on it holds."""
    store, login = _store(request)
    with _store_errors():
        store.withdraw(login, body.request_id, body.line_id)
    _broadcast(request)
    return {"withdrawn": body.line_id}


def _filed_lines(
    entry: Filed,
    words: Mapping[str, Callable[[Any], str | None]],
    decorate: Callable[[Filed, Line, dict[str, Any]], dict[str, Any]],
    texts: TextWords | None = None,
) -> list[dict[str, Any]]:
    """Each line of a filed request as served, with its state, then *decorate*'s fields."""
    lines = entry.request.lines
    views = _lines_view(
        entry.request, words, {line.id: entry.state(line.id).value for line in lines}, texts
    )
    return [decorate(entry, line, view) for line, view in zip(lines, views, strict=True)]


def _mine_line(entry: Filed, line: Line, view: dict[str, Any]) -> dict[str, Any]:
    """One of the login's lines with its decision: who decided, why, and the pull request."""
    decision = entry.decision(line.id)
    view["decided_by"] = decision.by if decision is not None else None
    view["decision_reason"] = (decision.reason or None) if decision is not None else None
    view["url"] = decision.url if decision is not None else None
    return view


@router.get(f"{PREFIX}/mine")
async def get_mine(request: Request) -> dict[str, Any]:
    """This login's sent requests, oldest first, each line with its state and decision."""
    store, login = _store(request)
    with _store_errors():
        filed = store.mine(login)
    words = _words_for(request, login)
    texts = _texts_for(request)
    return {
        "requests": [
            {
                "id": entry.request.id,
                "created": entry.request.created,
                "lines": _filed_lines(entry, words, _mine_line, texts),
            }
            for entry in filed
        ]
    }


@router.post(f"{PREFIX}/clear-finished")
async def post_clear_finished(request: Request) -> dict[str, Any]:
    """Remove this login's finished lines; how many went."""
    store, login = _store(request)
    with _store_errors():
        removed = store.clear_finished(login)
    if removed:
        _broadcast(request)
    return {"removed": removed}


# -- the admin's routes -----------------------------------------------------------


class AcceptBody(BaseModel):
    """One sent line to accept: its name typed when it is strict, the base confirmed."""

    request_id: str
    line_id: str
    typed_name: str = ""
    base_fact: Any = None


class DeclineBody(BaseModel):
    """One sent line to decline, with an optional reason."""

    request_id: str
    line_id: str
    reason: str = ""


class SendAcceptBody(BaseModel):
    """One line of the admin's own tray to take straight to accepted."""

    line_id: str
    typed_name: str = ""
    base_fact: Any = None


@dataclasses.dataclass(frozen=True, slots=True)
class _Base:
    """What this render says of a line's base: the fact, whether it moved, the marks."""

    fact: Any
    moved: bool
    marks: frozenset[str]


def _admin(request: Request) -> tuple[RequestStore, str]:
    """The admin's store; the gate first, then the panel token and the admin list."""
    _require_config_panel(request)
    if _by(request) is DraftedBy.ASSISTANT:
        raise _refuse(403, _ASSISTANT_REFUSED)
    _, login = _store(request)
    if login not in admins_from(os.environ):
        raise _refuse(403, _NOT_ADMIN)
    return RequestStore(store_root(os.environ), login, admin=True), login


def _incoming(store: RequestStore) -> tuple[Filed, ...]:
    with _store_errors():
        return store.incoming()


def _name_of(handle: str, texts: TextWords | None = None) -> str:
    """The name the admin types to accept a strict line on ``handle``.

    A text line's name is its line words' typed name: the part's plain title
    or opening heading, never its piece name.
    """
    text = (texts or _text_words(None))(handle)
    if text is not None:
        return text.typed_name or text.label
    row = registry().keys.get(handle)
    if row is not None and row.label:
        return row.label
    found = handle_of(handle)
    if found is not None:
        return found[1]
    return handle.rsplit(".", 1)[-1]


def _typed(line: Line, typed: str, texts: TextWords | None = None) -> bool:
    if not needs_typed_name(registry(), line):
        return True
    name = _name_of(line.handle, texts)
    if text_handle_of(line.handle) is not None:
        return typed_matches(typed, name)
    return typed.strip().casefold() == name.casefold()


def _holding(filed: tuple[Filed, ...]) -> set[tuple[str, str]]:
    """The conflict keys of the lines an accepted decision holds."""
    return {
        conflict_key(line, entry.request.sender)
        for entry in filed
        for line in entry.request.lines
        if entry.state(line.id) in _HOLDING
    }


def _fact_value(fact: Any) -> Any:
    """The value part of a base or source fact, without the render's source labels."""
    if not isinstance(fact, Mapping):
        return fact
    return {key: value for key, value in fact.items() if key != "sources"}


def _tier_set(judged: ChangeFacts, handle: str) -> bool:
    sources = judged.sources.get(handle) or ()
    return any(isinstance(source, str) and source.startswith("tiers/") for source in sources)


def _base(facts: RenderFacts, login: str, line: Line, base_of_line: Any) -> _Base:
    """This render's base of ``line``; unchecked where this render cannot say it.

    A per-login line and a profile skill are not checked here; nor is a
    tier-scoped leaf this render's own access level sets, since the admin's
    tier says nothing of the sender's. Every other line compares the value
    this render shows with ``base_of_line``, the base the line was judged on.
    """
    unchecked = _Base(UNCHECKED, False, line.marks)
    if line.file_kind is FileKind.PERSON or base_source_of(line.handle) is BaseSource.FORGE:
        return unchecked
    judged = change_facts(facts, login, os.environ)
    if line.scope is Scope.TIER and _tier_set(judged, line.handle):
        return unchecked
    try:
        row = _row(facts, login, line.handle, _sections(facts, login, _sections_of(line.handle)))
    except SecretValueRefused:
        raise _refuse(500, _HIDDEN_VALUE) from None
    if row is None:
        return unchecked
    fact = _source_fact(judged, line.handle, row["current"])
    moved = _fact_value(fact) != _fact_value(base_of_line)
    try:
        marks = _marks(facts, line.handle, row["current"], line.new, row.get("values"))
    except (ChangeModelError, ValueError):
        marks = sorted(line.marks)
    return _Base(fact, moved, frozenset(marks))


def _moved(base: _Base) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={
            "detail": _MOVED,
            "moved": True,
            "base_fact": base.fact,
            "marks": [mark for mark in CHANGE_MARKS if mark in base.marks],
        },
    )


def _confirmed(base: _Base, confirmed: Any) -> bool:
    return not base.moved or (
        confirmed is not None and _fact_value(confirmed) == _fact_value(base.fact)
    )


def _accept_refusal(
    line: Line,
    sender: str,
    base: _Base,
    held: set[tuple[str, str]],
    typed: str,
    texts: TextWords | None = None,
) -> HTTPException | None:
    """Why ``line``, re-marked by ``base``, may not be accepted now, if it may not."""
    remarked = dataclasses.replace(line, marks=base.marks)
    if not _typed(remarked, typed, texts):
        return _refuse(409, _TYPE_NAME)
    if conflict_key(line, sender) in held:
        return _refuse(409, _CONFLICT)
    return None


def _find(filed: tuple[Filed, ...], request_id: str, line_id: str) -> tuple[Filed, Line]:
    for entry in filed:
        if entry.request.id == request_id:
            line = entry.request.line(line_id)
            if line is not None:
                return entry, line
    raise _refuse(404, _STORE_SENTENCES["not_found"])


def _decide(
    store: RequestStore,
    login: str,
    entry: Filed,
    line: Line,
    to_state: DecisionState,
    **extra: Any,
) -> None:
    with _store_errors():
        store.transition(
            Side.DECISION,
            entry.request.id,
            line.id,
            RequesterState.SENT,
            to_state,
            login,
            sender=entry.request.sender,
            expected_hash=line_hash(line),
            **extra,
        )


# -- the pull request service ------------------------------------------------------


async def _service(
    request: Request,
    method: str,
    path: str,
    payload: Any = None,
    timeout: httpx.Timeout | None = None,
) -> Answer:
    """One call to the pull request service, with the credentials the proxy injects.

    Raises:
        NoService: No service is declared here, or it answers that it is not
            set up (a not-set-up answer carries a sentence, a refusal a code).
        Unreachable: The service is declared but did not answer.
    """
    answer = await call_door_service(request, SERVICE_NAME, method, path, payload, timeout)
    if answer.status == NOT_SET_UP_STATUS and not isinstance(answer.detail, Mapping):
        raise NoService
    return answer


async def _require_service(request: Request) -> None:
    """Refused with the "not set up" sentence unless a set-up service answers."""
    try:
        answer = await _service(request, "GET", "/health")
    except NoService:
        raise _refuse(409, _words()["no_forge"]) from None
    except Unreachable:
        raise _refuse(502, _UNREACHABLE) from None
    if answer.status != 200 or not isinstance(answer.body, Mapping):
        raise _refuse(502, _UNREACHABLE)
    if answer.body.get("forge_configured") is not True:
        raise _refuse(409, _words()["no_forge"])


def _named(refs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {"lines": [{"request_id": request_id, "line": line} for request_id, line in refs]}


async def _preview(
    request: Request, refs: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], dict[str, Any]] | None:
    """The service's preview of ``refs``, by (request id, line id); ``None`` with no service.

    Raises:
        HTTPException: The service is set up but did not answer, or could not
            check the lines; nothing is decided then.
    """
    try:
        answer = await _service(request, "POST", PREVIEW_ROUTE, _named(refs))
    except NoService:
        return None
    except Unreachable:
        raise _refuse(502, _UNREACHABLE) from None
    if answer.status == 502:
        raise _refuse(502, _UNREACHABLE)
    lines = answer.body.get("lines") if isinstance(answer.body, Mapping) else None
    if answer.status != 200 or not isinstance(lines, list):
        raise _refuse(409, _UNCHECKABLE)
    seen: dict[tuple[str, str], dict[str, Any]] = {
        (str(item.get("request_id")), str(item.get("line"))): dict(item)
        for item in lines
        if isinstance(item, Mapping)
    }
    if any(ref not in seen for ref in refs):
        raise _refuse(409, _UNCHECKABLE)
    return seen


def _seen_base(seen: Mapping[str, Any]) -> _Base:
    """The base the service's preview answered for one line."""
    marks = seen.get("marks")
    return _Base(
        seen.get("base"),
        seen.get("moved") is True,
        frozenset(marks if isinstance(marks, list) else ()),
    )


def _seen_refusal(seen: Mapping[str, Any]) -> HTTPException | None:
    """The refusal the forge's base decides for one previewed line, if any."""
    refusal = refusal_of_verdict(seen.get("refusal"))
    return _fault(refusal) if refusal is not None else None


async def _accept_base(
    request: Request,
    request_id: str,
    login: str,
    line: Line,
    base_of_line: Any,
    facts: RenderFacts | None = None,
) -> _Base:
    """The base an accept checks ``line`` on: the forge's, else this render's."""
    seen = await _preview(request, [(request_id, line.id)])
    if seen is None:
        return _base(facts if facts is not None else _facts(request), login, line, base_of_line)
    previewed = seen[(request_id, line.id)]
    if (refused := _seen_refusal(previewed)) is not None:
        raise refused
    return _seen_base(previewed)


def _label_of(handle: Any, texts: TextWords | None = None) -> str:
    """The row label a line on ``handle`` is shown under, never the handle itself.

    A text line is shown under its line words' label, never its piece name.
    """
    if not isinstance(handle, str):
        return ""
    text = (texts or _text_words(None))(handle)
    if text is not None:
        return text.label
    row = registry().keys.get(handle)
    if row is not None and row.label:
        return row.label
    found = handle_of(handle)
    if found is not None:
        kind, name = found
        return payload._watchdog_label(name) if kind.kind == "watchdogs" else name
    return payload.humanize(handle.rsplit(".", 1)[-1])


def _preview_view(seen: Mapping[str, Any], texts: TextWords | None = None) -> dict[str, Any]:
    """One previewed line as the admin's page reads it, under its row label.

    A text line carries its line words (``label``, ``readers``, ``section``,
    ``reach``).
    """
    refusal = refusal_of_verdict(seen.get("refusal"))
    found_marks = seen.get("marks")
    marks = found_marks if isinstance(found_marks, list) else []
    # A line's id is its handle.
    handle = seen.get("line")
    text = (texts or _text_words(None))(handle) if isinstance(handle, str) else None
    return {
        **(text.view() if text is not None else {}),
        "request_id": seen.get("request_id"),
        "label": _label_of(handle, texts),
        "sender": seen.get("sender"),
        "state": seen.get("state"),
        "file": seen.get("file"),
        "change": seen.get("change"),
        "base": seen.get("base"),
        "moved": seen.get("moved") is True,
        "marks": [mark for mark in CHANGE_MARKS if mark in marks],
        "refusal": _words()["faults"][refusal.fault_id.value] if refusal else None,
    }


# -- preparing -------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


def branch_of(refs: Sequence[tuple[str, str]]) -> str:
    """The branch a preparation of ``refs`` records, derived from their ids alone."""
    digest = hashlib.sha256(
        "\n".join(f"{request_id}/{line}" for request_id, line in sorted(refs)).encode()
    ).hexdigest()
    return BRANCH_PREFIX + digest[:16]


def _since(decision: Any) -> datetime | None:
    stamp = getattr(decision, "preparing_since", None)
    try:
        since = datetime.fromisoformat(stamp) if isinstance(stamp, str) else None
    except ValueError:
        return None
    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=UTC)
    return since


_Group = list[tuple[Filed, Line]]


def _stale_groups(filed: tuple[Filed, ...], now: datetime) -> list[_Group]:
    """The ``preparing`` lines no call can still be working on, one group per branch."""
    groups: dict[str, _Group] = {}
    for entry in filed:
        for line in entry.request.lines:
            if entry.state(line.id) is not DecisionState.PREPARING:
                continue
            decision = entry.decision(line.id)
            since = _since(decision)
            # A line with no readable start is past any call that could own it.
            if since is not None and now - since < STALE_AFTER:
                continue
            branch = getattr(decision, "branch", None) or ""
            groups.setdefault(branch, []).append((entry, line))
    return list(groups.values())


def _move(
    store: RequestStore,
    login: str,
    entry: Filed,
    line: Line,
    from_state: DecisionState,
    to_state: DecisionState | RequesterState,
    **extra: Any,
) -> bool:
    """One decision move; ``False`` when the line moved on meanwhile."""
    try:
        store.transition(
            Side.DECISION,
            entry.request.id,
            line.id,
            from_state,
            to_state,
            login,
            sender=entry.request.sender,
            **extra,
        )
    except (StoreRefused, StoreError) as exc:
        logger.warning("settings change %s/%s not moved: %s", entry.request.id, line.id, exc)
        return False
    return True


def _back(store: RequestStore, login: str, group: _Group) -> None:
    for entry, line in group:
        _move(store, login, entry, line, DecisionState.PREPARING, DecisionState.ACCEPTED)


@dataclasses.dataclass(frozen=True, slots=True)
class _Outcome:
    """How one call to open a pull request for a group ended, as recorded."""

    kind: str
    url: str | None = None
    moved: tuple[dict[str, Any], ...] = ()
    sentence: str = _NOT_PREPARED


def _refusal_sentence(detail: Mapping[str, Any]) -> str:
    """The page's sentence for a preparation the service refused with ``detail``.

    A refused line is named by its verdict's fault sentence; any other refusal
    by the sentence of its kind. The service's own message is never relayed: it
    can name files and tools.
    """
    for item in detail.get("lines") or ():
        refusal = refusal_of_verdict(item.get("refusal")) if isinstance(item, Mapping) else None
        if refusal is not None:
            sentence: str = _words()["faults"][refusal.fault_id.value]
            return sentence
    code = detail.get("code")
    return _PREPARE_REFUSED.get(code, _NOT_PREPARED) if isinstance(code, str) else _NOT_PREPARED


async def _propose(request: Request, store: RequestStore, login: str, group: _Group) -> _Outcome:
    """Ask the service to open the pull request of ``group``, all ``preparing``; record it.

    Opened: every line ``in_pull_request`` with the URL. An answer whose URL is
    not an http or https address records no link: back to ``accepted``, so the
    admin can prepare again. Base moved: the moved lines back to ``sent``
    (their decisions void), the rest to ``accepted``. Not set up, not reached,
    or refused: back to ``accepted``, a refusal carrying the page's sentence
    for it. A call that may have arrived and did not answer leaves the group
    ``preparing`` for the next prepare to resolve once it is stale.
    """
    refs = [(entry.request.id, line.id) for entry, line in group]
    try:
        answer = await _service(request, "POST", PROPOSALS_ROUTE, _named(refs), _CALL_TIMEOUT)
    except NoService:
        _back(store, login, group)
        return _Outcome("no_service")
    except Unreachable as exc:
        if exc.reached:
            return _Outcome("in_flight")
        _back(store, login, group)
        return _Outcome("unreachable")
    url = answer.body.get("url") if isinstance(answer.body, Mapping) else None
    if answer.status == 200 and isinstance(url, str) and url:
        try:
            pull_request_url(url)
        except ChangeModelError:
            logger.warning("change-proposals service answered a pull request url %r", url)
            _back(store, login, group)
            return _Outcome("refused", sentence=_BAD_LINK)
        for entry, line in group:
            _move(
                store,
                login,
                entry,
                line,
                DecisionState.PREPARING,
                DecisionState.IN_PULL_REQUEST,
                url=url,
            )
        return _Outcome("opened", url=url)
    detail = answer.detail if isinstance(answer.detail, Mapping) else {}
    if detail.get("code") != "moved":
        _back(store, login, group)
        return _Outcome("refused", sentence=_refusal_sentence(detail))
    seen = {
        (item.get("request_id"), item.get("line")): item
        for item in detail.get("lines") or ()
        if isinstance(item, Mapping)
    }
    moved = []
    for entry, line in group:
        item = seen.get((entry.request.id, line.id))
        if item is None:
            _move(store, login, entry, line, DecisionState.PREPARING, DecisionState.ACCEPTED)
            continue
        _move(store, login, entry, line, DecisionState.PREPARING, RequesterState.SENT)
        found_marks = item.get("marks")
        marks = found_marks if isinstance(found_marks, list) else []
        moved.append(
            {
                "request_id": entry.request.id,
                "line_id": line.id,
                "marks": [mark for mark in CHANGE_MARKS if mark in marks],
            }
        )
    return _Outcome("moved", moved=tuple(moved))


def _incoming_line(
    entry: Filed, line: Line, view: dict[str, Any], texts: TextWords | None = None
) -> dict[str, Any]:
    reg = registry()
    refusal = judge_at_accept(reg, line)
    view["typed_name"] = _name_of(line.handle, texts) if needs_typed_name(reg, line) else None
    view["accept_all_skips"] = left_by_accept_all(reg, line)
    view["refusal"] = _words()["faults"][refusal.fault_id.value] if refusal else None
    decision = entry.decision(line.id)
    view["decided_by"] = decision.by if decision is not None else None
    return view


@router.get(f"{PREFIX}/admin/incoming")
async def get_incoming(request: Request) -> dict[str, Any]:
    """Every login's sent requests, oldest first, each line as the admin decides it."""
    store, login = _admin(request)
    words = _words_for(request, login)
    texts = _texts_for(request)

    def decorate(entry: Filed, line: Line, view: dict[str, Any]) -> dict[str, Any]:
        return _incoming_line(entry, line, view, texts)

    return {
        "requests": [
            {
                "id": entry.request.id,
                "sender": entry.request.sender,
                "created": entry.request.created,
                "lines": _filed_lines(entry, words, decorate, texts),
            }
            for entry in _incoming(store)
        ]
    }


@router.post(f"{PREFIX}/admin/accept")
async def post_accept(body: AcceptBody, request: Request) -> Any:
    """Accept one sent line; a moved base is answered, not accepted, until confirmed."""
    store, login = _admin(request)
    filed = _incoming(store)
    entry, line = _find(filed, body.request_id, body.line_id)
    if entry.state(line.id) is not RequesterState.SENT:
        raise _refuse(409, _STORE_SENTENCES["bad_move"])
    refusal = judge_at_accept(registry(), line)
    if refusal is not None:
        raise _fault(refusal)
    base = await _accept_base(request, entry.request.id, login, line, line.source_fact)
    if not _confirmed(base, body.base_fact):
        return _moved(base)
    refused = _accept_refusal(
        line, entry.request.sender, base, _holding(filed), body.typed_name, _texts_for(request)
    )
    if refused is not None:
        raise refused
    _decide(
        store, login, entry, line, DecisionState.ACCEPTED, base_fact=base.fact, marks=base.marks
    )
    _broadcast(request)
    return {"accepted": line.id, "base_fact": base.fact, "marks": sorted(base.marks)}


@router.post(f"{PREFIX}/admin/decline")
async def post_decline(body: DeclineBody, request: Request) -> dict[str, Any]:
    """Decline one sent line, with the admin's reason when one is given."""
    store, login = _admin(request)
    entry, line = _find(_incoming(store), body.request_id, body.line_id)
    _decide(store, login, entry, line, DecisionState.DECLINED, reason=body.reason.strip())
    _broadcast(request)
    return {"declined": line.id}


@router.post(f"{PREFIX}/admin/accept-all")
async def post_accept_all(request: Request) -> dict[str, Any]:
    """Accept every sent line that needs no typed name or confirmation; the rest stay.

    The answer names each line it accepted and each sent line it left, the
    left ones with the marks they carry, so the admin sees which loosening
    lines are still theirs to decide.
    """
    store, login = _admin(request)
    filed = _incoming(store)
    held = _holding(filed)
    facts = _facts(request)
    accepted: list[dict[str, str]] = []
    skipped: list[dict[str, Any]] = []

    def skip(entry: Filed, line: Line, marks: frozenset[str]) -> None:
        skipped.append(
            {
                "request_id": entry.request.id,
                "line_id": line.id,
                "marks": [mark for mark in CHANGE_MARKS if mark in marks],
            }
        )

    candidates = []
    for entry in filed:
        for line in entry.request.lines:
            if entry.state(line.id) is not RequesterState.SENT:
                continue
            if left_by_accept_all(registry(), line) or judge_at_accept(registry(), line):
                skip(entry, line, line.marks)
                continue
            candidates.append((entry, line))
    seen = (
        await _preview(request, [(entry.request.id, line.id) for entry, line in candidates])
        if candidates
        else None
    )
    for entry, line in candidates:
        previewed = seen.get((entry.request.id, line.id)) if seen is not None else None
        if previewed is None:
            base = _base(facts, login, line, line.source_fact)
        elif _seen_refusal(previewed) is not None:
            skip(entry, line, line.marks)
            continue
        else:
            base = _seen_base(previewed)
        if (
            base.moved
            or left_by_accept_all(registry(), line, base.marks)
            or _accept_refusal(line, entry.request.sender, base, held, "")
        ):
            skip(entry, line, base.marks)
            continue
        try:
            _decide(
                store,
                login,
                entry,
                line,
                DecisionState.ACCEPTED,
                base_fact=base.fact,
                marks=base.marks,
            )
        except HTTPException:
            skip(entry, line, base.marks)
            continue
        held.add(conflict_key(line, entry.request.sender))
        accepted.append({"request_id": entry.request.id, "line_id": line.id})
    if accepted:
        _broadcast(request)
    return {"accepted": accepted, "skipped": skipped}


@router.post(f"{PREFIX}/admin/send-and-accept")
async def post_send_and_accept(body: SendAcceptBody, request: Request) -> Any:
    """Take one line of the admin's own tray straight to accepted."""
    store, login = _admin(request)
    with _store_errors():
        staged = store.draft(login)
    line = staged.line(body.line_id) if staged is not None else None
    if line is None:
        raise _refuse(404, _STORE_SENTENCES["not_found"])
    facts = _facts(request)
    judged = change_facts(facts, login, os.environ)
    refusal = judge_change(registry(), judged, login, line)
    if refusal is not None:
        raise _fault(refusal)
    drafted_on = _source_fact(judged, line.handle, line.old)
    assert staged is not None
    # Read-only and outside every lock; send_and_accept re-checks the line's hash.
    base = await _accept_base(request, staged.id, login, line, drafted_on, facts)
    if not _confirmed(base, body.base_fact):
        return _moved(base)
    refused = _accept_refusal(
        line, login, base, _holding(_incoming(store)), body.typed_name, _text_words(facts)
    )
    if refused is not None:
        raise refused
    source_fact = drafted_on if base.fact == UNCHECKED else base.fact
    with _store_errors():
        sent, decision = store.send_and_accept(
            login,
            line.id,
            login,
            expected_hash=line_hash(line),
            source_fact=source_fact,
            send_verdict=verdict_of(None),
            base_fact=base.fact,
            marks=base.marks,
        )
    _broadcast(request)
    return {"request": _request_view(sent, _text_words(facts)), "accepted": decision.line}


class LineRef(BaseModel):
    """One line of a sent request, by its request id and line id."""

    request_id: str
    line_id: str


class LinesBody(BaseModel):
    """The lines a preview or a preparation names."""

    lines: list[LineRef]


def _refs(body: LinesBody) -> list[tuple[str, str]]:
    refs = list(dict.fromkeys((ref.request_id, ref.line_id) for ref in body.lines))
    if not refs:
        raise _refuse(400, _NOTHING_NAMED)
    return refs


@router.post(f"{PREFIX}/admin/preview")
async def post_preview(body: LinesBody, request: Request) -> dict[str, Any]:
    """What the named lines would change at the forge's base; records nothing."""
    _admin(request)
    refs = _refs(body)
    seen = await _preview(request, refs)
    if seen is None:
        raise _refuse(409, _words()["no_forge"])
    texts = _texts_for(request)
    return {"lines": [_preview_view(seen[ref], texts) for ref in refs]}


@router.post(f"{PREFIX}/admin/prepare")
async def post_prepare(body: LinesBody, request: Request) -> Any:
    """Open one pull request for the named accepted lines."""
    store, login = _admin(request)
    refs = _refs(body)
    await _require_service(request)
    resolved = 0
    for stale in _stale_groups(_incoming(store), _now()):
        await _propose(request, store, login, stale)
        resolved += 1
    if resolved:
        _broadcast(request)
    filed = _incoming(store)
    group: _Group = [_find(filed, request_id, line_id) for request_id, line_id in refs]
    if any(entry.state(line.id) is not DecisionState.ACCEPTED for entry, line in group):
        raise _refuse(409, _NOT_ACCEPTED)
    branch = branch_of(refs)
    since = _now().isoformat()
    preparing: _Group = []
    for entry, line in group:
        if not _move(
            store,
            login,
            entry,
            line,
            DecisionState.ACCEPTED,
            DecisionState.PREPARING,
            branch=branch,
            preparing_since=since,
        ):
            _back(store, login, preparing)
            raise _refuse(409, _STORE_SENTENCES["conflict"])
        preparing.append((entry, line))
    outcome = await _propose(request, store, login, group)
    _broadcast(request)
    if outcome.kind == "opened":
        return {"url": outcome.url, "prepared": [ref[1] for ref in refs]}
    if outcome.kind == "moved":
        return JSONResponse(
            status_code=409, content={"detail": _PREPARE_MOVED, "moved": list(outcome.moved)}
        )
    if outcome.kind == "no_service":
        raise _refuse(409, _words()["no_forge"])
    if outcome.kind == "in_flight":
        raise _refuse(504, _STILL_PREPARING)
    if outcome.kind == "unreachable":
        raise _refuse(502, _UNREACHABLE)
    raise _refuse(409, outcome.sentence)
