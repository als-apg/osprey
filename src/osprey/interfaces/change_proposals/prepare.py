"""From request and line ids to a preview, or to one opened pull request.

Every line is re-read from the request store and admitted by its effective
state (:func:`~osprey.settings_changes.model.effective_state`), never by a
decision's state alone. The sender is the store directory the request sits
in; nothing a caller sends names a login.

A preparation, in order: adopt the open request of the recorded branch when a
retry finds one; fetch the base; refuse limits lines of a deployment whose
limits live in a machine repository; compare each line's base with its
decision's ``base_fact``; judge every line by the registry; write the files;
run the bounded build checks; commit on the recorded branch; open the
request. A refusal anywhere before the commit commits nothing; a failure after
it deletes the branch. The full ``osprey validate`` is not run: its
facility-root resolution, host ``.env.variant`` overlays, engine declaration
and web lint read files no line touches and that the base tree does not hold.
"""

from __future__ import annotations

import difflib
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from osprey.apps.sdk.forge import Forge, ForgeError, clean_line, code, fenced
from osprey.interfaces.change_proposals.base import (
    LIMITS_FILE,
    PROFILE_FILE,
    BaseTree,
    Place,
    config_leaf,
    entry_of,
    file_fact,
    limits_entries,
    moved,
    skill_names,
    target_file,
)
from osprey.repo_layout import display_path
from osprey.settings_changes.handles import (
    LIMITS,
    SKILLS,
    TEXT,
    WATCHDOG,
    FileKind,
    handle_of,
    text_handle_of,
)
from osprey.settings_changes.judge import (
    Fault,
    Refusal,
    judge_line_registry,
    key_type,
    verdict_of,
)
from osprey.settings_changes.line_words import LineWords, base_row, line_words
from osprey.settings_changes.marks import MarkContext, handle_fields, mark_of, mark_of_limit
from osprey.settings_changes.model import (
    Decision,
    DecisionState,
    DraftedBy,
    Line,
    Request,
    RequesterState,
    effective_state,
    line_hash,
    thaw,
)
from osprey.settings_changes.store import RequestStore, StoreError, StoreRefused
from osprey.settings_registry import CHANGE_MARKS, SettingsRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "Budget",
    "Located",
    "Refused",
    "locate",
    "prepare",
    "preview",
    "pull_request_text",
    "text_diff",
]

#: The limits mode a deployment that names none runs under.
_DEFAULT_LIMITS_MODE = "exclusive"
#: The deployment-wide limits mode key.
_LIMITS_MODE_KEY = "control_system.limits_checking.mode"
#: The longest sender, label or value text a pull request names.
_TEXT_LIMIT = 200
_REASON_LIMIT = 2000
#: The watchdog sources folder and file the build reads for an enabled one.
_WATCHDOG_INSTRUCTIONS = "agent/watchdogs/{name}/instructions.md"


class Refused(Exception):
    """A call refused with one sentence; nothing was committed or opened.

    Attributes:
        status: The HTTP status to answer with.
        code: What kind of refusal, for the terminal to act on.
        message: The sentence.
        lines: The lines the refusal is about, as :func:`preview` answers them.
    """

    def __init__(
        self, status: int, code: str, message: str, lines: Sequence[Mapping[str, Any]] = ()
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.lines = list(lines)

    def detail(self) -> dict[str, Any]:
        """The refusal as the answer's ``detail``."""
        return {"code": self.code, "message": self.message, "lines": self.lines}


@dataclass(frozen=True, slots=True)
class Located:
    """One line re-read from the store, with the decision on it and its sender."""

    request: Request
    line: Line
    decision: Decision | None
    sender: str

    @property
    def state(self) -> RequesterState | DecisionState:
        """The line's effective state."""
        return effective_state(self.line, self.decision)

    @property
    def ids(self) -> dict[str, str]:
        return {"request_id": self.request.id, "line": self.line.id}


# ---------------------------------------------------------------------------
# Reading the lines


def _ids(body: Any) -> list[tuple[str, str]]:
    lines = body.get("lines") if isinstance(body, Mapping) else None
    if not isinstance(lines, list) or not lines:
        raise Refused(400, "bad_request", "the request names no lines")
    out: list[tuple[str, str]] = []
    for item in lines:
        request_id = item.get("request_id") if isinstance(item, Mapping) else None
        line_id = item.get("line") if isinstance(item, Mapping) else None
        if not isinstance(request_id, str) or not isinstance(line_id, str):
            raise Refused(400, "bad_request", "each line is named by its request id and line id")
        if (request_id, line_id) in out:
            raise Refused(400, "bad_request", "a line is named twice")
        out.append((request_id, line_id))
    return out


def locate(store: RequestStore, owner: str, body: Any) -> list[Located]:
    """The lines ``body`` names, re-read from the store.

    A request is found among every login's sent requests, or as the calling
    admin's own draft. Any other draft is not found.
    """
    try:
        filed = {entry.request.id: entry for entry in store.incoming()}
        draft = store.draft(owner)
    except (StoreError, StoreRefused) as exc:
        raise Refused(503, "store", f"the request store could not be read: {exc}") from exc
    found: list[Located] = []
    for request_id, line_id in _ids(body):
        entry = filed.get(request_id)
        if entry is not None:
            request, decision = entry.request, entry.decision(line_id)
        elif draft is not None and draft.id == request_id:
            request, decision = draft, None
        else:
            raise Refused(404, "not_found", "a named request is not in the store")
        line = request.line(line_id)
        if line is None:
            raise Refused(404, "not_found", "a named line is not in its request")
        if decision is not None and decision.line_hash != line_hash(line):
            decision = None
        found.append(Located(request, line, decision, request.sender))
    return found


# ---------------------------------------------------------------------------
# Judging one line against the base


def _row_values(reg: SettingsRegistry, handle: str) -> tuple[Any, ...]:
    return tuple(key_type(reg, handle)[1])


def _limits_mode(tree: BaseTree) -> str:
    document = tree.document(PROFILE_FILE)
    config = document.get("config") if isinstance(document, Mapping) else None
    if isinstance(config, Mapping):
        is_set, value = config_leaf(config, _LIMITS_MODE_KEY)
        if is_set and isinstance(value, str):
            return value
    return _DEFAULT_LIMITS_MODE


def recomputed_marks(
    reg: SettingsRegistry, line: Line, fact: Mapping[str, Any], tree: BaseTree
) -> list[str]:
    """``line``'s marks recomputed against the base ``fact``, in the registry's order."""
    found = handle_of(line.handle)
    try:
        if found is None:
            base = fact["value"] if fact.get("set") else line.old
            marks = mark_of(
                reg.change_fields(line.handle),
                base,
                line.new,
                MarkContext(_row_values(reg, line.handle)),
            )
        elif found[0] is LIMITS:
            marks = mark_of_limit(fact["entry"], entry_of(line.new), _limits_mode(tree))
        elif FileKind(line.file_kind) is FileKind.AGENT:
            # A text's base is a fact of its source, not its words: mark from the line's own old.
            marks = mark_of(handle_fields(*found), line.old, line.new, MarkContext())
        else:
            kind, name = found
            marks = mark_of(handle_fields(kind, name), fact["on"], line.new, MarkContext())
    except ValueError:
        # A value the setting no longer orders: the judge refuses it; keep the line's own.
        marks = set(line.marks)
    return [mark for mark in CHANGE_MARKS if mark in marks]


def _access_level_skill(tree: BaseTree, name: str) -> bool:
    """Whether an access level's file or an application turns skill ``name`` on."""
    for relative in sorted(tree.present):
        parts = relative.split("/")
        access_level = len(parts) == 2 and parts[0] == "tiers" and parts[1].endswith(".yml")
        application = len(parts) == 3 and parts[0] == "apps" and parts[2] in ("app.yml", "app.yaml")
        if not (access_level or application):
            continue
        try:
            document = tree.document(relative)
        except yaml.YAMLError:
            continue
        if isinstance(document, Mapping) and name in skill_names(document.get("skills")):
            return True
    return False


def _base_refusal(line: Line, tree: BaseTree) -> Refusal | None:
    """The refusal of ``line`` that the base alone decides, if any."""
    found = handle_of(line.handle)
    if found is None:
        return None
    kind, name = found
    if kind is SKILLS and _access_level_skill(tree, name):
        return Refusal(Fault.SET_BY_ACCESS_LEVEL, {"skill": name})
    instructions = _WATCHDOG_INSTRUCTIONS.format(name=name)
    if kind is WATCHDOG and line.new is True and not tree.exists(instructions):
        return Refusal(Fault.WATCHDOG_ON, {"watchdog": name, "instructions": "absent"})
    return None


def _recorded(located: Located) -> Any:
    """The base fact the line is compared with: the decision's, else the line's own."""
    if located.decision is not None and located.state is not RequesterState.SENT:
        return located.decision.base_fact
    return located.line.source_fact


#: The limits fields the build fills in where a record leaves them out:
#: ``writable`` from the bounds and the channel, ``confirm`` from the channel.
_BUILT_LIMIT_FIELDS = ("writable", "confirm")


def _comparable(line: Line, recorded: Any, tree: BaseTree) -> Any:
    """``recorded`` with only what the base's limits record states left to compare.

    A render records a limits line's base as its table serves the entry: each
    field the record leaves out is the value the build gave it, and ``confirm``
    is not served at all. Such a field says nothing the record can be held to,
    so it is taken from the base record; a field both state is compared.
    """
    found = handle_of(line.handle)
    if found is None or found[0] is not LIMITS or not isinstance(recorded, Mapping):
        return recorded
    entry = recorded.get("entry")
    record = limits_entries(tree).get(found[1])
    if not isinstance(entry, Mapping) or not isinstance(record, Mapping):
        return recorded
    kept = dict(entry)
    for name in _BUILT_LIMIT_FIELDS:
        if record.get(name) is None or name not in entry:
            kept[name] = record.get(name)
    return {**recorded, "entry": kept}


def judged(reg: SettingsRegistry, located: Located, tree: BaseTree) -> dict[str, Any]:
    """One line as the preview answers it."""
    line = located.line
    relative = target_file(line, located.sender)
    fact = file_fact(line, located.sender, tree)
    refusal = judge_line_registry(reg, line) or _base_refusal(line, tree)
    return {
        **located.ids,
        "sender": located.sender,
        "state": str(located.state),
        "file": relative,
        "change": "replaced" if tree.exists(relative) else "added",
        "base": fact,
        "moved": moved(line, _comparable(line, _recorded(located), tree), fact, located.sender),
        "marks": recomputed_marks(reg, line, fact, tree),
        "refusal": None if refusal is None else verdict_of(refusal),
    }


# ---------------------------------------------------------------------------
# Preview


_PREVIEWABLE = frozenset({RequesterState.SENT, DecisionState.ACCEPTED})


def preview(
    reg: SettingsRegistry, located: Sequence[Located], owner: str, tree: BaseTree
) -> list[dict[str, Any]]:
    """Each line's file, base, whether it moved and its recomputed marks.

    Admits sent and accepted lines, and the calling admin's own draft lines.
    """
    for item in located:
        state = item.state
        own_draft = state is RequesterState.DRAFT and item.sender == owner
        if state not in _PREVIEWABLE and not own_draft:
            raise Refused(409, "state", f"a named line is {state}; only sent or accepted lines")
    return [judged(reg, item, tree) for item in located]


# ---------------------------------------------------------------------------
# An instruction text's change, line by line

#: Unchanged lines kept on each side of a change; longer unchanged runs fold to one gap.
_DIFF_CONTEXT = 2
#: A line's words and the whitespace between them, each its own token.
_WORD_TOKENS = re.compile(r"(\s+)")


def _spans(tokens: Sequence[str], changed: Sequence[bool]) -> list[dict[str, Any]]:
    """Runs of ``tokens`` with one ``changed`` flag each.

    Whitespace is never a change of its own: between two changed words it is
    part of their run, anywhere else it is unchanged.
    """
    flags = list(changed)
    for at, token in enumerate(tokens):
        if token.isspace() or not token:
            inside = 0 < at < len(tokens) - 1 and flags[at - 1] and changed[at + 1]
            flags[at] = bool(inside)
    spans: list[dict[str, Any]] = []
    for token, flag in zip(tokens, flags, strict=True):
        if not token:
            continue
        if spans and spans[-1]["changed"] is flag:
            spans[-1]["text"] += token
        else:
            spans.append({"text": token, "changed": flag})
    return spans


def _word_spans(old: str, new: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The spans of a removed line and the added line it became, changed words marked."""
    a, b = _WORD_TOKENS.split(old), _WORD_TOKENS.split(new)
    in_a, in_b = [True] * len(a), [True] * len(b)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for block in matcher.get_matching_blocks():
        in_a[block.a : block.a + block.size] = [False] * block.size
        in_b[block.b : block.b + block.size] = [False] * block.size
    return _spans(a, in_a), _spans(b, in_b)


def _diff_row(kind: str, text: str, old: int | None, new: int | None) -> dict[str, Any]:
    return {
        "kind": kind,
        "old_number": old,
        "new_number": new,
        "spans": [{"text": text, "changed": False}] if text else [],
    }


def text_diff(old: str | None, new: str | None, words: Mapping[str, Any]) -> dict[str, Any]:
    """An instruction text's change as one column, line by line.

    ``lines`` is the unified diff of ``old`` to ``new`` in reading order: each
    row's ``kind`` is ``context``, ``removed`` or ``added``, with its line
    number on the old side, the new side or both, and its ``spans`` of text.
    A run of removed lines followed by a run of added lines is paired line for
    line, and in each pair the words that differ are the ``changed`` spans; a
    removed or added line with no partner is one unchanged span. Unchanged
    lines more than :data:`_DIFF_CONTEXT` away from a change fold into one
    ``gap`` row. ``added`` and ``removed`` count lines, ``words_before`` and
    ``words_after`` count words, and ``summary`` says the change in a few
    of ``words`` (``change_copy.diff``: ``line`` by number, ``added``,
    ``removed`` and ``words``). A missing text is an empty one.
    """
    a, b = (old or "").splitlines(), (new or "").splitlines()
    rows: list[dict[str, Any]] = []
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag == "equal":
            rows += [_diff_row("context", a[i], i + 1, b0 + i - a0 + 1) for i in range(a0, a1)]
            continue
        removed = [_diff_row("removed", a[i], i + 1, None) for i in range(a0, a1)]
        added = [_diff_row("added", b[j], None, j + 1) for j in range(b0, b1)]
        for pair in range(min(len(removed), len(added))):
            removed[pair]["spans"], added[pair]["spans"] = _word_spans(a[a0 + pair], b[b0 + pair])
        rows += removed + added
    near = [False] * len(rows)
    for at, row in enumerate(rows):
        if row["kind"] != "context":
            for keep in range(max(0, at - _DIFF_CONTEXT), min(len(rows), at + _DIFF_CONTEXT + 1)):
                near[keep] = True
    lines: list[dict[str, Any]] = []
    for row, keep in zip(rows, near, strict=True):
        if keep:
            lines.append(row)
        elif not lines or lines[-1]["kind"] != "gap":
            lines.append({"kind": "gap"})
    added_count = sum(row["kind"] == "added" for row in rows)
    removed_count = sum(row["kind"] == "removed" for row in rows)
    before, after = len((old or "").split()), len((new or "").split())
    return {
        "lines": lines,
        "added": added_count,
        "removed": removed_count,
        "words_before": before,
        "words_after": after,
        "summary": (
            f"{added_count} {words['line']['one' if added_count == 1 else 'many']}"
            f" {words['added']}, {removed_count} {words['removed']}"
            f" · {before} → {after} {words['words']}"
        ),
    }


# ---------------------------------------------------------------------------
# The pull request's words


def _copy() -> Mapping[str, Any]:
    from osprey.settings_registry import packaged_manifest_path

    with open(packaged_manifest_path(), encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    copy: Mapping[str, Any] = document["change_copy"]
    return copy


def _label(reg: SettingsRegistry, handle: str) -> str:
    row = reg.keys.get(handle)
    label = getattr(row, "label", None) if row is not None else None
    return clean_line(label, _TEXT_LIMIT) if label else code(handle)


def _value(value: Any) -> str:
    return code(yaml.safe_dump(thaw(value), default_flow_style=True).strip().removesuffix("..."))


def text_words(located: Sequence[Located], tree: BaseTree) -> dict[str, LineWords]:
    """The words of every text line in ``located``, from the base before it changes.

    A text is read from its deployment file when the base has one, else from
    OSPREY's installed source; a deployment's own piece is loaded from the
    base as the build loads it. Call before the lines are written into ``tree``.
    """
    found: dict[str, LineWords] = {}
    for item in located:
        handle = item.line.handle
        text = text_handle_of(handle)
        if text is None or handle in found:
            continue
        relative = target_file(item.line, item.sender)
        own = tree.text(relative) if tree.exists(relative) else None
        row = base_row(text[1], own, tree.root) if text[0] is TEXT else None
        words = line_words(handle, row)
        if words is not None:
            found[handle] = words
    return found


def _text_entry(words: LineWords, change: str, read_by: str) -> list[str]:
    """A text line's first entry parts: its label and change, then who reads it."""
    label = clean_line(words.label, _TEXT_LIMIT)
    readers = "; ".join(clean_line(phrase, _TEXT_LIMIT) for phrase in words.reader_words())
    return [f"**{label}**: {change}", *([f"{read_by} {readers}"] if readers else [])]


def pull_request_text(
    reg: SettingsRegistry,
    located: Sequence[Located],
    files: Mapping[str, str],
    place: Place,
    texts: Mapping[str, LineWords] | None = None,
) -> tuple[str, str]:
    """The pull request's title and description.

    The title names the count of changes and the senders; the description has
    one section per file (added or replaced) and one entry per line: the
    setting, old and new value (for an instruction text, the size of its
    change only: its words are the pull request's file diff), marks, sender, whether the assistant drafted
    it, the accepting admin and, when the line has one, its reason as inert
    quoted text; a line without a reason has nothing under it. An instruction
    text is named by its words in *texts* (:func:`text_words`): its plain
    title or quoted heading, then every reader. Every word around them is the
    manifest's copy.
    """
    texts = texts or {}
    copy = _copy()
    words = copy["pull_request"]
    mark_words = copy["marks"]
    senders = sorted({clean_line(item.sender, 64) for item in located})
    noun = words["title"]["one" if len(located) == 1 else "many"]
    title = f"{words['title']['prefix']} {len(located)} {noun} {', '.join(senders)}"
    sections: list[str] = []
    for relative, change in files.items():
        heading = words["sections"][change]
        entries = [f"### {code(place.repo_path(relative))} — {heading}", ""]
        for item in located:
            if target_file(item.line, item.sender) != relative:
                continue
            line, decision = item.line, item.decision
            marks = decision.marks if decision is not None else line.marks
            marked = [mark_words[mark] for mark in CHANGE_MARKS if mark in marks]
            if FileKind(line.file_kind) is FileKind.AGENT:
                # A text is named with the size of its change; the words are the file diff's.
                change = text_diff(line.old, line.new, copy["diff"])["summary"]
            else:
                change = f"{_value(line.old)} → {_value(line.new)}"
            words_of_text = texts.get(line.handle)
            parts = [
                *(
                    _text_entry(words_of_text, change, words["entry"]["read_by"])
                    if words_of_text is not None
                    else [f"**{_label(reg, line.handle)}**: {change}"]
                ),
                *marked,
                f"{words['entry']['sent_by']} {code(item.sender, 64)}",
            ]
            if line.drafted_by is DraftedBy.ASSISTANT:
                parts.append(copy["drafted"])
            if decision is not None:
                parts.append(f"{words['entry']['accepted_by']} {code(decision.by, 64)}")
            entries.append("- " + " · ".join(parts))
            if line.reason.strip():
                entries.append(f"  {words['entry']['reason']}:")
                entries.append("")
                block = fenced(clean_line(line.reason, _REASON_LIMIT))
                entries.extend("  " + row for row in block.split("\n"))
                entries.append("")
        sections.append("\n".join(entries).rstrip())
    return title, "\n\n".join(sections) + "\n"


# ---------------------------------------------------------------------------
# Preparing


@dataclass(slots=True)
class Budget:
    """The time a preparation may still take."""

    seconds: float
    clock: Callable[[], float] = time.monotonic
    started: float = field(init=False)

    def __post_init__(self) -> None:
        self.started = self.clock()

    @property
    def spent(self) -> bool:
        return self.clock() - self.started >= self.seconds


def _machine(tree: BaseTree) -> bool:
    document = tree.document(PROFILE_FILE)
    machine = document.get("machine") if isinstance(document, Mapping) else None
    return isinstance(machine, str) and bool(machine.strip())


def _branch(located: Sequence[Located]) -> str:
    branches = {item.decision.branch for item in located if item.decision is not None}
    if len(branches) != 1 or None in branches:
        raise Refused(
            409, "branch", "the named lines are not one preparation; prepare them together again"
        )
    (branch,) = branches
    assert branch is not None
    return branch


def _admit_preparing(located: Sequence[Located]) -> None:
    for item in located:
        decision = item.decision
        if (
            item.state is not DecisionState.PREPARING
            or decision is None
            or decision.line_hash != line_hash(item.line)
        ):
            raise Refused(
                409,
                "state",
                f"a named line is {item.state}, not being prepared; nothing was opened",
                [item.ids],
            )


#: The folder holding the shared base text and each person's own text.
_PERSON_TEXT_FOLDER = display_path("web-terminal-context") + "/"


def _bounded_checks(tree: BaseTree, changed: Mapping[str, str]) -> list[str]:
    """The build's refusals of the written tree: the profile, changed person files, limits.

    Loading the profile checks its convention directories, so an instruction
    piece the build would refuse is refused here too; a changed person's text
    is judged with every person file, as the build judges it.
    """
    from osprey.cli.build_profile_deploy import limits_block_errors
    from osprey.cli.build_profile_load import load_profile
    from osprey.cli.validate_cmd import person_file_errors
    from osprey_connectors.errors import BuildProfileError

    try:
        profile = load_profile(tree.root / PROFILE_FILE)
    except BuildProfileError as exc:
        return [str(exc)]
    errors = list(limits_block_errors(profile.config))
    people = {
        Path(relative).stem: tree.root / relative
        for relative in changed
        if relative.startswith("users/")
    }
    # Host-variant overlays are host-local and never part of the base.
    if any(relative.startswith(_PERSON_TEXT_FOLDER) for relative in changed):
        # A person's text is judged against every person file, so judge them all.
        errors.extend(person_file_errors(tree.root, profile.config, ()))
    elif people:
        errors.extend(person_file_errors(tree.root, profile.config, (), files=people))
    if LIMITS_FILE in changed:
        try:
            limits_entries(tree)
        except (yaml.YAMLError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"the limits file does not read: {exc}")
    return errors


def _apply(located: Sequence[Located], tree: BaseTree) -> dict[str, str]:
    """Write every line into the tree; the files written and whether each was added."""
    from osprey.settings_changes.apply import ApplyError, apply_change
    from osprey_connectors.errors import BuildProfileError

    by_file: dict[str, list[Located]] = {}
    for item in located:
        by_file.setdefault(target_file(item.line, item.sender), []).append(item)
    changed: dict[str, str] = {}
    for relative, items in by_file.items():
        kind = FileKind(items[0].line.file_kind)
        try:
            text = apply_change(tree.text(relative), kind, [item.line for item in items])
        except (ApplyError, BuildProfileError) as exc:
            raise Refused(
                422,
                "refused",
                f"a line cannot be written into {relative}: {exc}",
                [item.ids for item in items],
            ) from exc
        path = tree.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        changed[relative] = "replaced" if tree.exists(relative) else "added"
    return changed


def prepare(
    *,
    reg: SettingsRegistry,
    forge: Forge,
    base: str,
    place: Place,
    located: Sequence[Located],
    fetch: Callable[[], BaseTree],
    budget: Budget,
) -> dict[str, Any]:
    """Open one pull request for ``located``, or refuse with nothing opened.

    Returns:
        ``url``, ``branch``, whether an open request was ``adopted``, and the
        lines.

    Raises:
        Refused: A line is not being prepared, its base moved, a check refused
            it, or the budget ran out; nothing is left on the forge.
        ForgeError: The forge refused; the branch is deleted when it was made.
    """
    _admit_preparing(located)
    branch = _branch(located)
    lines = [item.ids for item in located]
    existing = forge.request_for(branch)
    if existing is not None and existing.web_url:
        return {"url": existing.web_url, "branch": branch, "adopted": True, "lines": lines}
    if forge.branch_exists(branch):
        # A run that committed and then failed or ran out of time.
        forge.delete_branch(branch)
    tree = fetch()
    limits = [item for item in located if FileKind(item.line.file_kind) is FileKind.LIMITS]
    if limits and _machine(tree):
        raise Refused(
            409,
            "machine_limits",
            "the limits of this deployment live in its machine repository, so a limits "
            "change is made there; nothing was opened",
            [item.ids for item in limits],
        )
    results = [judged(reg, item, tree) for item in located]
    moved_lines = [result for result in results if result["moved"]]
    if moved_lines:
        raise Refused(
            409,
            "moved",
            "the base changed since the request was accepted; nothing was opened",
            moved_lines,
        )
    refused = [result for result in results if result["refusal"] is not None]
    if refused:
        raise Refused(422, "refused", "a line is refused; nothing was opened", refused)
    texts = text_words(located, tree)
    changed = _apply(located, tree)
    errors = _bounded_checks(tree, changed)
    if errors:
        raise Refused(
            422, "build_refused", "the build refuses the change: " + " ".join(errors), lines
        )
    title, description = pull_request_text(reg, located, changed, place, texts)
    files = {place.repo_path(relative): (tree.root / relative).read_bytes() for relative in changed}
    if budget.spent:
        raise Refused(504, "timed_out", "preparing timed out; nothing was opened", lines)
    committed = False
    try:
        forge.commit(branch=branch, base=base, message=title, files=files)
        committed = True
        if budget.spent:
            raise Refused(504, "timed_out", "preparing timed out; nothing was opened", lines)
        url = forge.open_request(branch=branch, base=base, title=title, description=description)
    except BaseException:
        if committed or forge.branch_exists(branch):
            try:
                forge.delete_branch(branch)
            except ForgeError as exc:
                logger.warning("branch %s was not deleted: %s", branch, exc.error_message)
        raise
    return {"url": url, "branch": branch, "adopted": False, "lines": lines}
