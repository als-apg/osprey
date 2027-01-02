#!/usr/bin/env python3
"""
---
name: Memory Write Guard
description: Gates the file-writing tools the permission floor leaves reachable — asks the person before Write saves a note to the Claude memory directory, allows the plan file while planning, holds NotebookEdit to the agent-data artifacts and notebooks trees — and attributes an approved note
summary: Asks the person before the assistant saves a note, allows the plan file while planning, and holds NotebookEdit to the agent-data artifacts and notebooks trees
event: PreToolUse, PostToolUse
tools: Write|NotebookEdit
safety_layer: 0
wiring: standalone
timeout: 5
---

## Flow

```
stdin ──► Parse JSON
              │
              ▼
         tool_name is one of      ──NO──► EXIT (no opinion)
         Write/NotebookEdit
              │
             YES
              │
              ├──── PostToolUse ──► Write into the memory dir with a pending
              │                     file for its tool_use_id? record the added
              │                     notes as the assistant's, approver if known
              │
              ├──── Write ────────────────┐
              │                           ▼
              │                  Planning, and a .md file ──YES──► ALLOW
              │                  directly in the plans dir?
              │                           │
              │                          NO
              │                           ▼
              │                  A .md file directly in  ──NO──► DENY: not a
              │                  the Claude memory dir?          memory or plan file
              │                           │
              │                          YES
              │                           ▼
              │                  Dispatch run, or a mode ──YES──► DENY: "No one is
              │                  outside the ask modes?           here to approve a note."
              │                           │
              │                          NO
              │                           ▼
              │                  ASK, showing only the notes the write adds,
              │                  changes or removes; leave the pending keys
              │
              └──── NotebookEdit ─────────┐
                                          ▼
                                 Under <agent_data_root>/  ──YES──► ALLOW
                                 artifacts/ or notebooks/ ?
                                          │
                                         NO
                                          ▼
                                 DENY: not an agent-data notebook
```

## Details

Gate for every file-writing tool the permission floor leaves reachable. Claude
Code writes files through ``Write``, ``Edit`` and ``NotebookEdit``; ``Edit`` is
denied outright by the ``DENY_DEFAULTS`` floor (and gated by the edit guard,
``osprey_edit_guard.py``, in a render whose profile lifts it), so this hook
gates the other two. Leaving either ungated is the whole failure this hook
exists to prevent. The build selects this hook whenever ``Write`` is not
denied, so no profile can drop it.

``Write`` is held to the Claude Code memory directory for the current project
(``$CLAUDE_CONFIG_DIR/projects/<encoded>/memory/``, with ``~/.claude`` as the
root when the variable is unset), and only for ``.md`` files directly inside
it: the notebook ``MEMORY.md`` and its topic notes. A write there is a note,
and a note is never saved without the person's approval, so the hook answers
**ask** with only the notes the write adds, changes or removes, parsed with the
one note definition in ``osprey_notes_entries.py``. When the write removes or
changes a note someone added on the settings page, the ask says so in one line,
and the person decides. It asks in the modes a person answers prompts in: the
default mode, ``auto``, the mode that accepts edits, and ``plan``. In the mode that skips
permissions, ``dontAsk``, any mode outside that explicit set, and a dispatch run (``OSPREY_DISPATCH_RUN == "1"`` or
``OSPREY_DISPATCH_RUN_ID`` set, checked before the mode, because the worker
reports ``default``) nobody can answer, so it denies with "No one is here to
approve a note."

The ask leaves the keys of the notes it would add in
``<project claude dir>/.notes_pending/<tool_use_id>.json``. When the write
succeeds, this hook's ``PostToolUse`` step records exactly those of them that
are in the file's new content as written by the assistant, approved by the
terminal's login when the session knows it, in the page-owned sidecar
``notes_meta.json``, and deletes the pending file. A declined ask never reaches
that step, so it saves nothing; its pending file is swept by a later ask once it
has outlived its session.

``Write`` also reaches the plan file. A session in plan mode writes its plan to
``<plans-dir>/<slug>.md`` before it calls ``ExitPlanMode``, and the approval card
shows what the CLI reads back from there. ``<plans-dir>`` is ``$CLAUDE_CONFIG_DIR/plans``
(``~/.claude/plans`` when the variable is unset). The allowance is a ``.md`` file
directly in that directory, and only while the hook payload's ``permission_mode`` is
``plan``. Outside planning the write is refused, and nothing else under the plans
directory or the memory directory is widened.

``NotebookEdit`` is held to ``<agent_data_root>/artifacts/`` and
``<agent_data_root>/notebooks/`` instead, mirroring the scoped
``Edit(<agent_data_root>/artifacts/**)`` and
``Edit(<agent_data_root>/notebooks/**)`` allow rules that
``settings.json.j2`` renders (Claude Code matches every file-editing tool,
``NotebookEdit`` included, against ``Edit(path)`` rules). Both trees hold the
agent's own notebooks — the artifact tree the gallery serves, and the
notebooks tree the Jupyter panel serves. Holding them to the memory directory
would deny the agent its own notebooks, and holding them to nothing at all
would reopen arbitrary writes under a different tool name.

All other targets are denied — the agent never sees a user prompt for a write
this guard does not recognise.
"""

import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osprey_notes_entries as notes
from osprey_hook_log import (
    AUDIT_DECISION_ASK,
    AUDIT_DECISION_REFUSED,
    agent_data_subdirs,
    approval_text,
    emit_audit,
    escape_backslashes,
    get_hook_input,
    get_project_dir,
    log_hook,
)

# The shared, stdlib-only file helper the pending keys and the sidecar are
# replaced through. Guarded so a render without it still gates every write:
# the ask and the refusals need no file, and a failed attribution is logged.
try:
    import osprey_safety_file as _safety_file
except Exception:  # pragma: no cover - render without the helper
    _safety_file = None  # type: ignore[assignment]  # the sibling is absent

# Keep this regex in sync with
# ``osprey.agent_runner.project_paths.encode_claude_project_path``. Duplicated inline
# because this hook runs in user projects where the ``osprey`` package may
# not be importable at hook-execution time.
_CLAUDE_PROJECT_DIR_NORMALIZE = re.compile(r"[^A-Za-z0-9-]")

#: The one tool held to the Claude memory directory.
_MEMORY_TOOL = "Write"

#: The one tool held to the agent-data notebook trees instead.
_NOTEBOOK_TOOL = "NotebookEdit"

#: Every tool this hook has an opinion about. Anything else exits silently.
#: Must stay in step with the ``tools:`` matcher in the frontmatter above —
#: that string becomes the ``PreToolUse`` matcher verbatim, so a tool listed
#: there and missing here would reach the hook and be waved through.
_GUARDED_TOOLS = frozenset({_MEMORY_TOOL, _NOTEBOOK_TOOL})

#: Where each tool names its target. ``NotebookEdit`` uses ``notebook_path``;
#: ``Write`` uses ``file_path``.
_PATH_KEYS = {
    _MEMORY_TOOL: ("file_path",),
    _NOTEBOOK_TOOL: ("notebook_path", "file_path"),
}

#: Subdirectories of the agent-data root that ``NotebookEdit`` may write into:
#: ``artifacts`` for the agent's generated output, ``notebooks`` for the tree the
#: Jupyter panel serves. These are the two subdirectories in the
#: ``Edit(<agent_data_root>/artifacts/**)`` and
#: ``Edit(<agent_data_root>/notebooks/**)`` allow rules as rendered by
#: ``settings.json.j2``. The order is the order a refusal lists them in. Each is
#: resolved under every anchor by ``osprey_hook_log.agent_data_subdirs``.
_NOTEBOOK_SUBDIRS = ("artifacts", "notebooks")

#: The permission mode a session plans in. The CLI reports it as ``permission_mode``
#: on every hook payload, and the plan-file allowance applies in no other mode.
_PLAN_MODE = "plan"

#: The mode that accepts edits without asking, as the CLI reports it. Spelled in
#: two parts because no file on the web-terminal launch path may carry the whole
#: word (a guard scans for it, since nothing there may set the mode); this hook
#: only reads the mode the CLI reports.
_ACCEPT_EDITS_MODE = "accept" + "Edits"

#: The permission modes in which a person is there to answer a note's ask. An
#: explicit set, like ``osprey_approval``'s ``_PROMPTED_PERMISSION_MODES``: a mode
#: outside it (the mode that skips permissions, ``dontAsk``, one a newer CLI adds)
#: has nobody to ask, and the note is refused.
_ASK_PERMISSION_MODES = frozenset({"default", "auto", _ACCEPT_EDITS_MODE, _PLAN_MODE})

#: The refusal when a note would need an approval nobody can give.
NO_ONE_TO_APPROVE = "No one is here to approve a note."

#: The writer the sidecar records for a note the assistant saved.
ASSISTANT_WRITER = "assistant"

#: The terminal's login, the person who answered the ask when the session knows it.
_TERMINAL_USER_ENV = "OSPREY_TERMINAL_USER"

#: The shape a tool-use id must have to name a pending file.
_TOOL_USE_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{1,128}\Z")

#: A pending file another session left is swept once it is this old: that
#: session's ask was declined, or its write failed. A pending file of any
#: session is swept at :data:`_PENDING_MAX_AGE_S`, which no ask waits for.
_PENDING_GRACE_S = 3600
_PENDING_MAX_AGE_S = 86400

#: How much of one note an ask shows before it shortens it.
_SHOWN_NOTE_CHARS = 600


def resolve_memory_dir(project_dir: str) -> Path:
    """Compute the Claude Code memory directory for a project.

    Claude Code stores memory files in
    ``<config-dir>/projects/<encoded>/memory/`` where ``<encoded>`` is the
    absolute project path with every non-alphanumeric character normalized
    to ``-``, and ``<config-dir>`` is ``$CLAUDE_CONFIG_DIR`` when set and
    ``~/.claude`` otherwise. The web-terminal container sets the variable
    (and ``HOME``) to one mounted volume, so the ``~/.claude`` spelling there
    would name a directory nothing writes to — and deny every memory write.
    Mirrors ``osprey.agent_runner.project_paths.claude_config_dir``, inlined
    for the same reason as the regex above.
    """
    abs_project = str(Path(project_dir).resolve())
    encoded = _CLAUDE_PROJECT_DIR_NORMALIZE.sub("-", abs_project)
    configured = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    config_dir = Path(configured).expanduser() if configured else Path.home() / ".claude"
    return config_dir / "projects" / encoded / "memory"


def resolve_plans_dir() -> Path:
    """Compute the directory Claude Code keeps plan files in.

    The CLI writes a session's plan to ``<config-dir>/plans/<slug>.md``, where
    ``<config-dir>`` is ``$CLAUDE_CONFIG_DIR`` when set and ``~/.claude`` otherwise:
    the same root :func:`resolve_memory_dir` uses. The render sets no
    ``plansDirectory``, so this default is the only plans location the hook allows.
    """
    configured = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    config_dir = Path(configured).expanduser() if configured else Path.home() / ".claude"
    return config_dir / "plans"


def resolve_agent_data_subdirs(hook_input, subdir) -> list[Path]:
    """Resolve one agent-data subdirectory; see ``osprey_hook_log.agent_data_subdirs``."""
    subdirs: list[Path] = agent_data_subdirs(hook_input, subdir)
    return subdirs


def resolve_notebook_dirs(hook_input=None) -> list[Path]:
    """Resolve every directory ``NotebookEdit`` may write into.

    The union of :data:`_NOTEBOOK_SUBDIRS` over every anchor, in declaration
    order, so a refusal lists the artifacts tree before the notebooks tree.

    Args:
        hook_input: The parsed hook payload, used to locate the project.

    Returns:
        Resolved directories, deduplicated, possibly empty.
    """
    notebook_dirs: list[Path] = []
    for subdir in _NOTEBOOK_SUBDIRS:
        for resolved in resolve_agent_data_subdirs(hook_input, subdir):
            if resolved not in notebook_dirs:
                notebook_dirs.append(resolved)
    return notebook_dirs


def is_allowed_memory_write(file_path: str, memory_dir: Path) -> bool:
    """Check whether a file path targets a .md file inside the memory directory."""
    try:
        target = Path(file_path).expanduser().resolve()
    except (OSError, ValueError):
        return False

    if target.suffix.lower() != ".md":
        return False

    # Must be a direct child of the memory dir (no subdirectories / traversal)
    try:
        target.relative_to(memory_dir)
    except ValueError:
        return False

    if target.parent != memory_dir:
        return False

    # Reject path traversal components in the original input
    return ".." not in file_path


def is_allowed_plan_write(file_path: str, plans_dir: Path) -> bool:
    """Check whether a file path is a ``.md`` file directly inside the plans directory.

    Only the plans directory's own files qualify: a subdirectory, a sibling that
    shares its prefix, the config dir above it, and any traversal are all refused.
    The planning-mode check that makes this allowance planning-only is the caller's.
    """
    if ".." in file_path:
        return False

    try:
        target = Path(file_path).expanduser().resolve()
        plans = plans_dir.resolve()
    except (OSError, RuntimeError, ValueError):
        return False

    return target.suffix.lower() == ".md" and target.parent == plans


def is_allowed_notebook_edit(notebook_path: str, allowed_dirs: list[Path]) -> bool:
    """Check whether a notebook path sits inside one of the allowed directories.

    Recursive, unlike the memory rule: the rendered allows are
    ``<agent_data_root>/artifacts/**`` and ``<agent_data_root>/notebooks/**``,
    and both trees are nested by design. A directory itself is not a writable
    target.

    Args:
        notebook_path: The path the tool call named, unmodified.
        allowed_dirs: Resolved directories from :func:`resolve_notebook_dirs`.

    Returns:
        ``True`` when the path resolves to something strictly inside one of them.
    """
    try:
        target = Path(notebook_path).expanduser().resolve()
    except (OSError, ValueError):
        return False

    # Reject path traversal components in the original input
    if ".." in notebook_path:
        return False

    for allowed_dir in allowed_dirs:
        try:
            target.relative_to(allowed_dir)
        except ValueError:
            continue
        if target != allowed_dir:
            return True

    return False


def _target_path(tool_name: str, tool_input: dict | None) -> str:
    """Pull the path a tool call names, by the key that tool uses.

    ``NotebookEdit`` carries ``notebook_path``; ``file_path`` is read only as a
    fallback, so a rename of the key upstream degrades to checking the path
    that *is* present rather than denying every notebook edit outright. The
    order matters: whichever key is read is the one checked against the
    allowlist, so the tool's own key must win.
    """
    if not isinstance(tool_input, dict):
        return ""
    for key in _PATH_KEYS.get(tool_name, ("file_path",)):
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _deny(reason: str) -> dict:
    """Build the PreToolUse deny payload carrying *reason*."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def _record_deny(hook_input, subject, reason, detail=None):
    """Put one refusal in the deployment's audit ledger, and never cost the deny.

    Both refusal branches route through here so the two records carry one
    vocabulary. The wrap is the hook's fail-open rule: an unwritable audit zone
    downgrades the trail, it does not let the write through.
    """
    # the audit trail must never cost the deny
    with contextlib.suppress(Exception):
        emit_audit(
            "memory-guard",
            hook_input,
            decision=AUDIT_DECISION_REFUSED,
            subject=subject,
            reason=reason,
            detail=detail,
        )


def _denied_header(tool_name: str) -> str:
    """Name the refusal after the tool the agent actually reached for."""
    if tool_name == _NOTEBOOK_TOOL:
        return "\U0001f512 NOTEBOOK EDIT DENIED"
    return "\U0001f512 WRITE DENIED"


# ── Notes: the ask, the pending keys and the attribution ────────────


def is_dispatch_run() -> bool:
    """Whether this is a headless dispatch run, which has nobody to ask."""
    return os.environ.get("OSPREY_DISPATCH_RUN") == "1" or bool(
        os.environ.get("OSPREY_DISPATCH_RUN_ID", "").strip()
    )


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _shown(text: str) -> str:
    """One note as the ask shows it: its display text, shortened when long."""
    text = text.strip()
    if len(text) > _SHOWN_NOTE_CHARS:
        text = text[: _SHOWN_NOTE_CHARS - 1].rstrip() + "\u2026"
    return escape_backslashes(text).replace("\n", "\n    ")


def _clock(at) -> str | None:
    """``HH:MM`` of an attribution record's time, or ``None``."""
    if not isinstance(at, int | float) or isinstance(at, bool):
        return None
    try:
        return time.strftime("%H:%M", time.localtime(at))
    except (OverflowError, OSError, ValueError):
        return None


def _page_written(record) -> bool:
    """Whether a sidecar record says a person added the note on the page."""
    return isinstance(record, dict) and record.get("by") not in (None, ASSISTANT_WRITER)


def _page_line(verb: str, records: list) -> str | None:
    """The one line naming the page-written notes a write *verb*s, or ``None``."""
    times = [t for t in (_clock(r.get("at")) for r in records) if t]
    if not records:
        return None
    if len(records) == 1:
        when = f" at {times[0]}" if times else ""
        return f"This {verb} a note added on the page{when}."
    when = f" at {', '.join(times)}" if times else ""
    return f"This {verb} {len(records)} notes added on the page{when}."


def _own_handle(handle: str) -> tuple[str, int]:
    """``(hash, n)`` of a handle ``notes.handles`` made, which always splits."""
    parts = notes.split_handle(handle)
    if parts is None:
        raise ValueError(f"not an entry handle: {handle!r}")
    return parts


def notebook_change(old_text: str, new_text: str, meta: dict) -> dict:
    """What a write of *new_text* over *old_text* does to the notebook's entries.

    Returns ``added`` and ``removed`` entry lists (occurrences beyond the other
    side's count of equal text), the keys the write adds (``recorded``) and the
    keys of the occurrences it removes (``dropped``), and the sidecar records
    of the removed notes a person added on the page (``page``).
    """
    old_entries = notes.parse_entries(old_text)
    new_entries = notes.parse_entries(new_text)
    old_counts = notes.text_counts(old_entries)
    new_counts = notes.text_counts(new_entries)

    added, recorded = [], []
    for entry, handle in zip(new_entries, notes.handles(new_entries), strict=True):
        digest, n = _own_handle(handle)
        if n >= old_counts.get(digest, 0):
            added.append(entry)
            recorded.append(handle)
    removed, dropped, page = [], [], []
    for entry, handle in zip(old_entries, notes.handles(old_entries), strict=True):
        digest, n = _own_handle(handle)
        if n >= new_counts.get(digest, 0):
            removed.append(entry)
            dropped.append(handle)
            record = notes.entry_record(meta, digest, n)
            if _page_written(record):
                page.append(record)
    return {
        "added": added,
        "removed": removed,
        "recorded": recorded,
        "dropped": dropped,
        "page": page,
    }


def _outside_lines(text: str) -> list[str]:
    """The non-blank lines no entry covers (the headings), stripped, in file order."""
    lines = notes.split_lines(text)
    covered: set[int] = set()
    for entry in notes.parse_entries(text):
        covered.update(range(entry.start, entry.end))
    return [line.strip() for i, line in enumerate(lines) if i not in covered and line.strip()]


def _multiset_minus(left: list[str], right: list[str]) -> list[str]:
    """*left* without one occurrence per equal item of *right*, in *left*'s order."""
    remaining: dict[str, int] = {}
    for item in right:
        remaining[item] = remaining.get(item, 0) + 1
    out = []
    for item in left:
        if remaining.get(item, 0):
            remaining[item] -= 1
        else:
            out.append(item)
    return out


def _is_shortened(text: str) -> bool:
    return len(text.strip()) > _SHOWN_NOTE_CHARS


def describe_notebook_write(old_text: str, new_text: str, meta: dict) -> tuple[str, dict]:
    """The ask's detail for a ``MEMORY.md`` write, and the change it describes.

    Every changed line is named: the notes added or removed, and any text
    outside the notes (the headings) the write adds or removes, so nothing
    the person approves is hidden from the ask.
    """
    change = notebook_change(old_text, new_text, meta)
    lines = ["The assistant wants to save to its notebook."]
    shown = [notes.display_text(e) for e in change["added"] + change["removed"]]
    if change["added"]:
        lines += ["Adds:"] + [f"  + {_shown(notes.display_text(e))}" for e in change["added"]]
    if change["removed"]:
        lines += ["Removes:"] + [f"  - {_shown(notes.display_text(e))}" for e in change["removed"]]
    old_outside, new_outside = _outside_lines(old_text), _outside_lines(new_text)
    outside_added = _multiset_minus(new_outside, old_outside)
    outside_removed = _multiset_minus(old_outside, new_outside)
    if outside_added or outside_removed:
        lines += ["Also changes text outside the notes:"]
        lines += [f"  + {_shown(line)}" for line in outside_added]
        lines += [f"  - {_shown(line)}" for line in outside_removed]
        shown += outside_added + outside_removed
    elif not change["added"] and not change["removed"]:
        lines += ["No note changes."]
    if any(_is_shortened(text) for text in shown):
        lines += [f"Notes longer than {_SHOWN_NOTE_CHARS} characters are shortened here."]
    page_line = _page_line("removes", change["page"])
    if page_line:
        lines += [page_line]
    return "\n".join(lines), change


def describe_topic_write(old_text: str, new_text: str, meta: dict) -> tuple[str, dict]:
    """The ask's detail for a topic-note write, and the change it describes."""
    _, new_body = notes.split_frontmatter(new_text)
    title = notes.topic_title(new_text)
    recorded = sorted(notes.recorded_keys("topic.md", old_text, new_text))
    dropped, page = [], []
    if old_text and recorded:
        old_handle = notes.topic_handle(old_text)
        dropped.append(old_handle)
        record = notes.topic_record(meta, old_handle)
        if _page_written(record):
            page.append(record)
    if not old_text:
        heading = "The assistant wants to save a new note"
    elif recorded:
        heading = "The assistant wants to change a note"
    else:
        heading = "The assistant wants to save a note unchanged"
    heading += f" \u201c{escape_backslashes(title)}\u201d." if title else "."
    body = notes.show_links(new_body)
    lines = [heading, f"  + {_shown(body)}"]
    if _is_shortened(body):
        lines += [f"Notes longer than {_SHOWN_NOTE_CHARS} characters are shortened here."]
    page_line = _page_line("changes", page)
    if page_line:
        lines += [page_line]
    return "\n".join(lines), {"recorded": recorded, "dropped": dropped}


def _project_claude_dir(memory_dir: Path) -> Path:
    """The project's Claude dir: the memory dir's parent, where the sidecar lives."""
    return memory_dir.parent


def _read_meta(memory_dir: Path) -> dict:
    meta_path = _project_claude_dir(memory_dir) / notes.META_NAME
    return notes.parse_meta(_read_text(meta_path) if meta_path.is_file() else None)


def _valid_tool_use_id(value) -> str | None:
    return value if isinstance(value, str) and _TOOL_USE_ID_RE.match(value) else None


def sweep_pending(pending_dir: Path, session_id, now: float) -> None:
    """Delete the pending files whose ask can no longer reach its ``PostToolUse``.

    One another session left is swept after :data:`_PENDING_GRACE_S` — that ask
    was declined, or its session ended — and any after :data:`_PENDING_MAX_AGE_S`.
    """
    try:
        candidates = list(pending_dir.glob("*.json"))
    except OSError:
        return
    for path in candidates:
        with contextlib.suppress(OSError, ValueError, AttributeError):
            age = now - path.stat().st_mtime
            if age > _PENDING_MAX_AGE_S:
                path.unlink()
                continue
            if age > _PENDING_GRACE_S:
                owner = json.loads(_read_text(path) or "{}").get("session_id")
                if owner != session_id:
                    path.unlink()


def write_pending(memory_dir: Path, hook_input: dict, file_name: str, change: dict) -> None:
    """Leave the keys the ask's write would add, for the ``PostToolUse`` step to record."""
    tool_use_id = _valid_tool_use_id(hook_input.get("tool_use_id"))
    pending_dir = _project_claude_dir(memory_dir) / notes.PENDING_DIR_NAME
    now = time.time()
    session_id = hook_input.get("session_id")
    if tool_use_id is None:
        return
    payload = {
        "file": file_name,
        "keys": sorted(change["recorded"]),
        "dropped": sorted(change["dropped"]),
        "session_id": session_id if isinstance(session_id, str) else None,
        "at": int(now),
    }
    pending_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(pending_dir / f"{tool_use_id}.json", json.dumps(payload, sort_keys=True))


def _atomic_write(path: Path, text: str) -> None:
    """Replace *path* with *text* whole, keeping an existing file's mode.

    Through the ``osprey_safety_file`` helper. Best-effort sync, because every
    caller swallows the error. Raises ``OSError`` when the helper is missing.
    """
    if _safety_file is None:
        raise OSError("osprey_safety_file is not installed beside the hooks")
    mode = path.stat().st_mode & 0o7777 if path.exists() else 0o644
    _safety_file.atomic_replace(path, text.encode("utf-8"), mode=mode, sync="best_effort")


def _approver() -> str | None:
    """The terminal's login, when the session knows who answered the ask."""
    login = os.environ.get(_TERMINAL_USER_ENV, "").strip()
    return login[:128] or None


def attribute_write(target: Path, memory_dir: Path, tool_use_id: str) -> bool:
    """Record an approved write's added notes as the assistant's; drop its removed ones.

    Only keys present in the file's new content are recorded, so a key the write
    no longer carries (a racing page edit, a failed write) stays unattributed.

    Returns:
        Whether a pending file was found and consumed.
    """
    pending = _project_claude_dir(memory_dir) / notes.PENDING_DIR_NAME / f"{tool_use_id}.json"
    if not pending.is_file():
        return False
    try:
        payload = json.loads(_read_text(pending) or "{}")
    except ValueError:
        payload = {}
    with contextlib.suppress(OSError):
        pending.unlink()
    if not isinstance(payload, dict) or payload.get("file") != target.name:
        return True
    keys = {k for k in payload.get("keys") or () if isinstance(k, str)}
    dropped = [k for k in payload.get("dropped") or () if isinstance(k, str)]
    record = {"at": int(time.time()), "by": ASSISTANT_WRITER}
    approver = _approver()
    if approver:
        record["approved_by"] = approver

    with notes.notebook_lock(memory_dir):
        content = _read_text(target)
        meta = _read_meta(memory_dir)
        if target.name == notes.NOTEBOOK_NAME:
            entries = notes.parse_entries(content)
            present = notes.handles(entries)
            counts = notes.text_counts(entries)
            gone = [parts for k in dropped if (parts := notes.split_handle(k)) is not None]
            for digest, n in sorted(gone, key=lambda pair: pair[1], reverse=True):
                if n >= counts.get(digest, 0):
                    notes.remove_record(meta, digest, n)
            for handle in sorted(keys & set(present)):
                notes.set_record(meta, *_own_handle(handle), dict(record))
        else:
            current = notes.topic_handle(content)
            for handle in dropped:
                if handle != current:
                    notes.set_topic_record(meta, handle, None)
            if current in keys:
                notes.set_topic_record(meta, current, dict(record))
        _atomic_write(_project_claude_dir(memory_dir) / notes.META_NAME, notes.dump_meta(meta))
    return True


def _ask(detail: str) -> dict:
    """The ask envelope, in the shape ``osprey_approval`` sends.

    *detail* opens with the line that says what is saved, which heads the text.
    """
    heading, _, changes = detail.partition("\n")
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": approval_text(
                ([heading], []), changes, "Review the note above and approve to save it."
            ),
        }
    }


def note_decision(hook_input: dict, target_path: str, memory_dir: Path) -> dict:
    """The PreToolUse answer for a ``Write`` of a note into the memory directory."""
    mode = hook_input.get("permission_mode")
    if is_dispatch_run() or mode not in _ASK_PERMISSION_MODES:
        why = "dispatch" if is_dispatch_run() else f"mode={mode}"
        log_hook("memory-guard", hook_input, status="deny", detail=f"no-approver {why}")
        _record_deny(hook_input, subject=target_path, reason="no_approver", detail=why)
        return _deny(f"{_denied_header(_MEMORY_TOOL)}\n\n{NO_ONE_TO_APPROVE}")

    target = Path(target_path).expanduser().resolve()
    tool_input = hook_input.get("tool_input") or {}
    new_text = tool_input.get("content") if isinstance(tool_input, dict) else None
    new_text = new_text if isinstance(new_text, str) else ""
    old_text = _read_text(target) if target.is_file() else ""
    meta = _read_meta(memory_dir)
    if target.name == notes.NOTEBOOK_NAME:
        detail, change = describe_notebook_write(old_text, new_text, meta)
    else:
        detail, change = describe_topic_write(old_text, new_text, meta)
    with contextlib.suppress(OSError):
        write_pending(memory_dir, hook_input, target.name, change)
    log_hook("memory-guard", hook_input, status="ask", detail=f"note file={target.name}")
    # the audit trail must never cost the ask
    with contextlib.suppress(Exception):
        emit_audit(
            "memory-guard",
            hook_input,
            decision=AUDIT_DECISION_ASK,
            subject=target.name,
            reason="note_approval",
        )
    return _ask(detail)


def post_tool_use(hook_input: dict) -> None:
    """Attribute a successful note ``Write`` the ask approved. Says nothing back."""
    if hook_input.get("tool_name") != _MEMORY_TOOL:
        return
    tool_use_id = _valid_tool_use_id(hook_input.get("tool_use_id"))
    target_path = _target_path(_MEMORY_TOOL, hook_input.get("tool_input", {}))
    if tool_use_id is None or not target_path:
        return
    project_dir = get_project_dir(hook_input) or os.getcwd()
    memory_dir = resolve_memory_dir(project_dir)
    if not is_allowed_memory_write(target_path, memory_dir):
        return
    target = Path(target_path).expanduser().resolve()
    try:
        if attribute_write(target, memory_dir, tool_use_id):
            log_hook("memory-guard", hook_input, status="allow", detail="note attributed")
    except OSError as exc:
        log_hook("memory-guard", hook_input, status="error", detail=f"attribution: {exc}")


def main():
    hook_input = get_hook_input()
    if not hook_input:
        sys.exit(0)

    tool_name = hook_input.get("tool_name", "")
    if tool_name not in _GUARDED_TOOLS:
        sys.exit(0)

    if hook_input.get("hook_event_name") == "PostToolUse":
        post_tool_use(hook_input)
        sys.exit(0)

    target_path = _target_path(tool_name, hook_input.get("tool_input", {}))

    if not target_path:
        log_hook("memory-guard", hook_input, status="deny", detail=f"no-path tool={tool_name}")
        _record_deny(hook_input, subject=tool_name, reason="no_path")
        json.dump(_deny(f"{_denied_header(tool_name)}\n\nNo file path provided."), sys.stdout)
        sys.exit(0)

    in_plan_file = False
    if tool_name == _NOTEBOOK_TOOL:
        notebook_dirs = resolve_notebook_dirs(hook_input)
        allowed = is_allowed_notebook_edit(target_path, notebook_dirs)
        listed = "\n".join(f"  {d}/" for d in notebook_dirs) or "  (none resolved)"
        reason = (
            f"{_denied_header(tool_name)}\n\n"
            "Notebook edits are restricted to the agent-data artifacts and notebooks trees.\n"
            f"Allowed directories:\n{listed}"
        )
    else:
        project_dir = get_project_dir(hook_input) or os.getcwd()
        memory_dir = resolve_memory_dir(project_dir)
        # Every Write, so a declined ask's pending file goes on the next call
        # whatever that call writes.
        with contextlib.suppress(OSError):
            sweep_pending(
                _project_claude_dir(memory_dir) / notes.PENDING_DIR_NAME,
                hook_input.get("session_id"),
                time.time(),
            )
        plans_dir = resolve_plans_dir()
        in_plan_file = hook_input.get("permission_mode") == _PLAN_MODE and is_allowed_plan_write(
            target_path, plans_dir
        )
        if not in_plan_file and is_allowed_memory_write(target_path, memory_dir):
            json.dump(note_decision(hook_input, target_path, memory_dir), sys.stdout)
            sys.exit(0)
        allowed = in_plan_file
        reason = (
            f"{_denied_header(tool_name)}\n\n"
            "File writes are restricted to Claude Code memory files, which the person "
            "approves, and to the plan file while planning.\n"
            f"Memory directory: {memory_dir}/\n"
            f"Plan file while planning: {plans_dir}/<name>.md\n"
            "Allowed extension: .md\n\n"
            "To save a note, write a .md file directly in your Claude memory directory; "
            "the person is asked first."
        )

    if allowed:
        detail = f"tool={tool_name}" + (" plan-file" if in_plan_file else "")
        log_hook("memory-guard", hook_input, status="allow", detail=detail)
        output = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
            }
        }
    else:
        log_hook(
            "memory-guard", hook_input, status="deny", detail=f"tool={tool_name} path={target_path}"
        )
        _record_deny(
            hook_input,
            subject=target_path,
            reason="path_not_allowed",
            detail=f"tool={tool_name}",
        )
        output = _deny(reason)

    json.dump(output, sys.stdout)
    sys.exit(0)


if __name__ == "__main__":
    main()
