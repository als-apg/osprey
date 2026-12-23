"""
---
name: Notes Entries
description: Parse the assistant's notebook into entries, name each by a stable handle, and keep its writers
summary: The one definition of a note, shared by the memory guard and the settings page's notebook
event: PreToolUse, PostToolUse
---

The notebook is ``MEMORY.md`` in the project's Claude Code memory directory.
This module is the single definition of what a note in it is, read by the
memory guard (to show and attribute what an assistant write changes) and by the
web terminal's notes service (which loads this same file by path). It uses the
standard library only and has no side effects at import.

```
  MEMORY.md text
        │
        ▼
  parse_entries ──► Entry(text, group, start, end, bullet)
        │                  │
        │                  ▼
        │            entry_hash(text) ──► handle "<hash>:<n>"
        │                                   (n = occurrence among equal texts)
        ▼
  recorded_keys(file, old, new) ──► handles a write adds
        │
        ▼
  notes_meta.json  { entries: {hash: [record | null, ...]},
                     topics:  {hash: record} }
```

Entry unit: a top-level bullet with its indented and continuation lines, or a
paragraph of other non-blank lines. Headings are section labels (the group of
the entries under them), never entries. A topic note is another ``.md`` file
in the memory directory; its handle is ``topic:<hash of its content>``.

Attribution lives in the sidecar, never in ``MEMORY.md``: each entry hash maps
to a list of ``{at, by, approved_by?}`` records consumed in occurrence order,
``null`` standing for an occurrence nobody recorded. An entry with no record
has no known writer.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:  # not on Windows; the notebook lock is then advisory-free
    fcntl = None  # type: ignore[assignment]  # the module is absent

#: The notebook file the assistant loads at session start.
NOTEBOOK_NAME = "MEMORY.md"
#: The attribution sidecar, in the project's Claude dir (the memory dir's parent).
META_NAME = "notes_meta.json"
#: Pending agent-write keys, one file per tool use, in the project's Claude dir.
PENDING_DIR_NAME = ".notes_pending"
#: The lock every notebook writer takes, beside ``MEMORY.md``.
LOCK_NAME = ".notes.lock"
#: The prefix that marks a topic-note handle.
TOPIC_PREFIX = "topic:"
#: Mode of the lock file: every notebook writer opens it.
_LOCK_FILE_MODE = 0o644

_META_VERSION = 1
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_BULLET_RE = re.compile(r"^([-*+]|\d+[.)])\s+")
_TOPIC_FILE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*\.md$")
_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)\s]*)\)")
_INDEX_RE = re.compile(
    r"^(?:[-*+]|\d+[.)])\s+\[([^\]]+)\]\(([^)\s]+)\)\s*(?:[—–:-]+\s*)?(.*)$", re.DOTALL
)
_HANDLE_RE = re.compile(r"^([0-9a-f]{64}):(\d+)$")
_FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n?", re.DOTALL)


@contextlib.contextmanager
def notebook_lock(memory_dir: Path) -> Iterator[None]:
    """Hold :data:`LOCK_NAME` beside ``MEMORY.md``, the lock every notebook writer takes."""
    if fcntl is None:
        yield
        return
    fd = os.open(memory_dir / LOCK_NAME, os.O_RDWR | os.O_CREAT, _LOCK_FILE_MODE)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@dataclass(frozen=True)
class Entry:
    """One note in the notebook.

    ``start``/``end`` are the half-open line span of the entry in the parsed
    text; ``group`` is the nearest heading above it, or ``None``.
    """

    text: str
    group: str | None
    start: int
    end: int
    bullet: bool


def normalize(text: str) -> str:
    """Line endings as ``\\n`` and no trailing whitespace: the text a hash covers."""
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip()


def entry_hash(text: str) -> str:
    """The sha256 of the normalized entry or topic text, in hex."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def split_lines(text: str) -> list[str]:
    """The notebook's lines with normalized line endings, as :func:`parse_entries` counts them."""
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def parse_entries(text: str) -> list[Entry]:
    """Split notebook text into entries, in file order."""
    lines = split_lines(text)
    entries: list[Entry] = []
    group: str | None = None
    current: list[str] = []
    start = 0
    bullet = False

    def close(end: int) -> None:
        nonlocal current
        if current:
            body = "\n".join(line.rstrip() for line in current).rstrip()
            entries.append(Entry(body, group, start, end, bullet))
        current = []

    index = 0
    while index < len(lines):
        line = lines[index]
        heading = _HEADING_RE.match(line)
        if heading:
            close(_span_end(lines, index))
            group = heading.group(1).strip() or None
        elif not line.strip():
            following = _next_nonblank(lines, index)
            continues = (
                bullet and current and following is not None and lines[following][:1] in (" ", "\t")
            )
            if not continues:
                close(_span_end(lines, index))
        elif _BULLET_RE.match(line):
            close(_span_end(lines, index))
            current, start, bullet = [line], index, True
        elif current:
            current.append(line)
        else:
            current, start, bullet = [line], index, False
        index += 1
    close(_span_end(lines, len(lines)))
    return entries


def _next_nonblank(lines: list[str], index: int) -> int | None:
    for following in range(index + 1, len(lines)):
        if lines[following].strip():
            return following
    return None


def _span_end(lines: list[str], index: int) -> int:
    """The end of an entry closed at *index*: just past its last non-blank line."""
    end = index
    while end > 0 and not lines[end - 1].strip():
        end -= 1
    return end


def handles(entries: list[Entry]) -> list[str]:
    """The ``<hash>:<n>`` handle of each entry, n counting earlier entries of equal text."""
    seen: dict[str, int] = {}
    out = []
    for entry in entries:
        digest = entry_hash(entry.text)
        n = seen.get(digest, 0)
        seen[digest] = n + 1
        out.append(f"{digest}:{n}")
    return out


def text_counts(entries: list[Entry]) -> Counter[str]:
    """How many entries carry each text, by :func:`entry_hash`."""
    return Counter(entry_hash(entry.text) for entry in entries)


def split_handle(handle: str) -> tuple[str, int] | None:
    """``(hash, n)`` for an entry handle, ``None`` for anything else."""
    match = _HANDLE_RE.match(handle)
    return (match.group(1), int(match.group(2))) if match else None


def topic_handle(content: str) -> str:
    """The handle of a topic note: its prefix and the hash of its content."""
    return f"{TOPIC_PREFIX}{entry_hash(content)}"


def is_topic_file(name: str) -> bool:
    """Whether *name* is a topic-note file in the memory directory."""
    return name != NOTEBOOK_NAME and bool(_TOPIC_FILE_RE.match(name))


def index_link(entry: Entry) -> tuple[str, str, str] | None:
    """``(title, target, hook)`` when the entry is an index line linking a topic file."""
    if not entry.bullet:
        return None
    match = _INDEX_RE.match(entry.text)
    if not match or not is_topic_file(match.group(2)):
        return None
    return match.group(1).strip(), match.group(2), " ".join(match.group(3).split())


def display_text(entry: Entry) -> str:
    """The entry as a reader sees it: no list marker, links shown by their title."""
    lines = entry.text.split("\n")
    if entry.bullet:
        lines[0] = _BULLET_RE.sub("", lines[0], count=1)
        lines = [lines[0]] + [line.strip() for line in lines[1:]]
    return show_links("\n".join(lines))


def show_links(text: str) -> str:
    """*text* with every Markdown link shown by its title, never its target."""
    return _LINK_RE.sub(lambda m: m.group(1), text)


def format_entry(text: str) -> str:
    """Note text as a notebook bullet: blank lines dropped, continuation indented."""
    lines = [line.rstrip() for line in split_lines(text) if line.strip()]
    if not lines:
        return ""
    return "\n".join([f"- {lines[0].strip()}"] + [f"  {line.strip()}" for line in lines[1:]])


def split_frontmatter(content: str) -> tuple[str, str]:
    """``(frontmatter, body)`` of a topic file; the frontmatter is ``""`` when absent."""
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return "", text
    return match.group(0), text[match.end() :]


def topic_title(content: str) -> str | None:
    """A topic file's own title: its frontmatter ``name``, else its first heading."""
    frontmatter, body = split_frontmatter(content)
    for line in frontmatter.split("\n"):
        if line.startswith("name:"):
            name = line.removeprefix("name:").strip().strip("'\"")
            if name:
                return name
    for line in body.split("\n"):
        heading = _HEADING_RE.match(line)
        if heading and heading.group(1).strip():
            return heading.group(1).strip()
    return None


def recorded_keys(file_name: str, old_text: str, new_text: str) -> set[str]:
    """The keys a write of *new_text* over *old_text* adds, to be attributed to it.

    For the notebook, one ``<hash>:<n>`` per entry occurrence the new text has
    beyond the old; for a topic file, its topic handle when the content changed.
    """
    if file_name != NOTEBOOK_NAME:
        if normalize(old_text) == normalize(new_text):
            return set()
        return {topic_handle(new_text)}
    before = text_counts(parse_entries(old_text))
    keys = set()
    for handle in handles(parse_entries(new_text)):
        digest, n = split_handle(handle) or ("", 0)
        if n >= before.get(digest, 0):
            keys.add(handle)
    return keys


# ── Sidecar ───────────────────────────────────────────────────────────


def empty_meta() -> dict:
    """A sidecar with no records."""
    return {"version": _META_VERSION, "entries": {}, "topics": {}}


def parse_meta(raw: str | None) -> dict:
    """The sidecar from its JSON text; missing or unreadable text reads as no records."""
    if not raw:
        return empty_meta()
    try:
        data = json.loads(raw)
    except ValueError:
        return empty_meta()
    if not isinstance(data, dict):
        return empty_meta()
    meta = empty_meta()
    entries = data.get("entries")
    if isinstance(entries, dict):
        meta["entries"] = {
            str(k): [r if isinstance(r, dict) else None for r in v]
            for k, v in entries.items()
            if isinstance(v, list)
        }
    topics = data.get("topics")
    if isinstance(topics, dict):
        meta["topics"] = {str(k): v for k, v in topics.items() if isinstance(v, dict)}
    return meta


def dump_meta(meta: dict) -> str:
    """The sidecar as JSON text, keys sorted, empty record lists dropped."""
    entries = {k: v for k, v in meta.get("entries", {}).items() if any(r is not None for r in v)}
    out = {"version": _META_VERSION, "entries": entries, "topics": meta.get("topics", {})}
    return json.dumps(out, indent=2, sort_keys=True) + "\n"


def entry_record(meta: dict, digest: str, n: int) -> dict | None:
    """The record of occurrence *n* of the entry text with hash *digest*, if any."""
    records = meta["entries"].get(digest, [])
    return records[n] if n < len(records) else None


def insert_record(meta: dict, digest: str, n: int, record: dict | None) -> None:
    """Record a new occurrence *n*; later occurrences of the same text move up one."""
    records = meta["entries"].setdefault(digest, [])
    while len(records) < n:
        records.append(None)
    records.insert(n, record)
    _trim(meta, digest)


def remove_record(meta: dict, digest: str, n: int) -> None:
    """Forget occurrence *n*; later occurrences of the same text move down one."""
    records = meta["entries"].get(digest)
    if records is None:
        return
    if n < len(records):
        records.pop(n)
    _trim(meta, digest)


def set_record(meta: dict, digest: str, n: int, record: dict) -> None:
    """Attribute the existing occurrence *n*, leaving the others in place."""
    records = meta["entries"].setdefault(digest, [])
    while len(records) <= n:
        records.append(None)
    records[n] = record


def _trim(meta: dict, digest: str) -> None:
    records = meta["entries"].get(digest, [])
    while records and records[-1] is None:
        records.pop()
    if not records:
        meta["entries"].pop(digest, None)


def topic_record(meta: dict, handle: str) -> dict | None:
    """The record of the topic note with *handle*, if any."""
    record = meta["topics"].get(handle.removeprefix(TOPIC_PREFIX))
    return record if isinstance(record, dict) else None


def set_topic_record(meta: dict, handle: str, record: dict | None) -> None:
    """Attribute the topic note with *handle*, or forget it when *record* is ``None``."""
    key = handle.removeprefix(TOPIC_PREFIX)
    if record is None:
        meta["topics"].pop(key, None)
    else:
        meta["topics"][key] = record
