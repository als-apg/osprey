"""Claude Memory Service — the notebook view of Claude Code's native memory files.

The notes in ``<config-dir>/projects/<encoded>/memory/MEMORY.md`` and its
topic files, each named by a handle, with who wrote it. Stateless service class
instantiated per-request with a project directory.

What a note is — the parser, the handles and the attribution sidecar — is
defined once, in the ``osprey_notes_entries.py`` hook library the memory guard
also ships; this service loads that same package-data file by path.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import osprey.templates
from osprey.agent_runner.project_paths import claude_project_dir
from osprey.utils.module_loading import load_by_path
from osprey_connectors.safety_file import atomic_replace

logger = logging.getLogger(__name__)

#: The line count after which Claude Code stops loading ``MEMORY.md`` into the agent's context.
MEMORY_TRUNCATION_LIMIT = 200

#: The writer the memory guard records for a note the assistant saved; never a person's.
ASSISTANT_WRITER = "assistant"


class MemoryValidationError(Exception):
    """Raised for invalid filenames or content."""


class NoteConflictError(Exception):
    """Raised when a note handle no longer names a note: the notebook changed since it was read."""


#: The shared note definition, shipped to the hooks as ``.claude/hooks/osprey_notes_entries.py``.
NOTES_ENTRIES_PATH = (
    Path(osprey.templates.__file__).parent
    / "claude_code"
    / "claude"
    / "hooks"
    / "osprey_notes_entries.py"
)

_NOTEBOOK_FILE_MODE = 0o644


@functools.cache
def notes_entries() -> ModuleType:
    """The shared note definition, loaded once from its package-data file."""
    return load_by_path(NOTES_ENTRIES_PATH, "osprey_notes_entries_")


class ClaudeMemoryService:
    """The notebook the settings page shows and edits.

    Instantiated per-request with the project directory. All methods are
    synchronous since the web terminal runs them in a thread pool.
    """

    def __init__(self, project_dir: str | Path) -> None:
        self._project_dir = Path(project_dir).resolve()

    def _resolve_memory_dir(self) -> Path:
        """Return the Claude Code memory directory for this project.

        Claude Code stores memory files in
        ``<config-dir>/projects/<encoded>/memory/``;
        see :func:`osprey.agent_runner.project_paths.claude_project_dir` for
        how the root and the encoded name are resolved.
        """
        return claude_project_dir(self._project_dir) / "memory"

    # ── Notes ─────────────────────────────────────────────────────────
    #
    # Every field these methods return names a note by its handle and shows its
    # text; none carries a file name or a path.

    def list_notes(self) -> dict:
        """The notebook: every note in file order, then topic notes no index line links.

        An index line linking a topic file is served as that topic note, shown
        by its link title and hook; the topic file's content is its text and it
        is marked read-when-relevant. ``past_load_limit`` marks a note that
        reaches past the line where the assistant stops loading the notebook.
        """
        text = self._read_notebook()
        return {
            "items": self._items(text, self._read_meta(), self._topic_files()),
            "past_load_limit": len(text.splitlines()) > MEMORY_TRUNCATION_LIMIT,
            "line_limit": MEMORY_TRUNCATION_LIMIT,
        }

    def add_note(self, text: str, by: str) -> dict:
        """Append a note to the notebook, written by *by*; returns the new note."""
        ne = notes_entries()
        formatted = self._formatted(text)
        with self._locked():
            old = self._read_notebook()
            base = old.rstrip()
            new = f"{base}\n{formatted}\n" if base else f"{formatted}\n"
            entries = ne.parse_entries(new)
            if not entries or entries[-1].text != formatted:
                raise MemoryValidationError("The note could not be added as one note.")
            handle = ne.handles(entries)[-1]
            meta = self._read_meta()
            digest, n = ne.split_handle(handle)
            ne.insert_record(meta, digest, n, _record(by))
            self._write_notebook(new)
            self._write_meta(meta)
            return self._served(new, meta, handle)

    def edit_note(self, handle: str, text: str, by: str) -> dict:
        """Replace the note named by *handle* with *text*, written by *by*.

        Raises:
            NoteConflictError: the handle no longer names a note.
            MemoryValidationError: the handle is malformed or the text is empty.
        """
        ne = notes_entries()
        formatted = self._formatted(text)
        if handle.startswith(ne.TOPIC_PREFIX):
            return self._edit_topic(handle, text, by)
        target = self._entry_handle(handle)
        with self._locked():
            old = self._read_notebook()
            entries = ne.parse_entries(old)
            index = self._find(ne.handles(entries), handle)
            entry = entries[index]
            lines = ne.split_lines(old)
            new = "\n".join(lines[: entry.start] + formatted.split("\n") + lines[entry.end :])
            new_entries = ne.parse_entries(new)
            if len(new_entries) != len(entries) or new_entries[index].text != formatted:
                raise MemoryValidationError("The note could not be saved as one note.")
            new_handle = ne.handles(new_entries)[index]
            meta = self._read_meta()
            ne.remove_record(meta, *target)
            ne.insert_record(meta, *ne.split_handle(new_handle), _record(by))
            self._write_notebook(new)
            self._write_meta(meta)
            return self._served(new, meta, new_handle)

    def delete_note(self, handle: str) -> dict:
        """Delete the note named by *handle*; a topic note goes with its index line.

        Raises:
            NoteConflictError: the handle no longer names a note.
            MemoryValidationError: the handle is malformed.
        """
        ne = notes_entries()
        if handle.startswith(ne.TOPIC_PREFIX):
            return self._delete_topic(handle)
        target = self._entry_handle(handle)
        with self._locked():
            old = self._read_notebook()
            entries = ne.parse_entries(old)
            entry = entries[self._find(ne.handles(entries), handle)]
            meta = self._read_meta()
            ne.remove_record(meta, *target)
            self._write_notebook(_without_spans(ne.split_lines(old), [entry]))
            self._write_meta(meta)
        return {"handle": handle, "deleted": True}

    # ── Topic notes ───────────────────────────────────────────────────

    def _edit_topic(self, handle: str, text: str, by: str) -> dict:
        ne = notes_entries()
        body = ne.normalize(text)
        with self._locked():
            name = self._find_topic(handle)
            path = self._resolve_memory_dir() / name
            frontmatter, _ = ne.split_frontmatter(path.read_text(encoding="utf-8"))
            content = f"{frontmatter}{body}\n"
            new_handle = ne.topic_handle(content)
            meta = self._read_meta()
            ne.set_topic_record(meta, handle, None)
            ne.set_topic_record(meta, new_handle, _record(by))
            self._write_text(path, content)
            self._write_meta(meta)
            return self._served(self._read_notebook(), meta, new_handle)

    def _delete_topic(self, handle: str) -> dict:
        ne = notes_entries()
        with self._locked():
            name = self._find_topic(handle)
            old = self._read_notebook()
            entries = ne.parse_entries(old)
            linking = [
                (entry, entry_handle)
                for entry, entry_handle in zip(entries, ne.handles(entries), strict=True)
                if (link := ne.index_link(entry)) and link[1] == name
            ]
            meta = self._read_meta()
            for _, entry_handle in sorted(
                linking, key=lambda pair: ne.split_handle(pair[1])[1], reverse=True
            ):
                ne.remove_record(meta, *ne.split_handle(entry_handle))
            ne.set_topic_record(meta, handle, None)
            if linking:
                self._write_notebook(
                    _without_spans(ne.split_lines(old), [entry for entry, _ in linking])
                )
            (self._resolve_memory_dir() / name).unlink()
            self._write_meta(meta)
        return {"handle": handle, "deleted": True}

    def _find_topic(self, handle: str) -> str:
        ne = notes_entries()
        for name, content in sorted(self._topic_files().items()):
            if ne.topic_handle(content) == handle:
                return name
        raise NoteConflictError("That note has changed since the notebook was read.")

    # ── Notebook plumbing ─────────────────────────────────────────────

    def _items(self, text: str, meta: dict, topics: dict[str, str]) -> list[dict]:
        ne = notes_entries()
        entries = ne.parse_entries(text)
        items: list[dict] = []
        linked: set[str] = set()
        for entry, handle in zip(entries, ne.handles(entries), strict=True):
            past = entry.end > MEMORY_TRUNCATION_LIMIT
            link = ne.index_link(entry)
            if link and link[1] in topics and link[1] not in linked:
                title, name, hook = link
                linked.add(name)
                items.append(_topic_item(topics[name], title, hook, entry.group, past, meta))
                continue
            record = ne.entry_record(meta, *ne.split_handle(handle))
            items.append(
                {
                    "handle": handle,
                    "kind": "entry",
                    "text": ne.display_text(entry),
                    "group": entry.group,
                    "read_when_relevant": False,
                    "past_load_limit": past,
                    **_writer(record),
                }
            )
        for name, content in sorted(topics.items()):
            if name not in linked:
                title = ne.topic_title(content)
                items.append(_topic_item(content, title, "", None, False, meta))
        return items

    def _served(self, text: str, meta: dict, handle: str) -> dict:
        for item in self._items(text, meta, self._topic_files()):
            if item["handle"] == handle:
                return item
        return {"handle": handle}

    def _topic_files(self) -> dict[str, str]:
        ne = notes_entries()
        memory_dir = self._resolve_memory_dir()
        if not memory_dir.is_dir():
            return {}
        return {
            path.name: path.read_text(encoding="utf-8")
            for path in sorted(memory_dir.glob("*.md"))
            if path.is_file() and ne.is_topic_file(path.name)
        }

    @staticmethod
    def _formatted(text: str) -> str:
        formatted: str = notes_entries().format_entry(text if isinstance(text, str) else "")
        if not formatted:
            raise MemoryValidationError("A note needs some text.")
        return formatted

    @staticmethod
    def _entry_handle(handle: str) -> tuple[str, int]:
        target: tuple[str, int] | None = notes_entries().split_handle(handle)
        if target is None:
            raise MemoryValidationError("That is not a note handle.")
        return target

    @staticmethod
    def _find(handles: list[str], handle: str) -> int:
        if handle not in handles:
            raise NoteConflictError("That note has changed since the notebook was read.")
        return handles.index(handle)

    def _notebook_path(self) -> Path:
        name: str = notes_entries().NOTEBOOK_NAME
        return self._resolve_memory_dir() / name

    def _meta_path(self) -> Path:
        name: str = notes_entries().META_NAME
        return self._resolve_memory_dir().parent / name

    def _read_notebook(self) -> str:
        path = self._notebook_path()
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def _read_meta(self) -> dict:
        path = self._meta_path()
        raw = path.read_text(encoding="utf-8") if path.is_file() else None
        meta: dict = notes_entries().parse_meta(raw)
        return meta

    def _write_notebook(self, text: str) -> None:
        self._write_text(self._notebook_path(), text)

    def _write_meta(self, meta: dict) -> None:
        self._write_text(self._meta_path(), notes_entries().dump_meta(meta))

    @staticmethod
    def _write_text(path: Path, text: str) -> None:
        mode = path.stat().st_mode & 0o7777 if path.exists() else _NOTEBOOK_FILE_MODE
        atomic_replace(path, text.encode("utf-8"), mode=mode)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the notebook lock beside ``MEMORY.md`` for one read-modify-write."""
        memory_dir = self._resolve_memory_dir()
        memory_dir.mkdir(parents=True, exist_ok=True)
        with notes_entries().notebook_lock(memory_dir):
            yield


def _record(by: str) -> dict:
    """An attribution record for a note written now by *by*."""
    return {"at": int(time.time()), "by": by}


def _writer(record: dict | None) -> dict:
    """The writer fields of a served note; all ``None`` when nobody recorded it."""
    record = record or {}
    return {
        "writer": record.get("by"),
        "approved_by": record.get("approved_by"),
        "at": record.get("at"),
    }


def _topic_item(
    content: str, title: str | None, hook: str, group: str | None, past: bool, meta: dict
) -> dict:
    """A topic note as served: its title and hook, and its content as the text."""
    ne = notes_entries()
    handle = ne.topic_handle(content)
    _, body = ne.split_frontmatter(content)
    return {
        "handle": handle,
        "kind": "topic",
        "title": title,
        "summary": ne.show_links(hook),
        "text": ne.show_links(body.strip()),
        "group": group,
        "read_when_relevant": True,
        "past_load_limit": past,
        **_writer(ne.topic_record(meta, handle)),
    }


def _without_spans(lines: list[str], entries: list) -> str:
    """The notebook *lines* without the line spans of *entries*, leaving no doubled blank line."""
    for entry in sorted(entries, key=lambda e: e.start, reverse=True):
        del lines[entry.start : entry.end]
        at = entry.start
        if at < len(lines) and not lines[at].strip() and (at == 0 or not lines[at - 1].strip()):
            del lines[at]
    return "\n".join(lines)
