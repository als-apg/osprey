"""Tests for the notebook view of :class:`ClaudeMemoryService`.

The notebook is ``MEMORY.md``; each note is named by a handle and carries the
writer the page's sidecar recorded for it, never a file name or a path.
"""

from __future__ import annotations

import fcntl
import json
import threading
from pathlib import Path

import pytest

from osprey.agent_runner.project_paths import claude_project_dir
from osprey.interfaces.web_terminal import claude_memory_service
from osprey.interfaces.web_terminal.claude_memory_service import (
    MEMORY_TRUNCATION_LIMIT,
    NOTES_ENTRIES_PATH,
    ClaudeMemoryService,
    MemoryValidationError,
    NoteConflictError,
    notes_entries,
)


@pytest.fixture()
def fake_home(tmp_path, monkeypatch):
    """Aim the Claude Code state root at a temp directory."""
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    return tmp_path


@pytest.fixture()
def project(tmp_path, fake_home):  # noqa: ARG001
    path = tmp_path / "proj"
    path.mkdir()
    return path


@pytest.fixture()
def service(project):
    return ClaudeMemoryService(project)


@pytest.fixture()
def memory_dir(project):
    path = claude_project_dir(project) / "memory"
    path.mkdir(parents=True)
    return path


def _notebook(memory_dir: Path) -> str:
    return (memory_dir / "MEMORY.md").read_text(encoding="utf-8")


def _items(service: ClaudeMemoryService) -> list[dict]:
    return service.list_notes()["items"]


# ── The shared definition ─────────────────────────────────────────────


def test_the_service_loads_the_hook_library_by_path():
    ne = notes_entries()
    assert Path(ne.__file__).resolve() == NOTES_ENTRIES_PATH.resolve()
    assert NOTES_ENTRIES_PATH.name == "osprey_notes_entries.py"


def test_entries_are_bullets_with_continuations_and_paragraphs():
    ne = notes_entries()
    text = (
        "# Memory\n\n"
        "## Beam\n"
        "- first note\n"
        "  continued here\n"
        "- second note\n\n"
        "A loose paragraph\n"
        "over two lines\n\n"
        "## Vacuum\n"
        "* third\n"
    )
    entries = ne.parse_entries(text)
    assert [e.text for e in entries] == [
        "- first note\n  continued here",
        "- second note",
        "A loose paragraph\nover two lines",
        "* third",
    ]
    assert [e.group for e in entries] == ["Beam", "Beam", "Beam", "Vacuum"]


def test_headings_are_never_entries():
    ne = notes_entries()
    assert ne.parse_entries("## Only a heading\n") == []


def test_the_hash_ignores_trailing_whitespace_and_line_endings():
    ne = notes_entries()
    assert ne.entry_hash("- a\r\n  b  \n") == ne.entry_hash("- a\n  b")


def test_identical_entries_get_distinct_occurrence_handles():
    ne = notes_entries()
    entries = ne.parse_entries("- same\n- other\n- same\n")
    handles = ne.handles(entries)
    digest = ne.entry_hash("- same")
    assert handles[0] == f"{digest}:0"
    assert handles[2] == f"{digest}:1"


def test_recorded_keys_names_the_added_occurrences():
    ne = notes_entries()
    old = "- keep\n- same\n"
    new = "- keep\n- same\n- same\n- fresh\n"
    keys = ne.recorded_keys("MEMORY.md", old, new)
    assert keys == {f"{ne.entry_hash('- same')}:1", f"{ne.entry_hash('- fresh')}:0"}


def test_recorded_keys_for_a_topic_file_is_its_topic_handle():
    ne = notes_entries()
    assert ne.recorded_keys("beam.md", "old", "new") == {ne.topic_handle("new")}
    assert ne.recorded_keys("beam.md", "same\n", "same") == set()


def test_an_unreadable_sidecar_reads_as_no_records():
    ne = notes_entries()
    assert ne.parse_meta("{not json") == ne.empty_meta()
    assert ne.parse_meta(None) == ne.empty_meta()


# ── list_notes ────────────────────────────────────────────────────────


def test_an_empty_notebook_lists_nothing(service):
    notes = service.list_notes()
    assert notes["items"] == []
    assert notes["past_load_limit"] is False
    assert notes["line_limit"] == MEMORY_TRUNCATION_LIMIT


def test_an_entry_written_outside_the_service_has_no_writer(service, memory_dir):
    service.add_note("by the page", by="carol")
    with (memory_dir / "MEMORY.md").open("a", encoding="utf-8") as fh:
        fh.write("- appended by hand\n")
    items = _items(service)
    assert [i["text"] for i in items] == ["by the page", "appended by hand"]
    assert items[0]["writer"] == "carol"
    assert items[1]["writer"] is None
    assert items[1]["at"] is None


def test_entries_carry_their_group(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("## Beam\n- one\n## Vacuum\n- two\n")
    assert [(i["text"], i["group"]) for i in _items(service)] == [
        ("one", "Beam"),
        ("two", "Vacuum"),
    ]


def test_an_index_line_is_served_as_its_topic_note(service, memory_dir):
    (memory_dir / "beam-notes.md").write_text(
        "---\nname: Beam notes\ndescription: x\n---\nThe beam trips at [high current](other.md).\n"
    )
    (memory_dir / "MEMORY.md").write_text(
        "- plain note\n- [Beam notes](beam-notes.md) — when the beam trips\n"
    )
    items = _items(service)
    assert len(items) == 2
    topic = items[1]
    assert topic["kind"] == "topic"
    assert topic["title"] == "Beam notes"
    assert topic["summary"] == "when the beam trips"
    assert topic["text"] == "The beam trips at high current."
    assert topic["read_when_relevant"] is True
    assert topic["handle"].startswith("topic:")


def test_an_unlinked_topic_file_is_served_with_its_own_title(service, memory_dir):
    (memory_dir / "loose.md").write_text("# Loose topic\nbody\n")
    items = _items(service)
    assert items[0]["title"] == "Loose topic"
    assert items[0]["read_when_relevant"] is True


def test_no_returned_field_names_a_file_or_a_path(service, memory_dir, project):
    (memory_dir / "beam-notes.md").write_text("---\nname: Beam\n---\nbody\n")
    (memory_dir / "loose.md").write_text("no title here\n")
    (memory_dir / "MEMORY.md").write_text(
        "- [Beam](beam-notes.md) — hook\n- a [dangling link](gone.md)\n"
    )
    service.add_note("from the page", by="carol")
    served = json.dumps(service.list_notes())
    for forbidden in (".md", "MEMORY", "notes_meta", str(memory_dir), str(project), "/"):
        assert forbidden not in served


def test_notes_past_the_load_limit_are_flagged(service, memory_dir):
    lines = [f"- note {i}" for i in range(MEMORY_TRUNCATION_LIMIT + 5)]
    (memory_dir / "MEMORY.md").write_text("\n".join(lines) + "\n")
    notes = service.list_notes()
    assert notes["past_load_limit"] is True
    flags = [i["past_load_limit"] for i in notes["items"]]
    assert flags[:MEMORY_TRUNCATION_LIMIT] == [False] * MEMORY_TRUNCATION_LIMIT
    assert flags[MEMORY_TRUNCATION_LIMIT:] == [True] * 5


# ── add / edit / delete ───────────────────────────────────────────────


def test_add_note_appends_a_bullet_and_records_the_writer(service, memory_dir, project):
    item = service.add_note("Line one\n\nline two", by="carol")
    assert _notebook(memory_dir) == "- Line one\n  line two\n"
    assert item["text"] == "Line one\nline two"
    assert item["writer"] == "carol"
    assert isinstance(item["at"], int)
    meta = json.loads((claude_project_dir(project) / "notes_meta.json").read_text())
    digest = notes_entries().entry_hash("- Line one\n  line two")
    assert meta["entries"][digest][0]["by"] == "carol"


def test_nothing_but_the_note_text_goes_into_the_notebook(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("# Memory\n\n- old\n")
    service.add_note("new", by="carol")
    assert _notebook(memory_dir) == "# Memory\n\n- old\n- new\n"


def test_add_note_refuses_empty_text(service):
    with pytest.raises(MemoryValidationError):
        service.add_note("   \n ", by="carol")


def test_deleting_one_of_two_identical_entries_keeps_the_other_and_its_writer(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("- same\n")  # first: written by hand
    service.add_note("same", by="carol")  # second: written on the page
    first, second = _items(service)
    assert (first["writer"], second["writer"]) == (None, "carol")

    service.delete_note(first["handle"])

    (left,) = _items(service)
    assert left["text"] == "same"
    assert left["writer"] == "carol"
    assert _notebook(memory_dir) == "- same\n"


def test_deleting_the_second_identical_entry_keeps_the_first_unrecorded(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("- same\n")
    service.add_note("same", by="carol")
    second = _items(service)[1]
    service.delete_note(second["handle"])
    (left,) = _items(service)
    assert left["writer"] is None


def test_edit_note_replaces_the_text_and_takes_the_editor(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("## Beam\n- old text\n- other\n")
    handle = _items(service)[0]["handle"]
    item = service.edit_note(handle, "new text", by="dave")
    assert item["text"] == "new text"
    assert item["writer"] == "dave"
    assert item["group"] == "Beam"
    assert _notebook(memory_dir) == "## Beam\n- new text\n- other\n"


def test_a_stale_handle_is_a_conflict(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("- one\n")
    handle = _items(service)[0]["handle"]
    service.edit_note(handle, "changed", by="carol")
    with pytest.raises(NoteConflictError):
        service.edit_note(handle, "again", by="carol")
    with pytest.raises(NoteConflictError):
        service.delete_note(handle)


def test_a_vanished_occurrence_is_a_conflict(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("- same\n- same\n")
    second = _items(service)[1]["handle"]
    (memory_dir / "MEMORY.md").write_text("- same\n")
    with pytest.raises(NoteConflictError):
        service.delete_note(second)


def test_a_malformed_handle_is_a_validation_error(service):
    with pytest.raises(MemoryValidationError):
        service.delete_note("../MEMORY.md")


def test_delete_leaves_no_doubled_blank_line(service, memory_dir):
    (memory_dir / "MEMORY.md").write_text("para one\n\n- gone\n\npara two\n")
    handle = _items(service)[1]["handle"]
    service.delete_note(handle)
    assert _notebook(memory_dir) == "para one\n\npara two\n"


def test_writes_hold_the_lock_beside_the_notebook(service, memory_dir, monkeypatch):
    lock = memory_dir / notes_entries().LOCK_NAME
    replace = claude_memory_service.atomic_replace
    written = []

    def replace_under_the_lock(path, *args, **kwargs):
        with lock.open() as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        written.append(path.name)
        return replace(path, *args, **kwargs)

    monkeypatch.setattr(claude_memory_service, "atomic_replace", replace_under_the_lock)
    service.add_note("x", by="carol")

    assert sorted(written) == sorted(["MEMORY.md", notes_entries().META_NAME])
    with lock.open() as other:  # and given back once the note is saved
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert sorted(p.name for p in memory_dir.glob("*.md")) == ["MEMORY.md"]


def test_concurrent_adds_lose_no_note(service, memory_dir):  # noqa: ARG001
    threads = [
        threading.Thread(target=service.add_note, args=(f"note {i}",), kwargs={"by": "c"})
        for i in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(i["text"] for i in _items(service)) == sorted(f"note {i}" for i in range(8))


# ── Topic notes ───────────────────────────────────────────────────────


def test_a_topic_note_is_edited_in_place_keeping_its_frontmatter(service, memory_dir):
    (memory_dir / "beam.md").write_text("---\nname: Beam\n---\nold body\n")
    (memory_dir / "MEMORY.md").write_text("- [Beam](beam.md) — hook\n")
    handle = _items(service)[0]["handle"]
    item = service.edit_note(handle, "new body", by="carol")
    assert (memory_dir / "beam.md").read_text() == "---\nname: Beam\n---\nnew body\n"
    assert item["text"] == "new body"
    assert item["writer"] == "carol"
    assert item["handle"] != handle
    with pytest.raises(NoteConflictError):
        service.edit_note(handle, "stale", by="carol")


def test_deleting_a_topic_note_removes_its_index_line_and_file(service, memory_dir):
    (memory_dir / "beam.md").write_text("body\n")
    (memory_dir / "MEMORY.md").write_text("- keep\n- [Beam](beam.md) — hook\n- also keep\n")
    topic = _items(service)[1]
    service.delete_note(topic["handle"])
    assert not (memory_dir / "beam.md").exists()
    assert _notebook(memory_dir) == "- keep\n- also keep\n"
    assert [i["text"] for i in _items(service)] == ["keep", "also keep"]
