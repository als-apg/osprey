"""Where an instruction-text line lands, what its base is, and how it is written.

The target is derived from the handle and the sender, never from the client;
the base fact is the one function over the piece's source, computed by the
service from the fetched deployment file (else the bundled source installed
with OSPREY) and by the terminal from the pieces record's source, so both
sides agree on an unchanged piece.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
from osprey.cli.templates.claude_code import _FRONTMATTER, base_fact, bundled_base_fact
from osprey.interfaces.change_proposals import prepare as preparation
from osprey.interfaces.change_proposals.base import (
    Place,
    fetch_tree,
    file_fact,
    moved,
    target_file,
)
from osprey.interfaces.web_terminal.routes.settings_changes import _source_fact
from osprey.settings_changes.model import UNCHECKED, Line
from tests.interfaces.change_proposals.fakes import FakeForge
from tests.interfaces.change_proposals.test_service import (
    PROFILE,
    _nothing_opened,
    _preview,
    _propose,
    _send,
    deployment,
    prepared,
    store,  # noqa: F401  (fixture)
)

# The service calls present the admin login's own credential.
pytestmark = pytest.mark.no_auth_seam

COPY = "---\nbased_on: 0123abcd\n---\n\n# Safety\n\nOld words.\n"
NEW_PIECE = "---\naudience: main\ndescription: Beamline habits.\n---\nOld habit.\n"


def _text(handle: str, new: str = "New words.\n", old: str | None = "Old words.\n") -> Line:
    return Line.draft(handle, old, new)


def _shipped_source(name: str = "safety") -> str:
    """A bundled piece's source as the pieces record holds it: no frontmatter."""
    import osprey.templates

    path = (
        Path(osprey.templates.__file__).parent
        / "claude_code"
        / instruction_pieces().get(name).source
    )
    return _FRONTMATTER.sub("", path.read_text(encoding="utf-8"), count=1)


def _tree(tmp_path: Path, **files: str | None):
    return fetch_tree(FakeForge(deployment(**files)), "main", Place(), tmp_path / "base")


# ---------------------------------------------------------------------------
# Target


@pytest.mark.parametrize(
    ("handle", "sender", "target"),
    [
        ("text:safety", "alice", "agent/rules/safety.md"),
        ("text:beamline-habits", "alice", "agent/rules/beamline-habits.md"),
        ("text:web-terminal-base", "alice", "agent/context/base.md"),
        ("person-text:alice", "alice", "agent/context/alice/extra.md"),
        # The person file is the sender's: a handle naming another login never reaches it.
        ("person-text:bob", "alice", "agent/context/alice/extra.md"),
    ],
)
def test_a_text_line_lands_in_its_pieces_deployment_file(
    handle: str, sender: str, target: str
) -> None:
    assert target_file(_text(handle), sender) == target


# ---------------------------------------------------------------------------
# Base fact


def test_the_base_of_a_deployment_copy_is_its_files_base_fact(tmp_path: Path) -> None:
    tree = _tree(tmp_path, **{"agent/rules/safety.md": COPY})
    assert file_fact(_text("text:safety"), "alice", tree) == {"text": base_fact(COPY)}


def test_the_base_of_an_uncopied_bundled_piece_is_its_installed_source(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    fact = file_fact(_text("text:safety"), "alice", tree)
    assert fact == {"text": bundled_base_fact(instruction_pieces().get("safety"))}


def test_the_base_of_absent_person_text_is_none(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    assert file_fact(_text("person-text:alice", old=None), "alice", tree) == {"text": None}


def test_the_terminal_and_the_service_agree_on_an_unchanged_piece(tmp_path: Path) -> None:
    """The terminal's fact of the record's source equals the service's of the file."""
    tree = _tree(tmp_path, **{"agent/rules/safety.md": COPY})
    source = _FRONTMATTER.sub("", COPY, count=1)
    terminal = _source_fact(None, "text:safety", source)  # type: ignore[arg-type]
    assert terminal == file_fact(_text("text:safety"), "alice", tree)
    shipped = file_fact(_text("text:safety"), "alice", _tree(tmp_path / "bare"))
    assert _source_fact(None, "text:safety", _shipped_source()) == shipped  # type: ignore[arg-type]


def test_the_terminal_records_no_text_fact_for_a_piece_without_source() -> None:
    assert _source_fact(None, "person-text:alice", None) == {"text": None}  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        pytest.param({"text": "aa"}, False, id="same"),
        pytest.param({"text": "bb"}, True, id="changed-or-upgraded"),
        pytest.param({"text": None}, True, id="created-since"),
        pytest.param(UNCHECKED, True, id="unchecked"),
    ],
)
def test_a_text_base_moves_when_its_base_fact_differs(recorded: Any, expected: bool) -> None:
    assert moved(_text("text:safety"), recorded, {"text": "aa"}, "alice") is expected


def test_with_nothing_recorded_the_lines_old_text_is_the_base() -> None:
    line = _text("text:safety", old="Old words.\n")
    assert moved(line, None, {"text": base_fact("Old words.\n")}, "alice") is False
    assert moved(line, None, {"text": base_fact("Other words.\n")}, "alice") is True


# ---------------------------------------------------------------------------
# Writing the tree


def test_apply_replaces_the_body_and_keeps_the_frontmatter(tmp_path: Path) -> None:
    tree = _tree(tmp_path, **{"agent/rules/safety.md": COPY})
    line = _text("text:safety", new="# Safety\n\nNew words.\n", old="# Safety\n\nOld words.\n")
    changed = preparation._apply([_located(line)], tree)
    assert changed == {"agent/rules/safety.md": "replaced"}
    written = (tree.root / "agent/rules/safety.md").read_text(encoding="utf-8")
    assert written == "---\nbased_on: 0123abcd\n---\n\n# Safety\n\nNew words.\n"
    assert preparation._bounded_checks(tree, changed) == []


def test_apply_creates_a_bundled_copy_with_based_on(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    changed = preparation._apply([_located(_text("text:safety", new="Mine.\n"))], tree)
    assert changed == {"agent/rules/safety.md": "added"}
    written = (tree.root / "agent/rules/safety.md").read_text(encoding="utf-8")
    hex_ = bundled_base_fact(instruction_pieces().get("safety"))
    assert written == f"---\nbased_on: {hex_}\n---\n\nMine.\n"
    assert preparation._bounded_checks(tree, changed) == []


def test_apply_writes_the_shared_base_and_a_persons_text(tmp_path: Path) -> None:
    tree = _tree(tmp_path, **{"users/bob.yml": "skills: []\n"})
    base = _located(_text("text:web-terminal-base", new="Shared.\n"))
    own = _located(_text("person-text:bob", new="Bob's notes.\n", old=None), sender="bob")
    changed = preparation._apply([base, own], tree)
    assert changed == {"agent/context/base.md": "added", "agent/context/bob/extra.md": "added"}
    assert (tree.root / "agent/context/bob/extra.md").read_text(encoding="utf-8") == (
        "Bob's notes.\n"
    )
    assert (
        (tree.root / "agent/context/base.md").read_text(encoding="utf-8").endswith("\n\nShared.\n")
    )
    assert preparation._bounded_checks(tree, changed) == []


def test_the_bounded_checks_take_a_roster_persons_text_without_a_person_file(
    tmp_path: Path,
) -> None:
    tree = _tree(tmp_path)
    own = _located(_text("person-text:bob", new="Bob's notes.\n", old=None), sender="bob")
    changed = preparation._apply([own], tree)
    assert list(changed) == ["agent/context/bob/extra.md"]
    assert not (tree.root / "users" / "bob.yml").exists()
    assert preparation._bounded_checks(tree, changed) == []


def test_the_bounded_checks_refuse_person_text_for_a_shared_login(tmp_path: Path) -> None:
    shared = PROFILE.replace(
        "{name: bob, index: 1, tier: readonly}",
        "{name: bob, index: 1, tier: readonly, access: any}",
    )
    assert shared != PROFILE
    tree = _tree(tmp_path, **{"profile.yml": shared})
    own = _located(_text("person-text:bob", new="Bob's notes.\n", old=None), sender="bob")
    changed = preparation._apply([own], tree)
    [problem] = preparation._bounded_checks(tree, changed)
    assert "shared login" in problem and "agent/context/base.md" in problem


def test_the_bounded_checks_refuse_a_piece_the_build_would_refuse(tmp_path: Path) -> None:
    broken = NEW_PIECE.replace("audience: main", "audience: nobody")
    tree = _tree(tmp_path, **{"agent/rules/beamline-habits.md": broken})
    line = _text("text:beamline-habits", new="New habit.\n", old="Old habit.\n")
    changed = preparation._apply([_located(line)], tree)
    [problem] = preparation._bounded_checks(tree, changed)
    assert "beamline-habits" in problem and "audience" in problem


# ---------------------------------------------------------------------------
# Through the service


def test_preview_answers_a_text_line_with_its_file_base_and_no_marks(
    store: Path,  # noqa: F811
) -> None:
    project = FakeForge(deployment(**{"agent/rules/safety.md": COPY}))
    source = _FRONTMATTER.sub("", COPY, count=1)
    line = _text("text:safety", new="# Safety\n\nNew words.\n", old=source)
    request_id = _send(store, "alice", line, {"text": base_fact(source)})
    answer = _preview(project, store, {"request_id": request_id, "line": line.id})
    assert answer.status_code == 200, answer.text
    [row] = answer.json()["lines"]
    assert row["file"] == "agent/rules/safety.md" and row["change"] == "replaced"
    assert row["base"] == {"text": base_fact(COPY)} and row["moved"] is False
    assert row["marks"] == []
    _nothing_opened(project)


def test_a_text_line_whose_file_moved_is_refused_as_moved(store: Path) -> None:  # noqa: F811
    project = FakeForge(deployment(**{"agent/rules/safety.md": COPY}))
    line = _text("text:safety", new="Mine.\n", old="Something else.\n")
    ids = prepared(store, line, base_fact={"text": base_fact("Something else.\n")})
    answer = _propose(project, store, ids)
    assert answer.status_code == 409, answer.text
    [row] = answer.json()["detail"]["lines"]
    assert row["moved"] is True and row["base"] == {"text": base_fact(COPY)}
    _nothing_opened(project)


def test_a_prepared_text_line_commits_the_pieces_file(
    store: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole path to a commit; the text judge's own verdicts are pinned in test_judge."""
    monkeypatch.setattr(preparation, "judge_line_registry", lambda reg, line: None)
    project = FakeForge(deployment())
    source = _shipped_source()
    line = _text("text:safety", new="Mine.\n", old=source)
    ids = prepared(store, line, base_fact={"text": base_fact(source)})
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text
    [commit] = project.commits_created
    assert commit["added"] == ["agent/rules/safety.md"]
    assert commit["files"]["agent/rules/safety.md"].endswith("---\n\nMine.\n")


def test_the_pull_request_names_a_text_line_by_its_change_never_its_words(
    store: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(preparation, "judge_line_registry", lambda reg, line: None)
    project = FakeForge(deployment())
    source = _shipped_source()
    line = _text("text:safety", new=source + "One more rule of my own.\n", old=source)
    ids = prepared(store, line, base_fact={"text": base_fact(source)})
    answer = _propose(project, store, ids)
    assert answer.status_code == 200, answer.text
    body = project.requests_created[0]["description"]
    assert "`agent/rules/safety.md` — added" in body
    assert "**\u201cSafety Rules\u201d**: 1 line added, 0 removed" in body
    assert "text:" not in body
    assert "One more rule of my own." not in body
    assert source.strip().splitlines()[-1] not in body


# ---------------------------------------------------------------------------
# The pull request names each text by its words


def _located(line: Line, sender: str = "alice") -> Any:
    return preparation.Located(
        request=SimpleNamespace(id="20261216T000000000000Z-0123abcd"),
        line=line,
        decision=None,
        sender=sender,
    )


def _entries(description: str) -> list[str]:
    return [row for row in description.splitlines() if row.startswith("- ")]


def test_the_pull_request_names_each_text_by_its_title_and_readers(tmp_path: Path) -> None:
    """A bundled heading, a deployment's own headingless piece, and a person's text."""
    from osprey.settings_changes.line_words import assistant_words
    from osprey.settings_registry import registry

    tree = _tree(
        tmp_path,
        **{"agent/rules/beamline-habits.md": NEW_PIECE, "users/alice.yml": "config: {}\n"},
    )
    located = [
        _located(_text("text:error-handling", old=_shipped_source("error-handling"))),
        _located(_text("text:beamline-habits", new="New habit.\n", old="Old habit.\n")),
        _located(_text("person-text:alice", old=None)),
    ]
    texts = preparation.text_words(located, tree)
    files = {target_file(item.line, item.sender): "replaced" for item in located}

    _, description = preparation.pull_request_text(registry(), located, files, Place(), texts)

    copy = assistant_words()
    read_by = registry().change_copy["pull_request"]["entry"]["read_by"]
    everyone = f"{copy['audience']['everyone']} {copy['read']['always']}"
    main = f"{copy['audience']['main']} {copy['read']['always']}"
    heading, own, person = _entries(description)
    assert heading.startswith("- **\u201cError-Handling Protocol\u201d**: ")
    assert f"{read_by} {everyone}" in heading
    assert own.startswith("- **Beamline habits.**: ")
    assert f"{read_by} {main}" in own
    assert person.startswith(f"- **{copy['person_title']}**: ")
    assert f"{read_by} {main}" in person
    for entry in (heading, own, person):
        assert "text:" not in entry
        assert "error-handling" not in entry and "beamline-habits" not in entry


def test_the_words_are_read_from_the_base_before_the_lines_are_written(tmp_path: Path) -> None:
    """A copy that renames the heading is named as the base had it, not as the line writes it."""
    tree = _tree(tmp_path, **{"agent/rules/safety.md": COPY})
    line = _text(
        "text:safety", new="# Renamed Rules\n\nNew words.\n", old="# Safety\n\nOld words.\n"
    )
    located = [_located(line)]

    texts = preparation.text_words(located, tree)
    preparation._apply(located, tree)

    assert texts["text:safety"].label == "\u201cSafety\u201d"


def test_a_prepared_deployment_piece_is_named_by_its_description(
    store: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole path: the service reads the deployment's own piece before writing it."""
    monkeypatch.setattr(preparation, "judge_line_registry", lambda reg, line: None)
    project = FakeForge(deployment(**{"agent/rules/beamline-habits.md": NEW_PIECE}))
    line = _text("text:beamline-habits", new="New habit.\n", old="Old habit.\n")
    ids = prepared(store, line, base_fact={"text": base_fact("Old habit.\n")})

    answer = _propose(project, store, ids)

    assert answer.status_code == 200, answer.text
    [entry] = _entries(project.requests_created[0]["description"])
    assert entry.startswith("- **Beamline habits.**: ")
    assert "read by the assistant and the built-in general-purpose helper" in entry
    assert "text:" not in entry and "beamline-habits" not in entry
