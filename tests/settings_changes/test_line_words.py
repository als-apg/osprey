"""The words a text change line is served under: label, readers, typed name, section, reach."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from osprey.agent_runner.build_artifacts.catalog import PieceReader, instruction_pieces
from osprey.settings_changes.line_words import (
    PieceRow,
    assistant_words,
    base_row,
    line_words,
    opening_heading,
    piece_title,
    quoted,
    text_target,
    typed_matches,
)
from osprey.settings_registry import registry

#: A deployment's own piece with no heading: its description names it.
OWN_PIECE = "---\naudience: main\ndescription: Beamline habits.\n---\nOld habit.\n"
#: A deployment's own piece that opens with a heading of its own.
HEADED_PIECE = "---\ndescription: Shift notes.\n---\n# Shift *Handover*\n\nWords.\n"


def _row(**fields) -> PieceRow:
    defaults = {
        "name": "beamline-habits",
        "owner": "deployment",
        "safety": False,
        "readers": (PieceReader("main", "claude-md", "always"),),
        "title": "Beamline habits.",
        "source": "Old habit.\n",
        "description": "Beamline habits.",
    }
    return PieceRow(**(defaults | fields))


def _profile(tmp_path: Path, **files: str) -> Path:
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# Headings and titles


@pytest.mark.parametrize(
    ("text", "heading"),
    [
        ("# Safety Rules\n\nBody.\n", "Safety Rules"),
        ("\n\n## Tools ##\n", "Tools"),
        ("{% if x %}\n## Tools\n{% endif %}\n", "Tools"),
        ("{# note #}\nPlain text.\n", None),
        ("- a list item\n", None),
        ("", None),
        (None, None),
    ],
)
def test_the_opening_heading_is_the_first_lines_heading_words(text, heading) -> None:
    assert opening_heading(text) == heading


def test_the_title_rule() -> None:
    copy = assistant_words()
    titled = next(name for name in copy["titles"] if instruction_pieces().get(name))
    bundled = instruction_pieces().get(titled)
    untitled = SimpleNamespace(name="no-title-here", description="A plain line.", owner="osprey")
    person = SimpleNamespace(name="person-alice", description="x", owner="person:alice")
    own = SimpleNamespace(name="habits", description="Beamline habits.", owner="deployment")
    bare = SimpleNamespace(name="habits", description="", owner="deployment")

    assert piece_title(bundled, headed=False, bundled=True, words=copy) == copy["titles"][titled]
    assert piece_title(untitled, headed=False, bundled=True, words=copy) == "A plain line."
    assert piece_title(person, headed=False, bundled=False, words=copy) == copy["person_title"]
    assert piece_title(own, headed=False, bundled=False, words=copy) == "Beamline habits."
    assert piece_title(bare, headed=False, bundled=False, words=copy) is None
    assert piece_title(bundled, headed=True, bundled=True, words=copy) is None


# ---------------------------------------------------------------------------
# The typed name


@pytest.mark.parametrize(
    "typed",
    ["Safety Rules", "  safety rules ", "“Safety Rules”", '"safety  RULES"', "*Safety* Rules"],
)
def test_a_typed_name_matches_without_quotes_emphasis_case_or_spacing(typed: str) -> None:
    assert typed_matches(typed, "Safety Rules")


@pytest.mark.parametrize("typed", ["", "safety", "Safety Rule", "Safety Rules now"])
def test_a_typed_name_needs_the_words(typed: str) -> None:
    assert not typed_matches(typed, "Safety Rules")


def test_an_underscore_inside_a_word_is_not_emphasis() -> None:
    assert not typed_matches("snakecase", "snake_case")
    assert typed_matches("_Shift_ notes", "Shift notes")


# ---------------------------------------------------------------------------
# A line's words


def test_a_safety_piece_is_labelled_by_its_quoted_heading_and_typed_without_quotes() -> None:
    words = line_words("text:safety", None)

    assert words is not None
    assert words.label == quoted("Safety Rules")
    assert words.typed_name == "Safety Rules"
    copy = assistant_words()
    assert words.readers == (
        {"name": None, "audience": copy["audience"]["everyone"], "read": copy["read"]["always"]},
    )
    assert words.section == "assistant"
    assert words.reach == registry().change_copy["tray"]["every_login"]


def test_a_part_with_no_heading_is_labelled_by_its_plain_title() -> None:
    copy = assistant_words()
    name = next(
        n
        for n in copy["titles"]
        if (p := instruction_pieces().get(n)) is not None and p.kind == "authored"
    )

    words = line_words(f"text:{name}", None)

    assert words is not None
    assert words.label == copy["titles"][name]
    assert words.typed_name is None


def test_a_shared_part_names_each_helper_reader() -> None:
    shared = next(
        piece
        for piece in instruction_pieces().all()
        if piece.kind == "authored" and len({r.home for r in piece.readers}) > 1
    )

    words = line_words(f"text:{shared.name}", None)

    assert words is not None
    named = [reader["name"] for reader in words.readers]
    homes = [reader.home.partition(":")[2] for reader in shared.readers]
    assert named == homes
    assert all(reader["read"] for reader in words.readers)
    assert len(words.reader_words()) == len(shared.readers)


def test_no_bundled_text_is_labelled_by_its_name() -> None:
    for piece in instruction_pieces().all():
        if piece.kind != "authored":
            continue
        words = line_words(f"text:{piece.name}", None)
        assert words is not None, piece.name
        assert words.label and words.label != piece.name, piece.name
        assert "text:" not in words.label
        assert all(reader["audience"] or reader["name"] for reader in words.readers)


def test_a_persons_own_text_is_their_standing_text_for_their_login() -> None:
    words = line_words("person-text:alice", None)

    assert words is not None
    assert words.label == assistant_words()["person_title"]
    assert words.typed_name is None
    tray = registry().change_copy["tray"]
    assert words.reach == f"{tray['applies_to']} alice {tray['only']}"
    assert [reader["audience"] for reader in words.readers] == [
        assistant_words()["audience"]["main"]
    ]


def test_a_deployments_own_headingless_piece_is_labelled_by_its_description() -> None:
    words = line_words("text:beamline-habits", _row())

    assert words is not None
    assert words.label == "Beamline habits."
    assert words.readers[0]["audience"] == assistant_words()["audience"]["main"]


def test_a_row_with_a_heading_and_no_title_is_labelled_by_the_heading() -> None:
    words = line_words(
        "text:shift-notes",
        _row(name="shift-notes", title=None, source="# Shift *Handover*\n\nWords.\n", safety=True),
    )

    assert words is not None
    assert words.label == quoted("Shift *Handover*")
    assert words.typed_name == "Shift Handover"


def test_a_handle_that_names_no_text_has_no_line_words() -> None:
    assert line_words("code_review.enabled", None) is None
    assert line_words("skills:session-report", None) is None


def test_the_view_is_plain_json() -> None:
    words = line_words("text:safety", None)
    assert words is not None
    view = words.view()
    assert set(view) == {"label", "readers", "section", "reach"}
    assert json.loads(json.dumps(view)) == view


def test_the_text_target_of_a_row() -> None:
    assert text_target(_row(name="safety", owner="osprey")) == "text:safety"
    assert text_target(_row(name="person-alice", owner="person:alice")) == "person-text:alice"


# ---------------------------------------------------------------------------
# A base's row


def test_an_uncopied_bundled_piece_reads_its_installed_source() -> None:
    row = base_row("safety")

    assert row is not None
    assert opening_heading(row.source) == "Safety Rules"
    assert row.title is None and row.safety is True


def test_a_deployment_copy_is_read_from_its_file() -> None:
    row = base_row("safety", "---\nbased_on: 0123abcd\n---\n\n# Our Safety\n\nWords.\n")

    assert row is not None
    assert line_words("text:safety", row).label == quoted("Our Safety")


def test_a_deployments_own_piece_is_loaded_as_the_build_loads_it(tmp_path: Path) -> None:
    profile = _profile(
        tmp_path,
        **{"agent/rules/beamline-habits.md": OWN_PIECE, "agent/rules/shift-notes.md": HEADED_PIECE},
    )

    own = base_row("beamline-habits", OWN_PIECE, profile)
    headed = base_row("shift-notes", HEADED_PIECE, profile)

    assert own is not None and own.title == "Beamline habits."
    assert [(r.reader, r.home) for r in own.readers] == [("main", "claude-md")]
    assert headed is not None and headed.title is None
    assert line_words("text:shift-notes", headed).label == quoted("Shift *Handover*")


def test_a_piece_neither_bundled_nor_loadable_has_no_row(tmp_path: Path) -> None:
    assert base_row("nowhere", "Text.\n", tmp_path) is None
    assert base_row("nowhere") is None
