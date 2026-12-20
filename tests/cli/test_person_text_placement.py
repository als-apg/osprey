"""Each person's own text in the render, and the one a container start picks.

A render keeps the text of every person its cards run for under
``agent/context/people/<login>.md``. ``CLAUDE.md`` imports one fixed file,
``agent/context/person.md``: a link the build points at an empty file and a
container start re-points at the signed-in login's own text. A login without
a text, or a launch outside a container, reads nothing. The agent's file tools
are denied the whole ``agent/context/`` of the render.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from osprey.cli.templates.claude_code import config_derived_context
from osprey.cli.templates.person_text import (
    NO_PERSON_TEXT,
    PERSON_TEXT_IMPORT,
    PERSON_TEXT_LINK,
    PERSON_TEXTS_DIR,
    claude_md_import,
    person_text_deny,
    place_person_texts,
    point_person_text,
)

ALICE = "Alice reads every current in milliamperes.\n"
BOB = "Bob reads the vacuum log first.\n"


def _imported(render: Path) -> str:
    """What the session reads through the import: the link's target text."""
    return (render / PERSON_TEXT_LINK).read_text(encoding="utf-8")


@pytest.fixture
def render(tmp_path: Path) -> Path:
    render = tmp_path / "build"
    render.mkdir()
    place_person_texts(render, {"alice": ALICE, "bob": BOB})
    return render


def test_the_build_places_every_persons_text_of_the_render(render: Path) -> None:
    people = render / PERSON_TEXTS_DIR

    assert sorted(p.name for p in people.iterdir()) == ["alice.md", "bob.md"]
    assert (people / "alice.md").read_text(encoding="utf-8") == ALICE
    assert (people / "bob.md").read_text(encoding="utf-8") == BOB


def test_the_build_points_the_link_at_an_empty_file(render: Path) -> None:
    link = render / PERSON_TEXT_LINK

    assert link.is_symlink()
    assert not os.readlink(link).startswith("/")
    assert link.resolve() == (render / NO_PERSON_TEXT).resolve()
    assert _imported(render) == ""


def test_a_container_start_picks_the_logins_own_text(render: Path) -> None:
    assert point_person_text(render, "alice") == "alice"

    assert _imported(render) == ALICE


def test_another_login_of_the_same_render_does_not_get_it(render: Path) -> None:
    point_person_text(render, "alice")

    assert point_person_text(render, "bob") == "bob"

    assert _imported(render) == BOB
    assert "Alice" not in _imported(render)


@pytest.mark.parametrize(
    "login",
    ["carol", "", None, "../people/alice", "people/alice", ".", "alice.md"],
    ids=["no-text", "empty", "unset", "dotdot", "slash", "dot", "suffix"],
)
def test_a_login_without_its_own_text_reads_nothing(render: Path, login: str | None) -> None:
    point_person_text(render, "alice")

    assert point_person_text(render, login) is None

    assert _imported(render) == ""


def test_a_render_with_no_person_has_no_link_and_no_import(tmp_path: Path) -> None:
    render = tmp_path / "build"
    render.mkdir()

    place_person_texts(render, {})

    assert not (render / "agent").exists()
    assert claude_md_import({}) == ""
    assert point_person_text(render, "alice") is None


def test_claude_md_imports_the_link_once_when_the_render_has_a_person() -> None:
    line = claude_md_import({"alice": ALICE})

    assert line.count(PERSON_TEXT_IMPORT) == 1
    assert PERSON_TEXT_IMPORT == f"@{PERSON_TEXT_LINK}"


def test_a_rebuild_drops_the_text_of_a_person_who_left(render: Path) -> None:
    point_person_text(render, "bob")

    place_person_texts(render, {"alice": ALICE})

    assert sorted(p.name for p in (render / PERSON_TEXTS_DIR).iterdir()) == ["alice.md"]
    assert _imported(render) == ""


def test_the_file_tools_are_denied_the_person_texts(tmp_path: Path) -> None:
    """Both spellings: project-relative and working-directory relative, as the
    watchdog rules spell the render's own ``watchdogs/``."""
    rules = person_text_deny()

    assert rules == ["Edit(/agent/context/**)", "Edit(agent/context/**)"]
    assert set(rules) <= set(config_derived_context({}, tmp_path)["store_deny"])
