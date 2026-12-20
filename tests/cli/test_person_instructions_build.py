"""A real ``osprey build`` delivers the shared base text and each person's own text.

The checked-in two-person fixture (alice and bob on the ``readonly`` access
level) is copied under ``tmp_path`` with a shared ``agent/context/base.md``, a
person file for alice, and an ``agent/context/<p>/extra.md`` for each of them;
bob has no person file. Then it is built for real. The shared base reaches every
web-terminal login's ``CLAUDE.md`` once. A person's own text is placed in the
render their card runs, as a file of its own: alice's in her render, bob's in
the access level's; ``CLAUDE.md`` carries no person's text, only the import of
the link a container start points at the signed-in login's text. The
deployment's own render, which no web terminal runs, carries neither. The
container copy each terminal runs carries the same files, and a regen outside
the build places them again from the render's pieces record.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from osprey.cli.build_persistence import PIECES_RECORD_FILENAME
from osprey.cli.templates.claude_code import standing_deployment_pieces
from osprey.cli.templates.person_text import (
    NO_PERSON_TEXT,
    PERSON_TEXT_IMPORT,
    PERSON_TEXT_LINK,
    PERSON_TEXTS_DIR,
)
from osprey.utils.workspace import IMAGE_DIR_NAME
from osprey_connectors.workspace import BUILD_DIR_NAME
from tests._builds import run_build

pytestmark = pytest.mark.slow

FIXTURE = Path(__file__).parent / "fixtures" / "person_layer"
PROJECT = "pl"
BASE = "Shift handover happens at 07:00 and 19:00 in the control room."
ALICE = "Alice reads every current in milliamperes."
BOB = "Bob reads the vacuum log first."


def _deployment(parent: Path) -> Path:
    repo = parent / PROJECT
    shutil.copytree(FIXTURE, repo)
    context = repo / "agent" / "context"
    (context / "alice").mkdir(parents=True)
    (context / "bob").mkdir()
    (context / "base.md").write_text(f"# Our terminals\n\n{BASE}\n", encoding="utf-8")
    (context / "alice" / "extra.md").write_text(f"{ALICE}\n", encoding="utf-8")
    (context / "bob" / "extra.md").write_text(f"{BOB}\n", encoding="utf-8")
    (repo / "users").mkdir()
    (repo / "users" / "alice.yml").write_text("skills: []\n", encoding="utf-8")
    return repo


def _build(repo: Path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
        return run_build(repo)


def _render(repo: Path, name: str | None) -> Path:
    if name is None:
        return repo / BUILD_DIR_NAME
    return repo / BUILD_DIR_NAME / f"{PROJECT}-{name}"


def _claude_md(render: Path) -> str:
    return (render / "CLAUDE.md").read_text(encoding="utf-8")


def _people(render: Path) -> dict[str, str]:
    """The person texts a render holds, by login."""
    people = render / PERSON_TEXTS_DIR
    if not people.is_dir():
        return {}
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(people.glob("*.md"))}


def _image(repo: Path, name: str) -> Path:
    return repo / BUILD_DIR_NAME / IMAGE_DIR_NAME / f"{PROJECT}-{name}" / BUILD_DIR_NAME


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    repo = _deployment(tmp_path_factory.mktemp("person-text"))
    result = _build(repo)
    assert result.exit_code == 0, result.output
    return repo


def test_the_persons_render_places_her_own_text_beside_claude_md(built: Path) -> None:
    render = _render(built, "alice")
    text = _claude_md(render)

    assert text.count(BASE) == 1
    assert ALICE not in text
    assert text.count(PERSON_TEXT_IMPORT) == 1
    assert _people(render) == {"alice": f"{ALICE}\n"}


def test_the_access_level_render_places_the_text_of_every_person_it_runs(built: Path) -> None:
    """Bob has no person file: his card runs the access level's render, which
    holds his text. Alice runs her own render, so hers is not here."""
    render = _render(built, "readonly")
    text = _claude_md(render)

    assert text.count(BASE) == 1
    assert ALICE not in text and BOB not in text
    assert text.count(PERSON_TEXT_IMPORT) == 1
    assert _people(render) == {"bob": f"{BOB}\n"}


def test_the_build_ships_the_link_pointing_at_an_empty_file(built: Path) -> None:
    for name in ("alice", "readonly"):
        link = _render(built, name) / PERSON_TEXT_LINK
        assert link.is_symlink(), name
        assert link.resolve() == (_render(built, name) / NO_PERSON_TEXT).resolve(), name
        assert link.read_text(encoding="utf-8") == "", name


def test_the_deployments_own_render_carries_neither(built: Path) -> None:
    render = _render(built, None)
    text = _claude_md(render)

    assert BASE not in text
    assert ALICE not in text and BOB not in text
    assert PERSON_TEXT_IMPORT not in text
    assert _people(render) == {}


def test_the_container_copy_a_terminal_runs_carries_the_same_texts(built: Path) -> None:
    alice, level = _image(built, "alice"), _image(built, "readonly")

    assert _claude_md(alice).count(BASE) == 1
    assert _people(alice) == {"alice": f"{ALICE}\n"}
    assert _people(level) == {"bob": f"{BOB}\n"}
    assert (level / PERSON_TEXT_LINK).is_symlink()
    assert (level / PERSON_TEXT_LINK).read_text(encoding="utf-8") == ""


def test_the_pieces_record_names_the_people_and_the_texts_sources(built: Path) -> None:
    alice = json.loads((_render(built, "alice") / PIECES_RECORD_FILENAME).read_text())
    level = json.loads((_render(built, "readonly") / PIECES_RECORD_FILENAME).read_text())
    rows = {row["name"]: row for row in alice["pieces"]}

    assert alice["people"] == ["alice"]
    assert level["people"] == ["bob"]
    assert alice["web_terminal_base"] is True
    assert rows["web-terminal-base"]["present"] is True
    assert rows["web-terminal-base"]["target"] == "agent/context/base.md"
    assert rows["person-alice"]["target"] == "agent/context/alice/extra.md"
    assert rows["person-alice"]["owner"] == "person:alice"
    assert "person-bob" not in rows
    assert {row["name"] for row in level["pieces"]} >= {"person-bob"}
    assert "person-alice" not in {row["name"] for row in level["pieces"]}


def test_no_pieces_record_holds_a_persons_text(built: Path) -> None:
    """Every login of a render reads its record; the texts live only in their own files."""
    for name in ("alice", "readonly"):
        record = (_render(built, name) / PIECES_RECORD_FILENAME).read_text(encoding="utf-8")
        assert ALICE not in record, name
        assert BOB not in record, name


def test_a_regen_outside_the_build_loads_the_same_pieces(built: Path) -> None:
    pieces = standing_deployment_pieces(_render(built, "readonly"), built)

    assert pieces.people == ("bob",)
    assert pieces.web_terminal_base is True
    assert "person-bob" in pieces.texts
