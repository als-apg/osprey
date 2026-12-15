"""A real ``osprey build`` delivers the shared base text and each person's own text.

The checked-in two-person fixture (alice and bob on the ``readonly`` access
level) is copied under ``tmp_path`` with a shared ``agent/context/base.md``, a
person file for alice and her ``agent/context/alice/extra.md``, then built for
real. The shared base reaches every web-terminal login's ``CLAUDE.md`` once;
alice's text reaches her own render once and no other; the deployment's own
render, which no web terminal runs, carries neither. The container copy each
terminal runs carries the same text, and a regen outside the build places it
again from the render's pieces record.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from osprey.cli.build_persistence import PIECES_RECORD_FILENAME
from osprey.cli.templates.claude_code import standing_deployment_pieces
from osprey.utils.workspace import IMAGE_DIR_NAME
from osprey_connectors.workspace import BUILD_DIR_NAME
from tests._builds import run_build

pytestmark = pytest.mark.slow

FIXTURE = Path(__file__).parent / "fixtures" / "person_layer"
PROJECT = "pl"
BASE = "Shift handover happens at 07:00 and 19:00 in the control room."
ALICE = "Alice reads every current in milliamperes."


def _deployment(parent: Path) -> Path:
    repo = parent / PROJECT
    shutil.copytree(FIXTURE, repo)
    context = repo / "agent" / "context"
    (context / "alice").mkdir(parents=True)
    (context / "base.md").write_text(f"# Our terminals\n\n{BASE}\n", encoding="utf-8")
    (context / "alice" / "extra.md").write_text(f"{ALICE}\n", encoding="utf-8")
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


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    repo = _deployment(tmp_path_factory.mktemp("person-text"))
    result = _build(repo)
    assert result.exit_code == 0, result.output
    return repo


def test_the_persons_render_carries_the_base_and_her_own_text_once(built: Path) -> None:
    text = _claude_md(_render(built, "alice"))

    assert text.count(BASE) == 1
    assert text.count(ALICE) == 1


def test_the_access_level_render_carries_the_base_and_no_persons_text(built: Path) -> None:
    text = _claude_md(_render(built, "readonly"))

    assert text.count(BASE) == 1
    assert ALICE not in text


def test_the_deployments_own_render_carries_neither(built: Path) -> None:
    text = _claude_md(_render(built, None))

    assert BASE not in text
    assert ALICE not in text


def test_the_container_copy_a_terminal_runs_carries_the_same_text(built: Path) -> None:
    image = built / BUILD_DIR_NAME / IMAGE_DIR_NAME / f"{PROJECT}-alice" / BUILD_DIR_NAME
    text = _claude_md(image)

    assert text.count(BASE) == 1
    assert text.count(ALICE) == 1


def test_the_pieces_record_names_the_person_and_the_texts_sources(built: Path) -> None:
    record = json.loads((_render(built, "alice") / PIECES_RECORD_FILENAME).read_text())
    rows = {row["name"]: row for row in record["pieces"]}

    assert record["person"] == "alice"
    assert record["web_terminal_base"] is True
    assert rows["web-terminal-base"]["present"] is True
    assert rows["web-terminal-base"]["target"] == "agent/context/base.md"
    assert rows["person-alice"]["target"] == "agent/context/alice/extra.md"
    assert rows["person-alice"]["owner"] == "person:alice"


def test_a_regen_outside_the_build_loads_the_same_pieces(built: Path) -> None:
    pieces = standing_deployment_pieces(_render(built, "alice"), built)

    assert pieces.person == "alice"
    assert pieces.web_terminal_base is True
    assert "person-alice" in pieces.texts


def test_the_retired_context_overlay_is_not_built(built: Path) -> None:
    assert not (_render(built, None) / "docker" / "web-terminal-context").exists()
    assert not (_render(built, "alice") / "docker" / "web-terminal-context").exists()


def test_text_for_a_roster_user_without_a_person_file_fails_the_build(tmp_path: Path) -> None:
    repo = _deployment(tmp_path)
    (repo / "agent" / "context" / "bob").mkdir()
    (repo / "agent" / "context" / "bob" / "extra.md").write_text("Bob's words.\n")

    result = _build(repo)

    assert result.exit_code != 0
    assert "agent/context/bob/extra.md is 'bob''s own text" in result.output
    assert "Add users/bob.yml (it may be empty), or delete" in result.output
