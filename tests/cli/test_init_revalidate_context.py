"""``osprey init --revalidate`` moves a person's text out of the retired flat layout.

A person's own text lives in ``agent/context/<user>/extra.md`` and is built
into that person's render only. A deployment written before that keeps it as
``agent/context/<user>.md``; for a person with a person file the rewrite moves
it to the new slot. A name with no person file needs a decision (one person, or
a shared login whose text belongs in the shared base), so the rewrite leaves it
to the build's refusal.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.init_cmd import init
from tests.fixtures.lifecycle_repo import build_exemplar_repo

TEXT = "Alice reads every current in milliamperes.\n"


@pytest.fixture(autouse=True)
def _hermetic_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)


def _revalidate(root: Path):
    return CliRunner().invoke(init, [str(root), "--revalidate"], catch_exceptions=False)


def _repo(tmp_path: Path, *, person_file: bool) -> Path:
    root = build_exemplar_repo(tmp_path / "als-exemplar")
    context = root / "agent" / "context"
    context.mkdir(parents=True, exist_ok=True)
    (context / "alice.md").write_text(TEXT, encoding="utf-8")
    if person_file:
        (root / "users").mkdir(exist_ok=True)
        (root / "users" / "alice.yml").write_text("skills: []\n", encoding="utf-8")
    return root


def test_a_persons_flat_text_moves_to_her_own_slot(tmp_path: Path) -> None:
    root = _repo(tmp_path, person_file=True)

    result = _revalidate(root)

    assert result.exit_code == 0, result.output
    context = root / "agent" / "context"
    assert not (context / "alice.md").exists()
    assert (context / "alice" / "extra.md").read_text(encoding="utf-8") == TEXT


def test_the_same_text_already_in_the_slot_takes_the_moves_place(tmp_path: Path) -> None:
    root = _repo(tmp_path, person_file=True)
    (root / "agent" / "context" / "alice").mkdir(exist_ok=True)
    (root / "agent" / "context" / "alice" / "extra.md").write_text(TEXT, encoding="utf-8")

    result = _revalidate(root)

    assert result.exit_code == 0, result.output
    assert not (root / "agent" / "context" / "alice.md").exists()
    assert (root / "agent" / "context" / "alice" / "extra.md").read_text() == TEXT


def test_other_text_in_the_slot_is_left_to_merge_by_hand(tmp_path: Path) -> None:
    root = _repo(tmp_path, person_file=True)
    (root / "agent" / "context" / "alice").mkdir(exist_ok=True)
    (root / "agent" / "context" / "alice" / "extra.md").write_text("Newer words.\n")

    result = _revalidate(root)

    assert result.exit_code == 0, result.output
    assert (root / "agent" / "context" / "alice.md").read_text() == TEXT
    assert (root / "agent" / "context" / "alice" / "extra.md").read_text() == "Newer words.\n"
    flat = " ".join(result.output.split())
    assert "agent/context/alice.md is 'alice''s text in a layout OSPREY no longer reads" in flat
    assert "merge the two into agent/context/alice/extra.md by hand" in flat


def test_text_for_a_name_without_a_person_file_is_not_moved(tmp_path: Path) -> None:
    root = _repo(tmp_path, person_file=False)

    result = _revalidate(root)

    assert result.exit_code == 0, result.output
    assert (root / "agent" / "context" / "alice.md").read_text() == TEXT
    assert not (root / "agent" / "context" / "alice" / "extra.md").exists()
