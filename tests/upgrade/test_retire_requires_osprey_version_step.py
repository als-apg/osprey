"""The entry retiring ``requires_osprey_version`` keys each profile layer once, by its path inside the repository.

An ``extends:`` base is named relative to the file that names it, so a variant
overlay reaches a base at the repository root as ``../base.yml``. The step
keys that base as the engine does, ``base.yml``, and rewrites it once however
many layers extend it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from tests.upgrade.entry_steps import write_file

ENTRY = DEPLOYMENT_ENTRIES / "005-retire-requires-osprey-version"
FLOOR = "requires_osprey_version: '>=2026.10.0'\n"


def _step() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retire_floor_step_keys", ENTRY / "step.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_base_an_overlay_names_through_its_parent_is_keyed_inside_the_repository(
    tmp_path: Path,
) -> None:
    write_file(tmp_path, "profile.yml", "name: demo\n")
    write_file(tmp_path, "profiles/lab.yml", "extends: ../shared.yml\n" + FLOOR)
    write_file(tmp_path, "shared.yml", FLOOR + "config: {}\n")
    changes = _step().plan(tmp_path)
    assert changes == {
        "profiles/lab.yml": b"extends: ../shared.yml\n",
        "shared.yml": b"config: {}\n",
    }


def test_a_base_two_layers_extend_by_different_spellings_is_rewritten_once(
    tmp_path: Path,
) -> None:
    write_file(tmp_path, "profile.yml", "name: demo\nextends: base.yml\n" + FLOOR)
    write_file(tmp_path, "profiles/lab.yml", "extends: [../base.yml, ./../base.yml]\n")
    write_file(tmp_path, "base.yml", FLOOR)
    changes = _step().plan(tmp_path)
    assert sorted(changes) == ["base.yml", "profile.yml"]


@pytest.mark.parametrize(
    "text",
    [
        "- name: demo\n  requires_osprey_version: '>=2026.10.0'\n",
        "{name: demo, requires_osprey_version: '>=2026.10.0'}\n",
        "'requires_osprey_version': '>=2026.10.0'\n",
        "{name: [demo, requires_osprey_version: '>=2026.10.0'\n",
    ],
    ids=["in-a-list", "in-braces", "in-quotes", "broken"],
)
def test_a_key_the_step_cannot_delete_is_named(tmp_path: Path, text: str) -> None:
    write_file(tmp_path, "profile.yml", text)
    with pytest.raises(ValueError, match="`profile.yml` still holds `requires_osprey_version`"):
        _step().plan(tmp_path)


def test_a_key_behind_a_link_is_named(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", "name: demo\n" + FLOOR)
    write_file(tmp_path, "shared.txt", FLOOR)
    (tmp_path / "tiers").mkdir()
    (tmp_path / "tiers" / "ops.yml").symlink_to("../shared.txt")
    with pytest.raises(ValueError, match="^`tiers/ops.yml` still holds"):
        _step().plan(tmp_path)


def test_the_key_goes_from_a_file_that_is_no_utf8_and_every_other_byte_stays(
    tmp_path: Path,
) -> None:
    kept = "name: Z\u00fcrich\nconfig: [\n".encode("latin-1")
    (tmp_path / "profile.yml").write_bytes(FLOOR.encode() + kept)
    assert _step().plan(tmp_path) == {"profile.yml": kept}


def test_the_key_in_a_text_or_a_comment_is_left(tmp_path: Path) -> None:
    write_file(
        tmp_path,
        "profile.yml",
        "# requires_osprey_version: was here\nnotes: |\n  requires_osprey_version: gone\n",
    )
    assert _step().plan(tmp_path) == {}
