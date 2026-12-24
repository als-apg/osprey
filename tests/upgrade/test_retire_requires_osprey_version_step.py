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
