"""The entry that deletes ``requires_osprey_version`` from every profile document.

Each document counts once, by its path inside the repository. An ``extends:``
base is named relative to the file that names it, so a variant overlay reaches
a base at the repository root as ``../base.yml``; the step keys that base
``base.yml``, as the engine does, and rewrites it once however many layers
extend it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.build_profile_load import load_profile_document
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.upgrade.entry_steps import apply_step, write_file

ENTRY = DEPLOYMENT_ENTRIES / "005-retire-requires-osprey-version"
FLOOR = "requires_osprey_version: '>=2026.10.0'\n"

plan = load_entry_function(ENTRY / "step.py", "plan")


def test_the_entry_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == ENTRY]
    assert (entry.format, entry.kind) == (5, "automatic")
    assert verify_examples(entry) == []


def test_the_step_deletes_the_key_from_every_layer_inside_the_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    write_file(tmp_path, "elsewhere/base.yml", FLOOR + "provider: anthropic\n")
    write_file(
        repo,
        "profile.yml",
        "name: demo\n"
        "extends: [shared/base.yml, ../elsewhere/base.yml]\n"
        "# Minimum OSPREY release that understands this profile's keys. Builds below it abort.\n"
        + FLOOR
        + "machine: demo-machine\n",
    )
    write_file(
        repo,
        "shared/base.yml",
        "# Shared settings.\nrequires_osprey_version: >-\n  >=2026.8\nconfig: {}\n",
    )
    write_file(repo, "tiers/readonly.yml", "name: readonly\n" + FLOOR)
    write_file(repo, "profiles/lab.yml", FLOOR + "config: {}\n")

    changes = plan(repo)

    assert changes == {
        "profile.yml": (
            b"name: demo\nextends: [shared/base.yml, ../elsewhere/base.yml]\nmachine: demo-machine\n"
        ),
        "shared/base.yml": b"# Shared settings.\nconfig: {}\n",
        "tiers/readonly.yml": b"name: readonly\n",
        "profiles/lab.yml": b"config: {}\n",
    }


def test_the_step_has_nothing_to_do_on_a_repo_without_the_key(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    write_file(repo, "profile.yml", "name: demo\n# requires_osprey_version is gone\n")

    assert plan(repo) == {}


def test_a_base_an_overlay_names_through_its_parent_is_keyed_inside_the_repository(
    tmp_path: Path,
) -> None:
    write_file(tmp_path, "profile.yml", "name: demo\n")
    write_file(tmp_path, "profiles/lab.yml", "extends: ../shared.yml\n" + FLOOR)
    write_file(tmp_path, "shared.yml", FLOOR + "config: {}\n")
    changes = plan(tmp_path)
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
    changes = plan(tmp_path)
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
        plan(tmp_path)


def test_a_key_behind_a_link_is_named(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", "name: demo\n" + FLOOR)
    write_file(tmp_path, "shared.txt", FLOOR)
    (tmp_path / "tiers").mkdir()
    (tmp_path / "tiers" / "ops.yml").symlink_to("../shared.txt")
    with pytest.raises(ValueError, match="^`tiers/ops.yml` still holds"):
        plan(tmp_path)


def test_the_key_goes_from_a_file_that_is_no_utf8_and_every_other_byte_stays(
    tmp_path: Path,
) -> None:
    kept = "name: Z\u00fcrich\nconfig: [\n".encode("latin-1")
    (tmp_path / "profile.yml").write_bytes(FLOOR.encode() + kept)
    assert plan(tmp_path) == {"profile.yml": kept}


def test_the_key_in_a_text_or_a_comment_is_left(tmp_path: Path) -> None:
    write_file(
        tmp_path,
        "profile.yml",
        "# requires_osprey_version: was here\nnotes: |\n  requires_osprey_version: gone\n",
    )
    assert plan(tmp_path) == {}


def test_after_the_step_the_profile_loads(tmp_path: Path) -> None:
    profile = write_file(tmp_path, "profile.yml", "name: demo\n" + FLOOR)
    apply_step(plan, tmp_path)
    assert load_profile_document(profile).profile.name == "demo"
