"""The retired ``requires_osprey_version`` key: refused by name, deleted by ``osprey upgrade``.

A profile no longer states an OSPREY version; CI installs the release the
deployment stamp records. A file that still spells the key is refused at the
parse point with the file named and the fix. ``or run `osprey upgrade``` is
added only when the upgrade's ``003`` entry would delete it there: the file
sits inside the repository and the repository's stamp is below format 3.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from osprey.cli.build_profile_load import load_profile_document
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES, write_deployment_stamp
from osprey_connectors.errors import BuildProfileError

ENTRY = DEPLOYMENT_ENTRIES / "003-retire-requires-osprey-version"

FLOOR = "requires_osprey_version: '>=2026.10.0'\n"
UPGRADE = "or run `osprey upgrade`"


def _step() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retire_floor_step", ENTRY / "step.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _refusal(path: Path) -> str:
    with pytest.raises(BuildProfileError) as caught:
        load_profile_document(path)
    message = str(caught.value)
    assert message.startswith("`requires_osprey_version` is a retired profile key")
    return message


# ── The named refusal at the parse point ─────────────────────────────────────


def test_a_profile_spelling_the_key_is_refused_naming_it(tmp_path: Path) -> None:
    profile = _write(tmp_path / "repo" / "profile.yml", "name: demo\n" + FLOOR)

    message = _refusal(profile)

    assert "Remove `requires_osprey_version` from profile.yml or run `osprey upgrade`." in message


def test_a_repo_already_at_format_3_is_not_sent_back_to_upgrade(tmp_path: Path) -> None:
    """A key pasted back into a current repo is the user's to delete; upgrade has nothing to do."""
    repo = tmp_path / "repo"
    profile = _write(repo / "profile.yml", "name: demo\n" + FLOOR)
    write_deployment_stamp(repo, 3, release=None)

    message = _refusal(profile)

    assert "Remove `requires_osprey_version` from profile.yml." in message
    assert UPGRADE not in message


def test_a_tier_spelling_the_key_is_refused_naming_the_tier(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write(repo / "profile.yml", "name: demo\n")
    tier = _write(repo / "tiers" / "readonly.yml", "name: readonly\n" + FLOOR)

    message = _refusal(tier)

    assert "from tiers/readonly.yml or run `osprey upgrade`." in message


def test_a_base_inside_the_repository_is_named_with_its_line(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write(repo / "shared" / "base.yml", "provider: anthropic\n" + FLOOR)
    profile = _write(repo / "profile.yml", "name: demo\nextends: shared/base.yml\n")

    message = _refusal(profile)

    assert "from shared/base.yml:2 or run `osprey upgrade`." in message


def test_a_base_outside_the_repository_is_named_and_never_sent_to_upgrade(
    tmp_path: Path,
) -> None:
    """``osprey upgrade`` never rewrites a file outside the repository, so it is not the fix."""
    outside = _write(tmp_path / "elsewhere" / "base.yml", FLOOR + "provider: anthropic\n")
    profile = _write(
        tmp_path / "repo" / "profile.yml", "name: demo\nextends: ../elsewhere/base.yml\n"
    )

    message = _refusal(profile)

    assert f"from {outside.resolve().as_posix()}:1." in message
    assert UPGRADE not in message


# ── The 003 step ─────────────────────────────────────────────────────────────


def test_the_step_deletes_the_key_from_every_layer_inside_the_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write(tmp_path / "elsewhere" / "base.yml", FLOOR + "provider: anthropic\n")
    _write(
        repo / "profile.yml",
        "name: demo\n"
        "extends: [shared/base.yml, ../elsewhere/base.yml]\n"
        "# Minimum OSPREY release that understands this profile's keys. Builds below it abort.\n"
        + FLOOR
        + "machine: demo-machine\n",
    )
    _write(
        repo / "shared" / "base.yml",
        "# Shared settings.\nrequires_osprey_version: >-\n  >=2026.8\nconfig: {}\n",
    )
    _write(repo / "tiers" / "readonly.yml", "name: readonly\n" + FLOOR)
    _write(repo / "profiles" / "lab.yml", FLOOR + "config: {}\n")

    changes = _step().plan(repo)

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
    _write(repo / "profile.yml", "name: demo\n# requires_osprey_version is gone\n")

    assert _step().plan(repo) == {}


def test_after_the_step_the_profile_loads(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    profile = _write(repo / "profile.yml", "name: demo\n" + FLOOR)

    for rel, data in _step().plan(repo).items():
        (repo / rel).write_bytes(data)

    assert load_profile_document(profile).profile.name == "demo"


def test_the_entry_examples_hold() -> None:
    from osprey_facility.ledger import _verify_examples, load_ledger

    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == ENTRY]
    assert entry.format == 3
    assert entry.kind == "automatic"
    assert _verify_examples(entry) == []
