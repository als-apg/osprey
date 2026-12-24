"""``requires_osprey_version`` is no profile key, and ``osprey upgrade`` deletes it.

A profile states no OSPREY version; CI installs the release the deployment
stamp records. The upgrade's entry deletes the key from every file inside the
repository, and a file that still spells it is refused as spelling an unknown
key.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from osprey.cli.build_profile_load import load_profile_document
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_connectors.errors import BuildProfileError

ENTRY = DEPLOYMENT_ENTRIES / "005-retire-requires-osprey-version"

#: The format that entry brings a deployment to.
ENTRY_FORMAT = int(ENTRY.name[:3])

FLOOR = "requires_osprey_version: '>=2026.10.0'\n"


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


# ── The entry's step ─────────────────────────────────────────────────────────────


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
    from osprey_facility.ledger import load_ledger, verify_examples

    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == ENTRY]
    assert entry.format == ENTRY_FORMAT
    assert entry.kind == "automatic"
    assert verify_examples(entry) == []


# ── A file that still spells it ─────────────────────────────────────────────────


@pytest.mark.parametrize("rel", ["profile.yml", "tiers/readonly.yml"])
def test_a_file_spelling_the_key_is_refused_as_an_unknown_key(tmp_path: Path, rel: str) -> None:
    repo = tmp_path / "repo"
    _write(repo / "profile.yml", "name: demo\n")
    path = _write(repo / rel, "name: demo\n" + FLOOR)

    with pytest.raises(BuildProfileError, match=r"Unknown .*requires_osprey_version"):
        load_profile_document(path)
