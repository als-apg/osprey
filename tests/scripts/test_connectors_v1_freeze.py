"""The osprey-connectors V1 freeze guard: the public API stays as the contract tag states it.

The guard is ``scripts/check_connectors_v1_freeze.py``. Each fixture is a small
git repository under ``tmp_path`` with the package's layout, tagged, then
changed; the guard must go red on every kind of departure it claims to see and
stay green on private changes. The last test holds the real tree to the tag.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_PATH = REPO_ROOT / "scripts" / "check_connectors_v1_freeze.py"


def _load_guard():
    spec = importlib.util.spec_from_file_location("check_connectors_v1_freeze", GUARD_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load_guard()

TAG = "osprey-connectors-v2000.1.0"
PACKAGE = Path(guard.SOURCE) / "osprey_connectors"

FROZEN = {
    "__init__.py": "",
    "factory.py": (
        '__all__ = ["build", "Thing"]\n'
        "def build(target, timeout=1.0, *, confirm=True):\n    return target\n"
        "class Thing:\n    def read(self, channel):\n        return channel\n"
    ),
    "control/__init__.py": 'from ._impl import Connector\n__all__ = ["Connector"]\n',
    "control/_impl.py": (
        "class Connector:\n    def write(self, channel, value, confirm=None):\n        pass\n"
    ),
    "_private.py": "def helper(a):\n    return a\n",
    "limits.py": "LIMIT = 1.0\n",
}


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args],
        check=True,
        capture_output=True,
    )


def _write(root: Path, files: dict[str, str]) -> None:
    for relative, text in files.items():
        path = root / PACKAGE / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """A repository whose ``TAG`` holds ``FROZEN``."""
    _write(tmp_path, FROZEN)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "release")
    _git(tmp_path, "tag", TAG)
    return tmp_path


def _changed(repo: Path) -> list[str]:
    lines = guard.check(repo, TAG)
    assert lines is not None
    return lines


def test_the_tagged_tree_itself_passes(repo: Path) -> None:
    assert _changed(repo) == []


def test_the_tag_is_read_without_a_branch_another_run_could_hold(repo: Path) -> None:
    """Branches are shared by every worktree of a clone, so two guard runs at once (two
    test workers, two worktrees) must not each need a branch named after the tag."""
    _git(repo, "branch", "griffe-" + TAG.replace(".", "-"))
    _git(repo, "branch", "griffe-" + TAG)
    assert _changed(repo) == []
    branches = subprocess.run(
        ["git", "-C", str(repo), "branch", "--list", "griffe-*"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert sorted(branches) == sorted(["griffe-" + TAG.replace(".", "-"), "griffe-" + TAG])


def test_a_private_change_passes(repo: Path) -> None:
    _write(
        repo,
        {
            "_private.py": "def helper(a, b):\n    return a\ndef other():\n    pass\n",
            "control/_impl.py": FROZEN["control/_impl.py"]
            + "    def _cache(self):\n        pass\n",
        },
    )
    assert _changed(repo) == []


@pytest.mark.parametrize(
    ("files", "path", "what"),
    [
        (
            {"factory.py": FROZEN["factory.py"].replace('["build", "Thing"]', '["build"]')},
            "osprey_connectors.factory.Thing",
            "no longer public API",
        ),
        (
            # Removed from a class re-exported from a private module: named by its public path.
            {"control/_impl.py": "class Connector:\n    pass\n"},
            "osprey_connectors.control.Connector.write",
            "no longer public API",
        ),
        (
            {"factory.py": FROZEN["factory.py"].replace(", *, confirm=True", "")},
            "osprey_connectors.factory.build",
            "Parameter was removed",
        ),
        (
            {"factory.py": FROZEN["factory.py"].replace("timeout=1.0", "timeout=5.0")},
            "osprey_connectors.factory.build",
            "Parameter default was changed",
        ),
        (
            {"factory.py": FROZEN["factory.py"].replace("confirm=True", "confirm=True, mode")},
            "osprey_connectors.factory.build",
            "Parameter was added as required",
        ),
        (
            # A class re-exported from a private module is public API all the same.
            {"control/_impl.py": FROZEN["control/_impl.py"].replace(", confirm=None", "")},
            "osprey_connectors.control._impl.Connector.write",
            "Parameter was removed",
        ),
        (
            {"limits.py": "LIMIT = 2.0\n"},
            "osprey_connectors.limits.LIMIT",
            "Attribute value was changed: 1.0 -> 2.0",
        ),
    ],
    ids=[
        "dropped-from-all",
        "member-removed",
        "parameter-removed",
        "default",
        "required-added",
        "re-exported",
        "value",
    ],
)
def test_a_breaking_change_fails(repo: Path, files: dict[str, str], path: str, what: str) -> None:
    _write(repo, files)
    [line] = _changed(repo)
    assert line.startswith(f"{path}: {what}")


def test_new_public_api_fails_at_its_outermost_object(repo: Path) -> None:
    _write(
        repo,
        {
            "factory.py": FROZEN["factory.py"].replace('"Thing"]', '"Thing", "Other"]')
            + "class Other:\n    def go(self):\n        pass\n",
            "control/_impl.py": FROZEN["control/_impl.py"] + "    def flush(self):\n        pass\n",
            "added.py": "def fresh():\n    pass\n",
        },
    )
    assert _changed(repo) == [
        "osprey_connectors.added: new public API",
        "osprey_connectors.control.Connector.flush: new public API",
        "osprey_connectors.factory.Other: new public API",
    ]


def test_the_v2_package_is_no_departure(repo: Path) -> None:
    _write(
        repo,
        {
            "v2/__init__.py": "",
            "v2/record.py": '__all__ = ["Record"]\nclass Record:\n    pass\n',
        },
    )
    assert _changed(repo) == []
    _write(repo, {"v2x.py": "def new():\n    pass\n"})
    assert _changed(repo) == ["osprey_connectors.v2x: new public API"]


def test_an_accepted_name_passes_and_brings_nothing_else(repo: Path, monkeypatch) -> None:
    monkeypatch.setattr(guard, "ACCEPTED_NAMES", frozenset({"osprey_connectors.factory.Other"}))
    _write(
        repo,
        {
            "factory.py": FROZEN["factory.py"].replace('"Thing"]', '"Thing", "Other", "More"]')
            + "class Other:\n    pass\nclass More:\n    pass\n"
        },
    )
    assert _changed(repo) == ["osprey_connectors.factory.More: new public API"]


def test_an_accepted_change_passes_and_any_other_change_at_its_path_fails(
    repo: Path, monkeypatch
) -> None:
    was, now = (f"[positional or keyword] timeout: None = {value}" for value in ("1.0", "5.0"))
    change = f"Parameter default was changed: {was} -> {now}"
    monkeypatch.setattr(guard, "ACCEPTED_CHANGES", {"osprey_connectors.factory.build": (change,)})
    _write(repo, {"factory.py": FROZEN["factory.py"].replace("timeout=1.0", "timeout=5.0")})
    assert _changed(repo) == []

    _write(repo, {"factory.py": FROZEN["factory.py"].replace("timeout=1.0", "timeout=9.0")})
    assert _changed(repo) == [f"osprey_connectors.factory.build: {change.replace('5.0', '9.0')}"]


def test_every_accepted_change_is_a_change_of_the_tree(monkeypatch) -> None:
    """An exception the tree no longer makes is stale and is taken out."""
    if not guard.has_tag(guard.REPO_ROOT, guard.V1_CONTRACT_TAG):
        pytest.skip("the clone lacks the V1 contract tag")
    accepted = dict(guard.ACCEPTED_CHANGES)
    monkeypatch.setattr(guard, "ACCEPTED_CHANGES", {})
    found = guard.departures(guard.REPO_ROOT, guard.V1_CONTRACT_TAG)
    assert found is not None
    assert {path: found.get(path) for path in accepted} == {
        path: list(changes) for path, changes in accepted.items()
    }


def test_every_accepted_name_is_public_api_of_the_tree() -> None:
    """An exception that names nothing in the tree is stale and is taken out."""
    tree = guard.public_objects(guard._load(guard.REPO_ROOT, None)).keys()
    assert guard.ACCEPTED_NAMES <= tree, sorted(guard.ACCEPTED_NAMES - tree)


def test_the_changes_the_guard_cannot_see_are_recorded() -> None:
    """The guard does not report a value changed inside a ``Literal`` annotation, nor a
    refusal added to a reader, so each is recorded by hand: the behaviours document's
    file name and its refusal of the retired spellings; the composite's start-state
    reset and its refusal of an out-of-band client write; the refusal of the apply
    time's retired spelling; and a control-context record's target widened to name no
    target. Each is named, and each is public API of the tree."""
    behaviours = {
        "osprey_connectors.simulation.view.SimulatorView",
        "osprey_connectors.simulation.view.SimulatorView.document",
        "osprey_connectors.simulation.texture.TextureModel",
    }
    composite = {
        "osprey_connectors.simulation.composite.Composite.reset",
        "osprey_connectors.simulation.composite.Composite.set",
        "osprey_connectors.simulation.composite.Composite.write",
    }
    apply_time = {"osprey_connectors.simulation.state.parse_active_state"}
    no_target = {"osprey_connectors.control_context.ControlContext.target"}
    assert set(guard.ACCEPTED_UNSEEN_CHANGES) == behaviours | composite | apply_time | no_target
    assert all("applied_at=" in guard.ACCEPTED_UNSEEN_CHANGES[path] for path in apply_time)
    assert "str | None" in guard.ACCEPTED_UNSEEN_CHANGES[next(iter(no_target))]
    assert all("behaviours" in guard.ACCEPTED_UNSEEN_CHANGES[path] for path in behaviours)
    assert (
        "rebuilds"
        in guard.ACCEPTED_UNSEEN_CHANGES["osprey_connectors.simulation.composite.Composite.reset"]
    )
    assert all(
        "value_range" in guard.ACCEPTED_UNSEEN_CHANGES[path]
        for path in composite - {"osprey_connectors.simulation.composite.Composite.reset"}
    )
    tree = guard.public_objects(guard._load(guard.REPO_ROOT, None)).keys()
    assert set(guard.ACCEPTED_UNSEEN_CHANGES) <= tree


def test_an_accepted_removal_passes_and_any_other_removal_fails(repo: Path, monkeypatch) -> None:
    monkeypatch.setattr(guard, "ACCEPTED_REMOVALS", frozenset({"osprey_connectors.factory.Thing"}))
    _write(repo, {"factory.py": FROZEN["factory.py"].replace('"Thing"]', "]")})
    assert _changed(repo) == []

    monkeypatch.setattr(guard, "ACCEPTED_REMOVALS", frozenset())
    assert _changed(repo) == ["osprey_connectors.factory.Thing: no longer public API"]


def test_every_accepted_removal_is_gone_from_the_tree() -> None:
    """A removal the tree still has public is stale and is taken out."""
    tree = guard.public_objects(guard._load(guard.REPO_ROOT, None)).keys()
    assert not guard.ACCEPTED_REMOVALS & tree, sorted(guard.ACCEPTED_REMOVALS & tree)


def test_the_guard_stands_down_without_the_tag(repo: Path) -> None:
    _write(repo, {"added.py": ""})
    assert guard.check(repo, "osprey-connectors-v2000.2.0") is None


def test_the_tree_keeps_the_frozen_v1_api() -> None:
    # None until the contract tag is cut (or where the clone lacks it): stood down.
    assert guard.check(REPO_ROOT, guard.V1_CONTRACT_TAG) in (None, [])
