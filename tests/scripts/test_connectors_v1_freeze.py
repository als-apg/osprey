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
    ],
    ids=[
        "dropped-from-all",
        "member-removed",
        "parameter-removed",
        "default",
        "required-added",
        "re-exported",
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


KINDS = {"factory.py": FROZEN["factory.py"] + 'KINDS = ["a", "b"]\n'}


@pytest.fixture()
def repo_with_a_value(tmp_path: Path) -> Path:
    """A repository whose ``TAG`` holds a public list, ``factory.KINDS``."""
    _write(
        tmp_path,
        FROZEN | {"factory.py": KINDS["factory.py"].replace('"Thing"]', '"Thing", "KINDS"]')},
    )
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "release")
    _git(tmp_path, "tag", TAG)
    return tmp_path


def _with_kinds(repo: Path, value: str) -> None:
    text = (repo / PACKAGE / "factory.py").read_text(encoding="utf-8")
    _write(repo, {"factory.py": text.replace('KINDS = ["a", "b"]', f"KINDS = {value}")})


def test_a_value_that_grew_by_its_accepted_insertion_passes(
    repo_with_a_value: Path, monkeypatch
) -> None:
    monkeypatch.setattr(guard, "ACCEPTED_INSERTIONS", {"osprey_connectors.factory.KINDS": ", 'c'"})
    _with_kinds(repo_with_a_value, '["a", "b", "c"]')
    assert _changed(repo_with_a_value) == []


@pytest.mark.parametrize(
    "value",
    ['["a", "b", "c", "d"]', '["a", "c"]', '["a", "b", "c", "c"]'],
    ids=["one-more", "one-replaced", "inserted-twice"],
)
def test_any_other_change_to_that_value_still_fails(
    repo_with_a_value: Path, monkeypatch, value: str
) -> None:
    monkeypatch.setattr(guard, "ACCEPTED_INSERTIONS", {"osprey_connectors.factory.KINDS": ", 'c'"})
    _with_kinds(repo_with_a_value, value)
    [line] = _changed(repo_with_a_value)
    assert line.startswith("osprey_connectors.factory.KINDS: Attribute value was changed")


def test_the_guard_stands_down_without_the_tag(repo: Path) -> None:
    _write(repo, {"added.py": ""})
    assert guard.check(repo, "osprey-connectors-v2000.2.0") is None


def test_the_tree_keeps_the_frozen_v1_api() -> None:
    # None until the contract tag is cut (or where the clone lacks it): stood down.
    assert guard.check(REPO_ROOT, guard.V1_CONTRACT_TAG) in (None, [])
