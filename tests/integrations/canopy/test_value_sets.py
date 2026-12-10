"""The saved value sets a screen's save press keeps: one store per control target.

A set is one file, ``<repo root>/var/canopy_value_sets/<target>/<id>.json``.
It holds values and nothing else, a save replaces the whole set, and a set
saved against one control target is never read for another.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from osprey.integrations.canopy import value_sets
from osprey.integrations.canopy.value_sets import (
    VALUE_SETS_DIR,
    ValueSetRefused,
    ValueSetStoreError,
    read_set,
    value_sets_dir,
    write_set,
)


@pytest.fixture(autouse=True)
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(value_sets, "_repo_root", lambda: tmp_path)
    return tmp_path


def test_the_directory_is_keyed_by_the_target_and_shared(repo: Path) -> None:
    """Created here, a level gets the mode the deploy gives it: shared with the
    group, closed to everyone else."""
    directory = value_sets_dir("va")

    assert directory == repo / "var" / VALUE_SETS_DIR / "va"
    for level in (directory, directory.parent):
        mode = stat.S_IMODE(level.stat().st_mode)
        assert mode & 0o777 == 0o770
        if level.stat().st_gid in os.getgroups():
            assert mode & stat.S_ISGID


def test_a_name_that_is_no_control_target_gets_no_directory(repo: Path) -> None:
    with pytest.raises(ValueSetStoreError, match="control target"):
        value_sets_dir("../elsewhere")

    assert not (repo / "var").exists()


def test_a_set_that_was_never_saved_reads_as_none() -> None:
    assert read_set("va", "dev-4-user") is None


def test_a_saved_set_reads_back_as_saved() -> None:
    stored, created = write_set(
        "va", "dev-4-user", {"name": "DEV:4-user", "values": {"DEV:4:GAP:SET": 12.5, "M": "on"}}
    )

    assert created is True
    assert stored["id"] == "dev-4-user"
    assert stored["name"] == "DEV:4-user"
    assert stored["values"] == {"DEV:4:GAP:SET": 12.5, "M": "on"}
    assert stored["updated"].endswith("Z")
    assert read_set("va", "dev-4-user") == stored


def test_a_second_save_replaces_the_whole_set() -> None:
    write_set("va", "s", {"name": "s", "values": {"A": 1, "B": 2}})

    stored, created = write_set("va", "s", {"name": "s", "values": {"B": 3}})

    assert created is False
    assert stored["values"] == {"B": 3}
    assert read_set("va", "s")["values"] == {"B": 3}


def test_a_set_of_one_target_is_not_read_for_another() -> None:
    write_set("va", "s", {"name": "s", "values": {"A": 1}})

    assert read_set("live", "s") is None


def test_the_file_is_shared_and_leaves_no_temporary_beside_it(repo: Path) -> None:
    write_set("va", "s", {"name": "s", "values": {"A": 1}})

    directory = repo / "var" / VALUE_SETS_DIR / "va"
    assert [path.name for path in directory.iterdir()] == ["s.json"]
    assert stat.S_IMODE((directory / "s.json").stat().st_mode) == 0o664


@pytest.mark.parametrize("set_id", ["", "UPPER", "a/b", "..", "a.json", "x" * 65, "a b"])
def test_an_id_outside_the_grammar_is_refused(set_id: str) -> None:
    with pytest.raises(ValueSetRefused):
        read_set("va", set_id)
    with pytest.raises(ValueSetRefused):
        write_set("va", set_id, {"name": "s", "values": {}})


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {"values": {"A": 1}},
        {"name": "", "values": {"A": 1}},
        {"name": 3, "values": {"A": 1}},
        {"name": "s"},
        {"name": "s", "values": [1]},
        {"name": "s", "values": {"A": None}},
        {"name": "s", "values": {"A": True}},
        {"name": "s", "values": {"A": [1, 2]}},
        {"name": "s", "values": {"A": float("nan")}},
        {"name": "s", "values": {"A": float("inf")}},
        {"name": "s", "values": {"": 1}},
        {"name": "s", "values": {"A": 1}, "extra": 1},
    ],
)
def test_a_body_that_is_not_a_set_is_refused_and_nothing_is_stored(body) -> None:
    with pytest.raises(ValueSetRefused):
        write_set("va", "s", body)

    assert read_set("va", "s") is None


def test_a_set_with_too_many_channels_is_refused() -> None:
    values = {f"C{i}": i for i in range(value_sets.MAX_CHANNELS + 1)}

    with pytest.raises(ValueSetRefused, match="channels"):
        write_set("va", "s", {"name": "s", "values": values})


def test_a_link_where_a_set_should_be_is_not_followed(repo: Path) -> None:
    directory = value_sets_dir("va")
    outside = repo / "outside.json"
    outside.write_text(
        json.dumps({"id": "s", "name": "s", "values": {"A": 1}, "updated": "x"}), encoding="utf-8"
    )
    (directory / "s.json").symlink_to(outside)

    with pytest.raises(ValueSetStoreError):
        read_set("va", "s")


def test_a_file_that_holds_no_set_is_a_store_error() -> None:
    directory = value_sets_dir("va")
    (directory / "s.json").write_text("[1, 2]", encoding="utf-8")

    with pytest.raises(ValueSetStoreError, match="s"):
        read_set("va", "s")


def test_a_linked_target_directory_is_refused(repo: Path) -> None:
    root = repo / "var" / VALUE_SETS_DIR
    root.mkdir(parents=True)
    (repo / "elsewhere").mkdir()
    (root / "va").symlink_to(repo / "elsewhere")

    with pytest.raises(ValueSetStoreError):
        write_set("va", "s", {"name": "s", "values": {"A": 1}})

    assert list((repo / "elsewhere").iterdir()) == []
