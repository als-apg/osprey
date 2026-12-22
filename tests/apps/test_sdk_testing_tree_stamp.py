"""A synthetic facility tree carries the format stamp a fresh ``osprey init`` tree carries.

:func:`osprey.apps.sdk.testing.write_tree` stamps the ``facility/`` root it
creates at the current facility format once that root holds machine facts. A
root that existed before the call, or one that ends up holding no machine
fact, is left without a stamp.
"""

from __future__ import annotations

from pathlib import Path

from osprey.apps.sdk.testing import plain_tree, synthetic_deployment, write_tree
from osprey_facility.format_stamp import (
    FORMAT_STAMP_NAME,
    current_facility_format,
    read_facility_stamp,
)


def test_a_root_the_call_creates_is_stamped_at_the_current_format(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "repo" / "facility", plain_tree())

    stamp = read_facility_stamp(root)
    assert stamp.present
    assert stamp.error is None
    assert stamp.number == current_facility_format()


def test_a_root_that_already_existed_is_never_stamped(tmp_path: Path) -> None:
    root = tmp_path / "facility"
    root.mkdir()

    write_tree(root, plain_tree())

    assert not (root / FORMAT_STAMP_NAME).exists()


def test_a_created_root_holding_no_machine_fact_is_not_stamped(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "facility", {"knowledge/notes.md": "# Notes\n"})

    assert not (root / FORMAT_STAMP_NAME).exists()


def test_an_empty_tree_leaves_its_created_root_unstamped(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "facility", {})

    assert root.is_dir()
    assert not (root / FORMAT_STAMP_NAME).exists()


def test_a_synthetic_deployment_facility_tree_is_stamped(tmp_path: Path) -> None:
    deployment = synthetic_deployment(tmp_path / "repo", apps={})

    stamp = read_facility_stamp(deployment.root / "facility")
    assert stamp.number == current_facility_format()
