"""The build README draws the facility sources the deployment holds, not a fixed tree."""

from __future__ import annotations

from pathlib import Path

from osprey.cli.templates.manager import _facility_tree_entries, facility_tree

_FACILITIES = Path(__file__).resolve().parents[2] / "src" / "osprey" / "templates" / "facilities"


def _drawn(tree: str) -> list[str]:
    return [line.split("#")[0].strip().lstrip("│├└─ ") for line in tree.splitlines()]


def test_the_hello_world_facility_is_drawn_with_only_its_own_files() -> None:
    assert _drawn(facility_tree(_FACILITIES / "hello_world")) == [
        "facility/",
        "identity.yaml",
        "records/",
        "limits.yaml",
        "simulation/",
        "behaviours.yaml",
    ]


def test_every_entry_the_tree_can_name_is_one_the_example_facility_holds() -> None:
    """The example facility carries every slot, so a stale note fails here."""
    example = _FACILITIES / "example"
    missing = [path for path, _ in _facility_tree_entries() if not (example / path).exists()]
    assert not missing
    drawn = _drawn(facility_tree(example))
    assert "signals.yaml" in drawn


def test_no_facility_directory_draws_nothing(tmp_path: Path) -> None:
    assert facility_tree(tmp_path / "facility") == ""
