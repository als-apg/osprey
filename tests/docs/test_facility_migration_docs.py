"""The page that tells an operator how a repository leaves its retired paths states what the code does.

``how-to/build-profiles.rst`` holds the retired-to-current map: every move of
:func:`osprey.repo_layout.retired_moves` and, under its facility marker row,
every move of :func:`osprey_facility.source_tree.retired_moves`, and nothing
else. It names the deck-value rewrite.
"""

from __future__ import annotations

import re
from pathlib import Path

from osprey import repo_layout
from osprey_facility import source_tree

_DOCS = Path(__file__).resolve().parents[2] / "docs" / "source"
_PROFILES_PAGE = _DOCS / "how-to" / "build-profiles.rst"

#: The label of the section that holds the map.
_MAP_LABEL = "profile-root-migration"
#: The row after which the map's rows are relative to a facility tree.
_FACILITY_MARKER = "*Inside a facility tree:*"
#: A current-path cell that keeps each retired name under one directory.
_SAME_NAME = re.compile(r"^the same name under ``([^`]+)``$")
#: The per-lane certificate directories, which the map writes as one row.
_LANE = re.compile(r"^(data|var/runtime)/\w+_curve$")

Moves = set[tuple[str, str]]


def _map_section() -> str:
    """The map's section, from its label up to the first paragraph after the table."""
    text = _PROFILES_PAGE.read_text(encoding="utf-8")
    start = text.index(f".. _{_MAP_LABEL}:")
    return text[start : text.index("Every command that reads the sources", start)]


def _rows(section: str) -> list[tuple[str, str]]:
    """Every body row of the section's list-table as (retired cell, current cell)."""
    cells: list[list[str]] = []
    for line in section.splitlines():
        if line.startswith("   * - "):
            cells.append([line[7:].strip(), ""])
        elif line.startswith("     - ") or line == "     -":
            cells[-1][1] = line[6:].strip()
        elif line.startswith("       ") and cells and not cells[-1][1]:
            cells[-1][0] += " " + line.strip()
    return [(old, new) for old, new in cells[1:]]


def _table_moves(section: str) -> tuple[Moves, Moves]:
    """The (root, facility) moves the map states, trailing ``/`` dropped."""
    root: Moves = set()
    facility: Moves = set()
    target = root
    for old_cell, new_cell in _rows(section):
        if old_cell == _FACILITY_MARKER:
            target = facility
            continue
        same = _SAME_NAME.match(new_cell)
        for old in re.findall(r"``([^`]+)``", old_cell):
            old = old.rstrip("/")
            name = old.rsplit("/", 1)[-1]
            new = f"{same.group(1)}{name}" if same else new_cell.strip("`").rstrip("/")
            target.add((old, new))
    return root, facility


def _lane(path: str) -> str:
    """*path* with a lane's certificate directory written as the map writes it."""
    return re.sub(r"\w+_curve$", "<lane>_curve", path) if _LANE.match(path) else path


def _code_moves() -> tuple[Moves, Moves]:
    root = {(_lane(move.old), _lane(move.new)) for move in repo_layout.retired_moves()}
    facility = {(old, new) for old, new, _content in source_tree.retired_moves()}
    return root, facility


def test_the_map_states_every_retired_path_and_no_other() -> None:
    assert _table_moves(_map_section()) == _code_moves()


def test_the_map_names_the_deck_rewrite() -> None:
    section = _map_section()
    old_prefix, new_prefix = source_tree.retired_deck_prefix()
    assert f"``{old_prefix}``" in section
    assert f"``{new_prefix}``" in section
