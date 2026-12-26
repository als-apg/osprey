"""What tells an operator how a repository leaves its retired paths states what the code does.

- The guides of the two by-hand regroup entries hold the retired-to-current map,
  each in its section "Where each path goes": the deployment entry every move of
  :data:`tests._former_root_layout.FORMER_PATHS`, the facility entry every move of
  :data:`tests._former_facility_layout.FORMER_SOURCES`, and nothing else. No docs
  source holds a second copy.
- ``how-to/upgrade-a-deployment.rst`` has the steps. ``how-to/build-profiles.rst``
  links to it, and it alone links to the page of one release.
- The ``--revalidate`` entry of ``reference/cli.rst`` links to those steps and
  names the heading the hand-done steps print under.
- The refusal note of ``how-to/describe-your-facility.rst`` names the command
  the refusal prints, ``osprey upgrade``, and links to the ``--revalidate`` entry,
  which is not that command.
- ``how-to/control-systems/machine-repository.rst`` states the upgrade order of
  a shared machine repository, and the steps and the ``--revalidate`` entry link
  to it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.format_stamp import FACILITY_ENTRIES
from tests._former_facility_layout import DECK_PREFIX, FORMER_SOURCES
from tests._former_root_layout import FORMER_PATHS

_DOCS = Path(__file__).resolve().parents[2] / "docs" / "source"
_CLI_PAGE = _DOCS / "reference" / "cli.rst"
_UPGRADE_PAGE = _DOCS / "how-to" / "upgrade-a-deployment.rst"
_PROFILES_PAGE = _DOCS / "how-to" / "build-profiles.rst"
_FACILITY_PAGE = _DOCS / "how-to" / "describe-your-facility.rst"
_MACHINE_PAGE = _DOCS / "how-to" / "control-systems" / "machine-repository.rst"

_DEPLOYMENT_GUIDE = DEPLOYMENT_ENTRIES / "004-regroup-deployment-root-by-hand" / "guide.md"
_FACILITY_GUIDE = FACILITY_ENTRIES / "003-regroup-facility-tree-by-hand" / "guide.md"

#: The label the machine repository page's upgrade section carries.
_UPGRADE_LABEL = "machine-repository-upgrade"
#: The label of the ``--revalidate`` entry.
_REVALIDATE_LABEL = "cli-osprey-init-revalidate"
#: The label of the page that has the steps.
_STEPS_LABEL = "upgrading-osprey"
#: The page of one release, and its label.
_RELEASE_PAGE = "upgrading-to-this-release"
#: What a new-path cell writes for the last part of the old path.
_SAME_NAME = "<same>"
#: What a new-path cell says before the name a later step gives the file.
_LATER_NAME = "which a later step renames to"
#: The per-lane certificate directories, which the map writes as one row.
_LANE = re.compile(r"^(data|var/runtime)/\w+_curve$")

Moves = set[tuple[str, str]]


def _guide_section(guide: Path, title: str) -> str:
    """The text under the guide's heading *title*, up to the next heading."""
    text = guide.read_text(encoding="utf-8")
    start = text.index(f"\n## {title}\n")
    return text[start + 1 :].partition("\n\n")[2].partition("\n## ")[0]


def _map(guide: Path) -> str:
    return _guide_section(guide, "Where each path goes")


def _paths(cell: str) -> list[str]:
    """Every path the cell names, trailing ``/`` dropped."""
    return [path.rstrip("/") for path in re.findall(r"`([^`]+)`", cell)]


def _table_moves(section: str) -> Moves:
    """Every (old, new) move the section's table states.

    A new path stands for each old one of its row, or the two cells pair up in
    order. Names in parentheses after an old path are its children, which keep
    their name. A row that names a later step states the file's last place, for
    its old path and for the place this step gives it.
    """
    moves: Moves = set()
    rows = [line for line in section.splitlines() if line.startswith("|")]
    for row in rows[2:]:
        old_cell, new_cell = row.strip("|").split("|")
        olds, news = _paths(old_cell), _paths(new_cell)
        if _LATER_NAME in new_cell:
            *places, last = news
            moves.update((path, last) for path in [*olds, *places])
            continue
        if "` (`" in old_cell:
            parent, *children = olds
            olds = [f"{parent}/{child}" for child in children]
            news = [f"{news[0]}/{_SAME_NAME}"]
        if len(news) == 1:
            news *= len(olds)
        for old, new in zip(olds, news, strict=True):
            moves.add((old, new.replace(_SAME_NAME, old.rsplit("/", 1)[-1])))
    return moves


def _lane(path: str) -> str:
    """*path* with a lane's certificate directory written as the map writes it."""
    return re.sub(r"\w+_curve$", "<lane>_curve", path) if _LANE.match(path) else path


#: Each guide beside the moves the code makes for it.
_MAPS = [
    pytest.param(
        _DEPLOYMENT_GUIDE,
        {(_lane(former.old), _lane(former.new)) for former in FORMER_PATHS},
        id="deployment",
    ),
    pytest.param(
        _FACILITY_GUIDE,
        {(former.old, former.new) for former in FORMER_SOURCES},
        id="facility",
    ),
]


@pytest.mark.parametrize(("guide", "code_moves"), _MAPS)
def test_the_map_states_every_retired_path_and_no_other(guide: Path, code_moves: Moves) -> None:
    assert _table_moves(_map(guide)) == code_moves


@pytest.mark.parametrize(("guide", "code_moves"), _MAPS)
def test_map_reader_sees_a_dropped_and_a_wrong_path(guide: Path, code_moves: Moves) -> None:
    """Negative control: a path missing from the table, or sent elsewhere, is a difference."""
    section = _map(guide)
    old, new = sorted(code_moves)[0]
    dropped = re.sub(rf"`{re.escape(old)}/?`,?\s*", "", section, count=1)
    assert dropped != section
    assert _table_moves(dropped) != code_moves
    top = new.split("/")[0]
    misplaced = re.sub(rf"\| `{re.escape(top)}/", f"| `wrong-{top}/", section, count=1)
    assert misplaced != section
    assert _table_moves(misplaced) != code_moves


def _tables_a_move(text: str) -> bool:
    """Whether *text* puts a retired facility path beside its current one."""
    old, new = "benchmarks/cross_paradigm/queries", "benchmarks/channel_finder"
    assert (old, new) in {(former.old, former.new) for former in FORMER_SOURCES}
    return bool(re.search(rf"``{old}/?``[^`]*``{new}/?``", text))


def test_no_docs_source_holds_a_second_map() -> None:
    holders = [
        page.relative_to(_DOCS).as_posix()
        for page in sorted(_DOCS.rglob("*.rst"))
        if _tables_a_move(page.read_text(encoding="utf-8"))
    ]
    assert holders == []


def test_the_second_map_search_sees_a_list_table() -> None:
    """Negative control: the two cells of a list-table row lie on two lines."""
    assert _tables_a_move(
        "   * - ``benchmarks/cross_paradigm/queries/``\n     - ``benchmarks/channel_finder/``\n"
    )


def test_the_facility_guide_names_the_deck_rewrite() -> None:
    finish = _guide_section(_FACILITY_GUIDE, "How to finish")
    assert "`deck:` value" in finish
    assert f"`{DECK_PREFIX}`" in finish


@pytest.mark.parametrize("guide", [_DEPLOYMENT_GUIDE, _FACILITY_GUIDE])
def test_the_guides_leave_the_rewrite_to_the_upgrade(guide: Path) -> None:
    assert "Run `osprey upgrade` again" in _guide_section(guide, "How to finish")
    assert "revalidate" not in guide.read_text(encoding="utf-8")


def test_build_profiles_links_to_the_steps() -> None:
    """The heading keeps the page's ``#upgrading-osprey`` anchor."""
    text = _PROFILES_PAGE.read_text(encoding="utf-8")
    heading = "Upgrading OSPREY\n----------------\n"
    section = text[text.index(heading) + len(heading) : text.index("\nWhat the build does\n")]
    assert f":ref:`{_STEPS_LABEL}`" in section
    assert ".. code-block::" not in section


def test_only_the_steps_link_to_the_page_of_one_release() -> None:
    """Every page but the navigation, which lists it, and the page itself."""
    holders = [
        page.relative_to(_DOCS).as_posix()
        for pattern in ("*.rst", "*.inc")
        for page in sorted(_DOCS.rglob(pattern))
        if page.stem != _RELEASE_PAGE
        and re.search(rf"[</`]{_RELEASE_PAGE}[>`]", page.read_text(encoding="utf-8"))
    ]
    assert holders == [_UPGRADE_PAGE.relative_to(_DOCS).as_posix()]


def _revalidate_entry() -> str:
    """The ``--revalidate`` entry, from its label up to the next option."""
    text = _CLI_PAGE.read_text(encoding="utf-8")
    start = text.index(f".. _{_REVALIDATE_LABEL}:")
    return text[start : text.index("``--up``", start)]


def test_revalidate_entry_links_the_steps_and_names_the_hand_steps() -> None:
    entry = _revalidate_entry()
    assert f":ref:`{_STEPS_LABEL}`" in entry
    assert '"Left for you to do by hand"' in entry
    assert f"<{_UPGRADE_LABEL}>`" in entry


def test_refusal_note_names_the_upgrade() -> None:
    text = _FACILITY_PAGE.read_text(encoding="utf-8")
    note = text[text.index("A tree in an older format is refused") :]
    note = " ".join(note[: note.index("\nIdentity\n")].split())
    assert "Run ``osprey upgrade``" in note
    assert "``osprey init --revalidate`` refuses such a tree too" in note
    assert f"<{_REVALIDATE_LABEL}>`" in note


def test_the_steps_link_to_the_machine_order() -> None:
    assert f"<{_UPGRADE_LABEL}>`" in _UPGRADE_PAGE.read_text(encoding="utf-8")


def test_machine_page_states_the_upgrade_order() -> None:
    text = _MACHINE_PAGE.read_text(encoding="utf-8")
    start = text.index(f".. _{_UPGRADE_LABEL}:")
    section = text[start:]
    assert "every deployment that mounts" in section
    assert "#. In the machine repository, run ``osprey upgrade``" in section
