"""The ``check.py`` of both shipped format-2 entries, against the retired-layout detectors.

Each check is self-contained, so it re-states its guide's "Already done?"
definition instead of calling :func:`osprey.repo_retired.plan_retired` or
:func:`osprey_facility.retired.find_retired`. Those detectors also report what
later entries retire (#3427's spellings, such as ``simulation/seeds.yaml``),
so every comparison restricts them to the format-2 entry's own table. The
trees compared are each guide's example, the previous release's repo and the
current exemplar. The ledger checker refuses a guided entry without a check.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from osprey import repo_layout
from osprey.repo_retired import plan_retired
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility import source_tree
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import _verify_examples, load_ledger
from osprey_facility.retired import find_retired
from tests.cli.test_init_revalidate import _previous_release_repo
from tests.fixtures.lifecycle_repo import exemplar_source_files

FACILITY_ENTRY = FACILITY_ENTRIES / "002-regroup-facility-tree"
DEPLOYMENT_ENTRY = DEPLOYMENT_ENTRIES / "002-regroup-deployment-root"
FACILITY = repo_layout.entry("facility").path


def _remaining(entry: Path) -> Callable[[Path], list[str]]:
    name = f"_entry_check_{entry.parent.name}_{entry.name}".replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, entry / "check.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert name not in sys.modules
    return module.remaining


facility_remaining = _remaining(FACILITY_ENTRY)
deployment_remaining = _remaining(DEPLOYMENT_ENTRY)


def _guide_olds(entry: Path) -> list[str]:
    """Every old path the entry's ``What moved`` table names, as written, without a slash."""
    text = (entry / "guide.md").read_text(encoding="utf-8")
    table = text.partition("## What moved")[2].partition("\n\n|")[2].partition("\n\n")[0]
    olds: list[str] = []
    for row in table.splitlines()[2:]:
        old_cell = row.split("|")[1]
        olds.extend(path.rstrip("/") for path in re.findall(r"`([^`]+)`", old_cell))
    return olds


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


# --- facility -----------------------------------------------------------------


#: The facility tree's format-2 old paths: every retired path but the ones a
#: later entry retires and the benchmark queries the deployment entry moves.
FACILITY_OLDS = [
    old
    for old, new, content in source_tree.retired_moves()
    if not content and old != "simulation/seeds.yaml"
]


def _facility_detected(root: Path) -> set[str]:
    """The format-2 old paths :func:`find_retired` reports, plus ``deck:`` for a deck value."""
    layout = find_retired(root)
    paths = [move.old for move in layout.moves]
    paths += [clash.old.relative_to(root).as_posix() for clash in layout.clashes]
    found = {
        old for path in paths for old in FACILITY_OLDS if path == old or path.startswith(f"{old}/")
    }
    return found | ({"deck:"} if layout.deck_edits else set())


def _facility_named(root: Path) -> set[str]:
    """The old paths the facility check names, plus ``deck:`` for a deck value."""
    named: set[str] = set()
    for sentence in facility_remaining(root):
        moved = re.match(r"`([^`]+)` is still at its old path", sentence)
        named.add(moved[1] if moved else "deck:")
    return named


def test_the_facility_check_counts_exactly_its_guides_old_paths() -> None:
    olds = _guide_olds(FACILITY_ENTRY)
    assert sorted(olds) == sorted(FACILITY_OLDS)


@pytest.mark.parametrize("side", ["before", "after"])
def test_the_facility_check_agrees_with_the_detector_on_its_examples(side: str) -> None:
    root = FACILITY_ENTRY / "example" / side
    assert _facility_named(root) == _facility_detected(root)
    assert bool(facility_remaining(root)) == (side == "before")


def test_the_facility_check_agrees_with_the_detector_on_the_previous_release(
    tmp_path: Path,
) -> None:
    root = _previous_release_repo(tmp_path / "repo") / "data" / FACILITY
    assert facility_remaining(root)
    assert _facility_named(root) == _facility_detected(root)


def test_the_facility_check_finds_nothing_in_the_current_exemplar(tmp_path: Path) -> None:
    root = _write(tmp_path / "repo", exemplar_source_files()) / FACILITY
    assert root.is_dir()
    assert facility_remaining(root) == []
    assert _facility_detected(root) == set()


def test_the_later_seeds_rename_is_not_the_facility_checks(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    shutil.copytree(FACILITY_ENTRY / "example" / "after", root)
    _write(root, {"simulation/seeds.yaml": "- name: QF\n"})
    assert facility_remaining(root) == []
    assert _facility_detected(root) == set()
    assert not find_retired(root).empty


@pytest.mark.parametrize("old", FACILITY_OLDS)
def test_each_facility_old_path_is_named(tmp_path: Path, old: str) -> None:
    target = old if old.endswith(".yaml") else f"{old}/x.yaml"
    root = _write(tmp_path / "tree", {target: "- {}\n"})
    [sentence] = facility_remaining(root)
    assert f"`{old}`" in sentence


def test_a_facility_directory_holding_only_hidden_files_is_no_old_path(tmp_path: Path) -> None:
    root = _write(tmp_path / "tree", {"decks/.keep": "", "scenarios/.cache/x.yaml": "x\n"})
    assert facility_remaining(root) == []
    assert _facility_detected(root) == set()


@pytest.mark.parametrize("models", ["models.yaml", "simulation/models.yaml"])
def test_an_old_deck_value_is_named_with_its_line(tmp_path: Path, models: str) -> None:
    text = "- name: a\n  deck: simulation/decks/a.json\n- name: b\n  deck: decks/b.json\n"
    root = _write(tmp_path / "tree", {models: text})
    left = facility_remaining(root)
    assert f"`{models}` line 4 names the deck `decks/b.json`" in left[-1]
    assert "`simulation/decks/b.json`" in left[-1]
    assert _facility_named(root) == _facility_detected(root)


def test_an_unreadable_models_file_holds_no_deck_value(tmp_path: Path) -> None:
    root = _write(tmp_path / "tree", {"simulation/models.yaml": "deck: decks/a.json\n: ["})
    assert facility_remaining(root) == []


# --- deployment ---------------------------------------------------------------


#: The facility half's move that belongs to the deployment entry.
_QUERIES = next(old for old, _new, content in source_tree.retired_moves() if content)


def _deployment_detected(root: Path) -> list[str]:
    """What :func:`plan_retired` reports under the format-2 deployment table only."""
    plan = plan_retired(root)
    layout = plan.layout
    found = [move.old for move in layout.moves]
    found += [str(clash.old) for clash in layout.clashes]
    found += [*layout.leftovers, *layout.data_keys, *layout.shipped]
    if plan.facility is not None:
        found += [move.old for move in plan.facility.moves if move.old.startswith(_QUERIES)]
    return found


def test_the_deployment_check_counts_its_guides_old_paths() -> None:
    olds = {old.removesuffix("/") for old in _guide_olds(DEPLOYMENT_ENTRY)}
    declared = {move.old for move in repo_layout.retired_moves()}
    # The guide folds the `<lane>_curve` rows into one pattern and names the
    # three canopy folders under their parent.
    assert declared - olds == {
        old for old in declared if old.endswith("_curve") or old.startswith("data/canopy/")
    }
    assert f"data/{FACILITY}/{_QUERIES}" in olds


@pytest.mark.parametrize("side", ["before", "after"])
def test_the_deployment_check_agrees_with_the_detector_on_its_examples(
    tmp_path: Path, side: str
) -> None:
    root = Path(shutil.copytree(DEPLOYMENT_ENTRY / "example" / side, tmp_path / "repo"))
    expected = side == "before"
    assert bool(deployment_remaining(root)) == bool(_deployment_detected(root)) == expected


def test_the_deployment_check_agrees_with_the_detector_on_the_previous_release(
    tmp_path: Path,
) -> None:
    root = _previous_release_repo(tmp_path / "repo")
    left = deployment_remaining(root)
    assert left
    assert _deployment_detected(root)
    assert any(f"`data/{FACILITY}`" in sentence for sentence in left)


def test_the_deployment_check_finds_nothing_in_the_current_exemplar(tmp_path: Path) -> None:
    root = _write(tmp_path / "repo", exemplar_source_files())
    assert deployment_remaining(root) == []
    assert _deployment_detected(root) == []


@pytest.mark.parametrize(
    ("files", "says"),
    [
        pytest.param({"rules/safety.md": "x\n"}, "`rules` is still", id="root-directory"),
        pytest.param({"rules/.hidden": "x\n"}, "`rules` is still", id="root-hidden-file"),
        pytest.param({"osprey.service": "x\n"}, "`osprey.service` is still", id="root-file"),
        pytest.param(
            {"data/bluesky_curve/ca.pem": "x\n"}, "`data/bluesky_curve` is", id="lane-curve"
        ),
        pytest.param(
            {"data/canopy/theme/a.css": "x\n"}, "`data/canopy/theme` is", id="canopy-folder"
        ),
        pytest.param(
            {"profile.yml": "name: x\n", f"{FACILITY}/{_QUERIES}/tree_queries.json": "[]\n"},
            f"`{FACILITY}/{_QUERIES}` is still",
            id="queries-under-facility",
        ),
        pytest.param({"data/notes.txt": "x\n"}, "`data/` still holds `data/notes.txt`", id="data"),
        pytest.param(
            {"data/canopy/extra/a": "x\n"}, "holds `data/canopy/extra/`", id="data-nested"
        ),
        pytest.param({"profile.yml": "name: x\ndata: data\n"}, "`profile.yml` line 2", id="key"),
        pytest.param({"tiers/a.yml": "data: ./data\n"}, "`tiers/a.yml` line 1", id="tier-key"),
    ],
)
def test_each_deployment_old_thing_is_named(tmp_path: Path, files: dict, says: str) -> None:
    root = _write(tmp_path / "repo", files)
    [sentence] = deployment_remaining(root)
    assert says in sentence
    assert _deployment_detected(root)


def test_a_data_directory_holding_only_finder_files_is_done(tmp_path: Path) -> None:
    root = _write(tmp_path / "repo", {"data/.DS_Store": "", "data/empty/.DS_Store": ""})
    assert deployment_remaining(root) == []
    assert _deployment_detected(root) == []


def test_a_nested_data_key_is_no_data_line(tmp_path: Path) -> None:
    root = _write(tmp_path / "repo", {"profile.yml": "config:\n  data: 1\n"})
    assert deployment_remaining(root) == []


# --- the ledger -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("ledger", "row"), [(FACILITY_ENTRIES, "facility"), (DEPLOYMENT_ENTRIES, "deployment")]
)
def test_the_shipped_checks_meet_their_examples(ledger: Path, row: str) -> None:
    entries, errors = load_ledger(ledger, row)
    assert errors == []
    guided = [entry for entry in entries if entry.kind == "guided"]
    assert guided
    assert all((entry.path / "check.py").is_file() for entry in guided)
    assert [_verify_examples(entry) for entry in guided] == [[] for _ in guided]


def _checker():
    path = Path(__file__).resolve().parents[2] / "scripts" / "check_ledger.py"
    spec = importlib.util.spec_from_file_location("_entry_checks_check_ledger", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_ledger_checker_refuses_a_guided_entry_without_a_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checker = _checker()
    facility = tmp_path / "facility"
    deployment = Path(shutil.copytree(DEPLOYMENT_ENTRIES, tmp_path / "deployment"))
    (deployment / DEPLOYMENT_ENTRY.name / "check.py").unlink()
    facility.mkdir()
    monkeypatch.setattr(checker, "FACILITY_ENTRIES", facility)
    monkeypatch.setattr(checker, "DEPLOYMENT_ENTRIES", deployment)
    errors = checker.check()
    assert len(errors) == 1, errors
    assert DEPLOYMENT_ENTRY.name in errors[0]
    assert "so it holds `check.py`; add it" in errors[0]
    assert checker.main(["check"]) == 1
