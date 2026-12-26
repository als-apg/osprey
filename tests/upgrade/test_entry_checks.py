"""The ``check.py`` of the by-hand regroup entries, against second opinions.

Each check is self-contained: it holds a frozen copy of the regroup's move
table. The facility check is compared with
:data:`tests._former_facility_layout.FORMER_SOURCES`, less the path a later entry
renames, and the deployment check with
:data:`tests._former_root_layout.FORMER_PATHS`. A check names every old path still
present, whatever the automatic step before it would do with it, so the trees
compared are the step's own examples, the previous release's repo and the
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
import yaml

from osprey import repo_layout
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import load_ledger, verify_examples
from tests._former_facility_layout import FORMER_DECK_PREFIX, FORMER_SOURCES
from tests._former_root_layout import DISSOLVED, FORMER_PATHS
from tests.fixtures.lifecycle_repo import exemplar_source_files
from tests.fixtures.previous_release import previous_release_repo
from tests.upgrade.entry_steps import git_repository, write_files

FACILITY_STEP = FACILITY_ENTRIES / "002-regroup-facility-tree"
FACILITY_ENTRY = FACILITY_ENTRIES / "003-regroup-facility-tree-by-hand"
DEPLOYMENT_STEP = DEPLOYMENT_ENTRIES / "002-regroup-deployment-root"
DEPLOYMENT_ENTRY = DEPLOYMENT_ENTRIES / "004-regroup-deployment-root-by-hand"
PIPELINE_ENTRY = DEPLOYMENT_ENTRIES / "030-regroup-pipeline-and-foreign-data"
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
pipeline_remaining = _remaining(PIPELINE_ENTRY)


def _guide_olds(entry: Path) -> list[str]:
    """Every old path the entry's table of moves names, as written, without a slash."""
    text = (entry / "guide.md").read_text(encoding="utf-8")
    table = text.partition("## Where each path goes")[2].partition("\n\n|")[2].partition("\n\n")[0]
    olds: list[str] = []
    for row in table.splitlines()[2:]:
        old_cell = row.split("|")[1]
        olds.extend(path.rstrip("/") for path in re.findall(r"`([^`]+)`", old_cell))
    return olds


# --- facility -----------------------------------------------------------------


#: The facility tree's format-2 old paths: every retired path but the ones a
#: later entry retires.
FACILITY_OLDS = [former.old for former in FORMER_SOURCES if former.old != "simulation/seeds.yaml"]


def _facility_detected(root: Path) -> set[str]:
    """The format-2 old paths *root* holds a file at, plus ``deck:`` for a deck value."""

    def occupied(path: Path) -> bool:
        if path.is_file():
            return True
        return any(
            file.is_file()
            and not any(part.startswith(".") for part in file.relative_to(path).parts)
            for file in path.rglob("*")
        )

    def old_deck(models: Path) -> bool:
        rows = yaml.safe_load(models.read_text(encoding="utf-8")) if models.is_file() else None
        return any(str(row.get("deck", "")).startswith(FORMER_DECK_PREFIX) for row in rows or [])

    found = {old for old in FACILITY_OLDS if occupied(root / old)}
    decks = any(old_deck(root / models) for models in ("models.yaml", "simulation/models.yaml"))
    return found | ({"deck:"} if decks else set())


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


def test_the_facility_guides_table_says_where_a_later_step_takes_a_file() -> None:
    """The table is shown beside the finished tree, so it names the file's last place too."""
    guide = (FACILITY_ENTRY / "guide.md").read_text(encoding="utf-8")
    [row] = [line for line in guide.splitlines() if line.startswith("| `seeds.yaml`")]
    for path in ("`simulation/seeds.yaml`", "`simulation/behaviours.yaml`"):
        assert path in row.split("|")[2]


@pytest.mark.parametrize("side", ["before", "after"])
def test_the_facility_check_agrees_with_the_detector_on_its_examples(side: str) -> None:
    root = FACILITY_STEP / "example" / "regroup" / side
    assert _facility_named(root) == _facility_detected(root)
    assert bool(facility_remaining(root)) == (side == "before")


def test_the_facility_check_agrees_with_the_detector_on_the_previous_release(
    tmp_path: Path,
) -> None:
    root = previous_release_repo(tmp_path / "repo") / "data" / FACILITY
    assert facility_remaining(root)
    assert _facility_named(root) == _facility_detected(root)


def test_the_facility_check_finds_nothing_in_the_current_exemplar(tmp_path: Path) -> None:
    root = write_files(tmp_path / "repo", exemplar_source_files()) / FACILITY
    assert root.is_dir()
    assert facility_remaining(root) == []
    assert _facility_detected(root) == set()


def test_the_later_seeds_rename_is_not_the_facility_checks(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    shutil.copytree(FACILITY_STEP / "example" / "regroup" / "after", root)
    write_files(root, {"simulation/seeds.yaml": "- name: QF\n"})
    assert facility_remaining(root) == []
    assert _facility_detected(root) == set()


@pytest.mark.parametrize("old", FACILITY_OLDS)
def test_each_facility_old_path_is_named(tmp_path: Path, old: str) -> None:
    target = old if old.endswith(".yaml") else f"{old}/x.yaml"
    root = write_files(tmp_path / "tree", {target: "- {}\n"})
    [sentence] = facility_remaining(root)
    assert sentence.startswith(f"`{old}` is still at its old path; move it to `")


def test_a_facility_directory_holding_only_hidden_files_is_no_old_path(tmp_path: Path) -> None:
    root = write_files(tmp_path / "tree", {"decks/.keep": "", "scenarios/.cache/x.yaml": "x\n"})
    assert facility_remaining(root) == []
    assert _facility_detected(root) == set()


@pytest.mark.parametrize("models", ["models.yaml", "simulation/models.yaml"])
def test_an_old_deck_value_is_named_with_its_line(tmp_path: Path, models: str) -> None:
    text = "- name: a\n  deck: simulation/decks/a.json\n- name: b\n  deck: decks/b.json\n"
    root = write_files(tmp_path / "tree", {models: text})
    left = facility_remaining(root)
    assert f"`{models}` line 4 names the deck `decks/b.json`" in left[-1]
    assert "`simulation/decks/b.json`" in left[-1]
    assert _facility_named(root) == _facility_detected(root)


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("- deck: decks/a.json\n: [", True),
        ("- {name: SR, deck: decks/a.json\n", True),
        ("deck: decks/a.json\n", True),
        ("- [{deck: decks/a.json}]\n", True),
        ("- {name: SR, deck: [decks/a.json]}\n", True),
        ("- deck: simulation/decks/a.json  # was decks/a.json\n: [", False),
        ("- {name: SR, note: {deck: decks/a.json}}\n", False),
    ],
)
def test_a_models_file_that_cannot_be_read_as_models_is_named_with_an_old_deck(
    tmp_path: Path, text: str, named: bool
) -> None:
    root = write_files(tmp_path / "tree", {"simulation/models.yaml": text})
    left = facility_remaining(root)
    assert [line.split("`")[1] for line in left] == ["simulation/models.yaml"] * named


# --- deployment ---------------------------------------------------------------


def _deployment_detected(root: Path) -> list[str]:
    """The old paths *root* still holds a file at, and the profiles holding a ``data:`` line."""

    def occupied(path: Path) -> bool:
        files = [path] if path.is_file() else path.rglob("*")
        return any(file.is_file() and file.name != ".DS_Store" for file in files)

    olds = [*(former.old for former in FORMER_PATHS), DISSOLVED]
    profiles = [root / "profile.yml", *sorted((root / "tiers").glob("*.yml"))]
    return [
        *(old for old in olds if occupied(root / old)),
        *(
            profile.relative_to(root).as_posix()
            for profile in profiles
            if profile.is_file() and re.search(r"(?m)^data:", profile.read_text(encoding="utf-8"))
        ),
    ]


def test_the_deployment_check_counts_its_guides_old_paths() -> None:
    olds = {old.removesuffix("/") for old in _guide_olds(DEPLOYMENT_ENTRY)}
    declared = {former.old for former in FORMER_PATHS}
    # The guide folds the `<lane>_curve` rows into one pattern and names the
    # three canopy folders under their parent.
    assert declared - olds == {
        old for old in declared if old.endswith("_curve") or old.startswith("data/canopy/")
    }


@pytest.mark.parametrize("side", ["before", "after"])
def test_the_deployment_check_agrees_with_the_detector_on_its_examples(
    tmp_path: Path, side: str
) -> None:
    root = Path(shutil.copytree(DEPLOYMENT_STEP / "example" / "regroup" / side, tmp_path / "repo"))
    expected = side == "before"
    assert bool(deployment_remaining(root)) == bool(_deployment_detected(root)) == expected


def test_the_deployment_check_agrees_with_the_detector_on_the_previous_release(
    tmp_path: Path,
) -> None:
    root = previous_release_repo(tmp_path / "repo")
    left = deployment_remaining(root)
    assert left
    assert _deployment_detected(root)
    assert any(f"`data/{FACILITY}`" in sentence for sentence in left)


def test_the_deployment_check_finds_nothing_in_the_current_exemplar(tmp_path: Path) -> None:
    root = write_files(tmp_path / "repo", exemplar_source_files())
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
        pytest.param({"data/notes.txt": "x\n"}, "`data/` still holds `data/notes.txt`", id="data"),
        pytest.param(
            {"data/canopy/extra/a": "x\n"}, "holds `data/canopy/extra/`", id="data-nested"
        ),
        pytest.param({"profile.yml": "name: x\ndata: data\n"}, "`profile.yml` line 2", id="key"),
        pytest.param({"tiers/a.yml": "data: ./data\n"}, "`tiers/a.yml` line 1", id="tier-key"),
    ],
)
def test_each_deployment_old_thing_is_named(tmp_path: Path, files: dict, says: str) -> None:
    root = write_files(tmp_path / "repo", files)
    [sentence] = deployment_remaining(root)
    assert says in sentence
    assert _deployment_detected(root)


def test_a_data_directory_holding_only_finder_files_is_done(tmp_path: Path) -> None:
    root = write_files(tmp_path / "repo", {"data/.DS_Store": "", "data/empty/.DS_Store": ""})
    assert deployment_remaining(root) == []
    assert _deployment_detected(root) == []


def test_a_nested_data_key_is_no_data_line(tmp_path: Path) -> None:
    root = write_files(tmp_path / "repo", {"profile.yml": "config:\n  data: 1\n"})
    assert deployment_remaining(root) == []


def test_an_old_path_that_is_another_repository_is_named_with_it(tmp_path: Path) -> None:
    root = write_files(tmp_path / "repo", {"scripts/run.sh": "x\n", "data/facility/sub/a": "x\n"})
    git_repository(root / "scripts")
    git_repository(root / "data" / "facility" / "sub")
    left = deployment_remaining(root)
    assert "`data/facility/sub` is another git repository; move it to `facility`" in left[1]
    assert "`scripts` is another git repository; move it to `ops/scripts`" in left[0]
    assert len(left) == 2


def test_a_relative_link_is_named_with_what_it_points_at(tmp_path: Path) -> None:
    root = write_files(tmp_path / "repo", {"shared/safety.md": "x\n"})
    (root / "rules").symlink_to("shared")
    [sentence] = deployment_remaining(root)
    assert "`rules` is still at its old path; move it to `agent/rules`" in sentence
    assert "point the link at what `shared` names" in sentence


def test_the_queries_are_named_only_beside_a_mounted_machine(tmp_path: Path) -> None:
    queries = "facility/benchmarks/cross_paradigm/queries"
    root = write_files(
        tmp_path / "repo", {"profile.yml": "name: x\n", f"{queries}/tree.json": "[]\n"}
    )
    assert deployment_remaining(root) == []
    write_files(root, {"profile.yml": "name: x\nmachine: vendor/machine/facility\n"})
    [sentence] = deployment_remaining(root)
    assert f"`{queries}` is still at its old path" in sentence


def test_a_data_line_is_seen_in_a_profile_no_reader_takes(tmp_path: Path) -> None:
    root = write_files(tmp_path / "repo", {"profile.yml": "name: [\ndata: data\n"})
    [sentence] = deployment_remaining(root)
    assert sentence.startswith("`profile.yml` line 2 holds `data: data`")


@pytest.mark.parametrize("value", ["../shared", "/srv/shared", "vendor/machine", "linked"])
def test_a_data_line_naming_another_repository_is_the_later_entrys(
    tmp_path: Path, value: str
) -> None:
    root = write_files(tmp_path / "repo", {"profile.yml": f"name: x\ndata: {value}\n"})
    git_repository(root / "vendor" / "machine")
    (tmp_path / "shared").mkdir()
    (root / "linked").symlink_to(tmp_path / "shared")
    assert deployment_remaining(root) == []
    [sentence] = pipeline_remaining(root)
    assert sentence.startswith(f"`profile.yml` line 2 holds `data: {value}`")


def test_every_other_data_line_is_the_by_hand_entrys(tmp_path: Path) -> None:
    root = write_files(
        tmp_path / "repo",
        {"profile.yml": "data: a\n", "tiers/x.yml": "data:\n", "profiles/y.yml": "data: .\n"},
    )
    assert len(deployment_remaining(root)) == 3
    assert pipeline_remaining(root) == []


def test_a_command_is_named_only_where_it_ran_from_the_root_and_its_file_moved(
    tmp_path: Path,
) -> None:
    root = write_files(
        tmp_path / "repo",
        {
            "profile.yml": (
                "lifecycle:\n"
                "  pre_build:\n"
                "    - run: python ./scripts/gen.py --out=data/none && sh scripts/kept.sh\n"
                "    - run: sh scripts/gen.py\n"
                "      cwd: vendor\n"
                "  post_build:\n"
                "    - run: sh scripts/gen.py\n"
            ),
            "ops/scripts/gen.py": "x\n",
        },
    )
    [sentence] = deployment_remaining(root)
    assert "line 3 runs a command naming `scripts/gen.py`" in sentence
    assert "change it to `ops/scripts/gen.py`" in sentence


@pytest.mark.parametrize(
    ("line", "says"),
    [
        ("sh $CI_PROJECT_DIR/scripts/run.sh", "names `scripts`; change it to `ops/scripts`"),
        ("ls ${CI_PROJECT_DIR}/services", "names `services`"),
        ("cp ./osprey.service x", "names `osprey.service`; change it to `ops/osprey.service`"),
        ("ls data/facility/identity.yaml", "names `data/facility`; change it to `facility`"),
        ("cp osprey.service x", "holds the bare name `osprey.service`"),
        ("cp osprey.service x; systemctl enable osprey.service", "holds the bare name"),
    ],
)
def test_a_pipeline_line_naming_an_old_path_is_named(tmp_path: Path, line: str, says: str) -> None:
    root = write_files(tmp_path / "repo", {".gitlab-ci.yml": f"job:\n  script:\n    - {line}\n"})
    [sentence] = pipeline_remaining(root)
    assert sentence.startswith("`.gitlab-ci.yml` line 3 ")
    assert says in sentence
    write_files(root, {".gitlab-ci.yml": f"job:\n  script:\n    - {line} # not {_new(sentence)}\n"})
    assert pipeline_remaining(root) == []


def _new(sentence: str) -> str:
    """The new path a pipeline sentence names."""
    found = re.search(r"change it to `([^`]+)`", sentence)
    assert found is not None
    return found[1]


@pytest.mark.parametrize(
    "line",
    [
        "systemctl --user enable osprey.service",
        "ls build/data/facility ops/scripts/run.sh $CI_PROJECT_DIR/ops/services",
        "cd scripts",
        "docker run example/osprey.service",
    ],
)
def test_a_pipeline_line_naming_no_old_path_is_not_named(tmp_path: Path, line: str) -> None:
    root = write_files(tmp_path / "repo", {".gitlab-ci.yml": f"job:\n  script:\n    - {line}\n"})
    assert pipeline_remaining(root) == []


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
    assert [verify_examples(entry) for entry in guided] == [[] for _ in guided]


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
