"""Repository discovery and row location on the layouts a deployment meets.

The layouts are a deployment's own repository, a machine repository mounted as
a submodule or kept in a monorepo, a profile-less machine root, and trees with
no git at all. Each discovery that refuses is checked to leave the tree as it
was.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from osprey.cli.repo_resolver import HELD_SOURCE_ZONE_DIRNAME, RepoNotFoundError
from osprey.upgrade import locate
from osprey.upgrade.locate import RowLocations, RowStop, locate_rows
from osprey.upgrade.stamp import DEPLOYMENT_STAMP, RowState
from osprey_facility.format_stamp import FORMAT_STAMP_NAME
from tests.fixtures.machine_repository import git_init, make_machine_repository
from tests.upgrade.stamp_files import write_deployment_stamp_text, write_facility_stamp_text

# --- helpers -----------------------------------------------------------------------------


def _deployment(root: Path, machine: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    profile = "name: demo\n" + (f"machine: {machine}\n" if machine else "")
    (root / "profile.yml").write_text(profile, encoding="utf-8")
    return root


def _machine(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "identity.yaml").write_text("code: M\n", encoding="utf-8")
    return root


def _snapshot(root: Path) -> dict[str, bytes | None]:
    found: dict[str, bytes | None] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        found[here.relative_to(root).as_posix() + "/"] = None
        for name in filenames:
            found[(here / name).relative_to(root).as_posix()] = (here / name).read_bytes()
    return found


def _facility(locations: RowLocations):
    row = locations.row("facility")
    assert row is not None
    return row


def _refused(start: Path, guarded: Path) -> str:
    before = _snapshot(guarded)
    with pytest.raises(RepoNotFoundError) as refused:
        locate_rows(start)
    assert _snapshot(guarded) == before
    return str(refused.value.message)


# --- deployments -------------------------------------------------------------------------


def test_a_machine_repository_submodule_is_its_own_deployment_from_inside(
    tmp_path: Path,
) -> None:
    outer = _deployment(tmp_path / "outer", "machines/als/facility")
    git_init(outer)
    machine_repo = make_machine_repository(outer / "machines" / "als")
    machine_root = (machine_repo / "facility").resolve()

    from_outer = _facility(locate_rows(outer))
    assert from_outer.root == machine_root
    assert from_outer.foreign is True
    assert from_outer.command == f"cd {machine_root} && osprey upgrade"
    assert from_outer.sentence is None

    inside = locate_rows(machine_repo / "facility" / "simulation")
    assert inside.repository == machine_repo.resolve()
    assert inside.deployment is True
    assert [row.row for row in inside.rows] == ["deployment", "facility"]
    assert _facility(inside).root.resolve() == machine_root
    assert _facility(inside).foreign is False


def test_a_deployment_below_the_top_of_another_git_repository_is_found(tmp_path: Path) -> None:
    top = tmp_path / "monorepo"
    git_init(top)
    deployment = _deployment(top / "deployments" / "demo")
    (deployment / "notes").mkdir()
    located = locate_rows(deployment / "notes")
    assert located.repository == deployment.resolve()
    assert located.deployment is True


def test_an_unrelated_submodule_of_a_deployment_is_refused_naming_the_deployment(
    tmp_path: Path,
) -> None:
    outer = _deployment(tmp_path / "outer")
    git_init(outer)
    sub = outer / "vendor" / "tools"
    git_init(sub)
    (sub / "README.md").write_text("tools\n")
    message = _refused(sub, outer)
    assert f"{sub.resolve()} is not an OSPREY deployment or machine repository" in message
    assert f"cd {outer.resolve()} && osprey upgrade" in message


def test_a_git_top_holding_only_a_readme_is_not_a_machine_repository(tmp_path: Path) -> None:
    top = tmp_path / "docs"
    git_init(top)
    (top / "README.md").write_text("# a machine\n")
    message = _refused(top, top)
    assert "is not an OSPREY deployment or machine repository" in message
    assert "cd " not in message


# --- machine roots -----------------------------------------------------------------------


@pytest.mark.parametrize("under", ["", "facility"], ids=["at-the-top", "under-facility"])
def test_a_profile_less_machine_repository_has_only_a_facility_row(
    tmp_path: Path, under: str
) -> None:
    top = tmp_path / "machine"
    git_init(top)
    root = _machine(top / under if under else top)
    located = locate_rows(top)
    assert located.deployment is False
    assert located.repository == root.resolve()
    assert [row.row for row in located.rows] == ["facility"]
    row = _facility(located)
    assert row.root == root.resolve()
    assert row.foreign is False
    assert row.shown == ".osprey-format"


def test_a_profile_less_root_is_the_same_from_its_parent_and_from_deep_inside(
    tmp_path: Path,
) -> None:
    top = tmp_path / "machine"
    root = _machine(top / "facility")
    (root / "records").mkdir()
    assert _facility(locate_rows(top)).root == _facility(locate_rows(root / "records")).root
    assert _facility(locate_rows(top)).root == root.resolve()


@pytest.mark.parametrize("submodule", [True, False], ids=["submodule", "monorepo"])
def test_a_machine_root_deep_in_a_repository_is_foreign_and_upgradable_there(
    tmp_path: Path, submodule: bool
) -> None:
    if submodule:
        deployment = _deployment(tmp_path / "deploy", "vendor/machines/als")
        git_init(deployment)
        git_init(deployment / "vendor")
        root = _machine(deployment / "vendor" / "machines" / "als").resolve()
    else:
        git_init(tmp_path / "mono")
        deployment = _deployment(tmp_path / "mono" / "deploy", "../machines/als")
        root = _machine(tmp_path / "mono" / "machines" / "als").resolve()

    row = _facility(locate_rows(deployment))
    assert row.root == root
    assert row.foreign is True
    assert row.command == f"cd {root} && osprey upgrade"
    assert Path(row.command.split()[1]).is_absolute()

    there = locate_rows(root)
    assert there.deployment is False
    assert _facility(there).root == root
    assert _facility(there).foreign is False


def test_a_git_clone_inside_a_no_git_deployment_is_foreign(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path / "deploy", "clone/facility")
    git_init(deployment / "clone")
    root = _machine(deployment / "clone" / "facility").resolve()
    row = _facility(locate_rows(deployment))
    assert row.foreign is True
    assert row.command == f"cd {root} && osprey upgrade"


def test_a_no_git_sibling_machine_tree_is_foreign_and_upgradable_in_place(
    tmp_path: Path,
) -> None:
    deployment = _deployment(tmp_path / "deploy", "../machine/facility")
    root = _machine(tmp_path / "machine" / "facility").resolve()
    row = _facility(locate_rows(deployment))
    assert row.foreign is True
    assert row.command == f"cd {root} && osprey upgrade"
    there = locate_rows(tmp_path / "machine")
    assert _facility(there).root == root
    assert _facility(there).foreign is False


def test_a_no_git_ancestor_holding_a_facility_identity_does_not_match_elsewhere(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    _machine(workspace / "facility")
    (workspace / "other" / "dir").mkdir(parents=True)
    message = _refused(workspace / "other" / "dir", workspace)
    assert "No OSPREY deployment repo found" in message


def test_a_mount_that_does_not_exist_is_tree_missing_never_foreign(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path / "deploy", "../nowhere")
    row = _facility(locate_rows(deployment))
    assert row.state is RowState.TREE_MISSING
    assert row.foreign is False
    assert row.command is None
    assert row.stop is not None and row.stop.state is RowState.TREE_MISSING
    assert row.stop.message == (
        "`machine:` names ../nowhere, which holds no identity.yaml, "
        "so there is no facility tree to read"
    )
    assert row.stop.remedy


def _overlay(deployment: Path, name: str, machine: str) -> None:
    (deployment / "profiles").mkdir(exist_ok=True)
    (deployment / "profiles" / f"{name}.yml").write_text(f"machine: {machine}\n", encoding="utf-8")


def test_a_machine_only_an_overlay_names_has_its_own_row(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    _machine(deployment / "machine")
    _overlay(deployment, "lab", "machine")
    _overlay(deployment, "second", "./machine")
    locations = locate_rows(deployment)
    assert [(row.label, row.shown, row.foreign) for row in locations.rows] == [
        ("deployment", DEPLOYMENT_STAMP, False),
        ("facility", f"facility/{FORMAT_STAMP_NAME}", False),
        ("facility of profiles/lab.yml", f"machine/{FORMAT_STAMP_NAME}", False),
    ]
    assert _facility(locations).overlay is None


def test_an_overlays_machine_in_another_repository_is_foreign(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    machine = _machine(deployment / "machine")
    git_init(machine)
    _overlay(deployment, "lab", "machine")
    [row] = [row for row in locate_rows(deployment).rows if row.overlay]
    assert row.foreign and row.command == f"cd {machine.resolve()} && osprey upgrade"


@pytest.mark.parametrize("machine", ["../only-on-the-lab-host", "facility"])
def test_an_overlay_naming_no_other_tree_here_adds_no_row(tmp_path: Path, machine: str) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    _overlay(deployment, "lab", machine)
    assert [row.row for row in locate_rows(deployment).rows] == ["deployment", "facility"]


def test_a_machine_stated_in_a_base_has_its_row(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    _machine(deployment / "site")
    _machine(deployment / "lab")
    (deployment / "site.yml").write_text("machine: site\n", encoding="utf-8")
    (deployment / "lab.yml").write_text("machine: lab\n", encoding="utf-8")
    (deployment / "profile.yml").write_text("extends: site.yml\n", encoding="utf-8")
    _overlay(deployment, "lab", "lab")
    (deployment / "profiles" / "lab.yml").write_text("extends: lab.yml\n", encoding="utf-8")
    assert [(row.label, row.shown) for row in locate_rows(deployment).rows[1:]] == [
        ("facility", f"site/{FORMAT_STAMP_NAME}"),
        ("facility of profiles/lab.yml", f"lab/{FORMAT_STAMP_NAME}"),
    ]


@pytest.mark.parametrize("machine", ["lab", ""])
def test_an_overlay_tree_this_user_cannot_look_into_adds_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: str
) -> None:
    """``Path.is_file`` raises on such a tree before Python 3.14."""
    deployment = _stamped_deployment(tmp_path / "deploy")
    _machine(deployment / "machine")
    (deployment / "profile.yml").write_text("machine: machine\n", encoding="utf-8")
    (deployment / "lab").mkdir()
    (deployment / "facility" / "closed.yaml").write_text("a: 1\n", encoding="utf-8")
    _overlay(deployment, "lab", machine)
    real = Path.is_file

    def is_file(path: Path, **kwargs: bool) -> bool:
        if path.name == "closed.yaml" or path.parent.name == "lab":
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, **kwargs)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert [row.label for row in locate_rows(deployment).rows] == ["deployment", "facility"]


def test_an_overlay_tree_git_cannot_answer_for_stops_only_itself(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    git_init(deployment)
    machine = _machine(deployment / "machines" / "lab")
    (machine / ".git").write_text("gitdir: ../../.git/modules/lab\n", encoding="utf-8")
    _overlay(deployment, "lab", "machines/lab")
    _deployment_row, facility, row = locate_rows(deployment).rows
    assert not facility.foreign
    assert row.foreign and row.command is None and row.stop is None
    assert row.sentence is not None
    assert row.sentence.startswith(f"profiles/lab.yml names {machine.resolve()}, and git cannot")
    assert "not a git repository" in row.sentence
    (deployment / "profile.yml").write_text("machine: machines/lab\n", encoding="utf-8")
    assert "holds a .git entry" in _refused(deployment, deployment)


# --- stops -------------------------------------------------------------------------------


def _stamped_deployment(root: Path) -> Path:
    deployment = _deployment(root)
    _machine(deployment / "facility")
    return deployment


def test_a_readable_current_row_carries_no_stop(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    locations = locate_rows(deployment)
    assert [row.stop for row in locations.rows] == [None, None]


def test_an_unreadable_stamp_stops_with_its_file_and_reason(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    write_deployment_stamp_text(deployment, "deployment: [1\n")
    stop = locate_rows(deployment).row("deployment").stop
    assert stop is not None and stop.state is RowState.UNREADABLE
    assert stop.message == f"the stamp at {DEPLOYMENT_STAMP} cannot be read"
    assert str(deployment.resolve() / DEPLOYMENT_STAMP) in stop.remedy


def test_a_newer_stamp_stops_naming_the_package(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    write_facility_stamp_text(deployment / "facility", "facility: 99\n")
    row = _facility(locate_rows(deployment))
    assert row.stop == RowStop(
        RowState.NEWER,
        f"the stamp at facility/{FORMAT_STAMP_NAME} says format 99, newer than format "
        f"{row.current}, which this release reads",
        "install a newer osprey-facility",
    )


def test_unknown_keys_stop_their_row_once_naming_every_key(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    write_deployment_stamp_text(deployment, "deployment: 1\nfuture: 1\n")
    one = locate_rows(deployment).row("deployment").stop
    assert one == RowStop(
        RowState.UNKNOWN_ROW,
        f"the stamp at {DEPLOYMENT_STAMP} holds a `future` row this release does not know",
        "install a newer osprey-framework",
    )
    write_deployment_stamp_text(deployment, "deployment: 1\nfuture: 1\nlater: 2\n")
    two = locate_rows(deployment).row("deployment").stop
    assert two is not None and two.state is RowState.UNKNOWN_ROW
    assert two.message == (
        f"the stamp at {DEPLOYMENT_STAMP} holds `future`, `later` rows this release does not know"
    )
    assert _facility(locate_rows(deployment)).stop is None


def test_an_unloadable_ledger_stops_before_the_stamp_is_judged(tmp_path: Path) -> None:
    deployment = _stamped_deployment(tmp_path / "deploy")
    write_deployment_stamp_text(deployment, "deployment: [1\n")
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "stray.txt").write_text("not an entry\n")
    stop = locate_rows(deployment, ledgers={"deployment": ledger}).row("deployment").stop
    assert stop is not None and stop.state is RowState.UNREADABLE
    assert stop.message == "the osprey-framework installed ships ledger entries that do not load"
    assert stop.remedy.startswith("reinstall osprey-framework: ")


def test_the_one_line_sentence_joins_message_and_remedy() -> None:
    stop = RowStop(RowState.NEWER, "the stamp is ahead", "install a newer osprey-facility")
    assert stop.sentence == "the stamp is ahead; install a newer osprey-facility"


# --- the round trip ----------------------------------------------------------------------


def test_a_profile_less_tree_inside_another_deployment_gets_the_sentence(tmp_path: Path) -> None:
    other = _deployment(tmp_path / "other")
    root = _machine(other / "vendor" / "m").resolve()
    deployment = _deployment(tmp_path / "deploy", "../other/vendor/m")
    row = _facility(locate_rows(deployment))
    assert row.foreign is True
    assert row.command is None
    assert row.sentence == (
        f"{root} cannot be upgraded from its own directory: discovery there reaches "
        f"{other.resolve()}; give it an `identity.yaml` or its own `profile.yml`"
    )


def test_a_single_tree_facility_kept_as_its_own_git_repository_gets_the_sentence(
    tmp_path: Path,
) -> None:
    deployment = _deployment(tmp_path / "deploy")
    git_init(deployment)
    git_init(deployment / "facility")
    (deployment / "facility" / "lattice.yaml").write_text("cells: 12\n")
    row = _facility(locate_rows(deployment))
    root = (deployment / "facility").resolve()
    assert row.root.resolve() == root
    assert row.foreign is True
    assert row.command is None
    assert row.sentence is not None
    assert row.sentence.startswith(f"{root} cannot be upgraded from its own directory")


# --- refusals at the boundary ------------------------------------------------------------


def test_a_git_entry_git_cannot_answer_for_is_refused_never_read_as_no_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deployment = _deployment(tmp_path / "deploy")
    sub = deployment / "machines" / "als"
    git_init(sub)
    _machine(sub)
    real = locate.repository_root
    monkeypatch.setattr(
        locate,
        "repository_root",
        lambda directory: (
            None if directory.resolve().is_relative_to(sub.resolve()) else real(directory)
        ),
    )
    message = _refused(sub, deployment)
    assert f"{sub.resolve()} holds a .git entry" in message


def test_a_held_aside_zone_inside_git_keeps_the_held_aside_message(tmp_path: Path) -> None:
    top = tmp_path / "deploy"
    git_init(top)
    (top / HELD_SOURCE_ZONE_DIRNAME).mkdir()
    message = _refused(top, top)
    assert "held aside" in message


def test_a_half_moved_zone_with_its_identity_in_place_is_held_aside(tmp_path: Path) -> None:
    top = tmp_path / "deploy"
    git_init(top)
    (top / HELD_SOURCE_ZONE_DIRNAME).mkdir()
    _machine(top / "facility")
    with pytest.raises(RepoNotFoundError) as refused:
        locate_rows(top / "facility")
    assert refused.value.held_aside == top.resolve()


def test_a_held_aside_zone_the_resolver_does_not_name_still_carries_held_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import osprey.cli.repo_resolver as repo_resolver

    top = tmp_path / "deploy"
    git_init(top)
    (top / HELD_SOURCE_ZONE_DIRNAME).mkdir()
    monkeypatch.setattr(repo_resolver, "find_repo_root", lambda directory: directory)
    with pytest.raises(RepoNotFoundError) as refused:
        locate_rows(top)
    assert "held aside" in str(refused.value)
    assert refused.value.held_aside == top.resolve()


def test_repo_root_skips_discovery(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path / "deploy")
    _machine(deployment / "facility")
    located = locate_rows(tmp_path, repo_root=deployment)
    assert located.repository == deployment.resolve()
    assert [row.row for row in located.rows] == ["deployment", "facility"]


def test_ledgers_set_each_rows_current(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path / "deploy")
    _machine(deployment / "facility")
    for row, number in (("deployment", 4), ("facility", 6)):
        folder = tmp_path / "ledgers" / row / f"{number:03d}-x"
        folder.mkdir(parents=True)
    located = locate_rows(
        deployment,
        ledgers={
            "deployment": tmp_path / "ledgers" / "deployment",
            "facility": tmp_path / "ledgers" / "facility",
        },
    )
    assert [row.current for row in located.rows] == [4, 6]
