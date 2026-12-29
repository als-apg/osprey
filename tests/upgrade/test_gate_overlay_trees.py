"""How the gate, the check and the run judge a facility tree outside the deployment.

``profiles/lab.yml`` names a tree ``profile.yml`` does not. Outside the
deployment's repository such a tree stops only the host that builds the
overlay, as ``.env.variant`` selects; any other host is told once per command
what to run there. Each repository here is a few files, judged by the shipped
ledgers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.main import cli
from osprey.cli.repo_resolver import RepoNotFoundError
from osprey.cli.upgrade_cmd import check_document
from osprey.upgrade.engine import run_upgrade
from osprey.upgrade.gate import UpgradeRefused, refuse_pending_upgrade
from osprey.upgrade.locate import RowLocation, locate_rows
from osprey.upgrade.stamp import RowState, current_deployment_format
from osprey_facility.format_stamp import FORMAT_STAMP_NAME, current_facility_format
from tests.fixtures.machine_repository import git_init
from tests.upgrade.entry_steps import snapshot
from tests.upgrade.stamp_files import write_deployment_stamp_text, write_facility_stamp_text

#: The facility entry a tree with ``classes.yaml`` at its old path leaves with work.
REGROUP = "002-regroup-facility-tree (automatic)"

NOTE = "this host does not build profiles/lab.yml, so it stops nothing here"


def _tree(root: Path, *, current: bool = False) -> Path:
    """A facility tree, unstamped with work for its first entry unless ``current``."""
    root.mkdir(parents=True)
    (root / "identity.yaml").write_text("code: M\n", encoding="utf-8")
    if current:
        write_facility_stamp_text(root, f"facility: {current_facility_format()}\n")
    else:
        (root / "classes.yaml").write_text("classes: {}\n", encoding="utf-8")
    return root


@pytest.fixture
def deployment(tmp_path: Path) -> Path:
    """A deployment in its own git repository, current in both rows."""
    root = tmp_path / "deploy"
    _tree(root / "facility", current=True)
    (root / "profile.yml").write_text("name: demo\n", encoding="utf-8")
    write_deployment_stamp_text(root, f"deployment: {current_deployment_format()}\n")
    git_init(root)
    return root.resolve()


@pytest.fixture
def machine(tmp_path: Path) -> Path:
    """An older machine repository beside the deployment."""
    root = _tree(tmp_path / "machine")
    git_init(root)
    return root.resolve()


def _overlay(deployment: Path, text: str = "machine: ../machine\n", name: str = "lab") -> None:
    (deployment / "profiles").mkdir(exist_ok=True)
    (deployment / "profiles" / f"{name}.yml").write_text(text, encoding="utf-8")


def _select(deployment: Path, name: str = "lab") -> None:
    (deployment / ".env.variant").write_text(f"OSPREY_PROFILE_VARIANT={name}\n", encoding="utf-8")


def _overlay_row(deployment: Path) -> RowLocation:
    [row] = [row for row in locate_rows(deployment).rows if row.overlay]
    return row


def _said(text: str) -> str:
    return " ".join(text.split())


def _warned(deployment: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """What the gate prints when it lets the deployment pass, on one line."""
    capsys.readouterr()
    refuse_pending_upgrade(deployment)
    return _said(capsys.readouterr().err)


def _refusal(deployment: Path) -> str:
    with pytest.raises(UpgradeRefused) as refused:
        refuse_pending_upgrade(deployment)
    return refused.value.message


def _surfaces(deployment: Path) -> list[tuple[int, str]]:
    """The exit code and output of ``osprey upgrade --check`` and of the run."""
    results = [
        CliRunner().invoke(cli, ["upgrade", *args, "--repo", str(deployment)])
        for args in (["--check"], [])
    ]
    return [(result.exit_code, _said(result.output)) for result in results]


def _follow(command_from: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the one ``cd <root> && osprey upgrade`` that ``command_from`` prints."""
    [root] = re.findall(r"run `cd (\S+) && osprey upgrade`", command_from)
    with monkeypatch.context() as there:
        there.chdir(root)
        CliRunner().invoke(cli, ["upgrade"])


# --- which rows stop the command ---------------------------------------------------------


def test_a_tree_of_an_unselected_overlay_warns_once_and_stops_nothing(
    deployment: Path, machine: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _overlay(deployment)
    before = snapshot(machine)
    command = f"→ run `cd {machine} && osprey upgrade`"
    assert _overlay_row(deployment).advisory
    warned = _warned(deployment, capsys)
    assert warned.count("⚠") == 1
    assert f"facility of profiles/lab.yml at {machine} (outside this repository)" in warned
    assert NOTE in warned and REGROUP in warned and command in warned
    for code, said in _surfaces(deployment):
        assert code == 0, said
        assert NOTE in said and command in said
    assert snapshot(machine) == before


def test_the_selected_overlays_tree_stops_every_command(deployment: Path, machine: Path) -> None:
    _overlay(deployment)
    _select(deployment)
    assert not _overlay_row(deployment).advisory
    refused = _refusal(deployment)
    assert f"facility of profiles/lab.yml at {machine} (outside this repository)" in refused
    assert f"→ run `cd {machine} && osprey upgrade`" in refused
    for code, said in _surfaces(deployment):
        assert code == 1, said
        assert NOTE not in said


@pytest.mark.usefixtures("machine")
def test_the_variant_key_in_the_shell_selects_nothing(
    deployment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _overlay(deployment)
    monkeypatch.setenv("OSPREY_PROFILE_VARIANT", "lab")
    assert _overlay_row(deployment).advisory
    refuse_pending_upgrade(deployment)


@pytest.mark.usefixtures("machine")
def test_a_variant_file_that_is_not_utf8_is_refused_by_name(deployment: Path) -> None:
    (deployment / ".env.variant").write_text("OSPREY_PROFILE_VARIANT=lab\n", encoding="utf-16")
    refuse_pending_upgrade(deployment)  # no overlay names a tree outside: nothing asks for it
    _overlay(deployment)
    with pytest.raises(RepoNotFoundError) as refused:
        refuse_pending_upgrade(deployment)
    assert f"{deployment / '.env.variant'} is not UTF-8" in refused.value.message
    assert "Save it as UTF-8" in refused.value.message


@pytest.mark.usefixtures("machine")
def test_a_tree_two_overlays_name_is_strict_when_either_is_selected(
    deployment: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _overlay(deployment)
    _overlay(deployment, "machine: ../deploy/../machine\n", name="stand")
    assert _warned(deployment, capsys).count("⚠") == 1
    assert _overlay_row(deployment).overlay == "profiles/lab.yml"
    for name in ("lab", "stand"):
        _select(deployment, name)
        row = _overlay_row(deployment)
        assert (row.overlay, row.advisory) == (f"profiles/{name}.yml", False)
        assert f"facility of profiles/{name}.yml at" in _refusal(deployment)


def test_a_tree_in_the_same_clone_outside_the_deployment_is_advisory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git_init(tmp_path)
    deployment = tmp_path.resolve() / "deploy"
    _tree(deployment / "facility", current=True)
    (deployment / "profile.yml").write_text("name: demo\n", encoding="utf-8")
    write_deployment_stamp_text(deployment, f"deployment: {current_deployment_format()}\n")
    machine = _tree(tmp_path / "machine").resolve()
    _overlay(deployment)
    assert f"run `cd {machine} && osprey upgrade`" in _warned(deployment, capsys)
    _select(deployment)
    assert f"run `cd {machine} && osprey upgrade`" in _refusal(deployment)


def test_an_overlays_tree_inside_the_repository_stays_strict(deployment: Path) -> None:
    _tree(deployment / "machines" / "lab")
    _overlay(deployment, "machine: machines/lab\n")
    row = _overlay_row(deployment)
    assert not row.foreign and not row.advisory
    assert f"run `cd {deployment} && osprey upgrade`" in _refusal(deployment)
    assert not check_document(deployment)["ok"]


def test_the_tree_the_profile_names_stays_strict_outside_the_repository(
    deployment: Path, machine: Path
) -> None:
    (deployment / "profile.yml").write_text("machine: ../machine\n", encoding="utf-8")
    _overlay(deployment)
    assert f"run `cd {machine} && osprey upgrade`" in _refusal(deployment)
    assert not run_upgrade(deployment).ok


def test_a_current_tree_says_nothing(
    deployment: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _tree(tmp_path / "machine", current=True)
    _overlay(deployment)
    assert _overlay_row(deployment).advisory
    assert _warned(deployment, capsys) == ""
    for code, said in _surfaces(deployment):
        assert code == 0 and NOTE not in said


# --- whatever stops the row --------------------------------------------------------------


@pytest.mark.parametrize(
    ("stamp", "state", "message", "remedy"),
    [
        ("facility: 999\n", RowState.NEWER, "says format 999", "install a newer osprey-facility"),
        ("facility: [\n", RowState.UNREADABLE, "cannot be read", FORMAT_STAMP_NAME),
        (
            f"facility: {current_facility_format()}\nfuture: 1\n",
            RowState.UNKNOWN_ROW,
            "holds a `future` row",
            "install a newer osprey-facility",
        ),
    ],
)
def test_a_stamp_that_stops_the_row_warns_with_the_command(
    deployment: Path,
    machine: Path,
    capsys: pytest.CaptureFixture[str],
    stamp: str,
    state: RowState,
    message: str,
    remedy: str,
) -> None:
    write_facility_stamp_text(machine, stamp)
    _overlay(deployment)
    row = _overlay_row(deployment)
    assert row.stop is not None and row.stop.state is state
    command = f"run `cd {machine} && osprey upgrade`"
    for said in (_warned(deployment, capsys), *(said for _code, said in _surfaces(deployment))):
        assert message in said and remedy in said and command in said and NOTE in said
    assert run_upgrade(deployment).ok and check_document(deployment)["ok"]
    _select(deployment)
    assert row.stop.message in _refusal(deployment)
    assert not run_upgrade(deployment).ok and not check_document(deployment)["ok"]


def test_an_advisory_row_is_reported_when_the_deployment_row_stops(
    deployment: Path, machine: Path
) -> None:
    """Its tree waits for nothing in this repository."""
    write_deployment_stamp_text(deployment, "deployment: 999\n")
    _overlay(deployment)
    report = run_upgrade(deployment)
    assert not report.ok
    assert [(row.row, row.sentence) for row in report.rows if row.advisory] == [
        ("facility of profiles/lab.yml", f"run `cd {machine} && osprey upgrade`")
    ]


# --- a tree its own upgrade moves --------------------------------------------------------


def _older(root: Path) -> Path:
    """An older deployment at ``root``, its facility tree still at ``data/facility``."""
    _tree(root / "data" / "facility")
    (root / "profile.yml").write_text("name: older\n", encoding="utf-8")
    git_init(root)
    return root.resolve()


@pytest.fixture
def older(tmp_path: Path) -> Path:
    """An older deployment beside this one."""
    return _older(tmp_path / "older")


EDIT = "set `machine:` on line 2 of profiles/lab.yml to"


@pytest.mark.parametrize("mount", ["../older", "machines/older"])
@pytest.mark.parametrize("selected", [False, True])
def test_the_printed_steps_lead_to_a_repository_that_passes(
    deployment: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    selected: bool,
    mount: str,
) -> None:
    """The command there, then the edit here; each judgement names the step that is next."""
    older = _older(deployment / mount)
    edit = f"{EDIT} `{mount}/facility`"
    _overlay(deployment, f"# The lab host.\nmachine: {mount}/data/facility\n")
    if selected:
        _select(deployment)

    def judged() -> str:
        return _said(_refusal(deployment)) if selected else _warned(deployment, capsys)

    first = judged()
    assert f"run `cd {older}/data/facility && osprey upgrade`; that moves the tree" in first
    assert edit in first
    _follow(first, monkeypatch)
    assert (older / "facility" / "identity.yaml").is_file()
    assert not (older / "data" / "facility").exists()

    row = _overlay_row(deployment)
    assert row.root == older / "facility" and row.advisory is not selected
    moved = judged()
    assert f"names {older}/data/facility, which holds no facility tree" in moved
    assert f"it lies at {older}/facility now" in moved and edit in moved
    for code, said in _surfaces(deployment):
        assert code == int(selected), said
        assert edit in said

    _overlay(deployment, f"# The lab host.\nmachine: {mount}/facility\n")
    for code, said in _surfaces(deployment):
        assert code == 0, said
    assert _warned(deployment, capsys) == ""


def test_a_moved_tree_still_older_names_the_edit_and_then_the_command(
    deployment: Path, older: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _overlay(deployment, "\nmachine: ../older/data/facility\n")
    (older / "data" / "facility").rename(older / "facility")
    assert f"→ {EDIT} `../older/facility`; run `cd {older}/facility && osprey upgrade`" in _warned(
        deployment, capsys
    )


def test_the_edit_names_the_base_and_every_unselected_overlay(
    deployment: Path, older: Path
) -> None:
    """A selected overlay is told of its own line alone."""
    (deployment / "base.yml").write_text("machine: ../older/data/facility/\n", encoding="utf-8")
    _overlay(deployment, "extends: base.yml\n")
    _overlay(deployment, f"machine: {older}/data/facility\n", name="stand")
    (older / "data" / "facility").rename(older / "facility")
    lab = "on line 1 of base.yml to `../older/facility`"
    stand = f"on line 1 of profiles/stand.yml to `{older}/facility`"
    row = _overlay_row(deployment)
    assert row.stop is not None and row.stop.remedy == f"set `machine:` {lab} and {stand}"
    _select(deployment, "stand")
    row = _overlay_row(deployment)
    assert row.stop is not None and row.stop.remedy == f"set `machine:` {stand}"


def test_an_overlay_not_edited_yet_keeps_its_row_beside_an_edited_one(
    deployment: Path, older: Path
) -> None:
    (older / "data" / "facility").rename(older / "facility")
    _overlay(deployment, "machine: ../older/facility\n")
    _overlay(deployment, "machine: ../older/data/facility\n", name="stand")
    _select(deployment)
    rows = [row for row in locate_rows(deployment).rows if row.overlay]
    assert [(row.overlay, row.advisory, row.stop is None) for row in rows] == [
        ("profiles/lab.yml", False, True),
        ("profiles/stand.yml", True, False),
    ]


def test_a_path_that_never_held_a_tree_has_no_row(deployment: Path, tmp_path: Path) -> None:
    _tree(tmp_path / "older" / "facility")
    _overlay(deployment, "machine: ../older/machine\n")
    assert [row for row in locate_rows(deployment).rows if row.overlay] == []
