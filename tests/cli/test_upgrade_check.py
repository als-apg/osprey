"""``osprey upgrade --check`` on fixture repositories, entry ledgers and stamps.

Every ``--check`` run goes through :func:`_check`, which asserts the
repository is byte-for-byte unchanged afterwards. The two shipped entry
directories are pointed at fixture ledgers built here, so every state is
reachable whatever the installed packages ship.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from osprey.cli.main import cli
from osprey.upgrade.stamp import write_deployment_stamp
from osprey_facility.format_stamp import FORMAT_STAMP_NAME, write_facility_stamp
from osprey_facility.reading import FACILITY_HEADER
from tests.upgrade.stamp_files import (
    write_deployment_stamp_text,
    write_facility_stamp_text,
    write_stamp_text,
)

ROW_KEYS = {"row", "state", "stamp", "current", "path", "present", "message", "remedy", "entries"}
ENTRY_KEYS = {"format", "kind", "slug", "note"}


# --- fixtures ------------------------------------------------------------------------


def _write_entry(directory: Path, row: str, number: int, kind: str, slug: str) -> None:
    """One valid entry folder of ``row`` at ``number``."""
    folder = directory / f"{number:03d}-{slug}"
    folder.mkdir(parents=True)
    lines = [f"row: {row}", f"format: {number}", f"kind: {kind}", 'refuse_from: "2026.12"']
    if kind != "notice":
        lines.append('files: ["profile.yml"]')
    if kind != "guided":
        lines.append(f"title: Title of {slug}")
    lines.append(f"note: Note of {slug}.")
    (folder / "entry.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if kind == "automatic":
        (folder / "step.py").write_text("def plan(_root):\n    return {}\n", encoding="utf-8")
    if kind == "guided":
        (folder / "guide.md").write_text("# Do it by hand\n", encoding="utf-8")
        (folder / "check.py").write_text("def remaining(_root):\n    return []\n", encoding="utf-8")
    if kind != "notice":
        for side in ("before", "after"):
            (folder / "example" / side).mkdir(parents=True)
            (folder / "example" / side / "profile.yml").write_text(f"{side}: 1\n")


@pytest.fixture(autouse=True)
def ledgers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Both rows' shipped entry directories, pointed at fixtures reaching format 3."""
    import osprey.upgrade.stamp as deployment_stamp
    import osprey_facility.format_stamp as facility_stamp

    deployment = tmp_path / "ledgers" / "deployment"
    facility = tmp_path / "ledgers" / "facility"
    _write_entry(deployment, "deployment", 2, "guided", "regroup-root")
    _write_entry(deployment, "deployment", 3, "notice", "flags-ignored")
    _write_entry(facility, "facility", 2, "automatic", "rename-key")
    _write_entry(facility, "facility", 3, "guided", "move-prompts")
    monkeypatch.setattr(deployment_stamp, "DEPLOYMENT_ENTRIES", deployment)
    monkeypatch.setattr(facility_stamp, "FACILITY_ENTRIES", facility)
    return {"deployment": deployment, "facility": facility}


def _repo(root: Path, profile: str = "name: demo\n", *, facts: bool = True) -> Path:
    root.mkdir(parents=True)
    (root / "profile.yml").write_text(profile, encoding="utf-8")
    if facts:
        (root / "facility").mkdir()
        (root / "facility" / "identity.yaml").write_text("code: DEMO\n", encoding="utf-8")
    return root


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return _repo(tmp_path / "repo")


def _snapshot(root: Path) -> dict[str, bytes | None]:
    found: dict[str, bytes | None] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        for name in dirnames:
            path = here / name
            found[path.relative_to(root).as_posix() + "/"] = (
                os.readlink(path).encode() if path.is_symlink() else None
            )
        for name in filenames:
            path = here / name
            rel = path.relative_to(root).as_posix()
            found[rel] = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
    return found


def _check(root: Path, *args: str, cwd: Path | None = None) -> Result:
    """Run ``osprey upgrade`` with ``args`` and assert ``root`` is unchanged by it."""
    before = _snapshot(root)
    runner = CliRunner()
    if cwd is None:
        result = runner.invoke(cli, ["upgrade", *args])
    else:
        previous = Path.cwd()
        os.chdir(cwd)
        try:
            result = runner.invoke(cli, ["upgrade", *args])
        finally:
            os.chdir(previous)
    assert _snapshot(root) == before, "osprey upgrade changed the repository"
    assert not isinstance(result.exception, Exception) or isinstance(
        result.exception, SystemExit
    ), result.output
    assert "Traceback" not in result.output
    return result


def _document(root: Path, repo: Path | None = None) -> tuple[dict, int]:
    result = _check(root, "--check", "--json", "--repo", str(repo or root))
    return json.loads(result.stdout), result.exit_code


def _row(document: dict, name: str) -> dict:
    (row,) = [row for row in document["rows"] if row["row"] == name]
    return row


# --- the stamp rows ------------------------------------------------------------------


def test_an_absent_stamp_reads_older_in_both_rows_and_says_absent(repo: Path) -> None:
    document, code = _document(repo)
    assert code == 1
    assert document["ok"] is False
    deployment, facility = _row(document, "deployment"), _row(document, "facility")
    for row, path in ((deployment, ".osprey/format"), (facility, "facility/.osprey-format")):
        assert row["state"] == "older"
        assert row["present"] is False
        assert row["stamp"] is None
        assert row["current"] == 3
        assert row["path"] == path
        assert "absent" in row["message"]
        assert "osprey upgrade" in row["remedy"]
    assert [entry["slug"] for entry in deployment["entries"]] == ["regroup-root", "flags-ignored"]
    assert deployment["entries"][0] == {
        "format": 2,
        "kind": "guided",
        "slug": "regroup-root",
        "note": "Note of regroup-root.",
    }
    assert [entry["kind"] for entry in facility["entries"]] == ["automatic", "guided"]


def test_both_rows_current_exit_zero(repo: Path) -> None:
    write_deployment_stamp(repo, 3)
    write_facility_stamp(repo / "facility", 3)
    document, code = _document(repo)
    assert code == 0
    assert document["ok"] is True
    assert [row["state"] for row in document["rows"]] == ["current", "current"]
    assert all(
        row["present"] and row["stamp"] == 3 and not row["entries"] for row in document["rows"]
    )


def test_older_lists_only_the_entries_between(repo: Path) -> None:
    write_deployment_stamp(repo, 2)
    write_facility_stamp(repo / "facility", 3)
    document, code = _document(repo)
    assert code == 1
    deployment = _row(document, "deployment")
    assert deployment["state"] == "older"
    assert deployment["stamp"] == 2
    assert [entry["format"] for entry in deployment["entries"]] == [3]
    assert set(deployment["entries"][0]) == ENTRY_KEYS
    assert _row(document, "facility")["state"] == "current"


def test_a_stamp_without_its_row_reads_as_format_one(repo: Path) -> None:
    write_deployment_stamp_text(repo, "{}\n")
    document, _ = _document(repo)
    row = _row(document, "deployment")
    assert row["state"] == "older"
    assert row["present"] is True
    assert "format 1" in row["message"]
    assert len(row["entries"]) == 2


@pytest.mark.parametrize(
    ("row", "package"), [("deployment", "osprey-framework"), ("facility", "osprey-facility")]
)
def test_newer_says_install_a_newer_package(repo: Path, row: str, package: str) -> None:
    write_deployment_stamp_text(repo, f"deployment: {9 if row == 'deployment' else 3}\n")
    write_facility_stamp_text(repo / "facility", f"facility: {9 if row == 'facility' else 3}\n")
    document, code = _document(repo)
    assert code == 1
    found = _row(document, row)
    assert found["state"] == "newer"
    assert found["stamp"] == 9
    assert found["remedy"] == f"install a newer {package}"
    assert found["entries"] == []


def test_an_unknown_key_beside_a_current_row_is_its_own_row(repo: Path) -> None:
    write_deployment_stamp_text(repo, "deployment: 3\ntool_names: 1\n")
    write_facility_stamp(repo / "facility", 3)
    document, code = _document(repo)
    assert code == 1
    assert document["ok"] is False
    deployment_file = [row for row in document["rows"] if row["path"] == ".osprey/format"]
    assert [row["row"] for row in deployment_file] == ["deployment", "tool_names"]
    assert deployment_file[0]["state"] == "current"
    unknown = deployment_file[1]
    assert unknown["state"] == "unknown_row"
    assert unknown["stamp"] == 1
    assert unknown["current"] is None
    assert unknown["remedy"] == "install a newer osprey-framework"


def test_an_unknown_key_in_the_facility_stamp_names_osprey_facility(repo: Path) -> None:
    write_deployment_stamp(repo, 3)
    write_facility_stamp_text(repo / "facility", "facility: 3\nlattice: 2\n")
    document, code = _document(repo)
    assert code == 1
    unknown = _row(document, "lattice")
    assert unknown["state"] == "unknown_row"
    assert unknown["path"] == "facility/.osprey-format"
    assert unknown["remedy"] == "install a newer osprey-facility"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "deployment: [1\n",
        "- 1\n",
        "deployment: two\n",
        "deployment: true\n",
        "deployment: 2\ndeployment: 3\n",
        "facility: 2\n",
    ],
    ids=["empty", "unparseable", "not-a-mapping", "not-a-number", "bool", "twice", "other-row"],
)
def test_an_unreadable_stamp_is_reported_with_its_repair_never_a_traceback(
    repo: Path, text: str
) -> None:
    write_stamp_text(repo / ".osprey" / "format", text)
    result = _check(repo, "--check", "--repo", str(repo))
    assert result.exit_code == 1
    assert "unreadable" in result.output
    document, _ = _document(repo)
    row = _row(document, "deployment")
    assert row["state"] == "unreadable"
    assert row["present"] is True
    assert row["remedy"] and ".osprey/format" in row["remedy"]


def test_a_stamp_that_is_not_utf8_is_unreadable(repo: Path) -> None:
    (repo / "facility" / FORMAT_STAMP_NAME).write_bytes(b"\xff\xfe facility: 2\n")
    document, code = _document(repo)
    assert code == 1
    assert _row(document, "facility")["state"] == "unreadable"


def test_a_shipped_entry_the_loader_rejects_makes_its_row_unreadable(
    repo: Path, ledgers: dict[str, Path]
) -> None:
    (ledgers["facility"] / "003-move-prompts" / "guide.md").unlink()
    document, code = _document(repo)
    assert code == 1
    row = _row(document, "facility")
    assert row["state"] == "unreadable"
    assert "osprey-facility" in row["remedy"]
    assert _row(document, "deployment")["state"] == "older"


# --- the facility tree -------------------------------------------------------------------


def test_a_content_only_facility_is_no_tree_and_exits_zero(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", facts=False)
    (root / "facility" / "knowledge").mkdir(parents=True)
    (root / "facility" / "knowledge" / "index.md").write_text("# Knowledge\n")
    write_deployment_stamp(root, 3)
    document, code = _document(root)
    assert code == 0
    assert document["ok"] is True
    row = _row(document, "facility")
    assert row["state"] == "no_tree"
    assert row["path"] is None
    assert row["stamp"] is None


def test_no_facility_directory_at_all_is_no_tree(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", facts=False)
    document, code = _document(root)
    assert _row(document, "facility")["state"] == "no_tree"
    assert code == 1  # the deployment row is still older


def test_a_tree_where_the_earlier_release_kept_it_reads_older(tmp_path: Path) -> None:
    from osprey import repo_layout

    root = _repo(tmp_path / "repo", facts=False)
    former = repo_layout.FORMER_FACILITY_DIR
    earlier = root.joinpath(*former.split("/"))
    earlier.mkdir(parents=True)
    (earlier / "identity.yaml").write_text("code: OLD\n")
    write_deployment_stamp(root, 3)
    write_facility_stamp(earlier, 3)
    document, code = _document(root)
    assert code == 1
    row = _row(document, "facility")
    assert row["state"] == "older"
    assert row["path"] == f"{former}/{FORMAT_STAMP_NAME}"
    assert former in row["message"]
    assert row["remedy"] == "run `osprey upgrade`"


def _mounted(tmp_path: Path, machine: str) -> Path:
    return _repo(tmp_path / "repo", f"name: demo\nmachine: {machine}\n", facts=False)


def test_a_mounted_machine_root_is_read_for_the_facility_row(tmp_path: Path) -> None:
    machine = tmp_path / "machine-repo" / "facility"
    machine.mkdir(parents=True)
    (machine / "identity.yaml").write_text("code: M\n")
    write_facility_stamp(machine, 3)
    root = _mounted(tmp_path, "../machine-repo/facility")
    before = _snapshot(machine)
    document, _ = _document(root)
    assert _snapshot(machine) == before
    row = _row(document, "facility")
    assert row["state"] == "current"
    assert row["path"] == str(machine.resolve() / FORMAT_STAMP_NAME)


def test_an_empty_machine_root_is_tree_missing_with_the_machine_missing_hint(
    tmp_path: Path,
) -> None:
    (tmp_path / "machine-repo").mkdir()
    root = _mounted(tmp_path, "../machine-repo")
    document, code = _document(root)
    assert code == 1
    row = _row(document, "facility")
    assert row["state"] == "tree_missing"
    assert "identity.yaml" in row["message"]
    assert "git submodule update --init" in row["remedy"]
    assert "a machine repository holds it at" in row["remedy"]


def test_a_machine_root_naming_the_repository_top_points_at_its_facility(tmp_path: Path) -> None:
    (tmp_path / "machine-repo" / "facility").mkdir(parents=True)
    root = _mounted(tmp_path, "../machine-repo")
    document, _ = _document(root)
    assert "state `machine: ../machine-repo/facility`" in _row(document, "facility")["remedy"]


def test_overlapping_roots_are_unreadable_with_their_own_sentence(tmp_path: Path) -> None:
    root = _mounted(tmp_path, "facility/machine")
    (root / "facility" / "machine").mkdir(parents=True)
    document, code = _document(root)
    assert code == 1
    row = _row(document, "facility")
    assert row["state"] == "unreadable"
    assert "overlap" in row["remedy"]
    assert row["path"] == "profile.yml"


def test_overlapping_roots_through_a_symlink_are_unreadable(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", "name: demo\nmachine: ../link\n", facts=False)
    (root / "facility").mkdir()
    (tmp_path / "link").symlink_to(root / "facility")
    document, _ = _document(root)
    row = _row(document, "facility")
    assert row["state"] == "unreadable"
    assert "overlap" in row["remedy"]


def test_an_unreadable_profile_is_unreadable_with_its_own_sentence(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", "machine: [unclosed\n")
    document, code = _document(root)
    assert code == 1
    row = _row(document, "facility")
    assert row["state"] == "unreadable"
    assert "profile.yml" in row["remedy"]
    assert "overlap" not in row["remedy"]
    assert _row(document, "deployment")["state"] == "older"


# --- the contracts row, the document and the human table ----------------------------


def test_the_contracts_row_reads_the_last_build_raw(repo: Path) -> None:
    document, _ = _document(repo)
    assert document["contracts"] == [
        {"name": "facility.json", "code": FACILITY_HEADER, "built": None}
    ]
    (repo / "build").mkdir()
    (repo / "build" / "facility.json").write_text(
        json.dumps({"schema": "osprey.facility.facility/3"})
    )
    document, _ = _document(repo)
    assert document["contracts"][0]["built"] == "osprey.facility.facility/3"
    (repo / "build" / "facility.json").write_text("{not json")
    document, _ = _document(repo)
    assert document["contracts"][0]["built"] is None


def test_the_json_document_has_the_c4_shape(repo: Path) -> None:
    write_deployment_stamp_text(repo, "deployment: 3\nextra: x\n")
    document, _ = _document(repo)
    assert set(document) == {"ok", "rows", "contracts"}
    assert isinstance(document["ok"], bool)
    for row in document["rows"]:
        assert set(row) == ROW_KEYS
        assert isinstance(row["present"], bool)
        assert isinstance(row["entries"], list)
        for entry in row["entries"]:
            assert set(entry) == ENTRY_KEYS
    assert [row["row"] for row in document["rows"]][:2] == ["deployment", "extra"]
    assert set(document["contracts"][0]) == {"name", "code", "built"}


def test_the_human_report_shows_every_row_and_its_entries(repo: Path) -> None:
    result = _check(repo, "--check", "--repo", str(repo))
    assert result.exit_code == 1
    for text in ("deployment", "facility", "older", "absent", "regroup-root", "osprey upgrade"):
        assert text in result.output
    assert FACILITY_HEADER in result.output


def test_check_finds_the_repo_from_a_nested_directory(repo: Path) -> None:
    write_deployment_stamp(repo, 3)
    write_facility_stamp(repo / "facility", 3)
    result = _check(repo, "--check", cwd=repo / "facility")
    assert result.exit_code == 0, result.output


def test_check_inside_a_machine_repository_submodule_reports_that_repository(
    tmp_path: Path,
) -> None:
    from tests.fixtures.machine_repository import git_init

    outer = _repo(tmp_path / "outer", "name: outer\nmachine: machines/als/facility\n", facts=False)
    git_init(outer)
    machine_repo = _repo(outer / "machines" / "als")
    git_init(machine_repo)
    write_facility_stamp(machine_repo / "facility", 3)

    inside = _check(outer, "--check", "--json", cwd=machine_repo / "facility")
    document = json.loads(inside.stdout)
    assert _row(document, "facility")["path"] == f"facility/{FORMAT_STAMP_NAME}"
    assert _row(document, "facility")["state"] == "current"

    from_outer, _ = _document(outer)
    assert _row(from_outer, "facility")["path"] == f"machines/als/facility/{FORMAT_STAMP_NAME}"
    assert _row(from_outer, "deployment")["path"] == ".osprey/format"
    assert [row["row"] for row in document["rows"]] == ["deployment", "facility"]
    assert _row(document, "deployment")["present"] is False


def test_a_profile_less_machine_repository_has_no_deployment_row(tmp_path: Path) -> None:
    top = tmp_path / "machine"
    (top / "facility").mkdir(parents=True)
    (top / "facility" / "identity.yaml").write_text("code: M\n")
    write_facility_stamp(top / "facility", 3)
    document, code = _document(top)
    assert [row["row"] for row in document["rows"]] == ["facility"]
    assert _row(document, "facility")["path"] == FORMAT_STAMP_NAME
    assert code == 0


def test_an_older_foreign_tree_names_the_command_to_run_there(tmp_path: Path) -> None:
    machine = tmp_path / "machine-repo" / "facility"
    machine.mkdir(parents=True)
    (machine / "identity.yaml").write_text("code: M\n")
    root = _mounted(tmp_path, "../machine-repo/facility")
    document, code = _document(root)
    assert code == 1
    row = _row(document, "facility")
    assert row["state"] == "older"
    assert row["remedy"] == f"run `cd {machine.resolve()} && osprey upgrade`"


def test_an_unrelated_submodule_of_a_deployment_is_refused(repo: Path) -> None:
    from tests.fixtures.machine_repository import git_init

    git_init(repo)
    sub = repo / "vendor" / "tools"
    git_init(sub)
    result = _check(repo, "--check", cwd=sub)
    assert result.exit_code == 1
    assert "is not an OSPREY deployment or machine repository" in result.output
    assert f"cd {repo.resolve()} && osprey upgrade" in result.output


# --- refusals --------------------------------------------------------------------------


def test_outside_a_repo_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "nowhere"
    outside.mkdir()
    result = _check(outside, "--check", cwd=outside)
    assert result.exit_code == 1
    assert "No OSPREY deployment repo found" in result.output


def test_a_retired_layout_is_checked_not_refused(tmp_path: Path) -> None:
    from osprey import repo_layout

    root = _repo(tmp_path / "repo", "name: demo\ndata: data\n", facts=False)
    former = repo_layout.FORMER_FACILITY_DIR
    earlier = root.joinpath(*former.split("/"))
    earlier.mkdir(parents=True)
    (earlier / "identity.yaml").write_text("code: OLD\n")
    document, code = _document(root)
    assert code == 1
    assert [row["state"] for row in document["rows"]] == ["older", "older"]


# --- the import fence --------------------------------------------------------------------

#: Modules ``--check`` must not load: the build pipeline and the facility validator.
FENCED = (
    "osprey.cli.build_cmd",
    "osprey.cli.build_profile",
    "osprey.cli.profile_conventions",
    "osprey.cli.templates",
    "osprey.cli.init_revalidate",
    "osprey.facility.views",
    "osprey_facility.build",
    "osprey_facility.validate",
    "osprey_facility.render",
)


def test_check_imports_no_build_pipeline_module(repo: Path) -> None:
    write_deployment_stamp(repo, 1)
    script = textwrap.dedent(
        f"""
        import sys
        from click.testing import CliRunner
        from osprey.cli.main import cli
        result = CliRunner().invoke(cli, ["upgrade", "--check", "--repo", {str(repo)!r}])
        assert result.exception is None or isinstance(result.exception, SystemExit), result.output
        fenced = {FENCED!r}
        print("\\n".join(sorted(m for m in sys.modules if m.startswith(fenced))))
        """
    )
    loaded = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout.split()
    assert loaded == []
