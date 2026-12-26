"""Where a deployment repo lies, and the facility roots its profile names."""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey.cli.build_profile import load_profile
from osprey.cli.repo_resolver import RepoNotFoundError
from osprey.repo_roots import (
    ProfileRootsUnread,
    deployment_root,
    overlay_facility_roots,
    profile_facility_roots,
)
from osprey.upgrade.gate import UpgradeRefused
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_facility.roots import FacilityRoots


def _repo(path: Path, profile: str = "name: x\n") -> Path:
    path.mkdir(parents=True)
    (path / "profile.yml").write_text(profile, encoding="utf-8")
    return path.resolve()


# --- the deployment repo -----------------------------------------------------------


def test_a_repo_stamped_current_is_the_deployment_root(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo")
    write_deployment_stamp(repo, current_deployment_format(), release=None)
    assert deployment_root(repo) == repo


def test_the_working_directory_selects_the_repo_around_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path / "repo")
    write_deployment_stamp(repo, current_deployment_format(), release=None)
    (repo / "agent" / "rules").mkdir(parents=True)
    monkeypatch.chdir(repo / "agent" / "rules")
    assert deployment_root(None) == repo


def test_a_repo_with_work_for_the_upgrade_is_refused(tmp_path: Path) -> None:
    """The gate is the one voice: an unstamped root with an old name in it is not read."""
    repo = _repo(tmp_path / "repo")
    (repo / "rules").mkdir()
    (repo / "rules" / "a.md").write_text("# a\n", encoding="utf-8")
    with pytest.raises(UpgradeRefused):
        deployment_root(repo)


def test_no_repo_around_the_search_path_is_named(tmp_path: Path) -> None:
    with pytest.raises(RepoNotFoundError):
        deployment_root(tmp_path)


# --- the facility roots ------------------------------------------------------------


@pytest.mark.parametrize("profile", ["name: x\n", "machine:\n", "machine: ''\n", "machine: 3\n"])
def test_a_profile_naming_no_machine_reads_one_tree(tmp_path: Path, profile: str) -> None:
    repo = _repo(tmp_path / "repo", profile)
    assert profile_facility_roots(repo) == FacilityRoots.single(repo / "facility")


def test_a_mounted_machine_is_its_own_root(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", "machine: vendor/ring/facility\n")
    assert profile_facility_roots(repo) == FacilityRoots(
        machine=repo / "vendor" / "ring" / "facility", content=repo / "facility"
    )


def test_a_machine_reached_through_a_link_is_judged_at_its_target(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", "machine: ring\n")
    (repo / "facility" / "machine").mkdir(parents=True)
    (repo / "ring").symlink_to(repo / "facility" / "machine")
    unread = profile_facility_roots(repo)
    assert isinstance(unread, ProfileRootsUnread)
    assert "overlap" in unread.sentence


@pytest.mark.parametrize("machine", ["facility", "facility/machine", "."])
def test_overlapping_roots_are_not_read(tmp_path: Path, machine: str) -> None:
    unread = profile_facility_roots(_repo(tmp_path / "repo", f"machine: {machine}\n"))
    assert isinstance(unread, ProfileRootsUnread)
    assert f"the machine root {machine!r}" in unread.sentence


#: Values the YAML loader raises on with something other than a YAML error.
UNREADABLE = ["2026-13-45", "!!timestamp foo", "!!bool foo", "!!int foo", "!!int ''"]


@pytest.mark.parametrize(
    "profile", ["", "- a\n", "name: [\n", *(f"when: {value}\n" for value in UNREADABLE)]
)
def test_a_profile_that_is_no_mapping_leaves_the_roots_unknown(
    tmp_path: Path, profile: str
) -> None:
    unread = profile_facility_roots(_repo(tmp_path / "repo", profile))
    assert isinstance(unread, ProfileRootsUnread)
    assert "make profile.yml valid YAML" in unread.sentence


def test_a_machine_no_path_can_hold_is_refused_with_its_repair(tmp_path: Path) -> None:
    unread = profile_facility_roots(_repo(tmp_path / "repo", 'machine: "a\\0b"\n'))
    assert isinstance(unread, ProfileRootsUnread)
    assert "cannot be read as a path" in unread.sentence


def _bases(repo: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")


def test_a_machine_stated_in_a_base_is_the_profiles(tmp_path: Path) -> None:
    """Each base is looked up from the file naming it, the machine from the deployment."""
    repo = _repo(tmp_path / "repo", "name: x\nextends: bases/a.yml\n")
    _bases(repo, {"bases/a.yml": "extends: b.yml\n", "bases/b.yml": "machine: ring\n"})
    roots = profile_facility_roots(repo)
    assert roots == FacilityRoots(machine=repo / "ring", content=repo / "facility")
    _bases(repo, {"ring/identity.yaml": "name: r\n"})
    built = load_profile(repo / "profile.yml").resolved_facility_roots(repo)
    assert built.machine.resolve() == roots.machine


@pytest.mark.parametrize(
    ("profile", "base"),
    [
        ("machine: ring\nextends: a.yml\n", "machine: other\n"),
        ("extends: a.yml\n", "machine: ring\nextends: missing.yml\n"),
    ],
)
def test_the_nearest_machine_wins(tmp_path: Path, profile: str, base: str) -> None:
    repo = _repo(tmp_path / "repo", profile)
    _bases(repo, {"a.yml": base})
    roots = profile_facility_roots(repo)
    assert isinstance(roots, FacilityRoots)
    assert roots.machine == repo / "ring"


@pytest.mark.parametrize(
    ("profile", "base"),
    [
        ("extends: control-assistant\n", ""),
        ("extends: missing.yml\n", ""),
        ('extends: "a\\0b"\n', ""),
        ("extends: a.yml\n", "extends: ./a.yml\n"),
        ("extends: a.yml\n", "extends: profile.yml\n"),
        ("extends: a.yml\n", "machine:\nextends: b.yml\n"),
    ],
)
def test_a_chain_stating_no_machine_reads_one_tree(tmp_path: Path, profile: str, base: str) -> None:
    repo = _repo(tmp_path / "repo", profile)
    _bases(repo, {"a.yml": base or "name: a\n", "b.yml": "machine: ring\n"})
    assert profile_facility_roots(repo) == FacilityRoots.single(repo / "facility")


def test_a_base_that_is_no_mapping_is_named(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", "extends: a.yml\n")
    _bases(repo, {"a.yml": "name: [\n"})
    unread = profile_facility_roots(repo)
    assert isinstance(unread, ProfileRootsUnread)
    assert "make a.yml valid YAML" in unread.sentence


def test_an_overlays_base_is_followed_as_the_build_follows_it(tmp_path: Path) -> None:
    """The overlay lies over the profile first, so its base is looked up from the root."""
    repo = _repo(tmp_path / "repo", "extends: site.yml\n")
    _bases(
        repo,
        {
            "site.yml": "machine: site\n",
            "lab.yml": "machine: lab\n",
            "broken.yml": "machine: [\n",
            "profiles/lab.yml": "extends: lab.yml\n",
            "profiles/beside.yml": "extends: beside-base.yml\n",
            "profiles/beside-base.yml": "machine: unread\n",
            "profiles/broken.yml": "extends: broken.yml\n",
            "profiles/silent.yml": "name: y\n",
        },
    )
    found = overlay_facility_roots(repo)
    assert found["profiles/lab.yml"].machine == repo / "lab"
    assert found["profiles/beside.yml"] == FacilityRoots.single(repo / "facility")
    assert set(found) == {"profiles/lab.yml", "profiles/beside.yml", "profiles/beside-base.yml"}
    (repo / "profile.yml").write_text("machine: site\n", encoding="utf-8")
    assert set(overlay_facility_roots(repo)) == {"profiles/beside-base.yml"}


def test_an_overlays_machine_replaces_the_profiles(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", "machine: site\n")
    overlays = {
        "lab": "machine: lab\n",
        "own": "machine:\n",
        "silent": "name: y\n",
        "overlap": "machine: facility/part\n",
        "broken": "machine: [\n",
        **{
            f"unreadable-{number}": f"machine: lab\nwhen: {value}\n"
            for number, value in enumerate(UNREADABLE)
        },
        "nul": 'machine: "a\\0b"\n',
    }
    (repo / "profiles").mkdir()
    for name, text in overlays.items():
        (repo / "profiles" / f"{name}.yml").write_text(text, encoding="utf-8")
    assert overlay_facility_roots(repo) == {
        "profiles/lab.yml": FacilityRoots(machine=repo / "lab", content=repo / "facility"),
        "profiles/own.yml": FacilityRoots.single(repo / "facility"),
    }


def test_a_repo_with_no_overlays_names_no_further_roots(tmp_path: Path) -> None:
    assert overlay_facility_roots(_repo(tmp_path / "repo")) == {}
