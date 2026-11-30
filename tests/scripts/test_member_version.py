"""A workspace member's image version is derived the way its package build derives it.

``scripts/va/member_version.py`` reads the describe command from the member's
own pyproject.toml, so there is no second glob to drift; what is pinned here is
that it does read that one for each own-stream member the VA image takes a
version for, that the conversion matches the backend's ``post-release`` /
``node-and-date`` schemes, and that a clone without the member's tags is
refused rather than stamped with some other stream's number.
"""

from __future__ import annotations

import shlex
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests._by_path import load_module

REPO_ROOT = Path(__file__).resolve().parents[2]
mv = load_module("member_version", REPO_ROOT / "scripts" / "va" / "member_version.py")

NODE = "0123456789abcdef0123456789abcdef01234567"
PREFIX = "osprey-connectors-v"

#: The members on their own calendar stream, which the VA image versions apart
#: from the framework.
OWN_STREAM_MEMBERS = ("osprey-connectors", "osprey-facility")


@pytest.mark.parametrize("member", OWN_STREAM_MEMBERS)
def test_the_describe_command_is_the_packages_own(member):
    pyproject = mv.member_pyproject(member)
    with pyproject.open("rb") as handle:
        options = tomllib.load(handle)["tool"]["hatch"]["version"]["raw-options"]
    assert mv.describe_command(pyproject) == shlex.split(options["scm"]["git"]["describe_command"])
    assert f"{member}-v2[0-9][0-9][0-9].*" in mv.describe_command(pyproject)


@pytest.mark.parametrize(
    ("described", "version"),
    [
        (f"osprey-connectors-v2026.10.0-0-g{NODE}", "2026.10.0"),
        (f"osprey-connectors-v2026.10.0b1-0-g{NODE}", "2026.10.0b1"),
        (f"osprey-connectors-v2026.10.0-3-g{NODE}", "2026.10.0.post3+g012345678"),
        (f"osprey-connectors-v2026.10.0-3-g{NODE}-dirty", "2026.10.0.post3+g012345678.d20261020"),
        (f"osprey-connectors-v2026.10.0-0-g{NODE}-dirty", "2026.10.0.post0+g012345678.d20261020"),
    ],
)
def test_the_conversion_matches_the_backend_schemes(described, version):
    today = datetime(2026, 10, 20, tzinfo=UTC)
    assert mv.version_from_describe(described, prefix=PREFIX, today=today) == version


@pytest.mark.parametrize(
    "described", [f"v2026.10.0-3-g{NODE}", f"osprey-connectors-vx-3-g{NODE}", "", "garbage"]
)
def test_anything_but_a_connectors_calendar_describe_is_refused(described):
    assert mv.version_from_describe(described, prefix=PREFIX) is None


@pytest.mark.parametrize(
    ("tag_version", "normal"),
    [
        ("2026.10.0", "2026.10.0"),
        ("2026.10.0-rc1", "2026.10.0rc1"),
        ("2026.10.0.RC.1", "2026.10.0rc1"),
        ("2026.10.0beta2", "2026.10.0b2"),
        ("2026.10.0-alpha", "2026.10.0a0"),
    ],
)
def test_the_tag_version_is_normalized(tag_version, normal):
    assert mv.normalize(tag_version) == normal
    described = f"osprey-connectors-v{tag_version}-2-g{NODE}"
    assert mv.version_from_describe(described, prefix=PREFIX) == f"{normal}.post2+g012345678"


@pytest.mark.parametrize(
    ("tag_version", "normal"),
    [
        ("2026.10.0-rc1", "2026.10.0rc1"),
        ("2026.10.0.RC.1", "2026.10.0rc1"),
        ("2026.10.0beta2", "2026.10.0b2"),
    ],
)
def test_the_fallback_normalizer_agrees_without_packaging(monkeypatch, tag_version, normal):
    import builtins

    real_import = builtins.__import__

    def no_packaging(name, *args, **kwargs):
        if name.startswith("packaging"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_packaging)
    assert mv.normalize(tag_version) == normal


def test_a_describe_command_may_sit_under_the_flat_key(tmp_path: Path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[tool.hatch.version]\nraw-options = { git_describe_command = "git describe --long" }\n',
        encoding="utf-8",
    )
    assert mv.describe_command(pyproject) == ["git", "describe", "--long"]


def test_another_stream_converts_under_its_own_prefix():
    assert mv.version_from_describe(f"v2026.10.0b1-0-g{NODE}", prefix="v") == "2026.10.0b1"
    assert mv.version_from_describe(f"v2026.10.0-3-g{NODE}", prefix="v") == (
        "2026.10.0.post3+g012345678"
    )


def _git(root: Path, *args: str) -> None:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false")
    subprocess.run(["git", *identity, *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A committed tree holding the real own-stream members' pyprojects, framework-tagged only."""
    for member in OWN_STREAM_MEMBERS:
        target = mv.member_pyproject(member, tmp_path)
        target.parent.mkdir(parents=True)
        target.write_bytes(mv.member_pyproject(member).read_bytes())
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "first")
    _git(tmp_path, "tag", "v2026.11.1")
    return tmp_path


def test_each_member_reads_only_its_own_stream(checkout: Path):
    _git(checkout, "tag", "osprey-connectors-v2026.11.16")
    _git(checkout, "tag", "osprey-facility-v2026.11.2")
    _git(checkout, "commit", "-q", "--allow-empty", "-m", "second")
    _git(checkout, "tag", "v2026.11.2")
    versions = {
        member: mv.described_version(mv.member_pyproject(member, checkout), checkout)
        for member in OWN_STREAM_MEMBERS
    }
    assert versions["osprey-connectors"].startswith("2026.11.16.post1+g"), versions
    assert versions["osprey-facility"].startswith("2026.11.2.post1+g"), versions


@pytest.mark.parametrize("member", OWN_STREAM_MEMBERS)
def test_no_reachable_member_tag_describes_nothing(checkout: Path, member: str):
    """The framework's v* tag is reachable, but never numbers a member on its own stream."""
    assert mv.described_version(mv.member_pyproject(member, checkout), checkout) is None


@pytest.mark.parametrize("member", OWN_STREAM_MEMBERS)
def test_the_cli_refuses_a_member_with_no_reachable_tag(
    checkout: Path, member: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    monkeypatch.setattr(mv, "REPO_ROOT", checkout)
    assert mv.main([member]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"no {member} calendar tag reachable" in captured.err
    assert "git fetch --tags" in captured.err


def test_the_cli_prints_the_members_own_version(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    _git(checkout, "tag", "osprey-facility-v2026.11.2")
    monkeypatch.setattr(mv, "REPO_ROOT", checkout)
    assert mv.main(["osprey-facility"]) == 0
    assert capsys.readouterr().out == "2026.11.2\n"


def test_the_cli_refuses_an_unknown_member(capsys: pytest.CaptureFixture):
    assert mv.main(["osprey-nonesuch"]) == 1
    assert "no workspace member 'osprey-nonesuch'" in capsys.readouterr().err
