"""`osprey build` and `osprey validate` judge `system.timezone` on the profile."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile_timezone import system_timezone_errors, system_timezone_reminders
from osprey.cli.init_cmd import init
from osprey.cli.validate_cmd import validate
from tests.cli._lifecycle_build import invoke_build

PROFILE = "profile.yml"
UTC_LINE = "  system.timezone: UTC"

# --------------------------------------------------------------------------- #
# Unit half
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"system.timezone": "Europe/Berlin"}, id="real-zone"),
        pytest.param({"system.timezone": "UTC"}, id="utc"),
        pytest.param({}, id="absent-key"),
        pytest.param({"system.timezone": "${FACILITY_TZ}"}, id="env-reference-left-to-health"),
    ],
)
def test_draws_no_error(monkeypatch: pytest.MonkeyPatch, config: dict):
    monkeypatch.delenv("FACILITY_TZ", raising=False)
    assert system_timezone_errors(config) == []


@pytest.mark.parametrize(
    ("config", "fragments"),
    [
        pytest.param(
            {"system.timezone": "Amerika/Los_Angeles"},
            ("system.timezone", "'Amerika/Los_Angeles'", "'America/Los_Angeles'"),
            id="misspelt",
        ),
        pytest.param(
            {"system.timezone": "america/los_angeles"}, ("'America/Los_Angeles'",), id="wrong-case"
        ),
        pytest.param(
            {"system": {"timezone": "Nowhere/City"}}, ("system: timezone",), id="nested-spelling"
        ),
        pytest.param({"system.timezone": ""}, ("system.timezone",), id="empty"),
        pytest.param({"system.timezone": None}, ("system.timezone",), id="null"),
    ],
)
def test_a_value_that_is_no_zone_is_refused(config: dict, fragments: tuple[str, ...]):
    errors = system_timezone_errors(config)
    assert len(errors) == 1
    for fragment in fragments:
        assert fragment in errors[0]


@pytest.mark.parametrize(
    ("config", "count"),
    [
        pytest.param({}, 1, id="absent-key"),
        pytest.param({"system.timezone": "Europe/Berlin"}, 0, id="real-zone"),
        pytest.param({"system.timezone": "${FACILITY_TZ}"}, 0, id="env-reference"),
    ],
)
def test_reminds_only_when_no_zone_is_stated(
    monkeypatch: pytest.MonkeyPatch, config: dict, count: int
):
    monkeypatch.delenv("FACILITY_TZ", raising=False)
    assert len(system_timezone_reminders(config)) == count


def test_the_reminder_names_the_key_and_profile():
    (reminder,) = system_timezone_reminders({"system.timezone": "UTC"})
    assert "system.timezone" in reminder
    assert "config:" in reminder
    assert "profile.yml" in reminder


# --------------------------------------------------------------------------- #
# CLI half
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One real hello-world materialization to edit copies of."""
    root = tmp_path_factory.mktemp("timezone") / "demo"
    result = CliRunner().invoke(init, [str(root), "--preset", "hello-world", "--no-git"])
    assert result.exit_code == 0, result.output
    return root


@pytest.fixture
def repo(materialized: Path, tmp_path: Path) -> Path:
    target = tmp_path / "demo"
    shutil.copytree(materialized, target)
    return target


def _set_zone(repo: Path, text: str) -> None:
    profile = repo / PROFILE
    body = profile.read_text()
    assert body.count(UTC_LINE + "\n") == 1
    profile.write_text(body.replace(UTC_LINE + "\n", f"  system.timezone: {text}\n"))


def _validate(repo: Path):
    return CliRunner().invoke(validate, ["--repo", str(repo)])


def test_build_refuses_a_misspelt_zone(repo: Path):
    _set_zone(repo, "Amerika/Los_Angeles")
    result = invoke_build(repo)
    assert result.exit_code == 2, result.output
    assert "Profile validation failed" in result.output
    assert "system.timezone" in result.output
    assert "Amerika/Los_Angeles" in result.output
    assert not (repo / "build" / "config.yml").exists()


def test_validate_refuses_a_misspelt_zone(repo: Path):
    _set_zone(repo, "Amerika/Los_Angeles")
    result = _validate(repo)
    assert result.exit_code == 2, result.output
    assert "system.timezone" in result.output
    assert "Amerika/Los_Angeles" in result.output


def test_an_unresolved_reference_builds(repo: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FACILITY_TZ", raising=False)
    _set_zone(repo, "${FACILITY_TZ}")
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output


def test_build_on_utc_reminds_exactly_once(repo: Path):
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    assert result.output.count("system.timezone is UTC") == 1


def test_build_on_a_real_zone_does_not_remind(repo: Path):
    _set_zone(repo, "America/Los_Angeles")
    result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    assert result.output.count("system.timezone is UTC") == 0


def test_validate_on_utc_reminds_exactly_once(repo: Path):
    result = _validate(repo)
    assert result.exit_code == 0, result.output
    assert "Profile is valid" in result.output
    assert result.output.count("system.timezone is UTC") == 1
