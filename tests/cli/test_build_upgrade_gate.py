"""Every build and validate of a deployment passes the upgrade gate first.

A deployment whose stamp rows stop this release is refused before its profile
is read: a newer stamp or an unknown row names the package to install newer and
the stamp file; an unreadable stamp says why; a ledger entry above the stamp
that still has work and whose verdict is ``block`` is named with its kind and
the command that does it, ``cd <repo> && osprey upgrade``. One unfinished
``002`` change is one refusal.

The repo here is a demo deployment as ``osprey init`` writes it, so stamped
current; removing its deployment stamp and moving ``agent/rules`` back to
``rules`` makes it the format-1 tree an unmigrated deployment holds.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.main import cli
from osprey.upgrade import gate
from osprey.upgrade.gate import UpgradeRefused, refuse_pending_upgrade
from osprey.upgrade.stamp import DEPLOYMENT_STAMP
from tests._builds import init_project
from tests.upgrade.stamp_files import write_deployment_stamp_text

pytestmark = [pytest.mark.slow]

PROJECT = "demo"

#: The deployment's entry that regroups its root.
REGROUP = "002-regroup-deployment-root (automatic)"


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A demo deployment as `osprey init` writes it, stamped current."""
    return init_project(tmp_path_factory.mktemp("upgrade-gate"), "demo", PROJECT)


@pytest.fixture
def current(initialised: Path, tmp_path: Path) -> Path:
    """A fresh copy of the stamped deployment."""
    copy = tmp_path / PROJECT
    shutil.copytree(initialised, copy, symlinks=True)
    return copy


@pytest.fixture
def unfinished(current: Path) -> Path:
    """The copy at format 1 with its ``002`` regroup undone: ``agent/rules`` back at ``rules``."""
    (current / DEPLOYMENT_STAMP).unlink()
    (current / "agent" / "rules").rename(current / "rules")
    return current


def _tier_file(repo: Path) -> Path:
    return sorted((repo / "tiers").glob("*.yml"))[0]


def _person_file(repo: Path) -> Path:
    users = repo / "users"
    users.mkdir(exist_ok=True)
    person = users / "alice.yml"
    person.write_text("{}\n", encoding="utf-8")
    return person


#: Every form ``osprey validate`` takes for a file of a deployment.
VALIDATE_FORMS = [
    ["validate", "--repo", "{repo}"],
    ["validate", "{repo}"],
    ["validate", "{repo}/profile.yml"],
    ["validate", "{tier}"],
    ["validate", "{person}"],
    ["profile", "validate", "{repo}/profile.yml"],
]


def _args(form: list[str], repo: Path) -> list[str]:
    tier = str(_tier_file(repo)) if "{tier}" in " ".join(form) else ""
    person = str(_person_file(repo)) if "{person}" in " ".join(form) else ""
    return [arg.format(repo=repo, tier=tier, person=person) for arg in form]


def _assert_one_regroup_refusal(output: str, repo: Path) -> None:
    assert output.count("needs upgrading before this release reads it") == 1, output
    assert output.count(REGROUP) == 1, output
    assert f"run `cd {repo.resolve()} && osprey upgrade`" in output, output
    assert "Error:" not in output, output
    assert "Unexpected error" not in output, output


# --- the refusal on the commands ---------------------------------------------------------


def test_build_refuses_unfinished_002_once(unfinished: Path) -> None:
    result = CliRunner().invoke(cli, ["build", "--repo", str(unfinished), "--skip-deps"])
    assert result.exit_code == 1, result.output
    _assert_one_regroup_refusal(result.output, unfinished)


@pytest.mark.parametrize("form", VALIDATE_FORMS, ids=lambda form: " ".join(form))
def test_every_validate_form_is_gated(unfinished: Path, form: list[str]) -> None:
    result = CliRunner().invoke(cli, _args(form, unfinished))
    assert result.exit_code == 1, result.output
    _assert_one_regroup_refusal(result.output, unfinished)


# --- the gate's verdicts -----------------------------------------------------------------


def test_current_deployment_passes(current: Path) -> None:
    refuse_pending_upgrade(current)


def test_unstamped_new_layout_passes(current: Path) -> None:
    (current / DEPLOYMENT_STAMP).unlink()
    refuse_pending_upgrade(current)


def test_newer_stamp_names_package_and_file(current: Path) -> None:
    write_deployment_stamp_text(current, "deployment: 99\n")
    with pytest.raises(UpgradeRefused) as refused:
        refuse_pending_upgrade(current)
    message = refused.value.format_message()
    assert DEPLOYMENT_STAMP in message
    assert "format 99" in message
    assert "install a newer osprey-framework" in message


def test_unknown_row_names_package_and_file(current: Path) -> None:
    write_deployment_stamp_text(current, "deployment: 2\nspaceship: 3\n")
    with pytest.raises(UpgradeRefused) as refused:
        refuse_pending_upgrade(current)
    message = refused.value.format_message()
    assert "`spaceship`" in message
    assert DEPLOYMENT_STAMP in message
    assert "install a newer osprey-framework" in message


def test_unreadable_stamp_refused(current: Path) -> None:
    write_deployment_stamp_text(current, "deployment: [not, a, number\n")
    with pytest.raises(UpgradeRefused) as refused:
        refuse_pending_upgrade(current)
    assert f"the stamp at {DEPLOYMENT_STAMP} cannot be read" in refused.value.format_message()


def test_check_upgrade_and_build_print_one_stop_for_an_unreadable_stamp(current: Path) -> None:
    from osprey.upgrade.locate import locate_rows

    write_deployment_stamp_text(current, "deployment: [not, a, number\n")
    stop = locate_rows(current).row("deployment").stop
    assert stop is not None
    runs = {
        "check": ["upgrade", "--check", "--repo", str(current)],
        "upgrade": ["upgrade", "--repo", str(current)],
        "build": ["build", "--repo", str(current), "--skip-deps"],
    }
    for name, args in runs.items():
        result = CliRunner().invoke(cli, args, terminal_width=400)
        assert result.exit_code == 1, (name, result.output)
        flat = " ".join(result.output.split())
        assert f"the stamp at {DEPLOYMENT_STAMP} cannot be read" in flat, (name, result.output)
        assert f"→ {' '.join(stop.remedy.split())}" in flat, (name, result.output)


def test_a_tree_where_an_earlier_release_kept_it_is_refused(current: Path) -> None:
    from osprey.repo_layout import FORMER_FACILITY_DIR

    former = current / FORMER_FACILITY_DIR
    former.parent.mkdir(exist_ok=True)
    (current / "facility").rename(former)
    with pytest.raises(UpgradeRefused) as refused:
        refuse_pending_upgrade(current)
    message = refused.value.format_message()
    assert f"the facility tree is still at {FORMER_FACILITY_DIR}/" in message
    assert f"run `cd {current.resolve()} && osprey upgrade`" in message


def test_refusal_prints_without_error_prefix(unfinished: Path) -> None:
    with pytest.raises(UpgradeRefused) as refused:
        refuse_pending_upgrade(unfinished)
    assert refused.value.exit_code == 1
    lines = refused.value.format_message().splitlines()
    assert lines[0].startswith(f"The repository at {unfinished}")


def test_warn_verdict_prints_and_goes_on(
    unfinished: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from osprey.upgrade import pending as pending_module

    real = pending_module.pending

    def warned(location, entries, release):
        judged = real(location, entries, release)
        return [
            type(item)(item.entry, item.has_work, item.left, "warn")
            if item.verdict == "block"
            else item
            for item in judged
        ]

    monkeypatch.setattr(pending_module, "pending", warned)
    refuse_pending_upgrade(unfinished)
    err = capsys.readouterr().err
    assert REGROUP in err
    assert "osprey upgrade" in err


# --- what is not gated -------------------------------------------------------------------


@pytest.fixture
def gate_calls(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []
    monkeypatch.setattr(gate, "refuse_pending_upgrade", calls.append)
    return calls


def test_standalone_login_file_is_not_gated(tmp_path: Path, gate_calls: list[Path]) -> None:
    login = tmp_path / "login.yml"
    login.write_text("extends: demo\n", encoding="utf-8")
    CliRunner().invoke(cli, ["validate", str(login)])
    assert gate_calls == []


def test_bundled_preset_is_not_gated(gate_calls: list[Path]) -> None:
    from osprey.cli.build_profile_presets import _preset_exists

    preset = _preset_exists("demo")
    assert preset is not None
    CliRunner().invoke(cli, ["validate", str(preset)])
    assert gate_calls == []


def test_gated_forms_judge_the_deployment_root(current: Path, gate_calls: list[Path]) -> None:
    for form in VALIDATE_FORMS:
        CliRunner().invoke(cli, _args(form, current))
    assert gate_calls, "no validate form reached the gate"
    assert {path.resolve() for path in gate_calls} == {current.resolve()}
