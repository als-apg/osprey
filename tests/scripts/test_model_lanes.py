"""Tests for ``scripts/model_lanes.py``: which lanes a run on a Claude login
takes, what pytest is handed for each, the environment that keeps the run on the
login, and the outcome read from a lane's JUnit report.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._by_path import load_module

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "model_lanes.py"
runner = load_module("model_lanes", _SCRIPT)
check = runner.check
kit = check.kit
fw = runner.FW
FILES = check.repository_files()


def test_the_model_lanes_are_the_lanes_that_spend_models() -> None:
    assert [lane.id for lane in runner.model_lanes()] == list(kit.spending(check.LANES))


def test_every_module_of_a_model_lane_runs_in_exactly_one_lane() -> None:
    by_lane = runner.lane_modules(FILES)
    hosts = fw.e2e_hosts(check.LANES, FILES)
    listed = [path for modules in by_lane.values() for path in modules]
    assert len(listed) == len(set(listed))
    assert set(listed) == {
        path for path, host in hosts.items() if len(host) == 1 and host[0] in by_lane
    }


def test_the_shared_lane_takes_the_tree_minus_every_other_hosts_modules() -> None:
    args = runner.pytest_args(fw.SHARED_E2E_LANE, FILES)
    assert args[0] == "tests/e2e/"
    assert args[-len(runner.SHARED_SWEEP) :] == list(runner.SHARED_SWEEP)
    assert {arg.removeprefix("--ignore=") for arg in args if arg.startswith("--ignore=")} == set(
        fw.e2e_shared_ignores(check.LANES, FILES)
    )


def test_a_dedicated_lane_takes_its_own_modules_on_one_worker() -> None:
    assert runner.pytest_args("scan-agentic-e2e", FILES) == ["tests/e2e/test_plan_stack_agentic.py"]


def test_a_lane_that_reaches_no_model_is_refused() -> None:
    with pytest.raises(ValueError, match="no model lane"):
        runner.pytest_args("e2e-no-model", FILES)


def test_the_run_is_kept_on_the_login() -> None:
    shell = {
        "ANTHROPIC_API_KEY": "a-key",
        "ANTHROPIC_BASE_URL": "http://gateway.invalid",
        "CLAUDECODE": "1",
        "OSPREY_VA_E2E_IMAGE": "an-image",
    }
    env = runner.login_env(shell, "a-model", "a-token")
    assert not set(runner.OFF_THE_LOGIN) & set(env)
    assert env["OSPREY_VA_E2E_IMAGE"] == "an-image"
    assert env["OSPREY_E2E_FORCE_PROVIDER"] == env["OSPREY_E2E_PROVIDER"] == "anthropic"
    assert env["OSPREY_E2E_FORCE_MODEL"] == env["OSPREY_E2E_JUDGE_MODEL"] == "a-model"
    assert env[runner.LOGIN_TOKEN_ENV] == "a-token"
    assert runner.LOGIN_TOKEN_ENV not in runner.login_env(shell, "a-model", None)


def test_the_token_is_the_files_first_line_else_the_exported_one(tmp_path: Path) -> None:
    held = tmp_path / "token"
    held.write_text("from-the-file\n", encoding="utf-8")
    exported = {runner.LOGIN_TOKEN_ENV: "from-the-shell"}
    assert runner.read_token(str(held), exported) == "from-the-file"
    assert runner.read_token(None, exported) == "from-the-shell"
    assert runner.read_token(None, {}) is None


def test_a_report_gives_the_counts_and_each_failure_with_its_reason(tmp_path: Path) -> None:
    report = tmp_path / "lane.xml"
    report.write_text(
        """<testsuites><testsuite>
        <testcase classname="tests.e2e.test_a" name="test_ok"/>
        <testcase classname="tests.e2e.test_a" name="test_skipped"><skipped message="no key"/></testcase>
        <testcase classname="tests.e2e.test_a" name="test_bad">
          <failure message="AssertionError: first line&#10;second line">trace</failure>
        </testcase>
        <testcase classname="tests.e2e.test_a" name="test_broken"><error message="up failed"/></testcase>
        </testsuite></testsuites>""",
        encoding="utf-8",
    )
    outcome = runner.read_report(report)
    assert (outcome.passed, outcome.failed, outcome.skipped) == (1, 2, 1)
    assert outcome.failures == (
        ("tests.e2e.test_a::test_bad", "AssertionError: first line"),
        ("tests.e2e.test_a::test_broken", "up failed"),
    )
    assert outcome.skips == (("no key", 1),)


def test_a_lane_that_wrote_no_report_has_no_outcome(tmp_path: Path) -> None:
    assert runner.read_report(tmp_path / "absent.xml") is None


def test_an_unknown_lane_stops_the_run_before_anything_starts(capsys) -> None:
    assert runner.main(["run", "no-such-lane"]) == 2
    assert "no-such-lane" in capsys.readouterr().err
