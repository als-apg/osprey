"""``osprey sim reset`` puts a simulator target into its start state.

The command moves the modification time of the target's ``active_scenarios``
file and writes nothing into it: the set and its apply time stay, and an apply that
lands meanwhile is never overwritten. Every simulator target that reads the
file rebuilds each model at the active set on its next look and drops every
client write, as after an apply. It takes
``--target`` and resolves it as ``osprey sim apply`` does.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.sim import sim_group
from osprey.simulation.targets import target_state_dir
from tests._simulator_view import write_scenarios_view
from tests.cli._lifecycle_build import STUB_CONFIG, stub_build

ONE_INSTANCE = STUB_CONFIG + "deployed_services:\n  - virtual_accelerator\n"
TWO_INSTANCES = ONE_INSTANCE + "  - standin\n"
SHARED_RENDER = (
    TWO_INSTANCES + "services:\n  virtual_accelerator:\n    path: services/virtual_accelerator\n"
)

SCENARIOS = {"nominal": {}, "warm": {"description": "Warm."}, "cold": {"description": "Cold."}}


def _deployment(repo: Path, config: str) -> dict:
    write_scenarios_view(stub_build(repo, config=config), SCENARIOS)
    return yaml.safe_load(config)


def _sim(repo: Path, *args: str):
    return CliRunner().invoke(sim_group, [*args, "--repo", str(repo)])


def _state(config: dict, repo: Path, target: str) -> Path:
    return target_state_dir(config, repo, target) / "active_scenarios"


def _applied(config: dict, repo: Path, target: str, *names: str) -> Path:
    """Apply ``names`` to ``target``; the state file, its mtime set an hour back."""
    result = _sim(repo, "apply", "--yes", "--no-seed", "--target", target, *names)
    assert result.exit_code == 0, result.output
    state = _state(config, repo, target)
    earlier = state.stat().st_mtime - 3600
    os.utime(state, (earlier, earlier))
    return state


@pytest.mark.parametrize("verb", ["list", "status", "reset"])
def test_a_state_file_of_an_older_osprey_is_refused_with_the_line_to_change(
    lifecycle_repo: Path, verb: str
) -> None:
    config = _deployment(lifecycle_repo, ONE_INSTANCE)
    state = _state(config, lifecycle_repo, "va")
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text("anchor=2026-01-01T00:00:00+00:00\nwarm\n", encoding="utf-8")
    mark = state.stat().st_mtime_ns

    result = _sim(lifecycle_repo, verb)

    assert result.exit_code == 1
    said = " ".join(result.output.split())
    assert "The active scenarios cannot be read" in said
    assert "write `applied_at=2026-01-01T00:00:00+00:00` in its place" in said
    assert state.stat().st_mtime_ns == mark


def test_apply_replaces_a_state_file_of_an_older_osprey(lifecycle_repo: Path) -> None:
    config = _deployment(lifecycle_repo, ONE_INSTANCE)
    state = _state(config, lifecycle_repo, "va")
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text("anchor=2026-01-01T00:00:00+00:00\nwarm\n", encoding="utf-8")

    result = _sim(lifecycle_repo, "apply", "--yes", "--no-seed", "cold")

    assert result.exit_code == 0, result.output
    assert state.read_text(encoding="utf-8").startswith("applied_at=")


def test_a_start_refuses_a_state_file_of_an_older_osprey(tmp_path: Path) -> None:
    from osprey.deployment.container_lifecycle import _refuse_retired_scenario_state

    _refuse_retired_scenario_state({}, tmp_path)
    state = _state({}, tmp_path, "standin")
    state.parent.mkdir(parents=True)
    state.write_text("anchor=2026-01-01T00:00:00+00:00\nwarm\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="write `applied_at=") as refused:
        _refuse_retired_scenario_state({}, tmp_path)
    assert str(state) in str(refused.value)


def test_a_restart_refuses_a_state_file_of_an_older_osprey_before_it_stops_anything(
    lifecycle_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osprey.deployment import container_lifecycle

    reached: list[str] = []
    for step in ("down_deployment", "_start_as_built"):
        monkeypatch.setattr(container_lifecycle, step, lambda *_a, **_k: reached.append("touched"))
    config = _deployment(lifecycle_repo, ONE_INSTANCE)
    state = _state(config, lifecycle_repo, "va")
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text("anchor=2026-01-01T00:00:00+00:00\nwarm\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="write `applied_at="):
        container_lifecycle.restart_deployment(lifecycle_repo)
    assert reached == []


def test_reset_moves_the_mtime_and_writes_nothing_into_the_file(lifecycle_repo: Path) -> None:
    config = _deployment(lifecycle_repo, ONE_INSTANCE)
    state = _applied(config, lifecycle_repo, "va", "warm")
    text, mark, inode = state.read_text(), state.stat().st_mtime_ns, state.stat().st_ino

    result = _sim(lifecycle_repo, "reset")

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[:2] == [
        "✓ Reset: nominal, warm",
        "  (every model rebuilt at the active scenarios and every client write dropped; "
        "nothing stored was touched)",
    ]
    assert state.read_text() == text
    assert text.startswith("applied_at=")
    assert state.stat().st_mtime_ns > mark
    # The same file, not a copy renamed over it: an apply landing during the
    # reset is never replaced by the set the reset read.
    assert state.stat().st_ino == inode


def test_reset_names_the_instance_and_leaves_the_other_alone(lifecycle_repo: Path) -> None:
    config = _deployment(lifecycle_repo, TWO_INSTANCES)
    va = _applied(config, lifecycle_repo, "va", "warm")
    standin = _applied(config, lifecycle_repo, "standin", "cold")
    va_mark, standin_mark = va.stat().st_mtime_ns, standin.stat().st_mtime_ns

    result = _sim(lifecycle_repo, "reset", "--target", "standin")

    assert result.exit_code == 0, result.output
    assert "✓ Reset on standin: nominal, cold" in result.output.splitlines()
    assert standin.stat().st_mtime_ns > standin_mark
    assert va.stat().st_mtime_ns == va_mark


def test_reset_of_a_target_no_set_was_applied_to_is_refused(lifecycle_repo: Path) -> None:
    config = _deployment(lifecycle_repo, ONE_INSTANCE)

    result = _sim(lifecycle_repo, "reset")

    assert result.exit_code == 1, result.output
    assert "No scenario set was ever applied to va" in result.output
    assert "osprey sim apply" in result.output
    assert not _state(config, lifecycle_repo, "va").exists()


def test_reset_of_the_standin_where_none_runs_is_refused(lifecycle_repo: Path) -> None:
    _deployment(lifecycle_repo, ONE_INSTANCE)

    result = _sim(lifecycle_repo, "reset", "--target", "standin")

    assert result.exit_code == 1, result.output
    assert "runs no stand-in" in result.output


def test_on_a_shared_render_reset_says_both_instances_follow_the_set(
    lifecycle_repo: Path,
) -> None:
    config = _deployment(lifecycle_repo, SHARED_RENDER)
    compose = lifecycle_repo / "build" / "services" / "virtual_accelerator" / "docker-compose.yml"
    compose.parent.mkdir(parents=True, exist_ok=True)
    compose.write_text(
        yaml.safe_dump(
            {
                "services": {
                    "standin": {
                        "environment": {"VA_INSTANCE": "standin"},
                        "volumes": ["./var/agent_data/simulation:/state/simulation:ro"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert _sim(lifecycle_repo, "apply", "--yes", "--no-seed", "warm").exit_code == 0

    result = _sim(lifecycle_repo, "reset")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert "✓ Reset: nominal, warm" in lines
    assert any("both simulator targets follow this set" in line for line in lines)
    assert _state(config, lifecycle_repo, "va").is_file()


def test_a_reset_on_a_file_system_that_keeps_whole_seconds_still_moves_the_mtime(
    lifecycle_repo: Path,
) -> None:
    from osprey.simulation.apply import reset_target

    config = _deployment(lifecycle_repo, ONE_INSTANCE)
    state = _applied(config, lifecycle_repo, "va", "warm")
    later = state.stat().st_mtime + 3600 * 2
    os.utime(state, (later, later))
    mark = state.stat().st_mtime_ns

    assert reset_target(config, lifecycle_repo, "va") == ["nominal", "warm"]
    assert state.stat().st_mtime_ns > mark
