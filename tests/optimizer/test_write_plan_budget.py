"""How many writes a run asks for, and how many one authorization may hold."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors import write_authorization as wa
from osprey_connectors.v2.limits import LimitsVerdict
from osprey_optimizer.environments import limits_state
from osprey_optimizer.environments.connector_env import ConnectorEnvironment
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.models.config import OptimizationConfig, VariableOverride
from osprey_optimizer.models.protocols import PVReading
from osprey_optimizer.services import draft_resolution
from osprey_optimizer.services.draft_resolution import resolve_draft_config
from osprey_optimizer.services.write_authorization import (
    LEDGER_BUDGET_BYTES,
    WritePlan,
    most_writes,
    write_plan,
    writes_refusal,
)

KNOBS = ("K1", "K2", "K3")
SPEC = EnvironmentFile.model_validate(
    {
        "name": "orbit",
        "variables": {
            name: {"setpoint": f"{name}:SP", "min": -10, "max": 10, "step_size": 0.01}
            for name in KNOBS
        },
        "observables": {"obj": {"channel": "OBJ"}},
    }
)


class _Machine:
    """Every setpoint stands at zero; nothing may be written."""

    def read_many(self, channels):
        return {channel: PVReading(value=0.0) for channel in channels}


class _Plugin(ConnectorEnvironment):
    """An environment of a plugin: it moves its knobs itself, so it does not travel."""


def _env(kind: type[ConnectorEnvironment] = ConnectorEnvironment, **max_steps: float) -> Any:
    return kind(
        {"spec": SPEC, "control_target": "va"},
        max_steps=max_steps,
        interface_factory=lambda *_: _Machine(),
    )


@pytest.fixture(autouse=True)
def no_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        limits_state,
        "channel_limits",
        lambda channels, *, target: dict.fromkeys(channels, LimitsVerdict(state="none")),
    )


def _plan(env: Any, windows: dict[str, tuple[float, float]], **asked: Any) -> WritePlan:
    return write_plan(
        env, windows, **{"target": "va", "evaluations": 7, "on_complete": "apply_best"} | asked
    )


# -- what a run asks for ------------------------------------------------------------


@pytest.mark.parametrize(
    ("on_complete", "moves"),
    [
        pytest.param("apply_best", 8, id="apply_best"),
        pytest.param("restore", 8, id="restore"),
        pytest.param("hold", 7, id="hold"),
    ],
)
def test_every_move_is_paid_for_at_its_worst_case(on_complete: str, moves: int) -> None:
    """K1 crosses 4 in changes of at most 0.99: five, and one for rounding. K2 needs fewer."""
    env = _env(K1=1.0, K2=2.0)
    plan = _plan(env, {"K1": (-2.0, 2.0), "K2": (0.0, 1.0)}, on_complete=on_complete)
    assert plan.steps == moves * 6
    assert replace(plan, evaluations=plan.evaluations - 2).steps == (moves - 2) * 6


@pytest.mark.parametrize(
    "env",
    [
        pytest.param(_env(), id="no_largest_change"),
        pytest.param(_env(K3=0.1), id="only_on_a_knob_the_run_leaves_alone"),
        pytest.param(_env(_Plugin, K1=1.0), id="plugin"),
    ],
)
def test_a_run_that_does_not_travel_asks_for_one_write_per_move(env: Any) -> None:
    assert _plan(env, {"K1": (-2.0, 2.0), "K2": (0.0, 1.0)}).steps == 8


def test_a_held_knob_adds_no_write() -> None:
    env = _env(K1=1.0, K2=0.001)
    held = _plan(env, {"K1": (-2.0, 2.0)}, fixed={"K2": 5.0})
    assert held.steps == _plan(env, {"K1": (-2.0, 2.0)}).steps


# -- how many writes one authorization may hold -------------------------------------


def _channels(count: int, name: str = "SR01C___QF1____AC{:02d}") -> list[str]:
    return [name.format(i) for i in range(count)]


@pytest.mark.parametrize(
    "channels",
    [
        pytest.param(_channels(1), id="1"),
        pytest.param(_channels(10), id="10"),
        pytest.param(_channels(50), id="50"),
        # The file escapes these: each takes six bytes, not one character.
        pytest.param(_channels(10, "MAGNET:ÄÖÜ:{}"), id="escaped"),
    ],
)
def test_the_ledger_of_the_most_writes_is_one_the_connector_still_reads(
    tmp_path: Path, channels: list[str]
) -> None:
    writes = most_writes(channels)
    path = tmp_path / "ledger.json"
    wa._write_json(
        path,
        wa.Ledger(
            authorization="a" * 32,
            holder_pid=4_194_304,
            holder_start="123456789",
            pid_ns="pid:[4026531836]",
            lease_until_ns=1_800_000_000_000_000_000,
            steps=tuple(
                wa.LedgerStep(n=n, at_ns=1_800_000_000_000_000_000, channels=tuple(channels))
                for n in range(1, writes + 1)
            ),
        ).to_payload(),
    )
    size = path.stat().st_size
    assert size <= LEDGER_BUDGET_BYTES
    assert 2 * LEDGER_BUDGET_BYTES <= wa._LEDGER_READ_LIMIT
    assert len(wa._parse_ledger(wa._read_no_follow(path, wa._LEDGER_READ_LIMIT)).steps) == writes
    # No needless refusal either: the ledger is what holds these counts down.
    assert writes < wa.MAX_STEPS
    assert size > 0.98 * LEDGER_BUDGET_BYTES


def test_the_connectors_step_ceiling_holds_when_it_is_the_smaller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wa, "MAX_STEPS", 12)
    assert most_writes(["K1:SP"]) == 12
    assert writes_refusal(12, ["K1:SP"]) is None
    refusal = writes_refusal(13, ["K1:SP"])
    assert refusal is not None
    assert "13 writes" in refusal and "at most 12" in refusal


# -- what a draft records -----------------------------------------------------------


def _draft(env: Any, **fields: Any) -> OptimizationConfig:
    """A draft with a window of width 1 on K1 and K2, resolved in *env*."""
    config = OptimizationConfig(
        **{
            "environment_name": "orbit",
            "control_target": "va",
            "objective_name": "obj",
            "n_iterations": 4,
            "variables": ["K1", "K2"],
            "variable_overrides": {
                name: VariableOverride(min=-0.5, max=0.5) for name in ("K1", "K2")
            },
        }
        | fields
    )
    resolve_draft_config(config, env)
    return config


def _asked(env: Any, config: OptimizationConfig, evaluations: int) -> int:
    """The steps the run of *config* asks for, from what the draft resolved."""
    windows = {n: (o.min, o.max) for n, o in (config.variable_overrides or {}).items()}
    held = config.held_variables
    return _plan(
        env, windows, evaluations=evaluations, on_complete=config.on_complete, fixed=held
    ).steps


@pytest.mark.parametrize("sent", [{}, {"max_steps": {"K1": 99.0, "x": None}, "writes": 1}])
def test_a_draft_records_the_largest_changes_and_the_writes_the_run_will_ask_for(
    sent: dict[str, Any],
) -> None:
    env = _env(K1=1.0, K3=2.0)
    config = _draft(env, **sent)
    assert config.max_steps == {"K1": 1.0, "K2": None}
    # A move of K1 across its window takes two changes, and one more for rounding.
    assert config.writes == (1 + 4 + 1) * 3
    assert config.writes == _asked(env, config, evaluations=5)


def test_a_draft_records_the_largest_change_of_a_held_knob(monkeypatch) -> None:
    env = _env(K1=1.0, K3=2.0)
    monkeypatch.setattr(
        draft_resolution, "model_knobs", lambda config, active, variables: {"K3": variables["K3"]}
    )
    config = _draft(env)
    assert config.max_steps == {"K1": 1.0, "K2": None, "K3": 2.0}
    assert config.writes == _asked(env, config, evaluations=5) == 18


def test_a_plugins_draft_counts_one_write_per_move() -> None:
    config = _draft(_env(_Plugin, K1=1.0))
    assert config.max_steps == {"K1": 1.0, "K2": None}
    assert config.writes == 6


def test_a_readonly_draft_records_no_largest_change_and_no_write(monkeypatch) -> None:
    monkeypatch.setattr(wa, "MAX_STEPS", 0)  # and none is held against it
    config = _draft(
        _env(_Plugin, K1=1.0), execution_mode="readonly", max_steps={"K1": 1.0}, writes=9
    )
    assert config.max_steps == {"K1": None, "K2": None}
    assert config.writes == 0


def test_a_draft_past_the_ceiling_is_refused_with_both_numbers(monkeypatch) -> None:
    monkeypatch.setattr(wa, "MAX_STEPS", 18)
    assert _draft(_env(K1=1.0)).writes == 18
    with pytest.raises(ValueError, match=r"21 writes; .* at most 18\b"):
        _draft(_env(K1=1.0), n_iterations=5)


def test_the_ceiling_counts_the_channel_of_a_held_knob(monkeypatch) -> None:
    asked: list[list[str]] = []
    monkeypatch.setattr(
        draft_resolution, "writes_refusal", lambda writes, channels: asked.append(sorted(channels))
    )
    monkeypatch.setattr(
        draft_resolution, "model_knobs", lambda config, active, variables: {"K3": variables["K3"]}
    )
    _draft(_env())
    assert asked == [["K1:SP", "K2:SP", "K3:SP"]]


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({}, 1, id="random"),
        pytest.param({"n_initial_samples": 4}, 4, id="given"),
        pytest.param({"algorithm": "expected_improvement"}, 3, id="bayesian"),
        pytest.param({"algorithm": "baxus", "variables": ["K1"]}, 2, id="bayesian_one_knob"),
        pytest.param({"algorithm": "expected_improvement", "model_file": "m"}, 1, id="model"),
        pytest.param({"algorithm": "random", "model_file": "m"}, 1, id="model_not_used"),
        pytest.param(
            {"algorithm": "expected_improvement", "model_file": "m", "n_initial_samples": 3},
            3,
            id="model_and_given",
        ),
    ],
)
def test_the_count_of_initial_evaluations(fields: dict[str, Any], expected: int) -> None:
    config = OptimizationConfig(**{"variables": ["K1", "K2"]} | fields)
    assert config.initial_evaluations() == expected
