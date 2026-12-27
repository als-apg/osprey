"""What the deployment's limits say about an environment, from a config and a limits file."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_optimizer.environments.connector_env import ConnectorEnvironment
from osprey_optimizer.environments.limits_state import (
    channel_limits,
    channel_states,
    limits_refusals,
    range_refusals,
)
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.protocols import PVReading, VariableMetadata
from osprey_optimizer.services.draft_resolution import resolve_draft_config

LIMITS = {
    "K:SP": {"writable": True, "min_value": -5.0, "max_value": 5.0, "max_step": 1.0},
    "LOCKED:SP": {"writable": False, "min_value": -5.0, "max_value": 5.0},
    "MODE:SP": {"writable": True},
}


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Writes the service's own config, and the limits file it names."""

    def make(
        *,
        limits: object = LIMITS,
        mode: str = "optional",
        enabled: bool = True,
        writes: str = "allowed",
        connector: dict[str, Any] | None = None,
    ) -> Path:
        limits_file = tmp_path / "channel_limits.json"
        limits_file.write_text(limits if isinstance(limits, str) else json.dumps(limits))
        checking = {"enabled": enabled, "mode": mode, "database_path": limits_file.name}
        section = {
            "type": "epics",
            "writes": writes,
            "limits_checking": checking,
            "connector": {"epics": {}, "virtual_accelerator": {}, **(connector or {})},
        }
        config = tmp_path / "config.yml"
        config.write_text(yaml.safe_dump({"control_system": section}))
        monkeypatch.setenv("CONFIG_FILE", str(config))
        return limits_file

    return make


def _knob(channel: str = "K:SP", low: float = -5.0, high: float = 5.0) -> VariableMetadata:
    return VariableMetadata(
        min_value=low, max_value=high, setpoint_pv=channel, readback_pv=channel.replace("SP", "RB")
    )


def _limits_of(*knobs: VariableMetadata, target: str = "live") -> dict[str, Any]:
    return channel_limits([knob.setpoint_pv for knob in knobs], target=target)


# -- the states ----------------------------------------------------------------------


@pytest.mark.parametrize("writes", ["allowed", "never"])
@pytest.mark.parametrize(
    ("channel", "mode", "state"),
    [
        pytest.param("K:SP", "optional", "known", id="known"),
        pytest.param("K:SP.VAL", "exclusive", "known", id="known_by_the_records_value_field"),
        pytest.param("OTHER:SP", "optional", "none", id="none"),
        pytest.param("OTHER:SP", "exclusive", "refused", id="refused"),
    ],
)
def test_a_channel_has_the_state_the_limits_file_gives_it(
    deployment, writes, channel, mode, state
) -> None:
    """The same with the service's writes off: the state is told, not left out."""
    deployment(mode=mode, writes=writes)
    verdict = channel_limits([channel], target="live")[channel]
    assert verdict.state == state
    if state == "known":
        assert (verdict.low, verdict.high, verdict.largest_step) == (-5.0, 5.0, 1.0)
    assert (verdict.reason is None) == (state != "refused")


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("writes", ["allowed", "never"])
def test_a_limits_file_that_cannot_be_read_is_never_none_known(deployment, writes, enabled) -> None:
    deployment(limits="{ not json", writes=writes, enabled=enabled)
    verdict = channel_limits(["K:SP"], target="live")["K:SP"]
    assert verdict.state == "unreadable"
    assert verdict.reason


@pytest.mark.parametrize("content", [None, "control_system: ["])
def test_a_config_that_cannot_be_loaded_makes_every_channel_unreadable(
    tmp_path, monkeypatch, content
) -> None:
    config = tmp_path / "config.yml"
    if content is not None:
        config.write_text(content)
    monkeypatch.setenv("CONFIG_FILE", str(config))
    verdicts = channel_limits(["K:SP", "OTHER:SP"], target="live")
    assert [verdict.state for verdict in verdicts.values()] == ["unreadable", "unreadable"]


def test_each_target_is_told_by_its_own_mode(deployment) -> None:
    deployment(
        mode="exclusive",
        connector={
            "virtual_accelerator": {"limits_checking": {"enabled": True, "mode": "optional"}}
        },
    )
    knobs = {"x": _knob("OTHER:SP")}
    live, va = (_limits_of(*knobs.values(), target=target) for target in ("live", "va"))
    assert (live["OTHER:SP"].state, va["OTHER:SP"].state) == ("refused", "none")
    assert len(limits_refusals(knobs, target="live")) == 1
    assert limits_refusals(knobs, target="va") == []


def test_a_change_to_the_limits_file_is_seen_at_the_next_call(deployment) -> None:
    limits_file = deployment()
    assert channel_limits(["K:SP"], target="live")["K:SP"].high == 5.0
    limits_file.write_text(json.dumps({"K:SP": {**LIMITS["K:SP"], "max_value": 2.0}}))
    assert channel_limits(["K:SP"], target="live")["K:SP"].high == 2.0


SPEC = EnvironmentFile.model_validate(
    {
        "name": "wide",
        "variables": {
            "k": {"setpoint": "K:SP", "readback": "K:RB", "min": -50, "max": 50, "step_size": 1},
            "locked": {"setpoint": "LOCKED:SP", "min": -5, "max": 5, "step_size": 1},
        },
        "observables": {
            "orbit": {"reduce": "rms", "channels": ["BPM{1..2}:X"]},
            "k_now": {"channel": "K:SP"},
            "loss": {"channel": "LOSS"},
        },
    }
)


def test_limits_do_not_apply_to_a_channel_that_is_only_read(deployment) -> None:
    """A measurement has no verdict, unless a knob writes the same channel."""
    deployment(mode="exclusive")
    states = channel_states(SPEC.variable_metadata(), SPEC.observable_metadata(), target="live")
    told = {channel: verdict and verdict.state for channel, verdict in states.items()}
    assert told == {
        "K:SP": "known",
        "LOCKED:SP": "known",
        "K:RB": None,
        "BPM1:X": None,
        "BPM2:X": None,
        "LOSS": None,
    }


# -- the comparison ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "refused_with"),
    [
        pytest.param({"min_value": -10.0, "max_value": 10.0}, None, id="inside"),
        pytest.param({"min_value": -5.0, "max_value": 5.0}, None, id="equal"),
        pytest.param({"min_value": -4.0, "max_value": 10.0}, "-4.0 to 10.0", id="below"),
        pytest.param({"min_value": -10.0, "max_value": 4.0}, "-10.0 to 4.0", id="above"),
        pytest.param({"min_value": 20.0, "max_value": 30.0}, "20.0 to 30.0", id="apart"),
        pytest.param({"max_value": 5.0}, None, id="upper_only_inside"),
        pytest.param({"max_value": 4.0}, "at most 4.0", id="upper_only_above"),
        pytest.param({"min_value": -5.0}, None, id="lower_only_inside"),
        pytest.param({"min_value": -4.0}, "at least -4.0", id="lower_only_below"),
    ],
)
def test_a_range_beyond_a_known_limit_is_refused_and_not_changed(
    deployment, entry, refused_with
) -> None:
    deployment(limits={"K:SP": {"writable": True, **entry}})
    knobs = {"k": _knob()}
    refusals = range_refusals(knobs, _limits_of(*knobs.values()))
    assert knobs == {"k": _knob()}
    if refused_with is None:
        assert refusals == []
        return
    [refusal] = refusals
    for part in ("knob 'k':", "K:SP", "-5.0 to 5.0", refused_with):
        assert part in refusal


def test_limits_bind_with_checking_switched_off(deployment) -> None:
    deployment(enabled=False)
    knobs = {"k": _knob(high=6.0), "other": _knob("OTHER:SP", high=6.0)}
    [refusal] = range_refusals(knobs, _limits_of(*knobs.values()))
    assert refusal.startswith("knob 'k':")


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param({}, id="no_number"),
        pytest.param({"max_step": 1.0}, id="only_a_largest_step"),
        pytest.param({"min_value": float("-inf"), "max_value": float("inf")}, id="open_both_sides"),
    ],
)
def test_a_channel_listed_without_a_low_or_high_limit_cannot_be_a_knob(deployment, entry) -> None:
    """The write approval refuses such a channel, so a run on it could never write."""
    deployment(limits={"MODE:SP": {"writable": True, **entry}})
    knobs = {"mode": _knob("MODE:SP")}
    [refusal] = range_refusals(knobs, _limits_of(*knobs.values()))
    assert "MODE:SP" in refusal
    assert "cannot be a knob" in refusal


@pytest.mark.parametrize(
    ("channel", "deployed"),
    [
        pytest.param("LOCKED:SP", {}, id="not_writable"),
        pytest.param("OTHER:SP", {"mode": "exclusive"}, id="refused"),
        pytest.param("K:SP", {"limits": "{ not json"}, id="unreadable"),
    ],
)
def test_a_knob_no_write_goes_to_refuses_the_run_and_not_the_range(
    deployment, channel, deployed
) -> None:
    deployment(**deployed)
    knobs = {"x": _knob(channel)}
    limits = _limits_of(*knobs.values())
    assert range_refusals(knobs, limits) == []
    [refusal] = limits_refusals(knobs, target="live")
    assert channel in refusal
    assert limits[channel].reason in refusal


def test_every_refusal_of_a_run_is_returned(deployment) -> None:
    deployment(mode="exclusive")
    knobs = {"k": _knob(high=9.0), "locked": _knob("LOCKED:SP", high=9.0), "o": _knob("OTHER:SP")}
    refusals = limits_refusals(knobs, target="live")
    named = [refusal.split(":")[0] for refusal in refusals]
    assert named == ["knob 'k'", "knob 'locked'", "knob 'locked'", "knob 'o'"]


# -- an environment file under limits --------------------------------------------------


class _Machine:
    """Reads only: any write fails the test."""

    def read_many(self, channel_names: list[str]) -> dict[str, PVReading]:
        return {channel: PVReading(value=0.0) for channel in channel_names}

    def set_values(self, channel_inputs: dict[str, float]) -> None:
        raise AssertionError(f"a write was made: {channel_inputs}")


@pytest.mark.parametrize("limits", [LIMITS, "{ not json"], ids=["read", "unreadable"])
def test_an_environment_its_limits_refuse_still_loads_with_its_own_ranges(
    deployment, limits
) -> None:
    deployment(limits=limits, writes="never")
    env = ConnectorEnvironment(
        {"spec": SPEC, "control_target": "live"}, interface_factory=lambda *_: _Machine()
    )
    ranges = {name: (v.min_value, v.max_value) for name, v in env.variables.items()}
    assert ranges == {"k": (-50.0, 50.0), "locked": (-5.0, 5.0)}
    assert env.get_setpoints(["k"])["k"].value == 0.0


def test_a_readonly_draft_is_not_refused_over_limits_with_the_writes_off(deployment) -> None:
    """The window is wider than the limits and the largest step, one knob is not writable:
    none of it holds a draft that writes nothing."""
    deployment(writes="never")
    env = ConnectorEnvironment(
        {"spec": SPEC, "control_target": "live", "execution_mode": "readonly"},
        interface_factory=lambda *_: _Machine(),
    )
    config = OptimizationConfig(
        environment_name="wide",
        control_target="live",
        execution_mode="readonly",
        objective_name="orbit",
    )
    resolve_draft_config(config, env)
    config.require_resolved()
    assert config.variables == ["k", "locked"]
    states = channel_limits(["K:SP", "LOCKED:SP"], target="live")
    assert [(v.state, v.low, v.high) for v in states.values()] == [("known", -5.0, 5.0)] * 2
