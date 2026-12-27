"""The largest change per write a knob ends up with, and which environments travel by it."""

from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from osprey_connectors.v2.limits import LimitsVerdict
from osprey_optimizer.environments import limits_state
from osprey_optimizer.environments.connector_env import ConnectorEnvironment, travels
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.services import plugin_registry
from osprey_optimizer.services.plugin_registry import EnvironmentRegistry


def _spec(**max_steps: float) -> EnvironmentFile:
    """Knobs K1 and K2, each with the largest change per write given for it, if any."""
    return EnvironmentFile.model_validate(
        {
            "name": "orbit",
            "variables": {
                name: {
                    "setpoint": f"{name}:SP",
                    "min": -10,
                    "max": 10,
                    "step_size": 0.01,
                    **({"max_step": max_steps[name]} if name in max_steps else {}),
                }
                for name in ("K1", "K2")
            },
            "observables": {"obj": {"channel": "OBJ"}},
        }
    )


def _steps(env: Any) -> dict[str, float | None]:
    return {name: v.max_step for name, v in env.variables.items()}


@pytest.fixture
def limits(monkeypatch):
    """The largest step the limits state, by channel; and the targets they were asked for."""
    told: dict[str, float] = {}
    asked: list[str] = []

    def channel_limits(channels, *, target):
        asked.append(target)
        return {
            channel: LimitsVerdict(state="known", writable=True, largest_step=told[channel])
            if channel in told
            else LimitsVerdict(state="none")
            for channel in channels
        }

    monkeypatch.setattr(limits_state, "channel_limits", channel_limits)
    return told, asked


# -- the effective value ----------------------------------------------------------


@pytest.mark.parametrize(
    ("own", "limit", "effective"),
    [
        pytest.param(None, None, None, id="neither"),
        pytest.param(0.5, None, 0.5, id="environment_only"),
        pytest.param(None, 0.5, 0.5, id="limits_only"),
        pytest.param(0.5, 2.0, 0.5, id="both_environment_smaller"),
        pytest.param(2.0, 0.5, 0.5, id="both_limits_smaller"),
    ],
)
def test_the_smaller_of_the_two_sources_applies(limits, own, limit, effective):
    told, asked = limits
    if limit is not None:
        told["K1:SP"] = limit
    spec = _spec() if own is None else _spec(K1=own)
    env = ConnectorEnvironment({"spec": spec, "control_target": "live"})
    assert _steps(env) == {"K1": effective, "K2": None}
    assert asked == ["live"]


def test_without_a_target_a_knob_keeps_the_environments_value(limits):
    told, asked = limits
    told["K1:SP"] = 0.1
    env = ConnectorEnvironment({"spec": _spec(K1=0.5)})
    assert _steps(env) == {"K1": 0.5, "K2": None}
    assert asked == []


def test_given_values_are_used_as_they_are_and_the_limits_are_not_asked(limits):
    told, asked = limits
    told.update({"K1:SP": 0.1, "K2:SP": 0.1})
    env = ConnectorEnvironment(
        {"spec": _spec(K1=0.5, K2=0.5), "control_target": "va"}, max_steps={"K1": 3.0, "K2": None}
    )
    assert _steps(env) == {"K1": 3.0, "K2": None}
    assert asked == []


def test_a_knob_the_given_values_leave_out_has_none():
    env = ConnectorEnvironment(
        {"spec": _spec(K1=0.5, K2=0.5), "control_target": "va"}, max_steps={"K1": 3.0}
    )
    assert _steps(env) == {"K1": 3.0, "K2": None}


def test_a_given_value_for_an_unknown_knob_is_refused():
    with pytest.raises(ValueError, match="K9"):
        ConnectorEnvironment({"spec": _spec()}, max_steps={"K9": 1.0})


@pytest.mark.parametrize("max_steps", [None, {"K1": 3.0}, {"K1": None, "K2": None}])
def test_a_readonly_environment_has_no_largest_change(limits, max_steps):
    told, asked = limits
    told["K1:SP"] = 0.1
    config = {"spec": _spec(K1=0.5), "control_target": "va", "execution_mode": "readonly"}
    env = ConnectorEnvironment(config, max_steps=max_steps)
    assert _steps(env) == {"K1": None, "K2": None}
    assert asked == []


def test_the_spec_keeps_its_own_value(limits):
    limits[0]["K1:SP"] = 0.1
    spec = _spec(K1=0.5)
    ConnectorEnvironment({"spec": spec, "control_target": "va"})
    assert spec.variables["K1"].max_step == 0.5


# -- which environments travel ----------------------------------------------------


class _Plugin(ConnectorEnvironment):
    """A plugin that inherits all it does from the core's environment."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__({**config, "spec": _spec(K1=0.5)})


@pytest.fixture
def registry(tmp_path, monkeypatch) -> EnvironmentRegistry:
    """The plugin ``plug`` and the environment file ``orbit``."""
    path = tmp_path / "envs"
    path.mkdir()
    content = _spec(K1=0.5).model_dump(mode="json", exclude_unset=True)
    (path / "orbit.yml").write_text(yaml.safe_dump(content))
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(path))
    entry = SimpleNamespace(name="plug", load=lambda: _Plugin, dist=None)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [entry])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
    EnvironmentRegistry.reset()
    yield EnvironmentRegistry()
    EnvironmentRegistry.reset()


def test_the_cores_own_environments_travel(registry):
    assert travels(ConnectorEnvironment({"spec": _spec()}))
    assert travels(registry.load_environment("orbit", {}))


def test_a_plugin_does_not_travel_even_when_it_subclasses_the_core(registry):
    env = registry.load_environment("plug", {})
    assert isinstance(env, ConnectorEnvironment)
    assert not travels(env)


def test_anything_else_does_not_travel():
    assert not travels(SimpleNamespace(travels=True))


# -- granted ranges ---------------------------------------------------------------


def test_the_granted_ranges_are_kept_as_given():
    env = ConnectorEnvironment({"spec": _spec()})
    assert env._held_ranges == {}
    ranges = {"K1": (-1.0, 1.0), "K2": (0.3, 0.3)}
    env.hold_to(ranges)
    ranges["K1"] = (-9.0, 9.0)
    assert env._held_ranges == {"K1": (-1.0, 1.0), "K2": (0.3, 0.3)}


def test_a_range_for_an_unknown_knob_is_refused():
    env = ConnectorEnvironment({"spec": _spec()})
    with pytest.raises(ValueError, match="K9"):
        env.hold_to({"K9": (0.0, 1.0)})
    assert env._held_ranges == {}
