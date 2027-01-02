"""ConnectorEnvironment against a recording fake interface: no control system needed."""

import math

import pytest

from osprey_connectors.v2.limits import LimitsVerdict
from osprey_optimizer.environments import limits_state
from osprey_optimizer.environments.connector_env import ConnectorEnvironment, reduce_values
from osprey_optimizer.environments.interface import pool_section
from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.models.config import OptimizationConfig, VariableOverride
from osprey_optimizer.models.exceptions import (
    CancellationError,
    EvaluationError,
    InterfaceError,
    ObservableNotFoundError,
    VariableOutOfBoundsError,
)
from osprey_optimizer.models.exceptions import ConnectionError as OptimizerConnectionError
from osprey_optimizer.models.protocols import PVReading
from osprey_optimizer.services.draft_resolution import resolve_draft_config


class FakeInterface:
    """Channels in a dict; a write sets the setpoint and (unless stuck) its readback."""

    def __init__(self, values: dict[str, float], readback_of: dict[str, str] | None = None):
        self.values = dict(values)
        self.readback_of = readback_of or {}
        self.stuck: set[str] = set()
        self.writes: list[dict[str, float]] = []

    def read_one(self, channel):
        if channel not in self.values:
            raise OptimizerConnectionError(f"Read failed for {channel}")
        return PVReading(value=self.values[channel])

    def read_many(self, channel_names):
        return {
            c: PVReading(value=self.values[c])
            if c in self.values
            else PVReading(value=None, connected=False)
            for c in channel_names
        }

    def set_values(self, channel_inputs):
        self.writes.append(dict(channel_inputs))
        for channel, value in channel_inputs.items():
            self.values[channel] = value
            rb = self.readback_of.get(channel)
            if rb is not None and rb not in self.stuck:
                self.values[rb] = value
        return dict(channel_inputs)

    def check_connection(self, pv_name=None):
        return None if pv_name is None else pv_name in self.values


SPEC = EnvironmentFile.model_validate(
    {
        "name": "orbit",
        "variables": {
            "VCM1": {
                "setpoint": "VCM1:SP",
                "readback": "VCM1:RB",
                "min": -12,
                "max": 12,
                "step_size": 0.01,
            },
            "VCM2": {
                "setpoint": "VCM2:SP",
                "readback": "VCM2:RB",
                "min": -12,
                "max": 12,
                "step_size": 0.01,
            },
        },
        "observables": {
            "rms_y": {
                "reduce": "rms",
                "channels": ["BPM{1..3}:Y"],
                "direction": "MINIMIZE",
                "units": "m",
            },
            "max_y": {"reduce": "max", "channels": ["BPM{1..3}:Y"]},
            "bpm1": {"channel": "BPM1:Y", "selectable_as_objective": False},
        },
        "default_objective": "rms_y",
        "readback_timeout_seconds": 0.3,
    }
)


@pytest.fixture
def fake():
    return FakeInterface(
        {
            "VCM1:SP": 0.0,
            "VCM1:RB": 0.0,
            "VCM2:SP": 0.0,
            "VCM2:RB": 0.0,
            "BPM1:Y": 3.0,
            "BPM2:Y": -4.0,
            "BPM3:Y": 0.0,
        },
        readback_of={"VCM1:SP": "VCM1:RB", "VCM2:SP": "VCM2:RB"},
    )


def _env(fake, **config):
    seen = {}

    def factory(target, mode):
        seen["key"] = (target, mode)
        return fake

    env = ConnectorEnvironment(
        {"spec": SPEC, "control_target": "va", **config}, interface_factory=factory
    )
    return env, seen


def test_reductions():
    assert reduce_values("rms", [3.0, -4.0, 0.0]) == pytest.approx(math.sqrt(25 / 3))
    assert reduce_values("mean", [1.0, 2.0, 6.0]) == 3.0
    assert reduce_values("max", [1.0, 7.0, 2.0]) == 7.0


def test_metadata_needs_no_target():
    env = ConnectorEnvironment({"spec": SPEC})
    assert set(env.variables) == {"VCM1", "VCM2"}
    assert env.available_objectives == ["rms_y", "max_y"]
    assert env.default_objective == "rms_y"


def test_channel_access_without_a_target_is_refused():
    env = ConnectorEnvironment({"spec": SPEC})
    with pytest.raises(InterfaceError, match="control_target"):
        env.get_variables(["VCM1"])


def test_the_interface_is_built_for_the_named_target_and_mode(fake):
    env, seen = _env(fake, control_target="standin", execution_mode="readonly")
    env.get_variables(["VCM1"])
    assert seen["key"] == ("standin", "readonly")


def test_active_variables_subset(fake):
    env, _ = _env(fake, variables=["VCM2"])
    assert list(env.variables) == ["VCM2"]
    with pytest.raises(ValueError, match="Unknown variable"):
        _env(fake, variables=["NOPE"])


def test_evaluate_writes_setpoints_and_reduces_observables(fake):
    env, _ = _env(fake)
    out = env.evaluate({"VCM1": 1.5}, ["rms_y", "max_y", "bpm1"])
    assert fake.writes == [{"VCM1:SP": 1.5}]
    assert out["rms_y"].value == pytest.approx(math.sqrt(25 / 3))
    assert out["rms_y"].units == "m"
    assert out["max_y"].value == 3.0
    assert out["bpm1"].value == 3.0


def test_get_variables_reads_the_readback(fake):
    env, _ = _env(fake)
    fake.values["VCM1:RB"] = 0.42
    assert env.get_variables(["VCM1"])["VCM1"].value == 0.42


def test_get_setpoints_reads_the_setpoint_not_the_readback(fake):
    env, _ = _env(fake)
    fake.values["VCM1:SP"] = 1.0
    fake.values["VCM1:RB"] = 1.5  # a calibration offset
    assert env.get_setpoints(["VCM1"])["VCM1"].value == 1.0
    assert fake.writes == []


@pytest.mark.parametrize("value", [12.01, -12.5, float("nan"), float("inf")])
def test_out_of_bounds_or_non_finite_writes_are_refused_before_any_write(fake, value):
    env, _ = _env(fake)
    with pytest.raises(VariableOutOfBoundsError):
        env.set_variables({"VCM1": 1.0, "VCM2": value})
    assert fake.writes == []


def test_unknown_variable_write_is_refused(fake):
    env, _ = _env(fake)
    with pytest.raises(VariableOutOfBoundsError, match="Unknown"):
        env.set_variables({"NOPE": 1.0})
    assert fake.writes == []


def test_a_readback_that_never_agrees_fails_the_evaluation(fake):
    env, _ = _env(fake)
    fake.stuck.add("VCM1:RB")
    with pytest.raises(EvaluationError, match="VCM1"):
        env.set_variables({"VCM1": 2.0})


def test_readback_within_tolerance_is_accepted(fake):
    env, _ = _env(fake)
    fake.stuck.add("VCM1:RB")
    fake.values["VCM1:RB"] = 2.005  # within step_size 0.01
    env.set_variables({"VCM1": 2.0})


def test_an_unreadable_readback_fails_at_once_not_at_the_deadline(fake):
    env, _ = _env(fake)
    fake.stuck.add("VCM1:RB")
    del fake.values["VCM1:RB"]
    with pytest.raises(EvaluationError, match="VCM1:RB of VCM1:SP could not be read"):
        env.set_variables({"VCM1": 2.0})
    # One failed read, not polling until readback_timeout_seconds.
    assert fake.writes == [{"VCM1:SP": 2.0}]


def test_cancellation_is_checked_while_waiting_for_readbacks(fake):
    env, _ = _env(fake)
    fake.stuck.add("VCM1:RB")

    def cancel():
        raise CancellationError("cancelled")

    with pytest.raises(CancellationError):
        env.set_variables({"VCM1": 2.0}, check_cancellation=cancel)


def test_one_unreadable_channel_makes_the_reduction_unconnected(fake):
    env, _ = _env(fake)
    del fake.values["BPM2:Y"]
    reading = env.get_observables(["rms_y"])["rms_y"]
    assert reading.connected is False
    assert reading.value is None


def test_unknown_observable_is_refused(fake):
    env, _ = _env(fake)
    with pytest.raises(ObservableNotFoundError):
        env.get_observables(["nope"])


def test_pool_section_turns_fresh_reads_on_in_every_connector_block():
    section = {"type": "epics", "connector": {"epics": {"timeout": 5}, "virtual_accelerator": {}}}
    out = pool_section(section)
    assert out["connector"]["epics"] == {"timeout": 5, "fresh_reads": True}
    assert out["connector"]["virtual_accelerator"] == {"fresh_reads": True}
    assert "fresh_reads" not in section["connector"]["epics"]  # the caller's section is untouched


# -- channel limits --------------------------------------------------------------


@pytest.fixture
def limits(monkeypatch):
    """The verdicts the environment is told, by channel; and the targets it asked for."""
    told: dict[str, LimitsVerdict] = {}
    asked: list[str] = []

    def channel_limits(channels, *, target):
        asked.append(target)
        return {channel: told.get(channel, LimitsVerdict(state="none")) for channel in channels}

    monkeypatch.setattr(limits_state, "channel_limits", channel_limits)
    return told, asked


def _known(**stated):
    return LimitsVerdict(state="known", writable=True, **stated)


@pytest.mark.parametrize(
    "verdict",
    [
        pytest.param(_known(low=-5.0, high=5.0), id="narrower"),
        pytest.param(_known(low=20.0, high=30.0), id="apart"),
        pytest.param(LimitsVerdict(state="known", writable=False, reason="no"), id="not_writable"),
        pytest.param(LimitsVerdict(state="refused", reason="no"), id="refused"),
        pytest.param(LimitsVerdict(state="unreadable", reason="no"), id="unreadable"),
    ],
)
def test_limits_never_change_a_range_or_fail_a_load(fake, limits, verdict):
    limits[0]["VCM1:SP"] = verdict
    env, _ = _env(fake)
    assert env.variables == SPEC.variable_metadata()
    assert env.get_setpoints(["VCM1"])["VCM1"].value == 0.0


def test_the_largest_step_is_the_targets_and_carried_on_the_variable(fake, limits):
    told, asked = limits
    told["VCM1:SP"] = _known(largest_step=0.5)
    env, _ = _env(fake, control_target="live")
    assert asked == ["live"]
    assert env.variables["VCM1"].max_step == 0.5
    assert env.variables["VCM2"].max_step is None


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({}, id="no_target"),
        pytest.param({"control_target": "va", "execution_mode": "readonly"}, id="readonly"),
    ],
)
def test_an_environment_that_makes_no_write_asks_for_no_limits(limits, config):
    told, asked = limits
    told["VCM1:SP"] = _known(largest_step=0.5)
    env = ConnectorEnvironment({"spec": SPEC, **config})
    assert env.variables == SPEC.variable_metadata()
    assert asked == []


class _Plugin(ConnectorEnvironment):
    """A plugin's environment: it moves a variable in one write."""


@pytest.mark.parametrize(
    ("kind", "window", "refused"),
    [
        pytest.param(ConnectorEnvironment, 0.6, False, id="travels"),
        pytest.param(_Plugin, 0.5, False, id="plugin_window_equal_to_max_step"),
        pytest.param(_Plugin, 0.6, True, id="plugin_wider"),
    ],
)
def test_a_search_window_wider_than_max_step_is_refused_only_for_a_plugin(
    fake, limits, kind, window, refused
):
    limits[0]["VCM1:SP"] = _known(largest_step=0.5)
    env = kind({"spec": SPEC, "control_target": "va"}, interface_factory=lambda *_: fake)
    config = OptimizationConfig(
        environment_name="orbit",
        control_target="va",
        objective_name="rms_y",
        variables=["VCM1"],
        variable_overrides={"VCM1": VariableOverride(min=0.0, max=window)},
    )
    if refused:
        with pytest.raises(ValueError, match=r"wider than the largest change .*VCM1:SP, 0\.5\."):
            resolve_draft_config(config, env)
    else:
        resolve_draft_config(config, env)
        assert config.variable_overrides is not None
        assert config.variable_overrides["VCM1"].max == pytest.approx(window)
    assert fake.writes == []


# -- remeasure: an evaluation's retry -------------------------------------------------


def test_remeasure_waits_the_settle_dwell_then_reads_without_writing(fake):
    import time

    spec = SPEC.model_copy(update={"settle_seconds": 0.25})
    env = ConnectorEnvironment(
        {"spec": spec, "control_target": "va"}, interface_factory=lambda *_: fake
    )
    start = time.monotonic()
    out = env.remeasure(["max_y"])
    assert time.monotonic() - start >= 0.25
    assert out["max_y"].value == 3.0
    assert fake.writes == []


def test_remeasure_honours_cancellation_during_the_dwell(fake):
    spec = SPEC.model_copy(update={"settle_seconds": 5.0})
    env = ConnectorEnvironment(
        {"spec": spec, "control_target": "va"}, interface_factory=lambda *_: fake
    )

    def cancel():
        raise CancellationError("cancelled")

    with pytest.raises(CancellationError):
        env.remeasure(["max_y"], check_cancellation=cancel)


def test_an_evaluator_retry_waits_once_per_retry_and_never_writes(fake, monkeypatch):
    from osprey_optimizer.optimization.evaluation import Evaluator

    env, _ = _env(fake)
    del fake.values["BPM2:Y"]  # the objective drops out for the first two reads
    waits: list[object] = []
    real_settle = env._settle

    def settle(check_cancellation):
        waits.append(check_cancellation)
        real_settle(check_cancellation)
        if len(waits) == 3:
            fake.values["BPM2:Y"] = -4.0

    monkeypatch.setattr(env, "_settle", settle)
    out = Evaluator(env, "rms_y", objective_retries=2)({"VCM1": 1.5})

    assert fake.writes == [{"VCM1:SP": 1.5}]
    # One dwell after the write, then one before each of the two re-reads.
    assert len(waits) == 3
    assert out["rms_y"] == pytest.approx(math.sqrt(25 / 3))
