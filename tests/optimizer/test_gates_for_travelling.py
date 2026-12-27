"""What the draft and the start gate make of a largest change per write.

An environment that travels crosses a window wider than it; a plugin's does not.
The start is held to the largest changes and the writes the draft shows.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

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

AGAIN = "update the draft and review again"
SPEC = EnvironmentFile.model_validate(
    {
        "name": "orbit",
        "variables": {
            name: {"setpoint": f"{name}:SP", "min": -10, "max": 10, "step_size": 0.01}
            for name in ("K1", "K2", "K3")
        },
        "observables": {"obj": {"channel": "OBJ"}},
    }
)


class _Machine:
    """Every setpoint stands at zero; it has no way to write."""

    def read_many(self, channels):
        return {channel: PVReading(value=0.0) for channel in channels}

    def check_connection(self, pv_name=None):
        del pv_name
        return True


class _Plugin(ConnectorEnvironment):
    """A plugin's environment: it moves a variable in one write."""


@pytest.fixture(autouse=True)
def no_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        limits_state,
        "channel_limits",
        lambda channels, *, target: dict.fromkeys(channels, LimitsVerdict(state="none")),
    )


def _env(kind: type[ConnectorEnvironment] = ConnectorEnvironment, **max_steps: float) -> Any:
    return kind(
        {"spec": SPEC, "control_target": "va"},
        max_steps=max_steps,
        interface_factory=lambda *_: _Machine(),
    )


def _draft(env: Any, **fields: Any) -> OptimizationConfig:
    """A draft with a window of width 4 on K1 and K2 and five evaluations."""
    config = OptimizationConfig(
        **{
            "environment_name": "orbit",
            "control_target": "va",
            "objective_name": "obj",
            "n_iterations": 4,
            "variables": ["K1", "K2"],
            "variable_overrides": {n: VariableOverride(min=-2.0, max=2.0) for n in ("K1", "K2")},
        }
        | fields
    )
    resolve_draft_config(config, env)
    return config


def _refusal(config: OptimizationConfig, env: Any) -> tuple[int, str] | None:
    """What the start gate answers to *config* in *env*: status and detail, or ``None``."""
    for extra in ("xopt", "torch", "polars"):
        pytest.importorskip(extra, reason="needs the optimizer's service extra")
    from fastapi import HTTPException

    from osprey_optimizer.api.start_gates import run_start_gates

    registry = MagicMock()
    registry.get_revision.return_value = config.environment_revision = "r1"
    try:
        run_start_gates(
            config, env, registry, env_name="orbit", target="va", override_unhealthy=False
        )
    except HTTPException as e:
        return e.status_code, e.detail
    return None


def test_a_window_wider_than_the_largest_change_is_drafted_and_started() -> None:
    env = _env(K1=1.0)
    config = _draft(env)
    # Six moves; one across the window takes five changes, and one more for rounding.
    assert config.writes == 6 * 6
    assert _refusal(config, env) is None


def test_a_plugin_is_refused_a_draft_with_such_a_window() -> None:
    refused = r"'K1': its search window \[-2.0, 2.0\] is wider than the largest change per write"
    with pytest.raises(ValueError, match=refused):
        _draft(_env(_Plugin, K1=1.0))


def test_a_plugin_is_refused_a_start_with_such_a_window() -> None:
    drafted = _draft(_env(_Plugin))
    status, detail = _refusal(drafted, _env(_Plugin, K1=1.0)) or (None, "")
    assert status == 412
    assert "'K1': its search window [-2.0, 2.0] is wider" in detail
    assert f"'K1': its largest change per write is now 1.0, the draft shows none; {AGAIN}" in detail


def test_a_changed_largest_change_is_told_with_the_writes_it_changes() -> None:
    config = _draft(_env(K1=1.0, K2=3.0))
    assert _refusal(config, _env(K1=0.5, K2=3.0)) == (
        412,
        "Machine not ready to start: "
        f"Variable 'K1': its largest change per write is now 0.5, the draft shows 1.0; {AGAIN}; "
        f"The run needs up to 60 writes, the draft shows 36; {AGAIN}",
    )


def test_every_changed_knob_is_named_also_when_the_writes_stay_the_same() -> None:
    config = _draft(_env(K1=1.0, K2=3.0))
    status, detail = _refusal(config, _env(K1=1.01, K2=4.0)) or (None, "")
    assert status == 412
    assert "'K1': its largest change per write is now 1.01, the draft shows 1.0;" in detail
    assert "'K2': its largest change per write is now 4.0, the draft shows 3.0;" in detail


def test_the_last_digits_of_a_largest_change_are_no_difference() -> None:
    assert _refusal(_draft(_env(K1=0.3)), _env(K1=0.1 + 0.2)) is None


def test_a_changed_held_knob_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("xopt", reason="needs the optimizer's service extra")
    from osprey_optimizer.api import start_gates

    for module in (draft_resolution, start_gates):
        monkeypatch.setattr(
            module, "model_knobs", lambda config, active, variables: {"K3": variables["K3"]}
        )
    config = _draft(_env(K3=2.0))
    assert _refusal(config, _env(K3=2.0)) is None
    status, detail = _refusal(config, _env(K3=1.0)) or (None, "")
    assert status == 412
    assert "'K3': its largest change per write is now 1.0, the draft shows 2.0;" in detail


def test_writes_other_than_the_drafts_refuse_the_start() -> None:
    env = _env(K1=1.0)
    config = _draft(env).model_copy(update={"writes": 6})
    assert _refusal(config, env) == (
        412,
        f"Machine not ready to start: The run needs up to 36 writes, the draft shows 6; {AGAIN}",
    )


def test_a_start_past_the_ceiling_is_refused_with_both_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _env(K1=1.0)
    config = _draft(env)
    monkeypatch.setattr(wa, "MAX_STEPS", 36)
    assert _refusal(config, env) is None
    monkeypatch.setattr(wa, "MAX_STEPS", 35)
    status, detail = _refusal(config, env) or (None, "")
    assert status == 412
    assert "The run needs up to 36 writes; one authorization" in detail
    assert "at most 35." in detail


@pytest.mark.parametrize("readonly", [False, True])
@pytest.mark.parametrize("left_out", [("max_steps",), ("writes",), ("max_steps", "writes")])
def test_a_draft_stored_without_what_the_review_shows_is_refused(
    left_out: tuple[str, ...], readonly: bool
) -> None:
    env = _env(K1=1.0)
    config = _draft(env, **({"execution_mode": "readonly"} if readonly else {}))
    config = config.model_copy(update=dict.fromkeys(left_out))
    status, detail = _refusal(config, env) or (None, "")
    assert status == 409
    assert "does not record the largest change per write" in detail
    assert detail.endswith(f"{AGAIN}.")


def test_a_readonly_start_is_held_to_no_ceiling_and_no_largest_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _draft(_env(_Plugin, K1=1.0), execution_mode="readonly")
    monkeypatch.setattr(wa, "MAX_STEPS", 0)
    assert _refusal(config, _env(_Plugin, K1=0.5)) is None


@pytest.mark.parametrize("step", [0.0, -0.5])
@pytest.mark.parametrize("kind", [ConnectorEnvironment, _Plugin])
def test_a_largest_change_that_allows_no_write_refuses_the_draft(
    kind: type[ConnectorEnvironment], step: float
) -> None:
    refused = rf"'K1': the largest change per write of its setpoint K1:SP is {step}, which allows"
    with pytest.raises(ValueError, match=refused):
        _draft(_env(kind, K1=step))


@pytest.mark.parametrize("step", [0.0, -0.5])
def test_a_largest_change_that_allows_no_write_refuses_the_start(step: float) -> None:
    drafted = _draft(_env(K1=1.0))
    status, detail = _refusal(drafted, _env(K1=step)) or (None, "")
    assert status == 412
    assert f"'K1': the largest change per write of its setpoint K1:SP is {step}, which" in detail
