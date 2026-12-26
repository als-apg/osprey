"""Start-time verification gates for optimization jobs (issue #2).

Run on the environment the start loaded, before the worker is spawned. The
environment must still be the one the draft was made from: 409 when its
revision changed. Then the channel limits must allow every knob the run writes,
the machine must answer and pass its settings table, and the setpoints must
still be where the draft was reviewed. Those failures come back together in one
412, retryable after fixing the machine or re-submitting. A check that cannot be
made is a failure like any other, never a server error, and no gate mutates job
state or writes to the machine.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException, status

from osprey_optimizer.api.environment_ops import is_sim_target, not_reachable
from osprey_optimizer.environments.limits_state import limits_refusals
from osprey_optimizer.environments.spec import reason_of
from osprey_optimizer.models.config import ControlTarget, OptimizationConfig
from osprey_optimizer.models.exceptions import MachineSettingsError
from osprey_optimizer.models.protocols import EnvironmentProtocol, VariableMetadata
from osprey_optimizer.optimization.coercion import reading_to_float
from osprey_optimizer.services.draft_resolution import held_refusal, model_knobs, step_refusal
from osprey_optimizer.services.plugin_registry import EnvironmentRegistry

logger = logging.getLogger(__name__)


def run_start_gates(
    config: OptimizationConfig,
    env: EnvironmentProtocol,
    registry: EnvironmentRegistry,
    *,
    env_name: str,
    target: ControlTarget,
    override_unhealthy: bool,
) -> None:
    """Refuse a start that is not of the reviewed draft, or that the machine or its limits refuse.

    409 when the stored config predates the resolved-draft contract (it cannot
    be verified — re-create the job), and when the environment changed since the
    draft was made. 412 with every other failure. The channel limits bound
    writes, so a readonly run is not held to them; ``override_unhealthy`` skips
    only the check that the machine answers.
    """
    try:
        config.require_resolved()
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Stored config is not a resolved draft ({e}); re-create the job.",
        ) from e

    failures: list[str] = []
    revision: str | None = None
    with _told(failures, "read the environment's revision"):
        revision = registry.get_revision(env_name, env)
    if revision is not None and revision != config.environment_revision:
        # Nothing else is checked: the draft was made from other content.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"This draft was not made from environment '{env_name}' as it is now. Update the "
                "draft and review again before starting it."
            ),
        )

    with _told(failures, "check the knobs the run writes"):
        failures += _knob_failures(config, env, target)
    with _told(failures, "check the machine"), env:
        if is_sim_target(target) or override_unhealthy or _answers(env, failures, env_name, target):
            with _told(failures, "verify machine settings"):
                env.check_machine_settings()
            failures += _setpoint_failures(config, env)
    if failures:
        raise HTTPException(
            status_code=status.HTTP_412_PRECONDITION_FAILED,
            detail="Machine not ready to start: " + "; ".join(failures),
        )


@contextmanager
def _told(failures: list[str], action: str) -> Iterator[None]:
    """Add whatever stops the block to *failures*, whoever raised it."""
    try:
        yield
    except MachineSettingsError as e:
        failures.extend(e.failures)
    except Exception as e:  # plugin and connector code may raise anything
        logger.warning("A start check failed: could not %s", action, exc_info=True)
        failures.append(f"could not {action}: {reason_of(e)}")


def _answers(
    env: EnvironmentProtocol, failures: list[str], env_name: str, target: ControlTarget
) -> bool:
    """Whether the machine answers; when it does not, nothing more is read from it."""
    connected: bool | None = None
    with _told(failures, "check the connection"):
        connected = env.check_connection()
    if connected is not True:
        failures.append(not_reachable(env_name, target))
    return connected is True


def _knob_failures(
    config: OptimizationConfig, env: EnvironmentProtocol, target: ControlTarget
) -> list[str]:
    """What the model file and the channel limits, as they are now, refuse of the draft."""
    active = config.variables or []
    shown = {name: env.variables[name] for name in config.held_variables or {}}
    held = shown
    failures: list[str] = []
    with _told(failures, "read what the model needs"):
        held = model_knobs(config, active, env.variables)
    if held.keys() != shown.keys():
        failures.append(
            f"the model {config.model_file} needs the variables {sorted(held)} held, the draft "
            f"shows {sorted(shown)}; update the draft and review again"
        )
    if config.execution_mode is not None:
        return failures
    written: dict[str, VariableMetadata] = {name: env.variables[name] for name in active} | held
    failures += limits_refusals(written, target=target)
    for name in active:
        window = (config.variable_overrides or {})[name]
        if window.min is None or window.max is None:
            continue
        if refusal := step_refusal(name, written[name], window.min, window.max):
            failures.append(refusal)
    return failures


def _setpoint_failures(config: OptimizationConfig, env: EnvironmentProtocol) -> list[str]:
    """The setpoints that left the resolved bounds, or the value a held variable was shown at."""
    active = config.variables or []
    overrides = config.variable_overrides or {}
    held = config.held_variables or {}
    failures: list[str] = []
    readings = env.get_setpoints([*active, *held])
    for name in [*active, *held]:
        value = reading_to_float(readings[name]) if name in readings else None
        if value is None:
            failures.append(f"{name}: setpoint unavailable")
        elif name in held:
            knob = env.variables[name]
            if refusal := held_refusal(name, knob, value):
                failures.append(refusal)
            elif abs(value - held[name]) >= knob.step_size:
                failures.append(
                    f"{name}: current value {value}, but the draft shows it held at {held[name]}"
                )
        else:
            vmin, vmax = overrides[name].min, overrides[name].max
            if vmin is None or vmax is None:  # require_resolved holds; keep the types honest
                failures.append(f"{name}: stored override incomplete")
            elif not vmin <= value <= vmax:
                failures.append(
                    f"{name}: current value {value} outside resolved bounds [{vmin}, {vmax}]"
                )
    return failures
