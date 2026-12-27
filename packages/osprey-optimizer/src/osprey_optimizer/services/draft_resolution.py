"""Submit-time resolution of an optimization draft against the live setpoints.

The two-phase job contract (issue #2): a persisted draft is fully resolved —
explicit active-variable list and materialized min/max/step overrides — so the
worker consumes it verbatim and never re-resolves. See
docs/superpowers/specs/2026-07-24-machine-settings-precheck-design.md.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import cast

from osprey_optimizer.environments.connector_env import travels
from osprey_optimizer.models.api import ResolvedBoundsModel
from osprey_optimizer.models.config import (
    BAYESIAN_ALGORITHMS,
    OptimizationConfig,
    VariableOverride,
)
from osprey_optimizer.models.exceptions import ConnectionError as OptimizerConnectionError
from osprey_optimizer.models.protocols import EnvironmentProtocol, VariableMetadata
from osprey_optimizer.optimization.coercion import coerce_readings

from .bounds_resolver import effective_step_size, resolve_bounds
from .write_authorization import completion_for, run_writes, writes_per_move, writes_refusal

logger = logging.getLogger(__name__)


def read_current_setpoints(env: EnvironmentProtocol, names: list[str]) -> dict[str, float]:
    """Read the setpoints of *names* from *env*, raising if any is missing.

    The setpoint, not the readback, is a variable's current value as the
    optimizer sees it: the run starts from it, each search window is centred
    on it, and a restore writes it back.

    Returns the setpoint dict with all values present (no ``None``).

    Raises:
        OptimizerConnectionError: If any variable's setpoint PV could not be read.
    """
    coerced, failed = coerce_readings(env.get_setpoints(names), names)
    if failed:
        raise OptimizerConnectionError(
            f"Cannot read the setpoints of variables required for optimization: {failed}"
        )
    return cast("dict[str, float]", coerced)


def resolve_window(
    name: str, knob: VariableMetadata, override: VariableOverride | None, current_value: float
) -> ResolvedBoundsModel:
    """The search window of knob *name*, as the draft records it and the preview shows it.

    A window round the current value is cut at the knob's range. An explicit
    ``min`` or ``max`` outside that range is refused, never moved.

    Raises:
        ValueError: An explicit bound is outside the range, or the window cannot
            be resolved.
    """
    require_window_in_range(name, knob, override)
    try:
        bounds = resolve_bounds(
            override,
            current_value=current_value,
            safety_min=knob.min_value,
            safety_max=knob.max_value,
            step_size=effective_step_size(override, knob.step_size),
        )
    except ValueError as e:
        raise ValueError(f"Variable {name!r}: {e}") from e
    # The last grid point can lie a rounding error above the range it was computed from.
    return bounds.model_copy(
        update={
            "min": min(max(bounds.min, knob.min_value), knob.max_value),
            "max": min(max(bounds.max, knob.min_value), knob.max_value),
        }
    )


def require_window_in_range(
    name: str, knob: VariableMetadata, override: VariableOverride | None
) -> None:
    """Refuse an explicit ``min`` or ``max`` outside the range of knob *name*.

    Raises:
        ValueError: One of them is outside.
    """
    if override is None:
        return
    stray = [
        f"{label} {value}"
        for label, value in (("min", override.min), ("max", override.max))
        if value is not None and not knob.min_value <= value <= knob.max_value
    ]
    if stray:
        raise ValueError(
            f"Variable {name!r}: {' and '.join(stray)} of its window is outside its range "
            f"{knob.min_value} to {knob.max_value}"
        )


def step_refusal(env: EnvironmentProtocol, name: str, low: float, high: float) -> str | None:
    """Why a run in *env* may not search [*low*, *high*] of knob *name*, or ``None``.

    An environment that travels crosses any window in several writes. Any other
    moves a knob in one, which must not be larger than the knob's ``max_step``.
    A ``max_step`` of zero or below, which only the channel limits can state,
    allows no write in either.
    """
    knob = env.variables[name]
    if knob.max_step is not None and not knob.max_step > 0:
        return (
            f"Variable {name!r}: the largest change per write of its setpoint "
            f"{knob.setpoint_pv} is {knob.max_step}, which allows none."
        )
    if travels(env) or knob.max_step is None or high - low <= knob.max_step:
        return None
    return (
        f"Variable {name!r}: its search window [{low}, {high}] is wider than the largest "
        f"change per write of its setpoint {knob.setpoint_pv}, {knob.max_step}. This "
        "environment moves a variable in one write, so moves inside the window, and a restore "
        f"across it, would be refused. Narrow the window to at most {knob.max_step}."
    )


def model_knobs(
    config: OptimizationConfig, active: list[str], variables: Mapping[str, VariableMetadata]
) -> dict[str, VariableMetadata]:
    """The knobs *config*'s pre-trained model adds to the *active* ones.

    A model needs every knob it was trained on, so the run writes those it does
    not search at their current setpoint with every point it tries. Only a
    Bayesian algorithm uses the model; with any other the file adds nothing.

    The names come from the metadata file beside the model. The model itself is
    not opened, because opening it runs code from the file.

    Raises:
        ValueError: The model has no metadata file, was not trained on an active
            knob, or names one that is not among *variables*.
    """
    if config.model_file is None or config.algorithm not in BAYESIAN_ALGORITHMS:
        return {}
    from osprey_optimizer.optimization.surrogate.constructor import load_model_metadata

    trained_on, _ = load_model_metadata(config.model_file, unpickle=False)
    if uncovered := [name for name in active if name not in trained_on]:
        raise ValueError(f"The model {config.model_file} was not trained on {uncovered}")
    held = [name for name in trained_on if name not in active]
    if unknown := [name for name in held if name not in variables]:
        raise ValueError(
            f"The model {config.model_file} was trained on {unknown}, which the environment "
            "does not have"
        )
    return {name: variables[name] for name in held}


def held_refusal(name: str, knob: VariableMetadata, value: float) -> str | None:
    """Why a run may not hold knob *name* at its setpoint *value*, or ``None``."""
    if knob.min_value <= value <= knob.max_value:
        return None
    return (
        f"Variable {name!r}: the model needs it held at its setpoint {value}, which is "
        f"outside its range {knob.min_value} to {knob.max_value}"
    )


def draft_max_steps(
    config: OptimizationConfig, env: EnvironmentProtocol
) -> dict[str, float | None]:
    """The largest change per write in *env* of each knob the resolved *config* tunes or holds.

    ``None`` for every knob of a readonly run, which writes nothing.
    """
    written = [*(config.variables or []), *(config.held_variables or {})]
    if config.execution_mode is not None:
        return dict.fromkeys(written)
    return {name: env.variables[name].max_step for name in written}


def draft_writes(config: OptimizationConfig, env: EnvironmentProtocol) -> int:
    """The most writes a run of the resolved *config* makes in *env*; 0 for a readonly run."""
    if config.execution_mode is not None:
        return 0
    windows = {
        name: (window.min, window.max)
        for name, window in (config.variable_overrides or {}).items()
        if window.min is not None and window.max is not None
    }
    return run_writes(
        config.initial_evaluations() + config.n_iterations,
        completion_for(config.on_complete),
        writes_per_move(env, windows),
    )


def resolve_draft_config(config: OptimizationConfig, env: EnvironmentProtocol) -> dict[str, float]:
    """Resolve *config* in place against *env*'s current setpoints.

    Caller owns the environment context (pass an entered env). On return,
    ``config.variables`` is the explicit active list and
    ``config.variable_overrides`` carries materialized min/max/step for each —
    ``config.require_resolved()`` holds. ``config.held_variables`` names the
    knobs a pre-trained model adds, with their setpoints, or is ``None``.
    ``config.max_steps`` and ``config.writes`` are what *env* and the resolved
    draft give (:func:`draft_max_steps`, :func:`draft_writes`).

    Returns the setpoints of the active variables the draft was resolved
    against, the run's start if it starts now, so a caller can judge the draft
    from there without reading the machine again.

    Raises:
        ValueError: Unknown variable names, a model :func:`model_knobs` refuses,
            or every knob whose window or held setpoint is refused. A window
            wider than the knob's largest change per write is refused only where
            the run writes and *env* does not travel (:func:`step_refusal`). Or
            the run needs more writes than one authorization allows.
        OptimizerConnectionError: A setpoint cannot be read.
    """
    all_vars = env.variables
    if config.variables:
        unknown = [n for n in config.variables if n not in all_vars]
        if unknown:
            raise ValueError(
                f"Variables {unknown} not found in environment. Available: {list(all_vars)}"
            )
    active_names = (
        [n for n in all_vars if n in config.variables] if config.variables else list(all_vars)
    )
    held = model_knobs(config, active_names, all_vars)

    current_values = read_current_setpoints(env, [*active_names, *held])

    overrides = config.variable_overrides or {}
    resolved: dict[str, VariableOverride] = {}
    refusals = [held_refusal(name, knob, current_values[name]) for name, knob in held.items()]
    for name in active_names:
        meta = all_vars[name]
        override = overrides.get(name)
        try:
            bounds = resolve_window(name, meta, override, current_values[name])
        except ValueError as e:
            refusals.append(str(e))
            continue
        if bounds.was_clamped:
            logger.info(
                "Variable %s: requested [%s, %s] cut/snapped to [%s, %s]",
                name,
                bounds.requested_min,
                bounds.requested_max,
                bounds.min,
                bounds.max,
            )
        if config.execution_mode is None:
            refusals.append(step_refusal(env, name, bounds.min, bounds.max))
        resolved[name] = VariableOverride(
            min=bounds.min, max=bounds.max, step_size=effective_step_size(override, meta.step_size)
        )
    if reasons := [reason for reason in refusals if reason is not None]:
        raise ValueError("; ".join(reasons))

    config.variables = active_names
    config.variable_overrides = resolved
    config.held_variables = {name: current_values[name] for name in held} or None
    config.max_steps = draft_max_steps(config, env)
    config.writes = draft_writes(config, env)
    if config.execution_mode is None:
        channels = [all_vars[name].setpoint_pv for name in config.max_steps]
        if refusal := writes_refusal(config.writes, channels):
            raise ValueError(refusal)
    return {name: current_values[name] for name in active_names}
