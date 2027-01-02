"""Shared helpers for loading environments and reading/writing variables.

Extracted from ``routers/environments.py`` so multiple routers (environments,
run-config, results/restore) share one machine-access path and error mapping.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status

if TYPE_CHECKING:
    from osprey_optimizer.api.job_tracker import JobTracker

from osprey_optimizer.api.manual_authorization import refused
from osprey_optimizer.environments.spec import reason_of
from osprey_optimizer.models.api import (
    EnvironmentDetails,
    EnvironmentInfo,
    EnvironmentStatusResponse,
)
from osprey_optimizer.models.config import (
    ControlTarget,
    ExecutionMode,
    OptimizationConfig,
    Preset,
    machine_config,
)
from osprey_optimizer.models.exceptions import (
    AuthorizationEndedError,
    MoveInterrupted,
    VariableOutOfBoundsError,
    WriteRefusedError,
)
from osprey_optimizer.models.exceptions import ConnectionError as OptimizerConnectionError
from osprey_optimizer.models.exceptions import TimeoutError as OptimizerTimeoutError
from osprey_optimizer.models.protocols import EnvironmentProtocol
from osprey_optimizer.services.plugin_registry import EnvironmentRegistry

logger = logging.getLogger(__name__)


def require_known_environment(name: str, registry: EnvironmentRegistry) -> None:
    """422 unless ``name`` is a discoverable environment."""
    known = {e.name for e in registry.list_environments()}
    if name not in known:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unknown environment '{name}'.",
        )


def environment_info(name: str, registry: EnvironmentRegistry) -> EnvironmentInfo | None:
    """The list entry of the usable environment ``name``; ``None`` when there is none."""
    return next((e for e in registry.list_environments() if e.name == name and e.valid), None)


def environment_details(name: str, registry: EnvironmentRegistry) -> EnvironmentDetails:
    """Assemble an environment's metadata — the single details builder.

    Shared by the environments router and the current-environment reads so the
    field set can't drift between endpoints.
    """
    env = load_environment(name, registry)
    with env:
        return EnvironmentDetails.from_environment(name, env, environment_info(name, registry))


def probe_environment_health(
    name: str, registry: EnvironmentRegistry, target: ControlTarget
) -> EnvironmentStatusResponse:
    """Probe an environment's connectivity on one target — the single health probe.

    404 for an unknown name; any other probe failure degrades to
    ``connected=None`` with the error message rather than a 5xx.
    """
    return _probe(name, lambda: lookup_environment(name, registry, machine_config(target)))


def _probe(name: str, build: Callable[[], EnvironmentProtocol]) -> EnvironmentStatusResponse:
    try:
        env = build()
        with env:
            connected = env.check_connection()
        return EnvironmentStatusResponse(name=name, connected=connected, message=None)
    except HTTPException:
        raise
    except Exception as e:
        logger.warning("Connectivity check failed for '%s': %s", name, e)
        return EnvironmentStatusResponse(name=name, connected=None, message=str(e))


def is_sim_target(target: ControlTarget) -> bool:
    """True for the virtual accelerator, which no real-hardware safety gate applies to.

    It gates restore-token safety and the health probe. The stand-in is not a
    simulator here: it is where an operator rehearses real-machine behaviour.
    """
    return target == "va"


def guard_environment_write(
    name: str,
    target: ControlTarget,
    tracker: "JobTracker",
    registry: EnvironmentRegistry,
    *,
    override_unhealthy: bool,
) -> None:
    """Point-in-time precondition for a manual hardware write.

    Requires no active job, and the environment healthy on ``target`` (or the
    override). NOT a lock held across the write — a job may claim the slot after
    this returns; that residual race is the accepted best-effort behavior. Whether
    ``target`` may be written at all is the connector's decision, on every put.
    """
    guard_built_environment_write(
        name,
        target,
        tracker,
        lambda: lookup_environment(name, registry, machine_config(target)),
        override_unhealthy=override_unhealthy,
    )


def guard_built_environment_write(
    name: str,
    target: ControlTarget,
    tracker: "JobTracker",
    build: Callable[[], EnvironmentProtocol],
    *,
    override_unhealthy: bool,
) -> None:
    """:func:`guard_environment_write` for the environment ``build`` makes.

    A restore writes to the environment its run kept, not to the one that has
    the name now. ``build`` is called only for the health check, which closes
    what it opened.
    """
    if tracker.get_active_job() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A job is active; manual writes are locked.",
        )
    if is_sim_target(target) or override_unhealthy:
        return
    if _probe(name, build).connected is not True:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=not_reachable(name, target),
        )


def not_reachable(name: str, target: ControlTarget) -> str:
    """What an operator reads when environment ``name`` does not answer on ``target``."""
    return (
        f"Environment '{name}' is not reachable on '{target}'; pass override_unhealthy to proceed."
    )


def machine_env_config(
    target: ControlTarget, execution_mode: ExecutionMode | None
) -> dict[str, Any]:
    """Environment config for a call that reaches ``target``."""
    return machine_config(target, execution_mode)


def lookup_environment(
    name: str, registry: EnvironmentRegistry, env_config: dict[str, Any] | None = None
) -> EnvironmentProtocol:
    """Resolve an environment by name, mapping only the unknown-name case to 404.

    Use this when the caller wants to handle other load failures itself (e.g.
    ``/status`` degrades them to ``connected=False`` rather than a 500).
    """
    try:
        return registry.load_environment(name, env_config or {})
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Environment '{name}' not found",
        ) from e


def load_environment(
    name: str, registry: EnvironmentRegistry, env_config: dict[str, Any] | None = None
) -> EnvironmentProtocol:
    """Load an environment by name, mapping failures to HTTP errors."""
    try:
        return lookup_environment(name, registry, env_config)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to load environment '%s'", name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load environment '{name}': {e}",
        ) from e


def load_run_environment(
    name: str,
    target: ControlTarget,
    config: OptimizationConfig,
    registry: EnvironmentRegistry,
    *,
    refusal: int,
) -> EnvironmentProtocol:
    """Environment ``name`` as the run of ``config`` on ``target`` builds it.

    The draft and the start both load it here, from the same configuration, so
    a plugin's revision is the same at both. Whatever keeps it from loading is
    an HTTP ``refusal``, never a server error.
    """
    env_config = {
        **(config.environment_config or {}),
        **machine_config(target, config.execution_mode),
    }
    try:
        return registry.load_environment(name, env_config)
    except Exception as e:  # plugin code may raise anything
        logger.warning("Environment '%s' cannot be loaded for a run", name, exc_info=True)
        raise HTTPException(
            status_code=refusal, detail=f"Environment '{name}' cannot be loaded: {_reason(e)}"
        ) from e


def _reason(error: Exception) -> str:
    """The text of *error*; a ``KeyError`` prints its own in quotes."""
    if isinstance(error, KeyError) and error.args:
        return str(error.args[0])
    return reason_of(error)


@contextmanager
def read_errors(name: str, action: str) -> Iterator[None]:
    """Map control-system read failures to HTTP errors.

    ``action`` names the read (e.g. ``"get variables"``) and is interpolated
    into the 500 detail. The 503 path is the catastrophic case where the CA
    worker thread never answered (wedged or never started).

    Wrap only the control-system call; keep name validation before the block
    and value transforms after it so their errors are not misclassified.
    """
    try:
        yield
    except OptimizerTimeoutError as e:
        logger.exception("CA worker unresponsive while reading from '%s'", name)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Control system worker unresponsive: {e}",
        ) from e
    except Exception as e:
        logger.exception("Failed to %s from '%s'", action, name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to {action}: {e}",
        ) from e


@contextmanager
def write_errors(name: str, action: str) -> Iterator[None]:
    """Map control-system write failures to HTTP errors.

    ``action`` names the write (e.g. ``"set variables"``) and is interpolated
    into the 500 detail. An out-of-bounds/unknown/non-finite value is a client
    error (422); a refused write is a 403, or a 409 for a lapsed lease, that names
    its reason; an unreachable or unresponsive control system is a 503.

    A move that stopped on its way answers with the status of what stopped it, and
    its detail is an object: ``message``, ``interrupted_move`` (the
    :class:`~osprey_optimizer.models.state.MoveReport`) and, for a refusal, ``reason``.

    Wrap only the control-system call; keep name validation before the block
    and value transforms after it so their errors are not misclassified.
    """
    try:
        yield
    except MoveInterrupted as e:
        answer = _write_failure(e.__cause__ or e, name, action, said=str(e))
        detail = answer.detail if isinstance(answer.detail, dict) else {"message": str(e)}
        raise HTTPException(
            status_code=answer.status_code,
            detail={**detail, "interrupted_move": e.report.model_dump(mode="json")},
        ) from e
    except Exception as e:
        raise _write_failure(e, name, action) from e


def _write_failure(
    error: BaseException, name: str, action: str, *, said: str | None = None
) -> HTTPException:
    """The answer to a write that failed with *error*; *said* replaces its words in a refusal."""
    if isinstance(error, VariableOutOfBoundsError):
        # Unknown variable, out-of-bounds, or non-finite value: client error.
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        )
    if isinstance(error, WriteRefusedError):
        logger.warning("Refused to %s on '%s': %s", action, name, error)
        if said is None:
            # The other words of an ended authorization speak of a run.
            said = error.detail if isinstance(error, AuthorizationEndedError) else str(error)
        return refused(error.verdict_reason or error.reason, said)
    if isinstance(error, (OptimizerConnectionError, OptimizerTimeoutError)):
        logger.error(
            "Control system unreachable while trying to %s on '%s'", action, name, exc_info=error
        )
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Control system unavailable: {error}",
        )
    logger.error("Failed to %s on '%s'", action, name, exc_info=error)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Failed to {action}: {error}",
    )


def validate_observable_names(names: list[str], env: EnvironmentProtocol) -> None:
    """Raise 422 if any observable name is not in the environment metadata."""
    unknown = [n for n in names if n not in env.observables]
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unknown observable(s): {unknown}",
        )


def lookup_preset(registry: EnvironmentRegistry, name: str, preset: str) -> Preset:
    """Environment ``name``'s preset ``preset``; 404 for either unknown, 422 when unreadable."""
    presets = environment_presets(registry, name)
    if preset not in presets:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Environment '{name}' has no preset '{preset}'. Available: {sorted(presets)}",
        )
    return presets[preset]


def environment_presets(registry: EnvironmentRegistry, name: str) -> dict[str, Preset]:
    """Environment ``name``'s presets; 404 when it is unknown, 422 when they cannot be read."""
    try:
        return registry.get_presets(name)
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Environment '{name}' not found",
        ) from e
    except Exception as e:  # loading a plugin's class may raise anything
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=_reason(e)
        ) from e


def validate_variable_names(
    names: list[str],
    env: EnvironmentProtocol,
    field: str = "variable",
) -> None:
    """Raise 422 if any name is not in the environment metadata.

    ``field`` labels the offending input so callers passing different fields
    (e.g. ``overrides`` vs ``current_values``) get distinguishable messages.
    """
    unknown = [n for n in names if n not in env.variables]
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unknown {field}(s): {unknown}",
        )


def apply_variables_to_environment(
    env: EnvironmentProtocol, name: str, variables: dict[str, float]
) -> None:
    """Write variables to the machine, mapping control errors to HTTP errors.

    Owns the environment context: pass a freshly-loaded (not already-open)
    ``env`` from :func:`load_environment`; this opens and closes it.
    """
    with write_errors(name, "set variables"), env:
        env.set_variables(variables)
