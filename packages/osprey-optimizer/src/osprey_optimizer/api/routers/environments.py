"""Environments API router.

Lists environments, reads and writes their channels, and creates, changes,
copies and deletes the stored ones (:mod:`~osprey_optimizer.services.environment_store`).

A stored environment is created and changed for a control target: its ranges are
held to the channel limits there, and its channels are read there. The routes that
change one need the launch token and a login, which the store records.
"""

import logging
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict

from osprey_connectors.v2.limits import LimitsVerdict
from osprey_optimizer.api.dependencies import (
    Machine,
    get_environment_registry,
    get_environment_store,
    get_job_tracker,
    require_machine,
)
from osprey_optimizer.api.environment_ops import (
    apply_variables_to_environment,
    environment_details,
    guard_environment_write,
    load_environment,
    probe_environment_health,
    read_errors,
    validate_observable_names,
    validate_variable_names,
    write_errors,
)
from osprey_optimizer.api.job_tracker import JobTracker
from osprey_optimizer.api.manual_authorization import authorize_manual_write
from osprey_optimizer.api.optimization_lifecycle import read_optimization_config
from osprey_optimizer.api.owner import OWNER_HEADER, owner_from_header
from osprey_optimizer.api.security import require_launch_token
from osprey_optimizer.environments import interface
from osprey_optimizer.environments.interface import ChannelReadings
from osprey_optimizer.environments.limits_state import (
    channel_limits,
    channel_states,
    range_refusals,
)
from osprey_optimizer.environments.spec import EnvironmentFile, reason_of
from osprey_optimizer.models.api import (
    EnvironmentDetails,
    EnvironmentInfo,
    EnvironmentStatusResponse,
    EvaluateRequest,
    EvaluateResponse,
    SetVariablesRequest,
)
from osprey_optimizer.models.protocols import PVReading
from osprey_optimizer.services.environment_store import (
    EnvironmentChangedError,
    EnvironmentStore,
    StoreUnavailableError,
)
from osprey_optimizer.services.plugin_registry import EnvironmentRegistry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/environments", tags=["environments"])


class SavedEnvironment(BaseModel):
    """A stored environment as just created or changed, with its new revision."""

    environment: EnvironmentInfo
    unanswered: dict[str, str]
    """The channels that did not answer on the target named, each with the reason."""


class CopyRequest(BaseModel):
    """Request body for POST /environments/{name}/copy."""

    model_config = ConfigDict(extra="forbid")

    name: str
    """What the copy is called."""


class CopiedEnvironment(BaseModel):
    """A new stored environment, and what of its source it does not have."""

    environment: EnvironmentInfo
    left_out: list[str]


class StoredContent(BaseModel):
    """A stored environment as it is on disk."""

    revision: str | None
    """What a change or a delete of this content names; ``None`` for an unreadable file."""
    content: EnvironmentFile | None
    """``None`` for an unusable environment."""
    error: str | None
    """Why the environment is unusable."""


def require_login(
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
) -> str:
    """The login a change is recorded for; 422 when the request names none."""
    login = owner_from_header(x_osprey_owner)
    if login is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"An environment is changed by a login, and {OWNER_HEADER} names none",
        )
    return login


Revision = Annotated[
    str | None,
    Query(description="The revision the caller saw. Left out only when the listed one is null."),
]

_CHANGE_ANSWERS: dict[int | str, dict[str, Any]] = {
    status.HTTP_409_CONFLICT: {"description": "Changed since the caller saw it, or in use"},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Environments cannot be changed now"},
}


@router.get("", response_model=list[EnvironmentInfo])
def list_environments(
    registry: EnvironmentRegistry = Depends(get_environment_registry),
) -> list[EnvironmentInfo]:
    """List available environments."""
    return registry.list_environments()


@router.post(
    "",
    response_model=SavedEnvironment,
    status_code=status.HTTP_201_CREATED,
    responses=_CHANGE_ANSWERS,
    dependencies=[Depends(require_launch_token)],
)
def create_environment(
    content: EnvironmentFile,
    login: str = Depends(require_login),
    machine: Machine = Depends(require_machine),
    store: EnvironmentStore = Depends(get_environment_store),
) -> SavedEnvironment:
    """Store a new environment.

    ``422`` when the content breaks a rule or a range goes beyond the channel
    limits on the named target. A channel that does not answer there is reported
    and does not stop the save.
    """
    return _save(content, machine, lambda: store.create(content, login=login))


@router.get("/channels/states", response_model=dict[str, LimitsVerdict])
def get_channel_states(
    names: Annotated[list[str], Query()],
    machine: Machine = Depends(require_machine),
) -> dict[str, LimitsVerdict]:
    """What a write to each named channel is held to on the named target.

    For channels no environment names yet. The control system is not asked.
    """
    return channel_limits(names, target=machine.target)


@router.get("/channels/readings", response_model=ChannelReadings)
def read_channels(
    names: Annotated[list[str], Query()],
    machine: Machine = Depends(require_machine),
) -> ChannelReadings:
    """Read the named channels on the named target, without an environment.

    A channel that gives no reading comes back with the reason, all of them when
    the target itself cannot be reached.
    """
    return _read(names, machine)


@router.get("/{name}", response_model=EnvironmentDetails)
def get_environment_details(
    name: str,
    registry: EnvironmentRegistry = Depends(get_environment_registry),
) -> EnvironmentDetails:
    """Get environment metadata and variable definitions."""
    return environment_details(name, registry)


@router.get("/{name}/status", response_model=EnvironmentStatusResponse)
def check_environment_status(
    name: str,
    machine: Machine = Depends(require_machine),
    registry: EnvironmentRegistry = Depends(get_environment_registry),
) -> EnvironmentStatusResponse:
    """Check if the environment is reachable on the named target."""
    return probe_environment_health(name, registry, machine.target)


@router.get("/{name}/channel-states", response_model=dict[str, LimitsVerdict | None])
def get_environment_channel_states(
    name: str,
    machine: Machine = Depends(require_machine),
    registry: EnvironmentRegistry = Depends(get_environment_registry),
) -> dict[str, LimitsVerdict | None]:
    """The state on the named target of every channel the environment names.

    ``null`` for a channel it only reads: limits do not apply to it.
    """
    with load_environment(name, registry) as env:
        return channel_states(env.variables, env.observables, target=machine.target)


@router.get(
    "/{environment_id}/content",
    response_model=StoredContent,
    response_model_exclude_unset=True,
)
def get_stored_content(
    environment_id: str,
    store: EnvironmentStore = Depends(get_environment_store),
) -> StoredContent:
    """The whole content of a stored environment, as a change takes it."""
    with _store_errors():
        stored = store.read(environment_id)
    return StoredContent(revision=stored.revision, content=stored.spec, error=stored.error)


@router.put(
    "/{environment_id}",
    response_model=SavedEnvironment,
    responses=_CHANGE_ANSWERS,
    dependencies=[Depends(require_launch_token)],
)
def change_environment(
    environment_id: str,
    content: EnvironmentFile,
    revision: Revision = None,
    login: str = Depends(require_login),
    machine: Machine = Depends(require_machine),
    store: EnvironmentStore = Depends(get_environment_store),
) -> SavedEnvironment:
    """Replace the content of a stored environment, refused as :func:`create_environment` is.

    A run in progress finishes on the content it started with.
    """
    return _save(
        content,
        machine,
        lambda: store.change(environment_id, content, revision=revision, login=login),
    )


@router.delete(
    "/{environment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    responses=_CHANGE_ANSWERS,
    dependencies=[Depends(require_launch_token)],
)
def delete_environment(
    environment_id: str,
    revision: Revision = None,
    login: str = Depends(require_login),
    store: EnvironmentStore = Depends(get_environment_store),
    tracker: JobTracker = Depends(get_job_tracker),
) -> None:
    """Delete a stored environment; ``409`` while a job on it runs or is paused."""
    _require_no_job_on(environment_id, tracker)
    with _store_errors():
        store.delete(environment_id, revision=revision, login=login)


@router.post(
    "/{name}/copy",
    response_model=CopiedEnvironment,
    status_code=status.HTTP_201_CREATED,
    responses=_CHANGE_ANSWERS,
    dependencies=[Depends(require_launch_token)],
)
def copy_environment(
    name: str,
    body: CopyRequest,
    login: str = Depends(require_login),
    store: EnvironmentStore = Depends(get_environment_store),
) -> CopiedEnvironment:
    """Store a copy of an environment of any origin.

    The copy keeps the ranges of its source, also one beyond the channel limits:
    a file is not edited here, so its copy is where such a range is corrected. No
    run starts with it before that.
    """
    with _store_errors():
        copied = store.copy(name, body.name, login=login)
    return CopiedEnvironment(environment=copied.environment, left_out=copied.left_out)


@router.put(
    "/{name}/variables",
    status_code=status.HTTP_204_NO_CONTENT,
    response_model=None,
    dependencies=[Depends(require_launch_token)],
)
def set_environment_variables(
    name: str,
    body: SetVariablesRequest,
    machine: Machine = Depends(require_machine),
    registry: EnvironmentRegistry = Depends(get_environment_registry),
    tracker: JobTracker = Depends(get_job_tracker),
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
) -> None:
    """Apply variable settings to an environment on the named target.

    The write goes out under a write authorization of its own
    (:mod:`~osprey_optimizer.api.manual_authorization`), for the login
    ``X-Osprey-Owner`` names; ``403`` while that login's switch is below allowed.

    A knob farther from its value than its largest change per write gets there in
    several writes, within this call. A move that stops on its way answers with an
    error whose detail has ``interrupted_move``, where it left the knobs.
    """
    guard_environment_write(
        name, machine.target, tracker, registry, override_unhealthy=body.override_unhealthy
    )
    env = load_environment(name, registry, machine.env_config())
    authorize_manual_write(
        env=env,
        variables=body.variables,
        target=machine.target,
        execution_mode=machine.execution_mode,
        owner=owner_from_header(x_osprey_owner),
        label=f"set {name} variables",
        write=lambda: apply_variables_to_environment(env, name, body.variables),
    )


@router.get("/{name}/variables", response_model=dict[str, PVReading])
def get_environment_variables(
    name: str,
    names: Annotated[list[str], Query()],
    machine: Machine = Depends(require_machine),
    registry: EnvironmentRegistry = Depends(get_environment_registry),
) -> dict[str, PVReading]:
    """Get current variable readings from an environment.

    Each reading carries the native value plus connected/timestamp metadata;
    an unreachable PV comes back as a reading with ``connected: false``.
    """
    env = load_environment(name, registry, machine.env_config())
    with env:
        validate_variable_names(names, env)
        with read_errors(name, "get variables"):
            return env.get_variables(names)


@router.get("/{name}/observables", response_model=dict[str, PVReading])
def get_environment_observables(
    name: str,
    names: Annotated[list[str], Query()],
    machine: Machine = Depends(require_machine),
    registry: EnvironmentRegistry = Depends(get_environment_registry),
) -> dict[str, PVReading]:
    """Read current observable readings from the environment.

    Observables are objective measurements; each crosses the wire as a native
    :class:`PVReading`.
    """
    env = load_environment(name, registry, machine.env_config())
    with env:
        validate_observable_names(names, env)
        with read_errors(name, "get observables"):
            return env.get_observables(names)


@router.get("/{name}/pv", response_model=dict[str, PVReading])
def get_environment_pvs(
    name: str,
    names: Annotated[list[str], Query()],
    machine: Machine = Depends(require_machine),
    registry: EnvironmentRegistry = Depends(get_environment_registry),
) -> dict[str, PVReading]:
    """Raw caget of arbitrary PV names through the env's CA context.

    The endpoint does not validate names against the env's metadata —
    callers can read any channel reachable from this env's interface
    (typical use: facility-wide readings such as beam current).

    Returns one :class:`PVReading` per requested name, preserving the native
    EPICS type: scalars as a number/string, waveforms as a JSON array, plus
    metadata (units, precision, alarm severity/status, timestamp, enum
    strings). A NaN value is reported as ``value: null``.

    Per-PV failures (bad name, IOC down, gateway timeout) come through as a
    reading with ``connected: false`` so callers see a stable response shape
    and can distinguish "the read failed" from "the value is null."

    The endpoint only returns 5xx for catastrophic / unexpected errors:
    - **404** — environment name unknown.
    - **503** — the env's CA worker thread didn't respond (catastrophic;
      typically means the worker is wedged or never started).
    - **500** — anything else unexpected.
    """
    env = load_environment(name, registry, machine.env_config())
    with read_errors(name, "read PVs"), env:
        return env.read_pvs(names)


@router.post(
    "/{name}/evaluate",
    response_model=EvaluateResponse,
    dependencies=[Depends(require_launch_token)],
)
def evaluate_environment(
    name: str,
    body: EvaluateRequest,
    machine: Machine = Depends(require_machine),
    registry: EnvironmentRegistry = Depends(get_environment_registry),
    tracker: JobTracker = Depends(get_job_tracker),
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
) -> EvaluateResponse:
    """Set variables and read observables in one transaction, on the named target.

    The knobs move as for ``PUT /variables``, under the same kind of
    authorization and with the same answers.
    """
    guard_environment_write(
        name, machine.target, tracker, registry, override_unhealthy=body.override_unhealthy
    )
    env = load_environment(name, registry, machine.env_config())
    with env:
        validate_observable_names(body.observables, env)
        validate_variable_names(list(body.variables.keys()), env)

        def evaluate() -> EvaluateResponse:
            with write_errors(name, "evaluate"):
                obs_values = env.evaluate(body.variables, body.observables)
                readbacks = env.get_variables(list(body.variables.keys()))
            return EvaluateResponse(variable_readbacks=readbacks, observables=obs_values)

        return authorize_manual_write(
            env=env,
            variables=body.variables,
            target=machine.target,
            execution_mode=machine.execution_mode,
            owner=owner_from_header(x_osprey_owner),
            label=f"evaluate {name}",
            write=evaluate,
        )


def _save(
    content: EnvironmentFile, machine: Machine, write: Callable[[], EnvironmentInfo]
) -> SavedEnvironment:
    """Check the ranges, ``write``, then ask every channel for its value."""
    variables = content.variable_metadata()
    states = channel_states(variables, content.observable_metadata(), target=machine.target)
    refusals = range_refusals(
        variables, {channel: state for channel, state in states.items() if state is not None}
    )
    if refusals:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="; ".join(refusals),
        )
    with _store_errors():
        environment = write()
    return SavedEnvironment(environment=environment, unanswered=_read(states, machine).unanswered)


def _read(channels: Iterable[str], machine: Machine) -> ChannelReadings:
    """Read ``channels``. When the target cannot be reached, no channel answered, for that reason."""
    channels = list(channels)
    try:
        reader = interface.ConnectorInterface(machine.target, machine.execution_mode)
        return reader.read_each(channels)
    except Exception as e:  # a connector that does not come up may raise anything
        logger.exception("Channels cannot be read on '%s'", machine.target)
        return ChannelReadings(readings={}, unanswered=dict.fromkeys(channels, reason_of(e)))


def _require_no_job_on(environment_id: str, tracker: JobTracker) -> None:
    """409 while the active job, a paused one included, runs on the environment.

    503 when the job's environment cannot be told.
    """
    try:
        active = tracker.get_active_job()
        in_use = (
            active is not None and read_optimization_config(active).environment_id == environment_id
        )
    except Exception as e:
        logger.exception("The environment of the active job cannot be read")
        reason = e.detail if isinstance(e, HTTPException) else reason_of(e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Not deleted: the environment of the active job cannot be told: {reason}",
        ) from e
    if in_use:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A job on this environment is running or paused; it can be deleted afterwards",
        )


@contextmanager
def _store_errors() -> Iterator[None]:
    """Map what the environment store refuses to HTTP errors."""
    try:
        yield
    except KeyError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e.args[0])) from e
    except EnvironmentChangedError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except StoreUnavailableError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=reason_of(e)
        ) from e
