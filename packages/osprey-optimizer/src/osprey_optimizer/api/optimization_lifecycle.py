"""Create/start lifecycle for optimization jobs.

Split from the optimization router so the generic ``POST /jobs/{id}/start``
endpoint can drive an optimization start without importing a router module.
``create`` is non-reserving (no active-slot claim, status CREATED); ``start``
runs the atomic :func:`launch_job` claim+spawn.
"""

from __future__ import annotations

import hashlib
import logging
import uuid

from fastapi import HTTPException, status

from osprey_optimizer.api.environment_ops import (
    environment_info,
    environment_presets,
    load_run_environment,
    require_known_environment,
)
from osprey_optimizer.api.job_control import (
    launch_job,
    load_stored_config,
    persist_created_job,
    require_created_or_409,
    store_created_config,
)
from osprey_optimizer.api.job_status import read_job_status
from osprey_optimizer.api.job_tracker import JobTracker
from osprey_optimizer.api.runner import run_optimization_process
from osprey_optimizer.environments.limits_state import limits_refusals
from osprey_optimizer.environments.spec import reason_of
from osprey_optimizer.models.api import JobResponse
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.protocols import EnvironmentProtocol
from osprey_optimizer.optimization.state import (
    get_optimization_reader,
    get_optimization_writer,
)
from osprey_optimizer.optimization.xopt_backend import start_cannot_move
from osprey_optimizer.results import initialize_results_dir, model_file_under_results_root
from osprey_optimizer.services.draft_resolution import resolve_draft_config
from osprey_optimizer.services.plugin_registry import EnvironmentRegistry, EnvironmentSnapshot

logger = logging.getLogger(__name__)


def _materialize_objective_direction(config: OptimizationConfig, env: EnvironmentProtocol) -> None:
    """Record the objective's effective direction in *config* when it is unset.

    Direction is a property of the observable, not user input, so clients (the
    cockpit, the API) leave ``objective_direction`` unset. Resolve it from the
    environment here so even a CREATED draft's stored config is self-describing,
    mirroring the fallback the optimization engine applies at run time.

    If the objective is not a known observable, leave it unset and let
    start-time validation report the error.
    """
    if config.objective_direction is not None or not config.objective_name:
        return
    observable = env.observables.get(config.objective_name)
    if observable is not None:
        config.objective_direction = observable.direction


def _resolve_draft_or_422(config: OptimizationConfig, registry: EnvironmentRegistry) -> str | None:
    """Resolve the draft against live readbacks; 422 when resolution is impossible.

    The readbacks are the run's own target's: a window centred on the current
    value means the current value on the machine the run will drive, so a draft
    names its ``control_target`` from creation, not only at start.

    The environment is loaded once. What the draft records of it, its id,
    revision and the objective's direction, and what is checked, the windows and
    the channel limits, all come from that one object. A readonly draft writes
    nothing, so the channel limits do not refuse it.

    Runs before any persistence, so a failed create leaves no residue and a
    failed update keeps the previously stored config.

    Returns the draft's start notice: a warning that its algorithm may not move
    from those setpoints, or None. Judged here, once per draft, from the
    setpoints just read; it warns and never holds the start.
    """
    name = config.environment_name
    if name is None:  # callers validate presence; keep the type narrow here
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="environment_name is required to resolve an optimization draft.",
        )
    if config.control_target is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "control_target is required to resolve an optimization draft: its bounds are "
                "read from the machine the run will drive (va, standin or live)."
            ),
        )
    if "max_steps" in (config.environment_config or {}):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "environment_config cannot set max_steps: the largest change per write comes "
                "from the environment and the channel limits."
            ),
        )
    env = load_run_environment(
        name,
        config.control_target,
        config,
        registry,
        refusal=status.HTTP_422_UNPROCESSABLE_CONTENT,
    )
    try:
        info = environment_info(name, registry)
        config.environment_id = info.id if info is not None else None
        config.environment_revision = registry.get_revision(name, env)
        with env:
            _materialize_objective_direction(config, env)
            start = resolve_draft_config(config, env)
            if config.execution_mode is None:
                written = [*(config.variables or []), *(config.held_variables or {})]
                knobs = {knob: env.variables[knob] for knob in written}
                if refusals := limits_refusals(knobs, target=config.control_target):
                    raise ValueError("; ".join(refusals))
    except Exception as e:  # plugin and connector code may raise anything
        logger.warning("Cannot resolve a draft of environment '%s'", name, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Cannot resolve draft against current machine state: {reason_of(e)}",
        ) from e
    return start_cannot_move(config, start)


def _require_environment(
    config: OptimizationConfig, registry: EnvironmentRegistry, *, action: str
) -> None:
    """422 unless the config names a known environment; ``action`` labels the message."""
    if not config.environment_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"environment_name is required to {action} an optimization.",
        )
    require_known_environment(config.environment_name, registry)


_PRESET_FIELDS = ("variables", "algorithm", "n_iterations", "objective_name")


def _apply_preset(config: OptimizationConfig, registry: EnvironmentRegistry) -> None:
    """Fill the fields *config* leaves unset from the preset it names.

    A field the caller set, even to its default, is theirs. Overrides merge per
    variable, the caller's winning, so a draft can start from a preset and
    widen one window. 422 when the environment has no such preset.
    """
    if config.preset is None or config.environment_name is None:
        return
    presets = environment_presets(registry, config.environment_name)
    preset = presets.get(config.preset)
    if preset is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Environment '{config.environment_name}' has no preset '{config.preset}'. "
                f"Available: {sorted(presets)}"
            ),
        )
    for field in _PRESET_FIELDS:
        value = getattr(preset, field)
        if value is not None and field not in config.model_fields_set:
            setattr(config, field, value)
    if preset.variable_overrides:
        config.variable_overrides = {
            **preset.variable_overrides,
            **(config.variable_overrides or {}),
        }


def require_model_file_under_results(config: OptimizationConfig) -> None:
    """422 unless *config*'s ``model_file`` (if any) is under the results root; pins it there.

    The path is replaced by its resolved form, so the file the check passed is
    the file the worker loads.
    """
    if config.model_file is None:
        return
    try:
        config.model_file = model_file_under_results_root(config.model_file)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e)) from e


def _prepare_draft(config: OptimizationConfig, registry: EnvironmentRegistry) -> str | None:
    """Enrich + resolve a draft config in place (shared by create and update).

    Returns the draft's start notice (see :func:`_resolve_draft_or_422`).
    """
    require_model_file_under_results(config)
    return _resolve_draft_or_422(config, registry)


def create_optimization_job(
    config: OptimizationConfig,
    tracker: JobTracker,
    registry: EnvironmentRegistry,
) -> str:
    """Validate + persist an optimization config and register a CREATED job.

    Non-reserving: never claims the active slot and never 409s on a running job.
    The single-running-job guard fires later, at start.
    """
    _require_environment(config, registry, action="create")
    _apply_preset(config, registry)
    if not config.objective_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="objective_name is required to create an optimization.",
        )
    start_notice = _prepare_draft(config, registry)

    job_id = str(uuid.uuid4())
    persist_created_job(
        tracker=tracker,
        job_id=job_id,
        payload_json=config.model_dump_json(),
        make_writer=get_optimization_writer,
        start_notice=start_notice,
    )

    logger.info("Created optimization job %s (not started)", job_id)
    return job_id


def update_optimization_config(
    job_id: str,
    config: OptimizationConfig,
    tracker: JobTracker,
    registry: EnvironmentRegistry,
) -> JobResponse:
    """Replace a CREATED job's stored config and refresh its TTL (live-sync).

    409 unless the job is in CREATED state — a running/finished job's config is
    immutable. Checked again atomically with the write, since preparing the
    draft reads setpoints and a start can land meanwhile. Partial configs are
    allowed: the objective is checked (present, known to the environment) only
    when the worker builds the run, so the explicit-objective rule is untouched.
    """
    require_created_or_409(job_id, "update", get_optimization_reader(job_id).get_status())
    _require_environment(config, registry, action="update")
    _apply_preset(config, registry)
    start_notice = _prepare_draft(config, registry)

    store_created_config(job_id, config.model_dump_json(), start_notice)

    logger.info("Updated config for optimization job %s", job_id)
    return read_job_status(tracker, job_id)


def read_optimization_config(job_id: str) -> OptimizationConfig:
    """Return a job's stored optimization config (read-side mirror of update).

    404 if no config is stored (job never existed, or the CREATED draft expired).
    Readable in any status — config is immutable once running, but still readable.
    """
    return read_optimization_draft(job_id)[0]


def read_optimization_draft(job_id: str) -> tuple[OptimizationConfig, str]:
    """:func:`read_optimization_config`, with the stored JSON it was parsed from."""
    raw = load_stored_config(
        job_id,
        missing_status=status.HTTP_404_NOT_FOUND,
        missing_detail=f"No stored config for job {job_id} (unknown or expired).",
    )
    return OptimizationConfig.model_validate_json(raw), raw


def draft_revision(config: OptimizationConfig) -> str:
    """The SHA-256 of a draft config's JSON: the revision a start must name."""
    return hashlib.sha256(config.model_dump_json().encode()).hexdigest()


def start_optimization_job(
    job_id: str,
    tracker: JobTracker,
    config: OptimizationConfig,
    config_json: str,
    *,
    environment: EnvironmentSnapshot,
    owner: str | None = None,
) -> JobResponse:
    """Start the worker for a CREATED optimization job on *config*, for *owner*.

    *config* is the one the caller ran the start gates on, parsed from
    *config_json*, the stored draft as the caller read it. The start goes
    ahead only while the stored draft is still that value, so a config
    written in between never runs without passing the gates and is never left
    stored as the running job's config. 409 unless the job is in CREATED state;
    runs the atomic ``launch_job`` claim+spawn (409 if another job is already
    running, or the draft changed or was cancelled meanwhile).
    *environment* is the environment those gates checked: it is kept with the
    run's results and is all the worker knows of the environment.
    *owner* is handed to the worker, which stamps it before it opens a
    connector (:func:`osprey_optimizer.api.owner.stamp_owner`).
    """
    require_created_or_409(job_id, "start", get_optimization_reader(job_id).get_status())

    try:
        results_dir = initialize_results_dir(config, job_id, environment=environment)
        results_dir_str = str(results_dir)
    except Exception as e:
        logger.exception("Failed to initialize results storage")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to initialize results storage: {e}",
        ) from e

    pid = launch_job(
        tracker=tracker,
        job_id=job_id,
        config_json=config_json,
        make_writer=get_optimization_writer,
        spawn_target=run_optimization_process,
        spawn_args=(
            job_id,
            config.model_dump(),
            results_dir_str,
            owner,
            environment.model_dump(mode="json"),
        ),
    )

    # Register the canonical run id ("<env>/<timestamp>") now that the launch
    # succeeded, so results_path is populated from the start response onward
    # (the worker re-writes the same value in _reset_state_for_run). A failed
    # launch must leave the CREATED draft without a results_path.
    get_optimization_writer(job_id).set_last_results_path(results_dir.resolve())

    logger.info(
        "Started optimization job %s (PID: %s) for owner %s", job_id, pid, owner or "(none)"
    )
    return read_job_status(tracker, job_id)
