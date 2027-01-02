"""Results API router.

Provides endpoints for browsing historical runs and restoring their setpoints.
"""

import hashlib
import json
import logging
from collections.abc import Callable
from typing import Any, NamedTuple, TypeVar, cast, get_args

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status

from osprey_optimizer.api.dependencies import get_job_tracker
from osprey_optimizer.api.environment_ops import (
    apply_variables_to_environment,
    guard_built_environment_write,
    is_sim_target,
)
from osprey_optimizer.api.job_tracker import JobTracker
from osprey_optimizer.api.manual_authorization import authorize_manual_write
from osprey_optimizer.api.owner import OWNER_HEADER, owner_from_header
from osprey_optimizer.api.security import require_launch_token
from osprey_optimizer.environments.limits_state import limits_refusals
from osprey_optimizer.environments.spec import reason_of
from osprey_optimizer.models.api import (
    HistoricalRunDetails,
    RestorePreviewResponse,
    RestoreResponse,
    ResultInfo,
)
from osprey_optimizer.models.config import ControlTarget, machine_config
from osprey_optimizer.models.protocols import EnvironmentProtocol
from osprey_optimizer.results import (
    build_run_details,
    is_of_environment,
    load_results,
    read_environment_snapshot,
    results_root,
    scan_result_infos,
)
from osprey_optimizer.services.plugin_registry import EnvironmentSnapshot
from osprey_optimizer.utils.numeric import is_usable_setpoint_number

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/results", tags=["results"])


@router.get("", response_model=list[ResultInfo])
def list_results(
    environment_id: str | None = Query(
        default=None, description="Only the runs made from the environment with this id."
    ),
) -> list[ResultInfo]:
    """List available historical runs, newest first."""
    try:
        runs = scan_result_infos()
        if environment_id is None:
            return runs
        return [run for run in runs if is_of_environment(run, environment_id)]
    except Exception as e:
        logger.exception("Failed to list results")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to list results: {e}",
        ) from e


_T = TypeVar("_T")


def _load_run_or_404(run_id: str, loader: Callable[[str], _T]) -> _T:
    """Traversal-guard ``run_id`` and run *loader* on it, mapping errors to HTTP codes.

    404 for identifiers that escape the results root (path traversal / absolute
    paths; legitimate identifiers are relative "<env>/<run>") or for missing
    runs; 500 with detail for any other load failure.
    """
    root = results_root().resolve()
    if not (root / run_id).resolve().is_relative_to(root):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found"
        )
    try:
        return loader(run_id)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found"
        ) from e
    except Exception as e:
        logger.exception("Failed to load results for '%s'", run_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load results: {e}",
        ) from e


class _Restore(NamedTuple):
    """What a restore of one run writes, and where."""

    environment_name: str
    target: ControlTarget
    values: dict[str, float]
    snapshot: EnvironmentSnapshot
    env_config: dict[str, Any]

    def build(self) -> EnvironmentProtocol:
        """The environment the run worked from, on the target it drove."""
        return self.snapshot.build(self.env_config)


def _resolve_restore(run_id: str) -> _Restore:
    """What restoring run ``run_id`` writes: its starting values, to the channels it wrote.

    The target is the one the run itself drove: its starting values belong to
    that machine and to no other. Raises the same 404/409 HTTPExceptions the
    restore endpoint surfaces. Performs no machine write — shared by restore
    (POST) and restore-preview (GET).
    """
    _data, _best, config = _load_run_or_404(run_id, load_results)

    cfg = dict(config)
    snapshots = cfg.get("snapshots")
    snapshot = snapshots.get("initial") if isinstance(snapshots, dict) else None
    if not isinstance(snapshot, dict):
        snapshot = None
    environment_name = cfg.get("environment_name")
    target = cfg.get("control_target")
    tuned = cfg.get("variables")
    if not snapshot:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' has no initial snapshot",
        )
    if not environment_name or not tuned:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' config is missing environment or variables",
        )
    if target not in get_args(ControlTarget):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' config does not record the control target it ran on",
        )

    missing = [name for name in tuned if name not in snapshot]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' snapshot is missing tuned variables: {', '.join(missing)}",
        )
    # Snapshot values come straight from json.load (Any); only a finite real
    # number may become a setpoint write — the annotation alone must not vouch.
    restore_values: dict[str, float] = {}
    unusable: list[str] = []
    for name in tuned:
        value = snapshot[name]
        if is_usable_setpoint_number(value):
            restore_values[name] = float(value)
        else:
            unusable.append(name)
    if unusable:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' snapshot has non-numeric or non-finite values for: {', '.join(unusable)}",
        )
    restore = _Restore(
        environment_name,
        cast(ControlTarget, target),
        restore_values,
        _snapshot_or_409(run_id),
        {**(cfg.get("environment_config") or {}), **machine_config(cast(ControlTarget, target))},
    )
    _require_same_channels(run_id, restore)
    return restore


def _snapshot_or_409(run_id: str) -> EnvironmentSnapshot:
    """The environment the run worked from. Without it nothing says which channels it wrote."""
    try:
        snapshot = read_environment_snapshot(run_id)
    except (OSError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' cannot be restored: its environment cannot be read: {reason_of(e)}",
        ) from e
    if snapshot is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Run '{run_id}' cannot be restored: it does not record which channels it wrote. "
                "It was made before runs kept their environment."
            ),
        )
    return snapshot


def _require_same_channels(run_id: str, restore: _Restore) -> None:
    """409 unless every knob to restore is still the channel the run wrote.

    A file's content is in the snapshot, so its knobs always are. A plugin is
    built from the code installed now, which may map a knob elsewhere.
    """
    try:
        knobs = restore.build().variables
    except Exception as e:  # plugin code may raise anything
        logger.warning("The environment of run '%s' cannot be built", run_id, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' cannot be restored: {reason_of(e)}",
        ) from e
    moved = []
    for name in restore.values:
        was = restore.snapshot.channels.get(name)
        now = knobs[name].setpoint_pv if name in knobs else None
        if was is None or was != now:
            moved.append(f"{name} was {was or 'no knob'} in the run and is {now or 'no knob'} now")
    if moved:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' cannot be restored: {'; '.join(moved)}",
        )


def _require_within_limits(run_id: str, restore: _Restore) -> None:
    """409 when the channel limits, as they are now, refuse a value to restore.

    The connector refuses such a write as well, channel by channel; asked here,
    a restore of several knobs is refused whole.
    """
    knobs = restore.build().variables
    written = {
        name: knobs[name].model_copy(update={"min_value": value, "max_value": value})
        for name, value in restore.values.items()
    }
    if refusals := limits_refusals(written, target=restore.target):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' cannot be restored: {'; '.join(refusals)}",
        )


def _restore_token(values: dict[str, float]) -> str:
    """Stable hash of the values a restore would write.

    Canonical JSON (sorted keys, fixed separators) so the same value-set always
    yields the same token regardless of dict ordering. Used as the preview->restore
    handshake token; it is a footgun guard, not an auth credential.
    """
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Two non-greedy segments, not "{run_id:path}": a greedy param would swallow the
# three-segment /restore and /restore-preview URLs regardless of declaration order.


# sync def: blocking disk I/O (load_results) + blocking env write -> FastAPI threadpool
@router.post(
    "/{env}/{timestamp}/restore",
    response_model=RestoreResponse,
    dependencies=[Depends(require_launch_token)],
)
def restore_run_initial(
    env: str,
    timestamp: str,
    confirm_token: str | None = Query(
        default=None,
        description="Hash from a prior restore-preview; required for non-sim environments.",
    ),
    override_unhealthy: bool = Query(default=False),
    tracker: JobTracker = Depends(get_job_tracker),
    x_osprey_owner: str | None = Header(default=None, alias=OWNER_HEADER),
) -> RestoreResponse:
    """Restore a run's tuned variables to their initial (run-start) values, on the
    target the run drove and the channels it wrote.

    The environment is the one kept with the run, whatever has its name by now.
    ``409`` for a run that kept none, for a plugin that now maps one of these
    variables to another channel, and for a value the channel limits, as they are
    now, refuse.

    A run on a real target (standin, live) requires ``confirm_token`` to match the
    hash of the values a prior ``restore-preview`` returned; a run on the virtual
    accelerator proceeds with no token.

    The restore is never automatic and never part of a run's budget: it goes out
    under a write authorization of its own for the recorded start values, for the
    login ``X-Osprey-Owner`` names (:mod:`~osprey_optimizer.api.manual_authorization`).
    Below that login's ``allowed`` switch it answers ``403`` and writes nothing.

    A knob farther from its start value than its largest change per write gets there
    in several writes. That change is the smaller of the one in the run's environment
    and the one in the channel limits as they are now. A move that stops on its way
    answers with an error whose detail has ``interrupted_move``, where it left the knobs.
    """
    run_id = f"{env}/{timestamp}"
    resolved = _resolve_restore(run_id)
    environment_name, target, restore_values = resolved[:3]
    guard_built_environment_write(
        environment_name, target, tracker, resolved.build, override_unhealthy=override_unhealthy
    )
    _require_within_limits(run_id, resolved)
    if not is_sim_target(target):
        expected = _restore_token(restore_values)
        if confirm_token != expected:
            raise HTTPException(
                status_code=status.HTTP_428_PRECONDITION_REQUIRED,
                detail=(
                    "preview required before restoring a real environment; "
                    "GET restore-preview first and resubmit its preview_token as confirm_token"
                ),
            )
    environment = resolved.build()

    def restore() -> RestoreResponse:
        apply_variables_to_environment(environment, environment_name, restore_values)
        return RestoreResponse(
            environment=environment_name,
            control_target=target,
            restored=restore_values,
            count=len(restore_values),
        )

    return authorize_manual_write(
        env=environment,
        variables=restore_values,
        target=target,
        execution_mode=None,
        owner=owner_from_header(x_osprey_owner),
        label=f"restore {run_id}",
        write=restore,
    )


# sync def: blocking disk I/O (load_results); no machine write
@router.get("/{env}/{timestamp}/restore-preview", response_model=RestorePreviewResponse)
def preview_run_restore(env: str, timestamp: str) -> RestorePreviewResponse:
    """Return the values a Restore would write, without writing them."""
    resolved = _resolve_restore(f"{env}/{timestamp}")
    return RestorePreviewResponse(
        environment=resolved.environment_name,
        control_target=resolved.target,
        values=resolved.values,
        count=len(resolved.values),
        preview_token=_restore_token(resolved.values),
    )


@router.get("/{env}/{timestamp}", response_model=HistoricalRunDetails)
def get_result_details(env: str, timestamp: str) -> HistoricalRunDetails:
    """Get detailed data for a specific run."""
    return _load_run_or_404(f"{env}/{timestamp}", build_run_details)
