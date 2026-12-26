"""Service for running optimization execution."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from osprey_optimizer.environments.write_authority import (
    WriteAuthority,
    install_process_authority,
)
from osprey_optimizer.events import (
    EventBus,
    EventCallback,
    EventType,
    IterationCompletedData,
    OptimizationEvent,
    OptimizationStartedData,
)
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.exceptions import (
    AuthorizationEndedError,
    CancellationError,
    RestoreFailedError,
)
from osprey_optimizer.models.protocols import EnvironmentFactory
from osprey_optimizer.models.types import BestPoint

from ..optimization.best_point import build_best_point
from ..optimization.evaluation import Evaluator
from ..optimization.state import OptimizationStateWriter, get_optimization_writer
from ..optimization.types import OptimizationResult
from ..results import (
    results_root,
    save_early_results,
    save_optimization_results,
)
from ..utils.cancellation import CancellationToken, get_cancellation_token
from ..utils.control import check_cancellation_token
from ..utils.log_capture import LogCaptureHandler, capture_logs
from ..utils.redis_client import ping_redis
from .orchestration import (
    OptimizationEngine,
    RunnerServices,
    apply_best_point,
    read_current_setpoints,
    require_objective,
    resolve_environment,
)
from .result_pipeline import ParquetResultWriter, process_results
from .write_authorization import RunAuthorization

logger = logging.getLogger(__name__)


@dataclass
class InitialStateResult:
    """Result of measuring the initial machine state."""

    initial_point: dict[str, float]
    env_metadata: dict[str, Any]
    start_values: dict[str, float]
    """The tuned variables' setpoints before the run moved anything: what a restore writes."""


class ExecutionService:
    """Service for running optimization execution.

    This class orchestrates optimization execution, state management,
    and results handling in a headless environment (Worker).
    """

    def __init__(
        self,
        results_dir: Path | None = None,
        control_key: str | None = None,
        specific_run_dir: Path | None = None,
        *,
        environment_factory: EnvironmentFactory,
    ) -> None:
        """Initialize the execution service.

        Args:
            environment_factory: Builds the run's environment, for the baseline, the
                search and the last write alike. The worker's builds it from the
                snapshot the start checked, so no edit made since reaches the run.
            results_dir: Directory for saving results. If None, defaults to :func:`results_root`.
            control_key: Redis key for pause/resume/cancel coordination.
                Must be a job-scoped key (e.g. the job_id). If None or empty,
                raises ValueError.
            specific_run_dir: If provided, this specific directory is used for output instead of
                              creating a new timestamped one. This bypasses the default
                              structure creation.
        """
        base_dir = results_dir if results_dir is not None else results_root()
        self._results_dir = base_dir.resolve()
        self._results_dir.mkdir(parents=True, exist_ok=True)

        self._specific_run_dir = specific_run_dir.resolve() if specific_run_dir else None

        if not control_key:
            raise ValueError("control_key is required for ExecutionService — pass a job-scoped key")
        self._control_state_key = control_key
        self._environment_factory = environment_factory
        self._authorization: RunAuthorization | None = None

        self._cancellation_token: CancellationToken | None = None
        self._poll_interval = 0.2

        self._init_state_persistence()

    def _init_state_persistence(self) -> None:
        """Initialize Redis client + optimization state writer for this job.

        Raises if the connection cannot be established — callers must not
        silently degrade to a no-Redis mode.
        """
        ping_redis()
        self._writer: OptimizationStateWriter = get_optimization_writer(self._control_state_key)
        logger.info("Connected to Redis for optimization control state")

    def _create_apply_fn(
        self,
        config: OptimizationConfig,
    ) -> Callable[[OptimizationResult], BestPoint]:
        """Create function to apply best point to machine."""

        def apply_best_point_fn(result: OptimizationResult) -> BestPoint:
            """Apply the best optimization result to the environment."""
            logger.info("Applying best point to machine...")
            _, env = resolve_environment(config, self._environment_factory)

            best_point = apply_best_point(env, result)

            logger.info("Best point applied successfully")
            return best_point

        return apply_best_point_fn

    def _restore_on_completion(
        self, config: OptimizationConfig, start_values: dict[str, float]
    ) -> None:
        """Write a finished run's starting setpoints back (``on_complete: restore``).

        Only the variables this run tuned, through the same checked connector
        every other write took. A run that stops early (cancelled or failed)
        never comes here: it leaves the machine where it is, and restoring it is
        the operator's call, through the results restore endpoint. A readonly
        run wrote nothing, so there is nothing to undo.

        Raises:
            RestoreFailedError: The write back failed; the job ends as ERROR.
        """
        if config.execution_mode == "readonly":
            logger.info("Readonly run: nothing to restore")
            return
        if not start_values:
            logger.info("No variables were tuned; nothing to restore")
            return
        logger.info("Restoring %d starting setpoint(s): %s", len(start_values), start_values)
        try:
            _, env = resolve_environment(config, self._environment_factory)
            with env:
                env.set_variables(start_values)
        except Exception as exc:
            logger.exception("Restoring the starting setpoints failed")
            raise RestoreFailedError(
                f"The run finished, and writing its starting setpoints back failed: {exc}. "
                "Some, all or none of them were written; check the machine before the next run."
            ) from exc
        logger.info("Starting setpoints restored")

    def _get_cancellation_token(self) -> CancellationToken:
        """Get or create cancellation token for run control.

        Raises if Redis is unavailable — cross-worker cancel/pause is
        required for correctness (without it, user cancel/pause requests
        silently no-op). Callers must handle the failure; do not fall
        back to a no-token mode.
        """
        if self._cancellation_token is None:
            self._cancellation_token = get_cancellation_token(
                self._control_state_key,
                poll_interval=self._poll_interval,
            )
        return self._cancellation_token

    def _reset_state_for_run(self, config: OptimizationConfig) -> None:
        """Reset state for new optimization run.

        Leaves the status alone: the launcher set RUNNING before spawning, and a
        pause or cancel that landed since must not be overwritten.
        """
        self._writer.set_error_message(None)

        if self._specific_run_dir:
            self._writer.set_last_results_path(self._specific_run_dir)
        else:
            self._writer.set_last_results_path(None)

        self._writer.set_data(None)
        self._writer.set_write_authorization(None)
        self._writer.set_objective_name(config.objective_name)
        self._writer.set_environment_name(config.environment_name)
        self._writer.set_variable_names(None)  # Will be set in _measure_initial_state

    def _measure_initial_state(self, config: OptimizationConfig) -> InitialStateResult:
        """Capture the initial state of machine variables and the objective value.

        Raises:
            ValueError: If ``config.environment_name`` is missing, or the
                configured objective is not present in the environment.
            OptimizerConnectionError: If required variable PVs cannot be read.
            UnusableEnvironmentError: If the environment is a plugin that is no
                longer the one the start checked.
            Exception: Any other failure raised by environment loading,
                ``env.get_setpoints``, or the objective measurement.

        There is no safe way to proceed without an initial state, so callers
        must translate failures into an ``OPTIMIZATION_ERROR`` status rather
        than running with an empty baseline.
        """
        environment_name, env = resolve_environment(config, self._environment_factory)

        with env:
            active_variables = config.variables or list(env.variables.keys())
            self._writer.set_variable_names(active_variables)

            # The starting point is the setpoints as found, read before anything
            # is written: it is what a manual restore writes back, so it must be
            # the values the operator left, not the readbacks.
            all_variable_names = list(env.variables.keys())
            all_initial_values = read_current_setpoints(env, all_variable_names)
            active_initial_values = {
                k: v for k, v in all_initial_values.items() if k in active_variables
            }

            objective_name = require_objective(env, config.objective_name, environment_name)

            objective_meta = env.observables[objective_name]
            direction = config.objective_direction or objective_meta.direction
            # Write the resolved direction back so every config.json persisted
            # from here on records the direction the run actually used.
            config.objective_direction = direction
            self._writer.set_objective_direction(direction)

            # Measured where the machine already is: no write before the run
            # starts searching.
            objective_result = Evaluator(env, objective_name).measure()

            initial_point = {**active_initial_values, **objective_result}

        self._writer.save_snapshot("initial", initial_point)

        # feeds the enriched result summary
        var_fields = {"description", "units", "step_size"}
        var_meta = {
            name: env.variables[name].model_dump(include=var_fields)
            for name in all_variable_names
            if name in env.variables
        }
        obs_fields = {"description", "units", "direction", "target_value"}
        obs_meta = {
            name: meta.model_dump(include=obs_fields) for name, meta in env.observables.items()
        }
        env_metadata: dict[str, Any] = {"variables": var_meta, "observables": obs_meta}
        self._writer.save_metadata(env_metadata)

        # only observables define targets
        target_dict = {
            name: meta.target_value
            for name, meta in env.observables.items()
            if meta.target_value is not None
        }
        if target_dict:
            self._writer.save_snapshot("target", target_dict)

        initial_objective = initial_point.get(objective_name)
        logger.info("Captured initial state with objective: %s", initial_objective)
        return InitialStateResult(
            initial_point=initial_point,
            env_metadata=env_metadata,
            start_values=active_initial_values,
        )

    def _setup_event_handling(
        self, on_event: EventCallback | None, log_handler: LogCaptureHandler
    ) -> EventBus:
        """Configure the event bus and subscribe default listeners.

        Takes the live ``log_handler`` so the listener can only ever be built —
        and subscribed — once log capture is running.
        """
        event_bus = EventBus()

        on_event_listener = self._create_event_listener(on_event, log_handler)

        event_bus.subscribe_all(on_event_listener)

        return event_bus

    def _resolve_output_dir(self, config: OptimizationConfig) -> Path:
        """Return the directory results should be written to for this run."""
        if self._specific_run_dir:
            logger.info("Using pre-initialized run directory: %s", self._specific_run_dir)
            return self._specific_run_dir

        if not config.environment_name:
            raise ValueError("config.environment_name is required.")

        output_dir = self._results_dir / config.environment_name
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _save_partial_results(self, config: OptimizationConfig, output_dir: Path) -> Path | None:
        """Save whatever data has been accumulated so far to disk.

        Called on cancellation so that partial results are not lost.
        """
        data = self._writer.get_data()
        if data is None or data.is_empty():
            logger.info("No partial data to save")
            return None

        objective = config.objective_name
        if objective is None or objective not in data.columns:
            logger.warning(
                "Objective '%s' not in partial data columns; skipping best_point", objective
            )
            best_point: BestPoint = {}
        else:
            direction = config.objective_direction
            if direction is None:
                # _measure_initial_state resolves and writes this back before the
                # first iteration; any partial data implies it has already run.
                raise ValueError(
                    "objective_direction unresolved; cannot select a partial best point"
                )
            if config.variables:
                variable_names = config.variables
            else:
                # The active names were recorded by _measure_initial_state; never
                # infer them from data columns, which also carry bookkeeping/
                # constraint/fixed-feature columns (#106).
                recorded = self._writer.get_variable_names()
                if recorded is None:
                    raise ValueError(
                        "variable_names not recorded in state; cannot select a partial best point"
                    )
                variable_names = recorded
            best_point = build_best_point(data, objective, variable_names, direction=direction)

        run_dir = save_optimization_results(
            data,
            best_point,
            config,
            output_dir=output_dir,
            job_id=self._control_state_key,
        )
        logger.info("Saved partial results (%d rows) to %s", len(data), run_dir)
        self._writer.set_last_results_path(run_dir)
        return run_dir

    def _begin_write_authority(self, config: OptimizationConfig, token: CancellationToken) -> None:
        """Make every write of this worker go out only under the run's write authorization.

        Installed before anything opens a connector: until the run holds its
        authorization every write is refused before a connector is asked, and
        once it has ended every write is refused again. A readonly run asks for
        none, and its writes meet the connector's ``readonly_run``.
        """
        authority = WriteAuthority(required=config.execution_mode is None)
        install_process_authority(authority)
        self._authorization = RunAuthorization(
            authority,
            publish=self._writer.set_write_authorization,
            check_cancellation=token.check_cancellation,
        )

    def _end_write_authority(self) -> None:
        """Release the run's authorization; nothing of this worker writes after it."""
        if self._authorization is not None:
            self._authorization.release()
            self._authorization = None

    def _cleanup_after_run(self) -> None:
        """Cleanup after optimization run."""
        self._end_write_authority()
        self._cancellation_token = None

    @staticmethod
    def _save_logs_to_file(results_dir: Path | None, log_handler: LogCaptureHandler | None) -> None:
        """Save captured logs to a file in the results directory.

        Args:
            results_dir: Directory to save logs to, or None to skip.
            log_handler: Log capture handler with buffered messages, or None to skip.
        """
        if results_dir is None or log_handler is None:
            return
        try:
            logs = log_handler.get_logs()
            if logs:
                (results_dir / "logs.txt").write_text(logs)
                logger.info("  - Logs: %s", results_dir / "logs.txt")
        except Exception as e:
            logger.warning("Failed to save logs to file: %s", e)

    def start_optimization(
        self,
        config: OptimizationConfig,
        *,
        on_event: EventCallback | None = None,
    ) -> Path | None:
        """Start and run optimization.

        Does domain work only (results path, partial-results-on-cancel, what the
        machine is left at) and lets the outcome propagate: returns the results
        dir on success, re-raises on cancel/error. The wrapping
        ``JobLifecycle.__exit__`` is the single owner of terminal status — this
        method does not write it.

        What a finished run leaves the machine at is ``on_complete``'s. A run
        that is cancelled or fails leaves it where it is: no write follows a
        stop, and the operator restores the starting setpoints, recorded before
        the first write, through the results restore endpoint if they want them.

        Every write goes out under the run's one write authorization
        (:mod:`~osprey_optimizer.services.write_authorization`), asked for once
        the run's windows and evaluation count are resolved and held to the
        end of its completion write. A run whose authorization ends (budget
        spent, stopped, lapsed) or never comes ends there, its results so far
        saved, with ``AuthorizationEndedError``.

        Returns:
            Path to the results directory on success.

        Raises:
            CancellationError: if the run was cancelled; partial results are saved
                first so the lifecycle classifies it as CANCELLED, not ERROR.
            AuthorizationEndedError: if the run's write authorization ended or
                was never had; partial results are saved first.
            RestoreFailedError: if ``on_complete: restore`` could not write the
                starting setpoints back.
            Exception: any other failure, propagated verbatim. Optimizer-backend
                failures already arrive as ``OptimizerError`` from the adapter.
        """
        self._reset_state_for_run(config)

        output_dir: Path | None = None
        results_dir: Path | None = None
        # The run directory the results were saved to, as soon as they are:
        # a stop inside process_results, after its write (the checkpoint, the
        # apply's write meeting an ended authorization), leaves results_dir
        # unassigned, and the results must not be re-saved as partial.
        saved: list[Path | None] = []
        log_handler: LogCaptureHandler | None = None
        try:
            with capture_logs() as log_handler:
                token = self._get_cancellation_token()
                self._begin_write_authority(config, token)
                # A pause or cancel can land while the worker is still spawning
                # (~15 s of imports): the launcher sets RUNNING first, so both are
                # accepted. The token is this job's alone and starts clear, so it
                # is honoured here as found, never reset.
                check_cancellation_token(token)

                initial_state = self._measure_initial_state(config)

                if self._specific_run_dir:
                    save_early_results(
                        self._specific_run_dir,
                        initial_state.initial_point,
                        initial_state.env_metadata,
                        config=config,
                    )

                event_bus = self._setup_event_handling(on_event, log_handler)

                output_dir = self._resolve_output_dir(config)
                services = RunnerServices(
                    cancellation_token=token,
                    event_bus=event_bus,
                    authorize=self._authorization.acquire if self._authorization else None,
                )

                check_cancellation_token(token)

                engine = OptimizationEngine(
                    config,
                    environment_factory=self._environment_factory,
                    services=services,
                    job_id=self._control_state_key,
                    initial_point=initial_state.initial_point,
                )
                result = engine.run()

                results_dir = process_results(
                    result,
                    writer=ParquetResultWriter(),
                    output_dir=output_dir,
                    apply_fn=self._create_apply_fn(config),
                    apply_best_point=config.on_complete == "apply_best",
                    check_cancellation=token.check_cancellation,
                    wait_if_paused=token.wait_if_paused,
                    on_saved=saved.append,
                )
                if config.on_complete == "restore":
                    # The same checkpoint process_results takes before its own
                    # write: a cancel that lands after the results are saved
                    # still means no further write.
                    token.check_cancellation()
                    token.wait_if_paused()
                    self._restore_on_completion(config, initial_state.start_values)

                self._writer.set_last_results_path(results_dir)

        except (CancellationError, AuthorizationEndedError):
            # A cancel, and a write authorization that ended (its budget spent,
            # a person's stop, a lapsed lease): the run stops where it is and
            # writes nothing more, but what it measured is its record.
            if saved:
                # Stopped after the results were saved — in process_results
                # (its checkpoint, or apply_best's write refused) or before the
                # restore: they are the run's whole record, so they stand, and
                # only on_complete's write was skipped.
                results_dir = saved[0]
                if results_dir is not None:
                    self._writer.set_last_results_path(results_dir)
            elif results_dir is not None:
                self._writer.set_last_results_path(results_dir)
            elif output_dir:
                results_dir = self._save_partial_results(config, output_dir)
            raise
        finally:
            self._save_logs_to_file(results_dir, log_handler)
            self._cleanup_after_run()

        return results_dir

    def _create_event_listener(
        self, on_event: EventCallback | None, log_handler: LogCaptureHandler
    ) -> Callable[[OptimizationEvent], None]:
        """Create the event listener that persists data/logs and forwards events.

        ``log_handler`` is captured in the closure rather than read off the
        service: ``EventBus.emit`` isolates subscribers by swallowing their
        exceptions, so a listener that could fail on missing state would take
        the job's live log stream down silently.
        """

        def on_event_listener(event: OptimizationEvent) -> None:
            """Handle optimization events and update state."""
            if event.type == EventType.ITERATION_COMPLETED and isinstance(
                event.data, IterationCompletedData
            ):
                self._writer.set_data(event.data.data)
                self._writer.set_total_evaluations(event.data.total)

            if (
                event.type == EventType.OPTIMIZATION_STARTED
                and isinstance(event.data, OptimizationStartedData)
                and event.data.variable_bounds is not None
            ):
                self._writer.set_variable_bounds(event.data.variable_bounds)

            self._writer.save_logs(log_handler.get_logs())
            if on_event:
                on_event(event)

        return on_event_listener
