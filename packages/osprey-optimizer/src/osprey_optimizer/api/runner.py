import functools
import logging
from pathlib import Path
from typing import Any

from osprey_optimizer.api.job_tracker import JobLifecycle
from osprey_optimizer.api.owner import stamp_owner
from osprey_optimizer.config.logging import setup_logging
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.services.execution import ExecutionService
from osprey_optimizer.services.plugin_registry import EnvironmentSnapshot
from osprey_optimizer.utils.process import install_worker_signal_handlers

logger = logging.getLogger(__name__)


def run_optimization_process(
    job_id: str,
    config_dict: dict[str, Any],
    results_dir: str | None = None,
    owner: str | None = None,
    environment: dict[str, Any] | None = None,
) -> None:
    """Execute the optimization process in a background job, for *owner*.

    The owner is stamped first, before anything opens a connector: every
    connector-host child this worker spawns inherits it, and the verdict this
    process takes over them names the same login, as a dispatch job's does.

    *environment* is a dump of the :class:`EnvironmentSnapshot` the start checked.
    The run works from it alone and never asks the registry what the name in its
    config means now; without one the job ends as an error.
    """
    stamp_owner(owner)
    setup_logging(level=logging.INFO)
    # Before anything can write: a SIGTERM from here on stops the run through
    # the cancel path instead of ending the worker wherever it is.
    install_worker_signal_handlers()
    logger.info(
        "Starting background optimization process %s for owner %s", job_id, owner or "(none)"
    )

    with JobLifecycle(job_id):
        # config_dict is a dump of OptimizationConfig; validating it again
        # re-applies its defaults and validators.
        try:
            config = OptimizationConfig.model_validate(config_dict)
            snapshot = EnvironmentSnapshot.model_validate(environment)
        except Exception:
            logger.exception("Invalid configuration passed to optimization process")
            raise

        logger.info("Configured job %s (Environment: %s)", job_id, config.environment_name)

        # job_id doubles as the control key so API/Web can pause/cancel this run.
        service = ExecutionService(
            control_key=job_id,
            specific_run_dir=Path(results_dir) if results_dir else None,
            # The largest changes per write the review showed, for every build of the run.
            environment_factory=functools.partial(
                snapshot.build_checked, max_steps=config.max_steps
            ),
        )

        results_path = service.start_optimization(config)

        if results_path:
            logger.info("Optimization process %s completed. Results at %s", job_id, results_path)
        else:
            logger.warning("Optimization process %s finished without results", job_id)
