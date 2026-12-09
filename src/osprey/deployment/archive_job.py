"""Start the archive job in the virtual accelerator's image, and read its answer.

Seeding a stored archive and rewriting its event windows read every value from
the deployment's model, and a model's engine is installed in the virtual
accelerator's image alone. So that work is a job of that image
(:mod:`osprey.simulation.archive_job`), and the host only orchestrates it: it
decides whether there is work to do, starts the job, relays its progress and
takes its result. No process on the host builds the model.

The job is a service of the deployment's own compose project, rendered beside
the archive store's fragment into a file of its own
(:data:`ARCHIVE_JOB_COMPOSE_FILENAME`). No start names that file, so no ``up``
on any compose provider ever starts the service; an invocation that runs the
job adds the file to the deployment's compose files and runs the service once::

    <compose base> run --rm --no-deps -T archive-job '<request>'

On the compose project it inherits what the services beside it get: the
network the store answers on, the env chain its password is interpolated from,
the labels and proxy overrides of the invocation contract
(:func:`~osprey.deployment.compose_generator.compose_base_cmd`).

The request is the one argument, a JSON object. The answer is the job's
standard output, one JSON object per line — progress events, then one result or
one error — and everything else the invocation prints is diagnostics, spooled
under ``var/logs/`` like any other captured run. A job that reports an error
fails with the job's own words; a job that could not be started, or ended
without a result, fails naming what to check.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from osprey.deployment.subprocess_capture import run_answering
from osprey_connectors.logger import get_logger

logger = get_logger("deployment.archive_job")

__all__ = [
    "ARCHIVE_JOB_COMPOSE_FILENAME",
    "ARCHIVE_JOB_SERVICE",
    "ArchiveJobAnswer",
    "ArchiveJobError",
    "ArchiveJobInvocation",
    "archive_job_argv",
    "archive_job_compose_file",
    "run_archive_job",
]

#: The compose service key of the job.
ARCHIVE_JOB_SERVICE = "archive-job"

#: The rendered compose file that defines the job's service, beside the archive
#: store's own ``docker-compose.yml``. A file of its own because the service
#: must never be part of a start: compose has no portable way to declare a
#: service that ``up`` leaves alone, so the definition is kept out of every
#: ``up``'s file list instead.
ARCHIVE_JOB_COMPOSE_FILENAME = "docker-compose.archive-job.yml"

#: The ``deployed_services`` entry of the archive store, whose fragment directory
#: holds the job's.
_STORE_SERVICE = "mongodb"

#: The events of a job's answer.
_EVENTS = ("progress", "result", "error")

#: What an operator checks when the job could not be started or gave no answer.
_START_REMEDY = (
    "The job runs in the virtual accelerator's image, on this deployment's compose "
    "network: check that the deployment is up (`osprey status`), start it with "
    "`osprey up`, and re-run."
)


class ArchiveJobError(RuntimeError):
    """The archive job could not be started, or ended without a result."""


class ArchiveJobInvocation(NamedTuple):
    """How one deployment's archive job is started.

    Attributes:
        base_cmd: The compose argv up to, and not including, the subcommand,
            over the deployment's compose files and the job's own.
        env: The environment the invocation runs in.
        repo_root: The deployment repo root, under which the output is spooled.
    """

    base_cmd: tuple[str, ...]
    env: Mapping[str, str]
    repo_root: Path


def archive_job_compose_file(config: Mapping[str, Any], repo_root: Path | str) -> str | None:
    """The job's rendered compose file, relative to the repo root; ``None`` without one.

    The file is rendered exactly when the deployment runs the archive store, so
    a deployment that reads somebody else's store, or none, has no job.

    Args:
        config: The deployment's as-built config.
        repo_root: The deployment repo root.
    """
    if _STORE_SERVICE not in (config.get("deployed_services") or []):
        return None
    service = (config.get("services") or {}).get(_STORE_SERVICE)
    template_dir = service.get("path") if isinstance(service, Mapping) else None
    if not template_dir:
        return None
    # The store's own compose file is found the same way
    # (:func:`~osprey.deployment.compose_generator.find_existing_compose_files`).
    template_dir = str(template_dir)
    source_dir = (
        os.path.relpath(template_dir, repo_root)
        if os.path.isabs(template_dir)
        else os.path.normpath(template_dir)
    )
    relative = os.path.join(
        str(config.get("build_dir", "./build")), source_dir, ARCHIVE_JOB_COMPOSE_FILENAME
    )
    return relative if (Path(repo_root) / relative).is_file() else None


def archive_job_argv(base_cmd: Sequence[str], request: Mapping[str, Any]) -> list[str]:
    """The argv that runs the job once for ``request``.

    ``--rm`` leaves no container behind, ``--no-deps`` starts nothing else —
    the caller has decided what is running — and ``-T`` asks for no terminal,
    so the answer arrives as the plain lines the job wrote.
    """
    return [
        *base_cmd,
        "run",
        "--rm",
        "--no-deps",
        "-T",
        ARCHIVE_JOB_SERVICE,
        json.dumps(request, separators=(",", ":")),
    ]


class ArchiveJobAnswer:
    """The answer of one archive job, read event by event.

    Args:
        operation: The operation the job was asked for, for error messages.
        on_progress: Takes each progress event as it arrives.
    """

    def __init__(
        self,
        operation: object,
        on_progress: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._operation = operation
        self._on_progress = on_progress
        self._closing: dict[str, Any] = {}

    def take_line(self, line: str) -> bool:
        """Take one line of the job's standard output; ``False`` when it is not an event."""
        if not line.startswith("{"):
            return False
        try:
            event = json.loads(line)
        except ValueError:
            return False
        if not isinstance(event, dict) or event.get("event") not in _EVENTS:
            return False
        self.take(event)
        return True

    def take(self, event: Mapping[str, Any]) -> None:
        """Take one event: relay a progress event, keep a result or an error."""
        if event["event"] != "progress":
            self._closing = dict(event)
        elif self._on_progress is not None:
            try:
                self._on_progress(event)
            except Exception as exc:  # a progress line is never worth the job
                logger.debug("archive job progress callback failed: %s", exc)

    def result(self, returncode: int = 0, spool_path: Path | None = None) -> dict[str, Any]:
        """The job's result, once it has ended.

        Args:
            returncode: The exit status of the invocation that ran the job.
            spool_path: Where the invocation's diagnostics went, when spooled.

        Returns:
            The result event, without its ``event`` key.

        Raises:
            ValueError: The job refused the request; the message is the job's.
            RuntimeError: The job reported any other failure; the message is
                the job's.
            ArchiveJobError: The job could not be started, or ended without a
                result.
        """
        where = f" Its output is in {spool_path}." if spool_path else ""
        closing = self._closing
        if closing.get("event") == "error":
            message = str(closing.get("message") or "the archive job failed without a message")
            if closing.get("kind") == "ValueError":
                raise ValueError(message)
            raise RuntimeError(f"{message}{where}")
        if returncode != 0:
            raise ArchiveJobError(
                f"The archive job ({self._operation}) could not be run: the compose "
                f"invocation exited {returncode} without an answer.{where}\n{_START_REMEDY}"
            )
        if closing.get("event") != "result":
            raise ArchiveJobError(
                f"The archive job ({self._operation}) ended without a result.{where}\n"
                f"{_START_REMEDY}"
            )
        return {key: value for key, value in closing.items() if key != "event"}


def run_archive_job(
    invocation: ArchiveJobInvocation,
    request: Mapping[str, Any],
    *,
    on_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the job once and return its result.

    Args:
        invocation: How this deployment's job is started.
        request: The request (:mod:`osprey.simulation.archive_job`).
        on_progress: Takes each progress event as it arrives.

    Returns:
        The job's result (:meth:`ArchiveJobAnswer.result`).

    Raises:
        ValueError: The job refused the request; the message is the job's.
        RuntimeError: The job reported any other failure; the message is the job's.
        ArchiveJobError: The job could not be started, or ended without a result.
    """
    cmd = archive_job_argv(invocation.base_cmd, request)
    answer = ArchiveJobAnswer(request.get("op"), on_progress)
    logger.debug("Running command:\n    %s", " ".join(cmd))
    completed = run_answering(
        cmd,
        env=dict(invocation.env),
        spool_name=f"archive-job-{request.get('op', 'request')}",
        repo_root=invocation.repo_root,
        on_answer=answer.take_line,
    )
    return answer.result(completed.returncode, completed.spool_path)
