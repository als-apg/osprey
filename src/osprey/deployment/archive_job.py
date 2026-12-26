"""Start the archive job in the virtual accelerator's image, and read its answer.

The plots of a session history, the behaviour of a stored archive and the rewrite of
its event windows read every value from the deployment's model, and a model's
engine is installed in the virtual accelerator's image alone. So that work is a
job of that image (:mod:`osprey.simulation.archive_job`), and the host only
orchestrates it: it decides whether there is work to do, starts the job, relays
its progress and takes its result. No process on the host builds the model.

The job's services are rendered into a compose file of their own
(:func:`archive_job_compose_file`), wherever the deployment has work for them.
No start names that file, so no ``up`` on any compose provider ever starts
them; an invocation runs one of them once::

    <compose base> run --rm --no-deps -T <service> '<request>'

Which service, and over which files, follows from what the operation needs
(:func:`needs_store`):

- the plots need the image and the render and nothing else. They run
  ``archive-plots``, which joins no network, over the job's file alone, so
  they run whether or not anything of the deployment is up;
- the seed and the rewrite need the store. They run ``archive-job`` over the
  deployment's compose files and the job's, on the network the store answers
  on, with the password the env chain interpolates.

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
    "ARCHIVE_JOB_SERVICE",
    "ARCHIVE_PLOTS_SERVICE",
    "ArchiveJobAnswer",
    "ArchiveJobError",
    "ArchiveJobInvocation",
    "archive_job_argv",
    "archive_job_compose_file",
    "archive_job_service",
    "needs_store",
    "run_archive_job",
]

#: The compose service that writes the archiver store's history.
ARCHIVE_JOB_SERVICE = "archive-job"

#: The compose service that renders a session history's plots.
ARCHIVE_PLOTS_SERVICE = "archive-plots"

#: The operation that opens no store (:data:`osprey.simulation.session_artifacts.SESSION_PLOTS_OP`).
_PLOTS_OP = "session-plots"

#: The events of a job's answer.
_EVENTS = ("progress", "result", "error")

#: What an operator checks when a job of the store could not be started or gave no answer.
_STORE_REMEDY = (
    "The job runs in the virtual accelerator's image, on this deployment's compose "
    "network: check that the deployment is up (`osprey status`), start it with "
    "`osprey up`, and re-run."
)

#: The same for the plots, which need the image and nothing running.
_PLOTS_REMEDY = (
    "The job runs in the virtual accelerator's image and needs nothing of the deployment "
    "running: check that the image is on this host and was built by this OSPREY "
    "(`osprey build`, then `osprey up`, builds it)."
)


class ArchiveJobError(RuntimeError):
    """The archive job could not be started, or ended without a result."""


class ArchiveJobInvocation(NamedTuple):
    """How one archive job is started.

    Attributes:
        base_cmd: The compose argv up to, and not including, the subcommand,
            over the files the operation needs.
        env: The environment the invocation runs in.
        repo_root: The deployment repo root, under which the output is spooled.
    """

    base_cmd: tuple[str, ...]
    env: Mapping[str, str]
    repo_root: Path


def needs_store(request: Mapping[str, Any]) -> bool:
    """Whether the operation *request* names opens the archiver store."""
    return request.get("op") != _PLOTS_OP


def archive_job_service(request: Mapping[str, Any]) -> str:
    """The compose service that runs the operation *request* names."""
    return ARCHIVE_JOB_SERVICE if needs_store(request) else ARCHIVE_PLOTS_SERVICE


def archive_job_compose_file(config: Mapping[str, Any], repo_root: Path | str) -> str | None:
    """The job's rendered compose file, relative to the repo root; ``None`` without one.

    The build renders it wherever the deployment has work for the job
    (:func:`~osprey.deployment.compose_generator.archive_job_rendered`): a
    store it runs, or a session history that declares a plot.

    Args:
        config: The deployment's as-built config.
        repo_root: The deployment repo root.
    """
    from osprey.deployment.compose_generator import (
        ARCHIVE_JOB_TEMPLATE_DIR,
        COMPOSE_FILE_NAME,
        SERVICES_DIR,
    )

    relative = os.path.join(
        str(config.get("build_dir", "./build")),
        SERVICES_DIR,
        ARCHIVE_JOB_TEMPLATE_DIR,
        COMPOSE_FILE_NAME,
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
        archive_job_service(request),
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
        self._remedy = _PLOTS_REMEDY if operation == _PLOTS_OP else _STORE_REMEDY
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
                f"invocation exited {returncode} without an answer.{where}\n{self._remedy}"
            )
        if closing.get("event") != "result":
            raise ArchiveJobError(
                f"The archive job ({self._operation}) ended without a result.{where}\n"
                f"{self._remedy}"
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
