"""Run the archive job inside the test process, through its own request and answer.

A deployment starts the job in the virtual accelerator's image
(:mod:`osprey.deployment.archive_job`). A test has no such image, so
:func:`in_process_archive_job` stands in for the compose invocation alone: the
request still crosses as JSON, the job's own operations run on it
(:func:`osprey.simulation.archive_job.execute`), and the answer is read by the
reader the host uses, so a refusal reaches the caller exactly as a real job's
would.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from osprey.deployment.archive_job import ArchiveJobAnswer
from osprey.simulation import archive_job

if TYPE_CHECKING:
    from osprey.simulation.session_artifacts import ArtifactPayload
    from osprey_connectors.simulation.archive import ArchiveComposite
    from osprey_facility.sessions import ResolvedSession

__all__ = [
    "RecordedArchiveJob",
    "base_seed_archive",
    "deploy_archive_jobs_in_process",
    "in_process_archive_job",
    "project_archive_jobs_in_process",
    "seeded_session_artifacts",
]


class RecordedArchiveJob:
    """The archive job of one project, run in process; keeps every request it was given.

    Args:
        project_dir: The project the job reads, as its container reads the
            mounted render.
        store: Resolves the store's connection parameters; ``None`` resolves
            them as the host does, from the project's config and ``.env``.
        config: The config the job reads; ``None`` loads the project's own.
        timeline: Takes an entry each time a start asks for the job's image.
    """

    def __init__(
        self,
        project_dir: Path | str,
        store: Callable[[], dict[str, Any]] | None = None,
        config: Mapping[str, Any] | None = None,
        timeline: list[str] | None = None,
    ) -> None:
        self.project_dir = Path(project_dir)
        self.requests: list[dict[str, Any]] = []
        self._store = store
        self._config = config
        self._timeline = timeline

    def ensure_image(self) -> None:
        """Stand in for a start's build of the image the job runs; noted in the timeline."""
        if self._timeline is not None:
            self._timeline.append("archive job image")

    def __call__(
        self,
        request: Mapping[str, Any],
        *,
        on_progress: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        from osprey.simulation.apply import _config_file, archiver_store_connection
        from osprey_connectors.config import load_config

        crossed = json.loads(json.dumps(request))
        self.requests.append(crossed)
        config = (
            load_config(str(_config_file(self.project_dir)))
            if self._config is None
            else self._config
        )

        def host_store() -> dict[str, Any]:
            store = archiver_store_connection(config, self.project_dir)
            if store is None:
                raise RuntimeError("the test project names no archive store")
            return store

        answer = ArchiveJobAnswer(crossed.get("op"), on_progress)

        def emit(event: dict[str, Any]) -> None:
            answer.take(json.loads(json.dumps(event)))

        archive_job.answer(
            emit,
            lambda: archive_job.execute(
                crossed,
                project_dir=self.project_dir,
                config=config,
                store=self._store or host_store,
                emit=emit,
            ),
        )
        return answer.result()


def in_process_archive_job(
    project_dir: Path | str, store: Callable[[], dict[str, Any]] | None = None
) -> RecordedArchiveJob:
    """The archive job of ``project_dir``, run in this process."""
    return RecordedArchiveJob(project_dir, store)


def project_archive_jobs_in_process(monkeypatch: pytest.MonkeyPatch) -> list[RecordedArchiveJob]:
    """Run every built project's archive job in process instead of through compose.

    Replaces the one function that builds a project's compose invocation
    (:func:`osprey.deployment.container_lifecycle.project_archive_job`), so a
    caller that names no runner of its own — ``osprey sim apply`` — reaches the
    job's real operations.

    Returns:
        The jobs handed out, in order, each holding the requests it was given.
    """
    from osprey.deployment import container_lifecycle

    handed: list[RecordedArchiveJob] = []

    def project_archive_job(
        project_dir: Path | str, config: Mapping[str, Any]
    ) -> RecordedArchiveJob:
        del config
        job = RecordedArchiveJob(project_dir)
        handed.append(job)
        return job

    monkeypatch.setattr(container_lifecycle, "project_archive_job", project_archive_job)
    return handed


def base_seed_archive(config: dict[str, Any], project_dir: Path | str) -> ArchiveComposite:
    """The archive composite a deploy's base seed is written from.

    The two halves of a deploy's seed, joined: the host reads the active set
    and anchor from the scenario state
    (:func:`osprey.deployment.container_lifecycle._archive_seed_state`) and the
    job builds the composite of that state. The caller closes it.
    """
    from osprey.deployment import container_lifecycle

    _addresses, names, applied_at_s = container_lifecycle._archive_seed_state(
        config, Path(project_dir)
    )
    return archive_job.open_archive(Path(project_dir), names, applied_at_s)


def seeded_session_artifacts(
    project_dir: Path | str,
    names: Sequence[str],
    scenario: str,
    sessions: Sequence[ResolvedSession],
    anchor: datetime,
) -> dict[tuple[str, str], ArtifactPayload]:
    """Every artifact of ``scenario``'s sessions, as a deploy seeds them.

    The plots come from the archive job's ``session-plots`` operation and the
    rest are rendered here, the split
    :func:`osprey.simulation.apply.write_scenario_sessions` makes.
    """
    from osprey.simulation.session_artifacts import (
        STATED_FORMS,
        payloads_from_report,
        render_session_artifacts,
        session_plots_request,
    )

    payloads = render_session_artifacts(
        Path(project_dir), list(names), sessions, anchor, forms=STATED_FORMS
    )
    report = in_process_archive_job(project_dir)(
        session_plots_request(list(names), [scenario], anchor)
    )
    payloads.update(payloads_from_report(report).get(scenario, {}))
    return payloads


def deploy_archive_jobs_in_process(
    monkeypatch: pytest.MonkeyPatch,
    addresses: Sequence[str] | None = None,
    timeline: list[str] | None = None,
) -> list[RecordedArchiveJob]:
    """Give a start an archive job that runs in process.

    For a test of the start's own steps — the compose argv it runs, the lines
    it prints, the order it does things in. The start is handed the job's real
    operations (:func:`osprey.deployment.container_lifecycle._deploy_archive_job`
    is the one function replaced), reading the store the start itself resolved.

    Args:
        monkeypatch: The test's patcher.
        addresses: The channel set of a simulator view the test does not have
            on disk. Given, it stands in for the view in the two functions that
            read it, one on each side: the channel set the start fingerprints,
            and the composite the job seeds from. ``None`` reads the project's
            own view on both sides.
        timeline: Takes an entry each time the start asks for the job's image.

    Returns:
        The jobs handed out, in order, each holding the requests it was given.
    """
    from osprey.deployment import container_lifecycle

    if addresses is not None:
        channels = list(addresses)
        monkeypatch.setattr(
            container_lifecycle,
            "_archive_seed_state",
            lambda config, project_dir: (list(channels), [], None),
        )
        monkeypatch.setattr(
            archive_job,
            "open_archive",
            lambda project_dir, names, applied_at_s: nullcontext(
                SimpleNamespace(addresses=channels)
            ),
        )
    handed: list[RecordedArchiveJob] = []

    def _deploy_archive_job(
        config: dict[str, Any],
        compose_files: object,
        env: object,
        project_dir: Path,
        provider: object,
        dev_mode: bool = False,
    ) -> RecordedArchiveJob:
        del compose_files, env, provider, dev_mode
        job = RecordedArchiveJob(
            project_dir,
            store=lambda: container_lifecycle._archiver_store_connection(config, project_dir),
            config=config,
            timeline=timeline,
        )
        handed.append(job)
        return job

    monkeypatch.setattr(container_lifecycle, "_deploy_archive_job", _deploy_archive_job)
    return handed
