"""The archive job: the work on a stored archive that takes the machine's model.

A deployment's stored archive holds what its virtual accelerator serves, so
every value written into it is read from the archive composite of the render's
simulator view (:func:`osprey_connectors.simulation.archive.build`), and
building that composite solves each physics model with the model's engine. The
engines a deployment declares are installed in the virtual accelerator's image
and nowhere else, so this module is the one place of the framework that builds
the composite, and it runs in that image::

    python -m osprey.simulation.archive_job '<request>'

One request, a JSON object, names one operation:

``seed-base``
    Drop the sample collection and its waveform sibling, write the whole base
    series and then the seed manifest. ``names`` and ``applied_at_s`` are the
    active scenario set and apply time the scenario state file records, ``t0_s``
    the instant the window ends at, ``knobs`` and ``compression`` the archive's
    shape as the deploy fingerprinted it.
``rewrite-windows``
    Rewrite the event windows of the stored archive for a newly active set
    (:func:`osprey.simulation.apply.rewrite_event_windows`). ``names`` are the
    requested scenarios, ``applied_at_s`` the apply time and
    ``persisted_applied_at_s`` the apply time the state file records.
``rebuild-archive``
    Rebuild the stored archive for an applied set
    (:func:`osprey.simulation.apply.rebuild_archive`): as ``seed-base`` with the
    window ending at ``applied_at_s``, then ``rewrite-windows`` onto the fresh base.
    ``names`` are the applied scenarios, ``applied_at_s`` the apply time, ``knobs``
    and ``compression`` the archive's shape. A store with no manifest is left
    alone.
``session-plots``
    Render the plots of the ``scenarios``' session histories
    (:func:`osprey.simulation.session_artifacts.session_plots_request`). It
    opens no store.

The process answers on its standard output alone, one JSON object per line:
any number of ``{"event": "progress", ...}`` lines, then exactly one
``{"event": "result", ...}`` or ``{"event": "error", "kind", "message"}``, and
it exits non-zero after an error. File descriptor 1 is pointed at standard
error from start-up, so whatever a model or an engine prints is diagnostics and
never part of the answer.

What the job reads comes from the render mounted into its container: the
as-built ``config.yml`` (``CONFIG_FILE``) and the simulator view beside it.
Whatever lives outside the render — the scenario state — is resolved by the
caller and stated in the request. The store is reached at the address the
container was handed and with the password in its own environment
(:func:`container_store`); the caller's ``.env`` is never read here.

The host half is :mod:`osprey.deployment.archive_job`, which starts this module
as a one-shot service of the deployment's compose project.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey.simulation.apply import REBUILD_ARCHIVE_OP, REWRITE_WINDOWS_OP
from osprey.simulation.session_artifacts import SESSION_PLOTS_OP

if TYPE_CHECKING:
    from osprey_connectors.simulation.archive import ArchiveComposite, SeedKnobs, SeedReport

__all__ = [
    "DEFAULT_CONFIG_FILE",
    "OPERATIONS",
    "SEED_BASE_OP",
    "answer",
    "container_store",
    "execute",
    "main",
    "open_archive",
    "seed_base_request",
]

#: The archive job's operation that drops and rebuilds the base series.
SEED_BASE_OP = "seed-base"

#: Where the compose template mounts the render's ``config.yml``, as for every
#: other service on the virtual accelerator's image.
DEFAULT_CONFIG_FILE = "/app/project/build/config.yml"

#: Least seconds between two progress lines. A base seed reports once per chunk,
#: many times a second; the caller wants to see that the seed is moving.
_PROGRESS_INTERVAL_S = 1.0

#: One event of the job's answer.
Emit = Callable[[dict[str, Any]], None]


def seed_base_request(
    names: Sequence[str],
    applied_at_s: float | None,
    *,
    t0: datetime,
    knobs: Mapping[str, int],
    compression: str,
) -> dict[str, Any]:
    """The request for a base seed.

    Args:
        names: The active scenario names the state file records.
        applied_at_s: The apply time the state file records, in epoch seconds; ``None``
            when no set was ever activated.
        t0: The instant the seeded window ends at.
        knobs: The archive's shape, the fields of
            :class:`~osprey_connectors.simulation.archive.SeedKnobs`.
        compression: The collection's block compressor.
    """
    return {
        "op": SEED_BASE_OP,
        "names": list(names),
        "applied_at_s": applied_at_s,
        "t0_s": t0.timestamp(),
        "knobs": dict(knobs),
        "compression": compression,
    }


def open_archive(
    project_dir: Path, names: Sequence[str], applied_at_s: float | None
) -> ArchiveComposite:
    """Build the archive composite of the render's simulator view.

    The channel set and every value come from the view the virtual accelerator
    serves, so the stored history covers precisely the channels the live half
    serves and holds what it serves at each instant. A monitor the served
    lattice computes is centred on the orbit its physics model solves, because
    the composite reads each physics channel's held value from that model.

    The store is the virtual accelerator's own past on every deployment. A live
    stand-in built beside the simulator is shown the facility's archive, never
    this store, so nothing about it reaches the composite.

    Args:
        project_dir: Root of the built project; supplies the simulator view.
        names: The active scenario names.
        applied_at_s: The apply time an ``at_offset`` event is placed from; ``None`` is
            the time of the build.

    Returns:
        The archive composite; the caller closes it.

    Raises:
        RuntimeError: The render carries no simulator view, or a physics model
            fails to build or read.
        ViewSchemaError: The render's view is from another schema.
    """
    from osprey_connectors.simulation.archive import build
    from osprey_connectors.simulation.view import SimulatorView

    view = SimulatorView.find(project_dir)
    if view is None:
        raise RuntimeError(
            "The archiver seed has no channel set to build from: no simulator view in "
            f"{SimulatorView.path_for_project(project_dir)}. "
            "Run `osprey build`; the seed never invents a namespace."
        )
    return build(view, list(names), applied_at_s=applied_at_s)


def container_store(
    config: Mapping[str, Any], environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Connection parameters for the store, as this container reaches it.

    The connection block in ``config.yml`` is written for the host: its address
    is the store's published port on loopback, which inside the compose network
    names this container itself. The compose template hands the container the
    store's network alias and container port instead
    (:func:`~osprey_connectors.archiver.address_overrides`), and those win, as
    they do for the recorder. The password is the value of the block's
    ``auth.password_env`` in this container's environment, which compose
    interpolated from the deployment's env chain.

    Args:
        config: The as-built ``config.yml``.
        environ: The environment the password is read from; ``None`` reads
            this process's.

    Returns:
        The parameters :func:`~osprey.simulation.apply.archiver_collection`
        opens a collection from.

    Raises:
        RuntimeError: The config names no store this deployment writes, or the
            container holds no password for it.
    """
    from osprey.simulation.apply import ARCHIVER_CONFIG_PREFIX, archiver_store_parameters
    from osprey_connectors.archiver import address_overrides

    store = archiver_store_parameters(config)
    if store is None:
        raise RuntimeError(
            f"The config names no archive store to write: `archiver.{ARCHIVER_CONFIG_PREFIX}` "
            "holds no `host`, or names its store by `url`."
        )
    host, port = address_overrides()
    if host:
        store["host"] = host
    if port is not None:
        store["port"] = port
    password = (os.environ if environ is None else environ).get(store["password_env"], "")
    if not password:
        raise RuntimeError(
            f"The archive job's container holds no {store['password_env']}, so it cannot "
            "authenticate against the archive store."
        )
    store["password"] = password
    return store


@contextmanager
def _store_collection(parameters: Mapping[str, Any]) -> Iterator[Any]:
    """Open the store's collection, having checked that the store answers.

    Raises:
        RuntimeError: The store is not reachable from this container, or
            refuses its login; the message names the address and what to check.
    """
    from pymongo.errors import PyMongoError

    from osprey.simulation.apply import archiver_collection

    with archiver_collection(dict(parameters)) as collection:
        try:
            collection.database.client.admin.command("ping")
        except PyMongoError as exc:
            raise RuntimeError(
                f"The archive store at {parameters['host']}:{parameters['port']} did not "
                f"accept the archive job's connection: {exc}\n"
                "Check `mongodb` in `osprey status`; `osprey up` starts the store and "
                "seeds it."
            ) from exc
        yield collection


def execute(
    request: Mapping[str, Any],
    *,
    project_dir: Path,
    config: Mapping[str, Any],
    store: Callable[[], dict[str, Any]],
    emit: Emit | None = None,
) -> dict[str, Any]:
    """Run one operation and return its result.

    Args:
        request: The request (see the module docstring).
        project_dir: Root of the built project the job reads.
        config: The project's loaded ``config.yml``.
        store: Resolves the store's connection parameters; called only by an
            operation that opens the store.
        emit: Takes each progress event; ``None`` drops them.

    Returns:
        The operation's result, plain JSON values.

    Raises:
        ValueError: The request names no operation this job runs, or an
            operation refuses what it was asked.
        RuntimeError: A model fails to build, or the store cannot be written.
    """
    operation = OPERATIONS.get(str(request.get("op")))
    if operation is None:
        raise ValueError(
            f"The archive job runs {sorted(OPERATIONS)}; the request names {request.get('op')!r}."
        )
    return operation(request, Path(project_dir), config, store, emit or (lambda event: None))


def _knobs_this_seed_takes(stated: Mapping[str, Any], knobs_type: type) -> dict[str, Any]:
    """The request's knobs, without one this image's seed does not have.

    The host states every knob it knows. An image whose osprey-connectors is
    older than a knob cannot honour it: left at its default, the knob asks for
    what that seed does anyway and is dropped; moved, the seed is refused.

    Raises:
        ValueError: The request moves a knob this image's seed does not have.
    """
    import dataclasses

    from osprey.cli.build_profile_archiver import VAArchiverConfig

    known = {field.name for field in dataclasses.fields(knobs_type)}
    moved = sorted(
        name
        for name, value in stated.items()
        if name not in known and value != getattr(VAArchiverConfig, name, None)
    )
    if moved:
        raise ValueError(
            f"The profile sets va_archiver.{', va_archiver.'.join(moved)}, and the "
            "osprey-connectors in the simulator's image is from before that key. "
            "Rebuild the image with `osprey build`."
        )
    return {name: value for name, value in stated.items() if name in known}


def _seed_base(
    request: Mapping[str, Any],
    project_dir: Path,
    config: Mapping[str, Any],
    store: Callable[[], dict[str, Any]],
    emit: Emit,
) -> dict[str, Any]:
    """Drop the store's two collections and write the base series and its manifest."""
    del config
    from osprey_connectors.simulation.archive import SeedKnobs

    knobs = SeedKnobs(**_knobs_this_seed_takes(request["knobs"], SeedKnobs))
    knobs.validate()
    last = [float("-inf")]

    def progress(report: SeedReport) -> None:
        now = time.monotonic()
        if now - last[0] < _PROGRESS_INTERVAL_S:
            return
        last[0] = now
        emit({"event": "progress", "documents": report.documents, "channels": report.channels})

    parameters = store()
    with (
        open_archive(project_dir, request["names"], request.get("applied_at_s")) as archive,
        _store_collection(parameters) as collection,
    ):
        report = _drop_and_seed(
            parameters,
            collection,
            archive,
            knobs,
            t0=datetime.fromtimestamp(float(request["t0_s"]), UTC),
            compression=str(request["compression"]),
            progress=progress,
        )
    return {
        "documents": report.documents,
        "channels": report.channels,
        "start_s": None if report.start is None else report.start.timestamp(),
        "end_s": None if report.end is None else report.end.timestamp(),
        "elapsed_s": report.elapsed_s,
        "chunks": report.chunks,
    }


def _drop_and_seed(
    parameters: Mapping[str, Any],
    collection: Any,
    archive: ArchiveComposite,
    knobs: SeedKnobs,
    *,
    t0: datetime,
    compression: str,
    progress: Callable[[SeedReport], None] | None = None,
) -> SeedReport:
    """Drop the store's two collections and write the base series up to ``t0``."""
    from osprey.simulation.apply import archiver_collection
    from osprey_connectors.simulation.archive import seed_base, waveform_collection

    # Both collections: the recorder writes traces into the waveform sibling
    # as well, and a base rebuilt beside a stale waveform history would
    # serve two worlds.
    collection.drop()
    sibling = {**parameters, "collection": waveform_collection(parameters["collection"])}
    with archiver_collection(sibling) as waveforms:
        waveforms.drop()
    return seed_base(collection, archive, knobs, t0=t0, compression=compression, progress=progress)


def _rebuild_archive(
    request: Mapping[str, Any],
    project_dir: Path,
    config: Mapping[str, Any],
    store: Callable[[], dict[str, Any]],
    emit: Emit,
) -> dict[str, Any]:
    """Rebuild the stored archive for the applied set, then rewrite its event windows."""
    del emit
    from osprey.simulation.apply import UNSEEDED_ARCHIVE, ArchiverSeedResult, rewrite_event_windows
    from osprey_connectors.simulation.archive import MANIFEST_ID, SeedKnobs

    knobs = SeedKnobs(**request["knobs"])
    knobs.validate()
    names = list(request["names"])
    applied_at_s = float(request["applied_at_s"])
    parameters = store()
    with _store_collection(parameters) as collection:
        # Before the composite is built: a store no deploy has seeded is the
        # deploy's to seed, and saying so must not cost a solve of every model.
        if collection.find_one({"_id": MANIFEST_ID}) is None:
            return ArchiverSeedResult(skipped=UNSEEDED_ARCHIVE).as_report()
        # Built before the first drop: a model that cannot be solved leaves the
        # archive the deployment had.
        with open_archive(project_dir, names, applied_at_s) as archive:
            report = _drop_and_seed(
                parameters,
                collection,
                archive,
                knobs,
                t0=datetime.fromtimestamp(applied_at_s, UTC),
                compression=str(request["compression"]),
            )
            result = rewrite_event_windows(
                collection,
                archive,
                collection.find_one({"_id": MANIFEST_ID}),
                project_dir=project_dir,
                config=config,
                names=names,
                applied_at_s=applied_at_s,
            )
    result.generated = report.documents
    return result.as_report()


def _rewrite_windows(
    request: Mapping[str, Any],
    project_dir: Path,
    config: Mapping[str, Any],
    store: Callable[[], dict[str, Any]],
    emit: Emit,
) -> dict[str, Any]:
    """Rewrite the event windows of the stored archive for the requested set."""
    del emit
    from osprey.simulation.apply import (
        UNSEEDED_ARCHIVE,
        ArchiverSeedResult,
        rewrite_event_windows,
    )
    from osprey_connectors.simulation.archive import MANIFEST_ID

    names = list(request["names"])
    with _store_collection(store()) as collection:
        # Before the composite is built: a store with nothing in it has nothing
        # to rewrite, and saying so must not cost a solve of every model.
        manifest = collection.find_one({"_id": MANIFEST_ID})
        if manifest is None:
            return ArchiverSeedResult(skipped=UNSEEDED_ARCHIVE).as_report()
        with open_archive(project_dir, names, request.get("persisted_applied_at_s")) as archive:
            result = rewrite_event_windows(
                collection,
                archive,
                manifest,
                project_dir=project_dir,
                config=config,
                names=names,
                applied_at_s=float(request["applied_at_s"]),
            )
    return result.as_report()


def _session_plots(
    request: Mapping[str, Any],
    project_dir: Path,
    config: Mapping[str, Any],
    store: Callable[[], dict[str, Any]],
    emit: Emit,
) -> dict[str, Any]:
    """Render the plots of the requested scenarios' sessions."""
    del config, store, emit
    from osprey.simulation.apply import view_scenarios
    from osprey.simulation.session_artifacts import (
        PLOT_FORM,
        ArtifactPayload,
        render_session_artifacts,
        report_of_payloads,
        session_plots_applied_at,
    )
    from osprey_facility.sessions import parse_sessions, resolve

    names = list(request["names"])
    applied_at = session_plots_applied_at(request)
    scenarios = view_scenarios(project_dir) or {}
    plots: dict[str, dict[tuple[str, str], ArtifactPayload]] = {}
    with open_archive(project_dir, names, applied_at.timestamp()) as archive:
        for name in request["scenarios"]:
            raw = (scenarios.get(name) or {}).get("sessions")
            if not raw:
                continue
            resolved = resolve(parse_sessions(raw, prefix=f"{name}.sessions"), applied_at)
            plots[str(name)] = render_session_artifacts(
                project_dir, names, resolved, applied_at, archive=archive, forms=(PLOT_FORM,)
            )
    return report_of_payloads(plots)


#: Each operation by the name a request states.
OPERATIONS: Mapping[
    str,
    Callable[
        [Mapping[str, Any], Path, Mapping[str, Any], Callable[[], dict[str, Any]], Emit],
        dict[str, Any],
    ],
] = {
    SEED_BASE_OP: _seed_base,
    REWRITE_WINDOWS_OP: _rewrite_windows,
    REBUILD_ARCHIVE_OP: _rebuild_archive,
    SESSION_PLOTS_OP: _session_plots,
}


def project_of_config(config_file: Path) -> Path:
    """The project a rendered ``config.yml`` belongs to.

    A deployment's render sits under ``build/`` of its repo, and the mount
    keeps that shape; a project that is its own render holds the file at its
    root.
    """
    from osprey_connectors.workspace import rendered_config_path

    parent = config_file.parent
    return parent.parent if rendered_config_path(parent.parent) == config_file else parent


@contextmanager
def _answer_channel() -> Iterator[Emit]:
    """Keep the original stdout for the answer alone; point descriptor 1 at stderr.

    Both ways a line reaches standard output are turned aside: descriptor 1,
    which a compiled engine writes to, and ``sys.stdout``, which ``print``
    does. Both are put back on exit.
    """
    sys.stdout.flush()
    channel = os.dup(1)
    os.dup2(2, 1)
    python_stdout, sys.stdout = sys.stdout, sys.stderr

    def emit(event: dict[str, Any]) -> None:
        line = memoryview((json.dumps(event) + "\n").encode("utf-8"))
        while line:
            line = line[os.write(channel, line) :]

    try:
        yield emit
    finally:
        sys.stderr.flush()
        sys.stdout = python_stdout
        os.dup2(channel, 1)
        os.close(channel)


def answer(emit: Emit, run: Callable[[], dict[str, Any]]) -> bool:
    """Emit the one closing event of a job: ``run``'s result, or the error it raised.

    The error event carries the exception's class name and its message, which
    is everything the caller is told; the traceback goes to standard error.

    Returns:
        Whether a result was emitted.
    """
    try:
        result = run()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({"event": "error", "kind": type(exc).__name__, "message": str(exc)})
        return False
    emit({"event": "result", **result})
    return True


def _run_in_container(arguments: Sequence[str], emit: Emit) -> dict[str, Any]:
    """Run the request ``arguments`` state on the render mounted into this container."""
    if len(arguments) != 1:
        raise ValueError("The archive job takes one argument: its request, a JSON object.")
    request = json.loads(arguments[0])
    if not isinstance(request, dict):
        raise ValueError("The archive job's request must be a JSON object.")

    from osprey_connectors.config import load_config
    from osprey_connectors.logger import configure_logging

    configure_logging()
    config_file = Path(os.environ.get("CONFIG_FILE", DEFAULT_CONFIG_FILE))
    config = load_config(str(config_file))
    return execute(
        request,
        project_dir=project_of_config(config_file),
        config=config,
        store=lambda: container_store(config),
        emit=emit,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the request given as the one argument; ``0`` after a result."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    with _answer_channel() as emit:
        return 0 if answer(emit, lambda: _run_in_container(arguments, emit)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
