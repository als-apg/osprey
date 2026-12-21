"""Apply simulation scenarios: make telemetry and logbook live, deterministically.

:func:`apply_scenarios` is the one entry point that composes a set of the
render's scenarios and makes everything live at once. It computes a
single apply-time anchor T0 and uses it for both the simulator state (so
``at_offset`` telemetry anchors against it) and logbook timestamp resolution, so
the narrative the agent searches always matches the telemetry it reads, against
one clock. For simulation-backed projects it purges and reseeds the ARIEL
logbook from the active scenarios' own entries.

Build never calls this (it must not require a running Postgres); seeding happens
on demand via ``osprey sim apply``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import tempfile
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, SupportsFloat, SupportsIndex, TypeVar

from osprey.port_layout import default_port, resolve_port_base
from osprey.simulation import DEFAULT_SCENARIOS_KEY
from osprey.simulation.targets import (
    HISTORY_TARGET,
    SIMULATOR_TARGETS,
    deployed_simulator_targets,
    require_simulator_target,
    target_state_dir,
)
from osprey_connectors.archiver import field_name
from osprey_connectors.config import get_facility_timezone, load_config
from osprey_connectors.logger import get_logger
from osprey_connectors.relative_time import resolve_relative_timestamp
from osprey_connectors.simulation.state import (
    ACTIVE_SCENARIOS_FILENAME,
    DEFAULT_SCENARIO,
    composed_set,
    read_active_state,
    resolve_active_scenarios,
    scenario_targets,
    validate_composition,
    write_active_state,
)
from osprey_connectors.types import MONGODB_ARCHIVER, resolve_archiver_type

if TYPE_CHECKING:
    from collections.abc import Coroutine, Iterator, Sequence
    from zoneinfo import ZoneInfo

    from osprey.services.ariel_search.models import EnhancedLogbookEntry
    from osprey.simulation.session_artifacts import ArtifactPayload
    from osprey_connectors.simulation.archive import ArchiveComposite, SeedKnobs
    from osprey_connectors.simulation.logbook import PlotSpec, ScenarioLogEntry
    from osprey_connectors.simulation.view import SimulatorView
    from osprey_facility.sessions import ResolvedSession

logger = get_logger("simulation_apply")

_T = TypeVar("_T")

#: How the archive job is run: one request in, its result out. The job is the
#: one place a deployment's model is built for its stored history
#: (:mod:`osprey.simulation.archive_job`), and it runs in the virtual
#: accelerator's image; the runner is what starts it there.
ArchiveJob = Callable[[Mapping[str, Any]], dict[str, Any]]


def _config_file(project_dir: Path) -> Path:
    """The ``config.yml`` belonging to *project_dir*, wherever the split put it.

    A deployment repo keeps its render under ``build/``, so the config sits at
    ``<repo>/build/config.yml`` while everything else this module resolves — the
    mutable state under ``var/agent_data/`` — anchors at the repo root. A container's project directory *is* the render
    and holds ``config.yml`` at its own root. One directory still identifies the
    deployment either way; only the config moved, so only the config lookup
    needs to know.
    """
    from osprey_connectors.workspace import rendered_config_path

    rendered = rendered_config_path(project_dir)
    return rendered if rendered.is_file() else project_dir / "config.yml"


def _run_coro(make_coro: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
    """Run an async coroutine to completion from this sync function.

    ``apply_scenarios`` is a sync API (the CLI calls it directly), but it is also
    invoked from inside a running event loop (the async scenario e2e tests call
    it during setup). ``asyncio.run`` is illegal from a running loop, so when one
    is already active we run the coroutine in a fresh thread that has none. The
    thunk defers coroutine creation until we know which thread will run it (a
    coroutine must be created and awaited on the same loop).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make_coro())  # no loop in this thread — safe
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(make_coro())).result()


@dataclass
class ApplyResult:
    """Outcome of :func:`apply_scenarios`."""

    active: tuple[str, ...]
    logbook_seeded: int
    purged: bool
    archiver: ArchiverSeedResult | None = None
    """What the archive rebuild or rewrite did, or ``None`` when it was skipped."""
    target: str = "va"
    """The simulator target whose set was activated."""
    telemetry_only: bool = False
    """The target is not the one the deployment's stored data follows, so the
    logbook, the stored archive and the past sessions were left as they were,
    whatever was asked."""
    session_seeds: tuple[Path, ...] = ()
    """The session seed files written, one per identity with a sidebar history;
    empty when the past sessions were left alone."""
    ingested_entries: int = 0
    """Entries from a facility logbook the logbook held; when non-zero the
    logbook was neither purged nor seeded."""
    no_effect: tuple[str, ...] = ()
    """One line per active scenario whose channel faults include some that have
    no effect on this deployment, naming how many and why."""


@dataclass
class ArchiverSeedResult:
    """What one archive rewrite changed.

    ``skipped`` names why nothing happened when nothing did — a project with no
    stored archive, or a store that has not been seeded yet. It is a
    reported outcome rather than a silent one: "the scenario is active but its
    history is not" is precisely the divergence this feature exists to remove,
    so it must never be something a caller has to infer from zero counts.
    """

    channels: tuple[str, ...] = ()
    restored: int = 0
    """Documents put back under retention, outside every live event window.

    A window a previous set touched, or the calm stretch between two of this
    set's own bumps: recomputed to what the active set says they hold, and
    re-stamped with their tier's ordinary lifetime so they age again."""

    updated: int = 0
    """Documents inside a live event window this set actually changed.

    Counted per document that was written, not per document visited: a re-apply
    of the set already in force changes nothing and reports zero, which is the
    honest answer to "how many archived samples did this rewrite?"
    """

    inserted: int = 0
    """Dense samples added between coarse ones inside an event window."""

    removed: int = 0
    """Previously inserted dense samples deleted during the restore."""

    uncovered: int = 0
    """Dense samples an event window called for that the store cannot carry.

    A window may reach across a stretch the archive has no samples in at all —
    a recorder outage, or history that expired. Filling it would be inventing
    coverage that never existed, so those grid points are left out and counted
    here instead of silently disappearing.
    """

    generated: int = 0
    """Documents of generated history a rebuild wrote, before its event windows.

    Zero for a rewrite of the event windows alone."""

    skipped: str | None = None

    def as_report(self) -> dict[str, Any]:
        """The result as the archive job reports it: plain JSON values."""
        return {**dataclasses.asdict(self), "channels": list(self.channels)}

    @classmethod
    def from_report(cls, report: Mapping[str, Any]) -> ArchiverSeedResult:
        """The result an archive job reported (:meth:`as_report`)."""
        fields = {field.name for field in dataclasses.fields(cls)}
        values = {key: value for key, value in report.items() if key in fields}
        return cls(**{**values, "channels": tuple(values.get("channels") or ())})

    def describe(self) -> str:
        """A one-line summary for the CLI."""
        if self.skipped:
            return f"archive not rewritten: {self.skipped}"
        if self.generated:
            line = (
                f"{self.generated:,} documents of generated history; rewrote {self.updated:,} "
                f"in the event windows of {len(self.channels)} channel(s) "
                f"(+{self.inserted:,} dense)"
            )
            if self.uncovered:
                line += f"; left {self.uncovered:,} uncovered instant(s) empty"
            return line
        line = (
            f"rewrote {self.updated:,} archived samples across {len(self.channels)} channel(s) "
            f"(+{self.inserted:,} dense, restored {self.restored:,}, removed {self.removed:,})"
        )
        if self.uncovered:
            line += f"; left {self.uncovered:,} uncovered instant(s) empty"
        return line


def apply_scenarios(
    project_dir: Path | str,
    names: Sequence[str],
    *,
    target: str | None = None,
    seed_logbook: bool = True,
    seed_archive: bool = True,
    seed_sessions: bool = False,
    rebuild: bool = False,
    now: datetime | None = None,
    store_deadline_s: float | None = None,
    archive_job: ArchiveJob | None = None,
) -> ApplyResult:
    """Compose and activate scenarios on one simulator target, and lay down its stores.

    The set is judged against the scenarios of the render's simulator view and
    written to the target's scenario state file (see
    :func:`~osprey_connectors.simulation.state.write_active_state`). Each
    simulator instance has a set of its own, and the stores a deployment holds
    once follow one target's set (:data:`~osprey.simulation.targets.HISTORY_TARGET`):
    on any other target the set changes telemetry only and nothing stored is
    touched.

    Args:
        project_dir: The deployment repo root — it anchors the scenario state
            under ``var/agent_data/simulation/``, and its render supplies
            ``config.yml`` (see :func:`_config_file`) and the simulator view.
        names: Scenario names to activate (``nominal`` is always implicit).
        target: The simulator target, ``va`` or ``standin``; ``None`` for the
            one the stored data follows.
        seed_logbook: When True (and the project has an ``ariel`` config),
            purge and reseed the ARIEL logbook from the active scenarios'
            ``logbook`` blocks in the simulator view, so the narrative matches
            the telemetry. A logbook holding entries from a facility logbook
            is left as it is (see :func:`_seed_logbook`).
        seed_archive: When True (and the project has a stored archive),
            rewrite the set's event windows in that archive (see
            :func:`seed_archiver`). A project whose history is generated at
            read time has nothing to rewrite and is unaffected either way.
        seed_sessions: When True, replace the past sessions earlier scenarios
            laid down with the set's (see :func:`write_scenario_sessions`).
            Off by default: it removes sessions.
        rebuild: With ``seed_archive``, rebuild the whole stored archive
            instead (see :func:`rebuild_archive`): generated history is
            recomputed up to ``now``, which becomes the generated-until
            instant, and recorded history is deleted. Off by default: it
            deletes recorded data.
        now: Apply-time anchor T0 (injectable for tests). Defaults to the
            current time in the facility timezone, so seeded logbook entries
            resolve their time-of-day on the same clock as the telemetry.
        store_deadline_s: Seconds the caller gives the ARIEL store to answer
            each time the seeding opens it; ``None`` when the caller states none.
        archive_job: How the archive rewrite's job is run; ``None`` starts it
            through the built project's own compose invocation.

    What can be checked or rendered without a write runs before the set is
    activated: the composition, and the sessions with their plots. The session
    seed is written last, after the archive, so the hub never lays down sessions
    whose history the archive does not hold yet.

    Returns:
        :class:`ApplyResult` with the resolved active set and seed/purge status.

    Raises:
        ValueError: If the render carries no simulator view, a scenario name is
            unknown, the requested set does not compose (channel collision), or
            ``target`` is not a simulator target.
            Nothing has been written.
        RuntimeError: A session holds a plot and its job could not be run;
            nothing has been written.
        ApplyIncompleteError: A step failed after the set was activated; the
            message says what has changed and how to finish.
    """
    from osprey_connectors.simulation.view import SimulatorView

    project_dir = Path(project_dir)
    config = load_config(str(_config_file(project_dir)))
    target = require_simulator_target(HISTORY_TARGET if target is None else target)
    telemetry_only = target != HISTORY_TARGET
    if telemetry_only:
        seed_logbook = seed_archive = seed_sessions = False

    view = SimulatorView.find(project_dir)
    if view is None:
        raise ValueError(
            f"Project {project_dir} has no simulator view in "
            f"{SimulatorView.path_for_project(project_dir)}; "
            "`sim apply` only applies to simulation-backed projects (guards a real DB). "
            "Run 'osprey build'."
        )
    scenarios = _scenarios(view)

    # Default anchor in the FACILITY zone (not UTC): the anchor's tzinfo is the
    # zone each seeded logbook entry's relative time-of-day resolves into, and it
    # must match where the simulator places the telemetry it narrates (daily
    # ``at_time`` events are facility-local). A UTC default silently shifts the
    # narrative hours away from its archiver evidence on a non-UTC facility.
    t0 = now or datetime.now(get_facility_timezone())
    targets_view = {name: scenario_targets(scenario) for name, scenario in scenarios.items()}

    # Render the sessions, plots included, while nothing is written: a failure
    # here leaves the deployment as it was. The set is judged first, so a set
    # that does not compose costs no plot job.
    rendered: _RenderedSessions | None = None
    if seed_sessions:
        resolved = resolve_active_scenarios(names)
        overlaps = validate_composition(targets_view, resolved)
        if overlaps:
            raise ValueError("Cannot activate scenarios: " + "; ".join(map(str, overlaps)))
        rendered = _render_scenario_sessions(
            config, project_dir, resolved, t0, archive_job=archive_job
        )

    # The writer validates composition and raises on collisions/unknowns before
    # anything is written. Not announced here. Both callers already say it:
    # `osprey sim apply` echoes `✓ Active scenarios: …`, and the deploy-time
    # reseed closes with a step naming the same scenarios. The anchor is
    # internal -- the reseed reuses the persisted one precisely so nothing slides.
    active = write_active_state(
        target_state_dir(config, project_dir, target) / ACTIVE_SCENARIOS_FILENAME,
        targets_view,
        names,
        anchor=t0,
    )

    requested = [
        store
        for store, wanted in (
            ("logbook", seed_logbook),
            ("archive", seed_archive),
            ("sessions", seed_sessions),
        )
        if wanted
    ]
    done: list[str] = []
    step = "logbook"
    try:
        seeded, purged, ingested = 0, False, 0
        if seed_logbook:
            seeded, purged, ingested = _apply_logbook(
                config, project_dir, scenarios, active, view, t0, store_deadline_s=store_deadline_s
            )
            if purged:
                done.append(step)

        # After activation, never before: the rewrite reads the set and the
        # anchor the state file now records (see :func:`seed_archiver`).
        step = "archive"
        archiver = None
        if seed_archive:
            rewrite = rebuild_archive if rebuild else seed_archiver
            archiver = rewrite(project_dir, config, list(names), t0, archive_job=archive_job)
            if archiver is not None and not archiver.skipped:
                done.append(step)

        step = "sessions"
        session_seeds: list[Path] = []
        if rendered is not None:
            session_seeds = _write_session_seeds(config, project_dir, rendered)
    except Exception as exc:
        raise ApplyIncompleteError(
            _incomplete_message(project_dir, active, target, step, done, requested, exc)
        ) from exc

    return ApplyResult(
        active=tuple(active),
        logbook_seeded=seeded,
        purged=purged,
        archiver=archiver,
        target=target,
        telemetry_only=telemetry_only,
        ingested_entries=ingested,
        session_seeds=tuple(session_seeds),
        no_effect=_faults_without_effect(scenarios, active),
    )


def _faults_without_effect(
    scenarios: Mapping[str, Mapping[str, Any]], active: Sequence[str]
) -> tuple[str, ...]:
    """A line per active scenario naming how many of its channel faults have no effect, and why.

    The view lists a fault on a channel the deployment does not simulate under
    the scenario's ``inactive_channel_faults``; the scenario applies without it.
    """
    lines: list[str] = []
    for name in active:
        inactive = (scenarios.get(name) or {}).get("inactive_channel_faults") or {}
        reasons: dict[str, int] = {}
        for record in inactive.values():
            reason = str(record.get("inactive"))
            reasons[reason] = reasons.get(reason, 0) + 1
        for reason, count in sorted(reasons.items()):
            faults = "channel fault has" if count == 1 else "channel faults have"
            lines.append(f"{name}: {count} {faults} no effect ({reason})")
    return tuple(lines)


class ApplyIncompleteError(RuntimeError):
    """A scenario apply that failed after the set was activated.

    The message names what has changed, what has not, and the command that
    finishes the apply.
    """


#: How the incomplete-apply message names each store.
_STORE_WORDS = {
    "logbook": "the logbook",
    "archive": "the stored archive",
    "sessions": "the past sessions",
}


def _incomplete_message(
    project_dir: Path,
    active: Sequence[str],
    target: str,
    step: str,
    done: Sequence[str],
    requested: Sequence[str],
    exc: Exception,
) -> str:
    """Say what a half-applied set left behind and the command that finishes it."""
    faults = [name for name in active if name != DEFAULT_SCENARIO] or [DEFAULT_SCENARIO]
    changed = ["the active set"] + [_STORE_WORDS[store] for store in done]
    unchanged = [_STORE_WORDS[store] for store in requested if store not in done]
    lines = [
        f"Updating {_STORE_WORDS[step]} failed after {', '.join(active)} was activated "
        f"on {target}: {exc}",
        f"Changed: {', '.join(changed)}.",
    ]
    if unchanged:
        lines.append(f"Not changed: {', '.join(unchanged)}.")
    lines.append(
        f"Run `osprey sim apply {' '.join(faults)} --target {target}` from {project_dir} to finish."
    )
    return "\n".join(lines)


def _apply_logbook(
    config: dict,
    project_dir: Path,
    scenarios: Mapping[str, Any],
    active: Sequence[str],
    view: Any,
    t0: datetime,
    *,
    store_deadline_s: float | None,
) -> tuple[int, bool, int]:
    """Reseed the logbook from the active set: entries seeded, purged, entries ingested."""
    from osprey_connectors.simulation.view import SCENARIOS_DIR

    seeded = 0
    purged = False
    ingested = 0
    ariel_config = config.get("ariel")
    if ariel_config:
        if not isinstance(ariel_config, dict):
            raise ValueError(
                f"'ariel' in {_config_file(project_dir)} must be a mapping, "
                f"got {type(ariel_config).__name__}"
            )
        logbook = _view_logbook(scenarios, active, view.path / SCENARIOS_DIR)
        with seed_payload(logbook, t0) as (entries, pictures):
            seeded, purged, ingested = _run_coro(
                lambda: _seed_logbook(
                    ariel_config, entries, pictures, store_deadline_s=store_deadline_s
                )
            )
        if purged:
            logger.info(f"Seeded {seeded} logbook entries (logbook purged and reseeded)")
        else:
            logger.info(f"Logbook left as it is: it holds {ingested} ingested entries")
    else:
        logger.info("No 'ariel' config in project; skipped logbook seeding")
    return seeded, purged, ingested


# ---------------------------------------------------------------------------
# The archive rewrite
# ---------------------------------------------------------------------------

#: Rendered-config subtree holding the store's connection keys.
ARCHIVER_CONFIG_PREFIX = "mongodb_archiver"

#: The TTL field, restated as a plain name so this module can build queries and
#: updates without importing the seeder at module scope (it pulls in numpy, and
#: this module is reachable from config-loading paths that must stay lean).
EXPIRE_FIELD_NAME = "expireAt"

#: Marks a document this rewrite inserted to densify a coarse stretch. Sample
#: documents are read with an explicit projection (``date`` plus the requested
#: channels), so an extra field is invisible to every archiver query — and it is
#: the only way a later restore can tell an inserted sample from a seeded one it
#: must keep.
DENSIFIED_FIELD = "osprey_densified"

#: Documents per round trip. An event window on a month-deep archive is tens of
#: thousands of documents, and one unbounded request carrying all of them would
#: cross the server's 16 MB command limit long before it became merely slow.
_WRITE_CHUNK = 1000

#: How many sigmas either side of a spike count as "inside" its window. A
#: Gaussian is never exactly zero, so the window has to be cut somewhere; four
#: sigmas leaves under 0.01% of the bump outside it, which is far below the
#: channel's own noise and therefore invisible in the restored history.
_SPIKE_WINDOW_SIGMAS = 4.0


def view_scenarios(project_dir: Path) -> dict[str, Any] | None:
    """The scenarios the simulator view lists, by name; ``None`` without a view.

    Raises:
        ValueError: The view is from another schema, or a file of it is not
            JSON.
    """
    from osprey_connectors.simulation.view import SimulatorView

    view = SimulatorView.find(project_dir)
    return None if view is None else _scenarios(view)


def _scenarios(view: SimulatorView) -> dict[str, Any]:
    """The scenarios ``view`` lists, by name, as plain dicts."""
    # Each value is the view's scenario record thawed, which the connectors'
    # scenario readers take. This module may not name that record: the
    # released connectors floor it also runs against has no records module.
    # So the value stays as ``_plain`` returns it.
    return {str(scenario["name"]): _plain(scenario) for scenario in view.scenarios()}


def _plain(value: Any) -> Any:
    """A JSON value the reader froze, as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def require_view_scenarios(project_dir: Path) -> dict[str, Any]:
    """The scenarios the simulator view lists, by name.

    Raises:
        ValueError: If the render carries no simulator view.
    """
    from osprey_connectors.simulation.view import SimulatorView

    scenarios = view_scenarios(project_dir)
    if scenarios is None:
        raise ValueError(
            f"No simulator view in {SimulatorView.path_for_project(project_dir)}. "
            "Run 'osprey build'."
        )
    return scenarios


def _active_state(config: dict, project_dir: Path) -> tuple[list[str], float | None]:
    """The scenario names and anchor the state file of the history target records."""
    return read_active_state(target_state_dir(config, project_dir, HISTORY_TARGET))


def resolve_default_scenarios(
    config: Mapping[str, Any], target: str | None = None
) -> tuple[str, ...]:
    """The scenario names ``simulation.default_scenarios`` states, in order, once each.

    The key holds a list, the start set of every simulator instance, or a
    mapping of simulator target to list, each instance's own; a target the
    mapping leaves out starts none. Absent, null or empty states none. The
    names are resolved when the set is activated, exactly as ``osprey sim
    apply`` resolves its arguments, not here.

    Args:
        config: The loaded config, or a profile's expanded ``config:`` block.
        target: The simulator target whose start set is asked for; ``None`` for
            every name any target starts.

    Raises:
        ValueError: If the value is not a list of non-empty scenario names, or
            a mapping of ``va`` and ``standin`` to such lists; or if ``target``
            is not a simulator target.
    """
    if target is not None:
        require_simulator_target(target)
    raw = (config.get("simulation") or {}).get("default_scenarios")
    if raw is None:
        return ()

    def _names(value: object, shape: str) -> list[str]:
        if not isinstance(value, list) or not all(isinstance(n, str) and n for n in value):
            raise ValueError(f"{DEFAULT_SCENARIOS_KEY} must be {shape}, got {raw!r}")
        return value

    if isinstance(raw, Mapping):
        shape = f"a list of scenario names for each of {' and '.join(SIMULATOR_TARGETS)}"
        if not set(raw) <= set(SIMULATOR_TARGETS):
            raise ValueError(f"{DEFAULT_SCENARIOS_KEY} must be {shape}, got {raw!r}")
        sets = {key: _names(value, shape) for key, value in raw.items()}
        targets = SIMULATOR_TARGETS if target is None else (target,)
        return tuple(dict.fromkeys(name for key in targets for name in sets.get(key, [])))
    return tuple(dict.fromkeys(_names(raw, "a list of scenario names")))


def started_default_scenarios(config: Mapping[str, Any]) -> tuple[str, ...]:
    """The scenario names a simulator instance of this deployment starts in.

    The start sets of ``va``, which every deployment has in process or as a
    service, and of the stand-in when the deployment runs one. A scenario
    marked for an instance the deployment does not run starts nowhere, and is
    not named here.

    Raises:
        ValueError: As :func:`resolve_default_scenarios`.
    """
    resolve_default_scenarios(config)
    targets = dict.fromkeys((HISTORY_TARGET, *deployed_simulator_targets(config)))
    return tuple(
        dict.fromkeys(name for t in targets for name in resolve_default_scenarios(config, t))
    )


def activate_default_scenarios(
    config: dict,
    project_dir: Path | str,
    *,
    target: str | None = None,
    store_deadline_s: float | None = None,
    archive_job: ArchiveJob | None = None,
) -> tuple[str, ...]:
    """Activate ``simulation.default_scenarios`` on a simulator target that never chose a set.

    A target with no scenario state has never been told which world to run,
    and the deployment's profile names the one it should start in. That set is
    activated exactly as ``osprey sim apply`` would, anchor included, but without
    seeding: the deploy seeds the archive and the logbook in their
    own stages, each of which reads the set written here. Once any set has been
    activated on the target -- by this, or by ``osprey sim apply`` naming any
    set at all -- its state file exists and this does nothing again.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: The deployment repo root.
        target: The simulator target, ``va`` or ``standin``; ``None`` for the
            one the stored data follows.
        store_deadline_s: Seconds the caller gives ARIEL's store to answer,
            handed to :func:`apply_scenarios` like every other caller's.
        archive_job: How the job that renders a session history's plots is
            run; ``None`` starts it through the built project's own compose
            invocation.

    Returns:
        The activated set (``nominal`` first), or ``()`` when nothing was
        activated: the render carries no simulator view, a set is already
        active, or the config names no defaults for the target.

    Raises:
        ValueError: If the key is malformed, a default names a scenario the
            simulator view does not list, or the defaults do not compose -- the
            refusals ``osprey sim apply`` gives the same set.
    """
    project_dir = Path(project_dir)
    target = require_simulator_target(HISTORY_TARGET if target is None else target)
    if view_scenarios(project_dir) is None:
        return ()
    state_dir = target_state_dir(config, project_dir, target)
    if (state_dir / ACTIVE_SCENARIOS_FILENAME).is_file():
        return ()
    defaults = resolve_default_scenarios(config, target)
    if not defaults:
        return ()
    result = apply_scenarios(
        project_dir,
        defaults,
        target=target,
        seed_logbook=False,
        seed_archive=False,
        seed_sessions=False,
        store_deadline_s=store_deadline_s,
    )
    if target == HISTORY_TARGET:
        _seed_scenario_sessions(config, project_dir, result.active, archive_job)
    return result.active


class NoActiveSetError(RuntimeError):
    """A reset was asked of a simulator target no set was ever applied to."""


def reset_target(config: Mapping[str, Any], project_dir: Path | str, target: str) -> list[str]:
    """Put a simulator target into its start state, as an apply of its set does.

    The target's ``active_scenarios`` file is written again with the bytes it
    holds, so the set and its anchor stay and only the file's modification
    time moves. Every simulator instance that reads the file -- the
    container's runner and every in-process connector -- rebuilds each model
    at the active set on its next look, as after an apply, and drops every
    client write; the in-process connectors empty their journal. Nothing
    stored is touched.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: The deployment repo root.
        target: The simulator target, ``va`` or ``standin``.

    Returns:
        The active set, ``nominal`` first.

    Raises:
        NoActiveSetError: No set was ever applied to the target, so there is
            no state file to write again.
    """
    import os

    from osprey_connectors.safety_file import atomic_replace
    from osprey_connectors.simulation.state import parse_active_state

    target = require_simulator_target(target)
    path = target_state_dir(config, Path(project_dir), target) / ACTIVE_SCENARIOS_FILENAME
    try:
        data = path.read_bytes()
        before = path.stat().st_mtime_ns
    except FileNotFoundError:
        raise NoActiveSetError(f"no scenario set was ever applied to {target}") from None
    atomic_replace(path, data, mode=0o644, sync="best_effort")
    # A reader sees the rewrite by the modification time alone, so it must move
    # even on a file system that keeps it to the second.
    stat = path.stat()
    if stat.st_mtime_ns <= before:
        os.utime(path, ns=(stat.st_atime_ns, before + 1_000_000_000))
    return resolve_active_scenarios(parse_active_state(data.decode("utf-8"))[0])


def default_set_draws_plots(config: Mapping[str, Any], project_dir: Path | str) -> bool:
    """Whether :func:`activate_default_scenarios` would lay down a session history with a plot.

    True when the target the stored data follows has no scenario state yet and
    a scenario its default set names holds a session that declares a plot. A
    plot is drawn by the archive job, so a caller that must not activate a set
    whose history it cannot draw makes sure of the job's image first.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: The deployment repo root.

    Raises:
        ValueError: If the key is malformed or a session block does not parse.
    """
    from osprey.simulation.session_artifacts import PLOT_FORM
    from osprey_facility.sessions import parse_sessions

    project_dir = Path(project_dir)
    scenarios = view_scenarios(project_dir)
    if scenarios is None:
        return False
    state_dir = target_state_dir(config, project_dir, HISTORY_TARGET)
    if (state_dir / ACTIVE_SCENARIOS_FILENAME).is_file():
        return False
    for name in resolve_default_scenarios(config, HISTORY_TARGET):
        raw = (scenarios.get(name) or {}).get("sessions")
        if not raw:
            continue
        for session in parse_sessions(raw, prefix=f"{name}.sessions"):
            for part in session.parts:
                for turn in part.turns:
                    if any(artifact.form == PLOT_FORM for artifact in turn.artifacts):
                        return True
    return False


#: Namespace of every stable id a scenario's session history carries: transcript
#: ids, session keys and artifact entry ids are ``uuid5`` names under it, so the
#: same deployment derives the same ids on every deploy and the hub's lay-down
#: fills in rather than duplicates.
DEMO_HISTORY_NS = uuid.UUID("6f0c2a4e-9d1b-5c3a-8e7f-2b4d6a8c0e13")

#: The seed file the hub lays a scenario's session history down from.
SCENARIO_SESSIONS_FILENAME = "scenario-sessions.json"

#: Group-shared, as the setgid identity directory it sits in: the hub that
#: consumes (and deletes) it runs under the identity's uid, not the deployer's.
_SEED_FILE_MODE = 0o660

#: The effective tier whose first roster user gets a sidebar history.
_HISTORY_TIER = "readwrite"


def _seed_scenario_sessions(
    config: dict, project_dir: Path, active: Sequence[str], archive_job: ArchiveJob | None = None
) -> None:
    """Write the seed file for a freshly activated set that holds sessions; never raise.

    The anchor is the one :func:`apply_scenarios` just persisted, read back from
    the state file, so the history lands on the same clock as the archive and
    the logbook the deploy seeds from that state. A failure is logged and
    swallowed: the set IS active, and a missing sidebar history must not turn
    the deploy's activation into a reported failure.
    """
    try:
        scenarios = view_scenarios(project_dir) or {}
        if not any((scenarios.get(name) or {}).get("sessions") for name in active):
            return
        _, epoch = _active_state(config, project_dir)
        if epoch is None:
            logger.warning("Scenario sessions not seeded: the scenario state records no anchor")
            return
        anchor = datetime.fromtimestamp(epoch, UTC).astimezone(get_facility_timezone())
        write_scenario_sessions(config, project_dir, active, anchor, archive_job=archive_job)
    except Exception as e:
        logger.warning(f"Scenario sessions not seeded: {type(e).__name__}: {e}")


def history_identities(config: Mapping[str, Any]) -> list[str]:
    """The identities that get a scenario's session history in their sidebar.

    The first ``modules.web_terminals`` roster user whose EFFECTIVE tier is
    ``readwrite`` (a user with no ``tier`` takes ``default_tier``), in roster
    order, then the host acting identity. Never other roster users, app
    terminals or dispatch workspaces; with no roster (``enabled`` false) or no
    readwrite user, the host identity alone.
    """
    from osprey.agent_record.identities import host_identity
    from osprey.deployment.web_terminals.roster import (
        UnresolvedRoleError,
        authored_people,
        effective_tier,
        resolve_authorization_roles,
        sign_in_decides_tier,
    )

    identities: list[str] = []
    modules = config.get("modules")
    web_terminals = modules.get("web_terminals") if isinstance(modules, Mapping) else None
    if isinstance(web_terminals, Mapping) and web_terminals.get("enabled"):
        try:
            roles: dict[str, str] | None = resolve_authorization_roles(web_terminals)
        except ValueError:
            roles = None
        default_tier = web_terminals.get("default_tier")
        for raw in authored_people(web_terminals):
            entry = {"name": raw} if isinstance(raw, str) else raw
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                continue
            if sign_in_decides_tier(entry, web_terminals):
                continue
            if roles is None and entry.get("role"):
                continue
            try:
                tier = effective_tier(entry, roles or {}, default_tier, strict=True)
            except UnresolvedRoleError:
                continue
            if tier == _HISTORY_TIER:
                identities.append(name)
                break
    host = host_identity(config)
    if host and host not in identities:
        identities.append(host)
    return identities


def scenario_sessions_dir(config: Mapping[str, Any], project_dir: Path, identity: str) -> Path:
    """*identity*'s control-context state dir: where its seed file is written.

    Resolved from the passed config and project only -- never from the
    environment or the working directory -- so a deploy run from anywhere
    writes into the deployment it was handed.
    """
    from osprey_connectors.posture_store import STATE_DIR_NAME
    from osprey_connectors.workspace import agent_data_base_dir, anchored_path

    return anchored_path(agent_data_base_dir(config), Path(project_dir)) / STATE_DIR_NAME / identity


def _stable_id(
    anchor: datetime, identity: str, scenario: str, slug: str, leaf: str | int
) -> uuid.UUID:
    """The id of one seeded item: the same for the same anchor, fresh for another.

    The hub only fills what is absent, so a session laid down again at a new
    anchor must not carry the id of the one it replaces.
    """
    instant = anchor.astimezone(UTC).isoformat()
    return uuid.uuid5(DEMO_HISTORY_NS, f"{instant}/{identity}/{scenario}/{slug}/{leaf}")


def _seed_session(
    anchor: datetime,
    identity: str,
    scenario: str,
    rs: ResolvedSession,
    payloads: Mapping[tuple[str, str], ArtifactPayload],
) -> dict[str, Any]:
    """One seed-file session of *identity*: the resolved session, its ids and artifacts."""
    from osprey_facility.sessions import to_dict

    slug = rs.session.slug
    plain = to_dict(rs)
    parts: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    for index, (rp, part) in enumerate(zip(rs.parts, plain.pop("parts"), strict=True)):
        transcript_id = str(_stable_id(anchor, identity, scenario, slug, index))
        parts.append({"transcript_id": transcript_id, **part})
        artifacts.extend(
            {
                "entry_id": _stable_id(anchor, identity, scenario, slug, ra.spec.slug).hex[:12],
                "transcript_id": transcript_id,
                "at": ra.at.isoformat(),
                **payloads[(slug, ra.spec.slug)].fields(),
            }
            for rt in rp.turns
            for ra in rt.artifacts
        )
    return {
        "scenario": scenario,
        "key": parts[0]["transcript_id"],
        **plain,
        "parts": parts,
        "artifacts": artifacts,
    }


def write_scenario_sessions(
    config: dict,
    project_dir: Path | str,
    active: Sequence[str],
    anchor: datetime,
    *,
    archive_job: ArchiveJob | None = None,
) -> list[Path]:
    """Write ``scenario-sessions.json`` for every identity of :func:`history_identities`.

    Each active scenario's ``sessions`` block is resolved against ``anchor`` and
    its artifacts rendered; ids are derived stably from anchor, identity,
    scenario and slug. A ``plot`` is drawn from the archive that anchor writes,
    which takes the machine's model, so the plots of every scenario are rendered
    by one archive job (:mod:`osprey.simulation.archive_job`); a ``note`` and a
    ``data`` record state their own content and are rendered here.

    The file states the whole session history of the set: the hub replaces the
    sessions earlier scenarios laid down with the ones it lists, so a set that
    holds no sessions is written as an empty list.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: The deployment repo root.
        active: The activated set, as :func:`apply_scenarios` returned it.
        anchor: The persisted apply-time anchor; must be timezone-aware.
        archive_job: How the plots' job is run; ``None`` starts it through the
            built project's own compose invocation. Not run when no session
            holds a plot.

    Returns:
        The seed files written, one per identity that could be provisioned.

    Raises:
        RuntimeError: A session holds a plot and the job could not be run.
    """
    rendered = _render_scenario_sessions(
        config, project_dir, active, anchor, archive_job=archive_job
    )
    return _write_session_seeds(config, project_dir, rendered)


@dataclass(frozen=True)
class _RenderedSessions:
    """The set's sessions, resolved and with every artifact rendered; nothing written."""

    anchor: datetime
    held: list[tuple[str, Any, dict]]


def _render_scenario_sessions(
    config: dict,
    project_dir: Path | str,
    active: Sequence[str],
    anchor: datetime,
    *,
    archive_job: ArchiveJob | None = None,
) -> _RenderedSessions:
    """Resolve the set's sessions and render their artifacts, plots included."""
    from osprey.simulation.session_artifacts import (
        PLOT_FORM,
        STATED_FORMS,
        payloads_from_report,
        render_session_artifacts,
        session_plots_request,
    )
    from osprey_facility.sessions import parse_sessions, resolve

    project_dir = Path(project_dir)
    if anchor.tzinfo is None or anchor.utcoffset() is None:
        raise ValueError(f"anchor must be timezone-aware, got {anchor!r}")
    scenarios = view_scenarios(project_dir) or {}
    held = []
    for name in active:
        raw = (scenarios.get(name) or {}).get("sessions")
        if not raw:
            continue
        resolved = resolve(parse_sessions(raw, prefix=f"{name}.sessions"), anchor)
        payloads = render_session_artifacts(
            project_dir, list(active), resolved, anchor, forms=STATED_FORMS
        )
        held.append((name, resolved, payloads))
    plotted = [
        name
        for name, resolved, _ in held
        if any(
            artifact.spec.form == PLOT_FORM
            for session in resolved
            for part in session.parts
            for turn in part.turns
            for artifact in turn.artifacts
        )
    ]
    if plotted:
        if archive_job is None:
            archive_job = _project_archive_job(project_dir, config)
        plots = payloads_from_report(
            archive_job(session_plots_request(list(active), plotted, anchor))
        )
        for name, _, payloads in held:
            payloads.update(plots.get(name, {}))
    return _RenderedSessions(anchor=anchor, held=held)


def _write_session_seeds(
    config: dict, project_dir: Path | str, rendered: _RenderedSessions
) -> list[Path]:
    """Write the rendered sessions' seed file for every history identity."""
    import json

    from osprey.deployment.compose_generator import ensure_control_target_dir
    from osprey_connectors.safety_file import atomic_replace

    project_dir = Path(project_dir)
    anchor, held = rendered.anchor, rendered.held
    written: list[Path] = []
    for identity in history_identities(config):
        sessions = [
            _seed_session(anchor, identity, name, rs, payloads)
            for name, resolved, payloads in held
            for rs in resolved
        ]
        target = scenario_sessions_dir(config, project_dir, identity)
        try:
            ensure_control_target_dir(config, project_dir)
            ensure_control_target_dir(config, project_dir, identity)
            if not target.is_dir():
                logger.warning(
                    f"Scenario sessions not seeded for {identity}: {target} could not be provisioned"
                )
                continue
            path = target / SCENARIO_SESSIONS_FILENAME
            data = json.dumps(
                {"version": 1, "anchor": anchor.isoformat(), "sessions": sessions}, indent=2
            ).encode()
            atomic_replace(path, data, mode=_SEED_FILE_MODE)
        except Exception as e:
            logger.warning(f"Scenario sessions not seeded for {identity}: {type(e).__name__}: {e}")
            continue
        written.append(path)
    return written


def active_logbook_entries(config: dict, project_dir: Path) -> list[EnhancedLogbookEntry]:
    """The logbook entries the project's ALREADY-active scenarios narrate.

    Read back from the project's own state rather than composed from an argument:
    the caller here (a deploy) is not activating anything, it is writing down what
    the running world already says it is. The anchor comes from the same state, so
    the entries land where the telemetry that accompanies them already is — a
    fresh anchor would slide the narrative to a T0 nobody asked for.

    The entries are the ``logbook`` blocks of the simulator view's scenarios, in
    active-set order; a state-file name the view does not list is skipped. Their
    pictures resolve against the view's copies under ``scenarios/<name>/``.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: Root of the built project.

    Returns:
        The entries, or ``[]`` when the render carries no simulator view — a
        project with no simulated scenarios narrates nothing, which is a normal
        configuration and not a fault.
    """
    logbook, anchor = _active_narrative(config, project_dir)
    return [_to_enhanced_entry(entry, anchor) for entry in logbook]


def _active_narrative(config: dict, project_dir: Path) -> tuple[list[ScenarioLogEntry], datetime]:
    """The ALREADY-active scenarios' view entries and the anchor they resolve against.

    See :func:`active_logbook_entries`; the entries are empty when the render
    carries no simulator view.
    """
    from osprey_connectors.simulation.view import SCENARIOS_DIR, SimulatorView

    # Read in the facility zone, as the simulator reads the same anchor: a logbook
    # entry's ``days_ago`` and an ``at_when`` event's count the same calendar days.
    zone = get_facility_timezone()
    persisted = persisted_scenario_anchor(config, project_dir)
    anchor = persisted.astimezone(zone) if persisted is not None else datetime.now(zone)

    scenarios = view_scenarios(project_dir)
    if scenarios is None:
        return [], anchor

    names: list[str] = []
    for name in _active_state(config, project_dir)[0]:
        if name in scenarios:
            names.append(name)
        else:
            logger.warning(f"Unknown scenario {name!r} in the active set; ignoring")
    # A set that does not compose is served as nominal alone, so that is what it narrates.
    served, _ = composed_set(
        {name: scenario_targets(scenario) for name, scenario in scenarios.items()},
        resolve_active_scenarios(names),
    )
    files = SimulatorView.path_for_project(project_dir) / SCENARIOS_DIR
    return _view_logbook(scenarios, served, files), anchor


def _view_logbook(
    scenarios: Mapping[str, Mapping[str, Any]], names: Sequence[str], files: Path
) -> list[ScenarioLogEntry]:
    """The ``logbook`` entries of a scenario set, in set order.

    Args:
        scenarios: The simulator view's scenarios, by name.
        names: The set's scenario names; a name the view does not list narrates nothing.
        files: The view's scenario files directory; an entry's pictures resolve
            against ``files / <name>``.
    """
    from osprey_facility.scenarios import scenario_logbook

    return [
        entry
        for name in names
        if name in scenarios
        for entry in scenario_logbook(scenarios[name], files / name)
    ]


async def _export_qmd_mirror(ariel_config: dict, *, store_deadline_s: float | None = None) -> None:
    """Write the markdown mirror for entries that were just seeded.

    Seeding upserts rows straight into the logbook and skips the enhancement
    passes, so nothing writes the mirror the qmd sidecar indexes. Without this
    pass a seeded deployment answers ``keyword`` searches fine while ``hybrid``
    searches an index that was never built — the failure mode is an empty
    result set, not an error, so it reads as "the logbook has nothing on that".

    The rebuild variant is deliberate: seeding is preceded by a purge in one
    caller and gated on an empty logbook in the other, and a full rebuild is
    the only pass that also clears mirrored files for entries that are gone.

    A deployment without the ``qmd_export`` module has no mirror to keep, and
    :func:`~osprey.services.ariel_search.cli_operations.run_qmd_resync` makes
    this a no-op there.

    An entry vocabulary that is switched on but unusable leaves the mirror
    unwritten rather than failing the seed: the entries are in the logbook, and
    the sync service writes the mirror once the vocabulary is fixed.

    Args:
        ariel_config: ARIEL config section with its DSN already resolved.
    """
    from osprey.services.ariel_search.cli_operations import run_qmd_resync
    from osprey.services.ariel_search.exceptions import ModuleConfigError

    try:
        await run_qmd_resync(ariel_config, rebuild=True, store_deadline_s=store_deadline_s)
    except ModuleConfigError as exc:
        logger.warning(
            f"Logbook seeded, but the qmd mirror was not written: {exc}. "
            f"Fix {exc.key} under `config:` in profile.yml and run `osprey build`; "
            "the sync service writes the mirror once the vocabulary loads."
        )


async def seed_narrative_if_empty(
    ariel_config: dict,
    logbook: Sequence[ScenarioLogEntry],
    anchor: datetime,
    *,
    store_deadline_s: float | None = None,
) -> int:
    """Seed ``logbook``, with its pictures, into a logbook that has no entries yet.

    Strictly additive: a logbook with anything in it is left exactly as it is,
    because a deploy or a setup command has no licence to delete entries anyone
    wrote. The markdown mirror is rewritten after a seed (see
    :func:`_export_qmd_mirror`).

    Args:
        ariel_config: ARIEL config section with its DSN resolved.
        logbook: The entries to seed.
        anchor: The instant their relative timestamps resolve against.

    Returns:
        The number of entries seeded; ``0`` when the logbook already held entries.
    """
    from osprey.services.ariel_search import cli_operations

    if (
        await cli_operations.logbook_entry_count(ariel_config, store_deadline_s=store_deadline_s)
        > 0
    ):
        return 0
    with seed_payload(logbook, anchor) as (entries, pictures):
        seeded = await cli_operations.seed_logbook_entries(
            ariel_config, entries, pictures=pictures, store_deadline_s=store_deadline_s
        )
    await _export_qmd_mirror(ariel_config, store_deadline_s=store_deadline_s)
    return seeded


def seed_active_logbook(
    config: dict, project_dir: Path, ariel_config: dict, *, store_deadline_s: float | None = None
) -> int:
    """Write the deployment's narrative into a logbook that has none. Returns entries seeded.

    The counterpart of :func:`seed_archiver` for the other half of a simulated
    world: a deployment whose archive is full while its logbook is empty documents
    a machine nobody can read about, so the deploy narrates its active
    scenarios (:func:`active_logbook_entries`). Called by the deploy,
    which is why it is strictly additive where :func:`apply_scenarios`' own
    seeding purges first — an operator asking for a scenario is asking for that
    narrative and no other, but a deploy is asking for the stack to come up and
    has no licence to delete entries anyone wrote.

    So it writes only into an EMPTY logbook. A logbook with anything in it is left
    exactly as it is; the operator's route to a clean reseed remains
    ``osprey sim apply``.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: Root of the built project.
        ariel_config: ARIEL config section with its DSN already resolved.
        store_deadline_s: Seconds the caller gives the store to answer each
            time the seed opens it.

    Returns:
        The number of entries seeded; ``0`` when the project narrates none, or
        when the logbook already holds entries.
    """
    logbook, anchor = _active_narrative(config, project_dir)
    if not logbook:
        return 0
    return _run_coro(
        lambda: seed_narrative_if_empty(
            ariel_config, logbook, anchor, store_deadline_s=store_deadline_s
        )
    )


def archiver_store_config(config: dict, project_dir: Path) -> dict | None:
    """Connection parameters for the stored archive the project reads, if any.

    The store's connection block alone does not make it the project's archive:
    a preset carries ``archiver.mongodb_archiver`` for the store its deployment
    would run, and a project that selects another archiver never reads that
    store — so it has no stored history a scenario could need rewritten. Its
    ``archiver.type`` decides, resolved as the archiver factory resolves it.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: Root of the built project; supplies the ``.env``.

    Returns:
        The parameters :func:`archiver_store_connection` resolves, or ``None``
        when the project's archiver is not the MongoDB archiver, or when that
        function finds no store to connect to.
    """
    archiver = config.get("archiver") or {}
    if resolve_archiver_type(archiver) != MONGODB_ARCHIVER:
        return None
    return archiver_store_connection(config, project_dir)


def archiver_store_connection(config: dict, project_dir: Path) -> dict | None:
    """Connection parameters for the store ``archiver.mongodb_archiver`` names.

    Whichever archiver the project selects: a deploy that runs the store seeds
    it for the recorder that writes into it, read by the agent or not.

    The password is read from ``<project_dir>/.env`` **by name**, never from the
    ambient environment and never from a ``.env`` in the current directory. A
    scenario apply is routinely run from somewhere else — a test's temporary
    directory, a benchmark harness, another project — and picking up whatever
    ``MONGO_ROOT_PASSWORD`` happened to be exported would either fail
    confusingly or, far worse, rewrite a different deployment's archive.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: Root of the built project; supplies the ``.env``.

    A store named by ``url`` is one this deployment reads, never one it writes.

    Returns:
        The parameters, or ``None`` when the project declares no store host —
        a normal configuration, not a fault — or names its store by ``url``.
    """
    store = archiver_store_parameters(config)
    if store is None:
        return None

    from osprey_connectors.dotenv import parse_dotenv_file

    env_path = Path(project_dir) / ".env"
    env = parse_dotenv_file(env_path) if env_path.is_file() else {}
    store["password"] = env.get(store["password_env"])
    return store


def archiver_store_parameters(config: Mapping[str, Any]) -> dict | None:
    """What ``archiver.mongodb_archiver`` states about its store, without a password.

    The address is the one the block names, which is the store as the host
    reaches it. Who is connecting decides the rest: the host reads the password
    from the project's ``.env`` (:func:`archiver_store_connection`), and the
    archive job, inside the compose network, takes the address and the password
    its container was handed (:func:`osprey.simulation.archive_job.container_store`).

    Returns:
        The parameters with ``password`` unset, or ``None`` when the project
        declares no store host or names its store by ``url``.
    """
    archiver = config.get("archiver") or {}
    store = archiver.get(ARCHIVER_CONFIG_PREFIX)
    if not isinstance(store, dict) or not store.get("host") or store.get("url"):
        return None

    from osprey_connectors.connection import read_connection_settings

    connection = read_connection_settings(
        store,
        where=f"archiver.{ARCHIVER_CONFIG_PREFIX}",
        logins=frozenset({"password"}),
        unsupported_because="the archive store takes a username and auth.password_env",
        extra_auth_keys=frozenset({"source"}),
    )
    auth = store.get("auth") or {}
    password_env = str(auth.get("password_env") or "MONGO_ROOT_PASSWORD")

    return {
        "host": store["host"],
        # No ``port`` key means the store is the one this deployment publishes,
        # so its host port is the ``mongo`` slot of THIS config's block — never
        # the layout's default base, which would rewrite another deployment's
        # archive on a host running two.
        "port": int(store.get("port", default_port("mongo", base=resolve_port_base(config)))),
        "database": str(store.get("name") or "osprey_archiver"),
        "collection": str(store.get("collection") or "pv_history"),
        "auth_source": str(auth.get("source") or "admin"),
        "username": str(auth.get("username") or "osprey"),
        "password": None,
        "password_env": password_env,
        "timeout_s": connection.timeout_or(5),
        "ca_bundle": str(connection.ca_bundle) if connection.ca_bundle is not None else None,
    }


def persisted_scenario_anchor(config: dict, project_dir: Path) -> datetime | None:
    """The apply-time anchor T0 the project's scenario state already records.

    A deployment that has to *re-apply* its active set — a reseed after a knob
    change, say — must anchor that re-apply where the running world already is.
    Calling :func:`apply_scenarios` with ``now=None`` would mint a fresh anchor
    instead, silently sliding the whole timeline: the live VA's ``at_offset``
    events, the seeded logbook and the archive's event windows would all move to
    a T0 nobody asked for, as a side effect of a deploy that was supposed to
    rebuild the store and change nothing else.

    Args:
        config: The project's loaded ``config.yml``.
        project_dir: Root of the built project.

    Returns:
        The anchor as a timezone-aware datetime, or ``None`` when no set has
        been activated yet or the state file records no ``anchor=`` line — in
        which case there is no established timeline to preserve and a fresh
        anchor is the right answer.
    """
    # The state file's one parser, shared with every reader of the active set,
    # so the anchor line's format and its naive-value timezone rule cannot
    # differ between the file the simulator reads and the anchor read here.
    _names, anchor_epoch = _active_state(config, project_dir)
    if anchor_epoch is not None:
        return datetime.fromtimestamp(anchor_epoch, UTC)
    return None


def _require_pymongo() -> None:
    """Fail with the fix rather than with an ImportError nobody can act on."""
    try:
        import pymongo  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Rewriting the archive needs pymongo, which is not installed. "
            "It is a core dependency, so this environment is incomplete. "
            "Reinstall it with: pip install --upgrade osprey-framework"
        ) from exc


@contextmanager
def archiver_collection(store: dict):
    """Open the archive collection named by :func:`archiver_store_config`."""
    _require_pymongo()
    from pymongo import MongoClient

    from osprey_connectors.archiver import mongo_client_kwargs

    client: Any = MongoClient(
        **mongo_client_kwargs(
            url=None,
            host=store["host"],
            port=store["port"],
            username=store["username"],
            password=store["password"],
            auth_source=store["auth_source"],
            ca_bundle=store.get("ca_bundle"),
            timeout_s=store["timeout_s"],
        )
    )
    try:
        yield client[store["database"]][store["collection"]]
    finally:
        client.close()


def active_archiver_events(
    project_dir: Path, names: Sequence[str]
) -> Mapping[str, Sequence[Mapping[str, object]]]:
    """The composed archiver event scripts of an active set, by channel.

    Read from the ``archiver`` blocks of the simulator view's scenarios rather
    than from a live simulator, so the rewrite is decidable before anything is
    activated — the CLI can tell a user what is about to change while an abort
    still leaves the project untouched.

    Args:
        project_dir: Root of the built project.
        names: The requested scenario names.

    Returns:
        Each channel's events, in active-set order.

    Raises:
        ValueError: If the render carries no simulator view, or a requested
            scenario is not in it.
    """
    from osprey_connectors.simulation.archive import scenario_events

    scenarios = require_view_scenarios(project_dir)

    resolved = resolve_active_scenarios(names)
    # The first name is the always-active baseline, which a facility need not state.
    unknown = [name for name in resolved[1:] if name not in scenarios]
    if unknown:
        raise ValueError(f"Unknown scenario(s) {unknown!r}; available: {sorted(scenarios)}")

    return scenario_events(scenarios, resolved)


def _refuse_window_fraction(event: Mapping[str, object]) -> None:
    """Refuse an event positioned by window fraction, by name."""
    if "at" in event:
        raise ValueError(
            f"Archiver event {event!r} is positioned by window fraction ('at'), which "
            f"has no place in stored history — a fraction names a position in the "
            f"reader's window, not an instant. Use 'at_offset' (seconds relative to "
            f"the activation anchor) or 'at_when' (days and time of day before it) "
            f"instead."
        )


def _require_events(events: Sequence[Mapping[str, object]]) -> None:
    """Refuse an empty script rather than answer with an inverted window."""
    if not events:
        raise ValueError(
            "An empty archiver event script names no window: a channel with nothing "
            "to write has no stretch of history to recompute, protect or record. "
            "Skip the channel instead of asking for its window."
        )


def event_window(
    events: Sequence[Mapping[str, object]],
    anchor: float,
    horizon_start: float,
    *,
    tz: ZoneInfo | None = None,
    topoff: Mapping[str, object] | None = None,
) -> tuple[float, float]:
    """The absolute span one channel's events can affect, in epoch seconds.

    This is the span whose *values* have to be recomputed — every instant whose
    sample the script can change. A step or a ramp changes every sample from its
    position onward, so its span runs to the end of the archive, unless the step
    states an end, in which case its span stops there; a daily
    ``at_time`` event recurs on every date the archive covers, so its span is
    the whole archive. Both are measured against ``anchor`` — the apply-time T0
    written into the scenario state file, not this process's wall clock (a
    deploy's post-reseed re-apply passes the anchor the running world is already
    on; see :func:`seed_archiver`).

    It is deliberately *not* the span to densify or to protect from retention.
    A daily event's span is a month long but its evidence is a handful of
    minutes a day; treating the two as one would de-expire an entire deployment
    and insert dense samples across every quiet hour between the bumps. Ask
    :func:`event_subwindows` for those.

    Args:
        events: One channel's event script; must be non-empty.
        anchor: T0 in epoch seconds.
        horizon_start: Oldest instant the archive covers; clamps a span whose
            event is anchored further back than the archive reaches.
        tz: Timezone ``at_when`` calendar days are counted in. Defaults to the
            facility zone, matching where the engine places them.
        topoff: The channel's ``topoff`` seed record, which bounds how long a
            ``loss`` lasts; without one a loss runs to the anchor.

    Returns:
        ``(start, end)`` in epoch seconds. ``end`` is ``anchor`` for anything
        persistent.

    Raises:
        ValueError: If the script is empty, or an event is positioned by window
            *fraction*. A fraction names a place in whatever window a reader
            happens to ask for, which is not a place in stored history at all —
            there is no honest timestamp to write it at.
    """
    _require_events(events)
    start = anchor
    end = horizon_start
    for event in events:
        _refuse_window_fraction(event)
        if "at_time" in event:
            # A daily time-of-day recurs on every date the archive covers, so
            # the span its values reach over is the archive.
            return horizon_start, anchor
        at = _anchored_instant(event, anchor, tz)
        low, high = _occurrence_span(event, at, anchor, tz, topoff)
        start, end = min(start, low), max(end, high)
    return max(start, horizon_start), min(end, anchor)


def event_subwindows(
    events: Sequence[Mapping[str, object]],
    anchor: float,
    horizon_start: float,
    *,
    tz: ZoneInfo | None = None,
    topoff: Mapping[str, object] | None = None,
) -> list[tuple[float, float]]:
    """The stretches one channel's events are actually *evidence* over.

    One entry per occurrence rather than one per script: a spike contributes its
    own bump, a daily spike contributes one bump per date the archive covers,
    a step or a ramp — which genuinely does change every later sample —
    contributes the stretch from its position to the anchor, and a step with an
    end contributes only its own stretch. Overlapping
    stretches are merged, so the result is disjoint and ascending.

    These are the stretches the rewrite densifies and lifts retention from, and
    keeping them separate from :func:`event_window`'s single span is what stops
    a three-spike script from protecting the calm day between its bumps and a
    daily event from protecting the whole deployment.

    Args:
        events: One channel's event script; must be non-empty.
        anchor: T0 in epoch seconds.
        horizon_start: Oldest instant the archive covers. Occurrences are
            clamped to ``[horizon_start, anchor]``, and one that falls entirely
            outside it contributes nothing.
        tz: Timezone daily ``at_time`` occurrences and ``at_when`` calendar
            days are placed in. Defaults to the facility zone, matching where
            the engine places them.
        topoff: The channel's ``topoff`` seed record, which bounds how long a
            ``loss`` lasts; without one a loss runs to the anchor.

    Returns:
        Disjoint ``(start, end)`` pairs, ascending. Empty when every occurrence
        falls outside the archive.

    Raises:
        ValueError: As :func:`event_window`.
    """
    _require_events(events)
    windows: list[tuple[float, float]] = []
    for event in events:
        _refuse_window_fraction(event)
        windows.extend(
            _occurrence_span(event, at, anchor, tz, topoff)
            for at in _event_instants(event, anchor, horizon_start, tz)
        )
    clamped = [
        (max(start, horizon_start), min(end, anchor))
        for start, end in windows
        if end >= horizon_start and start <= anchor
    ]
    return _merge_intervals(clamped)


def _occurrence_span(
    event: Mapping[str, object],
    at: float,
    anchor: float,
    tz: ZoneInfo | None,
    topoff: Mapping[str, object] | None,
) -> tuple[float, float]:
    """The stretch one occurrence of an event at ``at`` changes, in epoch seconds.

    A spike reaches four sigmas either side of its instant. A burst starts at its
    instant and reaches :data:`BURST_WINDOW_TAUS` of its slowest decay after it. A
    loss starts at its instant and lasts until top-off has surely refilled it, or
    to the anchor on a channel no top-off refills. A step or a ramp runs from its
    instant to its end, or to the anchor.
    """
    from osprey_connectors.simulation.series import BURST_WINDOW_TAUS, loss_refill_bound

    shape = event["shape"]
    if shape == "spike":
        half = _event_number(event["width"]) * _SPIKE_WINDOW_SIGMAS
        return at - half, at + half
    if shape == "burst":
        slowest = max(
            _event_number(event["decay_s"]), _event_number(event.get("tail_decay_s", 0.0))
        )
        return at, at + BURST_WINDOW_TAUS * slowest
    if shape == "loss":
        bound = loss_refill_bound(event, topoff)
        return at, anchor if bound is None else at + bound
    until = _step_end(event, anchor, tz)
    return at, anchor if until is None else until


def _event_number(value: object) -> float:
    """``float(value)`` of an archiver event's number, read from an object-valued event.

    ``osprey build`` checks that every number an event states is an ``int`` or a
    ``float`` (:func:`osprey_facility.scenarios.check_scenario_events`).

    Raises:
        TypeError: ``value`` is not a string, a bytes object or a real number,
            worded as ``float`` words it.
    """
    if isinstance(value, str | bytes | bytearray | SupportsFloat | SupportsIndex):
        return float(value)
    raise TypeError(
        f"float() argument must be a string or a real number, not {type(value).__name__!r}"
    )


def _event_instants(
    event: Mapping[str, object], anchor: float, horizon_start: float, tz: ZoneInfo | None
) -> list[float]:
    """Every instant one event fires at, inside ``[horizon_start, anchor]``."""
    if "at_time" in event:
        from osprey_connectors.simulation.series import daily_occurrences

        if tz is None:
            tz = get_facility_timezone()
        return daily_occurrences(str(event["at_time"]), _np_array([horizon_start, anchor]), tz)
    return [_anchored_instant(event, anchor, tz)]


def _anchored_instant(event: Mapping[str, object], anchor: float, tz: ZoneInfo | None) -> float:
    """An ``at_offset`` or ``at_when`` event's instant, in the facility zone by default."""
    from osprey_connectors.simulation.series import anchored_instant

    return anchored_instant(event, anchor, tz if tz is not None else get_facility_timezone())


def _step_end(event: Mapping[str, object], anchor: float, tz: ZoneInfo | None) -> float | None:
    """A bounded ``step``'s end instant, or ``None`` for an event that persists to the anchor."""
    if event["shape"] != "step":
        return None
    from osprey_connectors.simulation.series import step_end

    return step_end(event, anchor, tz if tz is not None else get_facility_timezone())


def _merge_intervals(windows: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Overlapping or touching spans collapsed into disjoint ascending ones."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _inside(windows: Sequence[tuple[float, float]] | None, moment: float) -> bool:
    """Whether an instant falls in any of these spans."""
    return any(start <= moment <= end for start, end in windows or ())


def seed_archiver(
    project_dir: Path,
    config: dict,
    names: Sequence[str],
    anchor: datetime,
    *,
    archive_job: ArchiveJob | None = None,
) -> ArchiverSeedResult:
    """Have the stored archive rewritten so it tells the newly active set's story.

    Call this *after* the set has been activated. The rewrite reads its values
    from the archive composite of the new set, which takes the machine's model,
    so it runs as an archive job in the virtual accelerator's image
    (:func:`rewrite_event_windows` is what the job does). Decided here, on the
    host, is whether there is a stored archive to rewrite at all, and what the
    job is told: the requested names, the apply-time anchor, and the anchor the
    scenario state file records, which lives outside the render the job reads.

    Args:
        project_dir: Root of the built project; supplies ``.env`` and the
            scenario state.
        config: The project's loaded ``config.yml``.
        names: The requested scenario names.
        anchor: The apply-time anchor T0 — the *same* instant that was written
            into the scenario state file. It has to be: the archive composite
            places ``at_offset`` events from the state file's anchor, so a
            window computed against any other clock would describe a stretch of
            history the composite is not writing its events into. One clock for
            the telemetry, the narrative and the archive is the whole invariant.
        archive_job: How the job is run; ``None`` starts it through the built
            project's own compose invocation.

    Returns:
        What changed, or a result carrying ``skipped`` when the project has no
        stored archive to rewrite, or the store has not been seeded yet.

    Raises:
        RuntimeError: If the store is configured but its password is not in the
            project's ``.env``, or the job could not be run.
        ValueError: If an active scenario positions an archiver event by window
            fraction, which stored history cannot represent.
    """
    store = archiver_store_config(config, project_dir)
    if store is None:
        return ArchiverSeedResult(skipped="project declares no MongoDB archive")
    if not store["password"]:
        raise RuntimeError(_missing_password_message(project_dir, store))

    if archive_job is None:
        archive_job = _project_archive_job(project_dir, config)
    persisted = persisted_scenario_anchor(config, project_dir)
    report = archive_job(
        {
            "op": REWRITE_WINDOWS_OP,
            "names": list(names),
            "anchor_s": anchor.timestamp(),
            "persisted_anchor_s": None if persisted is None else persisted.timestamp(),
        }
    )
    result = ArchiverSeedResult.from_report(report)

    if result.uncovered:
        logger.warning(
            f"{result.uncovered} dense sample(s) an event window called for were left out: "
            f"the archive has no coverage there to densify."
        )
    # As above: `osprey sim apply` echoes `✓ Archive rewritten: <describe()>`
    # itself, and on a deploy the reseed's closing step carries the same counts.
    return result


def rebuild_archive(
    project_dir: Path,
    config: dict,
    names: Sequence[str],
    anchor: datetime,
    *,
    archive_job: ArchiveJob | None = None,
) -> ArchiverSeedResult:
    """Have the stored archive rebuilt for a newly applied set.

    Call this *after* the set has been activated. The archive job drops the
    store's samples and their waveform sibling, writes the generated history of
    the set up to ``anchor``, which becomes the generated-until instant (the
    manifest's ``generated_until``), and then rewrites the set's event windows as
    :func:`rewrite_event_windows` does. Every sample recorded before the apply
    goes with the drop. The archive's shape is the one a deploy seeds, so the
    next ``osprey up`` finds the store matching and leaves it alone.

    Args:
        project_dir: Root of the built project; supplies ``.env``.
        config: The project's loaded ``config.yml``.
        names: The requested scenario names.
        anchor: The apply-time anchor T0, the one written into the scenario
            state file.
        archive_job: How the job is run; ``None`` starts it through the built
            project's own compose invocation.

    Returns:
        What was written, or a result carrying ``skipped`` when the project has
        no stored archive, or the store has not been seeded yet.

    Raises:
        RuntimeError: If the store is configured but its password is not in the
            project's ``.env``, or the job could not be run.
        ValueError: If the archive knobs are malformed, or an active scenario
            positions an archiver event by window fraction.
    """
    from osprey_connectors.simulation.archive import SeedKnobs

    store = archiver_store_config(config, project_dir)
    if store is None:
        return ArchiverSeedResult(skipped="project declares no MongoDB archive")
    if not store["password"]:
        raise RuntimeError(_missing_password_message(project_dir, store))

    knobs = SeedKnobs.from_config(config)
    if archive_job is None:
        archive_job = _project_archive_job(project_dir, config)
    report = archive_job(
        {
            "op": REBUILD_ARCHIVE_OP,
            "names": list(names),
            "anchor_s": anchor.timestamp(),
            "knobs": dataclasses.asdict(knobs),
            "compression": archive_compression(config),
        }
    )
    result = ArchiverSeedResult.from_report(report)
    if result.uncovered:
        logger.warning(
            f"{result.uncovered} dense sample(s) an event window called for were left out: "
            f"the archive has no coverage there to densify."
        )
    return result


def archive_compression(config: Mapping[str, Any]) -> str:
    """The block compressor the stored archive is seeded with, ``zstd`` unless stated."""
    services = config.get("services") or {}
    return str((services.get(ARCHIVER_STORE_SERVICE) or {}).get("compression") or "zstd")


#: The compose service of the stored archive, whose block states its compressor.
ARCHIVER_STORE_SERVICE = "mongodb"

#: The archive job's operation that rewrites the event windows of a stored archive.
REWRITE_WINDOWS_OP = "rewrite-windows"

#: The archive job's operation that rebuilds a stored archive for an applied set.
REBUILD_ARCHIVE_OP = "rebuild-archive"

#: Why a store with no seed manifest is left alone by the rewrite.
UNSEEDED_ARCHIVE = "the archive has not been seeded yet — run 'osprey up'"


def _project_archive_job(project_dir: Path, config: Mapping[str, Any]) -> ArchiveJob:
    """The archive job of the built project at ``project_dir``, started through compose."""
    from osprey.deployment.container_lifecycle import project_archive_job

    return project_archive_job(project_dir, config)


def rewrite_event_windows(
    collection,
    archive: ArchiveComposite,
    manifest: dict,
    *,
    project_dir: Path,
    config: Mapping[str, Any],
    names: Sequence[str],
    anchor_s: float,
) -> ArchiverSeedResult:
    """Rewrite the stored archive so it tells the active set's story.

    What the archive job does for :func:`seed_archiver`, on the collection it
    opened and the archive composite it built
    (:func:`~osprey_connectors.simulation.archive.build`) of the new set at the
    anchor the state file records. That composite is what the rewrite reads its
    values from, and one recompute under the new set is both the restore and
    the apply.

    That collapse is the design, and it is worth being explicit about. A
    previous set's events left their marks on some windows, and the naive
    reading of "restore, then apply" is two passes. But every value in this
    archive is a pure function of ``(channel, timestamp)`` *under the active
    set* — so recomputing the union of the old touched windows and the new
    event windows, once, under the set now in force, lands every document on
    its correct final value in one pass. A channel the new set does not touch
    recomputes to its bare base, which is exactly what restoring it means. Two
    passes would do the same arithmetic twice and leave a window in an
    intermediate state in between.

    What is genuinely two-sided is *expiry*, because it does not follow from the
    values, and it is decided one document at a time: a document whose own
    timestamp falls inside a live event window has its expiry removed, so
    retention can never prune the evidence a scenario is about to be diagnosed
    from, and every other document in the recomputed span — including the whole
    stretch that only the previous set touched — gets its tier's stamp back.
    Dense samples this rewrite inserted are likewise deleted and re-inserted
    rather than recomputed — they exist only where an event needs resolution the
    coarse grid cannot give.

    The order of the writes is a durability contract rather than an efficiency
    one. The touched-window ledger goes down *first*, naming the union of the
    old and the new windows, and is narrowed to the new ones only once the
    rewrite has returned: a process that dies part way through has already
    written event values into windows the narrowed ledger would not mention, and
    a window no ledger names is one no later apply ever comes back for.

    Args:
        collection: The archive's sample collection.
        archive: The archive composite of ``names`` at the persisted anchor.
        manifest: The store's seed manifest.
        project_dir: Root of the built project; supplies the simulator view.
        config: The project's loaded ``config.yml``.
        names: The requested scenario names.
        anchor_s: The apply-time anchor T0, in epoch seconds.

    Returns:
        What changed.

    Raises:
        ValueError: If an active scenario positions an archiver event by window
            fraction, which stored history cannot represent, or the manifest
            states ``seeded_at`` instead of ``generated_until``.
    """
    from osprey_connectors.simulation.archive import SeedKnobs

    if "generated_until" not in manifest and "seeded_at" in manifest:
        raise ValueError(
            "The stored archive was generated by an older OSPREY: its manifest states "
            "`seeded_at`, which is now `generated_until`, so it cannot be read. Rebuild "
            "it with `osprey sim apply <scenarios>`, or redeploy with `osprey up`."
        )
    knobs = SeedKnobs.from_config(config)
    # An empty script is not a window: it names a channel the scenario mentions
    # and then leaves alone, and asking for its span would invert one.
    events = {
        pv: script for pv, script in active_archiver_events(project_dir, names).items() if script
    }
    tz = get_facility_timezone()

    # A channel the view does not archive has no stored history to rewrite.
    archived = set(archive.addresses)
    events = {pv: script for pv, script in events.items() if pv in archived}

    horizon_start = _archive_start(collection, manifest, anchor_s, knobs)
    previous = _ledger_windows(manifest)
    current = {
        pv: event_window(script, anchor_s, horizon_start, tz=tz, topoff=archive.topoff_record(pv))
        for pv, script in events.items()
    }
    live = {
        pv: event_subwindows(
            script, anchor_s, horizon_start, tz=tz, topoff=archive.topoff_record(pv)
        )
        for pv, script in events.items()
    }
    spans = _union_spans(previous, current)

    result = ArchiverSeedResult(channels=tuple(sorted(current)))

    # The ledger goes down first, and it names the *union* — every window
    # this run is about to disturb, not the ones it means to leave marked.
    # A process that dies mid-rewrite has already written event values into
    # windows the new ledger would not mention, and a window no ledger names
    # is a window no later apply ever comes back for: the marks would be
    # permanent and unsignalled. A superset costs the next apply one extra
    # recompute over a stretch that is already at its base value.
    #
    # Written whenever there is anything at all to disturb, including when
    # the union happens to equal the new windows — which is exactly the case
    # on a store no scenario has touched yet. Skipping it there because "the
    # ledger would say the same thing at the end anyway" would leave the
    # *first* eventful apply on every fresh deployment writing marks under
    # an empty ledger, which is the one crash nothing could recover from.
    #
    # Any guard here must be phrased against what is already *on disk*,
    # never against what this run intends to leave behind; the unconditional
    # form is the one that cannot be got wrong, and it costs one small
    # manifest write per eventful apply.
    if spans:
        _write_ledger(collection, spans, anchor_s)

    # Dense inserts are keyed to the windows that needed them; a window that
    # is no longer an event window must not keep resolution nothing asked
    # for, so they go before anything is recomputed.
    regions = _merge_intervals(list(spans.values()))
    result.removed = _drop_densified(collection, regions)

    result.updated, result.restored = _rewrite_documents(collection, archive, knobs, spans, live)
    result.inserted, result.uncovered = _densify(collection, archive, live, knobs)

    _write_ledger(collection, current, anchor_s)
    return result


def _missing_password_message(project_dir: Path, store: dict) -> str:
    """Why an archive rewrite cannot proceed without the project's own password."""
    return (
        f"The archive is configured but {store['password_env']} is not in "
        f"{project_dir / '.env'}, so its history cannot be rewritten and would "
        f"contradict the scenario now active. Run 'osprey up' to mint it."
    )


def preflight_archive_rewrite(
    project_dir: Path,
    config: dict,
    names: Sequence[str],
) -> dict | None:
    """Decide the archive rewrite *before* anything has been activated.

    :func:`active_archiver_events` is readable straight from the simulator view,
    with no engine and no store, precisely so this is possible — and this is the
    caller that uses it. Every refusal :func:`seed_archiver` can raise before a
    document is touched (an event positioned by window fraction, a store whose
    password the project's ``.env`` does not carry, a render with no archive job
    to run the rewrite) is raised here instead, while the scenario is still
    inactive and the logbook still intact.

    Reaching those refusals from inside the rewrite would leave the world half
    applied: telemetry live, narrative reseeded, history untouched and
    contradicting both — which is the exact divergence this feature removes.

    Args:
        project_dir: Root of the built project.
        config: The project's loaded ``config.yml``.
        names: The requested scenario names.

    Returns:
        The store parameters, or ``None`` when the project declares no stored
        archive and there is nothing to rewrite.

    Raises:
        ValueError: If the render carries no simulator view, a scenario name
            is unknown, or an active scenario positions an archiver event by
            window fraction.
        RuntimeError: If the store is configured but its password is not in the
            project's ``.env``, or the render carries no archive job.
    """
    for script in active_archiver_events(project_dir, names).values():
        for event in script:
            _refuse_window_fraction(event)

    store = archiver_store_config(config, project_dir)
    if store is None:
        return None
    if not store["password"]:
        raise RuntimeError(_missing_password_message(project_dir, store))
    # Building the invocation is the check: it refuses a render that holds no
    # archive job, and starts nothing.
    _project_archive_job(project_dir, config)
    return store


def archive_seeded(store: dict) -> bool | None:
    """Whether a deploy has seeded *store*; ``None`` when it cannot be read from here.

    A store without the seed's manifest holds nothing a rebuild would replace:
    the rebuild skips it (:data:`UNSEEDED_ARCHIVE`).
    """
    from osprey_connectors.simulation.archive import MANIFEST_ID

    try:
        with archiver_collection(store) as collection:
            return collection.find_one({"_id": MANIFEST_ID}) is not None
    except Exception:
        logger.debug("The archive manifest could not be read", exc_info=True)
        return None


def _archive_start(collection, manifest: dict, anchor_s: float, knobs: SeedKnobs) -> float:
    """The oldest instant this archive actually covers.

    Read from the store rather than computed from the anchor: retention has been
    pruning the far end since the day it was seeded, and a horizon derived from
    arithmetic would claim coverage that expired days ago. Falls back to the
    manifest's ``generated_until`` less the retention span when the store is somehow
    empty of dated samples, which is the coverage a fresh seed would have.

    Windows are clamped to this so an event anchored further back than the
    archive reaches writes into the history that exists instead of describing
    history that does not.
    """
    from osprey_connectors.simulation.archive import oldest_sample

    oldest = oldest_sample(collection)
    if oldest is not None:
        return float(oldest.timestamp())
    generated_until = manifest.get("generated_until")
    if isinstance(generated_until, datetime):
        aware = (
            generated_until
            if generated_until.tzinfo is not None
            else generated_until.replace(tzinfo=UTC)
        )
        return float(aware.timestamp()) - knobs.retention_s
    return anchor_s - knobs.retention_s


def _ledger_windows(manifest: dict) -> dict[str, tuple[float, float]]:
    """The windows a previous apply reported touching, by channel."""
    windows: dict[str, tuple[float, float]] = {}
    for entry in manifest.get("touched_windows") or []:
        try:
            start, end = float(entry["start"]), float(entry["end"])
            for pv in entry["channels"]:
                windows[str(pv)] = (start, end)
        except (KeyError, TypeError, ValueError):
            logger.warning(f"Ignoring an unreadable touched-window ledger entry: {entry!r}")
    return windows


def _ledger_entries(windows: dict[str, tuple[float, float]]) -> list[dict]:
    """The ledger to store, grouping channels that share a window."""
    grouped: dict[tuple[float, float], list[str]] = {}
    for pv, span in windows.items():
        grouped.setdefault(span, []).append(pv)
    return [
        {"start": start, "end": end, "channels": sorted(channels)}
        for (start, end), channels in sorted(grouped.items())
    ]


def _write_ledger(collection, windows: dict[str, tuple[float, float]], anchor_s: float) -> None:
    """Record the windows a later apply has to recompute over."""
    from osprey_connectors.simulation.archive import MANIFEST_ID

    collection.update_one(
        {"_id": MANIFEST_ID},
        {"$set": {"touched_windows": _ledger_entries(windows), "touched_anchor": anchor_s}},
    )


def _union_spans(
    previous: dict[str, tuple[float, float]],
    current: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """The span each channel needs recomputing over, old and new together.

    A channel in both maps needs the union of its two spans: the old marks have
    to be recomputed away and the new ones written, and one span covering both
    does each document exactly once.
    """
    spans: dict[str, tuple[float, float]] = {}
    for pv in set(previous) | set(current):
        old, new = previous.get(pv), current.get(pv)
        if old and new:
            spans[pv] = (min(old[0], new[0]), max(old[1], new[1]))
        else:
            spans[pv] = old or new  # type: ignore[assignment]
    return spans


def _region_documents(collection, channels: Sequence[str], start: float, end: float) -> list[dict]:
    """Existing documents in a span, projected to ``date`` and these channels."""
    projection = {
        "date": 1,
        EXPIRE_FIELD_NAME: 1,
        **dict.fromkeys((field_name(pv) for pv in channels), 1),
    }
    cursor = collection.find(
        {
            "date": {
                "$gte": datetime.fromtimestamp(start, UTC),
                "$lte": datetime.fromtimestamp(end, UTC),
            }
        },
        projection,
    ).sort("date", 1)
    return list(cursor)


def _stamps(documents: Sequence[dict]) -> list[datetime]:
    """The instants a set of documents was sampled at, UTC-aware."""
    return [
        doc["date"] if doc["date"].tzinfo is not None else doc["date"].replace(tzinfo=UTC)
        for doc in documents
    ]


def _match_stored_type(existing, value):
    """Coerce a recomputed value to the type the stored one already had.

    The store is its own schema authority here. The base seed wrote each channel
    in the type the machine serves it as — a flag as a boolean, an enumeration
    as an integer — and a rewrite that put a float on a flag channel would leave
    that channel's history changing type partway through, which reads as a
    different instrument rather than a different value.
    """
    if isinstance(existing, bool):
        return bool(value)
    if isinstance(existing, int):
        return int(value)
    if isinstance(existing, str):
        return str(value)
    return float(value)


def _rewrite_documents(
    collection,
    archive: ArchiveComposite,
    knobs: SeedKnobs,
    spans: dict[str, tuple[float, float]],
    live: dict[str, list[tuple[float, float]]],
) -> tuple[int, int]:
    """Recompute every document the old and the new set between them reach.

    One pass over the union of the spans, and every document visited exactly
    once. Values come from the archive composite at each document's *own*
    timestamp, so the rewrite lands on exactly what the simulator serves at that
    instant — the same property the base seed relies on, applied to a narrower
    window.

    Expiry is decided **per document**, from whether that document's own
    timestamp falls inside a live event window of a channel it actually carries.
    Inside one, the expiry is removed outright: retention must never prune the
    stretch of history a scenario exists to be diagnosed from. Outside one, the
    document goes back under its tier's ordinary lifetime, so a window a
    previous set protected starts ageing again the moment it stops being
    evidence. Deciding this once per *region* instead — the union of the old and
    the new window is a region, and it is live at one end and dead at the other
    — would leave the whole old window unexpiring for good: the new ledger does
    not name it, so no later apply would ever come back for it.

    Returns:
        ``(updated, restored)`` — documents this pass actually wrote, split by
        whether they now carry the new set's story or were put back under
        retention. A document whose values and expiry are already correct is not
        rewritten and not counted, so re-applying the set in force reports zero.
    """
    from osprey_connectors.simulation.archive import tier_expiry

    if not spans:
        return 0, 0
    channels = sorted(spans)
    start = min(span[0] for span in spans.values())
    end = max(span[1] for span in spans.values())
    documents = _region_documents(collection, channels, start, end)
    if not documents:
        return 0, 0

    stamps = _stamps(documents)
    epochs = [stamp.timestamp() for stamp in stamps]
    values = _recomputed_values(archive, spans, channels, epochs)
    expiry = tier_expiry(knobs, _np_array(epochs))

    from pymongo import UpdateOne

    operations = []
    updated = restored = 0
    for index, document in enumerate(documents):
        protected = False
        changed: dict[str, Any] = {}
        for pv in channels:
            field = field_name(pv)
            column = values.get(pv)
            if column is None or index not in column or field not in document:
                continue
            value = _match_stored_type(document[field], column[index])
            if document[field] != value:
                changed[field] = value
            # Per channel *and* per timestamp — do not simplify to a test against
            # the merged live windows of every channel. The two are behaviourally
            # identical on this schema, because a base-seeded document carries
            # every channel and so is "inside" the merged windows exactly when it
            # is inside its own channel's; no test here can tell them apart. What
            # makes them different is the sparse documents: a dense insert
            # carries only the channels live at its instant, and a channel-blind
            # test would protect it on a neighbour's evidence rather than its own.
            protected = protected or _inside(live.get(pv), epochs[index])
        update = _expiry_update(document, protected, float(expiry[index]))
        if changed:
            update.setdefault("$set", {}).update(changed)
        if not update:
            continue
        operations.append(UpdateOne({"_id": document["_id"]}, update))
        if protected:
            updated += 1
        else:
            restored += 1

    for batch in _chunked(operations, _WRITE_CHUNK):
        collection.bulk_write(batch, ordered=False)
    return updated, restored


def _recomputed_values(
    archive: ArchiveComposite,
    spans: dict[str, tuple[float, float]],
    channels: Sequence[str],
    epochs: Sequence[float],
) -> dict[str, dict[int, Any]]:
    """Each channel's recomputed values, by document index, over its own span.

    Read over the channel's own span rather than over the union of every
    channel's: a daily event's occurrences are placed inside the window it is
    asked for, so widening that window to accommodate an unrelated channel would
    make one channel's history depend on which other channels the active set
    happens to touch. A channel the archive does not carry is left as stored.
    """
    archived = set(archive.addresses)
    values: dict[str, dict[int, Any]] = {}
    for pv in channels:
        low, high = spans[pv]
        indices = [index for index, epoch in enumerate(epochs) if low <= epoch <= high]
        if not indices or pv not in archived:
            continue
        series = archive.series(pv, [epochs[index] for index in indices])
        values[pv] = dict(zip(indices, series, strict=True))
    return values


def _expiry_update(document: Mapping[str, Any], protected: bool, expiry_s: float) -> dict:
    """The expiry half of one document's update, empty when it is already right."""
    held = document.get(EXPIRE_FIELD_NAME)
    if protected:
        return {"$unset": {EXPIRE_FIELD_NAME: ""}} if held is not None else {}
    wanted = datetime.fromtimestamp(expiry_s, UTC)
    if isinstance(held, datetime):
        aware = held if held.tzinfo is not None else held.replace(tzinfo=UTC)
        # The store keeps datetimes to the millisecond, so an exact compare
        # would report a change on every re-apply of an unchanged window.
        if abs((aware - wanted).total_seconds()) < 0.001:
            return {}
    return {"$set": {EXPIRE_FIELD_NAME: wanted}}


def _densify(
    collection,
    archive: ArchiveComposite,
    live: dict[str, list[tuple[float, float]]],
    knobs: SeedKnobs,
) -> tuple[int, int]:
    """Add dense samples between the coarse ones inside the live event windows.

    Most of the archive is a month deep at a coarse cadence, and a spike whose
    width is comparable to that cadence would be represented by one or two
    points — a shape no operator could read and no correlation could find. The
    inserts carry *only* the channels live at each instant: the schema allows a
    sparse document, so a dense sample of the channels an event touches costs a
    fraction of a full one, and every other channel keeps the coarse history it
    genuinely has rather than being given invented resolution.

    Densification runs once over the merged live windows, not once per channel,
    so an instant two channels share gets one document carrying both. Filling
    per channel would let whichever ran first claim the timestamp and leave the
    other with a hole — and the order it ran in would be a set-iteration
    accident, so the archive would come out differently run to run.

    Each insert is marked (:data:`DENSIFIED_FIELD`) and left unexpiring, so a
    later rewrite can tell them from seeded samples and take them away again
    when the window stops being an event window.

    Returns:
        ``(inserted, uncovered)`` — samples written, and grid points left empty
        because the store has no coverage there to densify.
    """
    if not live:
        return 0, 0
    intervals = _merge_intervals([window for windows in live.values() for window in windows])
    if not intervals:
        return 0, 0

    types = _stored_types(collection, sorted(live))
    inserted = uncovered = 0
    for start, end in intervals:
        added, missed = _densify_interval(collection, archive, live, knobs, types, start, end)
        inserted += added
        uncovered += missed
    return inserted, uncovered


def _densify_interval(
    collection,
    archive: ArchiveComposite,
    live: dict[str, list[tuple[float, float]]],
    knobs: SeedKnobs,
    types: Mapping[str, Any],
    start: float,
    end: float,
) -> tuple[int, int]:
    """Fill one live window's coarse stretches, and only its coarse stretches.

    A grid point is filled only when it lies strictly between two stored samples
    no further apart than the coarse cadence — that is what "between the coarse
    ones" means, and it is the difference between adding resolution to history
    the store has and manufacturing history it does not. A recorder outage, a
    stretch that expired, or a window reaching past the newest sample all leave
    gaps wider than the coarse cadence, and inventing a month of samples across
    one of them would be the same defect this feature exists to remove, told in
    the opposite direction.
    """
    reach = float(knobs.tail_cadence_sec)
    grid = [
        moment
        for moment in _aligned_epochs(start, end, knobs.hot_cadence_sec)
        if moment % knobs.tail_cadence_sec != 0
    ]
    if not grid:
        return 0, 0

    # One coarse cadence of margin either side, so a grid point at the very edge
    # of the window can still see the stored sample that brackets it.
    neighbours = sorted(
        stamp.timestamp()
        for stamp in _stamps(_region_documents(collection, [], start - reach, end + reach))
    )
    held = set(neighbours)

    wanted: dict[float, tuple[str, ...]] = {}
    uncovered = 0
    for moment in grid:
        if moment in held:
            continue
        channels = tuple(pv for pv in sorted(live) if _inside(live[pv], moment))
        if not channels:
            continue
        if not _bracketed(neighbours, moment, reach):
            uncovered += 1
            continue
        wanted[moment] = channels

    if not wanted:
        return 0, uncovered

    documents = _dense_documents(archive, types, wanted)
    for batch in _chunked(documents, _WRITE_CHUNK):
        collection.insert_many(batch, ordered=False)
    return len(documents), uncovered


def _bracketed(neighbours: Sequence[float], moment: float, reach: float) -> bool:
    """Whether two stored samples no more than ``reach`` apart straddle ``moment``."""
    import bisect

    index = bisect.bisect_left(neighbours, moment)
    if index == 0 or index >= len(neighbours):
        return False
    return neighbours[index] - neighbours[index - 1] <= reach


def _dense_documents(
    archive: ArchiveComposite,
    types: Mapping[str, Any],
    wanted: Mapping[float, tuple[str, ...]],
) -> list[dict]:
    """The documents to insert: one per instant, carrying the channels live at it."""
    moments = sorted(wanted)
    stamps = [datetime.fromtimestamp(moment, UTC) for moment in moments]
    columns: dict[str, dict[int, Any]] = {}
    for pv in sorted({pv for channels in wanted.values() for pv in channels}):
        indices = [index for index, moment in enumerate(moments) if pv in wanted[moment]]
        series = archive.series(pv, [moments[index] for index in indices])
        columns[pv] = dict(zip(indices, series, strict=True))

    documents = []
    for index, moment in enumerate(moments):
        document: dict = {"date": stamps[index], DENSIFIED_FIELD: True}
        for pv in wanted[moment]:
            # Same coercion the updates use: a flag channel seeded as a boolean
            # must not acquire a float beside it half way through its history.
            document[field_name(pv)] = _match_stored_type(types.get(pv), columns[pv][index])
        documents.append(document)
    return documents


def _stored_types(collection, channels: Sequence[str]) -> dict[str, Any]:
    """One stored value per channel, as the type authority for inserts.

    The store is its own schema authority (see :func:`_match_stored_type`), and
    an insert has no document of its own to read that from — so it reads one
    from the channel's existing history instead.
    """
    samples: dict[str, Any] = {}
    for pv in channels:
        field = field_name(pv)
        document = collection.find_one({field: {"$exists": True}}, {field: 1})
        if document is not None:
            samples[pv] = document.get(field)
    return samples


def _chunked(items: Sequence[Any], size: int) -> Iterator[list]:
    """Split a batch of writes into round trips the server will accept."""
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def _aligned_epochs(start: float, end: float, cadence: int) -> list[float]:
    """Whole multiples of ``cadence`` since the epoch inside ``[start, end]``.

    The same alignment the base seed's grid uses, so an inserted sample lands on
    a timestamp the seeded grid would have used had the window been dense —
    never half a cadence away from one, which would leave two samples where the
    archive should hold one.
    """
    first = math.ceil(start / cadence) * cadence
    return [float(moment) for moment in range(int(first), int(end) + 1, cadence)]


def _np_array(values):
    """Local numpy import: this module is reachable from config-loading paths."""
    import numpy as np

    return np.asarray(values, dtype=float)


def _drop_densified(collection, windows: Sequence[tuple[float, float]]) -> int:
    """Delete the dense samples a previous rewrite inserted in these windows."""
    removed = 0
    for start, end in windows:
        outcome = collection.delete_many(
            {
                DENSIFIED_FIELD: True,
                "date": {
                    "$gte": datetime.fromtimestamp(start, UTC),
                    "$lte": datetime.fromtimestamp(end, UTC),
                },
            }
        )
        removed += outcome.deleted_count
    return removed


def _to_enhanced_entry(entry: ScenarioLogEntry, now: datetime) -> EnhancedLogbookEntry:
    """Convert a scenario's :class:`ScenarioLogEntry` to an ``EnhancedLogbookEntry``.

    Mirrors ``GenericJSONAdapter._convert_entry`` field mapping so seeded entries
    are indistinguishable from ingested ones: ``raw_text`` is title + body, and
    title/tags/categories/loto_tag plus any ``extra`` ride in ``metadata``.
    ``attachments`` starts empty: the entry's pictures are stored and linked by
    the seeder once the row exists (see :func:`seed_payload`).
    """
    timestamp = resolve_relative_timestamp(entry.when, now)
    if entry.title and entry.text:
        raw_text = f"{entry.title}\n\n{entry.text}"
    else:
        raw_text = entry.title or entry.text

    from osprey.services.ariel_search.entry_url import SIMULATION_SOURCE_SYSTEM

    metadata: dict = {}
    if entry.title:
        metadata["title"] = entry.title
    if entry.tags:
        metadata["tags"] = list(entry.tags)
    if entry.categories:
        metadata["categories"] = list(entry.categories)
    if entry.loto_tag:
        metadata["loto_tag"] = entry.loto_tag
    metadata.update(entry.extra)

    return {
        "entry_id": entry.entry_id,
        "source_system": SIMULATION_SOURCE_SYSTEM,
        "timestamp": timestamp,
        "author": entry.author,
        "raw_text": raw_text,
        "attachments": [],
        "metadata": metadata,
        "created_at": now,
        "updated_at": now,
    }


@contextmanager
def seed_payload(
    logbook: Sequence[ScenarioLogEntry], anchor: datetime
) -> Iterator[tuple[list[EnhancedLogbookEntry], dict[str, tuple[Path, ...]]]]:
    """What seeding writes for bundle entries: the rows, and each row's picture files.

    A shipped picture is handed over as its bundle file. A plot spec is drawn
    (:func:`~osprey.simulation.plots.render_plot_spec`) with its last point at
    the entry's resolved timestamp, so its time axis shows that entry's dates,
    and is handed over as a file named by the spec's ``filename`` in a
    temporary directory that lives exactly as long as this context. Seed
    inside the ``with`` block.

    Args:
        logbook: Bundle entries, in the order they are seeded.
        anchor: The instant their relative timestamps resolve against.

    Yields:
        The converted entries, and the picture files keyed by entry id, in each
        entry's own order (entries without pictures are absent from the mapping).
    """
    entries = [_to_enhanced_entry(entry, anchor) for entry in logbook]
    with tempfile.TemporaryDirectory(prefix="osprey-seed-pictures-") as scratch:
        pictures: dict[str, tuple[Path, ...]] = {}
        for index, (entry, row) in enumerate(zip(logbook, entries, strict=True)):
            if entry.attachments:
                drawn = Path(scratch) / str(index)
                pictures[entry.entry_id] = tuple(
                    _picture_file(item, row["timestamp"], drawn) for item in entry.attachments
                )
        yield entries, pictures


def _picture_file(item: Path | PlotSpec, timestamp: datetime, directory: Path) -> Path:
    """A shipped picture as is; a plot spec drawn at ``timestamp`` into ``directory``."""
    if isinstance(item, Path):
        return item
    from osprey.simulation.plots import render_plot_spec

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / item.filename
    path.write_bytes(render_plot_spec(item, timestamp))
    return path


async def _seed_logbook(
    ariel_config: dict,
    entries: list[EnhancedLogbookEntry],
    pictures: Mapping[str, Sequence[Path]],
    *,
    store_deadline_s: float | None = None,
) -> tuple[int, bool, int]:
    """Migrate, purge, migrate again, then seed the ARIEL logbook.

    Migrate first so the schema exists before the purge truncates it; purge so
    the seeded narrative is the only narrative (no stale incident bleed-through).
    The purge also removes what the agent or a person wrote on the simulated
    deployment. A logbook that holds entries from a facility logbook
    (:func:`~osprey.services.ariel_search.cli_operations.ingested_entry_count`)
    is not a simulated one: it is neither purged nor seeded.
    The purge drops the text and image embedding tables, and a running ingest
    watcher only re-migrates while it has busy migrations to retry, so a second
    migrate recreates them here: picture and vector search work on the reseeded
    logbook without a manual ``osprey ariel migrate``.

    Returns:
        ``(seeded, purged, ingested)``: entries seeded, whether the logbook was
        purged, and the facility entries that kept it from being reset.
    """
    from osprey.services.ariel_search.cli_operations import (
        execute_purge,
        ingested_entry_count,
        run_migrate,
        seed_logbook_entries,
    )

    await run_migrate(ariel_config, store_deadline_s=store_deadline_s)
    ingested = await ingested_entry_count(ariel_config, store_deadline_s=store_deadline_s)
    if ingested:
        return 0, False, ingested
    await execute_purge(ariel_config, embeddings_only=False, store_deadline_s=store_deadline_s)
    await run_migrate(ariel_config, store_deadline_s=store_deadline_s)
    seeded = await seed_logbook_entries(
        ariel_config, entries, pictures=pictures, store_deadline_s=store_deadline_s
    )
    await _export_qmd_mirror(ariel_config, store_deadline_s=store_deadline_s)
    return seeded, True, 0
