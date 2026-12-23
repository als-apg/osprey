"""The OPTIMIZER panel as the screenshot recipes capture it.

The recipes serve the real optimizer-web sidecar
(``osprey.interfaces.optimizer_web.app:app``), unchanged. The sidecar reads
``OPTIMIZER_URL`` when it starts and relays every read of the panel to that
service. Here the service is a stand-in: a small app on a loopback port, in a
daemon thread, started once and on first use. It answers the reads the panel
makes, one scenario per state of the panel, each under its own path prefix
(``/s/<scenario>``). Each zero-argument factory below names one scenario: it
points ``OPTIMIZER_URL`` at that prefix and returns the sidecar. When the app
stops, ``OPTIMIZER_URL`` goes back to what it was before the factory ran.

What the stand-in answers has the shape the service sends:

* The environments are the two files of the ``demo`` preset, read with the
  service's own loader and projected with its own models
  (:class:`~osprey_optimizer.environments.connector_env.ConnectorEnvironment`,
  :meth:`EnvironmentDetails.from_environment`).
* A draft is resolved as the service resolves one: the preset fills what the
  draft leaves unset, the objective's direction is written in, and
  :func:`~osprey_optimizer.services.draft_resolution.resolve_draft_config`
  sets each search window from the setpoint now.
* A write request has the channels, ranges and steps of
  :func:`~osprey_optimizer.services.write_authorization.write_plan`.
* Jobs, configs, stored runs, readings and the rest are the service's pydantic
  models (``JobResponse``, ``OptimizationConfig``, ``ResultInfo``,
  ``HistoricalRunDetails``, ``PVReading`` ...), dumped as FastAPI dumps a
  response model. ``tests/docs/screenshots/test_optimizer_panel.py`` holds
  every answer to those models.

The machine is the Virtual Accelerator of the example facility. Corrector
currents are in A and stay inside the safe range of the environment files. The
orbit RMS (mm) of an evaluation comes from a smooth model of the orbit with a
small, seeded measurement noise, and the points of a run come from a seeded
search: first the setpoints as found, then random first tries, then guided
steps that close in on the best point.

Times: every time the stand-in sends (when a job was made, when a stored run
started, until when a write authorization is valid) is relative to the moment
the factory built the app. The two themes of a recipe are taken seconds apart
from one app, so they read the same; the relative words ("kept for 8 more
minutes", *Today*, *Yesterday*) read the same on any day; and the id of a
stored run, which holds its start time, does not change between two reads.
The facility clock is UTC, the ``system.timezone`` of the ``demo`` preset. The
service writes the start of a stored run on that clock too: its container gets
``TZ`` from ``system.timezone``.

What a deployment puts in front of the sidecar, a thin wrapper does here:

* In a deployment the web terminal reaches the sidecar with a credential that
  names the login. The wrapper presents this process's operator secret on each
  request, and ``OSPREY_TERMINAL_USER`` names the account :data:`OWNER`, as in
  a per-user container. So ``GET /relay/session`` names an owner.
* The web terminal's panel proxy stamps the facility time zone on the panel's
  page (``data-facility-timezone``). The wrapper stamps the same attribute.
* :data:`FRAME_PATH` is a page that holds the panel in a frame that fills the
  viewport, as the web terminal holds it. Only a framed panel shows "Review
  write request". The page passes ``?theme=`` to the frame and sets
  ``data-frame-shows`` on its own ``<body>`` once the selector that ``?shows=``
  names is in the frame, so a recipe can wait for it.

Two more things the panel reads come from the sidecar itself. The wrapper sets
them up for the life of the app and puts them back when it stops:

* The setpoint history of the knobs (``GET /knob-history``): the deployment's
  archive. The rendered config is replaced by the ``archiver`` block of the
  ``demo`` preset (the deployment's own store, which holds the history of the
  ``va`` target), and :func:`knob_history.read_means` by a seeded generator of
  ten-minute means, because no archive runs here.
* The removed runs (``hidden_runs``): a fresh, empty state directory.
"""

from __future__ import annotations

import logging
import math
import os
import random
import re
import socket
import tempfile
import time
import zlib
from collections.abc import Awaitable, Callable, Iterator, Mapping, MutableMapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

    from osprey_optimizer.environments.connector_env import ConnectorEnvironment
    from osprey_optimizer.environments.spec import EnvironmentFile
    from osprey_optimizer.models.config import OptimizationConfig
    from osprey_optimizer.models.protocols import PVReading

    Scope = MutableMapping[str, Any]
    Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
    Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

REPO_ROOT = Path(__file__).parent.parent.parent
#: The environment files the ``demo`` preset ships.
ENVIRONMENTS_DIR = REPO_ROOT / "src/osprey/templates/apps/demo/optimizer/environments"

HORIZONTAL = "va_horizontal_orbit"
VERTICAL = "va_vertical_orbit"
TARGET = "va"
#: The account the session names: the login that owns each run.
OWNER = "operator"
#: The facility time zone: the ``system.timezone`` of the ``demo`` preset.
FACILITY_ZONE = "UTC"

#: Where the sidecar serves the panel.
PANEL_PATH = "/optimizer/"
#: Where the wrapper serves the page that holds the panel in a frame.
FRAME_PATH = "/framed"

HCM_01 = "SR:MAG:HCM:01:CURRENT:SP"
VCM_01 = "SR:MAG:VCM:01:CURRENT:SP"
VCM_02 = "SR:MAG:VCM:02:CURRENT:SP"
VCM_03 = "SR:MAG:VCM:03:CURRENT:SP"

#: The setpoint of each corrector now, A (the safe range is -12 to 12 A).
#: Vertical corrector 01 sits on a quarter of an ampere: the edges of its
#: window are then exact binary fractions, and the set-up form, which shows a
#: stored edge as it is stored, shows them without rounding noise.
#: Horizontal corrector 01 is at 0 A, as on a new ``demo`` project.
SETPOINTS: Mapping[str, float] = {HCM_01: 0.0, VCM_01: -0.75, VCM_02: 0.53, VCM_03: -1.74}


# ---------------------------------------------------------------------------
# The machine: the correctors and the orbit they steer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Orbit:
    """The orbit RMS as the correctors set it: a floor, and a bowl around the best setting."""

    floor: float
    """The RMS (mm) that no setting of these correctors removes."""
    best: Mapping[str, float]
    """The setting of each corrector (A) at the bottom of the bowl."""
    gain: Mapping[str, float]
    """How much each corrector moves the orbit, mm per A."""
    noise: float
    """The standard deviation of one RMS reading, mm."""

    def rms(self, setting: Mapping[str, float]) -> float:
        """The RMS (mm) at ``setting``; a corrector it does not name stays where it is now."""
        point = {**SETPOINTS, **setting}
        steer = sum((self.gain[k] * (point[k] - self.best[k])) ** 2 for k in self.gain)
        return math.sqrt(self.floor**2 + steer)


#: The orbit of each objective of the two environments. The horizontal one has
#: the size, the best setting and the noise that a run on the Virtual
#: Accelerator of a new ``demo`` project shows.
ORBITS: Mapping[str, Orbit] = {
    "orbit_rms_x": Orbit(0.0122, {HCM_01: 0.78}, {HCM_01: 0.0081}, 0.0001),
    "orbit_rms_y": Orbit(
        0.061,
        {VCM_01: -0.21, VCM_02: 0.12, VCM_03: -1.38},
        {VCM_01: 0.11, VCM_02: 0.08, VCM_03: 0.14},
        0.0012,
    ),
}


def reading_now(objective: str) -> float:
    """What ``objective`` reads with every corrector at its setpoint now, mm."""
    return round(ORBITS[objective].rms(SETPOINTS), 7)


class Machine:
    """The control target as the service's connector reads it: each setpoint as it is now.

    A readback reads its setpoint: the supplies regulate well inside the
    tolerance of the environment files.
    """

    def __init__(self, setpoints: Mapping[str, float] = SETPOINTS) -> None:
        self._setpoints = dict(setpoints)

    def _reading(self, channel: str) -> PVReading:
        from osprey_optimizer.models.protocols import PVReading

        setpoint = channel.replace(":RB", ":SP")
        value = self._setpoints.get(setpoint)
        if value is None:
            return PVReading(value=None, connected=False)
        return PVReading(value=value, connected=True, units="A", precision=2)

    def read_one(self, channel: str) -> PVReading:
        return self._reading(channel)

    def read_many(self, channel_names: list[str]) -> dict[str, PVReading]:
        return {channel: self._reading(channel) for channel in channel_names}

    def set_values(self, channel_inputs: Mapping[str, float]) -> dict[str, float]:  # noqa: ARG002 - the protocol's signature
        raise RuntimeError("the screenshots never write to the machine")

    def check_connection(self, pv_name: str | None = None) -> bool:  # noqa: ARG002 - the protocol's signature
        return True


# ---------------------------------------------------------------------------
# The environments, through the service's own loader and models
# ---------------------------------------------------------------------------


@cache
def environment_file(name: str) -> EnvironmentFile:
    """One environment file of the ``demo`` preset, read by the service's loader."""
    from osprey_optimizer.environments.spec import load_environment_file

    return load_environment_file(ENVIRONMENTS_DIR / f"{name}.yml")


def environment_names() -> list[str]:
    """The environments, sorted by name as the service lists them."""
    return sorted(environment_file(p.stem).name for p in ENVIRONMENTS_DIR.glob("*.yml"))


def environment(name: str, setpoints: Mapping[str, float] = SETPOINTS) -> ConnectorEnvironment:
    """The service's environment over one file, on the Virtual Accelerator."""
    from osprey_optimizer.environments.connector_env import ConnectorEnvironment

    machine = Machine(setpoints)
    return ConnectorEnvironment(
        {"spec": environment_file(name), "control_target": TARGET},
        interface_factory=lambda _target, _mode: machine,
        # The example facility's limits give these correctors the same range as
        # the files, and no step limit.
        limits_lookup=lambda _target: None,
    )


def environment_info(name: str) -> dict[str, Any]:
    """``GET /environments``: one entry, as the service's registry lists a file."""
    from osprey_optimizer.models.api import EnvironmentInfo

    spec = environment_file(name)
    return EnvironmentInfo(
        name=name,
        display_name=spec.display_name or name.replace("_", " ").title(),
        description=spec.description or None,
        valid=True,
        source="file",
    ).model_dump(mode="json")


def environment_details(name: str) -> dict[str, Any]:
    """``GET /environments/{name}``."""
    from osprey_optimizer.models.api import EnvironmentDetails

    return EnvironmentDetails.from_environment(name, environment(name)).model_dump(mode="json")


def environment_presets(name: str) -> dict[str, Any]:
    """``GET /environments/{name}/presets``."""
    return {key: p.model_dump(mode="json") for key, p in environment_file(name).presets.items()}


def variable_readings(name: str, names: list[str]) -> dict[str, Any]:
    """``GET /environments/{name}/variables``: the readback of each knob now."""
    readings = environment(name).get_variables(names)
    return {key: reading.model_dump(mode="json") for key, reading in readings.items()}


def observable_readings(name: str, names: list[str]) -> dict[str, Any]:
    """``GET /environments/{name}/observables``: each orbit RMS now, as the connector reduces it."""
    from osprey_optimizer.models.protocols import PVReading

    units = {key: o.units or None for key, o in environment(name).observables.items()}
    return {
        key: PVReading(
            value=reading_now(key), connected=True, units=units[key], count=1
        ).model_dump(mode="json")
        for key in names
    }


def initial_bounds(name: str, preset: str | None) -> dict[str, Any]:
    """``GET /environments/{name}/initial-bounds``: each window from the setpoint now."""
    from osprey_optimizer.models.api import InitialBoundsResponse
    from osprey_optimizer.services.bounds_resolver import effective_step_size, resolve_bounds

    env = environment(name)
    chosen = environment_file(name).presets.get(preset) if preset else None
    variables = env.variables
    if chosen is not None and chosen.variables is not None:
        variables = {key: variables[key] for key in chosen.variables}
    overrides = chosen.variable_overrides if chosen is not None else {}
    readings = env.get_setpoints(list(variables))
    bounds = {
        key: resolve_bounds(
            overrides.get(key),
            current_value=readings[key].value,
            safety_min=meta.min_value,
            safety_max=meta.max_value,
            step_size=effective_step_size(overrides.get(key), meta.step_size),
        )
        for key, meta in variables.items()
    }
    return InitialBoundsResponse(bounds=bounds, current_values=readings).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Drafts and runs
# ---------------------------------------------------------------------------


def draft_config(
    name: str, preset: str, setpoints: Mapping[str, float] = SETPOINTS
) -> OptimizationConfig:
    """A draft for ``preset`` on ``va``, stored as the service stores one.

    The preset fills the fields the draft leaves unset, the objective's own
    direction is written in, and each search window is resolved from the
    setpoint now.
    """
    from osprey_optimizer.models.config import OptimizationConfig
    from osprey_optimizer.services.draft_resolution import resolve_draft_config

    spec = environment_file(name)
    config = OptimizationConfig(
        environment_name=name,
        preset=preset,
        control_target=TARGET,
        objective_name=spec.default_objective,
    )
    chosen = spec.presets[preset]
    for key in ("variables", "algorithm", "n_iterations", "objective_name"):
        value = getattr(chosen, key)
        if value is not None and key not in config.model_fields_set:
            setattr(config, key, value)
    config.variable_overrides = dict(chosen.variable_overrides)
    env = environment(name, setpoints)
    config.objective_direction = env.observables[config.objective_name].direction
    # The resolver logs each window it snaps to the step grid: every window here.
    resolver_log = logging.getLogger("osprey_optimizer.services.draft_resolution")
    level = resolver_log.level
    resolver_log.setLevel(logging.WARNING)
    try:
        resolve_draft_config(config, env)
    finally:
        resolver_log.setLevel(level)
    return config


def config_revision(config: OptimizationConfig) -> str:
    """The ``X-Config-Revision`` of a stored draft: the SHA-256 of its JSON.

    The service's ``optimization_lifecycle.draft_revision``, restated: that
    module needs the service's search stack, which the docs environment does
    not install.
    """
    import hashlib

    return hashlib.sha256(config.model_dump_json().encode()).hexdigest()


#: The search methods that model the objective: they make one first try more
#: than the run has knobs, and at least two.
_MODEL_METHODS = frozenset({"upper_confidence_bound", "expected_improvement", "baxus"})


def first_tries(config: OptimizationConfig) -> int:
    """The first tries a run of ``config`` makes, as the service counts them."""
    if config.n_initial_samples is not None:
        return max(1, config.n_initial_samples)
    if config.algorithm.value in _MODEL_METHODS:
        return max(2, len(config.variables or ()) + 1)
    return 1


def planned(config: OptimizationConfig) -> int:
    """The evaluations a run of ``config`` makes: its first tries and its iterations."""
    return first_tries(config) + config.n_iterations


def evaluations(
    config: OptimizationConfig, setpoints: Mapping[str, float], seed: int
) -> list[dict[str, float]]:
    """Every evaluation of a run of ``config`` from ``setpoints``, as the runner records them.

    The first is the setpoints as found, the next ones are random first tries
    in the windows, and the rest are guided steps around the best point so
    far, nearer it at each step, with now and then a try farther out. Each knob
    value is on its step grid.
    """
    from osprey_optimizer.services.bounds_resolver import snap_value_to_grid

    knobs = list(config.variables or ())
    windows = {k: config.variable_overrides[k] for k in knobs}
    objective = config.objective_name
    orbit = ORBITS[objective]
    rng = random.Random(seed)
    tries = first_tries(config)
    rows: list[dict[str, float]] = []
    best: dict[str, float] | None = None
    for i in range(planned(config)):
        if i == 0:
            point = {k: setpoints[k] for k in knobs}
        elif i < tries or rng.random() < 0.15:
            point = {k: rng.uniform(windows[k].min, windows[k].max) for k in knobs}
        else:
            assert best is not None
            spread = 0.45 * 0.8 ** (i - tries) + 0.03
            point = {
                k: best[k] + rng.gauss(0.0, spread * (windows[k].max - windows[k].min) / 2)
                for k in knobs
            }
        point = {
            k: round(
                snap_value_to_grid(
                    v, vmin=windows[k].min, vmax=windows[k].max, step=windows[k].step_size
                ),
                6,
            )
            for k, v in point.items()
        }
        value = orbit.rms({**setpoints, **point}) + rng.gauss(0.0, orbit.noise)
        row = {**point, objective: round(value, 7)}
        rows.append(row)
        if best is None or row[objective] < best[objective]:
            best = row
    return rows


def best_row(rows: list[dict[str, float]], objective: str) -> dict[str, float] | None:
    """The evaluation with the lowest ``objective`` (both objectives are minimised)."""
    return min(rows, key=lambda row: row[objective]) if rows else None


@dataclass(frozen=True)
class Run:
    """One run: its draft, where it started and every evaluation it makes or made."""

    job_id: str
    environment: str
    preset: str
    seed: int
    setpoints: Mapping[str, float] = field(default_factory=lambda: dict(SETPOINTS))

    @property
    def config(self) -> OptimizationConfig:
        return _config_of(self.environment, self.preset, tuple(sorted(self.setpoints.items())))

    @property
    def records(self) -> list[dict[str, float]]:
        return _records_of(
            self.environment, self.preset, tuple(sorted(self.setpoints.items())), self.seed
        )

    @property
    def initial_point(self) -> dict[str, float]:
        """The setpoints of its knobs as found, and the objective there."""
        config = self.config
        knobs = {k: self.setpoints[k] for k in config.variables or ()}
        objective = config.objective_name
        return {**knobs, objective: round(ORBITS[objective].rms(self.setpoints), 7)}

    @property
    def windows(self) -> dict[str, tuple[float, float]]:
        overrides = self.config.variable_overrides or {}
        return {k: (o.min, o.max) for k, o in overrides.items()}

    def plan(self) -> dict[str, Any]:
        """The channels, ranges and steps its write authorization asks for."""
        from osprey_optimizer.services.write_authorization import write_plan

        config = self.config
        made = write_plan(
            environment(self.environment, self.setpoints),
            self.windows,
            target=TARGET,
            evaluations=planned(config),
            on_complete=config.on_complete,
        )
        return {
            "target": made.target,
            "channels": {channel: list(bounds) for channel, bounds in made.channels.items()},
            "steps": made.steps,
            "completion": made.completion,
        }


@cache
def _config_of(
    name: str, preset: str, setpoints: tuple[tuple[str, float], ...]
) -> OptimizationConfig:
    return draft_config(name, preset, dict(setpoints))


@cache
def _records_of(
    name: str, preset: str, setpoints: tuple[tuple[str, float], ...], seed: int
) -> list[dict[str, float]]:
    return evaluations(_config_of(name, preset, setpoints), dict(setpoints), seed)


# ---------------------------------------------------------------------------
# Jobs and stored runs at one moment
# ---------------------------------------------------------------------------

#: The id of the write request a waiting run holds: 32 lowercase hex digits,
#: the form the web terminal's review takes.
REQUEST_ID = "5f2a9c4e7b1d48e3a6c0f9b2d7e14a85"
#: The id of the authorization an approval grants.
GRANT_ID = "c81e0b7d29f44a6e93d5a1f07b6c2e48"
#: Where the owner approved the request: the control-target chip of a web terminal.
APPROVED_FROM = "chip"
#: How long the service keeps an ended job, seconds: its
#: ``redis_state_store.TERMINAL_STATE_TTL_SECONDS``, restated (that module needs
#: the service's data stack, which the docs environment does not install).
ENDED_JOB_KEPT_S = 3600


@dataclass(frozen=True)
class Job:
    """A job of the service at the scenario's moment."""

    run: Run
    status: str
    """``created``, ``running`` or ``completed``."""
    created_ago: float
    """Seconds since the draft was made."""
    done: int = 0
    """Evaluations recorded."""
    authorization: str | None = None
    """``awaiting``, ``granted`` or ``released``; ``None`` before the run asks."""
    ended_ago: float | None = None
    """Seconds since the run ended."""

    def records(self) -> list[dict[str, float]]:
        return self.run.records[: self.done]

    def write_authorization(self, epoch: float) -> dict[str, Any] | None:
        """The ``write_authorization`` of the job, as the run publishes it."""
        if self.authorization is None:
            return None
        record: dict[str, Any] = {
            "state": "requesting",
            **self.run.plan(),
            "id": None,
            "approver": None,
            "reason": None,
            "detail": None,
        }
        record.update(state="awaiting", id=REQUEST_ID, owner=OWNER)
        if self.authorization == "awaiting":
            return record
        from osprey_optimizer.services.write_authorization import EXPIRES_S

        started = epoch - self.created_ago + 60
        record.update(
            state="granted",
            id=GRANT_ID,
            owner=OWNER,
            approver=APPROVED_FROM,
            expires_at_ns=int((started + EXPIRES_S) * 1e9),
        )
        if self.authorization == "released":
            record.update(state="released")
        return record


@dataclass(frozen=True)
class Stored:
    """A run the service stored: it started ``started_ago`` seconds before the moment."""

    run: Run
    started_ago: float
    """Seconds before the moment the run started; ignored when ``day_before`` is set."""
    day_before: str | None = None
    """``HH:MM:SS`` on the day before the moment, for a run of *Yesterday*."""
    duration: float = 9 * 60
    """Seconds the run took."""

    def started(self, epoch: float) -> datetime:
        """When the run started, on the clock of the service host (UTC)."""
        moment = datetime.fromtimestamp(epoch, tz=UTC)
        if self.day_before is None:
            return moment - timedelta(seconds=self.started_ago)
        clock = datetime.strptime(self.day_before, "%H:%M:%S").time()
        return datetime.combine(moment.date() - timedelta(days=1), clock, tzinfo=UTC)

    def timestamp(self, epoch: float) -> str:
        """The name of its results directory: its start, as the service writes it."""
        return self.started(epoch).strftime("%Y-%m-%d_%H-%M-%S")

    def run_id(self, epoch: float) -> str:
        return f"{self.run.environment}/{self.timestamp(epoch)}"

    def ended_ago(self, epoch: float) -> float:
        return epoch - self.started(epoch).timestamp() - self.duration


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, tz=UTC).isoformat()


@dataclass(frozen=True)
class Scenario:
    """What the service holds for one state of the panel."""

    current: Job | None = None
    stored: tuple[Stored, ...] = ()

    # -- jobs --------------------------------------------------------------

    def _stored_job(self, job_id: str, epoch: float) -> Job | None:
        """The ended job of a stored run, while the service still keeps it."""
        for stored in self.stored:
            if stored.run.job_id != job_id:
                continue
            ended = stored.ended_ago(epoch)
            if ended > ENDED_JOB_KEPT_S:
                return None
            return Job(
                run=stored.run,
                status="completed",
                created_ago=epoch - stored.started(epoch).timestamp() + 120,
                done=len(stored.run.records),
                authorization="released",
                ended_ago=ended,
            )
        return None

    def job(self, job_id: str, epoch: float) -> Job | None:
        if self.current is not None and self.current.run.job_id == job_id:
            return self.current
        return self._stored_job(job_id, epoch)

    def job_response(self, job: Job, epoch: float, *, full: bool) -> dict[str, Any]:
        """``GET /jobs/{id}``, with ``detail=full`` or without it."""
        from osprey_optimizer.models.api import JobResponse

        run = job.run
        response = JobResponse(
            job_id=run.job_id,
            status=job.status,
            created_at=_iso(epoch - job.created_ago),
            logs="",
            error_message=None,
            write_authorization=job.write_authorization(epoch),
            start_notice=None,
        )
        if full:
            config = run.config
            records = job.records()
            response.data_version = len(records)
            response.environment_name = run.environment
            response.objective_name = config.objective_name
            response.objective_direction = config.objective_direction
            response.variable_names = list(config.variables or ())
            if job.status != "created":
                response.variable_bounds = {k: list(w) for k, w in run.windows.items()}
                response.total_evaluations = planned(config)
                response.data = records or None
                response.snapshots = {"initial": run.initial_point}
            if job.status == "completed":
                for stored in self.stored:
                    if stored.run.job_id == run.job_id:
                        response.results_path = stored.run_id(epoch)
        return response.model_dump(mode="json")

    def jobs(self, epoch: float) -> list[dict[str, Any]]:
        """``GET /jobs``: the jobs that have not ended."""
        job = self.current
        if job is None or job.status == "completed":
            return []
        return [self.job_response(job, epoch, full=False)]

    def current_job(self) -> dict[str, Any]:
        """``GET /jobs/current``."""
        from osprey_optimizer.models.api import CurrentJobResponse

        job_id = self.current.run.job_id if self.current is not None else None
        return CurrentJobResponse(job_id=job_id).model_dump(mode="json")

    def job_config(self, job_id: str, epoch: float) -> tuple[dict[str, Any], str] | None:
        """``GET /jobs/{id}/config``, with its revision."""
        job = self.job(job_id, epoch)
        if job is None:
            return None
        config = job.run.config
        return config.model_dump(mode="json"), config_revision(config)

    # -- stored runs -------------------------------------------------------

    def results(self, epoch: float) -> list[dict[str, Any]]:
        """``GET /results``: one entry per stored run, newest first."""
        from osprey_optimizer.models.api import ResultInfo

        runs = sorted(self.stored, key=lambda s: s.started(epoch), reverse=True)
        return [
            ResultInfo(
                run_id=s.run_id(epoch),
                environment=s.run.environment,
                timestamp=s.timestamp(epoch),
                objective_name=s.run.config.objective_name,
                has_model=True,
                job_id=s.run.job_id,
            ).model_dump(mode="json")
            for s in runs
        ]

    def result(self, run_id: str, epoch: float) -> dict[str, Any] | None:
        """``GET /results/{env}/{timestamp}``: the stored config, points and evaluations."""
        from osprey_optimizer.models.api import HistoricalRunDetails

        for stored in self.stored:
            if stored.run_id(epoch) != run_id:
                continue
            run = stored.run
            config = run.config.model_dump(mode="json")
            config["snapshots"] = {"initial": run.initial_point}
            return HistoricalRunDetails(
                timestamp=run_id,
                config=config,
                best_point=best_row(run.records, run.config.objective_name),
                initial_point=run.initial_point,
                data_records=run.records,
            ).model_dump(mode="json")
        return None

    def models(self, epoch: float) -> list[dict[str, Any]]:
        """``GET /models``: the surrogate each stored run saved."""
        from osprey_optimizer.models.api import ModelFileInfo

        return [
            ModelFileInfo(
                label=s.run_id(epoch),
                path=f"/app/results/{s.run_id(epoch)}/model.joblib",
                variables=list(s.run.config.variables or ()),
                objective_name=s.run.config.objective_name,
            ).model_dump(mode="json")
            for s in self.stored
        ]


# ---------------------------------------------------------------------------
# The scenarios
# ---------------------------------------------------------------------------

#: The run of the tutorial: corrector 01 within 1 A of where it is, with the preset ``gentle``.
TUTORIAL_RUN = Run(
    job_id="3c7e9a52-8d41-4f0b-9b6e-2a5d7c1e4f08", environment=HORIZONTAL, preset="gentle", seed=17
)
#: The run of the tab guide: vertical correctors 01 to 03, with the preset ``three_correctors``.
VERTICAL_RUN = Run(
    job_id="a91f4d27-6b3c-4e85-8f12-7d0e5b9c3a64",
    environment=VERTICAL,
    preset="three_correctors",
    seed=44,
)

#: Earlier runs the service stored: two of today, two of yesterday.
HISTORY: tuple[Stored, ...] = (
    Stored(
        Run(
            job_id="e3b4c0d1-7a2f-4c96-b815-0f6d9e2a4b73",
            environment=VERTICAL,
            preset="gentle",
            seed=5,
            setpoints={**SETPOINTS, VCM_01: -0.38},
        ),
        started_ago=52 * 60,
        duration=11 * 60,
    ),
    Stored(
        Run(
            job_id="1d9f6a3e-58c2-4b07-a4e1-c27b83f05d96",
            environment=HORIZONTAL,
            preset="gentle",
            seed=3,
            setpoints={**SETPOINTS, HCM_01: 0.42},
        ),
        started_ago=2 * 3600 + 5 * 60,
    ),
    Stored(
        Run(
            job_id="7c25e8b9-0f41-4d3a-9e6b-58a1d4c7f230",
            environment=VERTICAL,
            preset="three_correctors",
            seed=11,
            setpoints={**SETPOINTS, VCM_01: -0.62, VCM_02: 0.91, VCM_03: -1.15},
        ),
        started_ago=0,
        day_before="16:40:12",
        duration=24 * 60,
    ),
    Stored(
        Run(
            job_id="b0e67d14-2c9a-4f85-8b3d-6e1fa0592c47",
            environment=HORIZONTAL,
            preset="gentle",
            seed=7,
            setpoints={**SETPOINTS, HCM_01: -0.31},
        ),
        started_ago=0,
        day_before="10:15:47",
    ),
)

#: A draft is made about a minute and a half before the moment: the service
#: keeps it 8 more minutes.
DRAFT_AGE_S = 90


def _draft(run: Run) -> Scenario:
    return Scenario(current=Job(run, "created", created_ago=DRAFT_AGE_S), stored=HISTORY)


def _waiting(run: Run) -> Scenario:
    return Scenario(
        current=Job(run, "running", created_ago=4 * 60, authorization="awaiting"), stored=HISTORY
    )


def _running(run: Run, done: int) -> Scenario:
    return Scenario(
        current=Job(run, "running", created_ago=12 * 60, done=done, authorization="granted"),
        stored=HISTORY,
    )


def _completed(run: Run) -> Scenario:
    count = len(run.records)
    ended = 60
    started = 9 * 60 + ended
    job = Job(
        run,
        "completed",
        created_ago=started + 120,
        done=count,
        authorization="released",
        ended_ago=ended,
    )
    return Scenario(
        current=job,
        stored=(*HISTORY, Stored(run, started_ago=started, duration=started - ended)),
    )


#: How to build every scenario the factories serve, by the name in its path. Built
#: on first use: the docs build imports this module through the recipes, in an
#: environment without the optimizer package that a finished run needs.
SCENARIOS: Mapping[str, Callable[[], Scenario]] = {
    "nothing-yet": Scenario,
    "tutorial-draft": lambda: _draft(TUTORIAL_RUN),
    "tutorial-waiting": lambda: _waiting(TUTORIAL_RUN),
    "tutorial-running": lambda: _running(TUTORIAL_RUN, done=8),
    "tutorial-completed": lambda: _completed(TUTORIAL_RUN),
    "draft": lambda: _draft(VERTICAL_RUN),
    "waiting": lambda: _waiting(VERTICAL_RUN),
    "running": lambda: _running(VERTICAL_RUN, done=21),
    "completed": lambda: _completed(VERTICAL_RUN),
}


@cache
def scenario_of(name: str) -> Scenario:
    """The scenario of that name, built once."""
    return SCENARIOS[name]()


#: When each scenario's app was built: its times are relative to this moment.
_EPOCHS: dict[str, float] = {}


def epoch_of(scenario: str) -> float:
    """The moment the scenario's times are relative to: when its factory last ran."""
    return _EPOCHS.get(scenario) or time.time()


# ---------------------------------------------------------------------------
# The stand-in service
# ---------------------------------------------------------------------------


def stub_app() -> FastAPI:
    """The stand-in optimizer service: every scenario under ``/s/<scenario>``."""
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import JSONResponse

    app = FastAPI(title="optimizer stand-in")

    def scenario(name: str) -> tuple[Scenario, float]:
        if name not in SCENARIOS:
            raise HTTPException(status_code=404, detail=f"no scenario {name!r}")
        return scenario_of(name), epoch_of(name)

    def known_environment(name: str) -> None:
        if name not in environment_names():
            raise HTTPException(status_code=404, detail=f"Environment '{name}' not found")

    @app.get("/s/{name}/health")
    def health(name: str) -> dict[str, str]:
        scenario(name)
        return {"status": "ok"}

    @app.get("/s/{name}/environments")
    def environments(name: str) -> list[dict[str, Any]]:
        scenario(name)
        return [environment_info(env) for env in environment_names()]

    @app.get("/s/{name}/environments/{env}")
    def details(name: str, env: str) -> dict[str, Any]:
        scenario(name)
        known_environment(env)
        return environment_details(env)

    @app.get("/s/{name}/environments/{env}/status")
    def status(name: str, env: str, target: str) -> dict[str, Any]:
        from osprey_optimizer.models.api import EnvironmentStatusResponse

        scenario(name)
        known_environment(env)
        connected = True if target == TARGET else None
        return EnvironmentStatusResponse(name=env, connected=connected).model_dump(mode="json")

    @app.get("/s/{name}/environments/{env}/presets")
    def presets(name: str, env: str) -> dict[str, Any]:
        scenario(name)
        known_environment(env)
        return environment_presets(env)

    @app.get("/s/{name}/environments/{env}/variables")
    def variables(name: str, env: str, names: list[str] = Query()) -> dict[str, Any]:
        scenario(name)
        known_environment(env)
        return variable_readings(env, names)

    @app.get("/s/{name}/environments/{env}/observables")
    def observables(name: str, env: str, names: list[str] = Query()) -> dict[str, Any]:
        scenario(name)
        known_environment(env)
        return observable_readings(env, names)

    @app.get("/s/{name}/environments/{env}/initial-bounds")
    def bounds(name: str, env: str, preset: str | None = None) -> dict[str, Any]:
        scenario(name)
        known_environment(env)
        return initial_bounds(env, preset)

    @app.get("/s/{name}/jobs")
    def jobs(name: str) -> list[dict[str, Any]]:
        held, epoch = scenario(name)
        return held.jobs(epoch)

    @app.get("/s/{name}/jobs/current")
    def current(name: str) -> dict[str, Any]:
        held, _ = scenario(name)
        return held.current_job()

    @app.get("/s/{name}/jobs/{job_id}")
    def job(name: str, job_id: str, detail: str | None = None) -> dict[str, Any]:
        held, epoch = scenario(name)
        found = held.job(job_id, epoch)
        if found is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        return held.job_response(found, epoch, full=detail is not None)

    @app.get("/s/{name}/jobs/{job_id}/config")
    def job_config(name: str, job_id: str) -> JSONResponse:
        held, epoch = scenario(name)
        found = held.job_config(job_id, epoch)
        if found is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        body, revision = found
        return JSONResponse(body, headers={"X-Config-Revision": revision})

    @app.get("/s/{name}/models")
    def models(name: str) -> list[dict[str, Any]]:
        held, epoch = scenario(name)
        return held.models(epoch)

    @app.get("/s/{name}/results")
    def results(name: str) -> list[dict[str, Any]]:
        held, epoch = scenario(name)
        return held.results(epoch)

    @app.get("/s/{name}/results/{env}/{timestamp}")
    def result(name: str, env: str, timestamp: str) -> dict[str, Any]:
        held, epoch = scenario(name)
        found = held.result(f"{env}/{timestamp}", epoch)
        if found is None:
            raise HTTPException(status_code=404, detail=f"Run {env}/{timestamp} not found")
        return found

    return app


_SERVING = ExitStack()
_STUB_URL: list[str] = []
_CLOSED: list[socket.socket] = []


def stub_url() -> str:
    """The stand-in's base URL, started on first use and kept for the life of the process."""
    if not _STUB_URL:
        from osprey.interfaces._serving import run_app_server

        _STUB_URL.append(_SERVING.enter_context(run_app_server(stub_app())))
    return _STUB_URL[0]


def closed_url() -> str:
    """A loopback address nothing answers: a port held bound, never listening."""
    if not _CLOSED:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        _CLOSED.append(sock)
    return f"http://127.0.0.1:{_CLOSED[0].getsockname()[1]}"


# ---------------------------------------------------------------------------
# The setpoint history of the knobs
# ---------------------------------------------------------------------------

#: The ``archiver`` block of the ``demo`` preset: the deployment's own store,
#: which holds the history of the ``va`` target.
DEMO_ARCHIVE_CONFIG: Mapping[str, Any] = {
    "archiver": {"type": "mongodb_archiver"},
    "services": {"virtual_accelerator": {"port": 5064}},
}


@dataclass(frozen=True)
class Spell:
    """A stretch of a knob's history: how long it lasted and between which values it moved."""

    days: float
    low: float
    """The lowest ten-minute mean of the stretch, A."""
    high: float
    """The highest, A."""


#: Where each corrector sat over the last 30 days, oldest stretch first. Each
#: stayed near its setting of now, on less than a quarter of the safe range, so
#: its knob bar zooms. Each history covers the knob's search window of now.
SPELLS: Mapping[str, tuple[Spell, ...]] = {
    HCM_01: (Spell(30.0, -1.06, 1.04),),
    VCM_01: (Spell(30.0, -2.02, 0.41),),
    VCM_02: (Spell(30.0, -0.66, 1.74),),
    VCM_03: (Spell(30.0, -2.95, -0.52),),
}

#: Ten-minute bins in a day.
_BINS_PER_DAY = 144


def history(channel: str, samples: int) -> list[float]:
    """``samples`` ten-minute means of ``channel``, oldest first; empty for a channel with none.

    Each stretch is a slow walk that returns to its middle, with the daily
    swing of the orbit on it, scaled to the stretch's lowest and highest
    value. Seeded by the channel name, so each read gives the same values.
    """
    spells = SPELLS.get(channel)
    if not spells:
        return []
    rng = random.Random(zlib.crc32(channel.encode()))
    total = sum(s.days for s in spells)
    values: list[float] = []
    for spell in spells:
        count = max(2, round(samples * spell.days / total))
        phase = rng.uniform(0, 2 * math.pi)
        drift = 0.0
        shape = []
        for i in range(count):
            drift = 0.985 * drift + rng.gauss(0.0, 0.1)
            shape.append(drift + 0.5 * math.sin(2 * math.pi * i / _BINS_PER_DAY + phase))
        low, high = min(shape), max(shape)
        scale = (spell.high - spell.low) / (high - low)
        values.extend(round(spell.low + (v - low) * scale, 3) for v in shape)
    return values[-samples:]


async def read_means(channels: list[str], start: datetime, end: datetime) -> dict[str, list[float]]:
    """The stand-in for the archive read of ``knob_history``: seeded ten-minute means."""
    from osprey.interfaces.optimizer_web.knob_history import BIN_MS

    samples = int((end - start).total_seconds() * 1000 // BIN_MS)
    return {channel: history(channel, samples) for channel in channels}


# ---------------------------------------------------------------------------
# The sidecar, as the factories serve it
# ---------------------------------------------------------------------------

_FRAME_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OPTIMIZER</title>
<style>
html, body { margin: 0; height: 100%; overflow: hidden; }
iframe { display: block; width: 100%; height: 100%; border: 0; }
</style>
</head>
<body>
<iframe id="panel" title="OPTIMIZER"></iframe>
<script>
const asked = new URLSearchParams(location.search);
const frame = document.getElementById('panel');
const src = new URL('__PANEL__', location.href);
src.searchParams.set('embedded', 'true');
if (asked.get('theme')) src.searchParams.set('theme', asked.get('theme'));
frame.src = src.href;
const wanted = asked.get('shows');
function look() {
  const doc = frame.contentDocument;
  if (wanted && doc && doc.querySelector(wanted)) document.body.dataset.frameShows = 'true';
  else setTimeout(look, 100);
}
if (wanted) look();
</script>
</body>
</html>
""".replace("__PANEL__", PANEL_PATH)


_HTML_OPEN = re.compile(rb"<html\b", re.IGNORECASE)


def stamp_zone(page: bytes) -> bytes:
    """``page`` with the facility time zone on its ``<html>`` tag, as the panel proxy stamps it."""
    from osprey.interfaces.common_middleware import FACILITY_TIMEZONE_ATTRIBUTE

    stamp = f' {FACILITY_TIMEZONE_ATTRIBUTE}="{FACILITY_ZONE}"'.encode()
    return _HTML_OPEN.sub(lambda m: m.group(0) + stamp, page, count=1)


@contextmanager
def _settings(url: str, url_before: str | None) -> Iterator[None]:
    """What the sidecar reads of this process while it serves one scenario, put back after.

    ``OPTIMIZER_URL`` goes back to ``url_before``, what it was before the factory set it.
    """
    from osprey.interfaces.optimizer_web import knob_history
    from osprey.services.auth_sidecar.revocation import STATE_DIR_ENV
    from osprey_connectors.identity import TERMINAL_USER_ENV

    held_env = {key: os.environ.get(key) for key in (STATE_DIR_ENV, TERMINAL_USER_ENV)}
    held_env["OPTIMIZER_URL"] = url_before
    held_module = (knob_history.read_means, knob_history._config)
    with tempfile.TemporaryDirectory(prefix="osprey-optimizer-shot-") as state:
        os.environ.update({"OPTIMIZER_URL": url, STATE_DIR_ENV: state, TERMINAL_USER_ENV: OWNER})
        knob_history.read_means = read_means
        knob_history._config = lambda: DEMO_ARCHIVE_CONFIG
        knob_history.clear_cache()
        try:
            yield
        finally:
            knob_history.read_means, knob_history._config = held_module
            knob_history.clear_cache()
            for key, value in held_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class ServedSidecar:
    """The sidecar app, behind what a deployment puts in front of it.

    Each request carries this process's operator secret, so the sidecar's own
    gate names the account :data:`OWNER`, and the panel's page carries the
    facility time zone. :data:`FRAME_PATH` is the page that frames the panel.
    The app's lifespan runs inside :func:`_settings`.
    """

    def __init__(self, app: FastAPI, optimizer_url: str, url_before: str | None) -> None:
        self.app = app
        self.optimizer_url = optimizer_url
        self.url_before = url_before
        self.title = app.title

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            with _settings(self.optimizer_url, self.url_before):
                await self.app(scope, receive, send)
            return
        if scope["type"] == "http" and scope["path"] == FRAME_PATH:
            await _send_frame_page(send)
            return
        from osprey.interfaces.common_middleware import OPERATOR_SECRET_HEADER

        secret = self.app.state.web_credentials.operator_secret
        scope = dict(scope)
        scope["headers"] = [
            *(h for h in scope["headers"] if h[0] != OPERATOR_SECRET_HEADER.encode()),
            (OPERATOR_SECRET_HEADER.encode(), secret.encode()),
        ]
        if scope["type"] == "http" and scope["path"] == PANEL_PATH:
            send = _zone_stamping(send)
        await self.app(scope, receive, send)


def _zone_stamping(send: Send) -> Send:
    """``send``, with an HTML body held whole and given the facility time zone."""
    held: dict[str, Any] = {}
    chunks: list[bytes] = []

    async def stamped(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "http.response.start":
            held["start"] = message
            return
        if message["type"] != "http.response.body":
            await send(message)
            return
        chunks.append(message.get("body", b""))
        if message.get("more_body"):
            return
        start = held["start"]
        headers = list(start.get("headers", []))
        body = b"".join(chunks)
        kind = dict(headers).get(b"content-type", b"")
        if kind.startswith(b"text/html"):
            body = stamp_zone(body)
            headers = [h for h in headers if h[0] != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    return stamped


async def _send_frame_page(send: Send) -> None:
    body = _FRAME_PAGE.encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"text/html; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _serve(scenario: str | None) -> ServedSidecar:
    """Point ``OPTIMIZER_URL`` at ``scenario`` (``None``: at no service) and return the sidecar."""
    if scenario is None:
        url = closed_url()
    else:
        url = f"{stub_url()}/s/{scenario}"
        _EPOCHS[scenario] = time.time()
    url_before = os.environ.get("OPTIMIZER_URL")
    os.environ["OPTIMIZER_URL"] = url
    from osprey.interfaces.optimizer_web.app import app

    return ServedSidecar(app, url, url_before)


def nothing_yet() -> ServedSidecar:
    """No draft, no run and no stored run: the tab after the first start."""
    return _serve("nothing-yet")


def tutorial_draft() -> ServedSidecar:
    """The tutorial's draft on Horizontal orbit, in review."""
    return _serve("tutorial-draft")


def tutorial_waiting() -> ServedSidecar:
    """The tutorial's run, started, waiting for its write request to be approved."""
    return _serve("tutorial-waiting")


def tutorial_running() -> ServedSidecar:
    """The tutorial's run at evaluation 9 of 17."""
    return _serve("tutorial-running")


def tutorial_completed() -> ServedSidecar:
    """The tutorial's run, completed, its best point applied."""
    return _serve("tutorial-completed")


def draft() -> ServedSidecar:
    """A draft on Vertical orbit with three correctors, in review."""
    return _serve("draft")


def waiting() -> ServedSidecar:
    """The three-corrector run, waiting for its write request to be approved."""
    return _serve("waiting")


def running() -> ServedSidecar:
    """The three-corrector run at evaluation 22 of 44."""
    return _serve("running")


def completed() -> ServedSidecar:
    """The three-corrector run, completed, its best point applied."""
    return _serve("completed")


def unreachable() -> ServedSidecar:
    """The sidecar with no optimizer service to reach."""
    return _serve(None)


def open_first_window(page: Any) -> None:
    """Open the window fields of the first knob in the set-up form (a sub-view's driver)."""
    page.locator("#opt-su-knob-0-window").click(timeout=15_000)
