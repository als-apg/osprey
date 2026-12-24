"""The deploy-time seed holds what the simulator serves.

The base seed reads every sample from the archive composite of the render's
simulator view, at the active set and anchor the scenario state file records:
a physics monitor's sample carries its engine's readout faults, a stand-in
deployment seeds the same history as a sandbox, and an ``at_offset`` event sits
at the persisted anchor whenever the seed happens to run.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from osprey_connectors.archiver._field_names import field_name
from osprey_connectors.simulation import archive as archive_module
from osprey_connectors.simulation import composite as composite_module
from osprey_connectors.simulation import pulse
from osprey_connectors.simulation.archive import (
    DATE_FIELD,
    SeedKnobs,
    _synthesize_documents,
    build,
    seed_base,
)
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.state import write_active_state
from osprey_connectors.simulation.view import SimulatorView
from osprey_connectors.workspace import resolve_simulation_state_dir
from tests._archive_composites import archives_closed
from tests._archive_job import base_seed_archive
from tests._simulator_view import write_texture_view

if TYPE_CHECKING:
    from tests._builds import BuiltProject


def _state_stamp(stat: os.stat_result) -> list[int]:
    """The state stamp a journal records: the state file's inode, mtime and size."""
    return [stat.st_ino, stat.st_mtime_ns, stat.st_size]


@pytest.fixture(autouse=True)
def _close_archives(
    monkeypatch: pytest.MonkeyPatch, archive_jobs_in_process: object
) -> Iterator[None]:
    """Close every composite a test builds; a scenario apply's archive job runs in process."""
    del archive_jobs_in_process
    with archives_closed(monkeypatch, sys.modules[__name__]):
        yield


T0 = datetime(2026, 3, 14, 9, 26, 53, tzinfo=UTC)

#: Samples per pulse trace, as the trace function gives them.
TRACE_POINTS = len(pulse.trace("TRACE:LENGTH", 0.0, 1.0, True))

#: An anchor on the coarse cadence, so the spike's peak is a grid timestamp.
ANCHOR = datetime(2026, 3, 14, 9, 26, tzinfo=UTC)

BPM_X = "SR:DIAG:BPM:17:POSITION:X"
BPM_Y = "SR:DIAG:BPM:17:POSITION:Y"

PRESSURE = "SR:VAC:IP07:PRESSURE"
SPIKE_OFFSET_S = -1800.0
SPIKE = {"shape": "spike", "at_offset": SPIKE_OFFSET_S, "amplitude": 5e-9, "width": 60.0}

#: A day of coarse history and an hour of dense: enough grid for a spike.
KNOBS = SeedKnobs(retention_days=1, hot_span_hours=1, hot_cadence_sec=10, tail_cadence_sec=60)


class _Collection:
    """The store calls a base seed makes, held in memory."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []

    def create_index(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def insert_many(self, documents: list[dict[str, Any]], **kwargs: Any) -> None:
        del kwargs
        self.documents.extend(documents)

    def replace_one(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def samples(self) -> dict[datetime, dict[str, Any]]:
        return {
            document[DATE_FIELD]: {
                key: value for key, value in document.items() if key not in (DATE_FIELD, "expireAt")
            }
            for document in self.documents
        }


def _activate(root: Path, config: dict[str, Any], names: list[str], anchor: datetime) -> None:
    """Record ``names`` and ``anchor`` in the project's scenario state file, as `sim apply` does."""
    view = json.loads((SimulatorView.path_for_project(root) / "scenarios.json").read_text())
    targets = {scenario["name"]: set() for scenario in view["scenarios"]}
    path = resolve_simulation_state_dir(config, root) / "active_scenarios"
    write_active_state(path, targets, names, applied_at=anchor)


# -- the demo's physics monitors -----------------------------------------------


@pytest.fixture
def demo_render(built_demo: BuiltProject, tmp_path: Path) -> Path:
    """A deployment repo whose render holds the demo's simulator view."""
    render = tmp_path / "build"
    for name, data in built_demo.outputs[0].files.items():
        if name.startswith("data/simulator/"):
            target = render / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    (render / "config.yml").write_text("{}\n", encoding="utf-8")
    return tmp_path


@pytest.mark.slow
def test_a_seeded_monitor_sample_is_the_reading_the_simulator_serves(
    demo_render: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no scenario active, a seeded monitor sample is the served reading.

    A physics monitor reads the orbit its model solves, with its motion on top.
    Its seeded history sits on that same orbit, so a seeded sample and a
    recorded one at the same instant are the same number and a trend across
    the seam between them shows no step.
    """
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    _activate(demo_render, {}, [], T0)
    view = demo_render / "build" / "data" / "simulator"
    state = resolve_simulation_state_dir({}, demo_render)
    instants = T0.timestamp() - 3600.0 * np.arange(6, 0, -1)

    archive = base_seed_archive({}, demo_render)
    documents = _synthesize_documents(archive, instants)

    for document, instant in zip(documents, instants, strict=True):
        served = Composite(view, state_dir=state, clock=lambda t=instant: t, model_log=False)
        for plane in (BPM_X, BPM_Y):
            assert document[plane] == served.get(plane)
    # Not trivially equal: the readings move between the instants.
    assert len({document[BPM_X] for document in documents}) > 1


@pytest.mark.slow
def test_a_seeded_monitor_sample_under_a_readout_fault_is_the_served_reading(
    demo_render: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    _activate(demo_render, {}, ["bpm-polarity"], T0)
    view = demo_render / "build" / "data" / "simulator"
    state = resolve_simulation_state_dir({}, demo_render)
    instant = T0.timestamp() - 600.0

    archive = base_seed_archive({}, demo_render)
    (document,) = _synthesize_documents(archive, np.asarray([instant]))
    served = Composite(view, state_dir=state, clock=lambda: instant, model_log=False)
    nominal = Composite(view, clock=lambda: instant, model_log=False)

    for plane in (BPM_X, BPM_Y):
        assert document[plane] == served.get(plane)
        assert document[plane] != nominal.get(plane)


@pytest.mark.slow
def test_a_stand_in_deployment_seeds_the_history_a_sandbox_seeds(
    demo_render: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    standin = {
        "services": {"standin": {"port": 5064}},
        "deployed_services": ["archiver_recorder"],
    }
    times = np.arange(T0.timestamp() - 300.0, T0.timestamp(), 10.0)

    with_standin = _synthesize_documents(base_seed_archive(standin, demo_render), times)
    without = _synthesize_documents(base_seed_archive({}, demo_render), times)

    assert with_standin == without


# -- the anchor -----------------------------------------------------------------


def test_two_seeds_at_different_wall_clock_times_hold_one_past(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The event sits at the persisted anchor plus its offset, not at the time of the seed."""
    write_texture_view(
        tmp_path,
        {PRESSURE: {"start": 1e-9}},
        {"burst": {"archiver": [{"channel": PRESSURE, "events": [SPIKE]}]}},
    )
    _activate(tmp_path, {}, ["burst"], ANCHOR)
    seeds = []
    for wall_clock in (ANCHOR + timedelta(minutes=5), ANCHOR + timedelta(hours=2)):
        monkeypatch.setattr(archive_module.time, "time", wall_clock.timestamp)
        collection = _Collection()
        seed_base(
            collection,  # type: ignore[arg-type]
            base_seed_archive({}, tmp_path),
            KNOBS,
            t0=wall_clock,
        )
        seeds.append(collection.samples())

    shared = sorted(set(seeds[0]) & set(seeds[1]))
    assert len(shared) > 100
    assert [seeds[0][stamp] for stamp in shared] == [seeds[1][stamp] for stamp in shared]
    peak = max(shared, key=lambda stamp: seeds[0][stamp][PRESSURE])
    assert peak.timestamp() == ANCHOR.timestamp() + SPIKE_OFFSET_S
    assert seeds[0][peak][PRESSURE] == pytest.approx(6e-9)


WAVE = "SR:SEK:WAVEFORM"
DRIVER = "SR:SEK:CURRENT:SP"
ENABLE = "SR:SEK:STATUS:ON"
#: The supply switched off half an hour before the persisted anchor.
OFF = {"shape": "step", "at_offset": SPIKE_OFFSET_S, "to": "FALSE"}


def _pulse_view(root: Path) -> None:
    """A texture view with a pulsed supply whose on-state a scenario steps off."""
    view = write_texture_view(
        root,
        {
            WAVE: {"value_type": "waveform"},
            DRIVER: {"role": "setpoint", "start": 2.0},
            ENABLE: {"value_type": "bool", "start": "TRUE"},
        },
        {"off": {"archiver": [{"channel": ENABLE, "events": [OFF]}]}},
    )
    variables = json.loads((view / "variables.json").read_text())
    for record in variables["channels"]:
        if record["address"] == WAVE:
            record["shape"] = [TRACE_POINTS]
    (view / "variables.json").write_text(json.dumps(variables))
    seeds = json.loads((view / "behaviours.json").read_text())
    seeds["behaviours"][WAVE] = {"pulse": {"driver": DRIVER, "enable": ENABLE}}
    (view / "behaviours.json").write_text(json.dumps(seeds))


def test_the_deploy_seed_writes_the_traces_the_supply_fired_at_the_persisted_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the deploy path's inputs: a trace before the persisted off step is
    the pulse at the held drive, one after it is flat zero, and no trace enters
    the snapshot documents."""
    _pulse_view(tmp_path)
    _activate(tmp_path, {}, ["off"], ANCHOR)
    monkeypatch.setattr(archive_module.time, "time", (ANCHOR + timedelta(hours=1)).timestamp)
    samples, waveforms = _Collection(), _Collection()

    seed_base(
        samples,  # type: ignore[arg-type]
        base_seed_archive({}, tmp_path),
        KNOBS,
        t0=ANCHOR + timedelta(hours=1),
        waveforms=waveforms,  # type: ignore[arg-type]
    )

    assert all(field_name(WAVE) not in sample for sample in samples.samples().values())
    off_at = ANCHOR.timestamp() + SPIKE_OFFSET_S
    traces = {
        stamp.timestamp(): sample[field_name(WAVE)] for stamp, sample in waveforms.samples().items()
    }
    assert len(traces) == KNOBS.retention_s // KNOBS.tail_cadence_sec + 1
    before = [moment for moment in traces if moment < off_at]
    after = [moment for moment in traces if moment >= off_at]
    assert before and after
    for moment in before[-3:]:
        assert traces[moment] == pulse.trace(WAVE, moment, 2.0, True).tolist()
    assert all(not any(traces[moment]) for moment in after)


def test_the_archive_composite_places_the_event_from_the_anchor_it_is_given(
    tmp_path: Path,
) -> None:
    view = write_texture_view(
        tmp_path,
        {PRESSURE: {"start": 1e-9}},
        {"burst": {"archiver": [{"channel": PRESSURE, "events": [SPIKE]}]}},
    )
    at = [T0.timestamp() + SPIKE_OFFSET_S]

    assert build(view, ["burst"], applied_at_s=T0.timestamp()).series(PRESSURE, at) == [
        pytest.approx(6e-9)
    ]


# -- the rewrite, against a real store -------------------------------------------

TEMPERATURE = "SR:RF:CAV01:TEMP:BODY"
FLAG = "SR:VAC:IP07:STATUS:FAULT"
SETPOINT = "SR:MAG:HCM:01:CURRENT:SP"

STORE_CHANNELS = {
    PRESSURE: {"start": 1e-9},
    TEMPERATURE: {"start": 25.0},
    FLAG: {"value_type": "bool", "start": "FALSE"},
    SETPOINT: {"role": "setpoint", "start": 5.0},
}
#: What a spike of amplitude 3 still adds at four sigmas, where the rewrite cuts its window.
CUT = 3.0 * math.exp(-8.0)

STORE_SCENARIOS = {
    "burst": {"archiver": [{"channel": PRESSURE, "events": [SPIKE]}]},
    "warm": {
        "archiver": [
            {
                "channel": TEMPERATURE,
                "events": [{**SPIKE, "at_offset": -900.0, "amplitude": 3.0}],
            }
        ]
    },
    "trip": {
        "archiver": [
            {"channel": FLAG, "events": [{"shape": "step", "at_offset": -1800.0, "to": "TRUE"}]}
        ]
    },
}


@pytest.fixture(scope="module")
def mongo_store():
    from tests._container_support import is_docker_available
    from tests._mongo_container import started_mongo

    if not is_docker_available():
        pytest.skip("Docker not available — needed to rewrite a real store.")
    username, password = "composeuser", "composepass123"
    with started_mongo("mongodb-seed-composite", username=username, password=password) as (
        host,
        port,
    ):
        yield {"host": host, "port": port, "username": username, "password": password}


@pytest.fixture
def store(tmp_path: Path, mongo_store: dict[str, Any]):
    """A project whose texture view is seeded into an empty collection."""
    import yaml
    from pymongo import MongoClient

    root = tmp_path / "proj"
    write_texture_view(root, STORE_CHANNELS, STORE_SCENARIOS)
    config = {
        "project_name": "seed-composite",
        "project_root": str(root),
        "archiver": {
            "type": "mongodb_archiver",
            "mongodb_archiver": {
                "host": mongo_store["host"],
                "port": mongo_store["port"],
                "name": "seed_composite_db",
                "collection": "pv_history",
                "auth": {
                    "source": "admin",
                    "username": mongo_store["username"],
                    "password_env": "MONGO_ROOT_PASSWORD",
                },
                "timeout_s": 10,
            },
        },
        "va_archiver": {
            "retention_days": KNOBS.retention_days,
            "hot_span_hours": KNOBS.hot_span_hours,
            "hot_cadence_sec": KNOBS.hot_cadence_sec,
            "tail_cadence_sec": KNOBS.tail_cadence_sec,
        },
    }
    (root / "config.yml").write_text(yaml.safe_dump(config))
    (root / ".env").write_text(f"MONGO_ROOT_PASSWORD={mongo_store['password']}\n")
    client: Any = MongoClient(
        host=mongo_store["host"],
        port=mongo_store["port"],
        username=mongo_store["username"],
        password=mongo_store["password"],
        authSource="admin",
    )
    collection = client["seed_composite_db"]["pv_history"]
    collection.drop()
    seed_base(collection, build(root / "data" / "simulator", []), KNOBS, t0=ANCHOR, chunk_size=256)
    try:
        yield root, config, collection
    finally:
        collection.drop()
        client.close()


def _apply(root: Path, names: list[str]):
    from osprey.simulation.apply import apply_scenarios

    # The window rewrite, onto the base this module seeds: an apply's full
    # rebuild would replace the stored samples these tests plant and compare.
    return apply_scenarios(root, names, seed_logbook=False, seed_sessions=False, now=ANCHOR)


def _stored(collection) -> dict[datetime, dict[str, Any]]:
    return {
        document[DATE_FIELD]: {
            key: value for key, value in document.items() if key not in ("_id", DATE_FIELD)
        }
        for document in collection.find({DATE_FIELD: {"$exists": True}})
    }


def _reseed(root: Path, collection) -> None:
    collection.drop()
    seed_base(collection, build(root / "data" / "simulator", []), KNOBS, t0=ANCHOR, chunk_size=256)


def test_a_writes_journal_planted_before_a_rewrite_changes_no_sample(store) -> None:
    from osprey_connectors.control_system._va_in_process_connector import (
        JOURNAL_DIR,
        JOURNAL_FILE,
        active_set_sha256,
    )

    root, config, collection = store
    _apply(root, ["burst"])
    clean = _stored(collection)
    _reseed(root, collection)
    state = resolve_simulation_state_dir(config, root)
    journal = state / JOURNAL_DIR / JOURNAL_FILE
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(
        json.dumps(
            {
                "active_set_sha256": active_set_sha256(["nominal", "burst"]),
                "state_stamp": _state_stamp((state / "active_scenarios").stat()),
                "seq": 1,
                "writes": [[1, SETPOINT, 1.0]],
            }
        ),
        encoding="utf-8",
    )

    result = _apply(root, ["burst"])

    assert result.archiver.updated > 0
    assert _stored(collection) == clean
    assert {sample[SETPOINT] for sample in clean.values() if SETPOINT in sample} == {5.0}


def test_a_rewritten_window_over_a_stored_flag_keeps_its_false_samples(store) -> None:
    root, _config, collection = store
    collection.update_many({FLAG: 0}, {"$set": {FLAG: False}})

    _apply(root, ["trip"])

    step = ANCHOR.timestamp() - 1800.0
    samples = [
        (document[DATE_FIELD].replace(tzinfo=UTC).timestamp(), document[FLAG])
        for document in collection.find({FLAG: {"$exists": True}})
    ]
    before = [value for moment, value in samples if moment < step]
    after = [value for moment, value in samples if moment >= step]
    assert before and after
    assert all(value is False for value in before)
    assert all(value is True for value in after)


def test_applying_one_set_then_another_leaves_none_of_the_first_s_events(store) -> None:
    """Every sample is the second set's, to the spike's four-sigma cut; the first
    set's channel is back on its held value everywhere."""
    from osprey.simulation.apply import DENSIFIED_FIELD

    root, _config, collection = store
    _apply(root, ["burst"])

    _apply(root, ["warm"])

    stored = _stored(collection)
    archive = build(root / "data" / "simulator", ["warm"], applied_at_s=ANCHOR.timestamp())
    moments = sorted(stored)
    expected = archive.samples(
        archive.addresses, [moment.replace(tzinfo=UTC).timestamp() for moment in moments]
    )
    for index, moment in enumerate(moments):
        for address, value in stored[moment].items():
            if address in expected:
                assert value == pytest.approx(expected[address][index], abs=CUT), address
    assert {sample[PRESSURE] for sample in stored.values() if PRESSURE in sample} == {1e-9}
    assert not collection.count_documents({DENSIFIED_FIELD: True, PRESSURE: {"$exists": True}})
