"""Contracts for the archiver recorder.

The recorder writes into a collection whose other half is written by the base
seeder and read by ``MongoDBArchiverConnector``. Almost everything worth
pinning here is about staying compatible with those two neighbours rather than
about the recorder in isolation:

* the sample grid is absolute, so recorded and seeded documents share instants;
* the document shape is the one the connector reads, and a channel that did not
  answer is absent rather than filled in;
* the expiry stamp is per-document and two-tiered, and a document the recorder
  did not create never gets its expiry rewritten (that is how the scenario
  seeder protects an event window from retention);
* enablement is polled and a torn config read changes nothing.

The Channel Access side is a plain async callable, so every test here drives it
directly. The write shape is additionally checked against a real MongoDB via
the existing session-scoped testcontainers fixture, because "the document the
connector can read" is not a claim a fake can settle.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import ssl
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from osprey.services.archiver_recorder import (
    ArchiveWriter,
    Recorder,
    RecorderConfigError,
    RecorderSettings,
    expiry_for,
    load_settings,
    read_control_system_type,
    resolve_channel_addresses,
)

# Not re-exported by the package: the enablement facts are this service's own
# internal contract, and the package surface stays the narrow reader it was.
from osprey.services.archiver_recorder.config import (
    DEFAULT_DATA_DIR,
    ChannelSet,
    RecordingFacts,
    read_recording_facts,
)
from osprey_connectors.simulation.archive import waveform_collection, waveform_document
from osprey_connectors.simulation.view import VARIABLES_SCHEMA
from tests._simulator_view import view_channel

# xdist_group("docker"): the tests that write to a real MongoDB use the
# session's ``mongodb_container`` (tests/conftest.py), and the docker group puts
# them on the worker that already runs it for the connector tests, so they share
# its container instead of starting one of their own.
pytestmark = pytest.mark.xdist_group("docker")


def _settings(**overrides) -> RecorderSettings:
    base = {
        "host": "archiver-mongodb",
        "port": 27017,
        "database": "osprey_archiver",
        "collection": "pv_history",
        "auth_source": "admin",
        "username": "osprey",
        "password_env": "MONGO_ROOT_PASSWORD",
        "timeout_s": 5,
        "cadence_sec": 10,
        "tail_cadence_sec": 60,
        "poll_sec": 30,
        "hot_span_hours": 48,
        "retention_days": 30,
    }
    base.update(overrides)
    return RecorderSettings(**base)


def _write_config(
    path: Path,
    control_system_type: str = "virtual_accelerator",
    *,
    va_gateway: tuple[str, int | str | None] | None = ("localhost", None),
    va_port: int | None = 5064,
    live_gateway: tuple[str, int | str] | None = None,
    standin_gateway: tuple[str, int | str] | None = None,
    standin_port: int | None = None,
    in_process: bool = False,
    **extra,
) -> Path:
    """A rendered config.yml for a deployment that built a simulator.

    ``va_gateway`` writes the ``virtual_accelerator`` connector block the ``va``
    target resolves to — by default the shape the build injects, ``localhost``
    with no port, which the connector fills from ``va_port``. ``va_port`` writes
    ``services.virtual_accelerator.port`` and lists the simulator as deployed,
    the build's statement that it stood one up; ``None`` is a deployment that
    built none. Together they are the two halves of the recorder's gate, and
    they are independent so a test can fail exactly one.

    ``live_gateway`` writes the ``epics`` block — the facility's authored real
    machine — and ``standin_gateway``/``standin_port`` everything a build leaves
    behind for a stand-in. The recorder reads none of those: the tests that
    pass them prove a stand-in beside the simulator changes nothing.

    ``in_process`` serves the simulator in process, where it dials nothing a
    recorder could sample.
    """
    config: dict = {
        "control_system": {"type": control_system_type},
        "deployed_services": ["mongodb", "archiver_recorder"],
        "services": {},
        "archiver": {
            "mongodb_archiver": {
                "host": "localhost",
                "port": 27017,
                "name": "osprey_archiver",
                "collection": "pv_history",
                "auth": {
                    "source": "admin",
                    "username": "osprey",
                    "password_env": "MONGO_ROOT_PASSWORD",
                },
                "timeout_s": 5,
            }
        },
        "va_archiver": {
            "retention_days": 30,
            "hot_span_hours": 48,
            "hot_cadence_sec": 10,
            "tail_cadence_sec": 60,
            "recorder_cadence_sec": 10,
            "recorder_tail_cadence_sec": 60,
            "recorder_poll_sec": 30,
        },
    }
    blocks = (("virtual_accelerator", va_gateway), ("epics", live_gateway))
    for block, gateway in (*blocks, ("live_standin", standin_gateway)):
        if gateway is None:
            continue
        address, port = gateway
        row: dict = {"address": address}
        if port is not None:
            row["port"] = port
        connector = config["control_system"].setdefault("connector", {})
        connector[block] = {"gateways": {"read_only": row}}
    if in_process:
        connector = config["control_system"].setdefault("connector", {})
        connector.setdefault("virtual_accelerator", {})["serving"] = "in_process"
    if va_port is not None:
        config["services"]["virtual_accelerator"] = {"port": va_port}
        config["deployed_services"].append("virtual_accelerator")
    if standin_port is not None:
        config["services"]["live_standin"] = {"port": standin_port}
        config["deployed_services"].append("live_standin")
    config.update(extra)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


class _FakeWriter:
    """Records what would have been stored, without a database."""

    def __init__(self) -> None:
        self.samples: list[tuple[datetime, dict[str, float]]] = []
        self.fail_with: Exception | None = None

    def write_sample(self, timestamp: datetime, values: dict[str, float]) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.samples.append((timestamp, dict(values)))


class _FakeWaveformWriter(_FakeWriter):
    """A fake writer that also records the traces it would have stored."""

    def __init__(self) -> None:
        super().__init__()
        self.traces: list[tuple[datetime, dict[str, list[float]]]] = []
        self.trace_fail_with: Exception | None = None

    def write_waveforms(self, timestamp: datetime, traces: dict[str, list[float]]) -> None:
        if self.trace_fail_with is not None:
            raise self.trace_fail_with
        self.traces.append((timestamp, {a: list(t) for a, t in traces.items()}))


def _reader(values):
    async def read(addresses):
        return {a: v for a, v in values.items() if a in set(addresses)}

    return read


# ---------------------------------------------------------------------------
# Settings: no defaults, and the in-network override wins
# ---------------------------------------------------------------------------


def test_settings_come_from_the_rendered_config(tmp_path: Path) -> None:
    """Every knob is read from config.yml — the same block the profile emits
    and the seeder reads, so the two halves of the collection cannot end up
    with different cadences or retention spans."""
    settings = load_settings(_write_config(tmp_path / "config.yml"))

    assert (settings.cadence_sec, settings.tail_cadence_sec, settings.poll_sec) == (10, 60, 30)
    assert (settings.hot_span_hours, settings.retention_days) == (48, 30)
    assert (settings.database, settings.collection) == ("osprey_archiver", "pv_history")
    assert settings.password_env == "MONGO_ROOT_PASSWORD"


def test_in_network_host_and_port_override_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rendered connection block is the HOST view (loopback + the published
    port). Inside the compose network that names this container's own loopback,
    so the compose template's alias/container-port pair has to win."""
    monkeypatch.setenv("OSPREY_ARCHIVER_MONGODB_HOST", "archiver-mongodb")
    monkeypatch.setenv("OSPREY_ARCHIVER_MONGODB_PORT", "27017")

    settings = load_settings(_write_config(tmp_path / "config.yml"))

    assert (settings.host, settings.port) == ("archiver-mongodb", 27017)


def test_settings_read_the_login_under_auth(tmp_path: Path) -> None:
    settings = load_settings(_write_config(tmp_path / "config.yml"))

    assert (settings.auth_source, settings.username, settings.password_env) == (
        "admin",
        "osprey",
        "MONGO_ROOT_PASSWORD",
    )


@pytest.mark.parametrize("leaf", ["source", "username", "password_env"])
def test_a_missing_login_key_is_an_error_naming_it(tmp_path: Path, leaf: str) -> None:
    path = _write_config(tmp_path / "config.yml")
    config = yaml.safe_load(path.read_text())
    del config["archiver"]["mongodb_archiver"]["auth"][leaf]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(RecorderConfigError, match=rf"archiver\.mongodb_archiver\.auth\.{leaf}"):
        load_settings(path)


def test_load_settings_refuses_a_url(tmp_path: Path) -> None:
    """The recorder writes only to the store this deployment runs."""
    path = _write_config(tmp_path / "config.yml")
    config = yaml.safe_load(path.read_text())
    del config["archiver"]["mongodb_archiver"]["host"]
    config["archiver"]["mongodb_archiver"]["url"] = "mongodb://archive.example.org/"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(RecorderConfigError, match=r"archiver\.mongodb_archiver\.url"):
        load_settings(path)


@pytest.mark.parametrize(
    ("block", "key"),
    [("va_archiver", "recorder_cadence_sec"), ("archiver", "mongodb_archiver")],
)
def test_a_missing_knob_is_an_error_naming_it(tmp_path: Path, block: str, key: str) -> None:
    """No silent defaults. A recorder that invented a cadence would write an
    archive whose density disagreed with the seeded half of the same
    collection, and nothing downstream would notice."""
    path = _write_config(tmp_path / "config.yml")
    config = yaml.safe_load(path.read_text())
    del config[block][key]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(RecorderConfigError, match=key):
        load_settings(path)


# ---------------------------------------------------------------------------
# Channel source: the simulator view's addresses.json, channels only
# ---------------------------------------------------------------------------


def _addresses(view: Path, channels: list[str], status: list[str] | None = None) -> None:
    """Write a simulator view's ``addresses.json`` listing ``channels`` and ``status``."""
    view.mkdir(parents=True, exist_ok=True)
    document = {
        "schema": "osprey.facility.addresses/1",
        "channels": channels,
        "status": status or [],
    }
    (view / "addresses.json").write_text(json.dumps(document), encoding="utf-8")


def test_channel_source_is_the_simulator_views_channels(tmp_path: Path) -> None:
    """The recorder covers the channels the view lists, in the order it lists them."""
    _addresses(tmp_path, ["SR:BPM01:X", "SR:BPM01:Y"])

    assert resolve_channel_addresses(tmp_path) == ["SR:BPM01:X", "SR:BPM01:Y"]


def test_the_status_addresses_are_not_recorded(tmp_path: Path) -> None:
    """``status`` names the simulator's own model status channels, not the facility's."""
    _addresses(tmp_path, ["SR:BPM01:X"], status=["demo:SIM:SR:STATUS"])

    assert resolve_channel_addresses(tmp_path) == ["SR:BPM01:X"]


def test_the_default_view_is_the_mounted_simulator_directory() -> None:
    """The compose template mounts ``build/data/simulator`` at this path."""
    assert DEFAULT_DATA_DIR == "/data/simulator"


def test_a_missing_view_is_fatal_not_a_fallback(tmp_path: Path) -> None:
    """Falling back to a built-in channel set would record another facility's
    namespace into this facility's archive -- worse than not recording."""
    with pytest.raises(RecorderConfigError, match="addresses.json") as excinfo:
        resolve_channel_addresses(tmp_path)
    assert "osprey build" in str(excinfo.value)


@pytest.mark.parametrize(
    "document",
    [
        "not json",
        json.dumps(["SR:BPM01:X"]),
        json.dumps({"status": []}),
        json.dumps({"channels": "SR:BPM01:X"}),
        json.dumps({"channels": [1]}),
    ],
)
def test_an_unreadable_view_is_fatal(tmp_path: Path, document: str) -> None:
    (tmp_path / "addresses.json").write_text(document, encoding="utf-8")

    with pytest.raises(RecorderConfigError, match="addresses.json"):
        resolve_channel_addresses(tmp_path)


def test_any_channel_address_is_recorded(tmp_path: Path) -> None:
    """Every address is recorded verbatim; the store encodes its field name."""
    addresses = ["SR:BPM1.VAL", "$SR:BPM1:VAL", "ZZEXP_MAG_Q1_CURRENT_SP", "ZZEXP-VAC-V1"]
    _addresses(tmp_path, addresses)

    assert resolve_channel_addresses(tmp_path) == addresses


def _variables(view: Path, value_types: dict[str, str]) -> None:
    """Write a simulator view's ``variables.json`` giving each channel its value type."""
    channels = [
        view_channel(
            address,
            value_type=value_type,
            **({"shape": [TRACE_POINTS]} if value_type == "waveform" else {}),
        )
        for address, value_type in value_types.items()
    ]
    document = {"schema": VARIABLES_SCHEMA, "code": "demo", "channels": channels}
    (view / "variables.json").write_text(json.dumps(document), encoding="utf-8")


def test_the_channel_set_is_partitioned_by_value_type(tmp_path: Path) -> None:
    """A waveform channel is recorded as a trace, every other channel as a number;
    the set as a whole is still the view's channels, in its order."""
    _addresses(tmp_path, ["SR:BPM01:X", WAVEFORM, "SR:STATE:MODE"])
    _variables(tmp_path, {"SR:BPM01:X": "float", WAVEFORM: "waveform", "SR:STATE:MODE": "enum"})

    channels = resolve_channel_addresses(tmp_path)

    assert channels == ["SR:BPM01:X", WAVEFORM, "SR:STATE:MODE"]
    assert channels.scalars == ("SR:BPM01:X", "SR:STATE:MODE")
    assert channels.waveforms == (WAVEFORM,)


def test_without_value_types_every_channel_is_a_number(tmp_path: Path) -> None:
    """A channel ``variables.json`` does not state carries the default value type."""
    _addresses(tmp_path, ["SR:BPM01:X", "SR:BPM01:Y"])
    _variables(tmp_path, {"SR:BPM01:X": "float"})

    channels = resolve_channel_addresses(tmp_path)
    assert channels.scalars == ("SR:BPM01:X", "SR:BPM01:Y")
    assert channels.waveforms == ()

    (tmp_path / "variables.json").unlink()
    assert resolve_channel_addresses(tmp_path).waveforms == ()


@pytest.mark.parametrize(
    "document",
    [
        "not json",
        json.dumps({"schema": "osprey.facility.simulator/1", "channels": []}),
        json.dumps({"schema": VARIABLES_SCHEMA}),
        json.dumps({"schema": VARIABLES_SCHEMA, "channels": [{"address": "X"}]}),
    ],
)
def test_unreadable_value_types_are_fatal(tmp_path: Path, document: str) -> None:
    """Guessing a channel's value type would put a trace where a number goes."""
    _addresses(tmp_path, ["X"])
    (tmp_path / "variables.json").write_text(document, encoding="utf-8")

    with pytest.raises(RecorderConfigError, match="variables.json"):
        resolve_channel_addresses(tmp_path)


def test_a_waveform_channel_must_be_in_the_channel_set() -> None:
    with pytest.raises(ValueError, match="not in the channel set"):
        ChannelSet(["SR:BPM01:X"], waveforms=[WAVEFORM])


# ---------------------------------------------------------------------------
# Retention: two tiers, decided by the timestamp alone
# ---------------------------------------------------------------------------


def test_tail_grid_samples_are_kept_for_the_full_retention_span() -> None:
    """A sample on the tail grid is the one that survives the hot span, so
    recorded history thins to the seeded tail's density instead of ending."""
    settings = _settings()
    on_grid = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)
    off_grid = datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC)

    assert expiry_for(on_grid, settings) == on_grid + timedelta(days=30)
    assert expiry_for(off_grid, settings) == off_grid + timedelta(hours=48)


def test_expiry_tiers_follow_the_configured_spans() -> None:
    """Both spans are knobs: changing retention_days in the profile changes
    what the recorder stamps, with no code edit."""
    settings = _settings(retention_days=2, hot_span_hours=2)
    on_grid = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)

    assert expiry_for(on_grid, settings) == on_grid + timedelta(days=2)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


async def test_samples_land_on_the_absolute_grid(tmp_path: Path) -> None:
    """Timestamps are floored to a multiple of the cadence since the epoch —
    not spaced from process start — so recorded documents share instants with
    seeded ones and a restart lands on the same grid."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    await recorder.tick(datetime(2026, 8, 10, 12, 0, 7, 400000, tzinfo=UTC))

    timestamp, values = writer.samples[0]
    assert timestamp == datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)
    assert values == {"SR:BPM01:X": 1.5}


async def test_a_slot_is_recorded_once(tmp_path: Path) -> None:
    """Two ticks inside one cadence interval write one document: a restart
    mid-interval must not double-write the instant just covered."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 1, tzinfo=UTC)) is True
    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 9, tzinfo=UTC)) is False
    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC)) is True
    assert len(writer.samples) == 2


async def test_a_channel_that_did_not_answer_is_absent_not_filled_in(tmp_path: Path) -> None:
    """No carried-forward value and no placeholder. The connector treats an
    absent field as no sample, which is the only record that lets a reader tell
    a quiet channel from an unreachable one."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X", "SR:BPM02:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC))

    assert writer.samples[0][1] == {"SR:BPM01:X": 1.5}


async def test_nothing_is_written_when_no_channel_answers(tmp_path: Path) -> None:
    """An unreachable control system leaves a gap, and the gap is the honest
    record of it."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is False
    assert writer.samples == []


async def test_a_failed_write_does_not_end_the_loop(tmp_path: Path) -> None:
    """The store may be restarting and the next tick is seconds away. Crashing
    would take the Channel Access channel cache with it and reconnect every
    channel from scratch."""
    writer = _FakeWriter()
    writer.fail_with = RuntimeError("store is restarting")
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is False

    writer.fail_with = None
    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC)) is True


async def test_the_channel_access_reader_drops_channels_that_did_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reader samples through the real EPICS connector, here over a fake aioca.
    A channel that never connects fails its own read and nothing else's: one
    unreachable channel must not cost the whole sample. Dropping it here is
    what turns "did not answer" into an absent field downstream."""
    from osprey.services.archiver_recorder.recorder import channel_access_reader
    from osprey_connectors_tests._epics_fakes import FakeChannel, ca_reading, install_fake_aioca

    install_fake_aioca(monkeypatch, {"SR:BPM01:X": FakeChannel(ca_reading(1.5))})

    values = await channel_access_reader(_settings())(["SR:BPM01:X", "SR:BPM02:X"])

    assert values == {"SR:BPM01:X": 1.5}


async def test_each_sample_costs_one_read_per_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    """The connector fetches a channel's units and labels on its first read and
    reuses them, so after the first sample each channel is one round trip."""
    import aioca

    from osprey.services.archiver_recorder.recorder import channel_access_reader
    from osprey_connectors_tests._epics_fakes import FakeChannel, ca_reading, install_fake_aioca

    addresses = ["SR:BPM01:X", "SR:BPM02:X"]
    fake = install_fake_aioca(monkeypatch, {a: FakeChannel(ca_reading(1.5)) for a in addresses})
    read = channel_access_reader(_settings())

    for _ in range(3):
        assert await read(addresses) == dict.fromkeys(addresses, 1.5)

    gets = [(name, kwargs["format"]) for call, name, kwargs in fake.calls if call == "caget"]
    for address in addresses:
        assert gets.count((address, aioca.FORMAT_TIME)) == 3
        assert gets.count((address, aioca.FORMAT_CTRL)) == 1


async def test_the_recorders_ca_environment_is_left_as_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compose entry hands the recorder its gateway in ``EPICS_CA_*``; the
    connector it samples through must not rewrite that with a gateway block
    written for the agent's side of the network."""
    from osprey.services.archiver_recorder import recorder
    from osprey_connectors.control_system._epics_connector import EPICSConnector
    from osprey_connectors_tests._epics_fakes import install_fake_aioca

    install_fake_aioca(monkeypatch)
    monkeypatch.setenv("EPICS_CA_NAME_SERVERS", "virtual-accelerator:5064")
    monkeypatch.setenv("EPICS_CA_AUTO_ADDR_LIST", "NO")

    connector = await recorder._connect()

    assert isinstance(connector, EPICSConnector)
    assert connector._connector_type == "epics"
    assert os.environ["EPICS_CA_NAME_SERVERS"] == "virtual-accelerator:5064"
    assert os.environ["EPICS_CA_AUTO_ADDR_LIST"] == "NO"


class _StallingConnector:
    """Answers every channel at once except those in ``stalled``, which never answer."""

    def __init__(self, stalled: tuple[str, ...] = ()) -> None:
        self.stalled = stalled
        self.cancelled: list[str] = []
        self.timeouts: list[float | None] = []

    async def read_channel(self, address: str, timeout: float | None = None):
        from osprey_connectors.control_system._base import ChannelValue

        self.timeouts.append(timeout)
        if address in self.stalled:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.append(address)
                raise
        if address.endswith(":BROKEN"):
            raise ConnectionError(f"Failed to connect to PV '{address}'")
        return ChannelValue(value=2.5, timestamp=datetime.now(UTC))


async def test_a_channel_that_never_answers_does_not_hold_the_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every read shares one deadline, the sample cadence. What answered by
    then is kept, a failed read and a read still outstanding contribute
    nothing, and the outstanding one is cancelled rather than left running."""
    from osprey.services.archiver_recorder import recorder

    connector = _StallingConnector(stalled=("SR:BPM02:X",))
    connects: list[int] = []

    async def connect():
        connects.append(1)
        return connector

    monkeypatch.setattr(recorder, "_connect", connect)
    # A fractional cadence keeps the test short; the deadline arithmetic is the same.
    read = recorder.channel_access_reader(_settings(cadence_sec=0.2))
    addresses = ["SR:BPM01:X", "SR:BPM02:X", "SR:BPM03:BROKEN"]

    started = time.monotonic()
    values = await read(addresses)
    elapsed = time.monotonic() - started
    await asyncio.sleep(0)  # let the cancelled read see its cancellation

    assert values == {"SR:BPM01:X": 2.5}
    assert 0.15 <= elapsed < 1.0
    assert connector.cancelled == ["SR:BPM02:X"]
    assert set(connector.timeouts) == {0.2}

    # The connector is built on the first sample and reused for every later one.
    await read(["SR:BPM01:X"])
    assert connects == [1]


async def test_a_connector_that_does_not_connect_in_time_costs_one_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from osprey.services.archiver_recorder import recorder

    attempts: list[int] = []

    async def connect():
        attempts.append(1)
        if len(attempts) == 1:
            await asyncio.Event().wait()
        return _StallingConnector()

    monkeypatch.setattr(recorder, "_connect", connect)
    read = recorder.channel_access_reader(_settings(cadence_sec=0.1))

    assert await read(["SR:BPM01:X"]) == {}
    assert await read(["SR:BPM01:X"]) == {"SR:BPM01:X": 2.5}


async def test_non_numeric_channels_are_skipped_and_warned_about_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The schema is one number per channel per instant. Saying so every
    cadence would bury everything else in the log."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X", "SR:STATE:MODE"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5, "SR:STATE:MODE": "USER"}),
    )

    with caplog.at_level(logging.WARNING):
        await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC))
        await recorder.tick(datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC))

    assert writer.samples[0][1] == {"SR:BPM01:X": 1.5}
    assert caplog.text.count("SR:STATE:MODE") == 1


#: A waveform channel's address, and the number of points in its trace.
WAVEFORM = "SR:SEK:WAVEFORM"
TRACE_POINTS = 500


def _trace(scale: float = 1.0) -> np.ndarray:
    return np.linspace(0.0, scale, TRACE_POINTS)


async def test_a_waveform_is_recorded_once_per_tail_cadence_never_in_scalar_docs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Traces go to the waveform path on the tail grid; the scalar documents
    never carry one, and nothing is warned about as non-numeric."""
    writer = _FakeWaveformWriter()
    recorder = Recorder(
        settings=_settings(cadence_sec=10, tail_cadence_sec=60),
        addresses=ChannelSet(["SR:BPM01:X", WAVEFORM], waveforms=[WAVEFORM]),
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5, WAVEFORM: _trace()}),
    )
    start = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)

    with caplog.at_level(logging.WARNING):
        for step in range(0, 130, 10):  # 12:00:00 .. 12:02:00, every scalar slot
            await recorder.tick(start + timedelta(seconds=step))
        # A second tick in an already-recorded tail slot writes nothing more.
        await recorder.tick(start + timedelta(seconds=125))

    assert len(writer.samples) == 13
    assert all(values == {"SR:BPM01:X": 1.5} for _, values in writer.samples)
    assert [ts for ts, _ in writer.traces] == [
        start,
        start + timedelta(seconds=60),
        start + timedelta(seconds=120),
    ]
    for _, traces in writer.traces:
        assert list(traces) == [WAVEFORM]
        assert len(traces[WAVEFORM]) == TRACE_POINTS
        assert all(isinstance(v, float) for v in traces[WAVEFORM])
        assert traces[WAVEFORM] == _trace().tolist()
    assert "non-numeric" not in caplog.text
    assert WAVEFORM not in caplog.text


async def test_a_waveform_off_the_tail_grid_is_not_recorded(tmp_path: Path) -> None:
    """Only tail-grid instants carry traces: a missed one is a gap, never a
    trace stamped with an instant it was not read at."""
    writer = _FakeWaveformWriter()
    recorder = Recorder(
        settings=_settings(cadence_sec=10, tail_cadence_sec=60),
        addresses=ChannelSet([WAVEFORM], waveforms=[WAVEFORM]),
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({WAVEFORM: _trace()}),
    )

    wrote = await recorder.tick(datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC))

    assert wrote is False
    assert writer.traces == []
    assert writer.samples == []


async def test_a_plain_address_list_records_only_scalars(tmp_path: Path) -> None:
    """A list without value types is the scalar path exactly as before."""
    writer = _FakeWaveformWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC))

    assert writer.samples == [(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC), {"SR:BPM01:X": 1.5})]
    assert writer.traces == []


async def test_a_waveform_that_answers_with_no_trace_is_warned_about_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    writer = _FakeWaveformWriter()
    recorder = Recorder(
        settings=_settings(cadence_sec=10, tail_cadence_sec=60),
        addresses=ChannelSet([WAVEFORM, "SR:SEK:OTHER"], waveforms=[WAVEFORM, "SR:SEK:OTHER"]),
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({WAVEFORM: "OFF", "SR:SEK:OTHER": _trace(2.0)}),
    )

    with caplog.at_level(logging.WARNING):
        await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC))
        await recorder.tick(datetime(2026, 8, 10, 12, 1, 0, tzinfo=UTC))

    assert [list(traces) for _, traces in writer.traces] == [["SR:SEK:OTHER"], ["SR:SEK:OTHER"]]
    assert caplog.text.count(WAVEFORM) == 1


async def test_a_failed_trace_write_does_not_end_the_loop(tmp_path: Path) -> None:
    writer = _FakeWaveformWriter()
    writer.trace_fail_with = ConnectionError("store restarting")
    recorder = Recorder(
        settings=_settings(cadence_sec=10, tail_cadence_sec=60),
        addresses=ChannelSet(["SR:BPM01:X", WAVEFORM], waveforms=[WAVEFORM]),
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml"),
        reader=_reader({"SR:BPM01:X": 1.5, WAVEFORM: _trace()}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is True
    writer.trace_fail_with = None
    await recorder.tick(datetime(2026, 8, 10, 12, 1, 0, tzinfo=UTC))

    assert len(writer.samples) == 2
    assert [ts for ts, _ in writer.traces] == [datetime(2026, 8, 10, 12, 1, 0, tzinfo=UTC)]


# ---------------------------------------------------------------------------
# Enablement
# ---------------------------------------------------------------------------


async def test_a_deployment_that_built_no_simulator_records_nothing(tmp_path: Path) -> None:
    """No ``services.virtual_accelerator.port``: nothing this deployment seeded a
    past for is on the other end, so nothing is written — whatever the ``va``
    block dials."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(
            tmp_path / "config.yml", va_gateway=("localhost", 5064), va_port=None
        ),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is False
    assert writer.samples == []


async def test_the_simulator_in_process_is_not_recorded(tmp_path: Path) -> None:
    """The simulator in process serves nothing on the network, so there is no
    machine for the recorder to sample, even on a deployment that built one."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml", in_process=True),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is False
    assert writer.samples == []


async def test_the_simulator_coming_and_going_takes_effect_without_a_restart(
    tmp_path: Path,
) -> None:
    """The gate is re-read on the poll interval, so a deployment that drops the
    simulator idles within a poll and one that restores it resumes within a
    poll — no restart, no redeploy."""
    config_path = _write_config(tmp_path / "config.yml", va_port=None)
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(poll_sec=30),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=config_path,
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is False
    _write_config(config_path)

    # Still inside the poll interval: the change is not visible yet.
    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC)) is False
    # Past it: recording resumes with no restart.
    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 40, tzinfo=UTC)) is True


async def test_a_stand_in_beside_the_virtual_accelerator_changes_nothing(tmp_path: Path) -> None:
    """The archive is the virtual accelerator's whether or not a stand-in was built.

    The stand-in rehearses the facility's real machine and is shown that
    machine's past; the deployment's own store holds the virtual accelerator's.
    So a deployment that stood a stand-in up records exactly as one that did
    not."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(
            tmp_path / "config.yml",
            standin_gateway=("127.0.0.1", 5074),
            standin_port=5074,
        ),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is True
    assert writer.samples[0][1] == {"SR:BPM01:X": 1.5}


@pytest.mark.parametrize("baseline", ["live_standin", "epics", "mock"])
async def test_the_simulator_is_recorded_whatever_machine_the_sessions_start_on(
    tmp_path: Path, baseline: str
) -> None:
    """``control_system.type`` names the session baseline, not the store's owner.

    A deployment that opens its sessions on its stand-in — the shipped
    demo shape, with both the simulator and the stand-in built —
    or on the facility's machine still built the simulator, still seeded its
    past, and still records it: the ``va`` target lands on this deployment's
    own container, and that is the whole gate."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(
            tmp_path / "config.yml",
            control_system_type=baseline,
            standin_gateway=("127.0.0.1", 5074),
            standin_port=5074,
            live_gateway=("epics-gateway.example.org", 5064),
        ),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is True
    assert writer.samples[0][1] == {"SR:BPM01:X": 1.5}


@pytest.mark.parametrize(
    "va_gateway",
    [
        pytest.param(("va.example.org", None), id="gateway-moved-off-the-host"),
        pytest.param(("localhost", 5074), id="gateway-on-the-stand-ins-port"),
        pytest.param(("127.0.0.1", "not-a-port"), id="gateway-port-that-names-no-port"),
        # No gateway row, no endpoint: there is nothing to judge, so nothing is recorded.
        pytest.param(None, id="no-gateways-at-all"),
    ],
)
async def test_a_va_block_that_does_not_land_on_the_deployments_simulator_idles(
    tmp_path: Path, va_gateway: tuple[str, int | str | None] | None
) -> None:
    """An endpoint is a real machine until the config proves otherwise.

    The recorded endpoint follows the ``va`` target's own gateways, never the
    services block alone. Once those gateways name another host, or a port the
    deployment did not publish its simulator on, the target dials a machine
    this deployment seeded no past for — and recording it into a synthesized
    archive is the failure this gate exists for."""
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=_write_config(tmp_path / "config.yml", va_gateway=va_gateway),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is False
    assert writer.samples == []


async def test_a_torn_config_read_keeps_the_last_known_state(tmp_path: Path) -> None:
    """Config writes are truncate-in-place, not atomic. Reading a half-written
    file as "the control system changed" would stop and restart recording on a
    write that changed nothing."""
    config_path = _write_config(tmp_path / "config.yml")
    writer = _FakeWriter()
    recorder = Recorder(
        settings=_settings(poll_sec=30),
        addresses=["SR:BPM01:X"],
        writer=writer,
        config_path=config_path,
        reader=_reader({"SR:BPM01:X": 1.5}),
    )
    assert await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)) is True

    config_path.write_text("control_system:\n  type: virtual_ac", encoding="utf-8")
    config_path.write_text("{unterminated", encoding="utf-8")

    assert recorder.refresh_enablement(datetime(2026, 8, 10, 12, 0, 40, tzinfo=UTC)) is True


async def test_the_idle_line_names_the_gate_and_where_to_set_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The idle line is the whole explanation an operator gets from `docker
    logs`: the target that is recorded, the key that says a simulator was
    built, and the file both are read from."""
    recorder = Recorder(
        settings=_settings(poll_sec=1),
        addresses=["SR:BPM01:X"],
        writer=_FakeWriter(),
        config_path=_write_config(tmp_path / "config.yml", va_port=None),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    with caplog.at_level(logging.INFO):
        await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC))

    assert "`va` target" in caplog.text
    assert "services.virtual_accelerator.port" in caplog.text
    assert str(tmp_path / "config.yml") in caplog.text
    assert "control_system.type=virtual_accelerator" in caplog.text


async def test_idling_logs_once_not_every_poll(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A recorder idling for a week must not fill the logs saying so."""
    recorder = Recorder(
        settings=_settings(poll_sec=1),
        addresses=["SR:BPM01:X"],
        writer=_FakeWriter(),
        config_path=_write_config(tmp_path / "config.yml", va_port=None),
        reader=_reader({"SR:BPM01:X": 1.5}),
    )

    with caplog.at_level(logging.INFO):
        for second in range(0, 40, 10):
            await recorder.tick(datetime(2026, 8, 10, 12, 0, second, tzinfo=UTC))

    assert caplog.text.count("Idle, writing nothing") == 1


# ---------------------------------------------------------------------------
# The write shape, against a real MongoDB
# ---------------------------------------------------------------------------


@pytest.fixture
def archive_collection(mongodb_container):
    """A clean collection plus the settings pointing at it."""
    from pymongo import MongoClient

    client = MongoClient(
        host=mongodb_container["host"],
        port=mongodb_container["port"],
        username=mongodb_container["username"],
        password=mongodb_container["password"],
        authSource=mongodb_container["auth_db"],
    )
    collection = client[mongodb_container["db_name"]]["recorder_shape"]
    collection.delete_many({})
    settings = _settings(
        host=mongodb_container["host"],
        port=mongodb_container["port"],
        database=mongodb_container["db_name"],
        collection="recorder_shape",
        username=mongodb_container["username"],
        auth_source=mongodb_container["auth_db"],
    )
    try:
        yield settings, collection, mongodb_container["password"]
    finally:
        collection.delete_many({})
        client.close()


def test_archive_writer_builds_its_client_from_the_shared_function() -> None:
    """A bundled store gets the same six-keyword client the agent's connector builds."""
    from unittest.mock import patch

    from tests.connectors._bundled_mongo import BUNDLED_CLIENT_KWARGS

    with patch("pymongo.MongoClient") as mock_client_cls:
        ArchiveWriter(_settings(host="localhost", port=27100), "pw").connect()

    assert mock_client_cls.call_args.kwargs == BUNDLED_CLIENT_KWARGS


def test_the_writer_passes_the_ca_bundle(tmp_path: Path) -> None:
    """A site CA named under `tls:` reaches the recorder's client as its trust anchor."""
    from unittest.mock import patch

    from tests.connectors._bundled_mongo import BUNDLED_CLIENT_KWARGS

    path = _write_config(tmp_path / "config.yml")
    config = yaml.safe_load(path.read_text())
    config["archiver"]["mongodb_archiver"]["tls"] = {"ca_bundle": "/etc/ssl/certs/site-ca.pem"}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    settings = load_settings(path)
    assert settings.ca_bundle == "/etc/ssl/certs/site-ca.pem"

    with patch("pymongo.MongoClient") as mock_client_cls:
        ArchiveWriter(
            _settings(host="localhost", port=27100, ca_bundle=settings.ca_bundle), "pw"
        ).connect()

    assert mock_client_cls.call_args.kwargs == {
        **BUNDLED_CLIENT_KWARGS,
        "tlsCAFile": "/etc/ssl/certs/site-ca.pem",
    }


@pytest.mark.parametrize(
    "raised",
    [
        ssl.SSLError("no certificate"),
        FileNotFoundError(2, "No such file or directory"),
    ],
)
def test_an_unreadable_ca_bundle_is_a_connection_error_naming_it(raised) -> None:
    """The CA file is read while the client is built, before any ping."""
    from unittest.mock import patch

    settings = _settings(host="localhost", port=27100, ca_bundle="/etc/ssl/certs/missing.pem")
    with patch("pymongo.MongoClient", side_effect=raised):
        with pytest.raises(ConnectionError, match=r"tls\.ca_bundle") as exc_info:
            ArchiveWriter(settings, "pw").connect()

    assert exc_info.value.__cause__ is raised


def test_a_socket_failure_without_a_ca_bundle_is_a_connection_error() -> None:
    from unittest.mock import patch

    with patch("pymongo.MongoClient", side_effect=OSError("unreachable")):
        with pytest.raises(ConnectionError, match="archive store") as exc_info:
            ArchiveWriter(_settings(host="localhost", port=27100), "pw").connect()

    assert "tls.ca_bundle" not in str(exc_info.value)


def test_stored_documents_carry_the_shape_the_connector_reads(archive_collection) -> None:
    """One document per timestamp, ``date`` plus a field per PV — the shape
    ``MongoDBArchiverConnector`` queries and projects."""
    settings, collection, password = archive_collection
    writer = ArchiveWriter(settings, password)
    writer.connect()
    timestamp = datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC)
    try:
        writer.write_sample(timestamp, {"SR:BPM01:X": 1.5, "SR:BPM02:X": -0.25})
    finally:
        writer.close()

    doc = collection.find_one({"date": timestamp})
    assert doc is not None
    assert doc["SR:BPM01:X"] == 1.5
    assert doc["SR:BPM02:X"] == -0.25
    assert doc["expireAt"].replace(tzinfo=UTC) == timestamp + timedelta(hours=48)


async def _connected_reader(
    settings: RecorderSettings,
    mongodb_container,
    password: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """The agent's archive connector, connected to the collection ``settings`` names."""
    from osprey_connectors.archiver._mongo_client import HOST_OVERRIDE_ENV, PORT_OVERRIDE_ENV
    from osprey_connectors.archiver._mongodb_archiver_connector import MongoDBArchiverConnector

    monkeypatch.delenv(HOST_OVERRIDE_ENV, raising=False)
    monkeypatch.delenv(PORT_OVERRIDE_ENV, raising=False)
    monkeypatch.setenv("RECORDER_SHAPE_PASSWORD", password)
    connector = MongoDBArchiverConnector()
    await connector.connect(
        {
            "host": mongodb_container["host"],
            "port": mongodb_container["port"],
            "name": settings.database,
            "collection": settings.collection,
            "auth": {
                "source": mongodb_container["auth_db"],
                "username": mongodb_container["username"],
                "password_env": "RECORDER_SHAPE_PASSWORD",
            },
            "timeout_s": 10,
        }
    )
    return connector


async def test_a_dotted_address_is_stored_and_read_back_under_its_own_name(
    archive_collection,
    mongodb_container,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write, store and read back through the connector, each under the channel's address.

    The stored field is ``field_name`` of the address, so MongoDB never reads
    the ``.`` as a path into a sub-document nor the leading ``$`` as an operator.
    """
    from osprey_connectors.archiver._field_names import field_name

    settings, collection, password = archive_collection
    samples = {"SR:REC.RBV": 1.5, "SR:REC.HLS": 0.0, "$SR:LEAD": 2.0}
    timestamp = datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC)
    writer = ArchiveWriter(settings, password)
    writer.connect()
    try:
        writer.write_sample(timestamp, samples)
    finally:
        writer.close()

    doc = collection.find_one({"date": timestamp})
    assert doc is not None
    for address, value in samples.items():
        assert doc[field_name(address)] == value
    assert "SR:REC" not in doc

    connector = await _connected_reader(settings, mongodb_container, password, monkeypatch)
    try:
        frame = await connector.get_data(
            channels=list(samples),
            start_date=timestamp - timedelta(seconds=5),
            end_date=timestamp + timedelta(seconds=5),
        )
        availability = await connector.check_availability(list(samples))
    finally:
        await connector.disconnect()

    read = dict(zip(frame["channel"], frame["value"], strict=True))
    assert read == samples
    assert availability == dict.fromkeys(samples, True)


async def test_a_channel_named_like_a_document_field_is_stored_and_read_back(
    archive_collection,
    mongodb_container,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A channel named after a field of the archive's own documents keeps that field intact.

    The sample document keeps its ``date``, ``expireAt`` and ``_id``; the seed
    manifest beside it in the collection is never read as a channel's history.
    """
    from osprey_connectors.archiver._field_names import field_name
    from osprey_connectors.simulation.archive import SeedReport, _write_manifest

    settings, collection, password = archive_collection
    timestamp = datetime(2026, 8, 10, 12, 0, 10, tzinfo=UTC)
    _write_manifest(
        collection,
        {"schema_version": 2},
        generated_until=timestamp - timedelta(hours=1),
        report=SeedReport(channels=1),
    )
    samples = {
        "date": 1.5,
        "expireAt": 2.0,
        "_id": 3.0,
        "osprey_densified": 4.0,
        "fingerprint": 5.0,
    }
    writer = ArchiveWriter(settings, password)
    writer.connect()
    try:
        writer.write_sample(timestamp, samples)
    finally:
        writer.close()

    doc = collection.find_one({"date": timestamp})
    assert doc is not None
    assert doc["expireAt"].replace(tzinfo=UTC) == timestamp + timedelta(hours=48)
    assert doc["_id"] != 3.0
    assert "osprey_densified" not in doc
    for address, value in samples.items():
        assert doc[field_name(address)] == value

    connector = await _connected_reader(settings, mongodb_container, password, monkeypatch)
    try:
        frame = await connector.get_data(
            channels=list(samples),
            start_date=timestamp - timedelta(seconds=5),
            end_date=timestamp + timedelta(seconds=5),
        )
        availability = await connector.check_availability([*samples, "generated_until"])
        metadata = await connector.get_metadata("fingerprint")
    finally:
        await connector.disconnect()

    read = dict(zip(frame["channel"], frame["value"], strict=True))
    assert read == samples
    assert availability == {**dict.fromkeys(samples, True), "generated_until": False}
    assert metadata.is_archived is True
    assert metadata.archival_start.replace(tzinfo=UTC) == timestamp


def test_writing_an_instant_twice_merges_and_never_restamps_expiry(archive_collection) -> None:
    """The two guards that let the recorder coexist with the seeded half of the
    collection: a second write leaves values it did not read alone, and it does
    not put an expiry back on a document whose expiry the scenario seeder
    deliberately removed to protect an event window from retention."""
    settings, collection, password = archive_collection
    timestamp = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)
    collection.insert_one({"date": timestamp, "SR:SEEDED:VALUE": 42.0})

    writer = ArchiveWriter(settings, password)
    writer.connect()
    try:
        writer.write_sample(timestamp, {"SR:BPM01:X": 1.5})
    finally:
        writer.close()

    doc = collection.find_one({"date": timestamp})
    assert doc["SR:SEEDED:VALUE"] == 42.0, "a value the recorder does not read must survive"
    assert doc["SR:BPM01:X"] == 1.5
    assert "expireAt" not in doc, (
        "re-stamping expiry on a document the recorder did not create would make a "
        "scenario-protected event window expirable"
    )


@pytest.fixture
def waveform_handle(archive_collection):
    """The waveform collection beside ``archive_collection``, emptied around the test."""
    settings, collection, password = archive_collection
    handle = collection.database[waveform_collection(collection.name)]
    handle.delete_many({})
    try:
        yield handle
    finally:
        handle.delete_many({})


def test_stored_traces_are_the_waveform_document(archive_collection, waveform_handle) -> None:
    """A recorded trace is exactly the document the shared helper builds, in the
    waveform collection, and nothing of it lands in the snapshot documents."""
    settings, collection, password = archive_collection
    timestamp = datetime(2026, 8, 10, 12, 1, 0, tzinfo=UTC)  # on the tail grid
    trace = _trace(3.0)

    writer = ArchiveWriter(settings, password)
    writer.connect()
    try:
        writer.write_waveforms(timestamp, {WAVEFORM: trace.tolist(), "SR:SEK:OTHER": trace})
    finally:
        writer.close()

    assert collection.count_documents({}) == 0, "a trace never goes into the snapshot documents"
    for address in (WAVEFORM, "SR:SEK:OTHER"):
        stored = waveform_handle.find_one({"date": timestamp, address: {"$exists": True}})
        assert stored is not None
        stored.pop("_id")
        stored["date"] = stored["date"].replace(tzinfo=UTC)
        stored["expireAt"] = stored["expireAt"].replace(tzinfo=UTC)
        expected = waveform_document(
            address, timestamp, trace, expire_at=expiry_for(timestamp, settings)
        )
        assert stored == expected
        assert len(stored[address]) == TRACE_POINTS
    assert stored["expireAt"] == timestamp + timedelta(days=settings.retention_days)


def test_writing_a_trace_twice_replaces_it_and_never_restamps_expiry(
    archive_collection, waveform_handle
) -> None:
    """The waveform half honours the same coexistence guards as the snapshot half."""
    settings, _collection, password = archive_collection
    timestamp = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)
    waveform_handle.insert_one({"date": timestamp, WAVEFORM: [0.0] * TRACE_POINTS})
    waveform_handle.insert_one({"date": timestamp, "SR:SEK:SEEDED": [7.0] * TRACE_POINTS})

    writer = ArchiveWriter(settings, password)
    writer.connect()
    try:
        writer.write_waveforms(timestamp, {WAVEFORM: _trace()})
    finally:
        writer.close()

    assert waveform_handle.count_documents({"date": timestamp}) == 2
    doc = waveform_handle.find_one({"date": timestamp, WAVEFORM: {"$exists": True}})
    assert doc[WAVEFORM] == _trace().tolist()
    assert "expireAt" not in doc
    seeded = waveform_handle.find_one({"date": timestamp, "SR:SEK:SEEDED": {"$exists": True}})
    assert seeded["SR:SEK:SEEDED"] == [7.0] * TRACE_POINTS


def test_a_trace_that_is_not_one_dimensional_is_refused(archive_collection) -> None:
    settings, _collection, password = archive_collection
    writer = ArchiveWriter(settings, password)
    writer.connect()
    try:
        with pytest.raises(ValueError, match="1-D"):
            writer.write_waveforms(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC), {WAVEFORM: []})
    finally:
        writer.close()


def test_a_missing_credential_is_a_connection_error(archive_collection) -> None:
    """A recorder that cannot write is not degraded, it is pointless — so the
    cause lands in the log at startup rather than as a silently empty archive."""
    settings, _collection, _password = archive_collection

    with pytest.raises(ConnectionError, match="archive store"):
        ArchiveWriter(settings, "not-the-password").connect()


def test_control_system_type_reads_the_file_each_time(tmp_path: Path) -> None:
    """The enablement question is answered from disk, not from a cached parse:
    the whole point is that an edit is visible without a restart."""
    config_path = _write_config(tmp_path / "config.yml", control_system_type="epics")
    assert read_control_system_type(config_path) == "epics"

    _write_config(config_path, control_system_type="virtual_accelerator")
    assert read_control_system_type(config_path) == "virtual_accelerator"


#: The deployment the shipped demo preset renders, as `_write_config`
#: kwargs: sessions open on the stand-in, and both the simulator and the
#: stand-in are built — the simulator on the port the ``va`` block is filled from.
_STANDIN_BASELINE = {
    "control_system_type": "live_standin",
    "standin_gateway": ("127.0.0.1", 5074),
    "standin_port": 5074,
}


@pytest.mark.parametrize(
    ("config_kwargs", "expected"),
    [
        pytest.param({}, RecordingFacts("virtual_accelerator", True), id="the-plain-simulator"),
        pytest.param(
            _STANDIN_BASELINE,
            RecordingFacts("live_standin", True),
            id="the-demo-shape-opens-on-its-stand-in",
        ),
        pytest.param(
            {"control_system_type": "epics", "live_gateway": ("epics-gateway.example.org", 5064)},
            RecordingFacts("epics", True),
            id="a-live-baseline-beside-the-simulator-it-built",
        ),
        pytest.param({"control_system_type": "mock"}, RecordingFacts("mock", True), id="mock"),
        # The gateway's port, when written out, has to be the published one.
        pytest.param(
            {"va_gateway": ("127.0.0.1", 5064)},
            RecordingFacts("virtual_accelerator", True),
            id="an-explicit-gateway-port-that-is-the-published-one",
        ),
        pytest.param(
            {"va_gateway": ("127.0.0.1", "5064")},
            RecordingFacts("virtual_accelerator", True),
            id="a-quoted-gateway-port-is-still-that-port",
        ),
        pytest.param(
            {"va_gateway": ("::1", None)},
            RecordingFacts("virtual_accelerator", True),
            id="loopback-spelled-v6",
        ),
        # A simulator published elsewhere than the gateways dial.
        pytest.param(
            {"va_gateway": ("127.0.0.1", 5064), "va_port": 5164},
            RecordingFacts("virtual_accelerator", False),
            id="published-on-another-port-than-the-gateways-dial",
        ),
        pytest.param(
            {"va_gateway": ("va.example.org", None)},
            RecordingFacts("virtual_accelerator", False),
            id="gateway-moved-off-the-host",
        ),
        pytest.param(
            {"va_port": None},
            RecordingFacts("virtual_accelerator", False),
            id="no-simulator-built",
        ),
        pytest.param(
            {"va_gateway": None},
            RecordingFacts("virtual_accelerator", False),
            id="no-gateways-to-dial-it-through",
        ),
        pytest.param(
            {"in_process": True},
            RecordingFacts("virtual_accelerator", False),
            id="the-simulator-in-process",
        ),
    ],
)
def test_recording_facts_answer_for_the_machine_this_archive_records(
    tmp_path: Path,
    config_kwargs: dict,
    expected: RecordingFacts,
) -> None:
    """Both facts out of one parse, and the gate decided by the `va` target's own
    derived endpoint — the same resolver the roster and the switch use — judged
    against the simulator the deployment published, never by the type and
    never from the `epics` or `live_standin` blocks."""
    config_path = _write_config(tmp_path / "config.yml", **config_kwargs)

    assert read_recording_facts(config_path) == expected


def test_recording_facts_need_a_control_system_block(tmp_path: Path) -> None:
    """No silent defaults on the poll path either: a config with nothing to say
    about its control system cannot say what is being recorded, and the caller
    keeps its last answer rather than acting on it."""
    config_path = _write_config(tmp_path / "config.yml")
    config = yaml.safe_load(config_path.read_text())
    del config["control_system"]
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(RecorderConfigError, match="control_system"):
        read_recording_facts(config_path)


def _recorder_template_text() -> str:
    """The recorder compose template as written, jinja expressions intact."""
    import osprey

    path = (
        Path(osprey.__file__).parent
        / "templates"
        / "services"
        / "archiver_recorder"
        / "docker-compose.yml.j2"
    )
    return path.read_text(encoding="utf-8")


def test_the_template_mounts_the_live_project_not_a_staged_config_copy() -> None:
    """The enablement poll is only honest if it re-reads the operator's own file.

    Every other service mounts the flattened config.yml the compose generator
    stages into its build dir, and returning this one to that convention is the
    obvious tidy-up for someone who has not read why it deviates. It would also
    be silent: the poll would keep running against a copy rewritten once per
    `osprey build`, so a flip would need a rebuild while the service went on
    logging that it does not — the exact dishonesty this feature removes.

    The mount source is `./build` — bind sources resolve against the pinned
    compose project directory, which is the deployment REPO ROOT, and the
    render is the one directory under it that holds no secret file — and
    CONFIG_FILE names the as-built config at its root, reached through the
    directory mount so a host edit is seen on the next poll.
    """
    template = _recorder_template_text()

    assert "- ./build:/app/project/build:ro" in template, (
        "the recorder must mount the deployment's render; a staged copy is "
        "rewritten only by `osprey build`, so the enablement poll would re-read "
        "a stale copy and the documented no-rebuild flip would never arrive"
    )
    assert ":/app/project/config.yml" not in template, (
        "a single-file config.yml mount is the staged-copy pattern returning; "
        "see the mount comment for why this service deviates from the "
        "convention the bluesky bridge follows"
    )
    assert "CONFIG_FILE: /app/project/build/config.yml" in template, (
        "CONFIG_FILE must keep naming the path the repo mount now makes live, "
        "or the service reads nothing"
    )


def test_the_template_mounts_a_directory_so_editor_saves_are_seen() -> None:
    """A single-file bind would pass a truncate-in-place test and fail a real edit.

    Docker resolves a single-file bind to an inode at container start. vim and
    VS Code save by writing a temp file and renaming it over the original,
    which leaves a new inode, and the container then reads the old one forever
    without saying so. The directory mount re-resolves on every read, so the
    reason it is a directory has to survive in the file.
    """
    template = _recorder_template_text()

    assert "inode" in template, (
        "the mount comment must keep the inode rationale: without it the "
        "directory mount reads as an oversight and gets narrowed to the one "
        "file, which silently breaks the flip for editors that save by rename"
    )


# ---------------------------------------------------------------------------
# The archive's size rule for waveforms, as the seed applies it
# ---------------------------------------------------------------------------

#: An image of 4 x 6 elements, and what ``va_archiver`` says of a waveform's size.
IMAGE = "CAM:image"
IMAGE_SHAPE = [4, 6]


def _image_view(view: Path) -> None:
    """A view of one number, one image and one line of four."""
    _addresses(view, ["T:RB", IMAGE, "dev/screen/profile"])
    channels = [
        view_channel("T:RB", value_type="float"),
        view_channel(IMAGE, value_type="waveform", shape=IMAGE_SHAPE),
        view_channel("dev/screen/profile", value_type="waveform", shape=[4]),
    ]
    document = {"schema": VARIABLES_SCHEMA, "code": "demo", "channels": channels}
    (view / "variables.json").write_text(json.dumps(document), encoding="utf-8")


def _rule_config(path: Path, **rule) -> Path:
    config = yaml.safe_load(_write_config(path).read_text(encoding="utf-8"))
    config["va_archiver"].update(rule)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_a_waveform_above_the_limit_is_not_recorded_by_default(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _image_view(tmp_path)
    config = _rule_config(tmp_path / "config.yml", waveform_max_elements=23)

    with caplog.at_level(logging.INFO):
        channels = resolve_channel_addresses(tmp_path, config_path=config)

    assert channels.left_out == (IMAGE,)
    assert channels.waveforms == ("dev/screen/profile",)
    assert channels.scalars == ("T:RB",)
    assert list(channels.stored) == ["dev/screen/profile"]
    assert (
        f"waveform {IMAGE} (24 elements, shape [4, 6]) is above "
        "va_archiver.waveform_max_elements (23) and is left out of the archive"
    ) in caplog.text
    assert "dev/screen/profile" not in caplog.text


def test_a_waveform_at_the_limit_is_recorded_whole(tmp_path: Path) -> None:
    _image_view(tmp_path)
    config = _rule_config(tmp_path / "config.yml", waveform_max_elements=24)

    channels = resolve_channel_addresses(tmp_path, config_path=config)

    assert channels.left_out == ()
    assert channels.waveforms == (IMAGE, "dev/screen/profile")
    assert not channels.stored[IMAGE].reduced


def test_a_waveform_above_the_limit_is_recorded_as_block_means_on_request(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _image_view(tmp_path)
    config = _rule_config(
        tmp_path / "config.yml", waveform_max_elements=23, waveform_oversize="downsample"
    )

    with caplog.at_level(logging.INFO):
        channels = resolve_channel_addresses(tmp_path, config_path=config)

    assert channels.left_out == ()
    assert channels.waveforms == (IMAGE, "dev/screen/profile")
    assert channels.stored[IMAGE].metadata() == {
        "shape": [4, 6],
        "stored_shape": [2, 3],
        "factors": [2, 2],
        "values": "mean",
    }
    assert "is archived as block means: factors [2, 2], stored shape [2, 3]" in caplog.text


def test_the_recorder_applies_the_rule_the_seed_applies(tmp_path: Path) -> None:
    from osprey_connectors.simulation.archive import SeedKnobs

    _image_view(tmp_path)
    rule = {"waveform_max_elements": 23, "waveform_oversize": "downsample"}
    config = _rule_config(tmp_path / "config.yml", **rule)

    channels = resolve_channel_addresses(tmp_path, config_path=config)

    knobs = SeedKnobs.from_config(yaml.safe_load(config.read_text(encoding="utf-8")))
    assert channels.stored == {
        IMAGE: knobs.stored_waveform(IMAGE, IMAGE_SHAPE),
        "dev/screen/profile": knobs.stored_waveform("dev/screen/profile", [4]),
    }


def test_a_rule_the_archive_cannot_honour_stops_the_recorder_naming_the_file(
    tmp_path: Path,
) -> None:
    _image_view(tmp_path)
    config = _rule_config(tmp_path / "config.yml", waveform_oversize="crop")

    with pytest.raises(RecorderConfigError, match="waveform_oversize") as excinfo:
        resolve_channel_addresses(tmp_path, config_path=config)

    assert str(config) in str(excinfo.value)
    assert "osprey build" in str(excinfo.value)


def test_a_left_out_channel_must_be_a_waveform() -> None:
    with pytest.raises(ValueError, match="not waveform channels"):
        ChannelSet(["T:RB", IMAGE], waveforms=[IMAGE], left_out=["T:RB"])


class _RuleWriter(_FakeWriter):
    """A fake writer that keeps each instant's traces and how they are to be stored."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[dict, dict]] = []
        self.instants: list[datetime] = []

    def write_waveforms(self, timestamp, traces, stored=None) -> None:
        self.instants.append(timestamp)
        self.calls.append((dict(traces), dict(stored or {})))


async def test_the_recorder_reads_only_what_it_stores_and_hands_the_rule_on(
    tmp_path: Path,
) -> None:
    _image_view(tmp_path)
    config = _rule_config(
        tmp_path / "config.yml", waveform_max_elements=23, waveform_oversize="downsample"
    )
    channels = resolve_channel_addresses(tmp_path, config_path=config)
    frame = np.arange(24, dtype=np.uint16).reshape(4, 6)
    asked: list[str] = []

    async def read(addresses):
        asked.extend(addresses)
        values = {"T:RB": 1.0, IMAGE: frame, "dev/screen/profile": np.ones(4)}
        return {a: values[a] for a in addresses}

    writer = _RuleWriter()
    recorder = Recorder(
        settings=_settings(), addresses=channels, writer=writer, config_path=config, reader=read
    )

    await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC))

    ((traces, stored),) = writer.calls
    assert stored == dict(channels.stored)
    # The frame arrives flat and in the type it was read in: the store reduces
    # it before anything is copied to float or listed.
    assert traces[IMAGE].dtype == np.uint16
    assert traces[IMAGE].tolist() == frame.reshape(-1).tolist()
    assert set(asked) == {"T:RB", IMAGE, "dev/screen/profile"}


async def test_a_left_out_waveform_is_never_read(tmp_path: Path) -> None:
    _image_view(tmp_path)
    config = _rule_config(tmp_path / "config.yml", waveform_max_elements=23)
    channels = resolve_channel_addresses(tmp_path, config_path=config)
    asked: list[str] = []

    async def read(addresses):
        asked.extend(addresses)
        return {a: (1.0 if a == "T:RB" else np.ones(4)) for a in addresses}

    writer = _RuleWriter()
    recorder = Recorder(
        settings=_settings(), addresses=channels, writer=writer, config_path=config, reader=read
    )

    await recorder.tick(datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC))

    assert IMAGE not in asked
    assert [list(traces) for traces, _ in writer.calls] == [["dev/screen/profile"]]
    assert all(IMAGE not in values for _, values in writer.samples)


def test_a_reduced_trace_is_stored_as_the_seed_stores_it(
    archive_collection, waveform_handle
) -> None:
    from osprey_connectors.simulation.archive import SeedKnobs

    settings, collection, password = archive_collection
    timestamp = datetime(2026, 8, 10, 12, 1, 0, tzinfo=UTC)
    plan = SeedKnobs(waveform_max_elements=23, waveform_oversize="downsample").stored_waveform(
        IMAGE, IMAGE_SHAPE
    )
    frame = np.arange(24, dtype=np.uint16)

    writer = ArchiveWriter(settings, password)
    writer.connect()
    try:
        writer.write_waveforms(timestamp, {IMAGE: frame}, {IMAGE: plan})
        reduced = waveform_handle.find_one({"date": timestamp, IMAGE: {"$exists": True}})
        # The same instant written whole drops the statement of the reduction.
        writer.write_waveforms(timestamp, {IMAGE: frame})
        whole = waveform_handle.find_one({"date": timestamp, IMAGE: {"$exists": True}})
    finally:
        writer.close()

    expected = waveform_document(
        IMAGE, timestamp, frame, expire_at=expiry_for(timestamp, settings), stored=plan
    )
    assert reduced[IMAGE] == expected[IMAGE] == [3.5, 5.5, 7.5, 15.5, 17.5, 19.5]
    assert reduced["reduction"] == expected["reduction"] == plan.metadata()
    assert whole[IMAGE] == frame.astype(float).tolist()
    assert "reduction" not in whole
    assert waveform_handle.count_documents({"date": timestamp}) == 1


# ---------------------------------------------------------------------------
# The waveform cadence, as the seed follows it
# ---------------------------------------------------------------------------


def test_the_recorder_takes_the_waveform_cadence_from_the_config(tmp_path: Path) -> None:
    unstated = load_settings(_write_config(tmp_path / "a.yml"))
    stated = load_settings(_rule_config(tmp_path / "b.yml", waveform_reduced_cadence_sec=3600))

    assert unstated.waveform_reduced_cadence_sec is None
    assert unstated.waveform_grid_s == unstated.tail_cadence_sec == 60
    assert stated.waveform_grid_s == 3600
    assert _settings().waveform_grid_s == 60


def test_a_waveform_cadence_off_the_tail_grid_stops_the_recorder(tmp_path: Path) -> None:
    config = _rule_config(tmp_path / "config.yml", waveform_reduced_cadence_sec=90)

    with pytest.raises(
        RecorderConfigError, match=r"waveform_reduced_cadence_sec \(90\).*whole multiple"
    ):
        load_settings(config)


async def test_waveforms_stored_whole_are_recorded_at_the_tail_cadence_whatever_the_key_says(
    tmp_path: Path,
) -> None:
    """No waveform is above the limit, so none is reduced: each is stored at
    every instant of the tail cadence, and its expiry is the retention span,
    as the seed stamps it."""
    _image_view(tmp_path)
    config = _rule_config(tmp_path / "config.yml", waveform_reduced_cadence_sec=3600)
    channels = resolve_channel_addresses(tmp_path, config_path=config)
    settings = _settings(waveform_reduced_cadence_sec=3600)

    async def read(addresses):
        values = {"T:RB": 1.0, IMAGE: np.zeros(24), "dev/screen/profile": np.ones(4)}
        return {a: values[a] for a in addresses}

    writer = _RuleWriter()
    recorder = Recorder(
        settings=settings, addresses=channels, writer=writer, config_path=config, reader=read
    )

    hour = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)
    for offset in (0, 10, 60, 600, 1800, 3600):
        await recorder.tick(hour + timedelta(seconds=offset))

    assert writer.instants == [
        hour + timedelta(seconds=offset) for offset in (0, 60, 600, 1800, 3600)
    ]
    assert all(sorted(traces) == [IMAGE, "dev/screen/profile"] for traces, _ in writer.calls)
    assert expiry_for(hour, settings) == hour + timedelta(days=settings.retention_days)


async def test_only_a_reduced_waveform_is_recorded_at_the_reduced_cadence(tmp_path: Path) -> None:
    """The image, stored as block means, is read and stored on the hour; the
    line, stored whole, at every instant of the tail cadence, as the seed
    stores them."""
    from osprey_connectors.simulation.archive import SeedKnobs

    _image_view(tmp_path)
    rule = {
        "waveform_max_elements": 23,
        "waveform_oversize": "downsample",
        "waveform_reduced_elements": 2,
        "waveform_reduced_cadence_sec": 3600,
    }
    config = _rule_config(tmp_path / "config.yml", **rule)
    channels = resolve_channel_addresses(tmp_path, config_path=config)
    settings = load_settings(config)
    asked: list[list[str]] = []

    async def read(addresses):
        waveforms = [a for a in addresses if a != "T:RB"]
        if waveforms:
            asked.append(waveforms)
        values = {"T:RB": 1.0, IMAGE: np.zeros(24), "dev/screen/profile": np.ones(4)}
        return {a: values[a] for a in addresses}

    writer = _RuleWriter()
    recorder = Recorder(
        settings=settings, addresses=channels, writer=writer, config_path=config, reader=read
    )

    hour = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)
    for offset in (0, 10, 60, 600, 1800, 3600):
        await recorder.tick(hour + timedelta(seconds=offset))

    line = ["dev/screen/profile"]
    assert asked == [[IMAGE, *line], line, line, line, [IMAGE, *line]]
    assert [sorted(traces) for traces, _ in writer.calls] == [sorted(names) for names in asked]
    assert writer.instants == [
        hour + timedelta(seconds=offset) for offset in (0, 60, 600, 1800, 3600)
    ]
    assert channels.stored[IMAGE].stored_shape == (1, 2)

    # The grid of each channel is the one the seed stores its traces on.
    knobs = SeedKnobs.from_config(yaml.safe_load(config.read_text(encoding="utf-8")))
    assert channels.on_reduced_grid == (IMAGE,)
    assert knobs.waveform_on_reduced_grid(channels.stored[IMAGE])
    assert not knobs.waveform_on_reduced_grid(channels.stored["dev/screen/profile"])
    assert settings.trace_grid_s(True) == knobs.waveform_grid_s == 3600
    assert settings.trace_grid_s() == knobs.tail_cadence_sec == 60


@pytest.mark.parametrize(("target", "stored_shape"), [(6, (2, 3)), (24, (4, 6))])
async def test_an_image_is_recorded_by_its_dimensions_where_the_block_says_so(
    tmp_path: Path, target: int, stored_shape: tuple[int, int]
) -> None:
    """The image is far below the limit. Reduced, or small enough to be
    stored whole, it is read and stored on the hour; the line at every
    instant of the tail cadence, as the seed stores them."""
    _image_view(tmp_path)
    config = _rule_config(
        tmp_path / "config.yml",
        waveform_reduce_images=True,
        waveform_reduced_elements=target,
        waveform_reduced_cadence_sec=3600,
    )
    channels = resolve_channel_addresses(tmp_path, config_path=config)
    asked: list[list[str]] = []

    async def read(addresses):
        waveforms = [a for a in addresses if a != "T:RB"]
        if waveforms:
            asked.append(waveforms)
        values = {"T:RB": 1.0, IMAGE: np.zeros(24), "dev/screen/profile": np.ones(4)}
        return {a: values[a] for a in addresses}

    recorder = Recorder(
        settings=load_settings(config),
        addresses=channels,
        writer=_RuleWriter(),
        config_path=config,
        reader=read,
    )

    hour = datetime(2026, 8, 10, 12, 0, 0, tzinfo=UTC)
    for offset in (0, 60, 1800, 3600):
        await recorder.tick(hour + timedelta(seconds=offset))

    line = ["dev/screen/profile"]
    assert asked == [[IMAGE, *line], line, line, [IMAGE, *line]]
    assert channels.stored[IMAGE].stored_shape == stored_shape
    assert channels.on_reduced_grid == (IMAGE,)


def test_a_channel_set_without_the_grid_slows_the_waveforms_it_reduces() -> None:
    """As a rule from before images were stored by their dimensions answers."""
    from osprey_connectors.simulation.archive import StoredWaveform

    stored = {
        IMAGE: StoredWaveform((4, 6), (2, 2)),
        "dev/screen/profile": StoredWaveform((4,), (1,)),
    }
    channels = ChannelSet(
        ["T:RB", IMAGE, "dev/screen/profile"], [IMAGE, "dev/screen/profile"], stored=stored
    )

    assert channels.on_reduced_grid == (IMAGE,)


async def test_no_read_is_made_at_an_instant_no_waveform_is_due(tmp_path: Path) -> None:
    _addresses(tmp_path, ["T:RB", IMAGE])
    channels_json = [
        view_channel("T:RB", value_type="float"),
        view_channel(IMAGE, value_type="waveform", shape=IMAGE_SHAPE),
    ]
    document = {"schema": VARIABLES_SCHEMA, "code": "demo", "channels": channels_json}
    (tmp_path / "variables.json").write_text(json.dumps(document), encoding="utf-8")
    config = _rule_config(
        tmp_path / "config.yml",
        waveform_max_elements=23,
        waveform_oversize="downsample",
        waveform_reduced_cadence_sec=3600,
    )
    channels = resolve_channel_addresses(tmp_path, config_path=config)
    asked: list[list[str]] = []

    async def read(addresses):
        asked.append(list(addresses))
        return {a: (1.0 if a == "T:RB" else np.zeros(24)) for a in addresses}

    writer = _RuleWriter()
    recorder = Recorder(
        settings=load_settings(config),
        addresses=channels,
        writer=writer,
        config_path=config,
        reader=read,
    )

    await recorder.tick(datetime(2026, 8, 10, 12, 1, 0, tzinfo=UTC))

    assert asked == [["T:RB"]]
    assert writer.calls == []


def test_the_key_that_slowed_every_waveform_stops_the_recorder(tmp_path: Path) -> None:
    _image_view(tmp_path)
    config = tmp_path / "config.yml"
    _write_config(config)
    rendered = yaml.safe_load(config.read_text(encoding="utf-8"))
    rendered["va_archiver"]["waveform_cadence_sec"] = 3600
    config.write_text(yaml.safe_dump(rendered), encoding="utf-8")

    for refused in (
        lambda: load_settings(config),
        lambda: resolve_channel_addresses(tmp_path, config_path=config),
    ):
        with pytest.raises(RecorderConfigError) as excinfo:
            refused()
        assert "waveform_cadence_sec is now" in str(excinfo.value)
        assert "waveform_reduced_cadence_sec" in str(excinfo.value)
        assert "osprey build" in str(excinfo.value)
