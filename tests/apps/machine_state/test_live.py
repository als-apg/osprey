"""The reader of the real machine, driving real connector children.

Two deployments: one whose machines are soft IOCs on loopback, for the values and for which
machine they come from, and one served by a test connector whose channels hang, fail or
take the connector with them. No control system is contacted.
"""

from __future__ import annotations

import asyncio
import math
import os
import signal
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from machine_state_app import live
from machine_state_app.live import LiveReader, LiveReadError
from machine_state_app.shapes import Cell

import osprey_connectors
from osprey_connectors.control_system import ChannelMetadata, ChannelValue
from osprey_connectors.ipc import PooledConnector
from osprey_connectors.types import default_target
from osprey_connectors_tests._paths import TESTS_ROOT
from osprey_connectors_tests._write_fakes import arm_switch
from osprey_connectors_tests.ipc._soft_ioc import SoftIOC
from tests._child_stubs import CHILD_STUBS
from tests._live import async_wait_until
from tests._processes import pid_alive
from tests.facility.served_tree import in_process_config, served_tree

REPO_ROOT = Path(__file__).resolve().parents[3]
_CONNECTORS = "osprey_connectors_tests.ipc._pool_connectors"
#: Its channels misbehave by prefix: SLOW: hangs, GONE: is unreachable, LOST: finds the
#: connector gone, BUG: raises outside the contract and WEDGE: blocks the whole child.
MISBEHAVING = f"{_CONNECTORS}.SlowInProcessConnector"

REAL, STAND_IN = 1.0, 100.0


@pytest.fixture(autouse=True)
def patient(tmp_path, monkeypatch):
    """No ambient deployment, and room for a child to start on a loaded host."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CONFIG_FILE", raising=False)
    monkeypatch.delenv("OSPREY_EXECUTION_MODE", raising=False)
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            str(path)
            for path in (
                CHILD_STUBS,
                REPO_ROOT,
                REPO_ROOT / "src",
                Path(osprey_connectors.__file__).resolve().parents[1],
                TESTS_ROOT,
            )
        ),
    )
    arm_switch(monkeypatch, tmp_path / "agent-data", None, stamp=False)
    monkeypatch.setattr(live, "DEADLINE_S", 150.0)
    monkeypatch.setattr(live, "_START_TIMEOUT_S", 120.0)


@pytest.fixture
def deploy(tmp_path, monkeypatch):
    """Makes this process part of a deployment with the ``control_system`` section given."""

    def write(section: dict) -> None:
        config = tmp_path / "config.yml"
        config.write_text(yaml.safe_dump({"control_system": section}))
        monkeypatch.setenv("OSPREY_CONFIG", str(config))

    return write


@pytest.fixture
async def reader():
    made = LiveReader()
    yield made
    await made.close()


def _child(reader: LiveReader) -> int:
    """The process id of the reader's one child."""
    assert reader._pool is not None
    (pid,) = reader._pool.pids().values()
    return pid


# --- a machine of soft IOCs ---------------------------------------------------


def _epics(port: int, roles: tuple[str, ...] = ("read_only", "write_access")) -> dict:
    gateway = {"address": "127.0.0.1", "port": port, "use_name_server": False}
    return {"timeout_s": 5.0, "gateways": {role: dict(gateway) for role in roles}}


def _numbers(prefix: str, count: int, seed: float) -> str:
    return "".join(
        f'record(ao, "{prefix}:{i}") {{ field(VAL, "{seed + i}") field(PINI, "YES") }}\n'
        for i in range(count)
    )


async def test_every_kind_of_value_as_the_machine_gives_it(tmp_path, deploy, reader):
    p = f"IOC{uuid.uuid4().hex[:8].upper()}"
    ioc = SoftIOC(
        tmp_path,
        "machine",
        records=_numbers(p, 600, REAL)
        + f'record(longout, "{p}:COUNT") {{ field(VAL, "5000000") field(PINI, "YES") }}\n'
        + f'record(stringout, "{p}:TEXT") {{ field(VAL, "ramping") field(PINI, "YES") }}\n'
        + f'record(bo, "{p}:SWITCH") {{ field(ZNAM, "Off") field(ONAM, "On") field(VAL, "1")'
        + ' field(PINI, "YES") }\n'
        + f'record(calc, "{p}:NAN") {{ field(CALC, "0/0") field(PINI, "YES") }}\n'
        + f'record(waveform, "{p}:ARRAY") {{ field(FTVL, "DOUBLE") field(NELM, "4")'
        + ' field(PINI, "YES") }\n'
        + f'record(ai, "{p}:HIGH") {{ field(VAL, "9") field(HIHI, "5") field(HHSV, "MAJOR")'
        + ' field(UDFS, "NO_ALARM") field(PINI, "YES") }\n',
    )
    try:
        deploy({"type": "epics", "writes": "never", "connector": {"epics": _epics(ioc.port)}})
        listed = [f"{p}:{i}" for i in range(600)]
        others = [f"{p}:{x}" for x in ("COUNT", "TEXT", "SWITCH", "NAN", "ARRAY", "HIGH", "NONE")]
        cells = await reader.read([*listed, *others])
        again = await reader.read([f"{p}:COUNT"])
    finally:
        ioc.stop()

    assert list(cells) == [*listed, *others]
    assert [cells[address].value for address in listed] == [REAL + i for i in range(600)]
    count, text, switch, nan, array, high, none = (cells[address] for address in others)
    assert (count.value, type(count.value)) == (5000000, int)
    assert (text.value, text.label) == ("ramping", None)
    assert (switch.value, switch.label) == (1, "On")
    assert (nan.value, nan.missing) == (array.value, array.missing) == (None, "not_a_value")
    assert (high.value, high.severity) == (9.0, 2)
    assert count.severity == 0
    assert none == Cell(missing="no_answer")
    # The time is the sample's own, not the read's: a later read gives the same one.
    assert count.at is not None
    assert again == {f"{p}:COUNT": count}


async def test_the_values_are_the_real_machines_where_another_is_the_default(
    tmp_path, deploy, reader, monkeypatch
):
    """The container of such a deployment is handed the stand-in's Channel Access settings."""
    p = f"IOC{uuid.uuid4().hex[:8].upper()}"
    machine = SoftIOC(tmp_path, "machine", p, REAL)
    try:
        stand_in = SoftIOC(tmp_path, "standin", p, STAND_IN)
        try:
            section = {
                "type": "standin",
                "writes": "never",
                "connector": {"epics": _epics(machine.port), "standin": _epics(stand_in.port)},
            }
            assert default_target(section) == "standin"
            deploy(section)
            monkeypatch.setenv("EPICS_CA_NAME_SERVERS", f"127.0.0.1:{stand_in.port}")
            monkeypatch.setenv("EPICS_CA_ADDR_LIST", f"127.0.0.1:{stand_in.port}")
            monkeypatch.setenv("EPICS_CA_AUTO_ADDR_LIST", "NO")

            cells = await reader.read([f"{p}:SP", f"{p}:RB"])

            assert [cell.value for cell in cells.values()] == [REAL, REAL]
            assert reader._pool is not None
            assert list(reader._pool.pids()) == [("live", "readonly")]
        finally:
            stand_in.stop()
    finally:
        machine.stop()


async def test_the_real_machine_without_a_read_gateway_is_not_read(deploy, reader):
    """A reader never takes the gateway that writes."""
    deploy(
        {"type": "epics", "writes": "never", "connector": {"epics": _epics(1, ("write_access",))}}
    )

    with pytest.raises(LiveReadError, match="could not be read: .*gateway"):
        await reader.read(["SR:A"])


# --- a connector that misbehaves ----------------------------------------------


@pytest.fixture(scope="module")
def view(tmp_path_factory):
    addresses = ("SR:A", "SR:B", "SLOW:X", "GONE:X", "GONE:Y", "LOST:X", "BUG:X", "WEDGE:X")
    return served_tree(tmp_path_factory.mktemp("live_served"), addresses)


@pytest.fixture
def misbehaving(deploy, view):
    """A deployment whose real machine is served by one of the test connectors."""

    def write(connector: str = MISBEHAVING) -> None:
        block = in_process_config(view, response_delay_ms=1)
        deploy({"type": connector, "writes": "never", "connector": {connector: block}})

    write()
    return write


@pytest.fixture
def answered(monkeypatch):
    """The channels that have answered so far, in order."""
    record: list[str] = []
    real = PooledConnector.read_channel

    async def noting(self, address, timeout=None):
        value = await real(self, address, timeout)
        record.append(address)
        return value

    monkeypatch.setattr(PooledConnector, "read_channel", noting)
    return record


@pytest.mark.usefixtures("misbehaving")
async def test_a_channel_that_fails_or_hangs_leaves_the_others_alone(reader, monkeypatch, caplog):
    monkeypatch.setattr(live, "_CHANNEL_TIMEOUT_S", 3.0)
    failing = ("SLOW:X", "GONE:X", "BUG:X")

    cells = await asyncio.wait_for(reader.read(["SR:A", *failing, "SR:B"]), 100.0)

    assert [cells[address] for address in failing] == [Cell(missing="no_answer")] * 3
    assert all(isinstance(cells[address].value, float) for address in ("SR:A", "SR:B"))
    # Each failure is in the log, where the answer has one word for all of them.
    (line,) = [r.getMessage() for r in caplog.records if r.name == live.__name__]
    assert line.startswith("3 of 5 channels") and "GONE:X is unreachable" in line


@pytest.mark.usefixtures("misbehaving")
async def test_a_lost_connector_fails_the_read_and_the_next_one_gets_another(reader):
    await reader.read(["SR:A"])
    first = _child(reader)

    with pytest.raises(LiveReadError, match="could not be read: .*transport is gone"):
        await reader.read(["SR:A", "SR:B", "LOST:X"])

    assert not pid_alive(first)
    assert (await reader.read(["SR:A"]))["SR:A"].missing is None
    assert _child(reader) != first


@pytest.mark.usefixtures("misbehaving")
async def test_a_child_killed_in_the_middle_of_a_save_gives_nothing_to_save(reader, answered):
    saved = []

    async def save() -> None:
        saved.append(await reader.read(["SR:A", "SR:B", "SLOW:X"]))

    saving = asyncio.create_task(save())
    await async_wait_until(lambda: len(answered) == 2, timeout=120.0, what="two answers")
    killed = _child(reader)
    os.kill(killed, signal.SIGKILL)

    with pytest.raises(LiveReadError, match="could not be read: .* was lost"):
        await asyncio.wait_for(saving, 10.0)
    assert saved == []
    assert (await reader.read(["SR:A"]))["SR:A"].missing is None
    assert _child(reader) != killed


@pytest.mark.usefixtures("misbehaving")
async def test_a_child_that_stops_answering_is_a_lost_connector(reader, monkeypatch):
    """It also reads as a timeout, which must not turn its channels into missing ones."""
    monkeypatch.setattr(live, "_CHANNEL_TIMEOUT_S", 1.0)
    monkeypatch.setattr(live, "_PING_TIMEOUT_S", 0.5)

    with pytest.raises(LiveReadError, match="could not be read: .* did not answer"):
        await reader.read(["SR:A", "WEDGE:X"])


@pytest.mark.usefixtures("misbehaving")
async def test_no_answer_at_all_is_one_failure_with_its_reason(reader):
    with pytest.raises(LiveReadError, match="None of the 2 channels answered: .*GONE:X is unr"):
        await reader.read(["GONE:X", "GONE:Y"])


@pytest.mark.parametrize(
    ("connector", "reason"),
    [
        ("FailingConnector", "the gateway refused the connection"),
        ("TimingOutConnector", "the gateway did not answer in time"),
        ("ExitingConnector", "exited before answering"),
    ],
)
async def test_a_connector_that_does_not_start_is_the_reason(
    misbehaving, reader, connector, reason
):
    misbehaving(f"{_CONNECTORS}.{connector}")

    with pytest.raises(LiveReadError, match=reason):
        await reader.read(["SR:A"])


async def test_the_deadline_covers_the_start_of_the_child(misbehaving, reader, monkeypatch):
    misbehaving(f"{_CONNECTORS}.HangingConnector")
    monkeypatch.setattr(live, "DEADLINE_S", 1.0)

    with pytest.raises(LiveReadError, match="could not be read within 1 s"):
        await asyncio.wait_for(reader.read(["SR:A"]), 30.0)

    assert reader._pool is not None and reader._pool.pids() == {}


async def test_a_deployment_without_a_configuration_says_so(tmp_path, reader, monkeypatch):
    monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "absent.yml"))

    with pytest.raises(LiveReadError, match="absent.yml"):
        await reader.read(["SR:A"])


# --- the bounds and the normal form -------------------------------------------


def test_the_slowest_start_and_a_child_that_then_hangs_fit_the_deadline(monkeypatch):
    monkeypatch.undo()  # the bounds as shipped, not this module's patient ones

    assert live.DEADLINE_S == 25.0
    parts = (live._START_TIMEOUT_S, live._CHANNEL_TIMEOUT_S, live._PING_TIMEOUT_S)
    assert sum(parts) + live._STOP_GRACE_S < live.DEADLINE_S


AT = datetime(2027, 1, 5, 8, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("raw", "value", "missing"),
    [
        (True, 1, None),
        (False, 0, None),
        (7, 7, None),
        (np.int32(7), 7, None),
        (0.1, 0.1, None),
        (np.float32(0.5), 0.5, None),
        ("", "", None),
        (math.nan, None, "not_a_value"),
        (-math.inf, None, "not_a_value"),
        (np.float32(math.nan), None, "not_a_value"),
        (np.array([1.0]), None, "not_a_value"),
        ([1.0, 2.0], None, "not_a_value"),
    ],
)
def test_the_normal_form_of_a_value(raw, value, missing):
    cell = live._cell(ChannelValue(raw, AT, ChannelMetadata(alarm_severity=1)))

    assert cell == Cell(value=value, missing=missing, at=AT, severity=1)
    assert type(cell.value) is type(value)


def test_an_answer_without_a_value_is_no_answer():
    assert live._cell(ChannelValue(None, AT)) == Cell(missing="no_answer")
