"""Live: a record's value field name is the record, on both transports.

In Channel Access ``<record>.VAL`` is the record itself. A view states the
record once, and the served virtual accelerator answers under both names with
one channel: a read, a put, a monitor and the alarm state under either name
are the record's, the put record states the record, and a record withheld as
``unreachable`` answers under neither. PVAccess provides the same channel under
both names.

The entrypoint is booted over a stub view in a spawned process, with a put
record, and driven by a real ``aioca`` client and a real PVAccess client. The
serving stack installs on linux/x86_64 only, so the live classes skip on a
developer's Mac and run in the live venue (``scripts/va/live_ca/gate.py``).
The rule of the name table alone, wherever the suite runs, is in
``tests/va/test_record_names.py``.

The address set here is disjoint from every other module's, so two servers
alive in one pytest session can never answer for each other's names.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import multiprocessing
import os
import time
from collections.abc import Coroutine, Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey.services.virtual_accelerator.serving.put_record import (
    ACCEPTED,
    READ_ONLY,
    REFUSED,
    decode_value,
    read_put_record,
)
from osprey_connectors_tests._harness._ports import hold_ports, reserved_ports
from tests.va._collection import assert_module_collected

#: Whether this is the pytest process rather than a server it spawns.
_IN_PYTEST = multiprocessing.parent_process() is None

# The Channel Access port of this module's server, held for the process; the
# server and CAS ports are equal, because a search reply carries the server's
# own port.
CA_PORT = str(hold_ports(1)[0]) if _IN_PYTEST else "0"
# What this module's client searches with. Handed to CaLoop.point_at just
# before the first CA call, never written at import (see
# tests/va/test_apply_fault.py).
CA_CLIENT_ENV: dict[str, str | None] = {
    "EPICS_CA_ADDR_LIST": f"127.0.0.1:{CA_PORT}",
    "EPICS_CA_AUTO_ADDR_LIST": "NO",
    "EPICS_CA_SERVER_PORT": CA_PORT,
    "EPICS_CA_NAME_SERVERS": None,
}
# import-time required because libca reads the repeater port when the first CA
# context in the process is created, which may be another module's, before any
# of this module's fixtures run; point_at does not carry it. The port is held
# for the process unless the environment pins one.
if _IN_PYTEST and "EPICS_CA_REPEATER_PORT" not in os.environ:
    os.environ["EPICS_CA_REPEATER_PORT"] = str(hold_ports(1)[0])

#: Floor for this module's own test count.
MIN_COLLECTED_TESTS = 21

CA_TIMEOUT_S = 30.0
SETTLE_TIMEOUT_S = 60.0
#: How long a spawned entrypoint may take to serve.
STARTUP_TIMEOUT_S = 300.0
#: The period of the served runner's own passes.
TICK_S = 0.2
INSTANCE = "virtual_accelerator"
#: A short read: a withheld channel answers nothing, so a read of it runs to its deadline.
SHORT_READ_S = 2.0
#: How long a held CA client may take to find a restarted IOC's channel again.
RESTART_TIMEOUT_S = 120.0

VAL = ".VAL"
RECORD = "ZZVF:K:SP"
#: Another field of :data:`RECORD`, which the view states as a channel of its own.
FIELD_TEXT = f"{RECORD}.DESC"
TEXT = "ZZVF:K:NOTE"
#: A record the view states as not writable.
LOCKED = "ZZVF:K:LOCKED"
#: A record whose value field name no case names before the stop, so the
#: client that asks for it then was never connected to it.
SPARE = "ZZVF:K:SPARE"
BAND = [-10.0, 10.0]

#: The scenario whose activation rebuilds the models.
REBUILD = "zz-vf-rebuild"
#: The scenario that makes :data:`RECORD` read as disconnected, which carries an alarm.
LOST = "zz-vf-lost"
#: The scenario that makes :data:`RECORD` and :data:`SPARE` unreachable.
STOPPED = "zz-vf-unreachable"
#: The alarm severity of a reading with no valid value.
INVALID = 3

#: Every channel's start value, as the seeds state it.
START: dict[str, Any] = {
    RECORD: 2.5,
    FIELD_TEXT: "a setpoint",
    TEXT: "start",
    LOCKED: 1.0,
    SPARE: 0.5,
}
TEXT_CHANNELS = (FIELD_TEXT, TEXT)


def _channel(address: str, *, writable: bool = True, **fields: Any) -> dict[str, Any]:
    return {
        "address": address,
        "role": "setpoint",
        "pair": None,
        "value_type": fields.pop("value_type", "float"),
        "unit": None,
        "description": None,
        "writable": writable,
        "value_range": fields.pop("value_range", None),
        "owner": "texture",
        "on": None,
        **fields,
    }


def _write_view(data_dir: Path) -> Path:
    """A view of texture channels that states each record once; returns the view directory."""
    from osprey_connectors.simulation.view import SCHEMAS

    channels = [
        _channel(RECORD, value_range=BAND),
        _channel(FIELD_TEXT, value_type="string"),
        _channel(TEXT, value_type="string"),
        _channel(LOCKED, writable=False),
        _channel(SPARE),
    ]
    documents = {
        "served_models.json": {"models": ["texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [],
        },
        "variables.json": {
            "code": "ZZVF",
            "models": [
                {
                    "name": "texture",
                    "engine": "texture",
                    "served": True,
                    "deck": None,
                    "settings": {},
                    "wiring": [],
                }
            ],
            "channels": sorted(channels, key=lambda channel: channel["address"]),
        },
        "behaviours.json": {
            "behaviours": {name: {"start": value} for name, value in START.items()}
        },
        "scenarios.json": {
            "scenarios": [
                {"name": "nominal"},
                {"name": REBUILD},
                {"name": LOST, "channel_faults": {RECORD: "disconnected"}},
                {"name": STOPPED, "channel_faults": {RECORD: "unreachable", SPARE: "unreachable"}},
            ]
        },
    }
    view = data_dir / "simulator"
    view.mkdir(parents=True)
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": SCHEMAS[name], **document}), encoding="utf-8"
        )
    return view


def _activate(state_dir: Path, *names: str) -> None:
    """Write the active set, moving the file's modification time forward."""
    path = state_dir / "active_scenarios"
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text("".join(f"{name}\n" for name in ("nominal", *names)), encoding="utf-8")
    stamp = max(before + 1_000_000, path.stat().st_mtime_ns)
    os.utime(path, ns=(stamp, stamp))


class TestTheViewInProcess:
    """The stub view is one the composite serves, wherever the suite runs."""

    def test_the_view_builds_and_states_no_value_field_name(self, tmp_path: Path) -> None:
        from osprey_connectors.simulation.composite import Composite

        composite = Composite(_write_view(tmp_path), model_log=False)

        assert composite.held(list(START)) == START
        assert not [name for name in START if name.endswith(VAL)]


# =============================================================================
# Over the wire
# =============================================================================


def _serve(env: dict[str, str]) -> None:
    """Server process: boot the entrypoint over the stub view."""
    os.environ.update(env)
    from osprey.services.virtual_accelerator import entrypoint

    entrypoint.main()


class _Served:
    """The spawned entrypoint, its state directory and its put record file."""

    def __init__(self, env: dict[str, str], state_dir: Path, record: Path, pvas_port: int) -> None:
        context = multiprocessing.get_context("spawn")
        self._proc = context.Process(target=_serve, args=(env,), daemon=True)
        self._proc.start()
        self.state_dir = state_dir
        self.record = record
        self._pvas_port = pvas_port
        self._pva: Any = None

    @property
    def pva(self) -> Any:
        """The PVAccess client, made at its first use.

        Not before the CA client's first channel: a PVAccess client made
        first leaves the CA client's first channel creation blocked.
        """
        if self._pva is None:
            from p4p.client.thread import Context

            # Searched over TCP, straight at this server.
            self._pva = Context(
                "pva",
                conf={
                    "EPICS_PVA_NAME_SERVERS": f"127.0.0.1:{self._pvas_port}",
                    "EPICS_PVA_ADDR_LIST": "",
                    "EPICS_PVA_AUTO_ADDR_LIST": "NO",
                },
                useenv=False,
                nt=False,
            )
        return self._pva

    def alive(self) -> bool:
        return self._proc.is_alive()

    def puts(self) -> list[dict[str, Any]]:
        return read_put_record(self.record)

    def stop(self) -> None:
        if self._pva is not None:
            self._pva.close()
        self._proc.kill()
        self._proc.join(timeout=10)


def _on_ca_loop(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run one aioca coroutine on the process's CA loop; block for its result."""
    from osprey_connectors.control_system._ca_loop import get_ca_loop

    return get_ca_loop().run_sync(coro, timeout=CA_TIMEOUT_S + 5.0)


def _caget(address: str, **kwargs: Any) -> Any:
    """Read one value over the wire, or ``None`` if none arrived."""
    import aioca

    reading = _on_ca_loop(aioca.caget(address, timeout=2.0, throw=False, **kwargs))
    return None if isinstance(reading, aioca.CANothing) else reading


def _read(address: str) -> Any:
    """What ``address`` holds, read over the wire in the shape :data:`START` states it."""
    text = address.removesuffix(VAL) in TEXT_CHANNELS
    reading = _caget(address, datatype=str) if text else _caget(address)
    if reading is None:
        return None
    return str(reading) if text else float(reading)


def _read_all() -> dict[str, Any]:
    return {address: _read(address) for address in START}


def _severity(address: str) -> tuple[float, int] | None:
    """One read over CA with its alarm: value and severity, or ``None`` if none arrived."""
    import aioca

    reading = _on_ca_loop(aioca.caget(address, format=aioca.FORMAT_TIME, timeout=2.0, throw=False))
    return (float(reading), int(reading.severity)) if reading.ok else None


def _caput(address: str, value: Any, *, wait: bool = True) -> bool:
    """Write over CA; with ``wait``, whether the client was told the put succeeded."""
    import aioca

    done = _on_ca_loop(aioca.caput(address, value, wait=wait, timeout=CA_TIMEOUT_S, throw=False))
    return bool(done.ok)


def _connects(address: str, timeout: float = SHORT_READ_S) -> bool:
    """Whether ``address`` connects over CA within ``timeout``."""
    import aioca

    return bool(_on_ca_loop(aioca.connect(address, timeout=timeout, throw=False)).ok)


def _answers(address: str) -> bool:
    """Whether one short CA read of ``address`` on the held client answers."""
    import aioca

    return bool(_on_ca_loop(aioca.caget(address, timeout=SHORT_READ_S, throw=False)).ok)


def _pva(served: _Served, address: str) -> tuple[float, int]:
    """One read over PVA: value and severity."""
    value = served.pva.get(address, timeout=CA_TIMEOUT_S)
    return float(value["value"]), int(value["alarm.severity"])


def _pva_try(served: _Served, address: str) -> str:
    """``answered``, or the class of what one short PVA read of ``address`` raised."""
    try:
        served.pva.get(address, timeout=SHORT_READ_S)
    except Exception as exc:
        return type(exc).__name__
    return "answered"


@contextlib.contextmanager
def _monitor(address: str) -> Iterator[list[float]]:
    """Subscribe to ``address``; yield the list every later update lands in.

    Opened on the CA loop, because aioca binds a monitor to the loop it is
    opened on, and closed there in a ``finally``. The first update is the
    value at connection; it is kept out of the yielded list.
    """
    import aioca

    from osprey_connectors.control_system._ca_loop import get_ca_loop

    connected: list[float] = []
    seen: list[float] = []

    def on_update(value: float) -> None:
        (seen if connected else connected).append(float(value))

    async def subscribe() -> Any:
        return aioca.camonitor(address, on_update)

    subscription = _on_ca_loop(subscribe())
    try:
        assert _wait_until(lambda: connected, timeout=CA_TIMEOUT_S), (
            f"the monitor on {address} never connected"
        )
        yield seen
    finally:
        get_ca_loop().call_soon(subscription.close)


def _wait_until(predicate: Any, *, timeout: float = SETTLE_TIMEOUT_S) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.05)
    return predicate()


@pytest.fixture(scope="module")
def ca_client() -> None:
    """Point the process's CA client at this module's server, or skip without a server stack."""
    # Found, never imported: the server library's extension bundles its own
    # EPICS base, and loaded beside the client's libca it drops the client on
    # every write. The server runs in a spawned process alone.
    if importlib.util.find_spec("pcaspy") is None:
        pytest.skip(
            "the live Channel Access venue needs pcaspy, which has no loadable "
            "macOS arm64 wheel; run this suite in a linux container or on CI"
        )
    from osprey_connectors.control_system._ca_loop import get_ca_loop

    _on_ca_loop(get_ca_loop().point_at(CA_CLIENT_ENV))


@pytest.fixture(scope="module")
def served(
    ca_client: None,  # noqa: ARG001 - points the client first
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[_Served]:
    """The entrypoint serving the view, with a put record."""
    root = tmp_path_factory.mktemp("value-field")
    _write_view(root / "data")
    state = root / "state"
    state.mkdir()
    _activate(state)
    record = root / "puts.jsonl"
    with reserved_ports(2) as (pvas_port, pvas_broadcast_port):
        env = {
            "VA_DATA_DIR": str(root / "data"),
            "VA_STATE_DIR": str(state),
            "VA_INSTANCE": INSTANCE,
            "VA_POLL_INTERVAL_S": str(TICK_S),
            "VA_PUT_RECORD": str(record),
            "EPICS_PVAS_SERVER_PORT": str(pvas_port),
            "EPICS_PVAS_BROADCAST_PORT": str(pvas_broadcast_port),
            "EPICS_PVAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_PVAS_BEACON_ADDR_LIST": "127.0.0.1",
            "EPICS_CA_SERVER_PORT": CA_PORT,
            "EPICS_CAS_SERVER_PORT": CA_PORT,
            "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1",
        }
        server = _Served(env, state, record, pvas_port)
        try:
            deadline = time.monotonic() + STARTUP_TIMEOUT_S
            while _caget(RECORD) is None:
                if not server.alive():
                    pytest.fail("the entrypoint exited before it served")
                if time.monotonic() > deadline:
                    pytest.fail("the entrypoint never served")
            yield server
        finally:
            server.stop()


@pytest.fixture
def at_start(served: _Served) -> Iterator[_Served]:
    """The server with every channel at its start value, before and after the case."""
    _restart(served)
    yield served
    _activate(served.state_dir)


def _restart(served: _Served) -> None:
    """Rebuild the models, which drops every held value, and wait for the start values."""
    active = (served.state_dir / "active_scenarios").read_text(encoding="utf-8")
    _activate(served.state_dir, *(() if REBUILD in active else (REBUILD,)))
    assert _wait_until(lambda: _read_all() == START), _read_all()


def _put(served: _Served, address: str, value: Any, *, wait: bool = True) -> tuple[bool, list[Any]]:
    """Put once; what the client was told and what the put added to the record."""
    before = len(served.puts())
    told = _caput(address, value, wait=wait)
    if not wait:
        _wait_until(lambda: [p for p in served.puts()[before:] if p.get("verdict")])
    return told, served.puts()[before:]


class TestARead:
    def test_the_value_field_name_reads_the_record(self, at_start: _Served) -> None:  # noqa: ARG002
        assert _read(RECORD + VAL) == START[RECORD]
        assert _read(TEXT + VAL) == START[TEXT]
        assert _read(LOCKED + VAL) == START[LOCKED]

    def test_a_read_is_no_put(self, at_start: _Served) -> None:
        before = len(at_start.puts())
        _read(RECORD + VAL)
        assert len(at_start.puts()) == before

    def test_a_name_of_no_record_is_no_channel(self, at_start: _Served) -> None:  # noqa: ARG002
        assert not _connects("ZZVF:K:NONE" + VAL)
        assert not _connects(RECORD + VAL + VAL)
        assert not _connects(RECORD + ".val")

    def test_another_field_stays_a_channel_of_its_own(self, at_start: _Served) -> None:
        told, puts = _put(at_start, RECORD + VAL, 4.0)

        assert told
        assert [put["address"] for put in puts] == [RECORD]
        assert _read(FIELD_TEXT) == START[FIELD_TEXT]
        assert _read_all() == {**START, RECORD: 4.0}


class TestAPut:
    def test_a_put_with_wait_to_the_value_field_name_is_a_put_to_the_record(
        self, at_start: _Served
    ) -> None:
        told, puts = _put(at_start, RECORD + VAL, 7.5)

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(RECORD, ACCEPTED)]
        assert decode_value(puts[0]["applied"]) == 7.5
        assert _read(RECORD) == 7.5
        assert _read(RECORD + VAL) == 7.5
        assert _read_all() == {**START, RECORD: 7.5}

    def test_a_put_without_wait_to_the_value_field_name_is_a_put_to_the_record(
        self, at_start: _Served
    ) -> None:
        _told, puts = _put(at_start, RECORD + VAL, -3.25, wait=False)

        assert [(put["address"], put["verdict"]) for put in puts] == [(RECORD, ACCEPTED)]
        assert _wait_until(lambda: _read(RECORD) == -3.25), _read(RECORD)
        assert _read(RECORD + VAL) == -3.25

    def test_a_put_to_the_record_shows_under_the_value_field_name(self, at_start: _Served) -> None:
        told, puts = _put(at_start, RECORD, 1.25)

        assert told
        assert [put["address"] for put in puts] == [RECORD]
        assert _read(RECORD + VAL) == 1.25

    def test_a_text_put_to_the_value_field_name_is_held_by_the_record(
        self, at_start: _Served
    ) -> None:
        told, puts = _put(at_start, TEXT + VAL, "unit seven")

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(TEXT, ACCEPTED)]
        assert decode_value(puts[0]["applied"]) == "unit seven"
        assert _read(TEXT) == "unit seven"
        assert _read(TEXT + VAL) == "unit seven"

    def test_one_put_is_one_entry_of_the_record(self, at_start: _Served) -> None:
        _told, first = _put(at_start, RECORD + VAL, 5.0)
        _told, second = _put(at_start, RECORD, 6.0)

        assert [put["address"] for put in first + second] == [RECORD, RECORD]
        assert [decode_value(put["applied"]) for put in first + second] == [5.0, 6.0]


class TestARefusedPut:
    def test_a_put_to_the_value_field_name_of_a_record_stated_not_writable_is_refused(
        self, at_start: _Served
    ) -> None:
        _told, puts = _put(at_start, LOCKED + VAL, 9.0)

        assert [(put["address"], put["verdict"], put["cause"]) for put in puts] == [
            (LOCKED, REFUSED, READ_ONLY)
        ]
        assert _read(LOCKED + VAL) == START[LOCKED]
        assert _read_all() == START

    def test_a_value_that_is_no_number_is_refused_under_the_value_field_name(
        self, at_start: _Served
    ) -> None:
        _told, puts = _put(at_start, RECORD + VAL, math.nan)

        assert [(put["address"], put["verdict"]) for put in puts] == [(RECORD, REFUSED)]
        assert _read_all() == START


class TestAMonitor:
    def test_a_put_under_either_name_reaches_the_monitors_on_both(self, at_start: _Served) -> None:  # noqa: ARG002
        with _monitor(RECORD) as on_record, _monitor(RECORD + VAL) as on_field:
            assert _caput(RECORD + VAL, 3.5)
            assert _wait_until(lambda: 3.5 in on_record and 3.5 in on_field), (
                on_record,
                on_field,
            )
            assert _caput(RECORD, -1.5)
            assert _wait_until(lambda: -1.5 in on_record and -1.5 in on_field), (
                on_record,
                on_field,
            )
            # One channel: both monitors were handed the same updates.
            assert [v for v in on_field if v in (3.5, -1.5)] == [
                v for v in on_record if v in (3.5, -1.5)
            ]


class TestAnAlarm:
    def test_the_alarm_state_under_the_value_field_name_is_the_records(
        self, at_start: _Served
    ) -> None:
        assert _severity(RECORD + VAL) == (START[RECORD], 0)
        _activate(at_start.state_dir, LOST)
        try:
            assert _wait_until(
                lambda: (s := _severity(RECORD + VAL)) is not None and s[1] == INVALID
            ), _severity(RECORD + VAL)
            assert _severity(RECORD + VAL) == _severity(RECORD)
        finally:
            _activate(at_start.state_dir)
        assert _wait_until(lambda: (s := _severity(RECORD + VAL)) is not None and s[1] == 0)


class TestPvAccess:
    def test_a_read_under_the_value_field_name_is_the_record(self, at_start: _Served) -> None:
        # The alarm of an earlier case clears on this transport a moment after it
        # clears on Channel Access.
        assert _wait_until(lambda: _pva(at_start, RECORD) == (START[RECORD], 0)), _pva(
            at_start, RECORD
        )
        assert _pva(at_start, RECORD + VAL) == (START[RECORD], 0)

    def test_a_put_under_the_value_field_name_is_a_put_to_the_record(
        self, at_start: _Served
    ) -> None:
        at_start.pva.put(RECORD + VAL, 8.5, timeout=CA_TIMEOUT_S)

        assert _wait_until(lambda: _pva(at_start, RECORD)[0] == 8.5), _pva(at_start, RECORD)
        assert _pva(at_start, RECORD + VAL)[0] == 8.5
        assert _read(RECORD) == 8.5
        assert _read(RECORD + VAL) == 8.5

    def test_a_put_over_channel_access_shows_under_both_names(self, at_start: _Served) -> None:
        assert _caput(RECORD + VAL, 2.0)

        assert _wait_until(lambda: _pva(at_start, RECORD + VAL)[0] == 2.0)
        assert _pva(at_start, RECORD)[0] == 2.0

    def test_the_alarm_state_under_the_value_field_name_is_the_records(
        self, at_start: _Served
    ) -> None:
        _activate(at_start.state_dir, LOST)
        try:
            assert _wait_until(lambda: _pva(at_start, RECORD + VAL)[1] == INVALID)
            assert _pva(at_start, RECORD)[1] == INVALID
        finally:
            _activate(at_start.state_dir)

    def test_a_name_of_no_record_is_no_channel(self, at_start: _Served) -> None:
        assert _pva_try(at_start, "ZZVF:K:NONE" + VAL) == "TimeoutError"


class TestAnUnreachableRecord:
    """Last in the module: a held client finds a reachable-again channel on its own backoff."""

    def test_an_unreachable_record_answers_under_neither_name_then_under_both_again(
        self, at_start: _Served
    ) -> None:
        held = (RECORD, RECORD + VAL)
        for address in held:
            assert _connects(address, CA_TIMEOUT_S), f"{address} did not answer before the stop"
            assert _answers(address)
            assert _pva_try(at_start, address) == "answered"
        _activate(at_start.state_dir, STOPPED)
        try:
            for address in held:
                assert _wait_until(lambda a=address: not _answers(a)), (
                    f"{address} still answers on the held client"
                )
                # The two servers withdraw a record each in its own moment, so
                # PVA is waited on as CA was, not read once the instant CA is gone.
                assert _wait_until(lambda a=address: _pva_try(at_start, a) == "TimeoutError"), (
                    f"{address} still answers over PVA"
                )
            # A client that was never connected to the name finds nothing either.
            assert not _connects(SPARE + VAL)
            assert at_start.alive()
        finally:
            _activate(at_start.state_dir)
        for address in (*held, SPARE + VAL):
            assert _wait_until(lambda a=address: _answers(a), timeout=RESTART_TIMEOUT_S), (
                f"{address} never answered again"
            )
            assert _wait_until(lambda a=address: _pva_try(at_start, a) == "answered")
        assert _read(RECORD + VAL) == _read(RECORD) == START[RECORD]


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
