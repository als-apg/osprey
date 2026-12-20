"""Live: the kinds of put a served view takes, against a real client.

A view may serve the address of a record's field beside the record, a channel
that carries labels, a channel that carries free text, and a channel that
carries an array. The entrypoint is booted over such a view in a spawned
process, with a put record, and driven by a real ``aioca`` client. Each kind
is put once so that it is taken and once so that it is refused, and each case
asserts three things: what the client was told, what a read shows afterwards,
and what the server's driver was handed, which the put record states. An
array is put over PVAccess as well, by a real ``p4p`` client, because a put of
fewer elements than the array holds is filled where each wire takes it.

What the driver is handed for a text is not the client's choice alone: the
server library converts it to the type the record is served with before the
driver sees it. A label put as a string arrives as its index. A text channel
is served in the form the view states: as a string, which is what a string
record or field is, or, where the view states a length, as a character array.
A string put to a character array would be read as a number, so the form is
never guessed. The cases under :class:`TestWhatTheDriverIsHanded` hold that
conversion still, so a change of it in the library shows here.

The serving stack installs on linux/x86_64 only, so the live classes skip on a
developer's Mac and run in the live venue (``scripts/va/live_ca/gate.py``).
The same kinds against the composite alone, wherever the suite runs, are in
``osprey_connectors_tests/test_put_kinds.py``.

The address set here is disjoint from every other module's, so two servers
alive in one pytest session can never answer for each other's names.
"""

from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing
import os
import time
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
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
MIN_COLLECTED_TESTS = 32

CA_TIMEOUT_S = 30.0
SETTLE_TIMEOUT_S = 60.0
#: How long a spawned entrypoint may take to serve.
STARTUP_TIMEOUT_S = 300.0
#: The period of the served runner's own passes.
TICK_S = 0.2
INSTANCE = "virtual_accelerator"

RECORD = "ZZPL:K:SP"
#: Two field addresses of :data:`RECORD`: a number and a text.
FIELD_NUMBER = f"{RECORD}.HIGH"
FIELD_TEXT = f"{RECORD}.DESC"
#: A field address the view states as not writable.
FIELD_READ_ONLY = f"{RECORD}.RTYP"
MODE = "ZZPL:K:MODE"
TEXT = "ZZPL:K:NOTE"
#: A short text channel no seed states: it starts as the empty text.
BLANK = "ZZPL:K:BLANK"
#: A text channel the view states long: a character array of LONG_SIZE elements.
LONG_TEXT = "ZZPL:K:LONGNOTE"
WAVE = "ZZPL:K:WAVE"

LABELS = ["IDLE", "RUN", "FAULT"]
WAVE_SIZE = 6
LONG_SIZE = 120
#: The bytes of text a short text channel holds.
SHORT_BYTES = 39
BAND = [-10.0, 10.0]

#: The scenario whose activation rebuilds the models.
REBUILD = "zz-pl-rebuild"

#: Every channel's start value, as the seeds state it.
START: dict[str, Any] = {
    RECORD: 2.5,
    FIELD_NUMBER: 9.0,
    FIELD_TEXT: "a setpoint",
    FIELD_READ_ONLY: "ao",
    MODE: "RUN",
    TEXT: "start",
    BLANK: "",
    LONG_TEXT: "a start text longer than a short text channel holds",
    WAVE: [0.5 * index for index in range(WAVE_SIZE)],
}
#: The channels that carry short text, which a client reads as a string.
SHORT_TEXT_CHANNELS = (FIELD_TEXT, FIELD_READ_ONLY, TEXT, BLANK)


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
    """A view of texture channels, one per kind of put; returns the view directory."""
    from osprey_connectors.simulation.view import SCHEMAS

    channels = [
        _channel(RECORD, value_range=BAND),
        _channel(FIELD_NUMBER),
        _channel(FIELD_TEXT, value_type="string"),
        _channel(FIELD_READ_ONLY, value_type="string", writable=False),
        _channel(MODE, value_type="enum", options=LABELS),
        _channel(TEXT, value_type="string"),
        _channel(BLANK, value_type="string"),
        _channel(LONG_TEXT, value_type="string", shape=[LONG_SIZE]),
        _channel(WAVE, value_type="waveform", shape=[WAVE_SIZE]),
    ]
    documents = {
        "served_models.json": {"models": ["texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [],
        },
        "variables.json": {
            "code": "ZZPL",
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
            "behaviours": {name: {"start": value} for name, value in START.items() if name != BLANK}
        },
        "scenarios.json": {"scenarios": [{"name": "nominal"}, {"name": REBUILD}]},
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

    def test_the_view_builds_and_starts_every_channel_at_its_seed(self, tmp_path: Path) -> None:
        from osprey_connectors.simulation.composite import Composite

        composite = Composite(_write_view(tmp_path), model_log=False)

        assert composite.held(list(START)) == START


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

    def __init__(self, env: dict[str, str], state_dir: Path, record: Path) -> None:
        context = multiprocessing.get_context("spawn")
        self._proc = context.Process(target=_serve, args=(env,), daemon=True)
        self._proc.start()
        self.state_dir = state_dir
        self.record = record
        self.pva_port = env["EPICS_PVAS_SERVER_PORT"]

    def alive(self) -> bool:
        return self._proc.is_alive()

    def puts(self) -> list[dict[str, Any]]:
        return read_put_record(self.record)

    def stop(self) -> None:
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
    import aioca

    if address == LONG_TEXT:
        reading = _caget(address, datatype=aioca.DBR_CHAR_STR)
        return None if reading is None else str(reading)
    if address in SHORT_TEXT_CHANNELS or address == MODE:
        reading = _caget(address, datatype=str)
        return None if reading is None else str(reading)
    reading = _caget(address)
    if reading is None:
        return None
    if address == WAVE:
        return [float(item) for item in reading]
    return float(reading)


def _read_all() -> dict[str, Any]:
    return {address: _read(address) for address in START}


def _caput(address: str, value: Any, **kwargs: Any) -> bool:
    """Write with put-completion; whether the client was told the put succeeded."""
    import aioca

    done = _on_ca_loop(
        aioca.caput(address, value, wait=True, timeout=CA_TIMEOUT_S, throw=False, **kwargs)
    )
    return bool(done.ok)


def _caput_chars(address: str, text: str) -> bool:
    """Put ``text`` as a character array, the type a long text channel is served with."""
    import aioca

    return _caput(address, text, datatype=aioca.DBR_CHAR_STR)


@contextmanager
def _pva(served: _Served) -> Iterator[Any]:
    """A PVAccess client of the served entrypoint, closed on leaving."""
    from p4p.client.thread import Context

    # Searched over TCP, straight at this server: a UDP search needs a
    # broadcast path the venue's network namespace may not offer.
    client = Context(
        "pva",
        conf={
            "EPICS_PVA_NAME_SERVERS": f"127.0.0.1:{served.pva_port}",
            "EPICS_PVA_ADDR_LIST": "",
            "EPICS_PVA_AUTO_ADDR_LIST": "NO",
        },
        useenv=False,
        nt=False,
    )
    try:
        yield client
    finally:
        client.close()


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
    root = tmp_path_factory.mktemp("put-kinds")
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
        server = _Served(env, state, record)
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


def _put(served: _Served, address: str, value: Any, **kwargs: Any) -> tuple[bool, list[Any]]:
    """Put once; what the client was told and what the put added to the record."""
    before = len(served.puts())
    told = _caput(address, value, **kwargs)
    return told, served.puts()[before:]


class TestEveryChannelIsServed:
    def test_every_channel_reads_its_start_value(self, at_start: _Served) -> None:  # noqa: ARG002
        assert _read_all() == START


class TestAShortTextWithNoStartValue:
    def test_it_reads_as_an_empty_string_before_any_put(self, at_start: _Served) -> None:
        before = len(at_start.puts())
        reading = _caget(BLANK, datatype=str)

        assert isinstance(reading, str)
        assert str(reading) == ""
        assert len(at_start.puts()) == before

    def test_a_text_of_32_bytes_put_as_a_string_is_held_whole(self, at_start: _Served) -> None:
        token = "unit-07 " * 4
        told, puts = _put(at_start, BLANK, token)

        assert told
        assert [decode_value(put["received"]) for put in puts] == [token], puts
        assert [(put["verdict"], decode_value(put["applied"])) for put in puts] == [
            (ACCEPTED, token)
        ]
        assert _read_all() == {**START, BLANK: token}


class TestAFieldPut:
    def test_a_number_field_holds_its_own_value_and_leaves_the_record(
        self, at_start: _Served
    ) -> None:
        told, puts = _put(at_start, FIELD_NUMBER, 7.5)

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(FIELD_NUMBER, ACCEPTED)]
        assert decode_value(puts[0]["applied"]) == 7.5
        assert _read_all() == {**START, FIELD_NUMBER: 7.5}

    def test_a_text_field_holds_its_own_value_and_leaves_the_record(
        self, at_start: _Served
    ) -> None:
        told, puts = _put(at_start, FIELD_TEXT, "main supply")

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(FIELD_TEXT, ACCEPTED)]
        assert _read_all() == {**START, FIELD_TEXT: "main supply"}

    def test_a_record_put_leaves_its_fields(self, at_start: _Served) -> None:
        told, puts = _put(at_start, RECORD, 4.0)

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(RECORD, ACCEPTED)]
        assert _read_all() == {**START, RECORD: 4.0}

    def test_a_put_to_a_field_stated_not_writable_is_refused(self, at_start: _Served) -> None:
        _told, puts = _put(at_start, FIELD_READ_ONLY, "ai")

        assert [(put["verdict"], put["cause"]) for put in puts] == [(REFUSED, READ_ONLY)]
        assert _read_all() == START

    def test_a_number_field_refuses_a_value_that_is_no_number(self, at_start: _Served) -> None:
        _told, puts = _put(at_start, FIELD_NUMBER, math.nan)

        assert [put["verdict"] for put in puts] == [REFUSED]
        assert "not a valid float" in puts[0]["cause"]
        assert _read_all() == START

    def test_a_field_the_view_does_not_serve_is_no_channel(self, at_start: _Served) -> None:
        before = len(at_start.puts())

        assert _caget(f"{RECORD}.LOW") is None
        assert len(at_start.puts()) == before


def _put_chars(served: _Served, address: str, text: str) -> tuple[bool, list[Any]]:
    """Put ``text`` once as a character array; see :func:`_put`."""
    before = len(served.puts())
    told = _caput_chars(address, text)
    return told, served.puts()[before:]


class TestALabelPut:
    def test_a_label_is_held(self, at_start: _Served) -> None:
        told, puts = _put(at_start, MODE, "FAULT")

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(MODE, ACCEPTED)]
        assert decode_value(puts[0]["applied"]) == "FAULT"
        assert _read_all() == {**START, MODE: "FAULT"}

    def test_an_index_is_held_as_its_label(self, at_start: _Served) -> None:
        told, puts = _put(at_start, MODE, 0)

        assert told
        assert decode_value(puts[0]["applied"]) == "IDLE"
        assert _read_all() == {**START, MODE: "IDLE"}

    def test_a_text_that_is_no_label_is_refused(self, at_start: _Served) -> None:
        # The library looks the text up among the labels and hands the driver
        # nothing when it is none of them.
        told, puts = _put(at_start, MODE, "run")

        assert (told, puts) == (False, [])
        assert _read_all() == START


class TestATextPut:
    @pytest.mark.parametrize("text", ["0.1 second", "abc", "s" * SHORT_BYTES])
    def test_a_text_put_as_a_string_is_held(self, at_start: _Served, text: str) -> None:
        told, puts = _put(at_start, TEXT, text)

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(TEXT, ACCEPTED)]
        assert decode_value(puts[0]["applied"]) == text
        assert _read_all() == {**START, TEXT: text}

    def test_an_empty_text_is_held(self, at_start: _Served) -> None:
        told, puts = _put(at_start, TEXT, "")

        assert (told, [(decode_value(put["received"]), put["verdict"]) for put in puts]) == (
            True,
            [("", ACCEPTED)],
        )
        assert _read_all() == {**START, TEXT: ""}

    def test_a_put_to_a_text_channel_stated_not_writable_is_refused(
        self, at_start: _Served
    ) -> None:
        _told, puts = _put(at_start, FIELD_READ_ONLY, "ai")

        assert [(put["verdict"], put["cause"]) for put in puts] == [(REFUSED, READ_ONLY)]
        assert _read_all() == START

    def test_a_text_too_long_for_a_short_channel_is_never_held_in_part(
        self, at_start: _Served
    ) -> None:
        """No client form carries more than a short channel holds into it.

        A string on the wire is of the short channel's own length, so the
        longer text has to be put as characters, and characters put to a
        string are refused before the driver.
        """
        told, puts = _put_chars(at_start, TEXT, "s" * (SHORT_BYTES + 1))

        assert (told, puts) == (False, [])
        assert _read_all() == START


class TestALongTextPut:
    def test_a_long_text_put_as_characters_is_held(self, at_start: _Served) -> None:
        text = "a text of more bytes than a short text channel holds"
        told, puts = _put_chars(at_start, LONG_TEXT, text)

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(LONG_TEXT, ACCEPTED)]
        assert decode_value(puts[0]["applied"]) == text
        assert _read_all() == {**START, LONG_TEXT: text}

    def test_an_empty_long_text_is_held(self, at_start: _Served) -> None:
        # One terminator and nothing before it: a character array of no
        # element is no put a client can send.
        told, puts = _put(at_start, LONG_TEXT, [0])

        assert (told, [(decode_value(put["received"]), put["verdict"]) for put in puts]) == (
            True,
            [("", ACCEPTED)],
        )
        assert _read_all() == {**START, LONG_TEXT: ""}

    def test_a_text_that_fills_the_array_and_leaves_no_terminator_is_refused(
        self, at_start: _Served
    ) -> None:
        # As with every put the model refuses, only the record shows the refusal.
        _told, puts = _put(at_start, LONG_TEXT, [ord("t")] * LONG_SIZE)

        assert [(put["verdict"], put["applied"]) for put in puts] == [(REFUSED, None)], puts
        assert f"at most {LONG_SIZE - 1} bytes" in puts[0]["cause"]
        assert _read_all() == START


class TestAnArrayPut:
    def test_an_array_is_held_whole(self, at_start: _Served) -> None:
        wave = [1.0, -2.0, 3.5, 0.0, 1e-9, 6.0]

        told, puts = _put(at_start, WAVE, wave)

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(WAVE, ACCEPTED)]
        assert decode_value(puts[0]["received"]) == wave
        assert _read_all() == {**START, WAVE: wave}

    def test_an_array_of_fewer_elements_is_held_with_zeros_after_them(
        self, at_start: _Served
    ) -> None:
        whole = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0]

        told, puts = _put(at_start, WAVE, [1.0, 2.0])

        assert told
        assert [(put["address"], put["verdict"]) for put in puts] == [(WAVE, ACCEPTED)], puts
        assert decode_value(puts[0]["received"]) == [1.0, 2.0]
        assert decode_value(puts[0]["applied"]) == whole
        assert _read_all() == {**START, WAVE: whole}

    def test_one_number_is_held_as_the_first_element(self, at_start: _Served) -> None:
        whole = [7.5, 0.0, 0.0, 0.0, 0.0, 0.0]

        told, puts = _put(at_start, WAVE, 7.5)

        assert told
        assert [put["verdict"] for put in puts] == [ACCEPTED], puts
        assert decode_value(puts[0]["applied"]) == whole
        assert _read_all() == {**START, WAVE: whole}

    def test_an_array_of_fewer_elements_put_over_pvaccess_is_held_the_same(
        self, at_start: _Served
    ) -> None:
        whole = [3.0, -4.0, 0.5, 0.0, 0.0, 0.0]

        with _pva(at_start) as pva:
            pva.put(WAVE, {"value": [3.0, -4.0, 0.5]}, timeout=CA_TIMEOUT_S)
            assert _wait_until(lambda: _read(WAVE) == whole), _read(WAVE)
            held = pva.get(WAVE, timeout=CA_TIMEOUT_S)["value"]

        assert [float(item) for item in held] == whole
        assert _read_all() == {**START, WAVE: whole}

    def test_an_array_of_more_elements_put_over_pvaccess_is_refused_whole(
        self, at_start: _Served
    ) -> None:
        from p4p.client.thread import RemoteError

        with _pva(at_start) as pva, pytest.raises(RemoteError):
            pva.put(WAVE, {"value": [1.0] * (WAVE_SIZE + 1)}, timeout=CA_TIMEOUT_S)

        # refused, and the server serves on: the next put is taken
        assert at_start.alive()
        assert _read_all() == START
        told, _puts = _put(at_start, WAVE, [1.0, 2.0])
        assert told

    def test_an_array_with_an_element_that_is_no_number_is_refused(self, at_start: _Served) -> None:
        _told, puts = _put(at_start, WAVE, [1.0, 2.0, math.nan, 4.0, 5.0, 6.0])

        assert [put["verdict"] for put in puts] == [REFUSED], puts
        assert _read_all() == START


class TestWhatTheDriverIsHanded:
    """The server library's conversion of a text, before the driver sees it."""

    def test_a_label_put_as_a_string(self, at_start: _Served) -> None:
        _told, puts = _put(at_start, MODE, "FAULT")

        assert [decode_value(put["received"]) for put in puts] == [LABELS.index("FAULT")], puts
        assert puts[0]["native_type"] == {"type": "enum", "count": 1}

    def test_a_text_put_as_a_string(self, at_start: _Served) -> None:
        """A string put to a short text channel is handed on as that text.

        Served as a character array, the channel would have the library read
        the string as a number: a text that starts with one would arrive as
        the character of that code, and any other would not arrive.
        """
        _told, puts = _put(at_start, TEXT, "0.1 second")

        assert [decode_value(put["received"]) for put in puts] == ["0.1 second"], puts
        assert puts[0]["native_type"]["type"] == "string"

    def test_a_long_text_put_as_characters(self, at_start: _Served) -> None:
        _told, puts = _put_chars(at_start, LONG_TEXT, "abc")

        assert [decode_value(put["received"]) for put in puts] == ["abc"], puts
        assert puts[0]["native_type"] == {"type": "char", "count": LONG_SIZE}


class TestARebuild:
    def test_a_rebuild_drops_the_held_value_of_every_kind(self, at_start: _Served) -> None:
        wave = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
        assert _caput(FIELD_NUMBER, 7.5)
        assert _caput(FIELD_TEXT, "main supply")
        assert _caput(MODE, "FAULT")
        assert _caput(TEXT, "0.1 second")
        assert _caput_chars(LONG_TEXT, "a long text")
        assert _caput(WAVE, wave)
        assert _read_all() == {
            **START,
            FIELD_NUMBER: 7.5,
            FIELD_TEXT: "main supply",
            MODE: "FAULT",
            TEXT: "0.1 second",
            LONG_TEXT: "a long text",
            WAVE: wave,
        }

        _restart(at_start)

        assert _read_all() == START
        assert _caput(FIELD_NUMBER, 8.5)
        assert _read_all() == {**START, FIELD_NUMBER: 8.5}


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
