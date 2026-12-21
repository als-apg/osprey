"""Live: the put record of a served virtual accelerator, against real clients.

The entrypoint is booted over a stub view in a spawned process with
``VA_PUT_RECORD`` naming a file, and driven by a real ``aioca`` client in the
pytest process and a second one in a process of its own. What is asserted is
the file: every put the server received is in it in arrival order, with the
value received, the value applied and the verdict, and a refused put is there
as a refusal although its client was told the put succeeded.

A second server, booted without the variable, shows the default: no file, and
the same answers on the wire.

The serving stack installs on linux/x86_64 only, so the live classes skip on a
developer's Mac and run in the live venue (``scripts/va/live_ca/gate.py``).
The record without a server is ``tests/va/test_put_record.py``.

The address set here is disjoint from every other module's, so two servers
alive in one pytest session can never answer for each other's names.
"""

from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from collections.abc import Coroutine, Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey.services.virtual_accelerator.serving.put_record import (
    ACCEPTED,
    INDEX_OUT_OF_RANGE,
    READ_ONLY,
    REFUSED,
    decode_value,
    read_put_record,
)
from osprey_connectors_tests._harness._ports import hold_ports, reserved_ports
from tests.va._collection import assert_module_collected

#: Whether this is the pytest process rather than a server it spawns.
_IN_PYTEST = multiprocessing.parent_process() is None

# One Channel Access port per server of this module, held for the process; the
# server and CAS ports are equal, because a search reply carries the server's
# own port.
_PORTS = hold_ports(2) if _IN_PYTEST else (0, 0)
CA_PORT = str(_PORTS[0])
PLAIN_CA_PORT = str(_PORTS[1])
# What this module's client searches with: both of its servers, whose names
# are disjoint. Handed to CaLoop.point_at just before the first CA call, never
# written at import (see tests/va/test_apply_fault.py).
CA_CLIENT_ENV: dict[str, str | None] = {
    "EPICS_CA_ADDR_LIST": f"127.0.0.1:{CA_PORT} 127.0.0.1:{PLAIN_CA_PORT}",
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
MIN_COLLECTED_TESTS = 11

CA_TIMEOUT_S = 30.0
SETTLE_TIMEOUT_S = 60.0
#: How long a spawned entrypoint may take to serve.
STARTUP_TIMEOUT_S = 300.0
#: How long a put to a name no server serves is given to find one.
UNSERVED_TIMEOUT_S = 2.0
#: The period of the served runner's own passes.
TICK_S = 0.2
INSTANCE = "virtual_accelerator"

#: The scenario whose activation rebuilds the models.
REBUILD_SCENARIO = "zz-pr-rebuild"

BAND = [-10.0, 10.0]
START = 2.5
WAVE_SIZE = 16


def _names(code: str) -> dict[str, str]:
    """The addresses of one server's view, by what each is."""
    return {
        "setpoint": f"{code}:T:SP",
        "reading": f"{code}:T:RB",
        "mode": f"{code}:T:MODE",
        "wave": f"{code}:T:WAVE",
        "marker": f"{code}:T:MARK",
    }


#: The served view with a put record, and the one without.
RECORDED = _names("ZZPR")
PLAIN = _names("ZZPN")
#: A name of the recorded server's kind that no server serves.
UNSERVED = "ZZPR:T:NOT:SERVED"


def _channel(address: str, role: str = "setpoint", **fields: Any) -> dict[str, Any]:
    return {
        "address": address,
        "role": role,
        "pair": None,
        "value_type": fields.pop("value_type", "float"),
        "unit": None,
        "description": None,
        "writable": role == "setpoint",
        "value_range": fields.pop("value_range", None),
        "owner": "texture",
        "on": None,
        **fields,
    }


def _write_view(data_dir: Path, names: dict[str, str]) -> Path:
    """A view of texture channels, one per kind of put; returns the view directory."""
    from osprey_connectors.simulation.view import SCHEMAS

    channels = [
        _channel(names["setpoint"], value_range=BAND),
        _channel(names["reading"], role="readback"),
        _channel(names["mode"], value_type="enum", options=["IDLE", "RUN", "FAULT"]),
        _channel(names["wave"], value_type="waveform", shape=[WAVE_SIZE]),
        _channel(names["marker"], value_type="string"),
    ]
    code = names["setpoint"].split(":")[0]
    documents = {
        "served_models.json": {"models": ["texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [],
        },
        "variables.json": {
            "code": code,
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
        "behaviours.json": {"behaviours": {names["setpoint"]: {"start": START}}},
        "scenarios.json": {"scenarios": [{"name": "nominal"}, {"name": REBUILD_SCENARIO}]},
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

    def test_the_view_builds_and_takes_each_kind_of_put(self, tmp_path: Path) -> None:
        from osprey_connectors.simulation.composite import Composite

        composite = Composite(_write_view(tmp_path, RECORDED), model_log=False)
        wave = [float(index) for index in range(WAVE_SIZE)]

        composite.set(
            {
                RECORDED["setpoint"]: 4.0,
                RECORDED["mode"]: "RUN",
                RECORDED["wave"]: wave,
                RECORDED["marker"]: "unit 1 start",
            }
        )

        assert composite.held(list(RECORDED.values())) == {
            RECORDED["setpoint"]: 4.0,
            RECORDED["reading"]: 0.0,
            RECORDED["mode"]: "RUN",
            RECORDED["wave"]: wave,
            RECORDED["marker"]: "unit 1 start",
        }


# =============================================================================
# Over the wire
# =============================================================================


def _serve(env: dict[str, str]) -> None:
    """Server process: boot the entrypoint over a stub view."""
    os.environ.update(env)
    from osprey.services.virtual_accelerator import entrypoint

    entrypoint.main()


class _Served:
    """One spawned entrypoint, its state directory and its put record file."""

    def __init__(self, env: dict[str, str], state_dir: Path, record: Path | None) -> None:
        context = multiprocessing.get_context("spawn")
        self._proc = context.Process(target=_serve, args=(env,), daemon=True)
        self._proc.start()
        self.state_dir = state_dir
        self.record = record

    def alive(self) -> bool:
        return self._proc.is_alive()

    def puts(self) -> list[dict[str, Any]]:
        assert self.record is not None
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


def _caput(address: str, value: Any, *, timeout: float = CA_TIMEOUT_S, **kwargs: Any) -> bool:
    """Write with put-completion; whether the client was told the put succeeded."""
    import aioca

    done = _on_ca_loop(
        aioca.caput(address, value, wait=True, timeout=timeout, throw=False, **kwargs)
    )
    return bool(done.ok)


def _caput_text(address: str, text: str) -> bool:
    """Put ``text`` to a short text channel, which the server serves as a string."""
    return _caput(address, text)


def _wait_until(predicate: Any, *, timeout: float = SETTLE_TIMEOUT_S) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.05)
    return predicate()


_SECOND_CLIENT = """
import asyncio, json, sys
import aioca

async def put(payload):
    told = []
    for address, value in payload["puts"]:
        done = await aioca.caput(address, value, wait=True, timeout=payload["timeout"], throw=False)
        told.append(bool(done.ok))
    return told

sys.stdout.write("\\nOSPREY_TOLD " + json.dumps(asyncio.run(put(json.load(sys.stdin)))) + "\\n")
sys.stdout.flush()
"""


def _second_client_puts(puts: list[tuple[str, float]]) -> list[bool]:
    """Put ``puts`` in order from a client process of its own; what it was told per put."""
    env = {
        **os.environ,
        **{name: value for name, value in CA_CLIENT_ENV.items() if value is not None},
    }
    env.pop("EPICS_CA_NAME_SERVERS", None)
    done = subprocess.run(
        [sys.executable, "-P", "-c", _SECOND_CLIENT],
        input=json.dumps({"puts": puts, "timeout": CA_TIMEOUT_S}),
        capture_output=True,
        text=True,
        timeout=CA_TIMEOUT_S * (len(puts) + 2),
        check=False,
        env=env,
    )
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("OSPREY_TOLD "):
            told: list[bool] = json.loads(line.removeprefix("OSPREY_TOLD "))
            return told
    raise AssertionError(f"the second client crashed: {(done.stdout + done.stderr)[-500:]}")


def _boot(root: Path, names: dict[str, str], ca_port: str, *, record: bool) -> Iterator[_Served]:
    """Boot one entrypoint over ``names``' view and yield it once it serves."""
    _write_view(root / "data", names)
    state = root / "state"
    state.mkdir()
    _activate(state)
    record_path = root / "puts.jsonl" if record else None
    with reserved_ports(2) as (pvas_port, pvas_broadcast_port):
        env = {
            "VA_DATA_DIR": str(root / "data"),
            "VA_STATE_DIR": str(state),
            "VA_INSTANCE": INSTANCE,
            "VA_POLL_INTERVAL_S": str(TICK_S),
            "EPICS_PVAS_SERVER_PORT": str(pvas_port),
            "EPICS_PVAS_BROADCAST_PORT": str(pvas_broadcast_port),
            "EPICS_PVAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_PVAS_BEACON_ADDR_LIST": "127.0.0.1",
            "EPICS_CA_SERVER_PORT": ca_port,
            "EPICS_CAS_SERVER_PORT": ca_port,
            "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1",
        }
        if record_path is not None:
            env["VA_PUT_RECORD"] = str(record_path)
            env["VA_PUT_RECORD_MARKER"] = names["marker"]
        served = _Served(env, state, record_path)
        try:
            deadline = time.monotonic() + STARTUP_TIMEOUT_S
            while _caget(names["setpoint"]) is None:
                if not served.alive():
                    pytest.fail("the entrypoint exited before it served")
                if time.monotonic() > deadline:
                    pytest.fail("the entrypoint never served")
            yield served
        finally:
            served.stop()


@pytest.fixture(scope="module")
def ca_client() -> None:
    """Point the process's CA client at this module's servers, or skip without a server stack."""
    # Found, never imported: the server library's extension bundles its own
    # EPICS base, and loaded beside the client's libca it drops the client on
    # every write. The servers run in spawned processes alone.
    if importlib.util.find_spec("pcaspy") is None:
        pytest.skip(
            "the live Channel Access venue needs pcaspy, which has no loadable "
            "macOS arm64 wheel; run this suite in a linux container or on CI"
        )
    from osprey_connectors.control_system._ca_loop import get_ca_loop

    _on_ca_loop(get_ca_loop().point_at(CA_CLIENT_ENV))


@pytest.fixture(scope="module")
def recorded(
    ca_client: None,  # noqa: ARG001 - points the client first
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[_Served]:
    """The entrypoint serving :data:`RECORDED` with a put record."""
    yield from _boot(tmp_path_factory.mktemp("put-record"), RECORDED, CA_PORT, record=True)


@pytest.fixture(scope="module")
def plain(
    ca_client: None,  # noqa: ARG001 - points the client first
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[_Served]:
    """The entrypoint serving :data:`PLAIN` with no put record."""
    yield from _boot(tmp_path_factory.mktemp("no-record"), PLAIN, PLAIN_CA_PORT, record=False)


def _since(served: _Served, before: int) -> list[dict[str, Any]]:
    """The puts recorded after the first ``before``."""
    return served.puts()[before:]


class TestThePutRecord:
    """Each case reads what its own puts added to the one file."""

    def test_the_record_starts_with_its_header_and_no_put(self, recorded: _Served) -> None:
        assert recorded.record is not None
        header = json.loads(recorded.record.read_text(encoding="utf-8").splitlines()[0])

        assert header["record"] == "puts" and header["marker"] == RECORDED["marker"]
        assert header["absent"] == ["request type", "wait kind"]
        assert "PVAccess put is not recorded" in header["scope"]

    def test_the_order_is_the_arrival_order_over_two_clients(self, recorded: _Served) -> None:
        before = len(recorded.puts())
        setpoint = RECORDED["setpoint"]

        assert _caput(setpoint, 1.0)
        assert _second_client_puts([(setpoint, 2.0), (setpoint, 3.0)]) == [True, True]
        assert _caput(setpoint, 4.0)

        puts = _since(recorded, before)
        assert [decode_value(put["received"]) for put in puts] == [1.0, 2.0, 3.0, 4.0]
        assert [put["seq"] for put in puts] == list(range(before + 1, before + 5))
        assert {put["verdict"] for put in puts} == {ACCEPTED}
        assert all(put["address"] == setpoint for put in puts)
        assert all(put["native_type"] == {"type": "float", "count": 1} for put in puts)

    def test_a_put_outside_the_band_is_recorded_as_refused_and_not_clamped(
        self, recorded: _Served
    ) -> None:
        before = len(recorded.puts())
        held = float(_caget(RECORDED["setpoint"]))

        assert _caput(RECORDED["setpoint"], 25.0)

        (put,) = _since(recorded, before)
        assert decode_value(put["received"]) == 25.0
        assert decode_value(put["offered"]) == 25.0
        assert put["applied"] is None
        assert put["verdict"] == REFUSED
        assert f"outside [{BAND[0]}, {BAND[1]}]" in put["cause"]
        assert float(_caget(RECORDED["setpoint"])) == held

    def test_a_put_to_a_read_only_name_is_recorded_as_refused(self, recorded: _Served) -> None:
        before = len(recorded.puts())

        # The client is told the put succeeded: only the record shows the refusal.
        assert _caput(RECORDED["reading"], 3.0)

        (put,) = _since(recorded, before)
        assert (put["verdict"], put["cause"]) == (REFUSED, READ_ONLY)
        assert decode_value(put["received"]) == 3.0 and put["applied"] is None

    def test_an_enumerated_put_out_of_range_is_recorded_as_refused(self, recorded: _Served) -> None:
        before = len(recorded.puts())

        assert _caput(RECORDED["mode"], 7)
        assert _caput(RECORDED["mode"], 1)

        refused, accepted = _since(recorded, before)
        assert (refused["verdict"], refused["cause"]) == (REFUSED, INDEX_OUT_OF_RANGE)
        assert decode_value(refused["received"]) == 7
        assert refused["native_type"] == {"type": "enum", "count": 1}
        assert accepted["verdict"] == ACCEPTED
        assert decode_value(accepted["received"]) == 1
        assert decode_value(accepted["applied"]) == "RUN"

    def test_a_put_the_model_refuses_is_recorded_as_refused_with_the_models_text(
        self, recorded: _Served
    ) -> None:
        before = len(recorded.puts())
        held = float(_caget(RECORDED["setpoint"]))

        assert _caput(RECORDED["setpoint"], math.nan)

        (put,) = _since(recorded, before)
        assert put["verdict"] == REFUSED
        assert "not a valid float" in put["cause"]
        # Offered to the model, never applied.
        assert put["applied"] is None
        assert math.isnan(decode_value(put["offered"]))  # type: ignore[arg-type]
        assert math.isnan(decode_value(put["received"]))  # type: ignore[arg-type]
        assert float(_caget(RECORDED["setpoint"])) == held

    def test_an_array_put_holds_every_element(self, recorded: _Served) -> None:
        before = len(recorded.puts())
        wave = [0.125 * index - 1.0 for index in range(WAVE_SIZE)]

        assert _caput(RECORDED["wave"], wave)

        (put,) = _since(recorded, before)
        assert decode_value(put["received"]) == wave
        assert decode_value(put["applied"]) == wave
        assert put["native_type"] == {"type": "float", "count": WAVE_SIZE}
        assert put["verdict"] == ACCEPTED

    def test_the_marker_lands_between_the_puts_around_it(self, recorded: _Served) -> None:
        before = len(recorded.puts())
        setpoint, marker = RECORDED["setpoint"], RECORDED["marker"]

        assert _caput(setpoint, 5.0)
        assert _caput_text(marker, "unit 7 start")
        assert _caput(setpoint, 6.0)
        assert _caput_text(marker, "unit 7 end")
        assert _caput(setpoint, 7.0)

        puts = _since(recorded, before)
        assert [put["address"] for put in puts] == [setpoint, marker, setpoint, marker, setpoint]
        assert [put["marker"] for put in puts[1:]] == [
            "unit 7 start",
            "unit 7 start",
            "unit 7 end",
            "unit 7 end",
        ]
        assert puts[0]["marker"] != "unit 7 start"
        assert decode_value(puts[1]["received"]) == "unit 7 start"
        assert {put["verdict"] for put in puts} == {ACCEPTED}

    def test_a_rebuild_of_the_models_neither_clears_nor_reorders_the_record(
        self, recorded: _Served
    ) -> None:
        setpoint = RECORDED["setpoint"]
        assert _caput(setpoint, 8.0)
        earlier = recorded.puts()
        try:
            _activate(recorded.state_dir, REBUILD_SCENARIO)
            # The rebuild drops the session's writes: the setpoint is back at its start.
            assert _wait_until(lambda: float(_caget(setpoint)) == START)
            assert _caput(setpoint, 9.0)
        finally:
            _activate(recorded.state_dir)

        puts = recorded.puts()
        assert puts[: len(earlier)] == earlier
        assert [put["seq"] for put in puts] == list(range(1, len(puts) + 1))
        assert decode_value(puts[-1]["received"]) == 9.0

    def test_a_put_the_server_never_saw_leaves_the_record_shorter_than_the_clients_list(
        self, recorded: _Served
    ) -> None:
        before = len(recorded.puts())
        sent = [(RECORDED["setpoint"], 1.5), (UNSERVED, 2.5), (RECORDED["setpoint"], 3.5)]

        told = [
            _caput(address, value, timeout=UNSERVED_TIMEOUT_S if address == UNSERVED else 30.0)
            for address, value in sent
        ]

        puts = _since(recorded, before)
        assert told == [True, False, True]
        assert len(puts) == len(sent) - 1
        assert [decode_value(put["received"]) for put in puts] == [1.5, 3.5]
        assert UNSERVED not in {put["address"] for put in recorded.puts()}


class TestSwitchedOff:
    def test_a_server_started_without_the_variable_answers_the_same_and_writes_no_file(
        self, plain: _Served
    ) -> None:
        assert plain.record is None
        held = float(_caget(PLAIN["setpoint"]))

        assert _caput(PLAIN["setpoint"], 25.0)
        assert _caput(PLAIN["reading"], 3.0)
        assert _caput(PLAIN["mode"], 7)
        assert _caput(PLAIN["mode"], 1)

        assert float(_caget(PLAIN["setpoint"])) == held
        assert int(_caget(PLAIN["mode"])) == 1
        assert sorted(path.name for path in plain.state_dir.parent.iterdir()) == ["data", "state"]


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
