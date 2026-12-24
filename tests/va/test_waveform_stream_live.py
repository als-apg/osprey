"""A waveform posted at a rate, seen from the far side of both wires.

:class:`~osprey.services.virtual_accelerator.serving.runner.ModelRunner`
serving a :class:`~osprey_connectors.simulation.composite.Composite` built to
post streams serves a camera: a frame whose behaviour states ``stream``, the channel
that counts its posts and the setpoint that switches them. The frame never
changes, and a monitor still receives it at the stream's rate; the counter, the
``uniqueId`` of the PVAccess array and the events a client receives are one
number. A real ``aioca`` client and a real ``p4p`` client in the pytest
process watch a real ``pcaspy`` and ``p4p`` server.

**One server per process**, spawned as in ``test_timed_passes_live.py``. One
module-scoped server serves the camera; a second, for one test, serves the
same channels with no ``stream`` and no ``counts`` in their seeds.

**Timing.** The bounds scale by ``OSPREY_LIVE_CA_TIMING_SLACK`` (default 1).

**The venue is linux.** ``lume-pva-apg`` installs only there, so the module
skips whole anywhere else; ``scripts/va/live_ca/gate.py --pva`` runs it in a
process of its own and fails on any skip.
"""

from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing
import os
import threading
import time
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest

from osprey_connectors_tests._harness._ports import hold_ports, reserved_ports

pytest.importorskip(
    "lume_pva_apg",
    reason="lume-pva-apg installs on linux only; run this module through the live-CA gate",
)
pytest.importorskip("p4p", reason="the PVAccess client ships with lume-pva-apg's pva extra")

# Found, never imported at module level: aioca's libca beside pcaspy's own, in
# a spawned server re-importing this module, drops the client on every write.
if importlib.util.find_spec("aioca") is None:
    pytest.skip("the Channel Access client is aioca", allow_module_level=True)

#: The served views, each in a process of its own.
SERVERS = ("camera", "still")

#: Whether this is the pytest process rather than a server it spawns.
_IN_PYTEST = multiprocessing.parent_process() is None

CA_PORTS: dict[str, str] = (
    {server: str(port) for server, port in zip(SERVERS, hold_ports(len(SERVERS)), strict=True)}
    if _IN_PYTEST
    else dict.fromkeys(SERVERS, "")
)
# Handed to CaLoop.point_at before a server starts, never written at import:
# other modules collected into this process write their own.
CA_CLIENT_ENV: dict[str, str | None] = {
    "EPICS_CA_ADDR_LIST": " ".join(f"127.0.0.1:{CA_PORTS[s]}" for s in SERVERS),
    "EPICS_CA_AUTO_ADDR_LIST": "NO",
    "EPICS_CA_SERVER_PORT": None,
    "EPICS_CA_NAME_SERVERS": None,
}
# import-time required because libca reads the repeater port when the first CA
# context in the process is created, which may be another module's, before any
# of this module's fixtures run; point_at does not carry it. The port is held
# for the process unless the environment pins one.
if _IN_PYTEST and "EPICS_CA_REPEATER_PORT" not in os.environ:
    os.environ["EPICS_CA_REPEATER_PORT"] = str(hold_ports(1)[0])

if importlib.util.find_spec("pcaspy") is None:
    pytest.skip(
        "the Channel Access server ships with lume-pva-apg's ca extra",
        allow_module_level=True,
    )

import numpy as np  # noqa: E402
from p4p.client.thread import Context  # noqa: E402

from osprey.services.virtual_accelerator.serving.runner import SCHEDULER_THREAD  # noqa: E402
from tests._simulator_view import view_channel  # noqa: E402
from tests.va._collection import assert_module_collected  # noqa: E402

#: Floor for this module's own test count.
MIN_COLLECTED_TESTS = 6

#: The factor on every timing bound.
SLACK = float(os.environ.get("OSPREY_LIVE_CA_TIMING_SLACK", "1.0"))

#: The served runner's global tick and fast period.
TICK_S = 1.0
FAST_S = 0.1

FRAME = "ZZCAM:image1:ArrayData"
COUNTER = "ZZCAM:image1:ArrayCounter_RBV"
ACQUIRE = "ZZCAM:cam1:Acquire"
#: The same three channels of the view that states no stream. They are other
#: names: one Channel Access client searches both servers.
STILL_FRAME = "ZZSTL:image1:ArrayData"
STILL_COUNTER = "ZZSTL:image1:ArrayCounter_RBV"
STILL_ACQUIRE = "ZZSTL:cam1:Acquire"
FRAMES = (FRAME, STILL_FRAME)
FRAME_FILE = "arrays/00000000000000c1.npy"
ROWS, COLUMNS = 24, 32
#: The posts per second the frame's seed states.
RATE_HZ = 5.0

#: Events the frame delivers in every 1 s window, on each wire.
RATE = (math.floor((RATE_HZ - 1) / SLACK), math.ceil((RATE_HZ + 1) * SLACK))
#: How long the rate is measured, in 1 s windows.
WINDOWS = 6
#: How long the switched-on stream is counted.
COUNTED_S = 3.0
#: How long a switch is given to take, and a switched-off stream is watched.
SETTLE_S = 3 / RATE_HZ + 0.5 * SLACK
QUIET_S = 2.0
#: How soon after it is switched on a stream posts.
RESUME_S = 1 / RATE_HZ + 1.0 * SLACK

CA_TIMEOUT_S = 30.0
STARTUP_TIMEOUT_S = 300.0
COMMAND_TIMEOUT_S = 60.0


# =============================================================================
# The views
# =============================================================================


def _pixels() -> Any:
    return (np.arange(ROWS * COLUMNS, dtype=np.uint16) * 80).reshape(ROWS, COLUMNS)


def _camera_view(root: Path, *, stream: bool) -> Path:
    """A texture-only view of one camera; with ``stream`` its frame is posted at a rate."""
    from osprey_connectors.simulation.view import BEHAVIOURS_FILE, BEHAVIOURS_SCHEMA, SCHEMAS

    frame, counter, acquire = (
        (FRAME, COUNTER, ACQUIRE) if stream else (STILL_FRAME, STILL_COUNTER, STILL_ACQUIRE)
    )
    channels = [
        view_channel(frame, value_type="waveform", shape=[ROWS, COLUMNS], element_type="uint16"),
        view_channel(counter, value_type="int"),
        view_channel(
            acquire, role="setpoint", value_type="bool", options=["Done", "Acquire"], writable=True
        ),
    ]
    seeds: dict[str, dict[str, Any]] = {
        frame: {"start_array": FRAME_FILE},
        acquire: {"start": "Acquire"},
    }
    if stream:
        seeds[frame]["stream"] = {"rate_hz": RATE_HZ, "enable": acquire}
        seeds[counter] = {"counts": frame}
    documents = {
        "simulated_models.json": {"models": ["texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [],
        },
        "variables.json": {
            "code": "ZZCAM",
            "models": [],
            "channels": sorted(channels, key=lambda channel: channel["address"]),
        },
        "behaviours.json": {"behaviours": seeds},
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    view = root / "data" / "simulator"
    view.mkdir(parents=True)
    schemas = {**SCHEMAS, BEHAVIOURS_FILE: BEHAVIOURS_SCHEMA}
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": schemas[name], **document}), encoding="utf-8"
        )
    (view / FRAME_FILE).parent.mkdir()
    np.save(view / FRAME_FILE, _pixels())
    return view


# =============================================================================
# The server process
# =============================================================================


def _serve(spec: dict[str, Any], conn: Any) -> None:
    """Server process: serve one view, then answer the parent's commands."""
    os.environ.update(
        {
            "EPICS_CA_SERVER_PORT": spec["ca_port"],
            "EPICS_CAS_SERVER_PORT": spec["ca_port"],
            "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1",
            "EPICS_PVAS_SERVER_PORT": spec["pva_port"],
            "EPICS_PVAS_BROADCAST_PORT": spec["pva_broadcast"],
            "EPICS_PVAS_AUTO_BEACON_ADDR_LIST": "NO",
            "EPICS_PVAS_BEACON_ADDR_LIST": "127.0.0.1",
        }
    )
    lock = threading.Lock()
    cycles = {"total": 0, "jobs": 0, "tick": 0}
    try:
        from osprey.services.virtual_accelerator.serving.runner import ModelRunner
        from osprey_connectors.simulation.composite import Composite
        from osprey_connectors.simulation.view import SimulatorView

        view = SimulatorView.open(Path(spec["view"]))
        composite = Composite(
            view, state_dir=spec["state"], model_log=False, evolve=True, streams=True
        )
        runner = ModelRunner(
            composite,
            view,
            model_write_token=None,
            tick_interval_s=TICK_S,
            fast_interval_s=FAST_S,
        )
        run_cycle = runner._run_cycle

        def counted(item: dict[str, Any]) -> None:
            with lock:
                cycles["total"] += 1
                # A periodic pass is a chain of jobs-only items, one a slice.
                periodic = any(
                    getattr(job, "func", job) == runner._periodic_slice
                    for job in item.get("jobs", ())
                )
                cycles["jobs"] += bool(item.get("jobs")) and not periodic
                cycles["tick"] += periodic
            run_cycle(item)

        runner._run_cycle = counted  # type: ignore[method-assign]
        threading.Thread(target=runner._run, daemon=True, name="model-runner-loop").start()
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while runner._passes_run < 1:
            if time.monotonic() > deadline:
                raise TimeoutError("the runner's first pass never finished")
            time.sleep(0.05)
    except BaseException as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        os._exit(1)
    conn.send(("ready", None))

    def counts() -> dict[str, int]:
        with lock:
            return dict(cycles)

    commands: dict[str, Callable[..., Any]] = {
        "cycles": counts,
        "threads": lambda: sorted(thread.name for thread in threading.enumerate()),
    }
    while True:
        try:
            name, *args = conn.recv()
        except EOFError:
            os._exit(0)
        if name == "stop":
            conn.send(("ok", None))
            os._exit(0)
        try:
            conn.send(("ok", commands[name](*args)))
        except Exception as exc:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


class _Server:
    """A spawned server process and the PVAccess client that reaches it."""

    def __init__(self, spec: dict[str, Any]) -> None:
        context = multiprocessing.get_context("spawn")
        self._conn, child = context.Pipe()
        self._proc = context.Process(target=_serve, args=(spec, child), daemon=True)
        self._proc.start()
        child.close()
        # Searched over TCP, straight at this server.
        self.pva = Context(
            "pva",
            conf={
                "EPICS_PVA_NAME_SERVERS": f"127.0.0.1:{spec['pva_port']}",
                "EPICS_PVA_ADDR_LIST": "",
                "EPICS_PVA_AUTO_ADDR_LIST": "NO",
            },
            useenv=False,
            nt=False,
        )
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while not self._conn.poll(0.5):
            if not self._proc.is_alive():
                raise AssertionError(f"the server process exited ({self._proc.exitcode})")
            if time.monotonic() > deadline:
                raise AssertionError("the server process never served")
        kind, payload = self._conn.recv()
        if kind != "ready":
            raise AssertionError(f"the server process could not serve: {payload}")

    def ask(self, name: str, *args: Any) -> Any:
        """Send one command to the server process and return its answer."""
        self._conn.send((name, *args))
        if not self._conn.poll(COMMAND_TIMEOUT_S):
            raise AssertionError(f"the server process did not answer {name!r}")
        kind, payload = self._conn.recv()
        if kind != "ok":
            raise AssertionError(f"the server process failed {name!r}: {payload}")
        return payload

    def counter(self, address: str = COUNTER) -> int:
        """The counter channel, read over PVAccess."""
        return int(self.pva.get(address, timeout=CA_TIMEOUT_S)["value"])

    def frame(self, address: str = FRAME) -> Any:
        """The frame's array as PVAccess serves it now, raw."""
        return self.pva.get(address, timeout=CA_TIMEOUT_S)

    def stop(self) -> None:
        self.pva.close()
        with suppress(AssertionError, OSError):
            self.ask("stop")
        self._proc.join(timeout=10)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join(timeout=10)


@contextmanager
def _served(view_dir: Path, server: str, state_dir: Path) -> Iterator[_Server]:
    from osprey_connectors.control_system._ca_loop import get_ca_loop

    with reserved_ports(2) as (pva_port, pva_broadcast):
        spec = {
            "view": str(view_dir),
            "state": str(state_dir),
            "ca_port": CA_PORTS[server],
            "pva_port": str(pva_port),
            "pva_broadcast": str(pva_broadcast),
        }
        _on_ca_loop(get_ca_loop().point_at(CA_CLIENT_ENV))
        served = _Server(spec)
        try:
            yield served
        finally:
            served.stop()


# =============================================================================
# Client helpers
# =============================================================================


def _on_ca_loop(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run one aioca coroutine on the process's CA loop; block for its result."""
    from osprey_connectors.control_system._ca_loop import get_ca_loop

    return get_ca_loop().run_sync(coro, timeout=CA_TIMEOUT_S + 5.0)


def _wait_until(predicate: Callable[[], Any], timeout: float) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.05)
    return predicate()


def _switch(on: bool) -> None:
    """Write the switch over Channel Access and give the write time to take."""
    import aioca

    async def put() -> Any:
        return await aioca.caput(ACQUIRE, int(on), wait=True, timeout=CA_TIMEOUT_S, throw=False)

    done = _on_ca_loop(put())
    assert done.ok, f"the put to {ACQUIRE} was refused: {done}"
    time.sleep(SETTLE_S)


class _Events:
    """The monitor events of one channel on each wire: when each arrived, and what it carried.

    A PVAccess event of the frame carries its ``uniqueId``; any other event
    carries its value.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._arrivals: dict[str, list[tuple[float, Any]]] = {"pva": [], "ca": []}

    def arrived(self, wire: str, carried: Any = None) -> None:
        with self._lock:
            self._arrivals[wire].append((time.monotonic(), carried))

    def arrivals(self, wire: str) -> list[float]:
        with self._lock:
            return [at for at, _ in self._arrivals[wire]]

    def carried(self, wire: str) -> list[Any]:
        with self._lock:
            return [carried for _, carried in self._arrivals[wire]]

    def between(self, wire: str, start: float, end: float) -> int:
        return sum(start <= t < end for t in self.arrivals(wire))

    def first_after(self, wire: str, start: float) -> float | None:
        return next((t for t in self.arrivals(wire) if t >= start), None)


@contextmanager
def _monitored(server: _Server, address: str) -> Iterator[_Events]:
    """Monitor ``address`` on both wires; yields once each has delivered its connect event."""
    import aioca

    events = _Events()

    def on_pva(value: Any) -> None:
        if isinstance(value, Exception):
            return
        events.arrived("pva", int(value["uniqueId"]) if address in FRAMES else value["value"])

    def on_ca(value: Any) -> None:
        events.arrived("ca", None if address in FRAMES else int(value))

    async def subscribe() -> Any:
        return aioca.camonitor(address, on_ca, format=aioca.FORMAT_TIME)

    async def unsubscribe() -> None:
        ca_monitor.close()

    pva_monitor = server.pva.monitor(address, on_pva, notify_disconnect=False)
    ca_monitor = _on_ca_loop(subscribe())
    try:
        connected = _wait_until(
            lambda: events.arrivals("pva") and events.arrivals("ca"), timeout=CA_TIMEOUT_S
        )
        assert connected, f"{address}: a monitor never delivered its connect event"
        yield events
    finally:
        pva_monitor.close()
        _on_ca_loop(unsubscribe())


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(scope="module")
def camera(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    """The camera, served with its frame posted at a rate."""
    view_dir = _camera_view(tmp_path_factory.mktemp("camera"), stream=True)
    state_dir = view_dir.parent / "state"
    state_dir.mkdir()
    with _served(view_dir, "camera", state_dir) as served:
        yield served


@pytest.fixture
def acquiring(camera: _Server) -> Iterator[_Server]:
    """The camera with its stream switched on, before and after the test."""
    _switch(True)
    try:
        yield camera
    finally:
        _switch(True)


# =============================================================================
# Tests
# =============================================================================


def test_an_unchanged_frame_is_delivered_at_the_rate_of_its_stream_on_both_wires(
    acquiring: _Server,
) -> None:
    with _monitored(acquiring, FRAME) as events:
        start = time.monotonic() + 1 / RATE_HZ
        time.sleep(WINDOWS + 2 / RATE_HZ)
        counts = {
            wire: [events.between(wire, start + i, start + i + 1) for i in range(WINDOWS)]
            for wire in ("ca", "pva")
        }
        frame = acquiring.frame()

    low, high = RATE
    for wire, per_window in counts.items():
        assert all(low <= count <= high for count in per_window), (wire, per_window)
    pixels = np.asarray(frame["value"])
    assert pixels.dtype == np.uint16
    assert np.array_equal(pixels.reshape(ROWS, COLUMNS), _pixels())


def test_the_counter_the_unique_id_and_the_events_received_are_one_number(
    acquiring: _Server,
) -> None:
    server = acquiring
    _switch(False)
    counted_before = server.counter()
    assert int(server.frame()["uniqueId"]) == counted_before

    with _monitored(server, FRAME) as frames, _monitored(server, COUNTER) as counters:
        _switch(True)
        time.sleep(COUNTED_S)
        _switch(False)
        counted = server.counter()
        unique_ids = frames.carried("pva")
        received = {wire: len(frames.arrivals(wire)) - 1 for wire in ("ca", "pva")}
        counter_values = {wire: counters.carried(wire) for wire in ("ca", "pva")}
        unique_id = int(server.frame()["uniqueId"])

    posts = counted - counted_before
    switched_on_s = COUNTED_S + SETTLE_S
    assert RATE_HZ * COUNTED_S / SLACK - 1 <= posts <= RATE_HZ * switched_on_s * SLACK + 1
    assert received == {"ca": posts, "pva": posts}
    assert unique_ids == list(range(counted_before, counted + 1))
    assert unique_id == counted
    for wire, values in counter_values.items():
        assert [int(value) for value in values] == list(range(counted_before, counted + 1)), wire


def test_a_stream_switched_off_posts_nothing_holds_its_counter_and_resumes(
    acquiring: _Server,
) -> None:
    server = acquiring

    with _monitored(server, FRAME) as events:
        _switch(False)
        held = server.counter()
        watch = time.monotonic()
        time.sleep(QUIET_S)
        quiet = {wire: events.between(wire, watch, watch + QUIET_S) for wire in ("ca", "pva")}
        frame = server.frame()
        still_held = server.counter()
        resumed_from = time.monotonic()
        _switch(True)
        _wait_until(
            lambda: (
                events.first_after("ca", resumed_from) and events.first_after("pva", resumed_from)
            ),
            timeout=CA_TIMEOUT_S,
        )
        resumed = {wire: events.first_after(wire, resumed_from) for wire in ("ca", "pva")}

    assert quiet == {"ca": 0, "pva": 0}
    assert still_held == held
    assert int(frame["uniqueId"]) == held
    assert np.array_equal(np.asarray(frame["value"]).reshape(ROWS, COLUMNS), _pixels())
    for wire, at in resumed.items():
        assert at is not None, wire
        assert at - resumed_from <= RESUME_S, (wire, at - resumed_from)
    assert server.counter() > held


def test_the_served_camera_runs_the_scheduler_thread(camera: _Server) -> None:
    assert SCHEDULER_THREAD in camera.ask("threads")


def test_a_view_without_a_stream_runs_no_timed_pass_and_posts_its_frame_once(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    view_dir = _camera_view(tmp_path_factory.mktemp("still"), stream=False)
    state_dir = view_dir.parent / "state"
    state_dir.mkdir()

    with _served(view_dir, "still", state_dir) as server:
        threads = server.ask("threads")
        before = server.ask("cycles")
        with _monitored(server, STILL_FRAME) as events:
            time.sleep(3 * TICK_S + 0.5)
            received = {wire: len(events.arrivals(wire)) for wire in ("ca", "pva")}
            unique_id = int(server.frame(STILL_FRAME)["uniqueId"])
        after = server.ask("cycles")
        counted = server.counter(STILL_COUNTER)

    # The pass thread runs the periodic passes; no timed pass is queued.
    assert SCHEDULER_THREAD in threads
    assert after["jobs"] == before["jobs"] == 0
    assert received == {"ca": 1, "pva": 1}
    assert (unique_id, counted) == (0, 0)


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
