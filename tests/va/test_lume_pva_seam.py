"""The model runner's serving seam, seen from the far side of both wires.

:class:`~osprey.services.virtual_accelerator.serving.runner.ModelRunner`
serves a :class:`~osprey_connectors.simulation.composite.Composite` on
Channel Access and PVAccess from one configuration, and answers the model RPC
over the composite's simulator view. Everything this file asserts is what a
client reads: a real ``aioca`` client and a real ``p4p`` client in the
pytest process, against a real ``pcaspy`` and ``p4p`` server.

**One server per process.** Each served view runs in a spawned process of its
own: the composite, the runner, its run loop and both servers, in-process with
one another. A Channel Access server cannot be stopped once it serves, and two
in one process would share the process-global libca, so a process is the unit
a server is started and ended in. The child answers a few commands over a pipe
-- the applied configuration, a periodic pass on demand, the solve counts and
queue depth it observed, a one-shot failure of the next pass -- so what the
wire cannot show is still measured where it happens.

Three views are served, and the stub view once more for a start-up pass
that fails, run the way the entrypoint runs it:

* a hand-written tree of names in two separator conventions, built through
  ``osprey build`` with no physics model -- the names are served verbatim and
  boot with no alarm;
* the demo, whose SR model is a pyAT child -- the
  write safety, the chromaticity left for the next tick, the model RPC's
  fault writes, and a child that fails to solve;
* a hand-written view of stub children -- the alarm each kind of output
  carries, an integer channel's wire type, a float waveform served as the
  array it declares, and the run loop under a slow model and a pass that
  raises.

**The venue is linux/x86_64.** ``lume-pva-apg`` installs only there, so the
module skips whole anywhere else and carries no test that skips on the venue.
``scripts/va/live_ca/gate.py --pva`` runs it in a process of its own and fails
on any skip.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Coroutine, Iterator, Mapping
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from osprey_connectors.simulation.engines import wired_channels
from osprey_connectors_tests._harness._ports import hold_ports, reserved_ports

pytest.importorskip(
    "lume_pva_apg",
    reason="lume-pva-apg installs on linux/x86_64 only; run this module through the live-CA gate",
)
pytest.importorskip("p4p", reason="the PVAccess client ships with lume-pva-apg's pva extra")

# Found, never imported at module level: importing aioca loads its libca at
# once, and every spawned server process imports this module again, where that
# libca beside pcaspy's own drops the client on every write. The client
# helpers import aioca where they use it, in the pytest process alone.
if importlib.util.find_spec("aioca") is None:
    pytest.skip("the Channel Access client is aioca", allow_module_level=True)


#: The served views, each in a process of its own: the three below, and the
#: stub view again for a start-up pass that fails. ``stop`` and ``fleet`` are
#: the servers of ``test_unreachable_channels_live.py`` and ``test_server_fleet_live.py``,
#: which serve through this harness.
SERVERS = ("names", "demo", "stub", "first_pass", "stop", "fleet", "ca_only")

#: Whether this is the pytest process rather than a server it spawns. A spawned
#: server re-imports this module and takes its ports from the spec its parent
#: passes, so it reserves nothing.
_IN_PYTEST = multiprocessing.parent_process() is None

# Each server listens on a Channel Access port of its own, held for the
# process, so the client searches them all; the pairing of server and port is
# fixed here, once.
CA_PORTS: dict[str, str] = (
    {server: str(port) for server, port in zip(SERVERS, hold_ports(len(SERVERS)), strict=True)}
    if _IN_PYTEST
    else dict.fromkeys(SERVERS, "")
)
# What this module's client searches with. libca reads its settings once, when
# the process's CA context is created, and other modules collected into the same
# process write their own at import (test_apply_fault.py names a port of its own).
# So these are not written into os.environ at import: `_served` hands them to
# CaLoop.point_at before it starts a server, which writes them and drops a
# context already created under different ones, whichever module ran first.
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

# Found, never imported: pcaspy's extension bundles its own EPICS base, and
# loaded beside aioca's libca it drops the client on every write. The servers
# run in the spawned processes alone.
if importlib.util.find_spec("pcaspy") is None:
    pytest.skip(
        "the Channel Access server ships with lume-pva-apg's ca extra",
        allow_module_level=True,
    )

from p4p.client.thread import Context  # noqa: E402

from osprey import repo_layout  # noqa: E402
from osprey.services.virtual_accelerator.serving.model_rpc import (  # noqa: E402
    ERR_TIMEOUT,
    RPC_PV,
    RPC_TIMEOUT_S,
    ModelRpcError,
    build_request,
    parse_reply,
)
from tests._builds import BuiltProject, init_project, run_build  # noqa: E402
from tests.facility._synthetic_trees import write_tree  # noqa: E402

#: The model write token every served runner is started with.
TOKEN = "seam-token"

#: How long one client operation may take. Generous: an emulated container is
#: a venue, and a timeout here has to mean "never", not "not yet".
CA_TIMEOUT_S = 30.0
SETTLE_TIMEOUT_S = 60.0

#: How long a spawned server may take to build its composite and serve.
STARTUP_TIMEOUT_S = 900.0

#: How long the server process may take to answer one command.
COMMAND_TIMEOUT_S = 120.0

#: The write-path keys of every applied configuration, spelled out so a
#: change to any of them is a change to this file too.
SAFETY = {
    "update_rate": 0.0,
    "echo_unconfirmed_writes": False,
    "alarm_on_refused_write": True,
    "clamp_writes": False,
    "control_pvs": False,
}

#: The display precision a float channel stating none is served, spelled out
#: like :data:`SAFETY`.
FLOAT_PRECISION = 4

#: (severity, status) of an undefined output on each wire.
CA_UDF = (3, 17)
PVA_UDF = (3, 6)
#: (severity, status) of a float outside its range on PVAccess.
PVA_RANGE = (2, 2)
#: (severity, status) of a setpoint whose last put was refused, on Channel Access.
CA_WRITE = (3, 2)
#: (severity, status) of a float at or beyond a warning limit, on each wire.
CA_HIGH = (1, 4)
PVA_HIGH = (1, 1)
NO_ALARM = (0, 0)

# -- the names tree: two separator conventions, no physics model ---------------

SR_SETPOINT, SR_READBACK = "SR04U___GDS1PS_AC00", "SR04U___GDS1PS_AM00"
BTS_SETPOINT, BTS_READBACK = "BTS:HCM1:AC", "BTS:HCM1:AM"
COLLAPSED = "SR04U_GDS1PS_AC00"
NAMES_TREE: dict[str, Any] = {
    "records/channels.yaml": [
        {
            "id": SR_SETPOINT,
            "role": "setpoint",
            "pair": SR_READBACK,
            "simulation": {"start": 12.5},
        },
        {"id": SR_READBACK},
        {
            "id": BTS_SETPOINT,
            "role": "setpoint",
            "pair": BTS_READBACK,
            "simulation": {"start": 0.25},
        },
        {"id": BTS_READBACK},
    ],
    "limits.yaml": {
        "records": [
            {"address": SR_SETPOINT, "min_value": 0.0, "max_value": 20.0},
            {"address": BTS_SETPOINT, "min_value": -1.0, "max_value": 1.0},
        ]
    },
}
NAMES = (SR_SETPOINT, SR_READBACK, BTS_SETPOINT, BTS_READBACK)

# -- the demo ------------------------------------------------------------------

CORRECTOR = "SR:MAG:HCM:01:CURRENT:SP"
BPM_X = "SR:DIAG:BPM:03:POSITION:X"
TUNES = ("SR:DIAG:TUNE:X", "SR:DIAG:TUNE:Y")
CHROMATICITY = ("SR:DIAG:CHROM:X", "SR:DIAG:CHROM:Y")
SR_STATUS = "erf:SIM:SR:STATUS"
SR_ENGINEER = "erf:SIM:SR:ENGINEER"
DEMO_ENGINEER = "demo engineer"

#: BPM03's horizontal offset fault, as the model RPC names it.
BPM_OFFSET = f"SR/{BPM_X}/offset"
#: The offset written, in the reading's own unit (millimetres). A reading is
#: the position less its offset, so the reading falls by exactly this much.
OFFSET_MM = 1.0
#: Far wider than the reading's own motion between two passes.
READING_TOLERANCE_MM = 0.02

#: A scenario the demo view gains for these tests: twice the demo's QF01
#: current, where the one-turn map has no stable orbit, so the pyAT child
#: fails to build.
UNSTABLE = "zz-seam-unstable-quadrupole"
UNSTABLE_QUADRUPOLE = {"SR:MAG:QF:01:CURRENT:SP": 712.2}

# -- the stub view -------------------------------------------------------------

STUB_ENGINE = "zz-seam-stub"
STUB_CODE = "ZZSEAM"
STUB_RANGE = "ZZSEAM:M:RB"  # a float readback that reads outside its range
STUB_SETPOINT = "ZZSEAM:M:SP"
STUB_FLAG = "ZZSEAM:F:FLAG"  # bool output of a child that fails to build
STUB_MODE = "ZZSEAM:F:MODE"  # enum output of the same child
STUB_COUNT = "ZZSEAM:T:COUNT"  # an int channel of the texture
STUB_WAVE = "ZZSEAM:T:WAVE"  # a float waveform readback of the texture
STUB_PRESSURE = "ZZSEAM:T:PRESSURE"  # a texture float above its warning limit
STUB_CALM = "ZZSEAM:T:CALM"  # a texture float inside its alarm limits
STUB_PRESSURE_NOMINAL = 4.0e-9
STUB_ALARM_LIMITS = {"warning": [None, 2.0e-9], "alarm": [None, 1.0e-8]}
STUB_DELAY = "M/delay"  # the stub's own variable: seconds each read takes
STUB_PRECISION = 3
STUB_READING = 4.0
STUB_SETPOINT_START = 1.0
STUB_COUNT_NOMINAL = 7
STUB_WAVE_NOMINAL = [0.13, 0.22, 0.0086]
STUB_FRAME = "ZZSEAM:T:FRAME"  # a uint16 waveform of rows and columns, seeded from an array file
STUB_FRAME_ROWS, STUB_FRAME_COLUMNS = 4, 6
STUB_FRAME_FILE = "arrays/0123456789abcdef.npy"
#: The periodic pass of the stub view's runner.
STUB_TICK_S = 0.05
#: How long each read of the slow stub takes.
SLOW_PASS_S = 0.25


# =============================================================================
# The stub engine: loaded by the server process, by name
# =============================================================================


def _stub_model_class() -> type:
    """The stub's LUME model class, defined where LUME is imported."""
    from lume.model import LUMEModel
    from lume.variables import ScalarVariable

    class StubModel(LUMEModel):
        """Readbacks read :data:`STUB_READING`; ``delay`` slows every read."""

        def __init__(self, wiring: list[Mapping[str, Any]]) -> None:
            self._variables: dict[str, Any] = {}
            self._defaults: dict[str, float] = {"delay": 0.0}
            for entry in wired_channels(wiring):
                address = str(entry["address"])
                writes = entry.get("direction") == "write"
                self._variables[address] = ScalarVariable(name=address, read_only=not writes)
                if writes:
                    self._defaults[address] = float(entry.get("default", 0.0))
            self._variables["delay"] = ScalarVariable(name="delay", read_only=False)
            self.inputs: dict[str, float] = {}
            self.reset()

        @property
        def supported_variables(self) -> dict[str, Any]:
            return self._variables

        def reset(self) -> None:
            self.inputs = dict(self._defaults)

        def _set(self, values: dict[str, Any]) -> None:
            self.inputs.update({name: float(value) for name, value in values.items()})

        def _get(self, names: list[str]) -> dict[str, Any]:
            time.sleep(self.inputs["delay"])
            return {name: self.inputs.get(name, STUB_READING) for name in names}

    return StubModel


def _stub_build(model: str, wiring: Any, deck: Any, settings: Any, active: Any = None) -> Any:
    del model, deck, active
    if settings and settings.get("fail"):
        raise RuntimeError(settings["fail"])
    return _stub_model_class()(list(wiring))


STUB = SimpleNamespace(build=_stub_build, error_text=lambda exc: str(exc))


def _stub_channel(address: str, owner: str, **fields: Any) -> dict[str, Any]:
    role = fields.pop("role", "readback")
    return {
        "address": address,
        "role": role,
        "pair": None,
        "value_type": fields.pop("value_type", "float"),
        "unit": fields.pop("unit", None),
        "description": None,
        "writable": role == "setpoint",
        "value_range": fields.pop("value_range", None),
        "owner": owner,
        "on": None,
        **fields,
    }


#: The description a build stamps on a stub setpoint and a stub readback.
_DESCRIBED_SETPOINT = {"engine_role": "setpoint", "plane": None, "refresh": "pass"}
_DESCRIBED_READBACK = {"engine_role": "readback", "plane": None, "refresh": "pass"}


def _write_stub_view(root: Path) -> Path:
    """A view of two stub children and the texture; returns its directory."""
    import numpy as np

    from osprey_connectors.simulation.view import BEHAVIOURS_FILE, BEHAVIOURS_SCHEMA, SCHEMAS

    channels = [
        _stub_channel(STUB_RANGE, "M", value_range=[0.0, 1.0], precision=STUB_PRECISION),
        _stub_channel(STUB_SETPOINT, "M", role="setpoint", value_range=[-10.0, 10.0]),
        _stub_channel(STUB_FLAG, "F", value_type="bool"),
        _stub_channel(STUB_MODE, "F", value_type="enum", options=["IDLE", "RUN", "FAULT"]),
        _stub_channel(STUB_COUNT, "texture", value_type="int"),
        _stub_channel(STUB_WAVE, "texture", value_type="waveform", shape=[3]),
        _stub_channel(STUB_PRESSURE, "texture"),
        _stub_channel(STUB_CALM, "texture"),
        _stub_channel(
            STUB_FRAME,
            "texture",
            value_type="waveform",
            element_type="uint16",
            shape=[STUB_FRAME_ROWS, STUB_FRAME_COLUMNS],
        ),
    ]
    stub_models: dict[str, dict[str, Any]] = {
        "M": {
            "settings": {},
            "wiring": [
                {
                    "id": "1",
                    "address": STUB_SETPOINT,
                    "direction": "write",
                    "default": STUB_SETPOINT_START,
                    **_DESCRIBED_SETPOINT,
                },
                {"id": "2", "address": STUB_RANGE, "direction": "read", **_DESCRIBED_READBACK},
            ],
        },
        "F": {
            "settings": {"fail": "the stub has no deck"},
            "wiring": [
                {"id": "3", "address": STUB_FLAG, "direction": "read", **_DESCRIBED_READBACK},
                {"id": "4", "address": STUB_MODE, "direction": "read", **_DESCRIBED_READBACK},
            ],
        },
    }
    models: list[dict[str, Any]] = [
        {"name": name, "engine": STUB_ENGINE, "simulated": True, "deck": None, **model}
        for name, model in sorted(stub_models.items())
    ]
    models.append(
        {
            "name": "texture",
            "engine": "texture",
            "simulated": True,
            "settings": {},
            "deck": None,
            "wiring": [],
        }
    )
    documents = {
        "simulated_models.json": {"models": ["F", "M", "texture"]},
        "addresses.json": {
            "channels": sorted(channel["address"] for channel in channels),
            "status": [f"{STUB_CODE}:SIM:F:STATUS", f"{STUB_CODE}:SIM:M:STATUS"],
        },
        "variables.json": {
            "code": STUB_CODE,
            "models": models,
            "channels": sorted(channels, key=lambda channel: channel["address"]),
        },
        "behaviours.json": {
            "behaviours": {
                STUB_COUNT: {"start": STUB_COUNT_NOMINAL},
                STUB_WAVE: {"start": STUB_WAVE_NOMINAL},
                STUB_PRESSURE: {
                    "start": STUB_PRESSURE_NOMINAL,
                    "alarm_limits": STUB_ALARM_LIMITS,
                },
                STUB_CALM: {"start": 1.0e-9, "alarm_limits": STUB_ALARM_LIMITS},
                STUB_FRAME: {"start_array": STUB_FRAME_FILE},
            }
        },
        "scenarios.json": {"scenarios": [{"name": "nominal"}]},
    }
    view = root / "data" / "simulator"
    view.mkdir(parents=True)
    schemas = {**SCHEMAS, BEHAVIOURS_FILE: BEHAVIOURS_SCHEMA}
    for name, document in documents.items():
        (view / name).write_text(
            json.dumps({"schema": schemas[name], **document}), encoding="utf-8"
        )
    (view / STUB_FRAME_FILE).parent.mkdir()
    np.save(view / STUB_FRAME_FILE, _stub_frame())
    return view


def _stub_frame() -> Any:
    """The frame the stub view seeds: every pixel another number, the last above 32767."""
    import numpy as np

    pixels = np.arange(STUB_FRAME_ROWS * STUB_FRAME_COLUMNS, dtype=np.uint16) * 2800
    return pixels.reshape(STUB_FRAME_ROWS, STUB_FRAME_COLUMNS)


# =============================================================================
# The server process
# =============================================================================


class _Observed:
    """What the server process counts while it serves."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.passes_started = 0
        self.passes_done = 0
        self.solves = 0
        self.chromatic_solves = 0
        self.put_lags: list[int] = []
        self.max_depth = 0
        self.sampling = False
        self.hold_put_cycle = False
        self.tick_queued = threading.Event()


class _PassFault:
    """A one-shot failure of the next model read that follows a ``model.set``."""

    def __init__(self) -> None:
        self.text: str | None = None
        self.values_only = False
        self.after_set = False


class _ReplyFault:
    """A one-shot reply the server cannot send: the next model RPC reply is
    handed to p4p as a plain dict."""

    def __init__(self) -> None:
        self.armed = False


def _count_physics(observed: _Observed) -> None:
    """Count every closed-orbit solve and every chromatic solve in this process."""
    import at
    import lume_pyat.simulator

    solve_orbit = lume_pyat.simulator.solve_orbit
    get_optics = at.get_optics

    def counted_solve(*args: Any, **kwargs: Any) -> Any:
        with observed.lock:
            observed.solves += 1
        return solve_orbit(*args, **kwargs)

    def counted_optics(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("get_chrom"):
            with observed.lock:
                observed.chromatic_solves += 1
        return get_optics(*args, **kwargs)

    lume_pyat.simulator.solve_orbit = counted_solve
    at.get_optics = counted_optics


def _inject_pass_fault(composite: Any, fault: _PassFault) -> None:
    """Make the composite's next read after a ``model.set`` raise ``fault.text``, once."""
    real_get, real_set = composite.get, composite.set

    def set_(values: dict[str, Any]) -> None:
        real_set(values)
        if fault.text is not None and (values or not fault.values_only):
            fault.after_set = True

    def get_(names: Any) -> Any:
        if fault.after_set and fault.text is not None:
            text, fault.text, fault.after_set = fault.text, None, False
            raise RuntimeError(text)
        return real_get(names)

    composite.set = set_
    composite.get = get_


def _fault_periodic_passes(runner: Any, fault: _PassFault) -> None:
    """Make a fault that is not for values alone fail the next periodic pass's read.

    A periodic pass writes nothing, so no ``model.set`` arms the fault for it:
    its slice does.
    """
    periodic_slice = runner._periodic_slice

    def faulted_slice(*args: Any) -> None:
        if fault.text is not None and not fault.values_only:
            fault.after_set = True
        periodic_slice(*args)

    runner._periodic_slice = faulted_slice


def _inject_undeliverable_reply(fault: _ReplyFault) -> None:
    """Make the next model RPC reply one p4p's done refuses, once; every later
    reply is the real one."""
    import osprey.services.virtual_accelerator.serving.model_rpc_handler as handler

    real = handler.surface_reply

    def reply(*args: Any, **kwargs: Any) -> Any:
        value = real(*args, **kwargs)
        if fault.armed:
            fault.armed = False
            return value.todict()
        return value

    handler.surface_reply = reply


def _instrument(runner: Any, observed: _Observed) -> None:
    """Count the run loop's passes and how many each value-carrying item waited.

    A put's cycle can be held open once its put has completed, until a
    periodic pass is queued: the place a cycle is in while it records its
    outcome.
    """
    run_cycle = runner._run_cycle
    put = runner.queue.put

    def counted_cycle(item: dict[str, Any]) -> None:
        with observed.lock:
            observed.passes_started += 1
            if item.get("values") and "_enqueued_at" in item:
                observed.put_lags.append(observed.passes_started - item["_enqueued_at"])
            held = observed.hold_put_cycle and bool(item.get("values"))
            if held:
                observed.hold_put_cycle = False
        try:
            run_cycle(item)
        finally:
            if held:
                observed.tick_queued.wait(COMMAND_TIMEOUT_S)
            with observed.lock:
                observed.passes_done += 1

    def marked_put(item: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        if item.get("values"):
            with observed.lock:
                item["_enqueued_at"] = observed.passes_started
        if runner._periodic_slice in item.get("jobs", ()):
            observed.tick_queued.set()
        put(item, *args, **kwargs)

    def sample() -> None:
        while True:
            depth = runner.queue.qsize()
            with observed.lock:
                if observed.sampling:
                    observed.max_depth = max(observed.max_depth, depth)
            time.sleep(0.005)

    runner._run_cycle = counted_cycle
    runner.queue.put = marked_put
    threading.Thread(target=sample, daemon=True, name="queue-depth-sampler").start()


def _on_loop(runner: Any, job: Callable[[], Any]) -> Any:
    """Run ``job`` on the run loop's thread and return what it returned."""
    done = threading.Event()
    result: list[Any] = []

    def wrapped() -> None:
        try:
            result.append(job())
        finally:
            done.set()

    runner._enqueue({}, jobs=[wrapped])
    if not done.wait(COMMAND_TIMEOUT_S):
        raise TimeoutError("the run loop never reached the job")
    return result[0]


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
    try:
        from osprey_connectors.simulation.composite import Composite

        observed = _Observed()
        if spec["physics"]:
            _count_physics(observed)
        if spec["stub"]:
            real_engine = Composite._engine

            def engine(name: str) -> Any:
                return STUB if name == STUB_ENGINE else real_engine(name)

            Composite._engine = staticmethod(engine)  # type: ignore[method-assign]

        from osprey_connectors.simulation.view import SimulatorView

        view = SimulatorView.open(Path(spec["view"]))
        composite = Composite(view, state_dir=spec["state"], model_log=False)
        fault = _PassFault()
        _inject_pass_fault(composite, fault)
        reply_fault = _ReplyFault()
        _inject_undeliverable_reply(reply_fault)
        fault.text = spec["first_pass_fault"]

        from osprey.services.virtual_accelerator.serving.runner import ModelRunner

        runner = ModelRunner(
            composite,
            view,
            model_write_token=TOKEN,
            tick_interval_s=spec["tick"],
            health_file=Path(spec["health_file"]),
            pvaccess=spec["pvaccess"],
        )
        _fault_periodic_passes(runner, fault)
        _instrument(runner, observed)
        started: dict[str, Any] | None = None
        if spec["first_pass_fault"] is not None:
            # The entrypoint's own start-up: the first pass on this thread,
            # and no run loop after it.
            error = runner.first_pass()
            started = {
                "error": error,
                "last_failed_pass": runner._surface.status()["last_failed_pass"],
                "health": runner._surface.status()["health"],
            }
        else:
            threading.Thread(target=runner._run, daemon=True, name="model-runner-loop").start()
            deadline = time.monotonic() + STARTUP_TIMEOUT_S
            while observed.passes_done < 1:
                if time.monotonic() > deadline:
                    raise TimeoutError("the runner's first pass never finished")
                time.sleep(0.05)
    except BaseException as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        os._exit(1)
    conn.send(("ready", started))

    def counts() -> dict[str, int]:
        with observed.lock:
            return {
                "passes": observed.passes_done,
                "solves": observed.solves,
                "chromatic_solves": observed.chromatic_solves,
            }

    def start_sampling() -> None:
        with observed.lock:
            observed.max_depth = 0
            observed.put_lags.clear()
            observed.sampling = True

    def stop_sampling() -> dict[str, Any]:
        with observed.lock:
            observed.sampling = False
            return {"max_depth": observed.max_depth, "put_lags": list(observed.put_lags)}

    def fail_next_pass(text: str, values_only: bool) -> None:
        fault.values_only = values_only
        fault.after_set = False
        fault.text = text

    def undeliverable_next_reply(armed: bool) -> None:
        reply_fault.armed = armed

    def tick_and_wait() -> None:
        # A pass already under way read some channels before this call, so
        # the pass waited for is one started here, to its recorded outcome.
        while not runner._start_periodic():
            assert runner._periodic_idle.wait(COMMAND_TIMEOUT_S)
        assert runner._periodic_idle.wait(COMMAND_TIMEOUT_S)
        _on_loop(runner, lambda: None)

    def hold_next_put_cycle() -> None:
        observed.tick_queued.clear()
        with observed.lock:
            observed.hold_put_cycle = True

    def bound_ports() -> list[int]:
        # Every local port a socket of this process is bound to, TCP and UDP.
        import psutil

        sockets = psutil.Process().net_connections(kind="inet")
        return sorted({sock.laddr.port for sock in sockets if sock.laddr})

    commands: dict[str, Callable[..., Any]] = {
        "config": lambda: json.loads(json.dumps(runner.config)),
        "tick": runner._start_periodic,
        "tick_and_wait": tick_and_wait,
        "counts": counts,
        "held": lambda names: _on_loop(runner, lambda: composite.held(names)),
        "start_sampling": start_sampling,
        "stop_sampling": stop_sampling,
        "fail_next_pass": fail_next_pass,
        "undeliverable_next_reply": undeliverable_next_reply,
        "hold_next_put_cycle": hold_next_put_cycle,
        "bound_ports": bound_ports,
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
    """A spawned server process and the clients that reach it."""

    def __init__(self, spec: dict[str, Any], view: dict[str, Any], state_dir: Path | None) -> None:
        self.view = view
        self.state_dir = state_dir
        self.channels = {str(c["address"]): c for c in view["channels"]}
        self.started: dict[str, Any] | None = None
        self.health_file = Path(spec["health_file"])
        #: The PVAccess server port and search port this server was given.
        self.pva_ports = (int(spec["pva_port"]), int(spec["pva_broadcast"]))
        context = multiprocessing.get_context("spawn")
        self._conn, child = context.Pipe()
        self._proc = context.Process(target=_serve, args=(spec, child), daemon=True)
        self._proc.start()
        child.close()
        # Searched over TCP, straight at this server: a UDP search needs a
        # broadcast path the venue's network namespace may not offer.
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
        self._await_ready()

    def _await_ready(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while not self._conn.poll(0.5):
            if not self._proc.is_alive():
                raise AssertionError(f"the server process exited ({self._proc.exitcode})")
            if time.monotonic() > deadline:
                raise AssertionError("the server process never served")
        kind, payload = self._conn.recv()
        if kind != "ready":
            raise AssertionError(f"the server process could not serve: {payload}")
        self.started = payload

    def ask(self, name: str, *args: Any) -> Any:
        """Send one command to the server process and return its answer."""
        self._conn.send((name, *args))
        if not self._conn.poll(COMMAND_TIMEOUT_S):
            raise AssertionError(f"the server process did not answer {name!r}")
        kind, payload = self._conn.recv()
        if kind != "ok":
            raise AssertionError(f"the server process failed {name!r}: {payload}")
        return payload

    def rpc(self, verb: str, *, timeout: float = CA_TIMEOUT_S, **fields: Any) -> Any:
        """One model RPC call; the result, or :class:`ModelRpcError` on a refusal."""
        reply = self.pva.rpc(RPC_PV, build_request(verb, **fields), timeout=timeout)
        return parse_reply(reply)

    def pva_get(self, address: str) -> Any:
        """The whole PVAccess value of ``address``, alarm and display included."""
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
def _served(
    view_dir: Path,
    server: str,
    *,
    state_dir: Path | None = None,
    tick_interval_s: float | None = None,
    physics: bool = False,
    stub: bool = False,
    first_pass_fault: str | None = None,
    pvaccess: bool = True,
) -> Iterator[_Server]:
    from osprey_connectors.control_system._ca_loop import get_ca_loop

    with reserved_ports(2) as (pva_port, pva_broadcast):
        spec = {
            "view": str(view_dir),
            "state": None if state_dir is None else str(state_dir),
            "tick": tick_interval_s,
            "ca_port": CA_PORTS[server],
            "pva_port": str(pva_port),
            "pva_broadcast": str(pva_broadcast),
            "physics": physics,
            "stub": stub,
            "first_pass_fault": first_pass_fault,
            "pvaccess": pvaccess,
            "health_file": str(view_dir.parent / f"{server}-health" / "health.json"),
        }
        view = json.loads((view_dir / "variables.json").read_text(encoding="utf-8"))
        _on_ca_loop(get_ca_loop().point_at(CA_CLIENT_ENV))
        served = _Server(spec, view, state_dir)
        try:
            yield served
        finally:
            served.stop()


# =============================================================================
# Client helpers
# =============================================================================


def _wait_until(predicate: Callable[[], Any], timeout: float = SETTLE_TIMEOUT_S) -> Any:
    """Poll ``predicate`` until it is truthy, then return what it returned."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.1)
    return predicate()


def _on_ca_loop(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run one aioca coroutine on the process's CA loop; block for its result."""
    from osprey_connectors.control_system._ca_loop import get_ca_loop

    return get_ca_loop().run_sync(coro, timeout=CA_TIMEOUT_S + 5.0)


def _ca_connects(address: str, timeout: float = CA_TIMEOUT_S) -> bool:
    """Whether ``address`` connects over CA within ``timeout``."""
    import aioca

    return bool(_on_ca_loop(aioca.connect(address, timeout=timeout, throw=False)).ok)


def _plain(value: Any) -> Any:
    """An aioca value as the plain Python value it augments."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int):
        return int(value)
    return str(value)


def _ca(address: str) -> dict[str, Any]:
    """One read over CA, off the wire: value, alarm and time stamp.

    aioca's ``caget`` keeps no monitor cache, so every read is a fresh one.
    """
    import aioca

    reading = _on_ca_loop(
        aioca.caget(address, format=aioca.FORMAT_TIME, timeout=CA_TIMEOUT_S, throw=False)
    )
    assert reading.ok, f"{address} returned nothing over CA"
    return {
        "value": _plain(reading),
        "severity": int(reading.severity),
        "status": int(reading.status),
        "timestamp": float(reading.timestamp),
    }


def _ca_text(address: str) -> str:
    """A char-array text channel's text, read once over CA.

    The server serves a string variable other than an IOC health address as a
    char array, so its text is the array read as a NUL-terminated string
    (``DBR_CHAR_STR``); a ``DBR_STRING`` read of it answers one number per
    character.
    """
    import aioca

    text = _on_ca_loop(
        aioca.caget(address, datatype=aioca.DBR_CHAR_STR, timeout=CA_TIMEOUT_S, throw=False)
    )
    assert text.ok, f"{address} returned nothing over CA"
    return str(text)


def _ca_precision(address: str) -> int:
    """A float channel's display precision, read once over CA."""
    import aioca

    control = _on_ca_loop(
        aioca.caget(address, format=aioca.FORMAT_CTRL, timeout=CA_TIMEOUT_S, throw=False)
    )
    assert control.ok, f"{address} returned nothing over CA"
    return int(control.precision)


def _ca_datatype(address: str) -> int:
    """The native CA type ``address`` is served as."""
    import aioca

    info = _on_ca_loop(aioca.cainfo(address, timeout=CA_TIMEOUT_S, throw=False))
    assert info.ok, f"{address} never connected over CA"
    return int(info.datatype)


#: Run in a process of its own: a process has one CA context, and connecting a
#: connector to a target repoints it under the pytest process's own client.
_CONNECTOR_READ = """
import asyncio, json, os, sys
from osprey_connectors.factory import ConnectorFactory, register_builtin_connectors

async def read(payload):
    register_builtin_connectors()
    connector = await ConnectorFactory.create_control_system_connector(
        payload["section"], control_target="va"
    )
    try:
        reading = await connector.read_channel(payload["address"])
    finally:
        await connector.disconnect()
    if payload.get("alarm"):
        return [reading.metadata.alarm_status, reading.metadata.alarm_severity]
    value = reading.value
    return value.tolist() if hasattr(value, "tolist") else value

value = asyncio.run(read(json.load(sys.stdin)))
sys.stdout.write("\\nOSPREY_READ " + json.dumps(value) + "\\n")
sys.stdout.flush()
os._exit(0)
"""


def _connector_read(server: str, address: str, *, alarm: bool = False) -> Any:
    """``address``'s value as the ``virtual_accelerator`` connector reads it from ``server``.

    With ``alarm``, the read's alarm name and severity in place of its value.
    """
    gateway = {"address": "127.0.0.1", "port": int(CA_PORTS[server]), "use_name_server": False}
    section = {
        "type": "virtual_accelerator",
        "connector": {
            "virtual_accelerator": {"gateways": {"read_only": gateway, "write_access": gateway}}
        },
    }
    done = subprocess.run(
        [sys.executable, "-P", "-c", _CONNECTOR_READ],
        input=json.dumps({"section": section, "address": address, "alarm": alarm}),
        capture_output=True,
        text=True,
        timeout=CA_TIMEOUT_S * 2,
        check=False,
    )
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("OSPREY_READ "):
            return json.loads(line.removeprefix("OSPREY_READ "))
    raise AssertionError(f"the connector read failed: {(done.stdout + done.stderr)[-500:]}")


def _ca_is_long(address: str) -> bool:
    """Whether ``address`` is served as a CA integer (``DBR_LONG``)."""
    import aioca

    info = _on_ca_loop(aioca.cainfo(address, timeout=CA_TIMEOUT_S, throw=False))
    assert info.ok, f"{address} never connected over CA"
    return bool(info.datatype == aioca.DBR_LONG)


def _ca_alarm(address: str) -> tuple[int, int]:
    data = _ca(address)
    return (int(data["severity"]), int(data["status"]))


def _caput(address: str, value: float) -> bool:
    """Write with put-completion; True once the write's pass has finished."""
    import aioca

    done = _on_ca_loop(aioca.caput(address, value, wait=True, timeout=CA_TIMEOUT_S, throw=False))
    return bool(done.ok)


def _pva_alarm(value: Any) -> tuple[int, int]:
    return (int(value["alarm.severity"]), int(value["alarm.status"]))


def _pva_stamp(value: Any) -> float:
    """A PVAccess value's time stamp, in epoch seconds."""
    return float(value["timeStamp.secondsPastEpoch"]) + 1e-9 * float(value["timeStamp.nanoseconds"])


class _Events:
    """How many monitor events one channel delivered on each wire."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts = {"pva": 0, "ca": 0}

    def arrived(self, wire: str) -> None:
        with self._lock:
            self._counts[wire] += 1

    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)


@contextmanager
def _monitored(server: _Server, address: str) -> Iterator[_Events]:
    """Monitor ``address`` on both wires; yields once each has delivered its connect event."""
    import aioca

    events = _Events()

    def on_pva(value: Any) -> None:
        if not isinstance(value, Exception):
            events.arrived("pva")

    async def subscribe() -> Any:
        # On the CA loop: aioca binds a monitor to the loop it is opened on.
        return aioca.camonitor(address, lambda _: events.arrived("ca"), format=aioca.FORMAT_TIME)

    async def unsubscribe() -> None:
        ca_monitor.close()

    pva_monitor = server.pva.monitor(address, on_pva, notify_disconnect=False)
    ca_monitor = _on_ca_loop(subscribe())
    try:
        connected = _wait_until(lambda: all(events.counts().values()), timeout=CA_TIMEOUT_S)
        assert connected, f"{address}: a monitor never delivered its connect event"
        yield events
    finally:
        pva_monitor.close()
        _on_ca_loop(unsubscribe())


def _assert_safety_config(
    config: Mapping[str, Any],
    view: Mapping[str, Any],
    limits: Mapping[str, Mapping[str, Any]] | None,
) -> None:
    """The applied configuration: the safety keys, each mode, band and precision.

    A setpoint's band is the limits record's ``[min_value, max_value]`` when the
    record states both bounds, and nothing otherwise; with ``limits`` ``None``
    it is the view's own.
    """
    assert {key: config[key] for key in SAFETY} == SAFETY
    channels = {str(c["address"]): c for c in view["channels"]}
    variables = config["variables"]
    assert set(channels) <= set(variables)
    for address, channel in channels.items():
        entry = variables[address]
        setpoint = channel["role"] == "setpoint"
        assert entry["mode"] == ("rw" if setpoint and channel["writable"] is True else "ro"), (
            address
        )
        if setpoint:
            if limits is None:
                band = channel["value_range"]
            else:
                record = limits.get(address, {})
                bounds = (record.get("min_value"), record.get("max_value"))
                band = None if None in bounds else list(bounds)
            assert entry.get("value_range") == band, address
        else:
            assert "value_range" not in entry, address
        if channel.get("value_type", "float") == "float":
            stated = channel.get("precision")
            assert entry["precision"] == (FLOAT_PRECISION if stated is None else stated), address
        else:
            assert "precision" not in entry, address


def _limits_records(document: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The limits view's records by address, its schema version left out."""
    return {address: record for address, record in document.items() if isinstance(record, dict)}


# =============================================================================
# Names in two separator conventions, served verbatim
# =============================================================================


@pytest.fixture(scope="class")
def names_build(tmp_path_factory: pytest.TempPathFactory) -> BuiltProject:
    """The names tree built through ``osprey build`` under a mock control system."""
    repo = init_project(tmp_path_factory.mktemp("names"), "hello-world", "names")
    facility_dir = repo / repo_layout.entry("facility").path
    shutil.rmtree(facility_dir)
    write_tree(facility_dir, NAMES_TREE)
    profile_file = repo / "profile.yml"
    profile = yaml.safe_load(profile_file.read_text(encoding="utf-8"))
    profile["config"] = {
        **(profile.get("config") or {}),
        "control_system.type": "virtual_accelerator",
        "control_system.connector.virtual_accelerator.serving": "in_process",
    }
    profile_file.write_text(yaml.safe_dump(profile, sort_keys=True), encoding="utf-8")
    result = run_build(repo)
    assert result.exit_code == 0, result.output
    return BuiltProject(repo)


@pytest.fixture(scope="class")
def names_server(names_build: BuiltProject) -> Iterator[_Server]:
    with _served(names_build.build_dir / "data" / "simulator", "names") as served:
        yield served


class TestNamesServedVerbatim:
    """A tree with no physics model: its names, its bands, no alarm at boot."""

    def test_als_shaped_names_served_verbatim_no_alarm(self, names_server: _Server) -> None:
        for address in NAMES:
            assert _ca_connects(address), f"{address} never connected over CA"
        assert _ca_connects(COLLAPSED, timeout=5.0) is False

        assert _ca(SR_READBACK)["value"] == 12.5
        assert _ca(BTS_READBACK)["value"] == 0.25
        for address in NAMES:
            assert _ca_alarm(address) == NO_ALARM, address
            assert int(names_server.pva_get(address)["alarm.severity"]) == 0, address

        assert _caput(SR_SETPOINT, 13.0)
        echo = _ca(SR_READBACK)
        assert (echo["value"], (echo["severity"], echo["status"])) == (13.0, NO_ALARM)

    def test_every_served_ca_record_has_a_value_at_attach(self, names_server: _Server) -> None:
        """No Channel Access record is served undefined because nothing has posted it.

        The CA server creates every record in the ``UDF``/``INVALID`` alarm
        state and keeps it there until the record is posted once; a client
        write posts it, and so does a value source, but a setpoint nobody
        writes and its echoed readback have neither. The start-up pass is what
        posts them. The set checked is every channel the view serves, not a
        hand-picked list, so a channel added to the tree is held to this too;
        ``BTS_SETPOINT`` and its readback are written by no test in this class.
        """
        assert names_server.channels, "the view serves no channel"
        for address in names_server.channels:
            reading = _ca(address)
            assert reading["value"] is not None, address
            assert (reading["severity"], reading["status"]) == NO_ALARM, address

    def test_the_applied_config_holds_the_safety_keys_and_the_limits_bands(
        self, names_server: _Server, names_build: BuiltProject
    ) -> None:
        limits = json.loads(
            (names_build.build_dir / "data" / "channel_limits.json").read_text(encoding="utf-8")
        )

        config = names_server.ask("config")

        _assert_safety_config(config, names_server.view, _limits_records(limits))
        assert config["variables"][SR_SETPOINT]["value_range"] == [0.0, 20.0]
        assert config["variables"][BTS_SETPOINT]["value_range"] == [-1.0, 1.0]


# =============================================================================
# The demo: a pyAT child beside the texture
# =============================================================================


@pytest.fixture(scope="class")
def demo_files(built_demo: BuiltProject) -> dict[str, bytes]:
    files: dict[str, bytes] = built_demo.outputs[0].files
    return files


@pytest.fixture(scope="class")
def demo_server(
    demo_files: dict[str, bytes], tmp_path_factory: pytest.TempPathFactory
) -> Iterator[_Server]:
    root = tmp_path_factory.mktemp("demo")
    prefix = "data/simulator/"
    view_dir = root / "data" / "simulator"
    for name, data in demo_files.items():
        if name.startswith(prefix):
            target = view_dir / name[len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    scenarios_file = view_dir / "scenarios.json"
    scenarios = json.loads(scenarios_file.read_text(encoding="utf-8"))
    scenarios["scenarios"].append({"name": UNSTABLE, "overrides": UNSTABLE_QUADRUPOLE})
    scenarios_file.write_text(json.dumps(scenarios), encoding="utf-8")
    state_dir = root / "state"
    state_dir.mkdir()
    with _served(view_dir, "demo", state_dir=state_dir, physics=True) as served:
        yield served


@contextmanager
def _sr_failed(server: _Server) -> Iterator[None]:
    """Serve the demo with its pyAT child failed, then serve it healthy again."""
    assert server.state_dir is not None
    active = server.state_dir / "active_scenarios"
    active.write_text(f"{UNSTABLE}\n", encoding="utf-8")
    try:
        _tick_and_wait(server)
        yield
    finally:
        active.unlink()
        _tick_and_wait(server)


def _tick_and_wait(server: _Server) -> None:
    """Run one periodic pass and return once it has published every channel.

    A CA read is answered from the server's own copy of each value, which a
    pass sets one channel at a time, so a read made during a pass can see one
    channel moved and the next not yet. The pass waited for is the one queued
    here: a put completes before its own cycle ends, so a count of finished
    cycles taken after a put can still be one short, and the next cycle to
    finish would then be the put's.
    """
    server.ask("tick_and_wait")


class TestDemoComposite:
    """The demo's composite served whole: write safety, physics and the model RPC."""

    def test_the_applied_config_holds_the_safety_keys_and_every_setpoint_band(
        self, demo_server: _Server, demo_files: dict[str, bytes]
    ) -> None:
        limits = _limits_records(json.loads(demo_files["data/channel_limits.json"]))

        config = demo_server.ask("config")

        _assert_safety_config(config, demo_server.view, limits)
        assert config["variables"][CORRECTOR]["value_range"] == [-12.0, 12.0]

    def test_a_corrector_put_publishes_orbit_and_tunes_and_chromaticity_next_tick(
        self, demo_server: _Server
    ) -> None:
        before = demo_server.ask("counts")
        orbit_before = _ca(BPM_X)["value"]
        put_at = time.time()

        assert _caput(CORRECTOR, 1.5)

        after_put = demo_server.ask("counts")
        for address in (BPM_X, *TUNES):
            assert _ca(address)["timestamp"] >= put_at, address
        for address in CHROMATICITY:
            assert _ca(address)["timestamp"] < put_at, address
        assert _ca(BPM_X)["value"] != orbit_before
        assert after_put["solves"] > before["solves"]
        assert after_put["chromatic_solves"] == before["chromatic_solves"]

        tick_at = time.time()
        demo_server.ask("tick")

        def published_since_tick(address: str) -> bool:
            stamp: float = _ca(address)["timestamp"]
            return stamp >= tick_at

        for address in CHROMATICITY:
            assert _wait_until(partial(published_since_tick, address)), address
        after_tick = demo_server.ask("counts")
        assert after_tick["chromatic_solves"] - after_put["chromatic_solves"] == 1

    def test_neither_a_corrector_put_nor_the_periodic_pass_posts_on_an_unrelated_setpoint(
        self, demo_server: _Server
    ) -> None:
        corrector = demo_server.channels[CORRECTOR]
        unrelated = sorted(
            address
            for address, channel in demo_server.channels.items()
            if channel.get("role") == "setpoint"
            and channel.get("writable")
            and channel.get("value_type") == "float"
            and channel.get("owner") == corrector["owner"]
            and address != CORRECTOR
        )[0]
        readback = str(corrector["pair"])
        readback_before = _ca(readback)["value"]
        held = _ca(CORRECTOR)["value"]
        target = 0.75 if abs(held - 0.75) > 0.1 else -0.75

        with _monitored(demo_server, unrelated) as events:
            connected = events.counts()
            put_at = time.time()
            assert _caput(CORRECTOR, target)
            assert _wait_until(lambda: _ca(readback)["value"] != readback_before), readback
            time.sleep(2.0)
            after_put = events.counts()
            stamps_after_put = (_pva_stamp(demo_server.pva_get(unrelated)), _ca(unrelated))

            _tick_and_wait(demo_server)
            after_tick = events.counts()
            stamps_after_tick = (_pva_stamp(demo_server.pva_get(unrelated)), _ca(unrelated))

            # The monitor was live throughout: a put of the held value is posted.
            assert _caput(unrelated, _ca(unrelated)["value"])
            posted = _wait_until(lambda: events.counts()["pva"] > connected["pva"])

        assert after_put == connected
        assert stamps_after_put[0] < put_at
        assert stamps_after_put[1]["timestamp"] < put_at
        # The periodic pass read the setpoint and found it as the clients hold it.
        assert after_tick == connected
        assert stamps_after_tick[0] < put_at
        assert stamps_after_tick[1]["timestamp"] < put_at
        assert posted, f"{unrelated}: its own put posted nothing on PVAccess"

    def test_a_put_of_the_held_value_still_publishes_the_setpoint(
        self, demo_server: _Server
    ) -> None:
        held = demo_server.pva_get(CORRECTOR)
        stamp_before = _pva_stamp(held)

        assert _caput(CORRECTOR, float(held["value"]))

        after = demo_server.pva_get(CORRECTOR)
        assert float(after["value"]) == float(held["value"])
        assert _pva_stamp(after) > stamp_before
        assert _ca(CORRECTOR)["timestamp"] > stamp_before

    def test_an_rpc_offset_fault_moves_the_ca_reading_before_the_reply(
        self, demo_server: _Server
    ) -> None:
        before = _ca(BPM_X)["value"]
        try:
            written = demo_server.rpc("set", values={BPM_OFFSET: OFFSET_MM}, token=TOKEN)
            after = _ca(BPM_X)["value"]
        finally:
            demo_server.rpc("set", values={BPM_OFFSET: 0.0}, token=TOKEN)

        assert written == [BPM_OFFSET]
        assert after - before == pytest.approx(-OFFSET_MM, abs=READING_TOLERANCE_MM)

    def test_a_pass_raising_after_a_fault_set_gives_an_error_reply(
        self, demo_server: _Server
    ) -> None:
        demo_server.ask("fail_next_pass", "the pass failed on purpose", False)
        try:
            with pytest.raises(ModelRpcError, match="the pass failed on purpose"):
                demo_server.rpc("set", values={BPM_OFFSET: OFFSET_MM}, token=TOKEN)
            status = demo_server.rpc("status")
        finally:
            demo_server.rpc("set", values={BPM_OFFSET: 0.0}, token=TOKEN)

        assert "the pass failed on purpose" in status["last_refused_write"]
        assert "the pass failed on purpose" in status["last_failed_pass"]["error"]

    def test_a_refused_put_alarms_its_setpoint_until_the_next_periodic_pass(
        self, demo_server: _Server
    ) -> None:
        held = _ca(CORRECTOR)["value"]
        target = 0.75 if abs(held - 0.75) > 0.1 else -0.75
        demo_server.ask("fail_next_pass", "the pass failed on purpose", False)

        _caput(CORRECTOR, target)
        refused = _ca(CORRECTOR)
        _tick_and_wait(demo_server)
        restated = _ca(CORRECTOR)

        assert (refused["severity"], refused["status"]) == CA_WRITE
        assert restated["value"] == held
        assert (restated["severity"], restated["status"]) == NO_ALARM

    @pytest.mark.usefixtures("demo_server")
    def test_an_out_of_band_ca_put_is_refused_and_not_clamped(self) -> None:
        held = _ca(CORRECTOR)["value"]

        _caput(CORRECTOR, 20.0)
        refused = _ca(CORRECTOR)

        assert refused["value"] == held
        assert (refused["severity"], refused["status"]) == CA_WRITE

    def test_an_out_of_band_pva_put_is_refused_and_not_clamped(self, demo_server: _Server) -> None:
        from p4p.client.thread import RemoteError

        held = _ca(CORRECTOR)["value"]

        with pytest.raises(RemoteError):
            demo_server.pva.put(CORRECTOR, {"value": -20.0}, timeout=CA_TIMEOUT_S)

        assert _ca(CORRECTOR)["value"] == held

    def test_a_tick_waited_for_behind_a_put_still_ending_its_cycle_restates_the_setpoint(
        self, demo_server: _Server
    ) -> None:
        held = _ca(CORRECTOR)["value"]
        target = 0.75 if abs(held - 0.75) > 0.1 else -0.75
        demo_server.ask("fail_next_pass", "the pass failed on purpose", False)
        # The put completes before its cycle ends: the outcome is recorded after it.
        demo_server.ask("hold_next_put_cycle")

        _caput(CORRECTOR, target)
        _tick_and_wait(demo_server)
        restated = _ca(CORRECTOR)

        assert restated["value"] == held
        assert (restated["severity"], restated["status"]) == NO_ALARM

    def test_a_failed_tick_pass_is_reported_by_status(self, demo_server: _Server) -> None:
        demo_server.ask("fail_next_pass", "the tick failed on purpose", False)

        _tick_and_wait(demo_server)
        status = demo_server.rpc("status")

        assert status["last_failed_pass"]["error"] == "the tick failed on purpose"
        assert 0.0 <= status["last_failed_pass"]["uptime_s"] <= status["uptime_s"]
        assert status["health"]["state"] == "degraded"
        assert status["health"]["passes_failed"] >= 1

    def test_passes_failing_beyond_the_tolerance_flip_the_record_to_failed_and_a_success_restores_serving(
        self, demo_server: _Server
    ) -> None:
        tolerance = demo_server.ask("config")["failed_pass_tolerance"]
        for _ in range(tolerance + 1):
            demo_server.ask("fail_next_pass", "the tick failed on purpose", False)
            _tick_and_wait(demo_server)

        failed = demo_server.rpc("status")["health"]
        failed_file = json.loads(demo_server.health_file.read_text(encoding="utf-8"))

        _tick_and_wait(demo_server)
        restored = demo_server.rpc("status")["health"]
        restored_file = json.loads(demo_server.health_file.read_text(encoding="utf-8"))

        assert failed["state"] == "failed"
        assert failed["consecutive_failed"] > tolerance
        assert failed_file["state"] == "failed"
        assert restored["state"] == "serving"
        assert restored["consecutive_failed"] == 0
        assert restored["passes_failed"] == failed["passes_failed"]
        assert restored["last_pass"]["outcome"] == "ok"
        assert restored_file == restored

    def test_a_failed_pyat_childs_in_range_float_reports_udf_on_both_wires(
        self, demo_server: _Server
    ) -> None:
        with _sr_failed(demo_server):
            reading = _ca(CORRECTOR)
            pva = demo_server.pva_get(CORRECTOR)
            status = _ca_text(SR_STATUS)

        assert -12.0 <= reading["value"] <= 12.0
        assert (reading["severity"], reading["status"]) == CA_UDF
        assert -12.0 <= pva["value"] <= 12.0
        assert _pva_alarm(pva) == PVA_UDF
        assert status != "ok"

    def test_a_put_that_loses_the_closed_orbit_lands_and_alarms_the_readings_on_both_wires(
        self, demo_server: _Server
    ) -> None:
        ((quadrupole, unstable),) = UNSTABLE_QUADRUPOLE.items()
        held = _ca(quadrupole)["value"]
        health_before = demo_server.rpc("status")["health"]

        try:
            taken = _caput(quadrupole, unstable)
            setpoint = _ca(quadrupole)
            reading = _ca(BPM_X)
            pva = demo_server.pva_get(BPM_X)
            status = _ca_text(SR_STATUS)
            # A further put is taken while there is no closed orbit.
            target = 0.75 if abs(_ca(CORRECTOR)["value"] - 0.75) > 0.1 else -0.75
            corrector_before = _ca(CORRECTOR)["value"]
            middle = _caput(CORRECTOR, target)
            corrector = _ca(CORRECTOR)
            still = _ca(BPM_X)
            _caput(CORRECTOR, corrector_before)
        finally:
            back = _caput(quadrupole, held)
        restored = _ca(BPM_X)
        restored_pva = demo_server.pva_get(BPM_X)
        health_after = demo_server.rpc("status")["health"]

        # The put landed: the setpoint holds what was written and carries no alarm.
        assert taken and middle and back
        assert setpoint["value"] == pytest.approx(unstable)
        assert (setpoint["severity"], setpoint["status"]) == NO_ALARM
        assert corrector["value"] == pytest.approx(target)
        assert (corrector["severity"], corrector["status"]) == NO_ALARM
        # The beam reading has no value and says so on both wires, not a bare NaN.
        assert math.isnan(reading["value"])
        assert (reading["severity"], reading["status"]) == CA_UDF
        assert math.isnan(pva["value"])
        assert _pva_alarm(pva) == PVA_UDF
        assert math.isnan(still["value"])
        assert (still["severity"], still["status"]) == CA_UDF
        # The status channel carries the reason; no pass failed on the way.
        assert status != "ok"
        assert "one-turn" in status or "closed orbit" in status
        assert health_after["passes_failed"] == health_before["passes_failed"]
        # The next good pass clears it.
        assert math.isfinite(restored["value"])
        assert (restored["severity"], restored["status"]) == NO_ALARM
        assert _pva_alarm(restored_pva) == NO_ALARM
        assert _ca_text(SR_STATUS) == "ok"

    def test_a_rejected_write_on_a_failed_child_costs_no_solve(self, demo_server: _Server) -> None:
        with _sr_failed(demo_server):
            before = demo_server.ask("counts")
            with pytest.raises(ModelRpcError, match="has failed"):
                demo_server.rpc("set", values={BPM_OFFSET: OFFSET_MM}, token=TOKEN)
            after = demo_server.ask("counts")

        assert after["passes"] > before["passes"]
        assert after["solves"] == before["solves"]

    def test_the_engineer_channel_reads_as_its_text_on_both_wires(
        self, demo_server: _Server
    ) -> None:
        import aioca

        assert _ca(SR_ENGINEER)["value"] == DEMO_ENGINEER
        assert _ca_datatype(SR_ENGINEER) == aioca.DBR_STRING
        assert demo_server.pva_get(SR_ENGINEER)["value"] == DEMO_ENGINEER

    def test_an_engineer_read_through_the_real_connector_is_its_text(
        self,
        demo_server: _Server,  # noqa: ARG002 - the fixture is the server being read
    ) -> None:
        assert _connector_read("demo", SR_ENGINEER) == DEMO_ENGINEER

    def test_the_status_channel_stays_a_char_array(self, demo_server: _Server) -> None:  # noqa: ARG002
        import aioca

        # The text is whatever the model's last pass reported, so a sibling test's
        # scenario may have changed it; the wire type is what this test pins.
        text = _ca_text(SR_STATUS)
        assert isinstance(text, str) and text
        assert _ca_datatype(SR_STATUS) == aioca.DBR_CHAR


# =============================================================================
# Stub children: each kind of output, and the run loop under load
# =============================================================================


@pytest.fixture(scope="class")
def stub_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Server]:
    view_dir = _write_stub_view(tmp_path_factory.mktemp("stub"))
    with _served(view_dir, "stub", tick_interval_s=STUB_TICK_S, stub=True) as served:
        yield served


class TestStubComposite:
    """Stub children: their outputs' alarms and types, a slow pass, a failed pass."""

    def test_the_applied_config_holds_the_safety_keys_and_the_precision_served(
        self, stub_server: _Server
    ) -> None:
        config = stub_server.ask("config")

        _assert_safety_config(config, stub_server.view, None)
        assert config["variables"][STUB_RANGE]["precision"] == STUB_PRECISION
        assert _ca_precision(STUB_RANGE) == STUB_PRECISION
        assert int(stub_server.pva_get(STUB_RANGE)["display.precision"]) == STUB_PRECISION
        # A float channel stating no precision is served the default, not CA's 0.
        assert _ca_precision(STUB_SETPOINT) == FLOAT_PRECISION

    def test_both_transports_bind_the_pvaccess_ports(self, stub_server: _Server) -> None:
        # The counterpart of the Channel Access only server below: the probe
        # that finds no PVAccess socket there finds both of them here.
        assert set(stub_server.pva_ports) <= set(stub_server.ask("bound_ports"))

    def test_a_child_failed_at_build_names_its_error_on_its_status_channel(
        self, stub_server: _Server
    ) -> None:
        failed = f"{STUB_CODE}:SIM:F:STATUS"
        serving = f"{STUB_CODE}:SIM:M:STATUS"

        assert _ca_text(failed) == "the stub has no deck"
        assert stub_server.pva_get(failed)["value"] == "the stub has no deck"
        assert _ca_text(serving) == "ok"

    def test_a_status_read_through_the_real_connector_names_the_failed_child(
        self,
        stub_server: _Server,  # noqa: ARG002 - the fixture is the server being read
    ) -> None:
        """The read ``sim status --target`` and the health category make, end to end."""
        from osprey.simulation.status import read_in_child

        port = int(CA_PORTS["stub"])
        gateway = {"address": "127.0.0.1", "port": port, "use_name_server": False}
        section = {
            "type": "virtual_accelerator",
            "connector": {
                "virtual_accelerator": {"gateways": {"read_only": gateway, "write_access": gateway}}
            },
        }
        addresses = {model: f"{STUB_CODE}:SIM:{model}:STATUS" for model in ("F", "M")}

        statuses = asyncio.run(
            read_in_child(
                section, "va", ["F", "M"], addresses, config_path=None, timeout_s=CA_TIMEOUT_S * 2
            )
        )

        assert statuses == {"F": "the stub has no deck", "M": "ok"}

    def test_a_failed_childs_bool_and_enum_outputs_are_invalid(self, stub_server: _Server) -> None:
        for address in (STUB_FLAG, STUB_MODE):
            assert _ca_alarm(address) == CA_UDF, address
            assert _pva_alarm(stub_server.pva_get(address)) == PVA_UDF, address

    def test_a_healthy_childs_out_of_range_float_alarms_on_pva_only(
        self, stub_server: _Server
    ) -> None:
        reading = _ca(STUB_RANGE)
        pva = stub_server.pva_get(STUB_RANGE)

        assert (reading["value"], (reading["severity"], reading["status"])) == (
            STUB_READING,
            NO_ALARM,
        )
        assert (pva["value"], _pva_alarm(pva)) == (STUB_READING, PVA_RANGE)

    def test_a_float_beyond_its_warning_limit_is_in_minor_alarm_on_both_wires(
        self, stub_server: _Server
    ) -> None:
        reading = _ca(STUB_PRESSURE)
        pva = stub_server.pva_get(STUB_PRESSURE)

        assert reading["value"] == pytest.approx(STUB_PRESSURE_NOMINAL)
        assert (reading["severity"], reading["status"]) == CA_HIGH
        assert (_pva_alarm(pva), pva["alarm.message"]) == (PVA_HIGH, "HIGH")

    def test_a_float_inside_its_alarm_limits_is_in_no_alarm_on_both_wires(
        self, stub_server: _Server
    ) -> None:
        assert _ca_alarm(STUB_CALM) == NO_ALARM
        assert _pva_alarm(stub_server.pva_get(STUB_CALM)) == NO_ALARM

    def test_a_limit_alarm_read_through_the_real_connector_is_its_name_and_severity(
        self,
        stub_server: _Server,  # noqa: ARG002
    ) -> None:
        assert _connector_read("stub", STUB_PRESSURE, alarm=True) == ["HIGH", 1]

    def test_an_int_channel_is_an_int_on_both_wires(self, stub_server: _Server) -> None:
        pva = stub_server.pva_get(STUB_COUNT)

        assert stub_server.channels[STUB_COUNT]["value_type"] == "int"
        assert (pva.type()["value"], pva["value"]) == ("i", STUB_COUNT_NOMINAL)
        assert (_ca_is_long(STUB_COUNT), _ca(STUB_COUNT)["value"]) == (True, STUB_COUNT_NOMINAL)

    def test_a_float_waveform_is_served_on_both_wires_and_a_put_still_lands(
        self, stub_server: _Server
    ) -> None:
        ca = _ca(STUB_WAVE)["value"]
        pva = stub_server.pva_get(STUB_WAVE)["value"]
        target = _ca(STUB_SETPOINT)["value"] + 0.5

        assert list(ca) == pytest.approx(STUB_WAVE_NOMINAL)
        assert list(pva) == pytest.approx(STUB_WAVE_NOMINAL)
        assert _caput(STUB_SETPOINT, target)
        assert _ca(STUB_SETPOINT)["value"] == pytest.approx(target)

    def test_a_uint16_frame_from_an_array_file_is_served_in_its_type_and_shape(
        self, stub_server: _Server
    ) -> None:
        import aioca
        import numpy as np

        frame = _stub_frame()
        pva = stub_server.pva_get(STUB_FRAME)
        info = _on_ca_loop(aioca.cainfo(STUB_FRAME, timeout=CA_TIMEOUT_S, throw=False))

        assert stub_server.channels[STUB_FRAME]["element_type"] == "uint16"
        # PVAccess: the union member is the element type, and the dimensions run
        # fastest first, columns before rows, as a standard client reads them.
        assert np.asarray(pva["value"]).dtype == np.uint16
        assert np.asarray(pva["value"]).tolist() == frame.reshape(-1).tolist()
        assert [int(dimension["size"]) for dimension in pva["dimension"]] == [
            STUB_FRAME_COLUMNS,
            STUB_FRAME_ROWS,
        ]
        # Channel Access has no unsigned 16-bit type: the frame is an array of longs.
        assert info.ok and info.datatype == aioca.DBR_LONG
        assert info.count == frame.size
        assert _ca(STUB_FRAME)["value"] == frame.reshape(-1).tolist()

    def test_ticks_coalesce_under_a_slow_stub_and_a_put_lands_within_two_passes(
        self, stub_server: _Server
    ) -> None:
        stub_server.rpc("set", values={STUB_DELAY: SLOW_PASS_S}, token=TOKEN)
        try:
            stub_server.ask("start_sampling")
            time.sleep(20 * STUB_TICK_S)
            assert _caput(STUB_SETPOINT, 2.5)
            time.sleep(4 * SLOW_PASS_S)
            observed = stub_server.ask("stop_sampling")
        finally:
            stub_server.rpc("set", values={STUB_DELAY: 0.0}, token=TOKEN)

        assert observed["max_depth"] <= 2
        assert observed["put_lags"] and max(observed["put_lags"]) <= 2
        assert _wait_until(lambda: _ca(STUB_SETPOINT)["value"] == 2.5)

    def test_a_pass_raising_after_an_accepted_put_leaves_the_pre_put_input(
        self, stub_server: _Server
    ) -> None:
        held = stub_server.ask("held", [STUB_SETPOINT])[STUB_SETPOINT]
        stub_server.ask("fail_next_pass", "the read after the put failed", True)

        assert _caput(STUB_SETPOINT, held + 3.0)

        assert stub_server.ask("held", [STUB_SETPOINT]) == {STUB_SETPOINT: held}
        assert _ca(STUB_SETPOINT)["value"] == held
        assert not math.isclose(_ca(STUB_SETPOINT)["value"], held + 3.0)

    def test_a_reply_p4p_refuses_is_answered_by_the_server_timeout_before_the_clients_deadline(
        self, stub_server: _Server
    ) -> None:
        """The first done raises, the call stays open, and the server's own timeout is
        the answer the client receives -- not silence until the client gives up. The
        server serves on afterwards."""
        stub_server.ask("undeliverable_next_reply", True)
        started = time.monotonic()
        try:
            with pytest.raises(ModelRpcError) as refused:
                stub_server.rpc("info", timeout=RPC_TIMEOUT_S + CA_TIMEOUT_S)
        finally:
            stub_server.ask("undeliverable_next_reply", False)
        elapsed = time.monotonic() - started

        assert str(refused.value) == ERR_TIMEOUT
        assert elapsed < RPC_TIMEOUT_S + CA_TIMEOUT_S
        assert stub_server.rpc("info")


def test_a_failing_start_up_pass_is_what_first_pass_returns(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    view_dir = _write_stub_view(tmp_path_factory.mktemp("first_pass"))

    with _served(
        view_dir, "first_pass", stub=True, first_pass_fault="the start-up pass failed"
    ) as served:
        started = served.started

    assert started is not None
    assert started["error"] == "the start-up pass failed"
    assert started["last_failed_pass"]["error"] == "the start-up pass failed"
    assert started["health"]["state"] == "degraded"
    assert started["health"]["passes_failed"] == 1
    assert started["health"]["last_pass"]["outcome"] == "failed"


def test_channel_access_alone_serves_without_a_pvaccess_socket(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    view_dir = _write_stub_view(tmp_path_factory.mktemp("ca_only"))

    with _served(
        view_dir, "ca_only", tick_interval_s=STUB_TICK_S, stub=True, pvaccess=False
    ) as served:
        config = served.ask("config")
        setpoint = _ca(STUB_SETPOINT)
        assert _caput(STUB_SETPOINT, STUB_SETPOINT_START + 1.0)
        written = _wait_until(
            lambda: _ca(STUB_SETPOINT)["value"] == pytest.approx(STUB_SETPOINT_START + 1.0)
        )
        served.ask("tick_and_wait")
        bound = set(served.ask("bound_ports"))
        health = json.loads(served.health_file.read_text(encoding="utf-8"))
        with pytest.raises(TimeoutError):
            served.rpc("status", timeout=2.0)

    assert config["protocol"] == ["ca"]
    assert setpoint["value"] == pytest.approx(STUB_SETPOINT_START)
    assert written
    # Channel Access is served, and neither PVAccess port is bound.
    assert int(CA_PORTS["ca_only"]) in bound
    assert not bound & set(served.pva_ports)
    # The health record is kept without the PVAccess side.
    assert health["state"] == "serving"
    assert health["passes_failed"] == 0
