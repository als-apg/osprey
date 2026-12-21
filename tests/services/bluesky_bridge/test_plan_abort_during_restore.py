"""An abort that lands while a shipped plan is restoring a corrector.

The queue server aborts a running plan in two steps: an immediate pause, then
an abort of the paused plan. The pause cancels the Run Engine's wait on the
move in flight; the abort then throws `bluesky.utils.RequestAbort` into the plan at that same
point. ``RequestAbort`` subclasses ``Exception``, so a restore wrapped in
``except Exception`` used to swallow it: `orm` logged a failed restore and went
on to sweep the next corrector, and `orbit_bump_sweep` finished as a failed run
instead of an aborted one.

These tests run the real generators on a real `RunEngine` and pause it from a
second thread while a restore move is in flight, exactly as the queue server
does, then abort.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from bluesky import RunEngine
from bluesky.utils import RunEngineInterrupted
from ophyd_async.core import AsyncStatus

from osprey.services.bluesky_bridge.devices._connect import connect_all
from osprey.services.bluesky_bridge.devices.mock import MockReadable, MockSettable
from osprey.services.bluesky_bridge.plans_core.orbit_bump_sweep import (
    PARAMS as BumpParams,
)
from osprey.services.bluesky_bridge.plans_core.orbit_bump_sweep import (
    _profile_scales,
)
from osprey.services.bluesky_bridge.plans_core.orbit_bump_sweep import (
    build_plan as bump_plan,
)
from osprey.services.bluesky_bridge.plans_core.orm import PARAMS as ORMParams
from osprey.services.bluesky_bridge.plans_core.orm import build_plan as orm_plan

#: How long the interrupted move waits for the Run Engine to report itself
#: paused before the test gives up on the pause ever landing.
_PAUSE_DEADLINE_S = 5.0


class _PausedMidRestore(MockSettable):
    """A corrector whose first move to ``pause_on`` is interrupted.

    ``pause_on`` defaults to the corrector's working point, so by default the
    interrupted move is the first restore. That move asks the Run Engine for an immediate pause from another thread
    and completes its write only once the Run Engine is paused, so the abort
    that follows lands on the plan while it waits on this very restore, as it
    does on a corrector whose readback is still settling. Every other move,
    a second restore included, completes as `MockSettable`'s does.

    The interrupted move sets ``move_ended`` when it is over. The Run Engine
    stays paused only until the test aborts it, so the test waits for that
    event first: a move still looking for the paused state after the abort
    would never see it, and would fail on the Run Engine's loop long after
    its test had passed.
    """

    def __init__(self, name: str, initial_value: float, pause_on: float | None = None) -> None:
        super().__init__(name=name, initial_value=initial_value)
        self.pause_on = initial_value if pause_on is None else pause_on
        self.run_engine: RunEngine | None = None
        self.interrupted = False
        self.move_ended = threading.Event()

    @AsyncStatus.wrap
    async def set(self, value: float) -> None:
        if value != self.pause_on or self.interrupted:
            await self.setpoint.set(value)
            self._set_readback(value)
            return
        run_engine = self.run_engine
        assert run_engine is not None
        self.interrupted = True
        try:
            threading.Thread(
                target=run_engine.request_pause, kwargs={"defer": False}, daemon=True
            ).start()
            deadline = time.monotonic() + _PAUSE_DEADLINE_S
            while run_engine.state != "paused":
                if time.monotonic() > deadline:
                    raise RuntimeError("the Run Engine never paused")
                await asyncio.sleep(0.01)
            await self.setpoint.set(value)
            self._set_readback(value)
        finally:
            self.move_ended.set()


def _pause_then_abort(run_engine: RunEngine, plan: Any, paused_by: _PausedMidRestore) -> None:
    """Run *plan* until *paused_by* pauses it, then abort it as the queue server does.

    The abort waits for the interrupted move to end, so no move of this test
    is still running on the Run Engine's loop when the test returns.
    """
    with pytest.raises(RunEngineInterrupted):
        run_engine(plan)
    assert run_engine.state == "paused"
    assert paused_by.move_ended.wait(_PAUSE_DEADLINE_S), "the interrupted move never ended"
    run_engine.abort("operator abort")


def _setpoint(device: MockSettable) -> float:
    return asyncio.run(device.setpoint.get_value())


def test_orm_abort_during_a_restore_ends_the_plan_and_moves_no_further_corrector() -> None:
    """An abort during the first corrector's restore stops the plan there.

    Before the fix the abort was logged as a failed restore and the plan swept
    every remaining corrector. Now the plan puts the interrupted corrector back
    at its working point, never touches the second one, and the run ends as an
    abort.
    """
    hcm1 = _PausedMidRestore("hcm1", initial_value=2.5)
    devices = asyncio.run(
        connect_all(
            {
                "hcm1": hcm1,
                "hcm2": MockSettable("hcm2", initial_value=-1.25),
                "bpm1": MockReadable("bpm1"),
            }
        )
    )
    params = ORMParams(correctors=["hcm1", "hcm2"], readbacks=["bpm1"], span=3.0, num=4)

    writes: list[tuple[str, float]] = []
    stops: list[dict[str, Any]] = []
    run_engine = RunEngine(context_managers=[])
    run_engine.msg_hook = lambda msg: (
        writes.append((msg.obj.name, msg.args[0])) if msg.command == "set" else None
    )
    run_engine.subscribe(lambda name, doc: stops.append(doc) if name == "stop" else None)
    hcm1.run_engine = run_engine

    _pause_then_abort(run_engine, orm_plan(devices, params), hcm1)

    assert hcm1.interrupted
    assert [name for name, _ in writes if name == "hcm2"] == []
    # The sweep's four kicks, the interrupted restore, and the restore issued again.
    assert writes == [
        ("hcm1", -0.5),
        ("hcm1", 1.5),
        ("hcm1", 3.5),
        ("hcm1", 5.5),
        ("hcm1", 2.5),
        ("hcm1", 2.5),
    ]
    assert _setpoint(hcm1) == 2.5
    assert _setpoint(devices["hcm2"]) == -1.25
    assert [doc["exit_status"] for doc in stops] == ["abort"]
    assert run_engine.state == "idle"


def test_orm_abort_during_a_sweep_restores_the_corrector_and_moves_no_further_corrector() -> None:
    """An abort during a kick restores that corrector once and ends the plan."""
    hcm1 = _PausedMidRestore("hcm1", initial_value=2.5, pause_on=1.5)
    devices = asyncio.run(
        connect_all(
            {
                "hcm1": hcm1,
                "hcm2": MockSettable("hcm2", initial_value=-1.25),
                "bpm1": MockReadable("bpm1"),
            }
        )
    )
    params = ORMParams(correctors=["hcm1", "hcm2"], readbacks=["bpm1"], span=3.0, num=4)

    writes: list[tuple[str, float]] = []
    stops: list[dict[str, Any]] = []
    run_engine = RunEngine(context_managers=[])
    run_engine.msg_hook = lambda msg: (
        writes.append((msg.obj.name, msg.args[0])) if msg.command == "set" else None
    )
    run_engine.subscribe(lambda name, doc: stops.append(doc) if name == "stop" else None)
    hcm1.run_engine = run_engine

    _pause_then_abort(run_engine, orm_plan(devices, params), hcm1)

    assert hcm1.interrupted
    assert writes == [("hcm1", -0.5), ("hcm1", 1.5), ("hcm1", 2.5)]
    assert _setpoint(hcm1) == 2.5
    assert _setpoint(devices["hcm2"]) == -1.25
    assert [doc["exit_status"] for doc in stops] == ["abort"]


#: Three correctors at distinct nonzero working points, as in the bump tests
#: of ``test_builtin_plans.py``.
_BUMP_WORKING_POINTS = {"hcm1": 2.5, "hcm2": -1.25, "hcm3": 0.75}


def test_bump_abort_during_a_restore_restores_every_corrector_and_ends_as_an_abort() -> None:
    """An abort during the cleanup restore still puts every corrector back.

    Before the fix the abort was swallowed as a restore failure, the run ended
    with a ``RuntimeError`` claiming a corrector could not be restored, and its
    exit status read ``fail``. Now the interrupted restore is issued again, the
    remaining correctors are restored, and the run ends as an abort.
    """
    hcm2 = _PausedMidRestore("hcm2", initial_value=_BUMP_WORKING_POINTS["hcm2"])
    # The probe and the terminal step also put hcm2 back at its working point,
    # so the interruption stays disarmed until the last data row is saved.
    hcm2.interrupted = True

    devices: dict[str, Any] = {
        name: MockSettable(name, initial_value=value)
        for name, value in _BUMP_WORKING_POINTS.items()
    }
    devices["hcm2"] = hcm2
    for name in ("bpm1", "bpm2", "bpm3", "bpm4"):
        devices[name] = MockSettable(name, initial_value=0.4)
    devices = asyncio.run(connect_all(devices))

    params = BumpParams(
        correctors=list(_BUMP_WORKING_POINTS),
        targets=[{"readback": "bpm1", "value": 0.0}],
        closure_readbacks=["bpm2", "bpm3"],
        readbacks=["bpm4"],
        num=2,
        probe_amplitude=0.05,
        max_trim_iterations=3,
        baseline_reads=3,
        tolerance=0.01,
        settle_s=0.0,
    )
    rows = params.baseline_reads + len(_profile_scales(params.num, params.sweep))

    writes: list[tuple[str, float]] = []
    stops: list[dict[str, Any]] = []
    saves = 0

    def _hook(msg: Any) -> None:
        nonlocal saves
        if msg.command == "set":
            writes.append((msg.obj.name, msg.args[0]))
        if msg.command == "save":
            saves += 1
            if saves == rows:
                hcm2.interrupted = False

    run_engine = RunEngine(context_managers=[])
    run_engine.msg_hook = _hook
    run_engine.subscribe(lambda name, doc: stops.append(doc) if name == "stop" else None)
    hcm2.run_engine = run_engine

    _pause_then_abort(run_engine, bump_plan(devices, params), hcm2)

    assert hcm2.interrupted
    assert saves == rows
    assert writes[-4:] == [("hcm1", 2.5), ("hcm2", -1.25), ("hcm2", -1.25), ("hcm3", 0.75)]
    for name, value in _BUMP_WORKING_POINTS.items():
        assert _setpoint(devices[name]) == value
    assert [doc["exit_status"] for doc in stops] == ["abort"]
    assert run_engine.state == "idle"
