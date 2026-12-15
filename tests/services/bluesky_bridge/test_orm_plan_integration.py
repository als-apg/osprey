"""RunEngine integration test for the shipped `orm` plan.

The bluesky stack is a core dependency, so these run in the normal unit lane.

Drives a real bluesky `RunEngine` through the real `orm` plan
(`plans_core/orm.py`, resolved through the layered directory loader —
`plan_loader.get_facility_plans`, the sole plan registry) against mock
ophyd-async devices (`devices/mock.py`) — no EPICS, no container, and via
`bluesky_plan_drive.run_plan`, which wraps the plan exactly as the queueserver
worker's namespace does. Proves the
generator built there actually runs to completion and the live-row buffer
ends up with one row per (corrector, setpoint) pair, every BPM column
present, and no hang.
"""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace
from typing import Any

import pytest
from ophyd_async.core import AsyncStatus, StandardReadable, soft_signal_r_and_setter
from ophyd_async.core import StandardReadableFormat as Format

from osprey.services.bluesky_bridge import live_rows, plan_loader
from osprey.services.bluesky_bridge.devices._connect import connect_all
from osprey.services.bluesky_bridge.devices.connector import ConnectorSettable
from osprey.services.bluesky_bridge.devices.mock import (
    MockReadable,
    MockSettable,
    build_devices,
)
from osprey.services.bluesky_bridge.orm_analysis import (
    build_response_matrix,
    sliced_response_matrix,
)
from osprey.services.bluesky_bridge.plan_fields import resolve_column, resolve_regressor_column

from .bluesky_plan_drive import run_plan


@pytest.fixture
def orm_devices() -> dict:
    """Two mock correctors + three mock BPMs, fresh per test.

    Unlike `test_runengine_integration.py`'s module-scoped `mock_devices`,
    this is function-scoped: the `orm` plan kicks each corrector away from
    where it found it and back, so a stale motor position carried over from
    a previous test would move the working point these tests assert against
    out from under them.
    """
    return asyncio.run(
        build_devices(
            settable_names=["hcm1", "hcm2"],
            readable_names=["bpm1", "bpm2", "bpm3"],
        )
    )


def test_orm_plan_runs_to_completion_and_buffers_one_row_per_point(
    orm_devices: dict,
) -> None:
    run_uid = run_plan(
        "orm",
        {
            "correctors": ["hcm1", "hcm2"],
            "readbacks": ["bpm1", "bpm2", "bpm3"],
            "span": 2.0,
            "num": 5,
        },
        devices=orm_devices,
        plans=plan_loader.get_facility_plans().plans,
    )

    buf = live_rows.get(run_uid)
    assert buf is not None
    assert buf.partial is False

    # 2 correctors x 5 points each = one event (one row) per (corrector, setpoint).
    assert buf.total_seen == 10
    assert len(buf.rows) == 10

    # Every BPM's reading is a column, alongside the driven corrector's own
    # (readback == setpoint, per FR10's echo).
    for bpm_name in ("bpm1", "bpm2", "bpm3"):
        assert any(bpm_name in col for col in buf.columns)
    assert any("hcm1" in col or "hcm2" in col for col in buf.columns)

    # No row has a missing BPM reading — every point read all three BPMs.
    for row in buf.rows:
        assert all(value is not None for value in row)


def test_orm_plan_restores_each_corrector_through_the_real_loader_path(
    orm_devices: dict,
) -> None:
    """Restore survives the round trip through the real plan loader and
    `run_plan` wrapper, not just a directly-built generator.

    These mock motors start idle at zero, so the working point each corrector is
    put back to is zero here; `test_builtin_plans.py` covers the nonzero case
    that distinguishes "put back where it was" from "driven to zero".
    """
    run_plan(
        "orm",
        {
            "correctors": ["hcm1", "hcm2"],
            "readbacks": ["bpm1"],
            "span": 3.0,
            "num": 3,
        },
        devices=orm_devices,
        plans=plan_loader.get_facility_plans().plans,
    )

    hcm1_readback = asyncio.run(orm_devices["hcm1"].readback.get_value())
    hcm2_readback = asyncio.run(orm_devices["hcm2"].readback.get_value())
    assert hcm1_readback == 0.0
    assert hcm2_readback == 0.0


def test_orm_plan_output_is_fittable_by_the_analysis_it_feeds() -> None:
    """The seam: rows the plan actually emits must be rows
    `orm_analysis.build_response_matrix` can actually fit.

    The two halves hold the same invariant from opposite sides — the plan
    sweeps each corrector symmetrically about its own working point, and the
    fit needs every idle sample to sit at the fit's x-mean — and nothing but
    a test spanning both notices when one side moves. Drive the real plan
    against correctors idling at nonzero working points and hand its own
    buffered rows straight to the fit: before the relative sweep, this raised
    `DegenerateFitError` on the plan's own output.

    The mock detector is a counter, not a machine, so the fitted *values* are
    meaningless here and go unasserted; that the fit accepts the rows at all
    is the whole claim.
    """
    correctors = {"hcm1": 2.5, "hcm2": -1.25}
    devices = asyncio.run(
        connect_all(
            {
                **{name: MockSettable(name, initial_value=v) for name, v in correctors.items()},
                "bpm1": MockReadable("bpm1"),
                "bpm2": MockReadable("bpm2"),
            }
        )
    )
    readbacks = ["bpm1", "bpm2"]
    run_uid = run_plan(
        "orm",
        {
            "correctors": list(correctors),
            "readbacks": readbacks,
            "span": 2.0,
            "num": 5,
        },
        devices=devices,
        plans=plan_loader.get_facility_plans().plans,
    )

    buf = live_rows.get(run_uid)
    assert buf is not None
    rows = [dict(zip(buf.columns, row, strict=True)) for row in buf.rows]

    matrix = build_response_matrix(rows, list(correctors), readbacks)

    assert matrix.shape == (len(readbacks), len(correctors))


_READBACK_OFFSET = 0.00196


class _OffsetReadbackConnector:
    """A connector double whose ``<n>:RB`` channel reads ``<n>:SP`` plus a fixed offset.

    Writes land on ``<n>:SP`` and are confirmed, so a `ConnectorSettable` over
    it is the production device with a distinct readback that settles inside
    its own band.
    """

    def __init__(self, setpoints: dict[str, float]) -> None:
        self.setpoints = {f"{name}:SP": value for name, value in setpoints.items()}

    async def read_channel(self, channel_address: str, timeout: float | None = None) -> Any:  # noqa: ARG002 - the connector read signature
        if channel_address.endswith(":RB"):
            value = self.setpoints[channel_address.removesuffix(":RB") + ":SP"] + _READBACK_OFFSET
        else:
            value = self.setpoints[channel_address]
        return SimpleNamespace(value=value, timestamp=0.0)

    async def write_channel_checked(self, channel_address: str, value: float, **kwargs: Any) -> Any:
        self.setpoints[channel_address] = value
        return SimpleNamespace(
            channel_address=channel_address,
            value_written=value,
            outcome="confirmed",
            observed_value=value,
        )

    def device(self, name: str) -> ConnectorSettable:
        return ConnectorSettable(
            self, f"{name}:SP", readback_pv=f"{name}:RB", name=name, settle_tolerance=0.01
        )


def test_orm_plan_rows_carry_the_demand_column_the_setpoint_fit_reads() -> None:
    """The plan's rows hold each corrector's commanded setpoint under
    ``<name>_setpoint``, and the default fit resolves that column.

    The corrector's readback sits a fixed offset off its demand, so the two
    columns differ in every row; the setpoint column must be exactly the
    commanded sweep, the working point plus each kick.
    """
    working_point = 0.5
    fake = _OffsetReadbackConnector({"hcm1": working_point})
    devices = asyncio.run(connect_all({"hcm1": fake.device("hcm1"), "bpm1": MockReadable("bpm1")}))
    run_uid = run_plan(
        "orm",
        {"correctors": ["hcm1"], "readbacks": ["bpm1"], "span": 2.0, "num": 3},
        devices=devices,
        plans=plan_loader.get_facility_plans().plans,
    )

    buf = live_rows.get(run_uid)
    assert buf is not None
    rows = [dict(zip(buf.columns, row, strict=True)) for row in buf.rows]

    assert [row["hcm1_setpoint"] for row in rows] == pytest.approx(
        [working_point - 2.0, working_point, working_point + 2.0]
    )
    assert [row["hcm1"] for row in rows] == pytest.approx(
        [row["hcm1_setpoint"] + _READBACK_OFFSET for row in rows]
    )
    assert resolve_regressor_column("hcm1", rows[0], "setpoint") == "hcm1_setpoint"
    assert build_response_matrix(rows, ["hcm1"], ["bpm1"]).shape == (1, 1)


def test_orm_plan_single_corrector_produces_exactly_num_rows(orm_devices: dict) -> None:
    run_uid = run_plan(
        "orm",
        {
            "correctors": ["hcm1"],
            "readbacks": ["bpm1", "bpm2"],
            "span": 1.0,
            "num": 4,
        },
        devices=orm_devices,
        plans=plan_loader.get_facility_plans().plans,
    )

    buf = live_rows.get(run_uid)
    assert buf is not None
    assert buf.total_seen == 4
    assert len(buf.rows) == 4


class _MonitorOfALostBeam(StandardReadable):
    """A monitor that has no value while a corrector sits above a limit."""

    def __init__(self, name: str, corrector: MockSettable, limit: float) -> None:
        with self.add_children_as_readables(Format.HINTED_SIGNAL):
            self.value, self._set_value = soft_signal_r_and_setter(float, 0.0)
        # In a tuple: a device held as an attribute becomes this device's child.
        self._watched = (corrector,)
        self._limit = limit
        super().__init__(name=name)

    def trigger_writes(self) -> tuple[()]:
        """The channel writes ``trigger()`` makes: none."""
        return ()

    @AsyncStatus.wrap
    async def trigger(self) -> None:
        kick = await self._watched[0].setpoint.get_value()
        self._set_value(float("nan") if kick > self._limit else 0.1 * kick)


@pytest.mark.parametrize(
    ("limit", "rows_before"),
    [pytest.param(0.5, 3, id="in-the-middle"), pytest.param(1.5, 4, id="at-the-last-point")],
)
def test_orm_plan_ends_at_a_point_with_no_reading_and_restores(
    limit: float, rows_before: int
) -> None:
    """A step into a point where the monitors have no value ends the plan.

    The corrector takes the kick, the machine has no orbit to read, and every
    monitor reads NaN. The plan stops there with the bump sweep's words, puts
    the corrector back, moves no later corrector, and records no row for the
    point: the sweep it cut short is incomplete to the fit, so no column of
    it is given as measured, also when the point is the sweep's last.
    """
    first = MockSettable("hcm1", initial_value=2.5)
    second = MockSettable("hcm2", initial_value=-1.25)
    devices = asyncio.run(
        connect_all(
            {
                "hcm1": first,
                "hcm2": second,
                "bpm1": _MonitorOfALostBeam("bpm1", first, 2.5 + limit),
                "bpm2": MockReadable("bpm2"),
            }
        )
    )
    args = {"correctors": ["hcm1", "hcm2"], "readbacks": ["bpm1", "bpm2"], "span": 2.0, "num": 5}
    before = set(live_rows._buffers)

    with pytest.raises(ValueError, match="non-finite value") as raised:
        run_plan("orm", args, devices=devices, plans=plan_loader.get_facility_plans().plans)

    assert "'bpm1'" in str(raised.value)
    assert "aborting and restoring the correctors" in str(raised.value)
    assert asyncio.run(first.setpoint.get_value()) == 2.5
    assert asyncio.run(second.setpoint.get_value()) == -1.25
    (run_uid,) = set(live_rows._buffers) - before
    buf = live_rows.get(run_uid)
    rows = [dict(zip(buf.columns, row, strict=True)) for row in buf.rows]
    assert len(rows) == rows_before
    column = resolve_column("bpm1", rows[0])
    assert all(math.isfinite(row[column]) for row in rows)
    fit = sliced_response_matrix(rows, args["correctors"], args["readbacks"], args["num"])
    assert fit.complete == (False, False)
    assert fit.fitted_correctors == ()
