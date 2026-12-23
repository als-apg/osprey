"""The ``pyaml_correct`` and ``pyaml_apply`` sandbox scripts, executed in-process.

pyAML's ``Accelerator`` is replaced by a fake machine whose tune correction is
pyAML's own arithmetic (``pinv(R) @ d``), and ``osprey.runtime``'s channel
functions by :class:`FakeRuntime`. The fake array writes each setpoint through
:func:`pyaml_cs_osprey._run.write`, the boundary every pyAML write meets, so a
write outside a run admitted for ``pyaml_apply`` is refused as a real one is.
The facts record, the digests, the copy and the reference grammar are real.
"""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import osprey.runtime
from osprey.facility.views.facts import measurement_records
from osprey.mcp_server.python_executor.tools._pyaml_correction import (
    APPLY_TAG,
    CORRECT_TAG,
    PRESENT_FROM_MONITOR,
    RECORD_FIELDS,
    ApplyScript,
    CorrectScript,
    build_apply_script,
    build_correct_script,
)
from osprey_connectors.run_lock import OspreyWriteRefused
from pyaml_cs_osprey._run import OUTSIDE_A_RUN
from tests._guarded_run import measure_hold
from tests.pyaml_cs_osprey.conftest import FakeRuntime, guarded_repo  # noqa: F401

MODEL = "SR"
VIEW_PATH = f"data/pyaml/{MODEL}/configuration.yaml"
QUADS = ("SR:QF:01:SP", "SR:QD:01:SP")
ARRAY = "SR_Q"
GAIN = 1.0e-2
STRENGTHS = (0.5, -0.4)
#: The tune response of each quadrupole, per unit integrated strength: rank two.
MATRIX = [[1.0, 0.4], [-0.5, -1.2]]
PRESENT = (0.262, 0.214)
TARGET = (0.25, 0.20)
RUNTIME = ("read_channels", "write_channel", "write_channels", "channel_limits")


class FakeModel:
    def __init__(self, address: str) -> None:
        self.address = address

    def compute_hardware_values(self, strengths: Any) -> np.ndarray:
        return np.asarray(strengths, dtype=float) / GAIN

    def get_device_names(self) -> list[str]:
        return [f"({self.address.replace(':SP', ':RB')}, {self.address})"]


class FakeMagnet:
    def __init__(self, address: str) -> None:
        self.address = address
        self.model = FakeModel(address)

    def get_name(self) -> str:
        return self.address


class FakeStrength:
    """An array's strength: read from the machine, each write through the pyAML boundary."""

    def __init__(self, magnets: list[FakeMagnet], machine: FakeRuntime) -> None:
        self.magnets = magnets
        self.machine = machine

    def get(self) -> np.ndarray:
        return np.array([self.machine.values[m.address] * GAIN for m in self.magnets])

    def set(self, values: Any) -> None:
        for magnet, value in zip(self.magnets, np.asarray(values, dtype=float), strict=True):
            self.machine.set(magnet.address, float(value) / GAIN)

    def unit(self) -> str:
        return "1/m"


class FakeArray(list):
    def __init__(self, machine: FakeRuntime) -> None:
        super().__init__(FakeMagnet(address) for address in QUADS)
        self.strength = FakeStrength(list(self), machine)

    def get_name(self) -> str:
        return ARRAY


class FakeTuneCorrection:
    """pyAML's tune correction: ``correct`` is ``pinv(R) @ d`` and writes nothing."""

    def __init__(self, array: FakeArray) -> None:
        self.quadrupoles = array
        self.response_matrix = np.array(MATRIX)

    def readback(self) -> np.ndarray:
        return np.array(PRESENT)

    def correct(self, dtune: Any) -> np.ndarray:
        return np.linalg.pinv(self.response_matrix) @ np.asarray(dtune, dtype=float)


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> FakeRuntime:
    values = {address: k / GAIN for address, k in zip(QUADS, STRENGTHS, strict=True)}
    return FakeRuntime(values).install(monkeypatch, RUNTIME)


@pytest.fixture
def holder(machine: FakeRuntime, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    array = FakeArray(machine)
    fake = SimpleNamespace(
        tool=SimpleNamespace(tune=FakeTuneCorrection(array)),
        magnet=SimpleNamespace(get_array={ARRAY: array}.__getitem__),
    )
    module = types.ModuleType("pyaml.accelerator")
    module.Accelerator = SimpleNamespace(load=lambda path: SimpleNamespace(live=fake))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyaml.accelerator", module)
    return fake


@pytest.fixture
def render(tmp_path: Path) -> Path:
    root = tmp_path / "render"
    view = root / "data" / "pyaml" / MODEL
    view.mkdir(parents=True)
    (view / "configuration.yaml").write_text("type: pyaml.accelerator\n", encoding="utf-8")
    facts = {"measurement_models": measurement_records(root / "data")}
    (root / "data" / "facility_facts.json").write_text(json.dumps(facts), encoding="utf-8")
    return root


@pytest.fixture
def bounds(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """Each setpoint's settle bound, as ``osprey.runtime.settle_bounds`` answers."""
    table: dict[str, float] = {}

    def settle_bounds(demands: dict[str, float]) -> dict[str, float]:
        return {address: table[address] for address in demands if address in table}

    monkeypatch.setattr(osprey.runtime, "settle_bounds", settle_bounds)
    return table


def _line(text: str, tag: str) -> dict[str, Any]:
    (line,) = [line for line in text.splitlines() if line.startswith(tag + " ")]
    result: dict[str, Any] = json.loads(line[len(tag) + 1 :])
    return result


def _correct(render: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    source = build_correct_script(
        CorrectScript(
            tool="tune",
            model=MODEL,
            render_root=str(render),
            view_path=VIEW_PATH,
            target=TARGET,
            measured=None,
        )
    )
    folder = tmp_path / "correct"
    folder.mkdir(exist_ok=True)
    exec(compile(source, "pyaml_correct", "exec"), {"_execution_dir": str(folder)})
    return _line(capsys.readouterr().out, CORRECT_TAG)


def _apply(
    record: dict[str, Any], render: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    source = build_apply_script(
        ApplyScript(
            record=record,
            render_root=str(render),
            view_path=VIEW_PATH,
            approved_view_sha256=record["view_sha256"],
        )
    )
    folder = tmp_path / "apply"
    folder.mkdir(exist_ok=True)
    exec(compile(source, "pyaml_apply", "exec"), {"_execution_dir": str(folder)})
    return _line(capsys.readouterr().out, APPLY_TAG)


# --- the compute step -------------------------------------------------------------


@pytest.mark.usefixtures("holder")
def test_the_correction_is_computed_and_nothing_is_written(render, tmp_path, capsys, machine):
    record = _correct(render, tmp_path, capsys)

    assert set(record) == set(RECORD_FIELDS)
    assert record["present"] == list(PRESENT)
    assert record["present_from"] == PRESENT_FROM_MONITOR
    assert record["predicted"] == pytest.approx(TARGET, abs=1e-12)
    dk = np.linalg.pinv(np.array(MATRIX)) @ (np.array(TARGET) - np.array(PRESENT))
    rows = {row["address"]: row for row in record["setpoints"]}
    for address, k, step in zip(QUADS, STRENGTHS, dk, strict=True):
        assert rows[address]["before"] == pytest.approx(k / GAIN)
        assert rows[address]["after"] == pytest.approx((k + step) / GAIN)
    assert machine.writes == [] and machine.batch_writes == []
    assert set(machine.calls) == {"read_channels"}


def test_a_view_without_the_correction_is_refused_naming_the_build_notes(
    render, tmp_path, capsys, holder
):
    holder.tool = SimpleNamespace()

    result = _correct(render, tmp_path, capsys)

    assert result["refused"] == (
        f"the pyAML view of {MODEL} has no tune correction; the notes of `osprey build` say why"
    )


@pytest.mark.usefixtures("holder")
def test_a_strength_of_a_combined_function_magnet_is_refused_saying_why(
    render, tmp_path, capsys, machine, monkeypatch
):
    """pyAML sets such a strength by writing every channel of its magnet's model."""
    supplies = ["(SR:SH1:PS1:RB, SR:SH1:PS1:SP)", "(SR:SH1:PS2:RB, SR:SH1:PS2:SP)"]
    monkeypatch.setattr(FakeModel, "get_device_names", lambda self: list(supplies))

    result = _correct(render, tmp_path, capsys)

    assert result["refused"] == (
        f"{QUADS[0]} is a strength of a combined-function magnet, set by writing 2 setpoints "
        "together; a correction does not set such a strength"
    )
    assert machine.writes == [] and machine.batch_writes == []


# --- the write --------------------------------------------------------------------


@pytest.fixture
def record(render, tmp_path, capsys, holder) -> dict[str, Any]:  # noqa: ARG001 - the fake machine
    return _correct(render, tmp_path, capsys)


def test_a_record_is_written_under_a_run_admitted_for_pyaml_apply(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,  # noqa: ARG001 - no bound stated: the comparison rule decides
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
):
    with measure_hold(tool="pyaml_apply"):
        result = _apply(record, render, tmp_path, capsys)

    assert result["completed"] is True
    for row in record["setpoints"]:
        assert machine.values[row["address"]] == pytest.approx(row["after"])
    assert result["moved"] == [[row["address"], row["before"]] for row in record["setpoints"]]


def test_a_setpoint_within_its_settle_bound_still_holds_the_record(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
):
    bounds[QUADS[0]] = 0.05
    machine.values[QUADS[0]] += 0.04

    with measure_hold(tool="pyaml_apply"):
        result = _apply(record, render, tmp_path, capsys)

    assert result["completed"] is True


def test_a_stale_record_is_refused_before_any_write(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
):
    bounds[QUADS[0]] = 0.05
    machine.values[QUADS[0]] += 0.06
    machine.values[QUADS[1]] += 1.0e-3
    held = dict(machine.values)

    with measure_hold(tool="pyaml_apply"):
        result = _apply(record, render, tmp_path, capsys)

    refusal = result["refused"]
    assert refusal.startswith("the machine moved since the correction was computed: ")
    assert QUADS[0] in refusal and QUADS[1] in refusal
    assert machine.writes == [] and machine.batch_writes == []
    assert machine.values == held


def _rows_changed(record: dict[str, Any], row: int, **changes: Any) -> dict[str, Any]:
    rows = [dict(entry) for entry in record["setpoints"]]
    rows[row].update(changes)
    return {**record, "setpoints": rows}


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda row: {"after": row["after"] + 5.0}, id="after-shown-differs"),
        pytest.param(
            lambda row: {"strength_after": row["strength_after"] + 0.05}, id="strength-differs"
        ),
        pytest.param(lambda row: {"address": QUADS[1]}, id="address-not-the-magnets"),
    ],
)
def test_a_row_whose_shown_setpoint_is_not_what_its_strength_writes_is_refused(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,  # noqa: ARG001 - no bound stated: the comparison rule decides
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
    change,
):
    held = dict(machine.values)
    edited = _rows_changed(record, 0, **change(record["setpoints"][0]))

    with measure_hold(tool="pyaml_apply"):
        result = _apply(edited, render, tmp_path, capsys)

    assert result["refused"].startswith("the record's setpoints are not what its strengths write: ")
    assert machine.writes == [] and machine.batch_writes == []
    assert machine.values == held


def test_a_shown_setpoint_within_its_bound_of_the_written_one_applies(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
):
    bounds[QUADS[0]] = 0.05
    edited = _rows_changed(record, 0, after=record["setpoints"][0]["after"] + 0.04)

    with measure_hold(tool="pyaml_apply"):
        result = _apply(edited, render, tmp_path, capsys)

    assert result["completed"] is True
    written = machine.values[QUADS[0]]
    assert abs(written - edited["setpoints"][0]["after"]) <= 0.05
    assert written == pytest.approx(record["setpoints"][0]["after"])


def test_a_record_pyaml_correct_did_not_compute_writes_exactly_the_setpoints_it_shows(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,  # noqa: ARG001 - no bound stated: the comparison rule decides
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
):
    """A record authored by hand is held to the same rule: what it shows is what is written."""
    rows = [
        {**row, "strength_after": k, "after": k / GAIN}
        for row, k in zip(record["setpoints"], (0.7, -0.6), strict=True)
    ]
    authored = {**record, "setpoints": rows, "predicted": [0.0, 0.0]}

    with measure_hold(tool="pyaml_apply"):
        result = _apply(authored, render, tmp_path, capsys)

    assert result["completed"] is True
    for row in rows:
        assert machine.values[row["address"]] == pytest.approx(row["after"])


def test_a_record_of_another_view_is_refused(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,  # noqa: ARG001
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
):
    other = {**record, "view_sha256": "ab" * 32}

    with measure_hold(tool="pyaml_apply"):
        result = _apply(other, render, tmp_path, capsys)

    assert "differs from the one the approval prompt showed" in result["refused"]
    assert machine.writes == []


@pytest.mark.parametrize("tool", ["execute", "execute_file"])
def test_a_write_under_another_tools_run_is_refused(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,  # noqa: ARG001
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
    tool,
):
    held = dict(machine.values)

    with measure_hold(tool=tool), pytest.raises(Exception, match=OUTSIDE_A_RUN):
        _apply(record, render, tmp_path, capsys)

    assert machine.writes == []
    assert machine.values == held
    result = _line(capsys.readouterr().out, APPLY_TAG)
    assert result["completed"] is False and result["moved"] == []


def test_a_write_with_no_run_lock_held_is_refused(
    render,
    tmp_path,
    capsys,
    machine,
    record,
    bounds,  # noqa: ARG001
    guarded_repo,  # noqa: ARG001, F811 - the lock needs its repo
):
    held = dict(machine.values)

    with pytest.raises(OspreyWriteRefused):
        _apply(record, render, tmp_path, capsys)

    assert machine.writes == []
    assert machine.values == held


@pytest.fixture(autouse=True)
def _no_leftover_hold() -> Iterator[None]:
    from osprey_connectors.run_lock import held_context

    assert held_context() is None
    yield
