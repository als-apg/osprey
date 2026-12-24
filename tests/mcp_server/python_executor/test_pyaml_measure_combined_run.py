"""The ``pyaml_measure`` script, run on a view that holds a combined-function magnet.

Nothing of pyAML is replaced: a configuration is imported, the facility built,
its pyAML view and facts written as a render holds them, and the rendered
script executed against a connector that keeps every value it is written.
pyAML sets one strength of such a magnet by writing every channel of the
magnet's model, so each case compares what the run wrote with what the
approval hook's block lists for the correctors named.
"""

from __future__ import annotations

import json
import signal
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import osprey.runtime
from osprey.facility.views.facts import hook_measurement, measurement_records
from osprey.mcp_server.python_executor.tools._pyaml_measure_script import (
    PREVIEW_TAG,
    RESULT_TAG,
    MeasureScript,
    build_measure_script,
)
from osprey_facility.kinds import registered
from tests._builds import FRAMEWORK_CHECKS
from tests._guarded_run import measure_hold
from tests.facility._pyaml_configs import write_configuration
from tests.facility.test_pyaml_import import (
    _MATRIX,
    _MATRIX_SUPPLIES,
    _import,
    _with_combined,
    _with_matrix,
)
from tests.pyaml_cs_osprey.conftest import DictConnector, guarded_repo, plant_facility  # noqa: F401

pytest.importorskip("pyaml")

#: The channels of the identity magnet's model, one per strength.
IDENTITY_CHANNELS = ["HC1:H", "HC1:V", "HC1:SQ", "HC1:S"]

#: The correctors every case names: a strength of the combined-function magnet
#: and a corrector of its own.
CORRECTORS = ["HC1-H", "HC2"]


def _with_a_zero_weight() -> dict[str, Any]:
    """The matrix magnet with the last supply at zero in the horizontal kick's row."""
    rows = [list(row) for row in _MATRIX]
    rows[0][3] = 0.0
    return _with_matrix(matrix={"type": "pyaml.magnet.inline_matrix", "mat": rows})


def _with_a_row_of_one_supply() -> dict[str, Any]:
    """The matrix magnet with the horizontal kick set from the first supply alone, at weight 1."""
    rows = [[1.0, 0.0, 0.0, 0.0], *(list(row) for row in _MATRIX[1:])]
    return _with_matrix(matrix={"type": "pyaml.magnet.inline_matrix", "mat": rows})


#: Each setpoint's settle bound, as ``osprey.runtime.settle_bounds`` answers; a test fills it.
BOUNDS: dict[str, float] = {}


@pytest.fixture(autouse=True)
def _no_bounds() -> Iterator[None]:
    BOUNDS.clear()
    yield
    BOUNDS.clear()


class Machine(DictConnector):
    """A connector that keeps what it is written and lists every write."""

    def __init__(self, values: dict[str, Any]) -> None:
        super().__init__(values)
        self.puts: list[tuple[str, float]] = []

        self.trip: tuple[int, Any] | None = None

    def _put(self, channel_address: str, value: Any) -> None:
        if self.trip is not None and len(self.puts) == self.trip[0]:
            (_, act), self.trip = self.trip, None
            act()
        self.puts.append((channel_address, float(value)))
        super()._put(channel_address, value)


@dataclass
class Rendered:
    """One render: its root, the model's facts record and the machine behind it."""

    root: Path
    model: str
    record: dict[str, Any]
    listed: dict[str, list[str]]
    machine: Machine
    execution: Path
    shared: list[str]

    def _line(
        self,
        capsys: pytest.CaptureFixture[str],
        modulation: str,
        escapes: type[BaseException] | None = None,
        **script: Any,
    ) -> dict[str, Any]:
        source = build_measure_script(
            MeasureScript(
                kind="orm",
                model=self.model,
                modulation=modulation,
                by=None,
                corrector_names=list(CORRECTORS),
                render_root=str(self.root),
                view_path=self.record["path"],
                approved_view_sha256=None,
                settle=0.0,
                n_avg_meas=1,
                sleep_between_meas=0.0,
                plan=json.loads(json.dumps(dict(registered()["orm"].measure_plan))),
                shared_supplies=list(self.shared),
                **script,
            )
        )
        tag = PREVIEW_TAG if script.get("preview") else RESULT_TAG
        capsys.readouterr()
        try:
            exec(compile(source, "pyaml_measure", "exec"), {"_execution_dir": str(self.execution)})
        except BaseException as exc:
            if escapes is None or not isinstance(exc, escapes):
                raise
        else:
            assert escapes is None, "the script ended without the escape"
        lines = [
            line for line in capsys.readouterr().out.splitlines() if line.startswith(tag + " ")
        ]
        assert len(lines) == 1, lines
        result: dict[str, Any] = json.loads(lines[0][len(tag) + 1 :])
        return result

    def preview(self, capsys: pytest.CaptureFixture[str], modulation: str) -> dict[str, Any]:
        """What ``pyaml_measure_preview`` prints for ``CORRECTORS``; it writes nothing."""
        before = list(self.machine.puts)
        line = self._line(capsys, modulation, preview=True)
        assert self.machine.puts == before
        return line

    def run(
        self,
        capsys: pytest.CaptureFixture[str],
        modulation: str,
        escapes: type[BaseException] | None = None,
        record: Any = "previewed",
    ) -> dict[str, Any]:
        """Execute the script for ``CORRECTORS``; its one result line.

        A run that writes shared supplies is first previewed, as the two calls
        go, and handed the preview's supplies; ``record`` replaces them.
        ``escapes`` is the exception the script must end with, after its line.
        """
        if record == "previewed":
            line = self.preview(capsys, modulation) if self.shared else {}
            record = line.get("shared_supplies")
        return self._line(capsys, modulation, escapes, record_supplies=record)

    def written(self) -> list[str]:
        """Each address the run wrote, once, in first-write order."""
        return list(dict.fromkeys(address for address, _ in self.machine.puts))


@pytest.fixture
def rendered(
    tmp_path: Path,
    guarded_repo: Path,  # noqa: F811 - the fixture, imported for this module
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[..., Rendered]]:
    """Import a configuration and serve its render; ``max_step`` bounds a setpoint's step."""
    from osprey.facility.views import ViewInputs
    from osprey.facility.views.pyaml import write_pyaml_view
    from osprey_facility.build import build_facility
    from osprey_facility.records import FacilityRecords
    from osprey_facility.simulated_models import resolve_simulated

    steps: dict[str, float] = {}
    built: list[Path] = []

    def channel_limits(address: str) -> Any:
        if address not in steps:
            return None
        return SimpleNamespace(max_step=steps[address], min_value=None, max_value=None)

    monkeypatch.setattr(osprey.runtime, "channel_limits", channel_limits)
    # no setpoint states a settle bound, so the connector's comparison rule decides
    monkeypatch.setattr(osprey.runtime, "settle_bounds", lambda demands: dict(BOUNDS))
    monkeypatch.setattr(osprey.runtime, "_limits_validator", None)

    def build(
        configuration: dict[str, Any],
        *,
        start: dict[str, float] | None = None,
        max_step: dict[str, float] | None = None,
    ) -> Rendered:
        built.append(tmp_path / f"render{len(built)}")
        base = built[-1]
        facility = _import(write_configuration(base / "source", configuration), base)
        document = build_facility(facility, project_name="demo", extra_checks=FRAMEWORK_CHECKS)
        records = FacilityRecords(document)
        root = base / "render"
        inputs = ViewInputs(
            records=records,
            rendered_config={},
            facility_dir=facility,
            simulated=resolve_simulated({}, records),
        )
        write_pyaml_view(root / "data" / "pyaml", inputs)
        facts = {"measurement_models": measurement_records(root / "data", records)}
        (root / "data" / "facility_facts.json").write_text(json.dumps(facts), encoding="utf-8")
        ((model, record),) = facts["measurement_models"].items()
        block = hook_measurement(facts, root)[model]
        shared = list(block.get("shared_supplies") or [])
        listed = {
            device: addresses
            for role in block["corrector_roles"]["orm"]
            for device, addresses in block["devices"][role].items()
        }
        channels = document["channels"]
        plant_facility(
            guarded_repo,
            {
                str(c["id"]): (str(c.get("pair") or c["id"]), None)
                for c in channels
                if c.get("role") == "setpoint"
            },
        )
        steps.clear()
        steps.update(dict.fromkeys(_MATRIX_SUPPLIES, 10.0) if max_step is None else max_step)
        machine = Machine({str(c["id"]): 0.0 for c in channels} | (start or {}))
        execution = base / "execution"
        execution.mkdir()
        served.return_value = machine
        return Rendered(root, model, record, listed, machine, execution, shared)

    with measure_hold(), patch("osprey.runtime._get_connector", new_callable=AsyncMock) as served:
        yield build


CASES = {
    "identity": (_with_combined, IDENTITY_CHANNELS),
    "matrix": (_with_matrix, _MATRIX_SUPPLIES),
    "matrix-zero-weight": (_with_a_zero_weight, _MATRIX_SUPPLIES),
    "matrix-row-of-one-supply": (_with_a_row_of_one_supply, _MATRIX_SUPPLIES),
}


@pytest.mark.parametrize("modulation", ["bipolar", "unipolar"])
@pytest.mark.parametrize("case", list(CASES))
def test_a_strength_of_a_combined_function_magnet_is_measured(
    rendered, capsys, case: str, modulation: str
) -> None:
    configuration, channels = CASES[case]
    render = rendered(configuration())

    result = render.run(capsys, modulation)

    assert "refused" not in result, result
    assert result["completed"] is True
    assert result["variables"] == CORRECTORS
    assert list(result["deltas"]) == CORRECTORS
    assert result["shape"][1] == 2


@pytest.mark.parametrize("modulation", ["bipolar", "unipolar"])
@pytest.mark.parametrize("case", list(CASES))
def test_the_approval_list_names_every_address_the_run_writes(
    rendered, capsys, case: str, modulation: str
) -> None:
    """One strength is set by writing every channel of the magnet's model."""
    configuration, channels = CASES[case]
    render = rendered(configuration())

    result = render.run(capsys, modulation)

    approved = [address for device in CORRECTORS for address in render.listed[device]]
    assert render.listed["HC1-H"] == channels
    # the prompt marks the supplies of a matrix magnet, never the channels of an identity one
    assert render.shared == ([] if case == "identity" else _MATRIX_SUPPLIES)
    assert render.written() == approved
    assert [address for address, _ in result["moved"]] == approved
    # every channel started on what its magnet's strengths give, so each is back there
    assert result["restored"] == approved
    assert "not_restored" not in result, "a completed run with every setpoint back names none"
    assert {address: render.machine._state[address] for address in approved} == pytest.approx(
        dict.fromkeys(approved, 0.0), abs=1e-12
    )


def _largest(render: Rendered, address: str, start: float = 0.0) -> float:
    """The largest move of one address over the run's writes, from ``start``."""
    values = [start, *(value for written, value in render.machine.puts if written == address)]
    return max(abs(b - a) for a, b in zip(values, values[1:], strict=False))


def _bounded(**changes: float) -> dict[str, float]:
    return dict.fromkeys(_MATRIX_SUPPLIES, 10.0) | changes


def test_a_step_is_held_to_half_the_max_step_of_every_supply_it_writes(rendered, capsys) -> None:
    third = _MATRIX_SUPPLIES[2]
    free = rendered(_with_matrix())
    unbound = free.run(capsys, "unipolar")["deltas"]["HC1-H"]
    bound = 0.25 * _largest(free, third)

    render = rendered(_with_matrix(), max_step=_bounded(**{third: 2.0 * bound}))
    result = render.run(capsys, "unipolar")

    assert result["delta_limited_by"] == third
    assert 0.0 < result["deltas"]["HC1-H"] < unbound
    assert _largest(render, third) == pytest.approx(bound, rel=1e-6)


def test_a_shared_supply_with_no_max_step_refuses_the_run_before_any_write(
    rendered, capsys
) -> None:
    limits = _bounded()
    del limits[_MATRIX_SUPPLIES[3]]
    render = rendered(_with_matrix(), max_step=limits)

    result = render.run(capsys, "bipolar")

    assert result["refused"].startswith(f"{_MATRIX_SUPPLIES[3]} has no max_step")
    assert render.machine.puts == []


def test_the_channels_of_an_identity_magnet_need_no_max_step(rendered, capsys) -> None:
    """A step of one strength moves its own channel alone, as a magnet of its own."""
    render = rendered(_with_combined(), max_step={})

    assert render.run(capsys, "bipolar")["completed"] is True


#: Supply currents that give the strengths of all supplies at zero, split another
#: way than pyAML splits them: the fourth row of the matrix's null space.
OTHER_SPLIT = dict(zip(_MATRIX_SUPPLIES, (0.3, 0.3, -0.3, -0.3), strict=True))


@pytest.mark.parametrize("modulation", ["bipolar", "unipolar"])
def test_supplies_on_another_split_are_named_and_written_back(
    rendered, capsys, modulation: str
) -> None:
    """pyAML writes the smallest currents that give the strengths; the run puts the split back."""
    render = rendered(_with_matrix(), start=OTHER_SPLIT)

    result = render.run(capsys, modulation)

    assert result["completed"] is True
    assert [entry[0] for entry in result["resplit"]] == _MATRIX_SUPPLIES
    for address, before, after in result["resplit"]:
        assert before == OTHER_SPLIT[address]
        assert after == pytest.approx(0.0, abs=1e-9)
    # the first step did move them, and the run wrote each back
    assert render.machine.puts[0][1] != pytest.approx(OTHER_SPLIT[_MATRIX_SUPPLIES[0]], abs=0.1)
    assert set(OTHER_SPLIT) <= set(result["restored"])
    assert {a: render.machine._state[a] for a in OTHER_SPLIT} == pytest.approx(OTHER_SPLIT)


def test_supplies_that_hold_pyamls_split_are_not_named(rendered, capsys) -> None:
    result = rendered(_with_matrix()).run(capsys, "bipolar")

    assert result["resplit"] == []


def test_a_resplit_past_a_supplys_bound_refuses_the_run_before_any_write(rendered, capsys) -> None:
    second = _MATRIX_SUPPLIES[1]
    render = rendered(_with_matrix(), start=OTHER_SPLIT, max_step=_bounded(**{second: 0.1}))

    result = render.run(capsys, "bipolar")

    assert "hold another split of its magnet's strengths than pyAML writes" in result["refused"]
    assert second in result["refused"]
    assert render.machine.puts == []


class _Stops(Exception):
    """What the machine raises to fail a run part-way."""


def _fail() -> None:
    raise _Stops("the supply tripped")


def _ctrl_c() -> None:
    signal.raise_signal(signal.SIGINT)


@pytest.mark.parametrize(
    ("act", "escapes"), [(_fail, Exception), (_ctrl_c, KeyboardInterrupt)], ids=["failed", "ctrl-c"]
)
def test_a_run_that_stops_part_way_still_writes_the_supplies_back(
    rendered, capsys, act: Any, escapes: type[BaseException]
) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    render.machine.trip = (6, act)

    result = render.run(capsys, "bipolar", escapes=escapes)

    assert result["completed"] is False
    assert len(render.machine.puts) > 6
    assert [address for address, _ in result["moved"]][:4] == _MATRIX_SUPPLIES
    assert set(OTHER_SPLIT) <= set(result["restored"])
    assert {a: render.machine._state[a] for a in OTHER_SPLIT} == pytest.approx(OTHER_SPLIT)


# --- the preview record: what the approval prompt shows is what the run does ------


def test_the_preview_names_every_shared_supply_with_what_the_first_step_gives_it(
    rendered, capsys
) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)

    preview = render.preview(capsys, "bipolar")

    assert preview["kind"] == "orm" and preview["model"] == render.model
    assert preview["view_sha256"] == render.record["sha256"]
    assert list(preview["deltas"]) == CORRECTORS
    assert [row["address"] for row in preview["shared_supplies"]] == _MATRIX_SUPPLIES
    for row in preview["shared_supplies"]:
        assert row["before"] == OTHER_SPLIT[row["address"]]
        assert row["after"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("modulation", ["bipolar", "unipolar"])
def test_the_run_moves_each_supply_as_the_preview_record_says(
    rendered, capsys, modulation: str
) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    preview = render.preview(capsys, modulation)

    result = render.run(capsys, modulation, record=preview["shared_supplies"])

    assert result["completed"] is True
    shown = [[row["address"], row["before"], row["after"]] for row in preview["shared_supplies"]]
    assert result["resplit"] == shown
    # the step the preview sized is the step the run takes
    step = render.preview(capsys, modulation)["deltas"]["HC1-H"]
    assert step == result["deltas"]["HC1-H"]


def test_supplies_that_hold_pyamls_split_are_previewed_as_staying(rendered, capsys) -> None:
    preview = rendered(_with_matrix()).preview(capsys, "bipolar")

    assert [(row["before"], row["after"]) for row in preview["shared_supplies"]] == [(0.0, 0.0)] * 4


def test_a_run_that_writes_shared_supplies_refuses_without_a_record(rendered, capsys) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)

    result = render.run(capsys, "bipolar", record=None)

    assert result["refused"] == (
        f"this measurement writes the shared supplies {', '.join(_MATRIX_SUPPLIES)}; "
        "run pyaml_measure_preview and pass its record"
    )
    assert render.machine.puts == []


def test_a_supply_that_moved_since_the_preview_refuses_the_run(rendered, capsys) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    supplies = render.preview(capsys, "bipolar")["shared_supplies"]
    first = _MATRIX_SUPPLIES[0]
    BOUNDS[first] = 0.01
    render.machine._state[first] = OTHER_SPLIT[first] + 0.02

    result = render.run(capsys, "bipolar", record=supplies)

    assert result["refused"] == (
        "the machine moved since the preview was computed: "
        f"{first} reads {OTHER_SPLIT[first] + 0.02!r}, the record started from {OTHER_SPLIT[first]!r}"
    )
    assert render.machine.puts == []


def test_a_supply_within_its_settle_bound_of_the_preview_still_runs(rendered, capsys) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    supplies = render.preview(capsys, "bipolar")["shared_supplies"]
    first = _MATRIX_SUPPLIES[0]
    # the split of every supply follows the one that moved, each within its own bound
    BOUNDS.update(dict.fromkeys(_MATRIX_SUPPLIES, 0.01))
    render.machine._state[first] = OTHER_SPLIT[first] + 0.005

    assert render.run(capsys, "bipolar", record=supplies)["completed"] is True


def test_a_record_of_other_supplies_refuses_the_run(rendered, capsys) -> None:
    render = rendered(_with_matrix())
    supplies = render.preview(capsys, "bipolar")["shared_supplies"][:-1]

    result = render.run(capsys, "bipolar", record=supplies)

    assert result["refused"] == (
        "the preview record is of other shared supplies than this measurement writes"
    )
    assert render.machine.puts == []


def test_a_measurement_that_writes_no_shared_supply_has_no_preview(rendered, capsys) -> None:
    render = rendered(_with_combined(), max_step={})

    assert render.preview(capsys, "bipolar")["refused"] == (
        "this measurement writes no shared supply and needs no preview; run pyaml_measure"
    )
    assert render.run(capsys, "bipolar", record=[])["refused"] == (
        "this measurement writes no shared supply; run it without a record"
    )


def test_a_record_that_shows_another_split_than_the_run_writes_refuses_the_run(
    rendered, capsys
) -> None:
    """A record is checked, never trusted: the run computes the split itself."""
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    supplies = render.preview(capsys, "bipolar")["shared_supplies"]
    forged = [dict(row, after=row["before"]) for row in supplies]

    result = render.run(capsys, "bipolar", record=forged)

    assert result["refused"].startswith(
        "the record's setpoints are not what the first step writes: "
        f"{_MATRIX_SUPPLIES[0]} would be written "
    )
    assert render.machine.puts == []


def test_a_record_that_states_another_unit_refuses_the_run(rendered, capsys) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    supplies = render.preview(capsys, "bipolar")["shared_supplies"]
    assert {row["unit"] for row in supplies} == {""}

    result = render.run(capsys, "bipolar", record=[dict(row, unit="kA") for row in supplies])

    assert "states another unit" in result["refused"]
    assert render.machine.puts == []


def _a_supply_of_its_own() -> dict[str, Any]:
    """The matrix magnet with the horizontal kick moving the first supply alone."""
    rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
    return _with_matrix(matrix={"type": "pyaml.magnet.inline_matrix", "mat": rows})


@pytest.mark.parametrize("previewed", [True, False], ids=["preview", "run"])
def test_one_shared_supply_with_no_max_step_refuses_though_it_alone_moves(
    rendered, capsys, previewed: bool
) -> None:
    limits = _bounded()
    del limits[_MATRIX_SUPPLIES[0]]
    render = rendered(_a_supply_of_its_own(), max_step=limits)

    result = (
        render.preview(capsys, "bipolar") if previewed else render.run(capsys, "bipolar", record=[])
    )

    assert result["refused"].startswith(f"{_MATRIX_SUPPLIES[0]} has no max_step")
    assert render.machine.puts == []


def _puts_of_a_whole_run(rendered: Any, capsys: Any, modulation: str) -> int:
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    render.run(capsys, modulation)
    return len(render.machine.puts)


@pytest.mark.parametrize("modulation", ["bipolar", "unipolar"])
def test_an_interrupt_during_the_put_back_waits_until_every_supply_is_back(
    rendered, capsys, modulation: str
) -> None:
    total = _puts_of_a_whole_run(rendered, capsys, modulation)
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    # the put-back is the run's last four writes: interrupt at its second
    render.machine.trip = (total - 3, _ctrl_c)

    result = render.run(capsys, modulation, escapes=KeyboardInterrupt)

    assert {a: render.machine._state[a] for a in OTHER_SPLIT} == pytest.approx(OTHER_SPLIT)
    assert set(OTHER_SPLIT) <= set(result["restored"])
    assert "not_restored" not in result


@pytest.mark.parametrize("modulation", ["bipolar", "unipolar"])
def test_a_supply_that_cannot_be_written_back_does_not_discard_the_measurement(
    rendered, capsys, modulation: str
) -> None:
    total = _puts_of_a_whole_run(rendered, capsys, modulation)
    render = rendered(_with_matrix(), start=OTHER_SPLIT)
    second = _MATRIX_SUPPLIES[1]
    render.machine.trip = (total - 3, _fail)

    result = render.run(capsys, modulation)

    assert result["completed"] is True
    assert result["missing"] == {}
    assert Path(result["data_file"]).is_file()
    assert list(result["not_restored"]) == [second]
    assert result["not_restored"][second].startswith("the write back failed: ")
    assert "the supply tripped" in result["not_restored"][second]
    assert sorted([*result["restored"], second]) == sorted(a for a, _ in result["moved"])
    assert second not in result["restored"]
    # every other supply was still tried and is back
    others = {a: v for a, v in OTHER_SPLIT.items() if a != second}
    assert set(others) <= set(result["restored"])
    assert {a: render.machine._state[a] for a in others} == pytest.approx(others)
