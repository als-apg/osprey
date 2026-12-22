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


class Machine(DictConnector):
    """A connector that keeps what it is written and lists every write."""

    def __init__(self, values: dict[str, Any]) -> None:
        super().__init__(values)
        self.puts: list[tuple[str, float]] = []

    def _put(self, channel_address: str, value: Any) -> None:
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

    def run(self, capsys: pytest.CaptureFixture[str], modulation: str) -> dict[str, Any]:
        """Execute the script for ``CORRECTORS``; its one result line."""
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
            )
        )
        capsys.readouterr()
        exec(compile(source, "pyaml_measure", "exec"), {"_execution_dir": str(self.execution)})
        lines = [
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith(RESULT_TAG + " ")
        ]
        assert len(lines) == 1, lines
        result: dict[str, Any] = json.loads(lines[0][len(RESULT_TAG) + 1 :])
        return result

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
    from osprey_facility.served import resolve_served

    steps: dict[str, float] = {}
    built: list[Path] = []

    def channel_limits(address: str) -> Any:
        if address not in steps:
            return None
        return SimpleNamespace(max_step=steps[address], min_value=None, max_value=None)

    monkeypatch.setattr(osprey.runtime, "channel_limits", channel_limits)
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
            served=resolve_served({}, records),
        )
        write_pyaml_view(root / "data" / "pyaml", inputs)
        facts = {"measurement_models": measurement_records(root / "data", records)}
        (root / "data" / "facility_facts.json").write_text(json.dumps(facts), encoding="utf-8")
        ((model, record),) = facts["measurement_models"].items()
        block = hook_measurement(facts, root)[model]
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
        steps.update(max_step or {})
        machine = Machine({str(c["id"]): 0.0 for c in channels} | (start or {}))
        execution = base / "execution"
        execution.mkdir()
        served.return_value = machine
        return Rendered(root, model, record, listed, machine, execution)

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
    assert render.written() == approved
    assert [address for address, _ in result["moved"]] == approved
    # every channel started on what its magnet's strengths give, so each is back there
    assert result["restored"] == approved
    assert {address: render.machine._state[address] for address in approved} == pytest.approx(
        dict.fromkeys(approved, 0.0), abs=1e-12
    )


def _largest(render: Rendered, address: str, start: float = 0.0) -> float:
    """The largest move of one address over the run's writes, from ``start``."""
    values = [start, *(value for written, value in render.machine.puts if written == address)]
    return max(abs(b - a) for a, b in zip(values, values[1:], strict=False))


def test_a_step_is_held_to_half_the_max_step_of_every_supply_it_writes(rendered, capsys) -> None:
    third = _MATRIX_SUPPLIES[2]
    free = rendered(_with_matrix())
    unbound = free.run(capsys, "unipolar")["deltas"]["HC1-H"]
    bound = 0.25 * _largest(free, third)

    render = rendered(_with_matrix(), max_step={third: 2.0 * bound})
    result = render.run(capsys, "unipolar")

    assert result["delta_limited_by"] == third
    assert 0.0 < result["deltas"]["HC1-H"] < unbound
    assert _largest(render, third) == pytest.approx(bound, rel=1e-6)


#: Supply currents that give the strengths of all supplies at zero, split another
#: way than pyAML splits them: the fourth row of the matrix's null space.
OTHER_SPLIT = dict(zip(_MATRIX_SUPPLIES, (0.3, 0.3, -0.3, -0.3), strict=True))


def test_supplies_on_another_split_of_their_strengths_are_reported_as_left_moved(
    rendered, capsys
) -> None:
    """pyAML writes the smallest currents that give the strengths, whatever the supplies held."""
    render = rendered(_with_matrix(), start=OTHER_SPLIT)

    result = render.run(capsys, "bipolar")

    assert result["completed"] is True
    assert [pair for pair in result["moved"] if pair[0] in OTHER_SPLIT] == [
        [address, before] for address, before in OTHER_SPLIT.items()
    ]
    assert not set(result["restored"]) & set(OTHER_SPLIT)
    assert {a: render.machine._state[a] for a in OTHER_SPLIT} == pytest.approx(
        dict.fromkeys(OTHER_SPLIT, 0.0), abs=1e-9
    )


def test_a_step_that_would_move_a_supply_past_its_bound_from_another_split_is_refused(
    rendered, capsys
) -> None:
    render = rendered(_with_matrix(), start=OTHER_SPLIT, max_step={_MATRIX_SUPPLIES[1]: 0.1})

    result = render.run(capsys, "bipolar")

    assert "do not hold what its magnet's strengths give" in result["refused"]
    assert _MATRIX_SUPPLIES[1] in result["refused"]
    assert render.machine.puts == []
