"""What an active scenario states that has no effect on this deployment, and why.

The simulator view marks a scenario's errors on a model the render does not
serve (``errors[<model>].inactive``). :func:`without_effect` reads them off the
view's scenarios for the active set, in the set's order, and each item prints
as one line saying where the errors were stated, with the locations listed when
they are few.
"""

from __future__ import annotations

from types import MappingProxyType

import pytest

from osprey.simulation.no_effect import NoEffect, without_effect

NOT_SIMULATED = "model not simulated"


def _inactive(*stated: str) -> dict:
    return {"targets": {}, "stated": list(stated), "inactive": NOT_SIMULATED}


SCENARIOS = {
    "lines-off": {
        "name": "lines-off",
        "errors": {
            "LTB": _inactive("devices.LTB/Q1"),
            "BTS": _inactive("devices.BTS/Q2", "devices.BTS/Q1"),
            "SR": {"targets": {"QF1": {"dy": 1e-5}}, "stated": ["elements.SR.QF1"]},
        },
        "channel_faults": {"LTB:Q1:SP": "stuck"},
    },
    "ring-ok": {
        "name": "ring-ok",
        "errors": {"SR": {"targets": {"QF1": {"dx": 1e-5}}, "stated": ["places.SR"]}},
        "channel_faults": {"SR:Q2:SP": "unreachable"},
    },
}

LINES = [
    "lines-off: errors at 2 locations have no effect (model BTS not simulated): "
    "devices.BTS/Q1, devices.BTS/Q2",
    "lines-off: errors at 1 location have no effect (model LTB not simulated): devices.LTB/Q1",
]


def test_each_item_carries_the_facts_its_line_states() -> None:
    _bts, ltb = without_effect(SCENARIOS, ["lines-off"])

    assert ltb == NoEffect(
        scenario="lines-off", model="LTB", reason=NOT_SIMULATED, stated=("devices.LTB/Q1",)
    )


@pytest.mark.parametrize("active", [["nominal", "ring-ok"], ["ring-ok"]])
def test_a_set_whose_content_all_applies_names_nothing(active: list[str]) -> None:
    assert without_effect(SCENARIOS, active) == ()


def test_many_locations_are_counted_not_listed() -> None:
    stated = [f"devices.LTB/Q{n}" for n in range(1, 5)]
    scenarios = {"line-off": {"errors": {"LTB": _inactive(*stated)}}}

    assert [item.line() for item in without_effect(scenarios, ["line-off"])] == [
        "line-off: errors at 4 locations have no effect (model LTB not simulated)"
    ]


@pytest.mark.parametrize("frozen", [False, True], ids=["plain", "read-only"])
def test_the_views_read_only_documents_read_the_same(frozen: bool) -> None:
    """``SimulatorView.scenarios()`` hands back read-only mappings and tuples."""
    scenario = SCENARIOS["lines-off"]
    if frozen:
        scenario = MappingProxyType(
            {
                **scenario,
                "errors": MappingProxyType(
                    {
                        model: MappingProxyType({**record, "stated": tuple(record["stated"])})
                        for model, record in scenario["errors"].items()
                    }
                ),
            }
        )

    items = without_effect(
        {**SCENARIOS, "lines-off": scenario}, ["nominal", "lines-off", "ring-ok"]
    )

    assert [item.line() for item in items] == LINES
