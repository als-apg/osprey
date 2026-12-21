"""What an active scenario states that has no effect on this deployment, and why.

The simulator view marks a scenario's errors on a model the render does not
serve (``errors[<model>].inactive``) and lists its channel faults on such a
model's channels apart (``inactive_channel_faults``). :func:`without_effect`
reads both off the view's scenarios for the active set, in the set's order, and
each item prints as one line in the words of the scenario file: errors by where
they were stated, channel faults by word and count, with the locations listed
when they are few.
"""

from __future__ import annotations

from types import MappingProxyType

import pytest

from osprey.simulation.no_effect import NoEffect, without_effect

NOT_SIMULATED = "model not simulated"


def _fault(word: str, model: str | None = "LTB") -> dict[str, str]:
    record = {"fault": word, "inactive": NOT_SIMULATED}
    if model is not None:
        record["model"] = model
    return record


SCENARIOS = {
    "line-gone": {
        "name": "line-gone",
        "errors": {
            "LTB": {
                "targets": {"LTB:Q1": {"dx": 1e-4}},
                "stated": ["devices.LTB/Q1"],
                "inactive": NOT_SIMULATED,
            },
            "SR": {"targets": {"QF1": {"dy": 1e-5}}, "stated": ["elements.SR.QF1"]},
        },
        "channel_faults": {"SR:Q1:SP": "stuck"},
        "inactive_channel_faults": {
            "LTB:Q2:SP": _fault("unreachable"),
            "LTB:Q1:SP": _fault("unreachable"),
        },
    },
    "ring-ok": {
        "name": "ring-ok",
        "errors": {"SR": {"targets": {"QF1": {"dx": 1e-5}}, "stated": ["places.SR"]}},
        "channel_faults": {"SR:Q2:SP": "unreachable"},
    },
}


def test_an_inactive_error_and_two_inactive_faults_are_one_line_each() -> None:
    items = without_effect(SCENARIOS, ["nominal", "line-gone", "ring-ok"])

    assert [item.line() for item in items] == [
        "line-gone: errors at 1 location have no effect (model LTB not simulated): devices.LTB/Q1",
        "line-gone: 2 unreachable channel faults have no effect (model LTB not simulated): "
        "LTB:Q1:SP, LTB:Q2:SP",
    ]


def test_each_item_carries_the_facts_its_line_states() -> None:
    error, faults = without_effect(SCENARIOS, ["line-gone"])

    assert error == NoEffect(
        scenario="line-gone",
        kind="errors",
        model="LTB",
        reason=NOT_SIMULATED,
        stated=("devices.LTB/Q1",),
    )
    assert faults == NoEffect(
        scenario="line-gone",
        kind="channel_faults",
        model="LTB",
        reason=NOT_SIMULATED,
        stated=("LTB:Q1:SP", "LTB:Q2:SP"),
        fault="unreachable",
    )


def test_a_scenario_whose_content_all_applies_names_nothing() -> None:
    assert without_effect(SCENARIOS, ["nominal", "ring-ok"]) == ()


def test_an_inactive_scenario_is_not_reported() -> None:
    assert without_effect(SCENARIOS, ["ring-ok"]) == ()


def test_faults_are_grouped_by_model_and_word() -> None:
    scenarios = {
        "lines-gone": {
            "inactive_channel_faults": {
                "BTS:Q1:SP": _fault("stuck", "BTS"),
                "LTB:Q1:SP": _fault("unreachable"),
                "LTB:B1:I": _fault("frozen"),
                "LTB:Q2:SP": _fault("unreachable"),
            }
        }
    }

    lines = [item.line() for item in without_effect(scenarios, ["lines-gone"])]

    assert lines == [
        "lines-gone: 1 stuck channel fault has no effect (model BTS not simulated): BTS:Q1:SP",
        "lines-gone: 1 frozen channel fault has no effect (model LTB not simulated): LTB:B1:I",
        "lines-gone: 2 unreachable channel faults have no effect (model LTB not simulated): "
        "LTB:Q1:SP, LTB:Q2:SP",
    ]


def test_many_locations_are_counted_not_listed() -> None:
    addresses = [f"LTB:Q{n}:SP" for n in range(1, 5)]
    stated = [f"devices.LTB/Q{n}" for n in range(1, 5)]
    scenarios = {
        "line-gone": {
            "errors": {"LTB": {"targets": {}, "stated": stated, "inactive": NOT_SIMULATED}},
            "inactive_channel_faults": {a: _fault("unreachable") for a in addresses},
        }
    }

    lines = [item.line() for item in without_effect(scenarios, ["line-gone"])]

    assert lines == [
        "line-gone: errors at 4 locations have no effect (model LTB not simulated)",
        "line-gone: 4 unreachable channel faults have no effect (model LTB not simulated)",
    ]


def test_a_fault_the_view_names_no_model_for_still_says_why() -> None:
    """A view written before faults named their model still reads: the reason stands alone."""
    scenarios = {"line-gone": {"inactive_channel_faults": {"LTB:Q1:SP": _fault("stuck", None)}}}

    (item,) = without_effect(scenarios, ["line-gone"])

    assert item.line() == (
        "line-gone: 1 stuck channel fault has no effect (model not simulated): LTB:Q1:SP"
    )


@pytest.mark.parametrize("frozen", [False, True], ids=["plain", "read-only"])
def test_the_views_read_only_documents_read_the_same(frozen: bool) -> None:
    """``SimulatorView.scenarios()`` hands back read-only mappings and tuples."""
    scenario = SCENARIOS["line-gone"]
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
                "inactive_channel_faults": MappingProxyType(
                    {a: MappingProxyType(r) for a, r in scenario["inactive_channel_faults"].items()}
                ),
            }
        )

    items = without_effect({"line-gone": scenario}, ["line-gone"])

    assert [item.kind for item in items] == ["errors", "channel_faults"]
