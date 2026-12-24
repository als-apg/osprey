"""Where the pyat engine's roster keys a monitor's roll, and which monitors carry element errors."""

from __future__ import annotations

from osprey.simulation.engines.pyat_errors import MONITOR_SCOPE, error_variables

SUPPLY = {
    "inputs": [{"address": "Q:SP"}],
    "element": "Q",
    "direction": "write",
    "engine": {"attribute": "PolynomB", "index": 1},
}


def _reading(address: str, element: str, axis: str) -> dict[str, object]:
    return {
        "reads": [{"address": address}],
        "element": element,
        "direction": "read",
        "engine": {"axis": axis},
    }


def test_roll_is_keyed_by_the_monitor_element() -> None:
    roster = error_variables([_reading("BPM:X", "BPM", "x"), _reading("BPM:Y", "BPM", "y")])

    slot = roster["BPM/roll"]
    assert (slot.address, slot.field, slot.element, slot.scope) == (
        "BPM",
        "roll",
        "BPM",
        MONITOR_SCOPE,
    )
    assert "BPM:X/roll" not in roster


def test_a_monitor_read_on_y_alone_keeps_its_roll_on_the_element() -> None:
    assert "BPM/roll" in error_variables([_reading("BPM:Y", "BPM", "y")])


def test_a_turn_by_turn_only_monitor_carries_no_element_error() -> None:
    records = [
        {
            "reads": [{"address": f"BPM:T{s}"}],
            "element": "BPM",
            "direction": "read",
            "engine": {"signal": f"turn_{s}"},
        }
        for s in ("x", "y", "sum")
    ]
    roster = error_variables([SUPPLY, *records])

    assert not [name for name in roster if name.startswith("BPM/")]
    assert "BPM:Tsum/gain" in roster
    assert "Q/dx" in roster
