"""Marks, driven by one case table.

``tests/fixtures/settings_changes/mark_cases.json`` holds every case: a setting
change (its change fields, the context its direction needs, old and new), a
switch handle (a watchdog or a skill) and a limits entry (old row, new row,
mode), each with the marks it must carry. No line needs a reason: the marks
are shown, and only "accept all" reads them (``change_rules.accept_all_skips``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from osprey.settings_changes import marks as marks_module
from osprey.settings_changes.handles import LIMITS, PERSON_TEXT, TEXT, handle_of
from osprey.settings_changes.marks import (
    MarkContext,
    handle_fields,
    mark_of,
    mark_of_limit,
)
from osprey.settings_registry import (
    CHANGE_MARKS,
    ChangeFields,
    Direction,
    DirectionKind,
    registry,
)

CASES = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "settings_changes" / "mark_cases.json").read_text()
)


def _direction(raw: Any) -> Direction | None:
    if raw is None:
        return None
    if raw == "strict-first":
        return Direction(DirectionKind.STRICT_FIRST)
    [(form, value)] = raw.items()
    return Direction(DirectionKind(form), tuple(value) if isinstance(value, list) else value)


def _fields(raw: dict[str, Any] | None) -> ChangeFields | None:
    if raw is None:
        return None
    return ChangeFields(
        proposable=True,
        direction=_direction(raw.get("direction")),
        acts_outside=raw.get("acts_outside", False),
        strict=raw.get("strict", False),
    )


def _ids(cases: list[dict[str, Any]]) -> list[str]:
    return [case["id"] for case in cases]


@pytest.mark.parametrize("case", CASES["settings"], ids=_ids(CASES["settings"]))
def test_a_setting_change_is_marked_by_its_change_fields(case: dict[str, Any]) -> None:
    ctx = MarkContext(values=tuple(case["context"].get("values", ())))
    marks = mark_of(_fields(case["fields"]), case["old"], case["new"], ctx)
    assert marks == set(case["marks"])


@pytest.mark.parametrize("case", CASES["switches"], ids=_ids(CASES["switches"]))
def test_a_switch_is_marked_by_its_handle(case: dict[str, Any]) -> None:
    handle, name = handle_of(case["handle"])
    marks = mark_of(handle_fields(handle, name), case["old"], case["new"], MarkContext())
    assert marks == set(case["marks"])


@pytest.mark.parametrize("case", CASES["limits"], ids=_ids(CASES["limits"]))
def test_a_limits_entry_is_marked_field_by_field(case: dict[str, Any]) -> None:
    marks = mark_of_limit(case["old"], case["new"], case["mode"])
    assert marks == set(case["marks"])


def test_the_table_covers_every_direction_form_and_mark() -> None:
    forms = set()
    for case in CASES["settings"]:
        raw = (case["fields"] or {}).get("direction")
        if raw is not None:
            forms.add(raw if isinstance(raw, str) else next(iter(raw)))
            if isinstance(raw, dict) and "range" in raw:
                forms.add(f"range:{raw['range']}")
    assert forms >= {*DirectionKind, "range:low-safe", "range:high-safe"}
    seen = {mark for group in CASES.values() for case in group for mark in case["marks"]}
    assert seen == set(CHANGE_MARKS)


def test_accept_all_leaves_only_loosening_and_acts_outside_lines() -> None:
    registry.cache_clear()
    assert registry().change_rules.accept_all_skips == frozenset({"loosens", "acts_outside"})


def test_no_reason_rule_remains() -> None:
    assert not hasattr(marks_module, "needs_reason")


def test_a_limits_entry_given_as_a_parsed_entry_reads_the_same() -> None:
    @dataclass(frozen=True)
    class Entry:
        min_value: float | None
        max_value: float | None
        max_step: float | None
        writable: bool

    old = Entry(0, 10, 1, True)
    assert mark_of_limit(old, Entry(0, 12, 1, True), "exclusive") == {"loosens"}
    assert (
        mark_of_limit(
            old, {"min_value": 0, "max_value": 10, "max_step": 1, "writable": True}, "exclusive"
        )
        == set()
    )


def test_every_packaged_permission_row_loosens_from_asks_to_runs() -> None:
    reg = registry()
    rows = [
        key
        for key, row in reg.keys.items()
        if key.startswith("approval.tools.") and row.change.proposable
    ]
    assert rows
    for key in [*rows, "approval.tools.a_tool_with_no_row"]:
        fields = reg.change_fields(key)
        ctx = MarkContext(values=reg.keys["approval.tools"].item["values"])
        marks = mark_of(fields, "always", "skip", ctx)
        assert "loosens" in marks, key
        assert ("acts_outside" in marks) is fields.acts_outside, key


def test_a_strict_first_value_off_its_list_is_refused() -> None:
    fields = ChangeFields(proposable=True, direction=Direction(DirectionKind.STRICT_FIRST))
    with pytest.raises(ValueError, match="never"):
        mark_of(fields, "always", "never", MarkContext(values=("always", "skip")))


def test_a_text_handle_carries_no_direction() -> None:
    for handle in (TEXT, PERSON_TEXT):
        fields = handle_fields(handle, "safety")
        assert fields.proposable and fields.direction is None and not fields.acts_outside
        assert not fields.strict


def test_a_limits_entry_is_not_a_switch() -> None:
    with pytest.raises(ValueError, match="mark_of_limit"):
        handle_fields(LIMITS, "SR:RF:01")


def test_marks_read_no_setup_tool_table() -> None:
    source = Path(marks_module.__file__).read_text()
    for forbidden in ("osprey.cli", "_HOT_CHANGE_PATHS", "_COLD_CHANGE_NOTES", "setup_patch"):
        assert forbidden not in source
