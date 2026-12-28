"""The application's declaration, its shapes, its link and its health answer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import machine_state_app
import pytest
from fastapi.testclient import TestClient
from machine_state_app import APP_NAME, shapes
from machine_state_app.link import comparison_link
from machine_state_app.server import create_app
from machine_state_app.shapes import (
    GROUPS,
    AbsoluteLimit,
    Availability,
    Cell,
    ComparedSide,
    Comparison,
    Counts,
    DeleteRequest,
    ListEntry,
    ReferenceRequest,
    RelativeLimit,
    Row,
    SavedChannel,
    SavedState,
    SaveRequest,
    Status,
    Summary,
    check_side,
)
from pydantic import BaseModel, ValidationError

from osprey.apps.boundary import check_package
from osprey.apps.loader import load
from osprey.apps.rules import Reserved, validate
from osprey.profiles import presets
from osprey_connectors.v2.record import Record, parse_instant
from tests.apps.machine_state._agent import read_manifest

PRESETS_ROOT = Path(presets.__file__).parent
APP_DIR = PRESETS_ROOT / "apps" / APP_NAME
PACKAGE = Path(machine_state_app.__file__).resolve().parent
NOON = parse_instant("2027-01-05T12:00:00+00:00")


# --- the declaration ----------------------------------------------------------


def test_every_app_scoped_identifier_is_the_applications_name() -> None:
    manifest = read_manifest()
    assert manifest.name == APP_NAME
    assert list(manifest.containers) == [APP_NAME]
    assert manifest.containers[APP_NAME].runtime == "osprey"
    assert manifest.containers[APP_NAME].state == f"var/{APP_NAME}"
    assert manifest.panel is not None
    assert (manifest.panel.id, manifest.panel.container) == (APP_NAME, APP_NAME)


def test_the_container_reads_the_machine_and_never_writes_it() -> None:
    manifest = read_manifest()
    container = manifest.containers[APP_NAME]
    assert container.reads_target is True
    assert container.drives_target is False
    assert container.control_identity is False
    assert manifest.tools is not None
    assert manifest.tools.approval == []


def test_the_panel_is_a_door_the_agent_reads_through() -> None:
    panel = read_manifest().panel
    assert panel is not None
    assert panel.door_only is True
    assert panel.launch_token is False
    assert panel.roster_grant is not None
    assert panel.read_timeout_s == 60
    assert [(route.method, route.path) for route in panel.agent_routes] == [
        ("GET", machine_state_app.STATUS_ROUTE),
        ("GET", machine_state_app.STATES_ROUTE),
        ("GET", machine_state_app.STATE_ROUTE),
        ("GET", machine_state_app.COMPARE_ROUTE),
    ]


def test_a_person_confirms_each_save_and_each_mark() -> None:
    tools = read_manifest().tools
    assert tools is not None
    assert tools.read == [
        "machine_state_status",
        "machine_state_list",
        "machine_state_open",
        "machine_state_compare",
    ]
    confirmed = {}
    for entry in tools.confirm:
        assert entry.route is not None
        [digest] = entry.bind.input_digests
        assert digest.field == "approved_request"
        for name in digest.over:
            assert "{{ input." + name + " }}" in entry.prompt
        confirmed[entry.tool] = ((entry.route.method, entry.route.path), digest.over)
    assert confirmed == {
        "machine_state_save": (
            ("POST", machine_state_app.STATES_ROUTE),
            ["name", "comment", "at"],
        ),
        "machine_state_mark": (("POST", machine_state_app.REFERENCE_ROUTE), ["name"]),
    }


def test_no_agent_route_deletes() -> None:
    assert machine_state_app.DELETE_ROUTE not in (APP_DIR / "app.yml").read_text()


def test_the_loader_and_the_rules_accept_the_application() -> None:
    manifests = load(PRESETS_ROOT, [APP_NAME])
    assert [manifest.name for manifest in manifests] == [APP_NAME]
    nothing: frozenset[str] = frozenset()
    validate(manifests, logins={}, reserved=Reserved(nothing, nothing, nothing, nothing))


def test_no_shipped_preset_enables_the_application() -> None:
    for preset in PRESETS_ROOT.glob("*.yml"):
        assert APP_NAME not in preset.read_text(encoding="utf-8"), preset.name


def test_the_package_stays_inside_the_boundary() -> None:
    assert check_package(PACKAGE) == []


# --- the shapes ---------------------------------------------------------------


def _entry(**fields: Any) -> ListEntry:
    return ListEntry(**{"channel": "A:SP", "system": "Magnets", **fields})


def _row(a: Cell, b: Cell, result: str, **fields: Any) -> Row:
    given: dict[str, Any] = {
        "channel": "A:SP",
        "system": None,
        "kind": "setting",
        "name": None,
        "unit": None,
    }
    given |= {"limit": None, "change": None, "reason": None, "a": a, "b": b, "result": result}
    return Row(**(given | fields))


def _state(**fields: Any) -> SavedState:
    given: dict[str, Any] = {
        "id": "s1",
        "name": "Before the shutdown",
        "comment": "",
        "at": NOON,
        "source": "live",
        "saved_at": NOON,
        "saved_by": "alice",
        "by_agent": False,
        "channels": {
            "A:SP": SavedChannel(
                entry=_entry(limit=RelativeLimit(relative=0.01)),
                unit="A",
                cell=Cell(value=5.0, at=NOON, severity=0),
            ),
            "B:SP": SavedChannel(
                entry=_entry(channel="B:SP"), unit=None, cell=Cell(missing="no_answer")
            ),
        },
        "missing_count": 1,
    }
    return SavedState(**(given | fields))


def test_every_shape_is_a_strict_closed_frozen_record() -> None:
    found = [
        value
        for value in vars(shapes).values()
        if isinstance(value, type) and issubclass(value, BaseModel) and value is not Record
    ]
    assert len(found) > 10
    for shape in found:
        assert issubclass(shape, Record)


@pytest.mark.parametrize("extra", ["values", "saved_by", "by_agent"])
def test_a_request_with_any_other_field_is_refused(extra: str) -> None:
    body = {"name": "n", "comment": ""}
    assert SaveRequest.model_validate(body).at is None
    with pytest.raises(ValidationError):
        SaveRequest.model_validate({**body, extra: "x"})
    with pytest.raises(ValidationError):
        ReferenceRequest.model_validate({"id": "s1", extra: "x"})
    with pytest.raises(ValidationError):
        DeleteRequest.model_validate({"id": "s1", extra: "x"})


def test_a_reference_request_names_its_state() -> None:
    assert ReferenceRequest.model_validate({"id": "s1"}).marked is True
    assert ReferenceRequest.model_validate({"id": "s1", "marked": False}).marked is False
    for unnamed in ({}, {"id": None}, {"marked": False}, {"id": None, "marked": False}):
        with pytest.raises(ValidationError):
            ReferenceRequest.model_validate(unnamed)


@pytest.mark.parametrize("name", ["", "   ", "two\nlines", "x" * 121])
def test_a_name_is_one_line_with_something_on_it(name: str) -> None:
    with pytest.raises(ValidationError):
        SaveRequest(name=name, comment="")


@pytest.mark.parametrize("state_id", ["", "../s1", "a/b", ".s1", "s1\n", "s 1"])
def test_an_id_holds_no_path(state_id: str) -> None:
    with pytest.raises(ValidationError):
        DeleteRequest(id=state_id)
    with pytest.raises(ValueError):
        check_side(f"state:{state_id}")


def test_a_list_entry_is_a_setting_without_a_limit_unless_it_says_so() -> None:
    entry = ListEntry(channel="A:SP")
    assert (entry.system, entry.kind, entry.limit) == (None, "setting", None)


def test_a_limit_is_one_positive_number() -> None:
    read = ListEntry.model_validate({"channel": "A", "limit": {"absolute": 2}})
    assert read.limit == AbsoluteLimit(absolute=2.0)
    assert read.model_dump(mode="json")["limit"] == {"absolute": 2.0}
    for limit in (
        {},
        {"absolute": 1.0, "relative": 0.1},
        {"absolute": 0},
        {"relative": -0.1},
        {"absolute": math.inf},
        {"absolute": True},
    ):
        with pytest.raises(ValidationError):
            ListEntry.model_validate({"channel": "A", "limit": limit})


@pytest.mark.parametrize(
    "cell",
    [
        Cell(value=5, at=NOON, severity=0),
        Cell(value=5.0),
        Cell(value=0.1),
        Cell(value=1, label="On"),
        Cell(value=""),
        Cell(value="text", severity=3),
        Cell(missing="no_answer"),
        Cell(missing="not_a_value", at=NOON, severity=3),
    ],
)
def test_a_cell_is_the_same_after_a_reload(cell: Cell) -> None:
    again = Cell.model_validate(json.loads(cell.model_dump_json()))
    assert again == cell
    assert type(again.value) is type(cell.value)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"value": 1, "missing": "no_answer"},
        {"value": math.nan},
        {"value": math.inf},
        {"value": True},
        {"value": [1, 2]},
        {"missing": "unknown"},
    ],
)
def test_a_cell_is_a_value_or_a_reason(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Cell(**fields)


@pytest.mark.parametrize(
    "side", ["now", "reference", "state:s1", "at:2027-01-05T08:00:00-08:00", "at:2027-01-05T08:00Z"]
)
def test_the_sides_of_a_comparison(side: str) -> None:
    assert check_side(side) == side


@pytest.mark.parametrize(
    "side", ["", "Now", "now:", "state", "at:", "at:2027-01-05T08:00:00", "at:yesterday", "live"]
)
def test_anything_else_is_no_side(side: str) -> None:
    with pytest.raises(ValueError):
        check_side(side)


def test_only_the_reference_says_who_marked_it() -> None:
    read: dict[str, Any] = {"at": NOON, "source": "live"}
    ComparedSide(side="reference", marked_by="bob", marked_at=NOON, **read)
    ComparedSide(side="now", **read)
    for wrong in (
        {"side": "reference"},
        {"side": "reference", "marked_by": "bob"},
        {"side": "state:s1", "marked_by": "bob", "marked_at": NOON},
    ):
        with pytest.raises(ValidationError):
            ComparedSide(**read, **wrong)


ONE, TWO = Cell(value=1), Cell(value=2)
SILENT, UNREAD = Cell(missing="no_answer"), Cell(missing="not_a_value")


@pytest.mark.parametrize(
    ("row", "group"),
    [
        (_row(ONE, TWO, "different"), "different"),
        (_row(ONE, TWO, "different", kind="switch"), "different"),
        (_row(ONE, TWO, "different", kind="reading"), "readings_different"),
        (_row(ONE, ONE, "same", kind="reading"), "same"),
        (_row(ONE, UNREAD, "not_comparable", reason="b is an array"), "not_comparable"),
        (_row(SILENT, ONE, "no_value"), "no_answer"),
        (_row(UNREAD, SILENT, "no_value"), "no_answer"),
        (_row(Cell(missing="not_in_list"), SILENT, "no_value"), "not_in_list"),
        (_row(SILENT, Cell(missing="not_archived"), "no_value"), "no_answer"),
    ],
)
def test_a_row_is_in_one_group(row: Row, group: str) -> None:
    assert row.group == group
    counts = Counts.of([row])
    assert counts.model_dump() == {name: int(name == group) for name in GROUPS}


@pytest.mark.parametrize(
    ("a", "b", "result", "reason"),
    [
        (ONE, SILENT, "different", None),
        (ONE, TWO, "no_value", None),
        (ONE, UNREAD, "no_value", None),
        (ONE, UNREAD, "not_comparable", None),
        (ONE, TWO, "different", "because"),
    ],
)
def test_a_row_does_not_contradict_its_cells(
    a: Cell, b: Cell, result: str, reason: str | None
) -> None:
    with pytest.raises(ValidationError):
        _row(a, b, result, reason=reason)


def test_the_groups_are_the_counts() -> None:
    assert tuple(Counts.model_fields) == GROUPS


def test_the_counts_of_a_comparison_are_those_of_its_rows() -> None:
    now = ComparedSide(side="now", at=NOON, source="live")
    then = ComparedSide(side="at:2027-01-01T00:00:00Z", at=NOON, source="archive")
    rows = (_row(ONE, TWO, "different"), _row(SILENT, ONE, "no_value"))
    comparison = Comparison(a=then, b=now, systems=None, counts=Counts.of(rows), rows=rows)
    assert Comparison.model_validate(json.loads(comparison.model_dump_json())) == comparison
    with pytest.raises(ValidationError):
        Comparison(a=then, b=now, systems=None, counts=Counts.of(rows[:1]), rows=rows)


def test_a_saved_state_is_the_same_after_a_reload() -> None:
    state = _state()
    stored = json.loads(state.model_dump_json())
    assert stored["at"] == "2027-01-05T12:00:00+00:00"
    assert SavedState.model_validate(stored) == state


def test_a_saved_state_counts_its_channels_without_a_value() -> None:
    with pytest.raises(ValidationError):
        _state(missing_count=0)
    answered = SavedChannel(entry=_entry(), unit=None, cell=UNREAD)
    assert _state(channels={"A:SP": answered}, missing_count=0).missing_count == 0


def test_a_saved_channel_is_kept_under_its_own_address() -> None:
    with pytest.raises(ValidationError):
        _state(
            channels={"C:SP": SavedChannel(entry=_entry(), unit=None, cell=ONE)}, missing_count=0
        )


def test_a_summary_is_complete_or_says_why_not() -> None:
    summary = _state().summary(reference=True)
    assert (summary.id, summary.missing_count, summary.reference) == ("s1", 1, True)
    assert summary.unusable is None
    assert Summary(id="s2", reference=False, unusable="the file is not JSON").name is None
    with pytest.raises(ValidationError):
        Summary(id="s2", reference=False)


def test_a_status_says_why_something_is_not_available() -> None:
    past = Availability(available=False, reason="past moments are not available here")
    status = Status(available=True, channel_count=2, systems=("RF",), archive=past, reference=None)
    assert status.reason is None
    for wrong in ({"available": False}, {"available": True, "reason": "but"}):
        with pytest.raises(ValidationError):
            Availability(**wrong)


# --- the link -----------------------------------------------------------------


def test_the_link_opens_the_comparison_in_the_channels_tab() -> None:
    assert comparison_link("reference", "now") == (
        "/panel/channel-finder/#/machine-state?a=reference&b=now"
    )
    assert comparison_link(
        "at:2027-01-05T08:00:00+00:00", "state:s1", systems=["RF", "A&B +1%"], show="different"
    ) == (
        "/panel/channel-finder/#/machine-state?a=at%3A2027-01-05T08%3A00%3A00%2B00%3A00"
        "&b=state%3As1&system=RF&system=A%26B%20%2B1%25&show=different"
    )


def test_the_link_encodes_as_encode_uri_component_does() -> None:
    link = comparison_link("now", "reference", systems=["a(b)!*'~-_./Ä"])
    assert link.endswith("&system=a(b)!*'~-_.%2F%C3%84")


def test_the_link_refuses_what_the_page_cannot_open() -> None:
    for group in GROUPS:
        assert comparison_link("now", "reference", show=group).endswith(f"&show={group}")
    with pytest.raises(ValueError, match="no_value"):
        comparison_link("now", "reference", show="no_value")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        comparison_link("today", "reference")


# --- the backend --------------------------------------------------------------


def test_the_backend_answers_its_health_probe() -> None:
    with TestClient(create_app()) as client:
        answer = client.get(read_manifest().containers[APP_NAME].health or "")
    assert (answer.status_code, answer.json()) == (200, {"status": "ok"})
