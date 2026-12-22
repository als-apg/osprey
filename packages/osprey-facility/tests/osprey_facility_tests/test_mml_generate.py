"""Tests for the generator: part A of a Middle Layer configuration from the model.

The facility here is a small made-up one, written into ``tmp_path`` by
:func:`facility`: one family ``PICK`` of three devices whose ids sort in another
order than their rows, a typed per-value layer (``only/``), held data, a deck, a
limits file, a form file and an ownership table. Each test changes one input and
checks what the generator makes of it.
"""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey_facility.layers.mml import generate as gen
from osprey_facility.layers.mml import record
from osprey_facility.layers.mml.record import Cell, Char, Handle, Numeric, Struct, char, numeric

# ── The made-up facility ──────────────────────────────────────────────────────

GROUPS = [{"id": "PICK", "members": ["RING/PC", "RING/PA", "RING/PB"]}]
#: Ids sort PA, PB, PC; the rows put them PB, PC, PA.
DEVICES = [
    {"id": "RING/PA", "model": "RING", "s": 30.5, "label": "PICK(2,1)"},
    {"id": "RING/PB", "model": "RING", "s": 1.25, "label": "PICK(1,1)"},
    {"id": "RING/PC", "model": "RING", "s": 12.0, "label": "PICK(1,2)"},
]
ROWS = [
    {"model": "RING", "family": "PICK", "device_list": [1, 1], "device": "RING/PB"},
    {"model": "RING", "family": "PICK", "device_list": [1, 2], "device": "RING/PC"},
    {"model": "RING", "family": "PICK", "device_list": [2, 1], "device": "RING/PA"},
]
#: The channel names in row order: PB, PC, PA. The file holds them sorted.
NAMES = ["c:PB:X", "c:PC:X", "c:PA:X"]
CHANNELS = [
    {"id": "c:PA:X", "unit": "mm", "tolerance": 0.3, "usage": ["Monitor", "Save"]},
    {"id": "c:PA:X:SP", "unit": "A"},
    {"id": "c:PB:X", "unit": "mm", "tolerance": 0.1, "usage": ["Monitor", "Save"]},
    {"id": "c:PB:X:SP", "unit": "A"},
    {"id": "c:PC:X", "unit": "mm", "tolerance": 0.2, "usage": ["Monitor", "Save"]},
    {"id": "c:PC:X:SP", "unit": "A"},
]
SETPOINTS = ["c:PB:X:SP", "c:PC:X:SP", "c:PA:X:SP"]
LIMITS = {
    "records": [
        {"address": "c:PA:X:SP", "min_value": -3.0, "max_value": 3.0},
        {"address": "c:PB:X:SP", "min_value": -1.0, "max_value": 1.0},
        {"address": "c:PC:X:SP", "min_value": -2.0, "max_value": 2.0},
    ]
}

#: Channel facts as the accelerator object states them: each channel names the
#: devices it is a field's channel of. PC has no ``Read`` channel (a blank row);
#: one ``Kick`` channel serves all three devices.
FACT_CHANNELS = [
    {
        "id": "f:PA",
        "attributes": {
            "fields": {"PICK": {"Read": ["RING/PA"]}},
            "conversion": {"hardware_unit": "mm", "physics_unit": "m", "factor": 0.001},
            "usage": ["Monitor"],
        },
    },
    {
        "id": "f:PB",
        "attributes": {
            "fields": {"PICK": {"Read": ["RING/PB"]}},
            "conversion": {"hardware_unit": "mm", "physics_unit": "m", "factor": 0.001},
            "usage": ["Monitor"],
        },
    },
    {
        "id": "f:K",
        "attributes": {
            "fields": {"PICK": {"Kick": ["RING/PA", "RING/PB", "RING/PC"]}},
            "conversion": {
                "hardware_unit": "A",
                "physics_unit": "rad",
                "function": "amp2k",
                "inverse_function": "k2amp",
            },
        },
    },
]
#: A family's facts for a field that names no channel.
FAMILIES = [{"model": "RING", "family": "PICK", "fields": {"Count": {"channel": None}}}]
LINEAR = {
    "curve": {"linear": {"gain": 2.0, "offset": 0.5}},
    "inverse": {"linear": {"gain": 0.5, "offset": -0.25}},
    "energy_scaling": "none",
}
#: The model's wiring: the Kick channel drives two deck elements of each device.
MODELS = [
    {
        "name": "RING",
        "deck": "decks/RING.json",
        "wiring": [
            {
                "inputs": [{"address": "f:K"}],
                "slices": [
                    {"element": "PK_1", "device": "RING/PB"},
                    {"element": "PK_2", "device": "RING/PB"},
                    {"element": "PK_3", "device": "RING/PC"},
                    {"element": "PK_4", "device": "RING/PC"},
                    {"element": "PK_5", "device": "RING/PA"},
                    {"element": "PK_6", "device": "RING/PA"},
                ],
                "calibration": LINEAR,
            }
        ],
    }
]
#: The deck: the elements PK_1 to PK_6 are at the places 2 to 7.
ELEMENTS = [{"FamName": "INJ"}] + [{"FamName": f"PK_{k}", "Class": "Pick"} for k in range(1, 7)]

VALUE_COLUMNS = ["path", "kind", "matlab_class", "size", "value", "source"]


def _hex(*values: float) -> str:
    return ";".join(struct.pack(">d", v).hex() for v in values)


def _padded(names: list[str], width: int) -> str:
    return "\n".join(n.ljust(width) for n in names)


ONLY_ROWS = [
    [".AO.PICK.Monitor.Mode", "mode string", "char", "1x9", "Simulator", "a.m:1"],
    [".AO.PICK.Monitor.ChannelNames", "channel name", "char", "3x8", _padded(NAMES, 8), "a.m:2"],
    [".AO.PICK.Setpoint.ChannelNames", "channel name", "char", "3x9", _padded(SETPOINTS, 9), "a"],
    [".AO.PICK.Setpoint.Get", "access function", "function_handle", "1x1", "@getpick", "a.m:3"],
    [".AD.Name", "identity", "char", "1x4", "RING", "b.m:1"],
    [
        ".AD.Files",
        "data file name",
        "cell",
        "1x2",
        json.dumps(
            [
                {"class": "char", "size": [1, 1], "rows": ["a"]},
                {"class": "char", "size": [1, 2], "rows": ["bc"]},
            ],
            separators=(",", ":"),
        ),
        "b.m:2",
    ],
    [".AD.Flags", "behaviour setting", "logical", "1x2", "01;00", "b.m:3"],
    [".AD.Zero", "behaviour setting", "double", "1x2", _hex(-0.0, float("nan")), "b.m:4"],
]
HELD_ROWS = [
    {
        "model": "RING",
        "locator": "AO.PICK.Status",
        "matlab_class": "double",
        "size": "3x1",
        "value": _hex(1.0, 0.0, 1.0),
        "measured": "",
        "date": "",
        "source": "a.m:9",
    }
]
FORM_ROWS = [
    [".AO", "fields", "PICK"],
    [".AO.PICK", "fields", "FamilyName;DeviceList;Position;Status;Monitor;Setpoint;AT"],
    [".AO.PICK.Monitor", "fields", "Mode;ChannelNames;HWUnits;Tolerance;MemberOf;PhysicsUnits"],
    [".AO.PICK.Monitor.ChannelNames", "padding", "3x8"],
    [".AO.PICK.Monitor.PhysicsUnits", "empty", "char 0x0"],
    [".AO.PICK.Setpoint", "fields", "ChannelNames;Range;Get"],
    [".AD", "fields", "Name;Energy;Files;Flags;Zero;Directory"],
]

TABLE_COLUMNS = [
    "value_path",
    "class",
    "owner",
    "fact_path",
    "held",
    "derived_from",
    "reason",
    "source",
]
TABLE = [
    [".AO.PICK.FamilyName", "device list", "generic", "layer/groups.yaml#id=PICK/id"],
    [
        ".AO.PICK.DeviceList",
        "device list",
        "generic",
        "layer/devices.yaml#id=[layer/groups.yaml#id=PICK/members]/id",
    ],
    [
        ".AO.PICK.Position",
        "position",
        "generic",
        "layer/devices.yaml#id=[layer/groups.yaml#id=PICK/members]/s",
    ],
    [".AO.PICK.Status", "operational state", "generic", "held.csv#locator=AO.PICK.Status/value"],
    [
        ".AO.PICK.Monitor.Mode",
        "mode string",
        "ml-only",
        "only/ao.csv#path=.AO.PICK.Monitor.Mode/value",
    ],
    [
        ".AO.PICK.Monitor.ChannelNames",
        "channel name",
        "ml-only",
        "only/ao.csv#path=.AO.PICK.Monitor.ChannelNames/value",
    ],
    [
        ".AO.PICK.Monitor.HWUnits",
        "unit",
        "generic",
        "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}/unit",
    ],
    [
        ".AO.PICK.Monitor.Tolerance",
        "tolerance",
        "generic",
        "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}/tolerance",
    ],
    [
        ".AO.PICK.Monitor.MemberOf",
        "grouping",
        "generic",
        "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}/usage",
    ],
    [
        ".AO.PICK.Monitor.PhysicsUnits",
        "unit",
        "generic",
        "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}/physics_unit",
    ],
    [
        ".AO.PICK.Setpoint.ChannelNames",
        "channel name",
        "ml-only",
        "only/ao.csv#path=.AO.PICK.Setpoint.ChannelNames/value",
    ],
    [
        ".AO.PICK.Setpoint.Range",
        "limit",
        "generic",
        "limits.yaml#records/address={.AO.PICK.Setpoint.ChannelNames}",
    ],
    [
        ".AO.PICK.Setpoint.Get",
        "access function",
        "ml-only",
        "only/ao.csv#path=.AO.PICK.Setpoint.Get/value",
    ],
    [".AD.Name", "identity", "ml-only", "only/ad.csv#path=.AD.Name/value"],
    [".AD.Energy", "ring constant", "generic", "decks/RING.json#properties/energy"],
    [".AD.Files", "data file name", "ml-only", "only/ad.csv#path=.AD.Files/value"],
    [".AD.Flags", "behaviour setting", "ml-only", "only/ad.csv#path=.AD.Flags/value"],
    [".AD.Zero", "behaviour setting", "ml-only", "only/ad.csv#path=.AD.Zero/value"],
    [".AD.Directory.DataRoot", "environment", "logic", "", "", "", "host-dependent: the host"],
    [
        ".THERING{1}.FamName",
        "element name",
        "ml-only",
        "only/thering.csv#path=.THERING{1}.FamName/value",
    ],
]
GUARD_COLUMNS = ["value_path", "address", "min_value", "max_value", "date", "owner", "word"]


def _csv(
    columns: list[str], rows: list[list[str]] | list[dict[str, str]], comment: str = ""
) -> str:
    buffer = io.StringIO()
    if comment:
        buffer.write(f"# {comment}\n")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        values = [row.get(c, "") for c in columns] if isinstance(row, dict) else row
        writer.writerow(list(values) + [""] * (len(columns) - len(values)))
    return buffer.getvalue()


def _yaml(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _write_table(root: Path, rows: list[list[str]]) -> Path:
    path = root / "own" / "PART-A.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_csv(TABLE_COLUMNS, rows, "the owner of each value"), encoding="utf-8")
    return path


def _write_guard(root: Path, rows: list[list[str]]) -> Path:
    path = root / "own" / "guard.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_csv(GUARD_COLUMNS, rows, "the owner's word"), encoding="utf-8")
    return path


@pytest.fixture
def facility(tmp_path: Path) -> Path:
    root = tmp_path / "facility"
    _yaml(root / "layer" / "groups.yaml", GROUPS)
    _yaml(root / "layer" / "devices.yaml", DEVICES)
    _yaml(root / "layer" / "channels.yaml", CHANNELS)
    _yaml(root / "limits.yaml", LIMITS)
    rows = root / "imported" / "mml" / "rows.json"
    rows.parent.mkdir(parents=True)
    rows.write_text(json.dumps({"rows": ROWS, "schema": "osprey.facility.mml_rows/1"}), "utf-8")
    deck = root / "decks" / "RING.json"
    deck.parent.mkdir(parents=True)
    deck.write_text(
        json.dumps({"properties": {"energy": 1.5, "harmonic_number": 7}, "elements": ELEMENTS}),
        "utf-8",
    )
    _yaml(root / "facts" / "channels.yaml", FACT_CHANNELS)
    (root / "facts" / "families.json").write_text(json.dumps(FAMILIES), "utf-8")
    _yaml(root / "facts" / "models.yaml", MODELS)
    only = root / "only"
    only.mkdir()
    (only / "ao.csv").write_text(
        _csv(VALUE_COLUMNS, [r for r in ONLY_ROWS if r[0].startswith(".AO")], "per value"), "utf-8"
    )
    (only / "ad.csv").write_text(
        _csv(VALUE_COLUMNS, [r for r in ONLY_ROWS if r[0].startswith(".AD")], "per value"), "utf-8"
    )
    (only / "form.csv").write_text(_csv(["path", "fact", "value", "source"], FORM_ROWS), "utf-8")
    (root / "held.csv").write_text(
        _csv(
            ["model", "locator", "matlab_class", "size", "value", "measured", "date", "source"],
            HELD_ROWS,
        ),
        "utf-8",
    )
    _write_table(root, TABLE)
    _write_guard(root, [])
    return root


def _run(root: Path, **kwargs: object) -> gen.Generated:
    kwargs.setdefault("form", root / "only" / "form.csv")
    return gen.generate(root, root / "own" / "PART-A.csv", **kwargs)


def _field(value: record.Value, path: str) -> record.Value:
    for name in path.strip(".").split("."):
        assert isinstance(value, Struct), path
        value = value[name]
    return value


def _ao(result: gen.Generated, path: str) -> record.Value:
    return _field(result.parts["AO"], path)


def _ad(result: gen.Generated, path: str) -> record.Value:
    return _field(result.parts["AD"], path)


def _column(*values: float) -> Numeric:
    return numeric([[v] for v in values])


def _table_with(facility: Path, *rows: list[str]) -> None:
    """The table, each given row replacing the row of its value path or added."""
    given = {row[0]: row for row in rows}
    kept = [given.pop(row[0], row) for row in TABLE]
    _write_table(facility, kept + list(given.values()))


def _form_with(facility: Path, *rows: str) -> None:
    path = facility / "only" / "form.csv"
    path.write_text(path.read_text("utf-8") + "".join(f"{r}\n" for r in rows), "utf-8")


#: The table rows of the real table's spellings: device records of the row table,
#: channels selected by the devices they serve, and facts keyed by those channels.
READ = [
    ".AO.PICK.Read.ChannelNames",
    "channel name",
    "generic",
    "facts/channels.yaml#attributes.fields.PICK.Read=*/id",
]
KICK = [
    ".AO.PICK.Kick.ChannelNames",
    "channel name",
    "generic",
    "facts/channels.yaml#attributes.fields.PICK.Kick=*/id",
]


def _by(field: str, leaf: str, path: str = "facts/channels.yaml") -> str:
    return f"{path}#id={{.AO.PICK.{field}.ChannelNames}}/{leaf}"


# ── The values ────────────────────────────────────────────────────────────────


def test_the_parts_are_ao_and_ad(facility: Path) -> None:
    result = _run(facility)
    assert list(result.parts) == ["AO", "AD"]


def test_a_text_fact_is_a_char_row(facility: Path) -> None:
    assert _ao(_run(facility), "PICK.FamilyName") == char("PICK")


def test_a_typed_fact_keeps_class_size_and_bits(facility: Path) -> None:
    result = _run(facility)
    assert _ao(result, "PICK.Monitor.Mode") == char("Simulator")
    assert _ao(result, "PICK.Monitor.ChannelNames") == Char(
        (3, 8), tuple(n.ljust(8) for n in NAMES)
    )
    assert _ao(result, "PICK.Setpoint.Get") == Handle("@getpick")
    assert _ad(result, "Files") == Cell((1, 2), (char("a"), char("bc")))
    assert _ad(result, "Flags") == Numeric("logical", (1, 2), (1, 0))
    zero = _ad(result, "Zero")
    assert zero == Numeric("double", (1, 2), (0x8000000000000000, 0x7FF8000000000000))
    assert _ao(result, "PICK.Status") == _column(1.0, 0.0, 1.0)


def test_a_number_fact_is_a_double_scalar(facility: Path) -> None:
    assert _ad(_run(facility), "Energy") == numeric(1.5)


def test_device_facts_follow_the_rows_of_the_family(facility: Path) -> None:
    result = _run(facility)
    assert _ao(result, "PICK.DeviceList") == numeric([[1, 1], [1, 2], [2, 1]], "double")
    assert _ao(result, "PICK.Position") == _column(1.25, 12.0, 30.5)


def test_a_fact_selected_by_a_value_follows_that_value_in_order(facility: Path) -> None:
    assert _ao(_run(facility), "PICK.Monitor.Tolerance") == _column(0.1, 0.2, 0.3)


def test_one_value_for_every_device_is_stated_once(facility: Path) -> None:
    result = _run(facility)
    assert _ao(result, "PICK.Monitor.HWUnits") == char("mm")
    assert _ao(result, "PICK.Monitor.MemberOf") == Cell((2, 1), (char("Monitor"), char("Save")))


def test_a_limit_record_is_its_band_per_channel(facility: Path) -> None:
    assert _ao(_run(facility), "PICK.Setpoint.Range") == numeric(
        [[-1.0, 1.0], [-2.0, 2.0], [-3.0, 3.0]]
    )


def test_a_fact_found_nowhere_is_the_empty_the_form_states(facility: Path) -> None:
    assert _ao(_run(facility), "PICK.Monitor.PhysicsUnits") == Char((0, 0), ())


def test_a_logic_value_is_an_empty_placeholder_owned_by_logic(facility: Path) -> None:
    result = _run(facility)
    assert _ad(result, "Directory.DataRoot") == Numeric("double", (0, 0), ())
    owners = {o.value_path: o for o in result.owners}
    assert owners[".AD.Directory.DataRoot"].owner == "logic"
    assert owners[".AD.Directory.DataRoot"].status == "logic"


def test_fields_follow_the_form_then_the_table(facility: Path) -> None:
    result = _run(facility)
    pick = _ao(result, "PICK")
    assert isinstance(pick, Struct)
    # AT is in the form, but nothing of it is in the table: no value, no field.
    assert pick.fields == ("FamilyName", "DeviceList", "Position", "Status", "Monitor", "Setpoint")
    monitor = _ao(result, "PICK.Monitor")
    assert isinstance(monitor, Struct)
    assert monitor.fields[:2] == ("Mode", "ChannelNames")
    ad = result.parts["AD"]
    assert isinstance(ad, Struct)
    assert ad.fields == ("Name", "Energy", "Files", "Flags", "Zero", "Directory")


def test_fields_without_a_form_keep_the_table_order(facility: Path) -> None:
    kept = [r for r in FORM_ROWS if r[1] != "fields"]
    (facility / "only" / "form.csv").write_text(
        _csv(["path", "fact", "value", "source"], kept), "utf-8"
    )
    pick = _ao(_run(facility), "PICK")
    assert isinstance(pick, Struct)
    assert pick.fields == ("FamilyName", "DeviceList", "Position", "Status", "Monitor", "Setpoint")


# ── Missing facts ─────────────────────────────────────────────────────────────


def test_a_missing_fact_stops_and_names_the_value_and_the_fact(facility: Path) -> None:
    rows = list(TABLE) + [
        [".AO.PICK.Monitor.Gain", "calibration", "generic", "held.csv#locator=AO.PICK.Gain/value"]
    ]
    _write_table(facility, rows)
    with pytest.raises(gen.MissingFact) as caught:
        _run(facility)
    missing = caught.value.missing
    assert [(m.value_path, m.fact_path) for m in missing] == [
        (".AO.PICK.Monitor.Gain", "held.csv#locator=AO.PICK.Gain/value")
    ]
    assert ".AO.PICK.Monitor.Gain" in caught.value.format_message()
    assert "held.csv#locator=AO.PICK.Gain/value" in caught.value.format_message()


def test_not_strict_lists_the_missing_and_leaves_them_out(facility: Path) -> None:
    rows = list(TABLE) + [
        [".AO.PICK.Monitor.Gain", "calibration", "generic", "held.csv#locator=AO.PICK.Gain/value"]
    ]
    _write_table(facility, rows)
    result = _run(facility, strict=False)
    assert [m.value_path for m in result.missing] == [".AO.PICK.Monitor.Gain"]
    assert "Gain" not in _ao(result, "PICK.Monitor").fields  # type: ignore[union-attr]
    status = {o.value_path: o.status for o in result.owners}
    assert status[".AO.PICK.Monitor.Gain"] == "missing"


def test_a_fact_that_selects_by_its_own_value_is_missing(facility: Path) -> None:
    rows = [r for r in TABLE if r[0] != ".AO.PICK.Monitor.ChannelNames"] + [
        [
            ".AO.PICK.Monitor.ChannelNames",
            "channel name",
            "generic",
            "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}/id",
        ]
    ]
    _write_table(facility, rows)
    result = _run(facility, strict=False)
    missing = {m.value_path: m.reason for m in result.missing}
    assert "its own value" in missing[".AO.PICK.Monitor.ChannelNames"]
    # What it selects by is missing too, and says so.
    assert "ChannelNames" in missing[".AO.PICK.Monitor.Tolerance"]


def test_a_fact_of_several_values_per_selection_is_missing(facility: Path) -> None:
    rows = list(TABLE) + [
        [".AO.PICK.Monitor.Every", "unit", "generic", "layer/channels.yaml#id=c:P*/unit"]
    ]
    _write_table(facility, rows)
    result = _run(facility, strict=False)
    assert [m.value_path for m in result.missing] == [".AO.PICK.Monitor.Every"]


def test_a_record_fact_that_is_no_value_is_missing(facility: Path) -> None:
    rows = list(TABLE) + [
        [
            ".AO.PICK.Monitor.Whole",
            "unit",
            "generic",
            "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}",
        ]
    ]
    _write_table(facility, rows)
    result = _run(facility, strict=False)
    assert [m.value_path for m in result.missing] == [".AO.PICK.Monitor.Whole"]


# ── Ownership ─────────────────────────────────────────────────────────────────


def test_each_value_takes_its_owner_from_the_table(facility: Path) -> None:
    result = _run(facility)
    owners = {o.value_path: (o.owner, o.fact_path) for o in result.owners}
    for row in TABLE:
        if row[0].startswith((".AO", ".AD")):
            assert owners[row[0]] == (row[2], row[3] if len(row) > 3 else "")
    # A row of another part is not this generator's.
    assert ".THERING{1}.FamName" not in owners


def test_an_owner_of_another_kind_stops_the_generator(facility: Path) -> None:
    rows = [list(r) for r in TABLE]
    rows[0][2] = "someone"
    _write_table(facility, rows)
    with pytest.raises(gen.GenerateError, match="someone"):
        _run(facility)


def test_a_value_path_twice_in_the_table_stops_the_generator(facility: Path) -> None:
    _write_table(facility, list(TABLE) + [TABLE[0]])
    with pytest.raises(gen.GenerateError, match=r"\.AO\.PICK\.FamilyName"):
        _run(facility)


def test_the_owners_file_lists_each_value_with_its_owner(facility: Path) -> None:
    files = _run(facility).files()
    lines = [line for line in files["owners.csv"].decode().splitlines() if not line.startswith("#")]
    rows = list(csv.DictReader(lines))
    assert [r["value_path"] for r in rows] == [
        r[0] for r in TABLE if r[0].startswith((".AO", ".AD"))
    ]
    assert {r["status"] for r in rows} == {"generated", "logic"}


# ── The status of an item: the stand-in mark ──────────────────────────────────

STATUS_COLUMNS = [*TABLE_COLUMNS, "item_status", "stand_in"]


def _padded(row: list[str]) -> list[str]:
    return list(row) + [""] * (len(TABLE_COLUMNS) - len(row))


def _write_status_table(root: Path, status: dict[str, tuple[str, str]]) -> Path:
    """The table with the two status columns, ``status`` giving a value path's
    ``item_status`` and ``stand_in``."""
    rows = [_padded(r) + list(status.get(r[0], ("", ""))) for r in TABLE]
    path = root / "own" / "PART-A.csv"
    path.write_text(_csv(STATUS_COLUMNS, rows, "the owner of each value"), encoding="utf-8")
    return path


def _owner_rows(files: dict[str, bytes], name: str = "owners.csv") -> dict[str, dict[str, str]]:
    lines = [line for line in files[name].decode().splitlines() if not line.startswith("#")]
    return {r["value_path"]: r for r in csv.DictReader(lines)}


def test_a_reason_without_an_item_status_changes_no_byte(facility: Path) -> None:
    """The table's reason is the table's: a row with a reason and no item status
    writes the same bytes as before the status columns existed."""
    before = _run(facility).files()
    reason = TABLE_COLUMNS.index("reason")
    rows = [_padded(r) for r in TABLE]
    for row in rows:
        row[reason] = row[reason] or "a reason"
    _write_table(facility, rows)
    assert _run(facility).files() == before
    _write_status_table(facility, {})
    assert _run(facility).files() == before


def test_a_design_row_has_no_mark(facility: Path) -> None:
    """Only a stand-in is marked: a measured, design or not-measured item writes the
    same bytes as one with no status."""
    before = _run(facility).files()
    status = {
        ".AO.PICK.FamilyName": ("design", ""),
        ".AO.PICK.DeviceList": ("measured", ""),
        ".AO.PICK.Position": ("not-measured", ""),
    }
    _write_status_table(facility, status)
    after = _run(facility).files()
    assert after == before
    assert b"STAND-IN" not in b"".join(after.values())


def test_a_stand_in_row_has_the_mark_in_its_owner_row(facility: Path) -> None:
    """A stand-in item's owner row carries ``STAND-IN: <text>`` as its reason; its
    value and every other file are unchanged (a record holds no comment)."""
    before = _run(facility).files()
    text = "the name of the first family; the owner's list gives the real one"
    _write_status_table(
        facility,
        {".AO.PICK.FamilyName": ("stand-in", text), ".AD.Directory.DataRoot": ("stand-in", "x")},
    )
    after = _run(facility).files()
    assert {n for n in after if after[n] != before[n]} == {"owners.csv"}
    owners = _owner_rows(after)
    assert owners[".AO.PICK.FamilyName"]["reason"] == f"STAND-IN: {text}"
    assert owners[".AO.PICK.FamilyName"]["status"] == "generated"
    assert owners[".AD.Directory.DataRoot"]["reason"] == "STAND-IN: x"
    assert owners[".AD.Directory.DataRoot"]["status"] == "logic"
    marked = [p for p, r in owners.items() if "STAND-IN" in r["reason"]]
    assert marked == [".AO.PICK.FamilyName", ".AD.Directory.DataRoot"]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (("probably", ""), "item status 'probably' is none of"),
        (("stand-in", ""), "a stand-in states what it stands for"),
        (("design", "a text"), "only a stand-in has a stand_in text"),
        (("", "a text"), "only a stand-in has a stand_in text"),
    ],
)
def test_a_malformed_item_status_stops_the_generator(
    facility: Path, status: tuple[str, str], message: str
) -> None:
    _write_status_table(facility, {".AO.PICK.FamilyName": status})
    with pytest.raises(gen.GenerateError, match=message):
        _run(facility)


# ── The guard ─────────────────────────────────────────────────────────────────


def test_a_guarded_value_that_agrees_with_its_guard_passes(facility: Path) -> None:
    guard = _write_guard(
        facility,
        [
            [".AO.PICK.Setpoint.Range", "c:PC:X:SP", "-9", "9", "2026-01-01", "owner", "wider"],
            [".AO.PICK.Setpoint.Range", "c:PC:X:SP", "-2.0", "2.0", "2026-01-02", "owner", "back"],
        ],
    )
    _run(facility, guard=guard)


def test_a_guarded_value_that_disagrees_with_its_guard_stops(facility: Path) -> None:
    guard = _write_guard(
        facility,
        [[".AO.PICK.Setpoint.Range", "c:PC:X:SP", "-2.5", "2.0", "2026-01-01", "owner", "lower"]],
    )
    with pytest.raises(gen.GuardError) as caught:
        _run(facility, guard=guard)
    text = caught.value.format_message()
    assert ".AO.PICK.Setpoint.Range" in text and "c:PC:X:SP" in text


def test_a_guard_on_a_value_the_model_does_not_hold_stops(facility: Path) -> None:
    guard = _write_guard(
        facility,
        [[".AO.PICK.Setpoint.Range", "c:NONE", "-1", "1", "2026-01-01", "owner", "word"]],
    )
    with pytest.raises(gen.GuardError, match="c:NONE"):
        _run(facility, guard=guard)


# ── The lattice hook ──────────────────────────────────────────────────────────


def test_the_lattice_hook_adds_its_parts_and_values(facility: Path) -> None:
    _write_table(
        facility,
        list(TABLE)
        + [[".AO.PICK.AT.ATIndex", "lattice element", "generic", "layer/deck.json#elements"]],
    )
    seen: dict[str, object] = {}

    def lattice(model: gen.Model, rows: tuple[gen.Row, ...]) -> gen.Lattice:
        seen["model"] = model
        seen["paths"] = [r.value_path for r in rows]
        return gen.Lattice(
            parts={"THERING": Cell((1, 1), (char("INJ"),))},
            values={".AO.PICK.AT.ATIndex": _column(4.0, 9.0, 2.0)},
        )

    result = _run(facility, lattice=lattice)
    assert isinstance(seen["model"], gen.Model)
    assert ".THERING{1}.FamName" in seen["paths"]  # type: ignore[operator]
    assert list(result.parts) == ["AO", "AD", "THERING"]
    assert _ao(result, "PICK.AT.ATIndex") == _column(4.0, 9.0, 2.0)
    assert "THERING.json" in result.files()


def test_without_a_lattice_a_lattice_row_is_missing(facility: Path) -> None:
    _write_table(
        facility,
        list(TABLE)
        + [[".AO.PICK.AT.ATIndex", "lattice element", "generic", "layer/deck.json#elements"]],
    )
    result = _run(facility, strict=False)
    assert [m.value_path for m in result.missing] == [".AO.PICK.AT.ATIndex"]


# ── The files ─────────────────────────────────────────────────────────────────


def test_the_files_are_the_parts_a_loader_the_record_and_the_owners(facility: Path) -> None:
    result = _run(facility)
    files = result.files()
    assert sorted(files) == [
        "AD.json",
        "AO.json",
        "mml_generated_load.m",
        "owners.csv",
        "record.json",
    ]
    assert record.loads(files["AO.json"]) == result.parts["AO"]
    assert record.loads(files["AD.json"]) == result.parts["AD"]
    whole = record.loads(files["record.json"])
    assert isinstance(whole, Struct)
    assert whole.fields == ("AO", "AD")
    assert whole["AO"] == result.parts["AO"]
    loader = files["mml_generated_load.m"].decode()
    assert loader.startswith("function mml_generated_load(")
    assert "mml_record_read" in loader and "'AO.json'" in loader and "setao(" in loader
    assert "'AD.json'" in loader and "setad(" in loader
    for data in (files["AO.json"], files["AD.json"], files["record.json"]):
        assert record._is_canonical(data)


def test_the_loader_sets_a_hook_part_as_a_global(facility: Path) -> None:
    def lattice(_model: gen.Model, _rows: tuple[gen.Row, ...]) -> gen.Lattice:
        return gen.Lattice(parts={"THERING": Cell((1, 1), (char("INJ"),))})

    loader = _run(facility, lattice=lattice).files()["mml_generated_load.m"].decode()
    assert "global THERING" in loader and "'THERING.json'" in loader


def test_two_runs_give_the_same_bytes_wherever_the_facility_lies(
    facility: Path, tmp_path: Path
) -> None:
    first = _run(facility).files()
    again = _run(facility).files()
    moved = tmp_path / "elsewhere" / "facility"
    shutil.copytree(facility, moved)
    third = _run(moved).files()
    assert first == again == third
    for name, data in first.items():
        text = data.decode()
        assert str(tmp_path) not in text, name
        assert "2026-" not in text, name  # no clock in the output


def test_write_puts_the_files_into_the_folder(facility: Path, tmp_path: Path) -> None:
    result = _run(facility)
    out = tmp_path / "out"
    written = gen._write(result, out)
    assert [p.name for p in written] == sorted(result.files())
    for path in written:
        assert path.read_bytes() == result.files()[path.name]


#: The audit events of a child process being started.
_CHILD_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.spawn",
        "os.exec",
        "os.system",
    }
)


def test_the_generator_changes_nothing_in_the_model_and_runs_no_program(
    facility: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = {p: p.read_bytes() for p in facility.rglob("*") if p.is_file()}
    monkeypatch.setenv("PATH", "")

    started: list[str] = []
    watching = [True]

    def record_child(event: str, _args: tuple[object, ...]) -> None:
        if watching[0] and event in _CHILD_EVENTS:
            started.append(event)

    # The interpreter's audit events name every way a child starts, and reach
    # no other test: nothing of the standard library is replaced. A hook
    # cannot be removed; this one records nothing once the run is over.
    sys.addaudithook(record_child)
    try:
        _run(facility)
    finally:
        watching[0] = False
    assert started == [], "the generator started a program"
    after = {p: p.read_bytes() for p in facility.rglob("*") if p.is_file()}
    assert after == before


# ── The model ─────────────────────────────────────────────────────────────────


def test_a_text_of_each_device_is_a_cell_column(facility: Path) -> None:
    rows = [
        *TABLE,
        [
            ".AO.PICK.CommonNames",
            "device list",
            "generic",
            "layer/devices.yaml#id=[layer/groups.yaml#id=PICK/members]/label",
        ],
    ]
    _write_table(facility, rows)
    assert _ao(_run(facility), "PICK.CommonNames") == Cell(
        (3, 1), (char("PICK(1,1)"), char("PICK(1,2)"), char("PICK(2,1)"))
    )


def test_texts_of_each_selected_channel_are_a_char_matrix_where_the_form_pads(
    facility: Path,
) -> None:
    rows = [
        *TABLE,
        [
            ".AO.PICK.Monitor.Again",
            "channel name",
            "generic",
            "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}/id",
        ],
    ]
    _write_table(facility, rows)
    form = (facility / "only" / "form.csv").read_text("utf-8")
    (facility / "only" / "form.csv").write_text(
        form + ".AO.PICK.Monitor.Again,padding,3x7,\n", "utf-8"
    )
    assert _ao(_run(facility), "PICK.Monitor.Again") == Char(
        (3, 7), tuple(n.ljust(7) for n in NAMES)
    )
    (facility / "only" / "form.csv").write_text(form, "utf-8")
    assert _ao(_run(facility), "PICK.Monitor.Again") == Cell((3, 1), tuple(char(n) for n in NAMES))


def test_a_padding_the_model_does_not_fit_is_missing(facility: Path) -> None:
    rows = [
        *TABLE,
        [
            ".AO.PICK.Monitor.Again",
            "channel name",
            "generic",
            "layer/channels.yaml#id={.AO.PICK.Monitor.ChannelNames}/id",
        ],
    ]
    _write_table(facility, rows)
    form = (facility / "only" / "form.csv").read_text("utf-8")
    (facility / "only" / "form.csv").write_text(
        form + ".AO.PICK.Monitor.Again,padding,3x4,\n", "utf-8"
    )
    result = _run(facility, strict=False)
    assert [m.value_path for m in result.missing] == [".AO.PICK.Monitor.Again"]


def test_an_element_list_of_device_ids_is_missing(facility: Path) -> None:
    rows = [
        *TABLE,
        [
            ".AO.PICK.ElementList",
            "device list",
            "generic",
            "layer/devices.yaml#id=[layer/groups.yaml#id=PICK/members]/id",
        ],
    ]
    _write_table(facility, rows)
    result = _run(facility, strict=False)
    assert [(m.value_path, m.reason) for m in result.missing] == [
        (".AO.PICK.ElementList", "the fact names the devices, not a value of them")
    ]


def test_the_model_resolves_a_fact_path_by_its_steps(facility: Path) -> None:
    model = gen.Model(facility)
    assert model.resolve("layer/groups.yaml#id=PICK/id") == ["PICK"]
    assert model.resolve("layer/channels.yaml#id=c:P[AB]:X/unit") == ["mm", "mm"]
    assert model.resolve("layer/devices.yaml#id=[layer/groups.yaml#id=PICK/members]/s") == [
        30.5,
        1.25,
        12.0,
    ]
    assert model.resolve("layer/devices.yaml#0/id") == ["RING/PA"]
    assert model.resolve("nothing.yaml#id=x") == []
    assert model.resolve("limits.yaml#records/address=c:PB:X:SP/max_value") == [1.0]
    assert model.resolve("layer/devices.yaml#id=RING[/]PB/s") == [1.25]


def test_a_value_path_selector_needs_the_values_it_selects_by(facility: Path) -> None:
    model = gen.Model(facility)
    fact = "layer/channels.yaml#id={.AO.X.ChannelNames}/tolerance"
    assert model.resolve(fact, {".AO.X.ChannelNames": ("c:PC:X", "c:PA:X")}) == [0.2, 0.3]
    with pytest.raises(gen.GenerateError, match=r"\.AO\.X\.ChannelNames"):
        model.resolve(fact)


# ── The real table's spellings ────────────────────────────────────────────────


def test_records_of_the_row_table_are_keyed_by_device(facility: Path) -> None:
    rows = "imported/mml/rows.json#rows/model=RING/family=PICK"
    _table_with(
        facility,
        [".AO.PICK.FamilyName", "device list", "generic", f"{rows}/family"],
        [".AO.PICK.DeviceList", "device list", "generic", f"{rows}/device_list"],
    )
    result = _run(facility)
    # Three equal texts are the family's name, stated once.
    assert _ao(result, "PICK.FamilyName") == char("PICK")
    assert _ao(result, "PICK.DeviceList") == numeric([[1, 1], [1, 2], [2, 1]], "double")


def test_channels_follow_the_device_list_through_the_devices_they_serve(facility: Path) -> None:
    _table_with(facility, READ)
    _form_with(facility, ".AO.PICK.Read.ChannelNames,padding,3x5,")
    # Rows PB, PC, PA; PC has no Read channel, so its row is blank.
    assert _ao(_run(facility), "PICK.Read.ChannelNames") == Char(
        (3, 5), ("f:PB ", "     ", "f:PA ")
    )


def test_a_channel_of_several_devices_is_one_row_of_each(facility: Path) -> None:
    _table_with(facility, KICK)
    assert _ao(_run(facility), "PICK.Kick.ChannelNames") == char("f:K")
    _form_with(facility, ".AO.PICK.Kick.ChannelNames,shape,per-device,")
    assert _ao(_run(facility), "PICK.Kick.ChannelNames") == Char((3, 3), ("f:K",) * 3)


def test_a_device_two_channels_serve_is_missing(facility: Path) -> None:
    channels = [dict(c) for c in FACT_CHANNELS]
    channels.append({"id": "f:PA2", "attributes": {"fields": {"PICK": {"Read": ["RING/PA"]}}}})
    _yaml(facility / "facts" / "channels.yaml", channels)
    _table_with(facility, READ)
    _form_with(facility, ".AO.PICK.Read.ChannelNames,padding,3x5,")
    result = _run(facility, strict=False)
    reasons = {m.value_path: m.reason for m in result.missing}
    assert "RING/PA is served by 2 records" in reasons[".AO.PICK.Read.ChannelNames"]


def test_a_numeric_alike_for_every_row_is_missing_without_a_shape(facility: Path) -> None:
    params = [
        ".AO.PICK.Read.HW2PhysicsParams",
        "conversion",
        "generic",
        _by("Read", "attributes/conversion"),
    ]
    _table_with(facility, READ, params)
    _form_with(facility, ".AO.PICK.Read.ChannelNames,padding,3x5,")
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert "(shape)" in reasons[".AO.PICK.Read.HW2PhysicsParams"]
    _form_with(facility, ".AO.PICK.Read.HW2PhysicsParams,shape,once,")
    assert _ao(_run(facility), "PICK.Read.HW2PhysicsParams") == numeric(0.001)


def test_a_conversion_gives_its_factor_and_the_inverse(facility: Path) -> None:
    _table_with(
        facility,
        READ,
        [
            ".AO.PICK.Read.HW2PhysicsParams",
            "conversion",
            "generic",
            _by("Read", "attributes/conversion"),
        ],
        [
            ".AO.PICK.Read.Physics2HWParams",
            "conversion",
            "generic",
            _by("Read", "attributes/conversion"),
        ],
    )
    _form_with(
        facility,
        ".AO.PICK.Read.ChannelNames,padding,3x5,",
        ".AO.PICK.Read.HW2PhysicsParams,shape,once,",
        ".AO.PICK.Read.Physics2HWParams,shape,once,",
    )
    result = _run(facility)
    assert _ao(result, "PICK.Read.HW2PhysicsParams") == numeric(0.001)
    assert _ao(result, "PICK.Read.Physics2HWParams") == numeric(1000.0)


def test_a_conversion_function_is_a_function_handle(facility: Path) -> None:
    _table_with(
        facility,
        KICK,
        [
            ".AO.PICK.Kick.HW2PhysicsFcn",
            "conversion",
            "generic",
            _by("Kick", "attributes/conversion/function"),
        ],
        [
            ".AO.PICK.Kick.Physics2HWFcn",
            "conversion",
            "generic",
            _by("Kick", "attributes/conversion/inverse_function"),
        ],
    )
    result = _run(facility)
    assert _ao(result, "PICK.Kick.HW2PhysicsFcn") == Handle("@amp2k")
    assert _ao(result, "PICK.Kick.Physics2HWFcn") == Handle("@k2amp")


def test_a_linear_calibration_gives_its_gains(facility: Path) -> None:
    wiring = (
        "facts/models.yaml#name=RING/wiring/inputs.address={.AO.PICK.Kick.ChannelNames}/calibration"
    )
    _table_with(
        facility,
        KICK,
        [".AO.PICK.Kick.HW2PhysicsParams", "conversion", "generic", wiring],
        [".AO.PICK.Kick.Physics2HWParams", "conversion", "generic", wiring],
    )
    _form_with(
        facility,
        ".AO.PICK.Kick.ChannelNames,shape,per-device,",
        ".AO.PICK.Kick.HW2PhysicsParams,shape,once,",
        ".AO.PICK.Kick.Physics2HWParams,shape,once,",
    )
    result = _run(facility)
    # The offset of a linear curve is the Middle Layer's Offset, not a parameter.
    assert _ao(result, "PICK.Kick.HW2PhysicsParams") == numeric(2.0)
    assert _ao(result, "PICK.Kick.Physics2HWParams") == numeric(0.5)
    models = [dict(MODELS[0])]
    models[0]["wiring"] = [
        dict(MODELS[0]["wiring"][0], calibration=dict(LINEAR, energy_scaling="brho"))
    ]
    _yaml(facility / "facts" / "models.yaml", models)
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert "scales with the energy" in reasons[".AO.PICK.Kick.HW2PhysicsParams"]


def test_one_row_without_a_once_stated_fact_is_missing(facility: Path) -> None:
    channels = [dict(c) for c in CHANNELS]
    del channels[0]["unit"]  # c:PA:X
    _yaml(facility / "layer" / "channels.yaml", channels)
    result = _run(facility, strict=False)
    reasons = {m.value_path: m.reason for m in result.missing}
    assert reasons[".AO.PICK.Monitor.HWUnits"] == "the fact is not found for 'c:PA:X'"
    assert "HWUnits" not in _ao(result, "PICK.Monitor").fields  # type: ignore[union-attr]


def test_a_fact_stated_as_null_is_blank_where_the_form_pads_or_empties(facility: Path) -> None:
    count = [
        ".AO.PICK.Count.ChannelNames",
        "channel name",
        "generic",
        "facts/families.json#model=RING/family=PICK/fields/Count/channel",
    ]
    _table_with(facility, count)
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert "states it as null" in reasons[".AO.PICK.Count.ChannelNames"]
    form = (facility / "only" / "form.csv").read_text("utf-8")
    _form_with(facility, ".AO.PICK.Count.ChannelNames,padding,3x4,")
    assert _ao(_run(facility), "PICK.Count.ChannelNames") == Char((3, 4), ("    ",) * 3)
    (facility / "only" / "form.csv").write_text(form, "utf-8")
    _form_with(facility, ".AO.PICK.Count.ChannelNames,empty,char 0x0,")
    assert _ao(_run(facility), "PICK.Count.ChannelNames") == Char((0, 0), ())


def test_an_empty_text_takes_the_form_s_empty_value(facility: Path) -> None:
    channels = [dict(c, unit="") if c["id"].endswith(":X") else c for c in CHANNELS]
    _yaml(facility / "layer" / "channels.yaml", channels)
    _form_with(facility, ".AO.PICK.Monitor.HWUnits,empty,char 0x0,")
    assert _ao(_run(facility), "PICK.Monitor.HWUnits") == Char((0, 0), ())


def test_a_per_device_cell_is_a_cell_column_of_equal_texts(facility: Path) -> None:
    labels = [dict(d, label="same") for d in DEVICES]
    _yaml(facility / "layer" / "devices.yaml", labels)
    common = [
        ".AO.PICK.CommonNames",
        "device list",
        "generic",
        "layer/devices.yaml#id=[layer/groups.yaml#id=PICK/members]/label",
    ]
    _table_with(facility, common)
    assert _ao(_run(facility), "PICK.CommonNames") == char("same")
    _form_with(facility, ".AO.PICK.CommonNames,shape,per-device-cell,")
    assert _ao(_run(facility), "PICK.CommonNames") == Cell((3, 1), (char("same"),) * 3)


def test_lattice_elements_are_their_places_in_the_deck(facility: Path) -> None:
    slices = "facts/models.yaml#name=RING/wiring/inputs.address={.AO.PICK.Kick.ChannelNames}/slices/element=*/element"
    _table_with(facility, KICK, [".AO.PICK.AT.ATIndex", "lattice element", "generic", slices])
    _form_with(facility, ".AO.PICK.Kick.ChannelNames,shape,per-device,")
    # One channel drives all three devices; each row keeps its own device's slices.
    assert _ao(_run(facility), "PICK.AT.ATIndex") == numeric([[2, 3], [4, 5], [6, 7]], "double")


def test_deck_elements_a_fact_keeps_are_shared_out_over_the_devices(facility: Path) -> None:
    _table_with(
        facility,
        [
            ".AO.PICK.AT.ATIndex",
            "lattice element",
            "generic",
            "decks/RING.json#elements/Class=Pick/FamName",
            "",
            ".THERING;.AO.PICK.DeviceList",
        ],
    )
    assert _ao(_run(facility), "PICK.AT.ATIndex") == numeric([[2, 3], [4, 5], [6, 7]], "double")


def test_the_ring_energy_is_shown_in_the_unit_the_form_states(facility: Path) -> None:
    deck = facility / "decks" / "RING.json"
    deck.write_text(json.dumps({"properties": {"energy": 1890861968.7334201}}), "utf-8")
    _form_with(facility, ".AD.Energy,unit,GeV from eV,")
    assert _ad(_run(facility), "Energy") == numeric(1.89086196873342)


@pytest.mark.parametrize(
    "line",
    [
        ".AD.Energy,unit,GeV from m,",
        ".AD.Energy,unit,GeV,",
        ".AO.PICK.Monitor.ChannelNames,padding,three,",
        ".AO.PICK.Monitor.HWUnits,shape,sometimes,",
    ],
)
def test_a_malformed_form_fact_stops_and_names_it(facility: Path, line: str) -> None:
    _form_with(facility, line)
    with pytest.raises(gen.GenerateError, match=line.split(",")[0].replace(".", r"\.")):
        _run(facility)


def test_a_guard_row_without_numbers_stops_and_names_it(facility: Path) -> None:
    guard = _write_guard(
        facility,
        [[".AO.PICK.Setpoint.Range", "c:PC:X:SP", "", "2.0", "2026-01-01", "owner", "word"]],
    )
    with pytest.raises(gen.GenerateError, match=r"guard \.AO\.PICK\.Setpoint\.Range c:PC:X:SP"):
        _run(facility, guard=guard)


def test_a_hook_value_that_is_no_row_of_the_table_stops(facility: Path) -> None:
    def lattice(_model: gen.Model, _rows: tuple[gen.Row, ...]) -> gen.Lattice:
        return gen.Lattice(values={".AO.PICK.AT.ATIndx": _column(1.0, 2.0, 3.0)})

    with pytest.raises(gen.GenerateError, match=r"\.AO\.PICK\.AT\.ATIndx"):
        _run(facility, lattice=lattice)


def test_a_device_record_twice_is_missing(facility: Path) -> None:
    _yaml(facility / "layer" / "devices.yaml", [*DEVICES, DEVICES[0]])
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert reasons[".AO.PICK.DeviceList"] == "device RING/PA has 2 records"
    # The positions take the devices of the device list, so its fault is their cause.
    assert reasons[".AO.PICK.Position"] == (
        "its family's device list .AO.PICK.DeviceList is not stated (device RING/PA has 2 records)"
    )


def test_two_devices_on_one_row_are_missing(facility: Path) -> None:
    rows = [dict(r) for r in ROWS]
    rows[2]["device_list"] = [1, 1]  # PA on PB's row
    path = facility / "imported" / "mml" / "rows.json"
    path.write_text(json.dumps({"rows": rows, "schema": "osprey.facility.mml_rows/1"}), "utf-8")
    _table_with(facility, READ)
    _form_with(facility, ".AO.PICK.Read.ChannelNames,padding,3x5,")
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert "share the row [1, 1]" in reasons[".AO.PICK.Position"]
    assert "share the row [1, 1]" in reasons[".AO.PICK.Read.ChannelNames"]


#: A device list that names two of the family's three devices of the row table.
MEMBERS = [
    ".AO.PICK.DeviceList",
    "device list",
    "generic",
    "imported/mml/rows.json#rows/model=RING/family=PICK/device=[layer/groups.yaml#id=SUB/members]"
    "/device_list",
]


def _with_members(facility: Path, members: list[str]) -> None:
    _yaml(facility / "layer" / "groups.yaml", [*GROUPS, {"id": "SUB", "members": members}])


def test_device_facts_take_the_devices_of_the_family_device_list(facility: Path) -> None:
    # The row table has PB, PC and PA; the device list names PB and PA only.
    _with_members(facility, ["RING/PA", "RING/PB"])
    _table_with(facility, MEMBERS, READ)
    _form_with(facility, ".AO.PICK.Read.ChannelNames,padding,2x4,")
    result = _run(facility)
    assert _ao(result, "PICK.DeviceList") == numeric([[1, 1], [2, 1]], "double")
    # A device record of a device the list leaves out is no row.
    assert _ao(result, "PICK.Position") == _column(1.25, 30.5)
    # A channel of a device the list leaves out is no row either.
    assert _ao(result, "PICK.Read.ChannelNames") == Char((2, 4), ("f:PB", "f:PA"))


def test_a_listed_device_no_channel_serves_is_a_blank_row(facility: Path) -> None:
    _with_members(facility, ["RING/PC", "RING/PA"])
    _table_with(facility, MEMBERS, READ)
    _form_with(facility, ".AO.PICK.Read.ChannelNames,padding,2x4,")
    assert _ao(_run(facility), "PICK.Read.ChannelNames") == Char((2, 4), ("    ", "f:PA"))


def test_a_device_fact_of_a_family_whose_device_list_is_missing_is_missing(
    facility: Path,
) -> None:
    _with_members(facility, ["RING/PA", "RING/NONE"])
    broken = [*MEMBERS[:3], MEMBERS[3].replace("rows.json", "absent.json")]
    _table_with(facility, broken, READ)
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert reasons[".AO.PICK.Read.ChannelNames"].startswith(
        "its family's device list .AO.PICK.DeviceList is not stated"
    )
    assert ".AO.PICK.Position" in reasons


def _families_with(facility: Path, **facts: object) -> None:
    families = [dict(FAMILIES[0], **facts)]
    (facility / "facts" / "families.json").write_text(json.dumps(families), "utf-8")


ELEMENTS_ROW = [
    ".AO.PICK.ElementList",
    "device list",
    "generic",
    "facts/families.json#model=RING/family=PICK/element_list",
    "",
    ".AO.PICK.DeviceList",
]


def test_a_list_stated_per_device_is_a_column_of_the_device_list(facility: Path) -> None:
    _families_with(facility, element_list=[4, 5, 6])
    _table_with(facility, ELEMENTS_ROW)
    _form_with(facility, ".AO.PICK.ElementList,shape,per-device,")
    assert _ao(_run(facility), "PICK.ElementList") == numeric([[4], [5], [6]], "double")


def test_a_list_of_another_length_than_the_device_list_is_missing(facility: Path) -> None:
    _families_with(facility, element_list=[4, 5])
    _table_with(facility, ELEMENTS_ROW)
    _form_with(facility, ".AO.PICK.ElementList,shape,per-device,")
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert reasons[".AO.PICK.ElementList"] == (
        "the form states it per-device over 3 devices, the model states it 1x2"
    )


def test_a_value_of_one_number_per_device_stated_once_is_missing(facility: Path) -> None:
    _families_with(facility, position=[0, 0, 0])
    position = [
        ".AO.PICK.Position",
        "position",
        "generic",
        "facts/families.json#model=RING/family=PICK/position",
    ]
    _table_with(facility, position)
    _form_with(facility, ".AO.PICK.Position,shape,once,")
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert reasons[".AO.PICK.Position"] == (
        "the form states it once over 3 devices, the model states it 1x3"
    )
    _families_with(facility, position=0)
    assert _ao(_run(facility), "PICK.Position") == numeric(0.0)


def test_a_cell_column_of_another_length_is_missing(facility: Path) -> None:
    _families_with(facility, names=["a", "b"])
    names = [
        ".AO.PICK.BaseName",
        "device attribute",
        "generic",
        "facts/families.json#model=RING/family=PICK/names",
    ]
    _table_with(facility, names)
    _form_with(facility, ".AO.PICK.BaseName,shape,per-device-cell,")
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert reasons[".AO.PICK.BaseName"] == (
        "the form states it per-device-cell over 3 devices, the model states it 2x1"
    )


def test_deck_places_derived_from_a_device_list_the_table_does_not_own(facility: Path) -> None:
    _table_with(
        facility,
        [
            ".AO.PICK.AT.ATIndex",
            "lattice element",
            "generic",
            "decks/RING.json#elements/Class=Pick/FamName",
            "",
            ".THERING;.AO.OTHER.DeviceList",
        ],
    )
    reasons = {m.value_path: m.reason for m in _run(facility, strict=False).missing}
    assert reasons[".AO.PICK.AT.ATIndex"] == (
        "it is derived from .AO.OTHER.DeviceList, which the table does not own"
    )


# ── Parts B and C, the control-room block and the export ──────────────────────


def _variable(value: record.Value) -> Struct:
    """A variable of a data-file record, as the recorder writes it."""
    return record.scalar_struct(
        [
            ("class", char("double" if isinstance(value, Numeric) else "char")),
            ("size", numeric([float(n) for n in value.size])),
            ("global", Numeric("logical", (1, 1), (0,))),
            ("sparse", Numeric("logical", (1, 1), (0,))),
            ("complex", Numeric("logical", (1, 1), (0,))),
            ("value", value),
        ]
    )


#: The held data file: a gain, a struct whose unit the model states, a cell.
HELD = record.scalar_struct(
    [
        ("format", char("-v7")),
        (
            "variables",
            record.scalar_struct(
                [
                    ("Gain", _variable(numeric(0.5))),
                    (
                        "Config",
                        _variable(
                            record.scalar_struct(
                                [
                                    ("FamilyName", char("PICK")),
                                    ("UnitsString", char("mm")),
                                    ("Data", numeric([1.0, 2.0, 3.0])),
                                ]
                            )
                        ),
                    ),
                    ("Notes", _variable(Cell((1, 2), (char("a"), char("b"))))),
                ]
            ),
        ),
    ]
)

B_TABLE = [
    ("data/pick.mat#", "data file", "generic", "held/pick.json.gz#"),
    ("data/pick.mat#Gain", "held data", "generic", "held/pick.json.gz#.variables.Gain.value"),
    ("data/pick.mat#Config", "held data", "generic", "held/pick.json.gz#.variables.Config.value"),
    ("data/pick.mat#Config.UnitsString", "unit", "generic", "chans.yaml#id=c:PB:X/unit"),
    ("data/pick.mat#Notes", "held data", "generic", "held/pick.json.gz#.variables.Notes.value"),
    ("data/ramp.txt#", "data file", "generic", "held/pick.json.gz#"),
]

C_TABLE = [
    ("first.s1", "unit", "generic", "chans.yaml#id=c:PB:X/unit"),
    ("first.s2c4", "function setting", "ml-only", "vals.csv#path=first.s2c4/value"),
    ("first.s3", "limit", "generic", "guard.csv#site=s3/value"),
    ("second.s9", "lattice element", "generic", "deck.json#elements/FamName=QF/Length"),
    ("second.s10", "decision", "logic", ""),
]


def _ownership(path: Path, rows: list[tuple[str, str, str, str]]) -> Path:
    head = "value_path,class,owner,fact_path,held,derived_from,reason,source\n"
    body = "".join(f"{v},{c},{o},{f},,,,\n" for v, c, o, f in rows)
    path.write_text("# a comment line\n" + head + body)
    return path


@pytest.fixture
def records_facility(tmp_path: Path) -> Path:
    """A made-up facility of held data files, channels, typed values and a deck."""
    root = tmp_path / "facility"
    (root / "held").mkdir(parents=True)
    (root / "held" / "pick.json.gz").write_bytes(gzip_bytes(record.dumps(HELD)))
    (root / "chans.yaml").write_text(yaml.safe_dump([{"id": "c:PB:X", "unit": "mm"}]))
    (root / "vals.csv").write_text(
        "path,kind,matlab_class,size,value\nfirst.s2c4,setting,double,1x2,"
        "3ff0000000000000;4000000000000000\n"
    )
    (root / "guard.csv").write_text("type,value,site\nx,0.1,s3\ny,0.1,s3\n")
    deck = {"elements": [{"FamName": "QF", "Length": 0.25}, {"FamName": "QF", "Length": 0.25}]}
    (root / "deck.json").write_text(json.dumps(deck))
    (root / "room.csv").write_text(
        "path,kind,matlab_class,size,value,source\n"
        ".AO.PICK.Monitor.Mode,mode string,char,1x6,Online,s:1\n"
        ".AD.Directory.Data,directory,char,1x5,/data,s:2\n"
    )
    return root


def gzip_bytes(data: bytes) -> bytes:
    import gzip

    return gzip.compress(data, mtime=0)


def test_part_b_takes_each_value_from_its_fact(records_facility: Path, tmp_path: Path) -> None:
    """A part B record is the held record with each fact-owned value in place: the
    count of fact-substituted paths is the generic plus ml-only rows of the table."""
    table = _ownership(tmp_path / "b.csv", B_TABLE)
    result = gen.generate_records(records_facility, table, "B")
    assert sorted(result.records) == ["data/pick.mat", "data/ramp.txt"]
    assert record.compare(HELD, result.records["data/pick.mat"]) == []
    statuses = {o.value_path: o.status for o in result.owners}
    held = [r[0] for r in B_TABLE if r[3].startswith("held/")]
    assert [p for p, s in statuses.items() if s == "held"] == held
    substituted = [p for p, s in statuses.items() if s == "generated"]
    assert substituted == ["data/pick.mat#Config.UnitsString"]
    files = result.files()
    assert set(files) == {
        "files/data/pick.mat.json",
        "files/data/ramp.txt.json",
        "files/SHA256SUMS",
        "owners-B.csv",
    }
    sums = files["files/SHA256SUMS"].decode().splitlines()
    assert [line.split("  ")[1] for line in sums] == ["data/pick.mat.json", "data/ramp.txt.json"]
    import hashlib

    assert sums[0].split("  ")[0] == hashlib.sha256(files["files/data/pick.mat.json"]).hexdigest()


def test_changing_one_fact_changes_exactly_the_paths_it_owns(
    records_facility: Path, tmp_path: Path
) -> None:
    """A changed fact changes the values of the rows that name it and nothing else;
    the difference names the path and both values."""
    table = _ownership(tmp_path / "b.csv", B_TABLE)
    before = gen.generate_records(records_facility, table, "B").records["data/pick.mat"]
    (records_facility / "chans.yaml").write_text(yaml.safe_dump([{"id": "c:PB:X", "unit": "um"}]))
    after = gen.generate_records(records_facility, table, "B").records["data/pick.mat"]
    differences = record.compare(before, after)
    assert differences
    assert all(d.path.startswith(".variables.Config.value.UnitsString") for d in differences)


def test_a_part_b_fact_the_model_does_not_state_is_missing(
    records_facility: Path, tmp_path: Path
) -> None:
    rows = [
        *B_TABLE[:3],
        ("data/pick.mat#Config.UnitsString", "unit", "generic", "chans.yaml#id=c:XX/unit"),
    ]
    table = _ownership(tmp_path / "b.csv", rows)
    with pytest.raises(gen.MissingFact) as caught:
        gen.generate_records(records_facility, table, "B")
    assert "data/pick.mat#Config.UnitsString" in str(caught.value)
    assert "chans.yaml#id=c:XX/unit" in str(caught.value)
    lenient = gen.generate_records(records_facility, table, "B", strict=False)
    assert [m.value_path for m in lenient.missing] == ["data/pick.mat#Config.UnitsString"]


def test_a_part_b_record_needs_its_file_row_and_no_logic(
    records_facility: Path, tmp_path: Path
) -> None:
    table = _ownership(tmp_path / "b.csv", B_TABLE[1:2])
    with pytest.raises(gen.GenerateError, match="states the record"):
        gen.generate_records(records_facility, table, "B")
    table = _ownership(tmp_path / "b.csv", [*B_TABLE, ("data/pick.mat#Gain2", "x", "logic", "")])
    with pytest.raises(gen.GenerateError, match="no logic owner"):
        gen.generate_records(records_facility, table, "B")
    table = _ownership(
        tmp_path / "b.csv",
        [*B_TABLE, ("data/pick.mat#Nope", "x", "generic", "chans.yaml#id=c:PB:X/unit")],
    )
    with pytest.raises(gen.GenerateError, match="no field Nope"):
        gen.generate_records(records_facility, table, "B", strict=False)


def test_a_fact_found_once_per_selected_device_is_a_matrix(records_facility: Path) -> None:
    """A fact path that selects devices (``=[...]``) and finds a row of numbers per
    device names one matrix, a device per row in the model's order."""
    (records_facility / "devs.yaml").write_text(
        yaml.safe_dump(
            {
                "rows": [
                    {"device": "a", "device_list": [1, 2]},
                    {"device": "b", "device_list": [1, 3]},
                    {"device": "c", "device_list": [2, 1]},
                ],
                "family": [{"name": "F", "devices": ["a", "c"]}],
            }
        )
    )
    model = gen.Model(records_facility)
    value = gen._fact_value(
        model, "devs.yaml#rows/device=[devs.yaml#family/name=F/devices]/device_list"
    )
    assert value == record.numeric([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(gen._Unstated, match="values that differ"):
        gen._fact_value(model, "devs.yaml#rows/device=*/device_list")


def test_a_json_fact_with_a_record_key_is_no_typed_record(records_facility: Path) -> None:
    """Only a document whose top-level ``record`` is the record format is decoded as
    a typed record; another JSON fact with a ``record`` key is a plain fact."""
    (records_facility / "facts.json").write_text(json.dumps({"record": "x", "value": 2.5}))
    model = gen.Model(records_facility)
    assert gen._record_file(model, "facts.json") is None
    assert gen._fact_value(model, "facts.json#value") == record.numeric(2.5)


def test_part_c_is_one_struct_of_sites_per_stem(records_facility: Path, tmp_path: Path) -> None:
    """Each stem's stage file is a 1x1 struct of its sites in table order: a typed
    row, a CSV number, a fact several elements state alike; a logic site is left
    out and listed."""
    table = _ownership(tmp_path / "c.csv", C_TABLE)
    result = gen.generate_records(records_facility, table, "C")
    first, second = result.records["first"], result.records["second"]
    assert first.fields == ("s1", "s2c4", "s3")
    assert first["s1"] == char("mm")
    assert first["s2c4"] == numeric([1.0, 2.0])
    assert first["s3"] == numeric(0.1)
    assert second.fields == ("s9",)
    assert second["s9"] == numeric(0.25)
    assert {o.value_path: o.status for o in result.owners}["second.s10"] == "logic"
    assert set(result.files()) == {"tables/first.json", "tables/second.json", "owners-C.csv"}


def test_a_part_c_fact_of_differing_values_is_missing(
    records_facility: Path, tmp_path: Path
) -> None:
    (records_facility / "guard.csv").write_text("type,value,site\nx,0.1,s3\ny,0.2,s3\n")
    table = _ownership(tmp_path / "c.csv", C_TABLE)
    with pytest.raises(gen.MissingFact, match="first.s3"):
        gen.generate_records(records_facility, table, "C")


D_TABLE = [
    ("set.s4c9", "channel name", "generic", "chans.yaml#id=c:PB:X/id"),
    ("set.s4c2", "set-up value", "ml-only", "vals.csv#path=first.s2c4/value"),
    ("set.s2c5", "limit", "generic", "guard.csv#site=s3/value"),
    ("trip.s8c1", "set-up value", "generic", "deck.json#elements/FamName=QF/Length"),
    ("trip.s9c1", "decision", "logic", ""),
]


def test_part_d_is_one_struct_of_sites_per_stem_in_table_order(
    records_facility: Path, tmp_path: Path
) -> None:
    """Each stem's write file is a 1x1 struct of its sites in the order of the
    table's rows (not sorted: s4c9, s4c2, s2c5), each value formed as a stage
    file's is; a logic site is left out and listed."""
    table = _ownership(tmp_path / "d.csv", D_TABLE)
    result = gen.generate_records(records_facility, table, "D")
    assert list(result.records) == ["set", "trip"]
    first, second = result.records["set"], result.records["trip"]
    assert first.fields == ("s4c9", "s4c2", "s2c5")
    assert first["s4c9"] == char("c:PB:X")
    assert first["s4c2"] == numeric([1.0, 2.0])
    assert first["s2c5"] == numeric(0.1)
    assert second.fields == ("s8c1",)
    assert second["s8c1"] == numeric(0.25)
    assert result.missing == ()
    statuses = [(o.value_path, o.status) for o in result.owners]
    assert statuses == [(r[0], "logic" if r[2] == "logic" else "generated") for r in D_TABLE]
    files = result.files()
    assert set(files) == {"writes/set.json", "writes/trip.json", "owners-D.csv"}
    assert record.loads(files["writes/set.json"]) == first
    assert files["owners-D.csv"].decode().splitlines()[0].startswith("# Written by the part D")


def test_parts_c_and_d_form_one_table_alike(records_facility: Path, tmp_path: Path) -> None:
    """A table read as part D gives the records it gives as part C; the folder and
    the owners file are what differ."""
    table = _ownership(tmp_path / "t.csv", C_TABLE)
    as_c = gen.generate_records(records_facility, table, "C")
    as_d = gen.generate_records(records_facility, table, "D")
    assert as_c.records == as_d.records
    assert set(as_d.files()) == {"writes/first.json", "writes/second.json", "owners-D.csv"}


def test_a_part_d_fact_the_model_does_not_state_is_missing(
    records_facility: Path, tmp_path: Path
) -> None:
    """An absent fact is named with its value path and fact path and stops the
    part; not strict, its site is left out of the record and nothing stands in."""
    rows = [*D_TABLE, ("set.s6c3", "set-up value", "generic", "chans.yaml#id=c:XX/unit")]
    table = _ownership(tmp_path / "d.csv", rows)
    with pytest.raises(gen.MissingFact) as caught:
        gen.generate_records(records_facility, table, "D")
    assert "set.s6c3" in str(caught.value) and "chans.yaml#id=c:XX/unit" in str(caught.value)
    lenient = gen.generate_records(records_facility, table, "D", strict=False)
    assert [m.value_path for m in lenient.missing] == ["set.s6c3"]
    assert lenient.records["set"].fields == ("s4c9", "s4c2", "s2c5")
    assert {o.value_path: o.status for o in lenient.owners}["set.s6c3"] == "missing"


def test_a_part_d_fact_of_differing_values_is_missing(
    records_facility: Path, tmp_path: Path
) -> None:
    """One site has one value: a fact that several rows state differently, with no
    selector of devices, is missing."""
    (records_facility / "guard.csv").write_text("type,value,site\nx,0.1,s3\ny,0.2,s3\n")
    table = _ownership(tmp_path / "d.csv", D_TABLE)
    with pytest.raises(gen.MissingFact, match="set.s2c5"):
        gen.generate_records(records_facility, table, "D")


def test_a_part_d_value_path_is_a_stem_and_a_site(records_facility: Path, tmp_path: Path) -> None:
    table = _ownership(tmp_path / "d.csv", [("set", "x", "generic", "chans.yaml#id=c:PB:X/id")])
    with pytest.raises(gen.GenerateError, match="a part D value path is <stem>.<site>"):
        gen.generate_records(records_facility, table, "D")
    with pytest.raises(gen.GenerateError, match="not generated as records"):
        gen.generate_records(records_facility, table, "A")


def test_the_control_room_block_is_stated_data(records_facility: Path) -> None:
    """The control-room values form a struct of the parts at their value paths, and
    each has one owner row of status stated."""
    block = gen._control_room(records_facility, "room.csv")
    assert block.value["AO"]["PICK"]["Monitor"]["Mode"] == char("Online")
    assert block.value["AD"]["Directory"]["Data"] == char("/data")
    assert [(o.value_path, o.owner, o.status) for o in block.owners] == [
        (".AO.PICK.Monitor.Mode", "ml-only", "stated"),
        (".AD.Directory.Data", "ml-only", "stated"),
    ]
    assert block.owners[0].fact_path == "room.csv#path=.AO.PICK.Monitor.Mode/value"
    assert set(block.files()) == {"control-room.json", "owners-control-room.csv"}
    assert gen._control_room(records_facility, None).value.fields == ()


def test_the_control_room_owners_state_the_path_they_are_given(records_facility: Path) -> None:
    """The block is read from the file it is given, and its owner rows state the
    path the caller names: the same values, another fact path's file."""
    read = gen._control_room(records_facility, "room.csv")
    stated = gen._control_room(records_facility, "room.csv", stated="logical/room.csv")
    assert stated.value == read.value
    assert stated.owners[0].fact_path == "logical/room.csv#path=.AO.PICK.Monitor.Mode/value"
    assert [o.fact_path.partition("#")[2] for o in stated.owners] == [
        o.fact_path.partition("#")[2] for o in read.owners
    ]


def test_a_stand_in_of_a_record_part_is_marked_in_its_owner_row(
    records_facility: Path, tmp_path: Path
) -> None:
    """Parts B, C and D carry the mark in their owner rows; the records do not
    change, and a design row and a row with a reason only are not marked."""
    before = gen.generate_records(records_facility, _ownership(tmp_path / "c.csv", C_TABLE), "C")
    head = "value_path,class,owner,fact_path,held,derived_from,reason,source,item_status,stand_in\n"
    status = {"first.s1": "stand-in,the unit of one channel", "first.s2c4": "design,"}
    body = "".join(f"{v},{c},{o},{f},,,a reason,,{status.get(v, ',')}\n" for v, c, o, f in C_TABLE)
    marked = tmp_path / "c-status.csv"
    marked.write_text(head + body)
    after = gen.generate_records(records_facility, marked, "C").files()
    assert {n for n, data in after.items() if before.files()[n] != data} == {"owners-C.csv"}
    owners = _owner_rows(after, "owners-C.csv")
    assert owners["first.s1"]["reason"] == "STAND-IN: the unit of one channel"
    assert [p for p, r in owners.items() if r["reason"]] == ["first.s1"]


_STATUS_HEAD = (
    "value_path,class,owner,fact_path,held,derived_from,reason,source,item_status,stand_in\n"
)


def _status_table(path: Path, rows: list[tuple[str, str, str, str, str]]) -> Path:
    """An ownership table whose rows state an item status (last element)."""
    body = "".join(f"{v},{c},{o},{f},,,,,{s},\n" for v, c, o, f, s in rows)
    path.write_text(_STATUS_HEAD + body)
    return path


B_NO_VALUE = [
    *[(*row, "design") for row in B_TABLE],
    ("data/gone.mat#", "data file", "generic", "", "not-measured"),
    ("data/gone.mat#Rmat", "held data", "generic", "", "not-measured"),
    ("data/pick.mat#Extra", "held data", "generic", "", "not-measured"),
]


def test_a_not_measured_row_without_a_fact_generates_nothing(
    records_facility: Path, tmp_path: Path
) -> None:
    """A row the model holds no value for is no error: its owner row says ``no
    value`` and why, a file whose frame row is such a row is not written, and the
    other records are the bytes they are without those rows."""
    plain = gen.generate_records(records_facility, _ownership(tmp_path / "b.csv", B_TABLE), "B")
    table = _status_table(tmp_path / "b-status.csv", B_NO_VALUE)
    result = gen.generate_records(records_facility, table, "B")
    assert result.missing == ()
    assert set(result.records) == set(plain.records) == {"data/pick.mat", "data/ramp.txt"}
    assert result.records == plain.records
    files = result.files()
    assert files["files/SHA256SUMS"] == plain.files()["files/SHA256SUMS"]
    assert not any("gone" in name for name in files)
    owners = _owner_rows(files, "owners-B.csv")
    no_value = {p: r["reason"] for p, r in owners.items() if r["status"] == "no value"}
    assert no_value == {
        "data/gone.mat#": "not-measured",
        "data/gone.mat#Rmat": "not-measured",
        "data/pick.mat#Extra": "not-measured",
    }
    assert gen.no_value_counts(files) == {"B": {"not-measured": 3}}


def test_a_function_file_without_a_site_generates_nothing(
    records_facility: Path, tmp_path: Path
) -> None:
    """A function-file row of part C or D (a file, no site) adds no site and no
    record, even where its value path is no ``<stem>.<site>``; a stand-in of the
    kind keeps its mark."""
    plain = gen.generate_records(records_facility, _ownership(tmp_path / "c.csv", C_TABLE), "C")
    head = _STATUS_HEAD
    body = "".join(f"{v},{c},{o},{f},,,,,,\n" for v, c, o, f in C_TABLE)
    body += "dir/third.m,function file,ml-only,,,,,,stand-in,the code of a prototype\n"
    body += "dir/fourth.m,function file,ml-only,,,,,,design,\n"
    table = tmp_path / "c-files.csv"
    table.write_text(head + body)
    result = gen.generate_records(records_facility, table, "C")
    assert result.records == plain.records
    owners = _owner_rows(result.files(), "owners-C.csv")
    assert owners["dir/third.m"]["status"] == "no value"
    assert owners["dir/third.m"]["reason"] == "STAND-IN: the code of a prototype; function file"
    assert owners["dir/fourth.m"]["reason"] == "function file"
    assert gen.no_value_counts(result.files()) == {"C": {"function file": 2}}


@pytest.mark.parametrize(
    "row",
    [
        ("data/pick.mat#Lost", "held data", "generic", "nowhere.yaml#x", "not-measured"),
        ("data/pick.mat#Lost", "held data", "generic", "", "design"),
        ("data/pick.mat#Lost", "function file", "generic", "nowhere.yaml#x", "design"),
    ],
)
def test_a_row_with_a_fact_the_model_does_not_hold_stays_missing(
    records_facility: Path, tmp_path: Path, row: tuple[str, str, str, str, str]
) -> None:
    """Only a row with no fact path is a row of no value: a fact path the model
    does not hold, or a design row with none, is missing."""
    table = _status_table(tmp_path / "b-lost.csv", [*B_NO_VALUE, row])
    with pytest.raises(gen.MissingFact) as raised:
        gen.generate_records(records_facility, table, "B")
    assert [m.value_path for m in raised.value.missing] == ["data/pick.mat#Lost"]


def test_a_leaf_of_a_file_that_is_not_written_holds_no_value(
    records_facility: Path, tmp_path: Path
) -> None:
    """A row without a fact path in a file whose frame row holds no value is no value
    too, whatever its item status: it does not say ``generated`` and is not missing."""
    rows = [*B_NO_VALUE, ("data/gone.mat#Other", "held data", "generic", "", "design")]
    result = gen.generate_records(records_facility, _status_table(tmp_path / "b.csv", rows), "B")
    assert result.missing == ()
    owners = _owner_rows(result.files(), "owners-B.csv")
    assert owners["data/gone.mat#Other"]["status"] == "no value"
    assert owners["data/gone.mat#Other"]["reason"] == "file not written"
    assert gen.no_value_counts(result.files()) == {"B": {"not-measured": 3, "file not written": 1}}


def test_a_value_of_a_file_that_is_not_written_is_refused(
    records_facility: Path, tmp_path: Path
) -> None:
    """A row that names a fact in a file whose frame row holds no value would have no
    file to go to: the table is refused, not reported as generated."""
    fact = B_TABLE[1][3]
    rows = [*B_NO_VALUE, ("data/gone.mat#Other", "held data", "generic", fact, "design")]
    with pytest.raises(gen.GenerateError, match="data/gone.mat#Other"):
        gen.generate_records(records_facility, _status_table(tmp_path / "b.csv", rows), "B")


@pytest.mark.parametrize(
    ("fact", "expected"),
    [
        (["-Inf", 2], [-math.inf, 2.0]),
        ([["-Inf", 2], [0, "Inf"]], [[-math.inf, 2.0], [0.0, math.inf]]),
    ],
)
def test_an_infinite_text_among_numbers_is_the_number(fact: Any, expected: Any) -> None:
    """JSON holds no infinite number, so a fact states one as the text ``Inf`` or
    ``-Inf``; among numbers it is the number. Alone, or among texts, it is a text."""
    assert gen._decode(fact, "") == numeric(expected)
    assert gen._decode("Inf", "") == char("Inf")
    assert isinstance(gen._decode(["Inf", "-Inf"], ""), Cell)


def test_no_value_counts_is_empty_without_such_rows(records_facility: Path, tmp_path: Path) -> None:
    tables = {"B": _ownership(tmp_path / "b.csv", B_TABLE)}
    assert gen.no_value_counts(gen.export(records_facility, tables)) == {}


def test_the_loader_does_not_read_the_control_room_block() -> None:
    assert "control-room" not in gen._loader(("AO", "AD", "THERING"))


def test_the_install_files_are_the_package_files_byte_for_byte() -> None:
    from importlib.resources import files

    folder = files("osprey_facility.layers.mml").joinpath("matlab", "generated")
    shipped = {p.name: p.read_bytes() for p in folder.iterdir() if p.name.endswith(".m")}
    assert gen.install_files() == {f"install/{n}": data for n, data in shipped.items()}
    assert len(shipped) == 4
    assert gen.install_files(("A", "B", "C")) == gen.install_files()


def test_part_d_adds_install_files_and_changes_none_of_the_package() -> None:
    """With part D the install step is the one that also writes the write files; the
    step of the other parts is beside it under a second name, byte for byte the
    package file every other configuration has; the write-file step and the load
    statement are new names. The other three files are unchanged."""
    from importlib.resources import files

    folder = files("osprey_facility.layers.mml").joinpath("matlab", "generated")
    plain, with_d = gen.install_files(), gen.install_files(("A", "D"))
    step = "install/mml_generated_install.m"
    assert set(with_d) - set(plain) == {
        "install/mml_generated_install_base.m",
        "install/mml_generated_writes.m",
        "install/mmlgen_load.m",
    }
    assert {n for n in plain if with_d[n] != plain[n]} == {step}
    assert with_d["install/mml_generated_install_base.m"] == plain[step]
    assert plain[step] == folder.joinpath("mml_generated_install.m").read_bytes()
    added = folder.joinpath("writes")
    assert sorted(p.name for p in added.iterdir() if p.name.endswith(".m")) == [
        "mml_generated_install.m",
        "mml_generated_writes.m",
        "mmlgen_load.m",
    ]
    assert with_d[step] == added.joinpath("mml_generated_install.m").read_bytes()
    for name in ("mml_generated_writes.m", "mmlgen_load.m"):
        assert with_d[f"install/{name}"] == added.joinpath(name).read_bytes()


# ── The lattice-only loader ──────────────────────────────────────────────────


def _lattice_hook(_model: gen.Model, _rows: tuple[gen.Row, ...]) -> gen.Lattice:
    return gen.Lattice(parts={"THERING": Cell((1, 1), (char("INJ"),))})


def _naming(facility: Path, lattice: str) -> None:
    """The AD names ``lattice`` as its lattice function (``AD.ATModel``)."""
    ad = facility / "only" / "ad.csv"
    row = [".AD.ATModel", "data file name", "char", f"1x{len(lattice)}", lattice, "b.m:5"]
    ad.write_text(ad.read_text("utf-8") + _csv(VALUE_COLUMNS, [row]).split("\n", 1)[1], "utf-8")
    _table_with(
        facility, [".AD.ATModel", "data file name", "ml-only", "only/ad.csv#path=.AD.ATModel/value"]
    )


def test_an_ad_naming_the_lattice_loader_ships_a_loader_of_the_lattice_alone(
    facility: Path,
) -> None:
    _naming(facility, gen.LATTICE_LOADER)
    result = _run(facility, lattice=_lattice_hook)
    assert _ad(result, ".ATModel") == char(gen.LATTICE_LOADER)
    assert result.lattice_loader and result.lattice_parts == ("THERING",)
    files = result.files()
    assert set(files) == {
        "AD.json",
        "AO.json",
        "THERING.json",
        "mml_generated_lattice.m",
        "mml_generated_load.m",
        "owners.csv",
        "record.json",
    }
    loader = files["mml_generated_lattice.m"].decode()
    assert loader.startswith("function mml_generated_lattice(folder)\n")
    body = [line for line in loader.splitlines() if line and not line.startswith("%")]
    assert body == [
        "function mml_generated_lattice(folder)",
        "global THERING",
        "THERING = mml_record_read(fullfile(folder, 'THERING.json'));",
        "end",
    ]
    for word in ("setao", "setad", "AO.json", "AD.json", "setappdata"):
        assert word not in loader, word
    assert files["mml_generated_load.m"] == gen._loader(("AO", "AD", "THERING")).encode()


def test_an_ad_naming_another_lattice_ships_no_lattice_loader(facility: Path) -> None:
    before = _run(facility, lattice=_lattice_hook).files()
    _naming(facility, "lattice_deck")
    result = _run(facility, lattice=_lattice_hook)
    assert not result.lattice_loader
    assert set(result.files()) == set(before)
    assert not gen.Generated({"AO": Struct((1, 1), (), ((),))}, ()).lattice_loader


def test_the_lattice_loader_installs_the_parts_the_hook_added_and_no_other() -> None:
    """A part beside the AO and the AD that the hook did not add is not reinstalled."""
    parts = {
        "AO": Struct((1, 1), (), ((),)),
        "AD": Struct((1, 1), ("ATModel",), ((char(gen.LATTICE_LOADER),),)),
        "THERING": Cell((1, 1), (char("INJ"),)),
        "OTHER": Cell((1, 1), (char("X"),)),
    }
    result = gen.Generated(parts, (), (), ("THERING",))
    assert result.lattice_loader and result.lattice_parts == ("THERING",)
    loader = result.files()["mml_generated_lattice.m"].decode()
    assert "THERING.json" in loader and "OTHER" not in loader


def test_the_lattice_loader_without_a_lattice_part_is_refused(facility: Path) -> None:
    _naming(facility, gen.LATTICE_LOADER)
    with pytest.raises(gen.GenerateError, match="no lattice part"):
        _run(facility)


def test_the_lattice_loader_install_file_is_the_package_file_and_adds_nothing_else() -> None:
    from importlib.resources import files

    folder = files("osprey_facility.layers.mml").joinpath("matlab", "generated", "lattice")
    assert sorted(p.name for p in folder.iterdir() if p.name.endswith(".m")) == [
        f"{gen.LATTICE_LOADER}.m"
    ]
    for parts in ((), ("A", "D")):
        plain, with_lattice = (
            gen.install_files(parts),
            gen.install_files(parts, lattice_loader=True),
        )
        name = f"install/{gen.LATTICE_LOADER}.m"
        assert set(with_lattice) - set(plain) == {name}
        assert {n: with_lattice[n] for n in plain} == plain
        assert with_lattice[name] == folder.joinpath(f"{gen.LATTICE_LOADER}.m").read_bytes()
    text = folder.joinpath(f"{gen.LATTICE_LOADER}.m").read_text("utf-8")
    assert text.startswith(f"function {gen.LATTICE_LOADER}()\n")
    body = [line.strip() for line in text.splitlines() if line.strip() and line[0] != "%"]
    assert "mml_generated_lattice(folder);" in body
    for word in ("setao", "setad", "mml_generated_load", "setappdata"):
        assert word not in text, word


def test_the_lattice_function_the_ad_names_is_a_file_the_install_ships(facility: Path) -> None:
    _naming(facility, gen.LATTICE_LOADER)
    table = facility / "own" / "PART-A.csv"
    form = facility / "only" / "form.csv"
    files = gen.export(facility, {"A": table}, form=form, lattice=_lattice_hook)
    named = record.loads(files["AD.json"])
    assert isinstance(named, Struct)
    function = named["ATModel"]
    assert isinstance(function, Char)
    assert f"install/{function.text}.m" in files
    manifest = json.loads(files["config.json"])
    assert manifest["lattice_loader"] == f"install/{gen.LATTICE_LOADER}.m"
    assert {n for n in files if n.startswith("install/")} == set(
        gen.install_files(["A"], lattice_loader=True)
    )
    assert "mml_generated_lattice.m" in files


def test_an_export_whose_ad_names_another_lattice_is_what_it_was(facility: Path) -> None:
    table = facility / "own" / "PART-A.csv"
    form = facility / "only" / "form.csv"
    files = gen.export(facility, {"A": table}, form=form, lattice=_lattice_hook)
    assert "lattice_loader" not in json.loads(files["config.json"])
    assert {n for n in files if n.startswith("install/")} == set(gen.install_files(["A"]))
    assert "mml_generated_lattice.m" not in files


def _installed(files: dict[str, bytes]) -> list[str]:
    """What the install step of a configuration must write and return, by the files
    of the configuration: the copy path of each data-file record, and one file
    ``mmlgen/mmlgen_<stem>.mat`` per stage-file record and per write-file record."""
    out = []
    for name in files:
        folder, _, rest = name.partition("/")
        if not rest.endswith(".json"):
            continue
        if folder == "files":
            out.append(rest[: -len(".json")])
        elif folder in ("tables", "writes"):
            out.append(f"mmlgen/mmlgen_{rest[: -len('.json')]}.mat")
    return out


def test_the_install_step_of_part_d_returns_stage_and_write_files_together(
    records_facility: Path, tmp_path: Path
) -> None:
    """Stated here, run in MATLAB by the install self-test: one call of the install
    step writes, and returns, a file per record under files/, tables/ and writes/,
    no stem twice. The step of part D does it in two calls it joins: the step of
    the other parts, then the write-file step, which is given the first list and
    refuses a stem in it."""
    tables = {
        "B": _ownership(tmp_path / "b.csv", B_TABLE),
        "C": _ownership(tmp_path / "c.csv", C_TABLE),
        "D": _ownership(tmp_path / "d.csv", D_TABLE),
    }
    files = gen.export(records_facility, tables)
    expected = _installed(files)
    assert expected == [
        "data/pick.mat",
        "data/ramp.txt",
        "mmlgen/mmlgen_first.mat",
        "mmlgen/mmlgen_second.mat",
        "mmlgen/mmlgen_set.mat",
        "mmlgen/mmlgen_trip.mat",
    ]
    assert len(set(expected)) == len(expected)
    step = files["install/mml_generated_install.m"].decode()
    body = [line.strip() for line in step.splitlines() if line.strip() and line[0] != "%"]
    assert body == [
        "function written = mml_generated_install(output, target)",
        "first = mml_generated_install_base(output, target);",
        "written = [first(:); mml_generated_writes(output, target, first)];",
        "end",
    ]
    writes = files["install/mml_generated_writes.m"].decode()
    assert "name = ['mmlgen/mmlgen_' stem{1} '.mat'];" in writes
    assert "if any(strcmp(taken, name))" in writes
    assert "fullfile(output, 'writes')" in writes and "'tables'" not in writes


def test_the_export_with_part_d_names_it_and_leaves_the_other_parts_alone(
    records_facility: Path, tmp_path: Path
) -> None:
    tables = {
        "B": _ownership(tmp_path / "b.csv", B_TABLE),
        "C": _ownership(tmp_path / "c.csv", C_TABLE),
    }
    before = gen.export(records_facility, tables)
    after = gen.export(records_facility, {**tables, "D": _ownership(tmp_path / "d.csv", D_TABLE)})
    assert after == gen.export(
        records_facility, {**tables, "D": _ownership(tmp_path / "d.csv", D_TABLE)}
    )
    manifest = json.loads(after["config.json"])
    assert manifest["parts"] == ["B", "C", "D"]
    assert set(manifest) == set(json.loads(before["config.json"]))
    assert manifest["install_step"] == "install/mml_generated_install.m"
    assert {n for n in after if n.startswith("install/")} == set(gen.install_files(("D",)))
    assert {n for n in before if after[n] != before[n]} == {
        "config.json",
        "install/mml_generated_install.m",
    }
    assert set(after) - set(before) == {
        "writes/set.json",
        "writes/trip.json",
        "owners-D.csv",
        "install/mml_generated_install_base.m",
        "install/mml_generated_writes.m",
        "install/mmlgen_load.m",
    }


def test_a_missing_fact_of_part_d_stops_the_export(records_facility: Path, tmp_path: Path) -> None:
    rows = [*D_TABLE, ("set.s6c3", "set-up value", "generic", "chans.yaml#id=c:XX/unit")]
    tables = {
        "C": _ownership(tmp_path / "c.csv", C_TABLE),
        "D": _ownership(tmp_path / "d.csv", rows),
    }
    with pytest.raises(gen.MissingFact, match="set.s6c3"):
        gen.export(records_facility, tables)


def test_the_export_writes_parts_install_and_manifest_twice_alike(
    records_facility: Path, tmp_path: Path
) -> None:
    tables = {
        "B": _ownership(tmp_path / "b.csv", B_TABLE),
        "C": _ownership(tmp_path / "c.csv", C_TABLE),
    }
    first = gen.export(records_facility, tables)
    assert first == gen.export(records_facility, tables)
    manifest = json.loads(first["config.json"])
    assert manifest["parts"] == ["B", "C"]
    assert manifest["path_step"] == "install/mml_generated_path.m"
    assert manifest["install_step"] == "install/mml_generated_install.m"
    assert "control_room" not in manifest
    assert {n for n in first if n.startswith("install/")} == set(gen.install_files())
    written = gen.write_files(first, tmp_path / "out")
    assert {p.relative_to(tmp_path / "out").as_posix() for p in written} == set(first)


@pytest.mark.parametrize(
    "name", ["../outside.m", "a/../../outside.m", "/abs/outside.m", "a//b.m", "./a.m", "a\\b.m"]
)
def test_a_generated_file_is_never_written_outside_its_folder(name: str, tmp_path: Path) -> None:
    out = tmp_path / "out"
    with pytest.raises(gen.GenerateError, match="inside its folder"):
        gen.write_files({"ok.m": b"1", name: b"2"}, out)
    assert not (tmp_path / "outside.m").exists()


def test_a_conversion_parameter_step_reads_the_conversion(
    records_facility: Path, tmp_path: Path
) -> None:
    """A last step Physics2HWParams reads the conversion record before it: the
    inverse of its factor, as part A's field of that name."""
    conversion = {"conversion": {"hardware_unit": "A", "physics_unit": "rad", "factor": 4.0}}
    (records_facility / "conv.yaml").write_text(yaml.safe_dump(conversion))
    rows = [
        ("first.s1", "conversion", "generic", "conv.yaml#conversion/Physics2HWParams"),
        ("first.s2", "conversion", "generic", "conv.yaml#conversion/HW2PhysicsParams"),
    ]
    result = gen.generate_records(records_facility, _ownership(tmp_path / "c.csv", rows), "C")
    assert result.records["first"]["s1"] == numeric(0.25)
    assert result.records["first"]["s2"] == numeric(4.0)
