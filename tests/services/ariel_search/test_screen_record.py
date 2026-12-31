"""Recognising screen records in attachment bytes, their digest, and the list file."""

import copy
import json
from pathlib import Path

import pytest

from osprey.services.ariel_search.screen_record import (
    MAX_DIGEST_CHANNELS,
    MAX_LIST_BYTES,
    MAX_RECORD_BYTES,
    MAX_RECORDS,
    digest,
    parse_record,
    parse_record_list,
    write_record_list,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

#: CANOPY's example tool records, byte copies; ``canopy-copies.json`` holds their blob ids.
TOOL_RECORDS = Path(__file__).parent / "fixtures" / "tool-records"
TOOL_RECORD_NAMES = ("correlation", "trace", "waveform", "waveform-from-record")

#: A screen record as an earlier release stored it.
EARLIER_RECORD = REPO_ROOT / "tests/e2e/browser/fixtures/screen-record-landing-b.json"


def _channel(name: str, **over) -> dict:
    channel = {
        "prop": "pv",
        "name": name,
        "local": False,
        "write": None,
        "connected": True,
        "kind": "scalar",
        "raw": 0.25,
        "display": "0.25 µm",
        "opened": 0.25,
    }
    return channel | over


def _widget(node: str, *channels: dict) -> dict:
    return {
        "key": f"#{node}",
        "nodeId": node,
        "type": "pv-label",
        "parent": None,
        "channels": list(channels),
    }


def _record(*widgets: dict, **over) -> dict:
    record = {
        "format": "canopy-screen-record",
        "version": 1,
        "origin": "window",
        "status": "drawn",
        "valueSource": "live",
        "target": {"label": "Production", "binding": "prod"},
        "screen": {
            "category": "library",
            "id": "sr/rf-overview",
            "rev": "3f2a9c1",
            "title": "RF overview",
            "macros": {"SECTOR": "01"},
            "source": {"type": "bob-converter"},
        },
        "openedAt": "2026-12-21T16:00:00.000Z",
        "capturedAt": "2026-12-21T16:05:12.345Z",
        "view": {"tabs": {}},
        "widgets": list(widgets) or [_widget("freq", _channel("SR01:RF:FREQ:SP"))],
        "writes": [],
        "truncated": None,
    }
    return record | over


def _bytes(value: object) -> bytes:
    """The compact UTF-8 form the viewer writes and the capture store keeps."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _padded(record: dict, holder: dict, size: int) -> bytes:
    """*record* with a note in *holder*, one of its open objects, that makes it *size* bytes."""
    holder["note"] = ""
    holder["note"] = "x" * (size - len(_bytes(record)))
    data = _bytes(record)
    assert len(data) == size
    return data


def _record_of_size(size: int) -> bytes:
    record = _record()
    record["screen"]["source"] = {}
    return _padded(record, record["screen"]["source"], size)


def _tool_record(name: str = "waveform") -> dict:
    return json.loads((TOOL_RECORDS / f"{name}.json").read_bytes())


def _tool_record_of_size(size: int) -> bytes:
    record = _tool_record()
    return _padded(record, record["tool"]["settings"], size)


_WRITE = {"at": "2026-12-21T16:01:00.000Z", "channel": "SR:TABLE:SP", "outcome": "confirmed"}
_ARRAY = {"length": 500, "changed": [{"index": 3, "old": None, "new": 2.5}], "more": 0}


@pytest.mark.parametrize(
    ("write", "valid"),
    [
        ({"old": 1.5, "new": 2.5}, True),
        ({"array": _ARRAY}, True),
        ({"old": [1.5, 2], "new": [2.5, 2]}, False),
        ({"old": 1.5, "new": 2.5, "array": _ARRAY}, False),
        ({}, False),
    ],
    ids=["values", "array", "whole-arrays", "values-and-array", "neither"],
)
def test_a_write_holds_two_values_or_what_changed_in_an_array(write, valid):
    record = parse_record(_bytes(_record(writes=[_WRITE | write])))

    assert (record is not None) is valid


@pytest.mark.parametrize(
    ("key", "valid"),
    [
        ("/0:cav#volts", True),
        ("/-:cav#volts", True),
        ("/hover:cav#volts", True),
        ("/0:cav/hover:lamp#volts", True),
        ("/hover:cav/-:detail#volts", True),
        ("/popup:cav#volts", False),
        ("/0:cav/popup:lamp#volts", False),
    ],
)
def test_a_widget_key_names_how_each_nested_screen_is_drawn(key, valid):
    widget = _widget("volts", _channel("SR:CAV:VOLTS")) | {"key": key}
    record = parse_record(_bytes(_record(widget)))

    assert (record is not None) is valid


def test_every_example_tool_record_is_checked():
    assert {path.name for path in TOOL_RECORDS.iterdir()} == {
        f"{name}.json" for name in TOOL_RECORD_NAMES
    }


@pytest.mark.parametrize("name", TOOL_RECORD_NAMES)
def test_an_example_tool_record_is_accepted(name):
    record = parse_record((TOOL_RECORDS / f"{name}.json").read_bytes())

    assert record is not None
    assert record.data["kind"] == "tool"


@pytest.mark.parametrize(
    "data",
    [
        _bytes(_record(kind="tool")),
        _bytes(_record(kind="screen")),
        _bytes(_record(curves=[])),
    ],
    ids=["screen-named-a-tool", "unknown-kind", "screen-with-curves"],
)
def test_a_record_is_a_screen_or_a_tool_never_both(data):
    assert parse_record(data) is None


def test_a_screen_record_of_an_earlier_release_is_accepted():
    data = EARLIER_RECORD.read_bytes()

    record = parse_record(data)

    assert record is not None
    assert record.data == json.loads(data)


def test_digest_of_a_record():
    widgets = [
        _widget(
            "a",
            _channel("SR01:RF:FREQ:SP"),
            _channel("loc://gain", local=True),
            _channel("SR01:RF:STAT"),
        ),
        _widget("b", _channel("SR01:RF:FREQ:SP")),
    ]
    record = parse_record(_bytes(_record(*widgets)))

    assert record is not None
    assert digest(record, n=2, attachment="att-7") == {
        "n": 2,
        "version": 1,
        "attachment": "att-7",
        "screen": {
            "category": "library",
            "id": "sr/rf-overview",
            "rev": "3f2a9c1",
            "title": "RF overview",
        },
        "target": {"label": "Production", "binding": "prod"},
        "origin": "window",
        "valueSource": "live",
        "capturedAt": "2026-12-21T16:05:12.345Z",
        "truncated": False,
        "channelsTruncated": False,
        "channels": ["SR01:RF:FREQ:SP", "SR01:RF:STAT"],
    }


def test_digest_of_a_cut_record_without_a_backend():
    cut = {"maxBytes": 1000, "stages": [1], "droppedWidgets": 3, "droppedWrites": 0}
    record = parse_record(_bytes(_record(target=None, truncated=cut)))

    assert record is not None
    summary = digest(record, n=1, attachment="a")
    assert summary["target"] is None
    assert summary["truncated"] is True


@pytest.mark.parametrize("extra", [0, 1])
def test_digest_caps_the_channel_names(extra):
    names = [f"SR:BPM{i}:X" for i in range(MAX_DIGEST_CHANNELS + extra)]
    record = parse_record(_bytes(_record(_widget("a", *map(_channel, names)))))

    assert record is not None
    summary = digest(record, n=1, attachment="a")
    assert summary["channels"] == names[:MAX_DIGEST_CHANNELS]
    assert summary["channelsTruncated"] is bool(extra)


_PRODUCTION = {"label": "Production", "binding": "prod"}
_ENTRY_41 = {
    "source": "1-entry-41",
    "target": _PRODUCTION,
    "valueSource": "live",
    "capturedAt": "2026-12-20T11:20:05.250Z",
}
_ENTRY_17 = {
    "source": "2-entry-17",
    "target": _PRODUCTION,
    "valueSource": "live",
    "capturedAt": "2026-12-19T09:30:00.500Z",
}
_ROLLING = {
    "kind": "rolling",
    "channel": None,
    "seconds": 60,
    "time": {"from": "2026-12-21T16:04:12.100Z", "to": "2026-12-21T16:05:12.000Z"},
    "recorded": None,
}
_SNAPSHOT = {
    "kind": "snapshot",
    "channel": None,
    "seconds": None,
    "time": {"at": "2026-12-19T09:28:47.000Z"},
    "recorded": _ENTRY_17,
}


def _curve(label: str, channel: str | None, time: dict | None, counts: tuple, **over) -> dict:
    """The digest of a connected live curve without an X channel, a reference or trails."""
    curve = {
        "label": label,
        "channel": channel,
        "xChannel": None,
        "role": "curve",
        "connected": True,
        "time": time,
        "counts": dict(zip(("source", "drawn", "kept"), counts, strict=True)),
        "reference": None,
        "recorded": None,
        "trails": 0,
    }
    return curve | over


_CORRELATED = {"from": "2026-12-21T16:10:00.000Z", "to": "2026-12-21T16:18:18.700Z"}
_BEAM = {"from": "2026-12-21T15:00:00.000Z", "to": "2026-12-21T15:53:00.000Z"}
_CAVITY = {"from": "2026-12-21T15:00:20.000Z", "to": "2026-12-21T15:55:30.000Z"}

#: What the digest of each example record says beside the number, version and attachment.
TOOL_DIGESTS = {
    "correlation": {
        "kind": "tool",
        "tool": {"id": "correlation", "title": "Power against voltage", "settingsVersion": 1},
        "mode": "live",
        "summary": [
            "Lookback: 10 min, up to 5000 rows",
            "Trigger: every update of SR01:TIMING:PULSE",
            "Fit line for each curve",
        ],
        "stripCharts": False,
        "curves": [
            _curve(name, name, _CORRELATED, (4988, 4988, 8), xChannel="SR01:RF:VOLTAGE:SP")
            for name in ("SR01:RF:FWD:POWER", "SR01:RF:REFL:POWER")
        ],
        "target": _PRODUCTION,
        "origin": "window",
        "valueSource": "live",
        "capturedAt": "2026-12-21T16:18:20.000Z",
        "truncated": True,
        "channelsTruncated": False,
        "channels": [
            "SR01:RF:VOLTAGE:SP",
            "SR01:TIMING:PULSE",
            "SR01:RF:FWD:POWER",
            "SR01:RF:REFL:POWER",
        ],
    },
    "trace": {
        "kind": "tool",
        "tool": {"id": "trace", "title": "Beam and cavity", "settingsVersion": 1},
        "mode": "paused",
        "summary": [
            "Beam: last 1 h",
            "Cavity: 2026-12-21 15:00 to 16:00 UTC",
            "Archive data binned with min and max",
            "Paused",
        ],
        "stripCharts": True,
        "curves": [
            _curve("Current", "SR01:DCCT:CURRENT", _BEAM, (3598, 9, 9)),
            _curve("Lifetime", "SR01:DCCT:LIFETIME", None, (None, 0, 0)),
            _curve("I x tau", None, _BEAM, (None, 9, 9), connected=None),
            _curve("Cavity temperature", "SR01:RF:CAV:TEMP", _CAVITY, (4, 4, 4), connected=None),
        ],
        "target": _PRODUCTION,
        "origin": "window",
        "valueSource": "live",
        "capturedAt": "2026-12-21T15:53:01.500Z",
        "truncated": False,
        "channelsTruncated": False,
        "channels": ["SR01:DCCT:CURRENT", "SR01:DCCT:LIFETIME", "SR01:RF:CAV:TEMP"],
    },
    "waveform": {
        "kind": "tool",
        "tool": {"id": "waveform", "title": "Orbit", "settingsVersion": 1},
        "mode": "live",
        "summary": [
            "Reference: rolling mean over 60 s, subtracted",
            "X axis: SR01:BPM:S",
            "Trails: 1",
        ],
        "stripCharts": False,
        "curves": [
            _curve(
                "Orbit X",
                "SR01:BPM:ORBIT:X",
                {"at": "2026-12-21T16:05:12.200Z"},
                (12, 12, 12),
                reference=_ROLLING,
                trails=1,
            ),
            _curve(
                "Orbit X, held",
                "SR01:BPM:ORBIT:X",
                {"at": "2026-12-21T16:01:40.000Z"},
                (12, 12, 12),
                role="held",
                reference=_ROLLING,
            ),
            _curve("SR01:BPM:ORBIT:Y", "SR01:BPM:ORBIT:Y", None, (None, 0, 0), connected=False),
        ],
        "target": _PRODUCTION,
        "origin": "window",
        "valueSource": "live",
        "capturedAt": "2026-12-21T16:05:12.345Z",
        "truncated": False,
        "channelsTruncated": False,
        "channels": ["SR01:BPM:ORBIT:X", "SR01:BPM:ORBIT:Y", "SR01:BPM:S"],
    },
    "waveform-from-record": {
        "kind": "tool",
        "tool": {"id": "waveform", "title": "Turn by turn", "settingsVersion": 1},
        "mode": "recorded",
        "summary": [
            "Reference: snapshot of 2026-12-19 09:28:47 UTC, not subtracted",
            "X axis: element",
        ],
        "stripCharts": False,
        "curves": [
            _curve(
                "SR01:BPM:TBT:X, 2026-12-20 11:20:05",
                "SR01:BPM:TBT:X",
                {"at": "2026-12-20T11:20:05.100Z"},
                (8192, 4096, 8),
                reference=_SNAPSHOT,
                recorded=_ENTRY_41,
            ),
            _curve(
                "SR01:BPM:TBT:X, snapshot",
                "SR01:BPM:TBT:X",
                {"at": "2026-12-19T09:28:47.000Z"},
                (8192, 4096, 8),
                role="reference",
                recorded=_ENTRY_17,
            ),
            _curve(
                "SR01:BPM:TBT:X",
                "SR01:BPM:TBT:X",
                {"at": "2026-12-21T17:02:29.900Z"},
                (8192, 4096, 8),
                reference=_SNAPSHOT,
            ),
        ],
        "target": {"label": "Test stand", "binding": "test"},
        "origin": "window",
        "valueSource": "live",
        "capturedAt": "2026-12-21T17:02:30.000Z",
        "truncated": True,
        "channelsTruncated": False,
        "channels": ["SR01:BPM:TBT:X"],
    },
}


def _tool_digest(record: dict) -> dict:
    parsed = parse_record(_bytes(record))
    assert parsed is not None
    return digest(parsed, n=1, attachment="a")


@pytest.mark.parametrize("name", TOOL_RECORD_NAMES)
def test_digest_of_an_example_tool_record(name):
    record = parse_record((TOOL_RECORDS / f"{name}.json").read_bytes())

    assert record is not None
    assert digest(record, n=2, attachment="att-7") == {
        "n": 2,
        "version": 1,
        "attachment": "att-7",
        **TOOL_DIGESTS[name],
    }


def test_trails_are_counted_on_their_own_curve():
    record = _tool_record()
    x, trail, held, y = record["curves"]
    trails = [trail | {"id": f"trail{i}", "parent": x["id"]} for i in range(3)]
    record["curves"] = [*trails, x, held, y]

    curves = _tool_digest(record)["curves"]

    assert [(curve["role"], curve["trails"]) for curve in curves] == [
        ("curve", 3),
        ("held", 0),
        ("curve", 0),
    ]


@pytest.mark.parametrize("name", ["correlation", "waveform-from-record"])
def test_a_curve_has_the_x_channel_the_record_states_for_it(name):
    record = _tool_record(name)
    first, second, *_ = record["curves"]
    first["xChannel"] = {"name": " A:X  <b>", "units": None}
    second["xChannel"] = None

    curves = _tool_digest(record)["curves"]

    assert [curve["xChannel"] for curve in curves[:2]] == [" A:X  <b>", None]


@pytest.mark.parametrize("role", ["curve", "input", "reference", "axis", "trigger"])
def test_a_tool_channel_is_named_once_whatever_its_role(role):
    record = _tool_record()
    channel = {"name": "SR01:OTHER", "role": role, "connected": None, "units": None}
    listed = [entry["name"] for entry in record["channels"]]
    record["channels"] += [channel, channel | {"role": "curve"}]

    assert _tool_digest(record)["channels"] == [*listed, "SR01:OTHER"]


@pytest.mark.parametrize(
    ("states", "connected"),
    [([True, True], True), ([False, False], False), ([True, False], None), ([], None)],
    ids=["connected", "disconnected", "two-states", "not-listed"],
)
def test_a_curve_has_the_one_state_its_channel_is_listed_with(states, connected):
    record = _tool_record("waveform-from-record")
    (channel,) = record["channels"]
    roles = ("curve", "axis")
    record["channels"] = [
        channel | {"role": role, "connected": state}
        for role, state in zip(roles, states, strict=False)
    ]

    assert {curve["connected"] for curve in _tool_digest(record)["curves"]} == {connected}


@pytest.mark.parametrize("extra", [0, 1])
def test_digest_caps_the_channel_names_of_a_tool(extra):
    record = _tool_record()
    names = [f"SR:BPM{i}:X" for i in range(MAX_DIGEST_CHANNELS + extra)]
    record["channels"] = [
        {"name": name, "role": "input", "connected": True, "units": None} for name in names
    ]

    summary = _tool_digest(record)

    assert summary["channels"] == names[:MAX_DIGEST_CHANNELS]
    assert summary["channelsTruncated"] is bool(extra)


def test_record_text_is_kept_as_received():
    # A viewer writes 5e-7; Python would write the same number as 5e-07.
    data = _bytes(_record()).replace(b'"raw":0.25', b'"raw":5e-7')
    data = data.replace(b'"title":"RF overview"', b'"title":"a \\" b\\u0001 \\ud800 c"')

    record = parse_record(data)

    assert record is not None
    assert record.text.encode() == data


@pytest.mark.parametrize("of_size", [_record_of_size, _tool_record_of_size], ids=["screen", "tool"])
def test_a_record_at_the_limit_is_accepted_as_the_capture_store_wrote_it(of_size, tmp_path):
    path = tmp_path / "record.json"
    path.write_bytes(of_size(MAX_RECORD_BYTES))

    assert parse_record(path.read_bytes()) is not None


@pytest.mark.parametrize("of_size", [_record_of_size, _tool_record_of_size], ids=["screen", "tool"])
def test_a_record_over_the_limit_is_rejected(of_size):
    assert parse_record(of_size(MAX_RECORD_BYTES + 1)) is None


def test_size_is_that_of_the_compact_unescaped_form():
    record = json.loads(_record_of_size(MAX_RECORD_BYTES))
    note = record["screen"]["source"]["note"]
    record["screen"]["source"]["note"] = "µ" * (len(note) // 2) + "x" * (len(note) % 2)
    spaced = json.dumps(record, indent=2).encode()  # escapes every non-ASCII character
    assert len(spaced) > MAX_RECORD_BYTES

    parsed = parse_record(spaced)

    assert parsed is not None
    assert parsed.text.encode() == _bytes(record)


@pytest.mark.parametrize(
    "data",
    [
        _bytes(_record(format="canopy-screen-records")),
        _bytes(_record(version=2)),
        _bytes(_record(status="half")),
        _bytes({k: v for k, v in _record().items() if k != "widgets"}),
        _bytes(_record() | {"password": "x"}),
        _bytes([_record()]),
        _bytes(_record(_widget("a", _channel("X", raw=float("nan"))))),
        _bytes(_record()).replace(b"{", b"{ 1 ", 1),
        _bytes(_record())[:-1],
        b"",
        b"\x89PNG\r\n\x1a\n\xff",
        b"[" * 200_000,
        _bytes(_record()).replace(b'"status":"drawn"', b'"status":' + b"[" * 5000 + b"]" * 5000),
    ],
    ids=[
        "format",
        "version",
        "schema-value",
        "schema-missing",
        "schema-extra",
        "array",
        "nan",
        "syntax",
        "cut-off",
        "empty",
        "png",
        "nested",
        "nested-in-record",
    ],
)
def test_other_input_is_not_a_record(data):
    assert parse_record(data) is None
    assert parse_record_list(data) is None


def _two() -> list:
    first = _bytes(_record()).replace(b'"raw":0.25', b'"raw":5e-7')
    second = _bytes(_record(_widget("b", _channel("SR02:ß")), origin="headless"))
    records = [parse_record(first), parse_record(second)]
    assert None not in records
    return records


def test_list_file_round_trips():
    records = _two()

    data = write_record_list(records)

    document = json.loads(data)
    assert document["format"] == "canopy-screen-records"
    assert document["version"] == 1
    assert len(document["records"]) == 2
    assert parse_record_list(data) == records
    assert parse_record(data) is None


def test_a_list_file_keeps_the_texts_of_a_screen_and_a_tool_record():
    # The viewer writes 5e-7 where Python would write 5e-07.
    screen = _bytes(_record()).replace(b'"raw":0.25', b'"raw":5e-7')
    tool = _tool_record()
    tool["tool"]["settings"]["offset"] = 0.25
    tool_text = _bytes(tool).replace(b'"offset":0.25', b'"offset":5e-7')
    assert b"5e-7" in tool_text
    records = [parse_record(screen), parse_record(tool_text)]
    assert None not in records

    read = parse_record_list(write_record_list(records))

    assert read is not None
    assert [record.text.encode() for record in read] == [screen, tool_text]


def test_list_file_is_read_in_any_layout():
    records = _two()
    document = json.loads(write_record_list(records))
    reordered = {key: document[key] for key in ("records", "version", "format")}

    read = parse_record_list(json.dumps(reordered, indent=1).encode())

    assert read is not None
    assert [record.data for record in read] == [record.data for record in records]


@pytest.mark.parametrize(
    "change",
    [
        {"format": "other"},
        {"version": 2},
        {"version": True},
        {"records": []},
        {"records": {}},
        {"note": "x"},
    ],
    ids=str,
)
def test_other_list_files_are_rejected(change):
    document = json.loads(write_record_list(_two()))
    assert parse_record_list(_bytes(document | change)) is None


def test_one_bad_record_rejects_the_list_file():
    document = json.loads(write_record_list(_two()))
    bad = copy.deepcopy(document)
    bad["records"][1]["status"] = "half"
    assert parse_record_list(_bytes(bad)) is None

    big = json.loads(_record_of_size(MAX_RECORD_BYTES + 1))
    document["records"][1] = big
    assert parse_record_list(_bytes(document)) is None


def test_list_file_limits():
    record = _two()[0]
    full = write_record_list([record] * MAX_RECORDS)
    assert len(parse_record_list(full) or []) == MAX_RECORDS

    # A ninth record is readable, so that a write can refuse it by name.
    nine = json.loads(full)
    nine["records"].append(record.data)
    assert len(parse_record_list(_bytes(nine)) or []) == MAX_RECORDS + 1

    for records in ([], [record] * (MAX_RECORDS + 1)):
        with pytest.raises(ValueError, match="1 to 8 screen and tool records"):
            write_record_list(records)


def test_list_file_over_its_size_is_refused():
    largest = parse_record(_record_of_size(MAX_RECORD_BYTES))
    assert largest is not None
    with pytest.raises(ValueError, match=str(MAX_LIST_BYTES)):
        write_record_list([largest] * MAX_RECORDS)

    text = '{"format":"canopy-screen-records","version":1,"records":[%s]}'
    assert parse_record_list((text % ",".join([largest.text] * MAX_RECORDS)).encode()) is None
