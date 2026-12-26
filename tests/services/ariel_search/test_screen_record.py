"""Recognising screen records in attachment bytes, their digest, and the list file."""

import copy
import json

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


def _record_of_size(size: int) -> bytes:
    record = _record()
    record["screen"]["source"] = {"note": ""}
    record["screen"]["source"]["note"] = "x" * (size - len(_bytes(record)))
    data = _bytes(record)
    assert len(data) == size
    return data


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


def test_record_text_is_kept_as_received():
    # A viewer writes 5e-7; Python would write the same number as 5e-07.
    data = _bytes(_record()).replace(b'"raw":0.25', b'"raw":5e-7')
    data = data.replace(b'"title":"RF overview"', b'"title":"a \\" b\\u0001 \\ud800 c"')

    record = parse_record(data)

    assert record is not None
    assert record.text.encode() == data


def test_a_record_at_the_limit_is_accepted_as_the_capture_store_wrote_it(tmp_path):
    path = tmp_path / "record.json"
    path.write_bytes(_record_of_size(MAX_RECORD_BYTES))

    assert parse_record(path.read_bytes()) is not None


def test_a_record_over_the_limit_is_rejected():
    assert parse_record(_record_of_size(MAX_RECORD_BYTES + 1)) is None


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
        with pytest.raises(ValueError, match="1 to 8"):
            write_record_list(records)


def test_list_file_over_its_size_is_refused():
    largest = parse_record(_record_of_size(MAX_RECORD_BYTES))
    assert largest is not None
    with pytest.raises(ValueError, match=str(MAX_LIST_BYTES)):
        write_record_list([largest] * MAX_RECORDS)

    text = '{"format":"canopy-screen-records","version":1,"records":[%s]}'
    assert parse_record_list((text % ",".join([largest.text] * MAX_RECORDS)).encode()) is None
