"""Unit tests for the bounded live-row buffer (`live_rows.py`).

Feeds synthetic bluesky-shaped documents (plain dicts) directly into
`LiveRowRecorder` — no bluesky import anywhere in this file or the module
under test.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from osprey.services.bluesky_bridge import live_rows
from osprey.services.bluesky_bridge.live_rows import LiveRowRecorder, RunSnapshot


def _start_doc(uid: str = "run-1") -> dict:
    return {"uid": uid}


def _event_doc(data: dict) -> dict:
    return {"data": data}


def _stop_doc(uid: str = "run-1") -> dict:
    return {"run_start": uid}


# =========================================================================
# Basic recording: start -> event(s) -> stop
# =========================================================================


def test_unknown_run_uid_returns_none() -> None:
    assert live_rows.get("does-not-exist") is None


def test_get_returns_a_run_snapshot_without_a_run_uid() -> None:
    """The live buffer answers with the one snapshot type; it holds no record of
    the RunEngine's uid, so ``run_uid`` is ``None``."""
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))

    buf = live_rows.get("run-1")
    assert isinstance(buf, RunSnapshot)
    assert buf.run_uid is None


def test_start_doc_creates_an_empty_partial_buffer() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))

    buf = live_rows.get("run-1")
    assert buf is not None
    assert buf.columns == []
    assert buf.rows == []
    assert buf.partial is True
    assert buf.total_seen == 0


def test_event_docs_append_rows_in_column_order() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.0, "y": 2.0}))
    recorder("event", _event_doc({"x": 3.0, "y": 4.0}))

    buf = live_rows.get("run-1")
    assert buf.columns == ["x", "y"]
    assert buf.rows == [[1.0, 2.0], [3.0, 4.0]]
    assert buf.total_seen == 2
    assert buf.partial is True


def test_stop_doc_flips_partial_to_false() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.0}))
    recorder("stop", _stop_doc("run-1"))

    buf = live_rows.get("run-1")
    assert buf.partial is False
    assert buf.rows == [[1.0]]


def test_completed_run_stays_readable_after_stop() -> None:
    """A completed run's buffer stays readable: this recorder retains, it does not evict."""
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.0}))
    recorder("stop", _stop_doc("run-1"))

    # No new run has started; the completed run's buffer must still be there.
    buf = live_rows.get("run-1")
    assert buf is not None
    assert buf.partial is False
    assert buf.total_seen == 1


# =========================================================================
# Column discovery: incremental, first-seen order, backfill of earlier rows
# =========================================================================


def test_new_column_appearing_mid_run_backfills_earlier_rows_with_none() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.0}))
    recorder("event", _event_doc({"x": 2.0, "y": 5.0}))

    buf = live_rows.get("run-1")
    assert buf.columns == ["x", "y"]
    assert buf.rows == [[1.0, None], [2.0, 5.0]]


def test_event_missing_an_already_known_column_records_none() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.0, "y": 2.0}))
    recorder("event", _event_doc({"x": 3.0}))

    buf = live_rows.get("run-1")
    assert buf.rows == [[1.0, 2.0], [3.0, None]]


# =========================================================================
# Per-run byte cap: total_seen keeps counting past the storage cap
# =========================================================================

#: One float cell, as the byte cap counts it.
_FLOAT = live_rows.VALUE_BYTES


def test_the_byte_cap_stops_storing_but_total_seen_keeps_counting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(live_rows.MAX_BYTES_PER_RUN_ENV, str(3 * _FLOAT))

    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    for i in range(5):
        recorder("event", _event_doc({"x": float(i)}))

    buf = live_rows.get("run-1")
    assert buf.rows == [[0.0], [1.0], [2.0]]
    assert buf.total_seen == 5


def test_the_byte_cap_is_resolved_at_the_start_document_not_per_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One run keeps the cap it began under, whatever the env says later."""
    monkeypatch.setenv(live_rows.MAX_BYTES_PER_RUN_ENV, str(3 * _FLOAT))

    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 0.0}))

    monkeypatch.setenv(live_rows.MAX_BYTES_PER_RUN_ENV, str(10 * _FLOAT))
    for i in range(1, 6):
        recorder("event", _event_doc({"x": float(i)}))

    buf = live_rows.get("run-1")
    assert len(buf.rows) == 3
    assert buf.total_seen == 6


@pytest.mark.parametrize(("slack", "stored"), [(0, 1), (-1, 0)])
def test_a_row_counts_32_bytes_a_value_and_a_strings_length(
    monkeypatch: pytest.MonkeyPatch, slack: int, stored: int
) -> None:
    """A scalar, each element of an array, and a string with its characters."""
    row = {"x": 1.0, "wave": np.arange(3.0), "image": np.zeros((2, 2)), "name": "abcde"}
    row_bytes = (1 + 3 + 4) * _FLOAT + (_FLOAT + len("abcde"))
    monkeypatch.setenv(live_rows.MAX_BYTES_PER_RUN_ENV, str(row_bytes + slack))

    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc(row))

    assert len(live_rows.get("run-1").rows) == stored


def test_a_row_wider_than_the_cap_is_counted_and_not_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The buffer stays a prefix of the run: nothing past the first refused row is stored."""
    monkeypatch.setenv(live_rows.MAX_BYTES_PER_RUN_ENV, str(4 * _FLOAT))

    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"wave": np.arange(2.0)}))
    recorder("event", _event_doc({"wave": np.arange(8.0)}))
    recorder("event", _event_doc({"wave": np.arange(1.0)}))

    buf = live_rows.get("run-1")
    assert buf.rows == [[[0.0, 1.0]]]
    assert buf.total_seen == 3


# =========================================================================
# Run buffer retention: LRU eviction past max_runs()
# =========================================================================


def test_oldest_run_buffer_evicted_once_max_runs_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(live_rows.MAX_RUNS_ENV, "2")

    for uid in ("run-1", "run-2", "run-3"):
        recorder = LiveRowRecorder()
        recorder("start", _start_doc(uid))

    assert live_rows.get("run-1") is None
    assert live_rows.get("run-2") is not None
    assert live_rows.get("run-3") is not None


def test_writing_to_a_run_moves_it_to_the_front_of_the_eviction_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(live_rows.MAX_RUNS_ENV, "2")

    first = LiveRowRecorder()
    first("start", _start_doc("run-1"))
    second = LiveRowRecorder()
    second("start", _start_doc("run-2"))

    # Touch run-1 again so it is no longer the least-recently-used entry.
    first("event", _event_doc({"x": 1.0}))

    # A brand new run-3 should now evict run-2 (least recently touched), not run-1.
    third = LiveRowRecorder()
    third("start", _start_doc("run-3"))

    assert live_rows.get("run-1") is not None
    assert live_rows.get("run-2") is None
    assert live_rows.get("run-3") is not None


# =========================================================================
# Recorder never raises: a bad document must not propagate
# =========================================================================


def test_malformed_event_doc_does_not_raise() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    # `data` is not iterable — would normally break `for key in data`, but the
    # recorder is fully exception-wrapped.
    recorder("event", {"data": 42})

    buf = live_rows.get("run-1")
    assert buf.total_seen == 0  # exception raised before total_seen incremented


def test_event_before_any_start_is_ignored_without_raising() -> None:
    recorder = LiveRowRecorder()
    recorder("event", _event_doc({"x": 1.0}))  # no prior start()
    assert live_rows.get("run-1") is None


def test_stop_before_any_start_is_ignored_without_raising() -> None:
    recorder = LiveRowRecorder()
    recorder("stop", _stop_doc("run-1"))  # no prior start()
    assert live_rows.get("run-1") is None


def test_unknown_document_name_is_ignored() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", {"data_keys": {"x": {}}})  # not handled, must not raise

    buf = live_rows.get("run-1")
    assert buf.rows == []


# =========================================================================
# get() returns a snapshot copy, not a live reference
# =========================================================================


def test_get_returns_a_copy_not_a_live_reference() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.0}))

    snapshot = live_rows.get("run-1")
    snapshot.rows.append([999.0])
    snapshot.columns.append("bogus")

    buf = live_rows.get("run-1")
    assert buf.rows == [[1.0]]
    assert buf.columns == ["x"]


# =========================================================================
# Cells are stored as plain JSON values
# =========================================================================


def test_an_array_cell_is_stored_as_a_plain_list() -> None:
    """A waveform or image reading is stored as nested lists of Python floats."""
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"wave": np.arange(3.0), "image": np.arange(4.0).reshape(2, 2)}))

    wave, image = live_rows.get("run-1").rows[0]

    assert wave == [0.0, 1.0, 2.0]
    assert type(wave) is list
    assert all(type(value) is float for value in wave)
    assert image == [[0.0, 1.0], [2.0, 3.0]]
    assert all(type(row) is list for row in image)
    assert all(type(value) is float for row in image for value in row)


@pytest.mark.parametrize(
    ("value", "stored_type"),
    [
        (np.int64(3), int),
        (np.int32(3), int),
        (np.bool_(True), bool),
        (np.float64(1.5), float),
    ],
)
def test_a_numpy_scalar_cell_is_stored_as_a_python_scalar(value: object, stored_type: type) -> None:
    """A numpy scalar reading is stored as the Python scalar of the same value."""
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": value}))

    (cell,) = live_rows.get("run-1").rows[0]

    assert type(cell) is stored_type
    assert cell == value


def test_json_cell_serves_utf8_bytes_as_text() -> None:
    """Bytes that are UTF-8 text are that text, as a scalar and inside an array."""
    assert live_rows.json_cell(b"abc") == "abc"
    assert live_rows.json_cell(np.bytes_(b"abc")) == "abc"
    assert live_rows.json_cell(np.array([b"a", b"b"])) == ["a", "b"]


@pytest.mark.parametrize("value", [b"\xff\xfe", bytearray(b"\xff\xfe"), np.bytes_(b"\xff\xfe")])
def test_json_cell_refuses_undecodable_bytes_as_not_text(value: object) -> None:
    assert live_rows.json_cell(value) == {"refused": live_rows.REFUSED_NOT_TEXT}
    assert live_rows.REFUSED_NOT_TEXT == "not text"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (datetime(2026, 11, 24, 10, 0, 0), "2026-11-24T10:00:00Z"),
        (datetime(2026, 11, 24, 10, 0, 0, 500000), "2026-11-24T10:00:00.5Z"),
        (
            datetime(2026, 11, 24, 11, 0, 0, 250000, tzinfo=timezone(timedelta(hours=1))),
            "2026-11-24T10:00:00.25Z",
        ),
        (date(2026, 11, 24), "2026-11-24"),
        (pd.Timestamp("2026-11-24T10:00:00.000000005"), "2026-11-24T10:00:00.000000005Z"),
        (pd.Timestamp("2026-11-24T02:00:00", tz="US/Pacific"), "2026-11-24T10:00:00Z"),
        (np.datetime64("2026-11-24T10:00:00.120000000", "ns"), "2026-11-24T10:00:00.12Z"),
        (np.datetime64("2026-11-24", "D"), "2026-11-24"),
    ],
)
def test_json_cell_spells_a_date_as_iso_text_in_utc(value: object, text: str) -> None:
    """A date reads as ISO 8601 in UTC ending in Z, its fraction only when non-zero."""
    assert live_rows.json_cell(value) == text


def test_json_cell_spells_each_date_of_an_array() -> None:
    dates = np.array(["2026-11-24T10:00:00", "2026-11-25T00:00:00"], dtype="datetime64[s]")

    assert live_rows.json_cell(dates) == ["2026-11-24T10:00:00Z", "2026-11-25T00:00:00Z"]


@pytest.mark.parametrize(
    "value",
    [
        1 + 2j,
        np.complex128(1 + 2j),
        {1, 2},
        {"a": 1},
        Decimal("1.5"),
        np.timedelta64(5, "s"),
        object(),
    ],
)
def test_json_cell_refuses_a_value_that_is_not_a_number_text_or_array(value: object) -> None:
    assert live_rows.json_cell(value) == {"refused": live_rows.REFUSED_NOT_A_READING}
    assert live_rows.REFUSED_NOT_A_READING == "not a number, text or array"


@pytest.mark.parametrize(
    "value",
    [
        np.array([b"a", b"\xff"]),
        np.array([1.0, b"\xff"], dtype=object),
        [1.0, [2.0, b"\xff"]],
    ],
)
def test_json_cell_refuses_the_whole_cell_for_one_refused_element(value: object) -> None:
    assert live_rows.json_cell(value) == {"refused": live_rows.REFUSED_NOT_TEXT}


@pytest.mark.parametrize(
    "value",
    [np.datetime64("NaT"), np.timedelta64("NaT"), pd.NaT, pd.NA],
    ids=["numpy-nat", "numpy-timedelta-nat", "pandas-nat", "pandas-na"],
)
def test_json_cell_reads_a_missing_value_as_empty(value: object) -> None:
    """A missing value of any kind is an empty cell, like a missing number."""
    assert live_rows.json_cell(value) is None
    assert live_rows.json_cell(np.array([value, value], dtype=object)) == [None, None]


def test_a_live_cell_with_no_time_is_empty() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.0, "taken": pd.NaT}))
    recorder("event", _event_doc({"x": 2.0, "taken": np.datetime64("NaT")}))

    assert live_rows.get("run-1").rows == [[1.0, None], [2.0, None]]


def test_json_cell_serves_a_tuple_as_a_list() -> None:
    assert live_rows.json_cell((1.0, (2, "a"))) == [1.0, [2, "a"]]


def test_a_refused_cell_is_stored_and_its_row_kept() -> None:
    """A refused cell takes its place in the row; the reading beside it is intact."""
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("event", _event_doc({"x": 1.5, "raw": b"\xff\xfe"}))

    buf = live_rows.get("run-1")

    assert buf.rows == [[1.5, {"refused": "not text"}]]
    assert buf.total_seen == 1


# =========================================================================
# Descriptors: the units a run declares for its columns
# =========================================================================


def _descriptor_doc(data_keys: dict) -> dict:
    return {"data_keys": data_keys}


def test_a_start_doc_opens_an_empty_unit_map() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))

    assert live_rows.get("run-1").units == {}


def test_a_descriptor_records_each_declared_unit_by_column() -> None:
    declared = {"x": {"dtype": "number", "units": "u-x"}, "y": {"dtype": "number", "units": "u-y"}}
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", _descriptor_doc(declared))

    assert live_rows.get("run-1").units == {
        column: key["units"] for column, key in declared.items()
    }


@pytest.mark.parametrize("units", [None, "", 3, ["u"]])
def test_a_data_key_without_a_usable_unit_declares_none(units: object) -> None:
    key: dict = {"dtype": "number"}
    if units is not None:
        key["units"] = units
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", _descriptor_doc({"x": key}))

    assert live_rows.get("run-1").units == {}


def test_a_later_descriptor_adds_units_and_never_clears_them() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", _descriptor_doc({"x": {"units": "u-x"}}))
    recorder("descriptor", _descriptor_doc({"y": {"units": "u-y"}, "z": {}}))

    assert live_rows.get("run-1").units == {"x": "u-x", "y": "u-y"}


def test_a_descriptor_records_each_declared_shape() -> None:
    """A data key declares a shape when it is a list of sizes; a ragged axis is ``None``."""
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder(
        "descriptor",
        _descriptor_doc(
            {
                "x": {"dtype": "number", "shape": []},
                "wave": {"dtype": "array", "shape": [1024]},
                "image": {"dtype": "array", "shape": [2, 3]},
                "ragged": {"dtype": "array", "shape": [None]},
                "no_shape": {"dtype": "number"},
                "bad": {"dtype": "array", "shape": [-1]},
                "text": {"dtype": "array", "shape": "1024"},
                "flag": {"dtype": "array", "shape": [True]},
            }
        ),
    )

    assert live_rows.get("run-1").shapes == {
        "x": [],
        "wave": [1024],
        "image": [2, 3],
        "ragged": [None],
    }


def test_a_shape_stated_in_numpy_integers_is_declared() -> None:
    """A size is any integral number >= 0, stored as a plain ``int``."""
    data_keys = {
        "wave": {"dtype": "array", "shape": [np.int64(1024)]},
        "image": {"shape": [np.uint16(2), 3]},
        "ragged": {"shape": [np.int32(4), None]},
    }
    expected = {"wave": [1024], "image": [2, 3], "ragged": [4, None]}
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", _descriptor_doc(data_keys))

    recorded = live_rows.get("run-1").shapes
    declared = live_rows.declared_shapes(_descriptor_doc(data_keys))

    assert recorded == expected
    assert declared == expected
    for shapes in (recorded, declared):
        for shape in shapes.values():
            assert all(size is None or type(size) is int for size in shape)


@pytest.mark.parametrize(
    "shape",
    [[True], [np.True_], [-1], [np.int64(-1)], [1024.0], [np.float64(2)], ["1024"]],
)
def test_a_shape_size_that_is_not_an_integral_number_declares_none(shape: list) -> None:
    descriptor = _descriptor_doc({"wave": {"dtype": "array", "shape": shape}})

    assert live_rows.declared_shapes(descriptor) == {}


def test_a_later_descriptor_adds_shapes_and_never_clears_them() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", _descriptor_doc({"x": {"shape": []}}))
    recorder("descriptor", _descriptor_doc({"wave": {"shape": [8]}, "z": {}}))

    assert live_rows.get("run-1").shapes == {"x": [], "wave": [8]}


def test_get_returns_a_copy_of_the_shapes() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", _descriptor_doc({"wave": {"shape": [8]}}))

    live_rows.get("run-1").shapes["wave"].append(9)

    assert live_rows.get("run-1").shapes == {"wave": [8]}


def test_get_returns_a_copy_of_the_units() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", _descriptor_doc({"x": {"units": "u-x"}}))

    live_rows.get("run-1").units["x"] = "bogus"

    assert live_rows.get("run-1").units == {"x": "u-x"}


def test_a_malformed_descriptor_does_not_raise() -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", {"data_keys": ["not", "a", "mapping"]})
    recorder("descriptor", {"data_keys": {"x": "not a mapping"}})

    assert live_rows.get("run-1").units == {}


def test_a_descriptor_states_which_device_recorded_each_column() -> None:
    """``object_keys`` maps each device to its columns; a later descriptor adds
    columns to a device and never removes one, and the snapshot is a copy."""
    counts, spectrum = "DET:COUNTS", "DET:SPECTRUM"
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", {"data_keys": {}, "object_keys": {"det": [counts], "sp1": ["sp1"]}})
    recorder("descriptor", {"data_keys": {}, "object_keys": {"det": [spectrum, counts]}})

    objects = live_rows.get("run-1").objects
    objects["det"].append("bogus")

    assert live_rows.get("run-1").objects == {"det": [counts, spectrum], "sp1": ["sp1"]}


@pytest.mark.parametrize(
    "object_keys",
    [None, ["det"], {"det": "DET:COUNTS"}, {"det": ["DET:COUNTS", 3]}, {"det": None}],
)
def test_a_malformed_object_keys_declares_nothing(object_keys: object) -> None:
    recorder = LiveRowRecorder()
    recorder("start", _start_doc("run-1"))
    recorder("descriptor", {"data_keys": {}, "object_keys": object_keys})

    assert live_rows.get("run-1").objects == {}
    assert live_rows.declared_objects(object_keys) == {}


# =========================================================================
# The two caps are read from the environment, not fixed in the module
# =========================================================================


def test_caps_default_when_the_env_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing in the environment the module's own defaults are in force."""
    monkeypatch.delenv(live_rows.MAX_RUNS_ENV, raising=False)
    monkeypatch.delenv(live_rows.MAX_BYTES_PER_RUN_ENV, raising=False)

    assert live_rows.max_runs() == live_rows.DEFAULT_MAX_RUNS
    assert live_rows.max_bytes_per_run() == live_rows.DEFAULT_MAX_BYTES_PER_RUN


def test_caps_read_the_env_on_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The value in force is whatever the environment says now, never at import."""
    monkeypatch.setenv(live_rows.MAX_RUNS_ENV, "4")
    monkeypatch.setenv(live_rows.MAX_BYTES_PER_RUN_ENV, "200")

    assert live_rows.max_runs() == 4
    assert live_rows.max_bytes_per_run() == 200

    monkeypatch.setenv(live_rows.MAX_RUNS_ENV, "7")
    assert live_rows.max_runs() == 7


@pytest.mark.parametrize("raw", ["", "abc", "0", "-1"])
@pytest.mark.parametrize("env_var", ["MAX_RUNS_ENV", "MAX_BYTES_PER_RUN_ENV"])
def test_caps_refuse_a_value_below_one(
    monkeypatch: pytest.MonkeyPatch, env_var: str, raw: str
) -> None:
    """A cap of zero would evict every buffer the moment it was created."""
    name = getattr(live_rows, env_var)
    monkeypatch.setenv(name, raw)
    reader = live_rows.max_runs if env_var == "MAX_RUNS_ENV" else live_rows.max_bytes_per_run

    with pytest.raises(ValueError, match=name):
        reader()
