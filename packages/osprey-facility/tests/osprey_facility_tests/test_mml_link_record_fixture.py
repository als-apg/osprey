"""The link recorders record each call and pass it on to the link library unchanged.

``fixtures/mml_link_record/`` holds what the recorders' host self-test
(``fixtures/mml_link_record/mml_link_record_selftest.py``) wrote: two sessions
on the synthetic functions under ``copy/``, each run through the debugger
driver and the sandbox wrapper with the recorders armed from ``inputs/``. The
link library of the sessions is ``copy/library``: plain functions that log
what they were handed. ``<case>/stubs/`` holds what the recorders wrote (calls,
marks, entries, places, stop.json), ``<case>/library/`` what the library
logged, ``<case>/observe/`` what the observer wrote and ``<case>/driver.json``
the driver's result.

These tests hold that fixture without MATLAB:

- a recorded call reaches the library with its arguments unchanged, and what
  the library returns reaches the caller, asked for or not;
- the record of a put that waits and of one that does not, made from one
  line with one set of arguments, differ in the name called and the kind
  only;
- a record holds the names and the values as passed, in the class they had;
- an error of the library reaches the caller as it was raised, and its call
  is recorded as raised;
- a put through a generic setter carries the setter's entry;
- a unit marker is a put of a text through the library's own function, with
  a record of its own and none among the calls;
- a name that is passed on with no record still reaches the library;
- the record of a get whose values are recorded holds, per channel, the row
  the library returned (a number, a waveform, a text), the credential marker
  for a channel a channel rule matches while the caller got the value, and
  nothing when the library refused the call; no other record has readings;
- a second file of a recorded name outside the library folder stops the
  session before a call is passed on;
- no recorded name is written into the recorders' code;
- the sources the fixture was made from are the sources in this tree, or the
  fixture is stale and the self-test must be run again.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

from osprey_facility.layers.mml import record

#: The fixture folder.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_link_record"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

#: The recorders (they live with the stand-ins) and the observer.
STUBS_DIR = "src/osprey_facility/layers/mml/matlab/stubs"
OBSERVE_DIR = "src/osprey_facility/layers/mml/matlab/observe"

#: The observer's entry frame at the bottom of every stack.
ENTRY = f"<harness>/osprey/packages/osprey-facility/{OBSERVE_DIR}/mml_observe_entry.m:26"

M = "<copy>/machine"
G = "<copy>/generic"

STALE = "fixture is stale, re-run the self-test"

NO_ENTRY = {"n": [0.0], "breakpoint": "", "site": "", "source": "", "inputs": {}}

#: The entry of the generic setter that the put of the main session goes through.
SETPV_ENTRY = {
    "n": [1.0],
    "breakpoint": "generic_entry:generic/lrc_setpv.m",
    "site": f"{G}/lrc_setpv.m:3",
    "source": f"{M}/lrc_main.m:6",
    "inputs": {"channel": "ZZ:M:SET", "value": [4.5]},
}

PAIR = ["ZZ:M:ONE", "ZZ:M:TWO"]

#: A pair whose second channel the channel rule of ``inputs/record.json`` matches.
MASKED_PAIR = ["ZZ:M:ONE", "ZZ:M:KEY:Secret"]

#: A pair the library refuses to read.
REFUSED_PAIR = ["ZZ:M:ONE", "ZZ:M:REFUSED"]

#: The site of the channel rule.
RULE_SITE = "link-record-selftest-rule"


def call(link, kind, channels, args, outputs, site, stack, *, entry=None, outcome="returned",
         readings=None):  # fmt: skip
    """A call record; READINGS (channel, value pairs) only for a get that records them."""
    rec = {"link": link, "kind": kind, "channels": channels, "args": args,
           "outputs": [float(outputs)], "site": site, "stack": stack,
           "entry": entry or NO_ENTRY, "outcome": outcome}  # fmt: skip
    if readings is not None:
        rec["readings"] = [{"channel": c, "value": v} for c, v in readings]
    return rec


def under(site: str, main_line: int) -> list[str]:
    """The stack of a call at SITE in a function called from the entry's MAIN_LINE."""
    return [site, f"{M}/lrc_main.m:{main_line}", ENTRY]


#: The calls of the main session, in order.
MAIN_CALLS = [
    call("zzl_put", "wait", PAIR, [PAIR, [1.5, -2.0], "double"], 0,
         f"{M}/lrc_puts.m:5", under(f"{M}/lrc_puts.m:5", 4)),
    call("zzl_putnw", "nowait", PAIR, [PAIR, [1.5, -2.0], "double"], 0,
         f"{M}/lrc_puts.m:5", under(f"{M}/lrc_puts.m:5", 4)),
    call("zzl_put", "wait", ["ZZ:M:NOTE"], ["ZZ:M:NOTE", ["unit seven"]], 0,
         f"{M}/lrc_puts.m:7", under(f"{M}/lrc_puts.m:7", 4)),
    call("zzl_put", "wait", ["ZZ:M:WORD"], ["ZZ:M:WORD", [1.0, 3.0, 2.0, 4.0], "native"], 0,
         f"{M}/lrc_puts.m:8", under(f"{M}/lrc_puts.m:8", 4)),
    call("zzl_get", "call", PAIR, [PAIR, [0.0], "double"], 2,
         f"{M}/lrc_reads.m:3", under(f"{M}/lrc_reads.m:3", 5)),
    call("zzl_put", "wait", ["ZZ:M:BACK"], ["ZZ:M:BACK", [42.5, 42.5, 7.0]], 0,
         f"{M}/lrc_reads.m:4", under(f"{M}/lrc_reads.m:4", 5)),
    call("zzl_status", "call", ["ZZ:M:ONE"], ["ZZ:M:ONE"], 0,
         f"{M}/lrc_reads.m:5", under(f"{M}/lrc_reads.m:5", 5)),
    call("zzl_put", "wait", ["ZZ:M:ANS"], ["ZZ:M:ANS", [3.0]], 0,
         f"{M}/lrc_reads.m:6", under(f"{M}/lrc_reads.m:6", 5)),
    call("zzl_put", "wait", ["ZZ:M:SET"], ["ZZ:M:SET", [4.5], "double"], 0,
         f"{M}/lrc_main.m:6", [f"{G}/lrc_setpv.m:3", f"{M}/lrc_main.m:6", ENTRY],
         entry=SETPV_ENTRY),
    call("zzl_fail", "call", ["ZZ:M:ONE"], ["ZZ:M:ONE", [9.0]], 0,
         f"{M}/lrc_fails.m:4", under(f"{M}/lrc_fails.m:4", 8), outcome="raised"),
    call("zzl_put", "wait", ["ZZ:M:CAUGHT"],
         ["ZZ:M:CAUGHT", ["zzl:fail", "the library refused ZZ:M:ONE", "zzl_fail"]], 0,
         f"{M}/lrc_fails.m:6", under(f"{M}/lrc_fails.m:6", 8)),
    call("zzl_read", "read", MASKED_PAIR, [MASKED_PAIR, [0.0], "double"], 2,
         f"{M}/lrc_values.m:3", under(f"{M}/lrc_values.m:3", 11),
         readings=[("ZZ:M:ONE", [10.5]), ("ZZ:M:KEY:Secret", {"credential": RULE_SITE})]),
    call("zzl_read", "read", PAIR, [PAIR, [3.0], "wave"], 1,
         f"{M}/lrc_values.m:4", under(f"{M}/lrc_values.m:4", 11),
         readings=[("ZZ:M:ONE", [1.0, 2.0, 3.0]), ("ZZ:M:TWO", [2.0, 4.0, 6.0])]),
    call("zzl_read", "read", PAIR, [PAIR, [0.0], "char"], 1,
         f"{M}/lrc_values.m:5", under(f"{M}/lrc_values.m:5", 11),
         readings=[("ZZ:M:ONE", "text 1"), ("ZZ:M:TWO", "text 2")]),
    call("zzl_read", "read", ["ZZ:M:ONE"], ["ZZ:M:ONE", [3.0], "wave"], 1,
         f"{M}/lrc_values.m:6", under(f"{M}/lrc_values.m:6", 11),
         readings=[("ZZ:M:ONE", [1.0, 2.0, 3.0])]),
    call("zzl_read", "read", REFUSED_PAIR, [REFUSED_PAIR, [0.0], "double"], 0,
         f"{M}/lrc_values.m:8", under(f"{M}/lrc_values.m:8", 11), outcome="raised",
         readings=[]),
    call("zzl_put", "wait", ["ZZ:M:READ"],
         ["ZZ:M:READ", [[21.0], [7.0], [2.0, 4.0, 6.0], "text 2", [1.0, 2.0, 3.0]]], 0,
         f"{M}/lrc_values.m:11", under(f"{M}/lrc_values.m:11", 11)),
]  # fmt: skip

#: The unit markers of the main session, in order.
MAIN_MARKS = [
    {"text": "unit-0001", "channel": "ZZ:M:MARK", "link": "zzl_put",
     "site": f"{M}/lrc_main.m:3", "outcome": "returned"},
    {"text": "unit-0002", "channel": "ZZ:M:MARK", "link": "zzl_put",
     "site": f"{M}/lrc_main.m:7", "outcome": "returned"},
]  # fmt: skip


def plain(value: Any) -> Any:
    """A record value as plain Python: text, lists, dicts and numbers."""
    if isinstance(value, record.Char):
        return "\n".join(value.rows)
    if isinstance(value, record.Cell):
        return [plain(v) for v in value.data]
    if isinstance(value, record.Credential):
        return {"credential": value.site}
    if isinstance(value, record.Struct):
        assert value.size == (1, 1), f"a struct of size {value.size}"
        return {
            name: readings(v) if name == "readings" else plain(v)
            for name, v in zip(value.fields, value.elements[0], strict=True)
        }
    if isinstance(value, record.Numeric):
        return [float(x) for x in value.to_numpy().ravel(order="F")]
    raise AssertionError(f"unexpected class in a record: {type(value).__name__}")


def readings(value: Any) -> list[dict[str, Any]]:
    """The readings of a get: one channel and value per element, none for no reading."""
    assert isinstance(value, record.Struct) and value.fields == ("channel", "value")
    assert value.size == (1, len(value.elements)), f"readings of size {value.size}"
    return [dict(zip(value.fields, map(plain, e), strict=True)) for e in value.elements]


def typed(folder: Path) -> list[record.Struct]:
    """The records NNNN.json of FOLDER in order, as the record's own values."""
    found = []
    for path in sorted(folder.glob("*.json")):
        data = path.read_bytes()
        assert record._is_canonical(data), f"{path.name} is not in the record's canonical form"
        found.append(record.loads(data))
    return found


def numbered(folder: Path) -> list[dict[str, Any]]:
    """The records NNNN.json of FOLDER in order, each without its number."""
    found = [plain(r) for r in typed(folder)]
    for n, item in enumerate(found, 1):
        assert item.pop("n") == [float(n)], f"{folder.name}: record {n} is numbered wrongly"
    return found


def part(rec: record.Struct, name: str) -> Any:
    """The field NAME of a 1x1 struct record, as the record's own value."""
    return rec.elements[0][rec.fields.index(name)]


def selftest_module():
    spec = importlib.util.spec_from_file_location(
        "mml_link_record_selftest", FIXTURE / "mml_link_record_selftest.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def calls() -> list[dict[str, Any]]:
    return numbered(FIXTURE / "main/stubs/calls")


@pytest.fixture(scope="module")
def handed() -> list[dict[str, Any]]:
    """What the library logged in the main session, in order."""
    return numbered(FIXTURE / "main/library")


def is_marker(item: dict[str, Any]) -> bool:
    return bool(item["args"]) and item["args"][0] == "ZZ:M:MARK"


class TestSelfTest:
    def test_every_check_of_the_self_test_passed(self):
        rows = (FIXTURE / "selftest.txt").read_text(encoding="utf-8").splitlines()
        # One check of the syntax session, three of each recording session.
        assert rows[-2:] == ["checks: 7", "failed: 0"]
        assert "pass every shipped file parses" in rows
        assert all(r.startswith("pass ") for r in rows[1:-2])

    def test_the_sessions_ended_as_the_cases_say(self):
        for case, status in selftest_module().EXITS.items():
            driver = json.loads((FIXTURE / case / "driver.json").read_text(encoding="utf-8"))
            assert driver["exit"] == status and driver["timed_out"] is False


class TestPassedOn:
    def test_the_calls_equal_the_expected_list(self, calls):
        assert calls == MAIN_CALLS

    def test_a_recorded_call_reaches_the_library_with_its_arguments_unchanged(self):
        """Compared as the record's own values, so a class or a shape that changed
        on the way would show."""
        recorded = typed(FIXTURE / "main/stubs/calls")
        logged = [
            r
            for r in typed(FIXTURE / "main/library")
            if not is_marker(plain(r)) and plain(part(r, "name")) != "zzl_quiet"
        ]
        assert len(recorded) == len(logged) == len(MAIN_CALLS)
        for rec, log in zip(recorded, logged, strict=True):
            assert part(rec, "link") == part(log, "name")
            assert part(rec, "args") == part(log, "args")
            assert part(rec, "outputs") == part(log, "outputs")

    def test_a_record_holds_the_values_in_the_class_they_had(self):
        word = part(typed(FIXTURE / "main/stubs/calls")[3], "args").data[1]
        assert isinstance(word, record.Numeric)
        assert (word.cls, word.size) == ("int32", (2, 2))

    def test_what_the_library_returns_reaches_the_caller(self, calls):
        """The caller puts back what it got: two outputs asked for, and the value of
        a call that asked for none."""
        by_channel = {c["channels"][0]: c["args"][1] for c in calls if c["link"] == "zzl_put"}
        assert by_channel["ZZ:M:BACK"] == [42.5, 42.5, 7.0]
        assert by_channel["ZZ:M:ANS"] == [3.0]

    def test_a_name_passed_on_with_no_record_reaches_the_library(self, calls, handed):
        assert [h for h in handed if h["name"] == "zzl_quiet"] == [
            {"name": "zzl_quiet", "args": [[1.0], "two"], "outputs": [0.0]}
        ]
        assert not [c for c in calls if c["link"] == "zzl_quiet"]


class TestKind:
    def test_a_put_that_waits_and_one_that_does_not_differ_in_name_and_kind_only(self, calls):
        wait, nowait = calls[0], calls[1]
        assert {k for k in wait if wait[k] != nowait[k]} == {"link", "kind"}
        assert (wait["kind"], nowait["kind"]) == ("wait", "nowait")

    def test_each_call_carries_the_kind_of_its_name(self, calls):
        given = json.loads((FIXTURE / "inputs/record.json").read_text(encoding="utf-8"))
        kinds = {i["name"]: i["kind"].removeprefix("record_") for i in given["link"]}
        assert [c["kind"] for c in calls] == [kinds[c["link"]] for c in calls]


class TestOutcome:
    def test_an_error_of_the_library_reaches_the_caller_as_it_was_raised(self, calls):
        """The caller's catch saw the library's identifier and message, and the
        innermost frame of the error is the library's function, not a recorder."""
        refused = [c for c in calls if c["outcome"] != "returned"]
        assert [(c["link"], c["outcome"]) for c in refused] == [
            ("zzl_fail", "raised"),
            ("zzl_read", "raised"),
        ]
        caught = next(c for c in calls if c["channels"] == ["ZZ:M:CAUGHT"])
        assert caught["args"][1] == ["zzl:fail", "the library refused ZZ:M:ONE", "zzl_fail"]

    def test_the_observer_saw_the_error_once_where_it_was_raised(self):
        hits = typed(FIXTURE / "main/observe/hits")
        caught = [h for h in hits if plain(part(h, "kind")) == "caught"]
        assert [
            (plain(part(h, "site")), plain(part(h, "catch")), plain(part(h, "class")))
            for h in caught
        ] == [
            ("<copy>/library/zzl_fail.m:4", "<copy>/machine/lrc_fails.m:4", "copy"),
            ("<copy>/library/zzl_read.m:7", "<copy>/machine/lrc_values.m:8", "copy"),
        ]

    def test_the_observers_hit_behind_a_recorder_states_no_identifier(self):
        """A limit, held as recorded: the step from the raising line does not
        stop again behind a recorder, so the hit is written without its error.
        The caller's catch and the call record state the error."""
        hits = typed(FIXTURE / "main/observe/hits")
        caught = [h for h in hits if plain(part(h, "kind")) == "caught"]
        assert [(plain(part(h, "identifier")), plain(part(h, "message"))) for h in caught] == [
            ("", ""),
            ("", ""),
        ]

    def test_no_call_is_left_pending(self, calls):
        assert not [c for c in calls if c["outcome"] == "pending"]


class TestReadings:
    def test_only_a_get_whose_values_are_recorded_has_readings(self, calls):
        assert {c["kind"] for c in calls if "readings" in c} == {"read"}
        assert all("readings" in c for c in calls if c["kind"] == "read")

    def test_a_reading_is_the_channels_row_of_what_the_library_returned(self, calls):
        wave, text, alone = (c for c in calls if c["site"][-2:] in (":4", ":5", ":6")
                             and c["kind"] == "read")  # fmt: skip
        assert [r["value"] for r in wave["readings"]] == [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]
        assert [r["value"] for r in text["readings"]] == ["text 1", "text 2"]
        assert alone["readings"] == [{"channel": "ZZ:M:ONE", "value": [1.0, 2.0, 3.0]}]

    def test_the_readings_name_the_channels_of_the_call_in_order(self, calls):
        for c in calls:
            if c["kind"] == "read" and c["outcome"] == "returned":
                assert [r["channel"] for r in c["readings"]] == c["channels"]

    def test_a_reading_of_a_masked_channel_is_the_marker_and_the_caller_got_the_value(self, calls):
        masked = next(c for c in calls if c["channels"] == MASKED_PAIR)
        assert masked["readings"][1] == {
            "channel": "ZZ:M:KEY:Secret",
            "value": {"credential": RULE_SITE},
        }
        back = next(c for c in calls if c["channels"] == ["ZZ:M:READ"])
        assert back["args"][1][0] == [21.0]

    def test_a_reading_keeps_the_class_and_the_shape_it_had(self):
        wave = typed(FIXTURE / "main/stubs/calls")[12]
        row = part(wave, "readings").elements[1][1]
        assert isinstance(row, record.Numeric)
        assert (row.cls, row.size) == ("double", (1, 3))

    def test_a_get_the_library_refused_has_no_reading(self, calls):
        refused = next(c for c in calls if c["channels"] == REFUSED_PAIR)
        assert (refused["outcome"], refused["readings"]) == ("raised", [])


class TestEntry:
    def test_a_put_through_a_generic_setter_carries_its_entry(self, calls):
        joined = [c for c in calls if c["entry"] != NO_ENTRY]
        assert [c["channels"] for c in joined] == [["ZZ:M:SET"]]
        assert joined[0]["entry"] == SETPV_ENTRY
        assert len(numbered(FIXTURE / "main/stubs/entries")) == 1


class TestMarker:
    def test_the_marks_equal_the_expected_list(self):
        assert numbered(FIXTURE / "main/stubs/marks") == MAIN_MARKS

    def test_a_marker_is_a_put_of_a_text_through_the_library(self, handed):
        assert [h for h in handed if is_marker(h)] == [
            {"name": "zzl_put", "args": ["ZZ:M:MARK", [m["text"]]], "outputs": [0.0]}
            for m in MAIN_MARKS
        ]

    def test_a_marker_is_no_call_of_the_session(self, calls):
        assert not [c for c in calls if "ZZ:M:MARK" in c["channels"]]

    def test_the_markers_stand_where_the_session_set_them(self, handed):
        order = ["mark" if is_marker(h) else h["name"] for h in handed]
        assert order[0] == "mark"
        assert order[order.index("zzl_fail") - 1] == "mark"


class TestPlacement:
    def test_the_main_session_found_each_recorder_in_front_of_the_library(self):
        places = numbered(FIXTURE / "main/stubs/places")
        assert places and all(p["shadowed"] == [] for p in places)
        assert not (FIXTURE / "main/stubs/stop.json").exists()

    def test_a_file_outside_the_library_stops_the_session(self):
        stop = plain(record.loads((FIXTURE / "shadow/stubs/stop.json").read_bytes()))
        assert stop == {
            "status": "shadowed",
            "site": f"{M}/lrc_shadow.m:4",
            "shadowed": [{"name": "zzl_put", "resolved": "<copy>/shadow/zzl_put.m"}],
        }

    def test_the_stopped_session_passed_no_call_on(self):
        assert not (FIXTURE / "shadow/stubs/calls").exists()
        assert not (FIXTURE / "shadow/library").exists()
        assert not (FIXTURE / "shadow/observe/end.json").exists()


class TestNoName:
    def test_the_recorders_name_nothing_of_the_facility(self):
        config = selftest_module().record_config()
        names = [i["name"] for i in config["link"]] + [config["marker"]["channel"]]
        code = []
        for file in sorted((PACKAGE / STUBS_DIR).rglob("*.m")):
            for line in file.read_text(encoding="utf-8").splitlines():
                code.append(line.split("%", 1)[0])
        found = [n for n in names if re.search(rf"\b{re.escape(n)}\b", "\n".join(code))]
        assert found == []


class TestStaleness:
    @pytest.fixture(scope="class")
    def sources(self) -> dict[str, str]:
        listed: dict[str, str] = {}
        for line in (FIXTURE / "sources.sha256").read_text(encoding="ascii").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
            assert match, f"sources.sha256 has a line that is not '<sha256>  <path>': {line!r}"
            listed[match.group(2)] = match.group(1)
        return listed

    def test_every_source_of_the_recorders_and_the_fixture_is_listed(self, sources):
        on_disk = {
            str(p.relative_to(PACKAGE))
            for root in (PACKAGE / STUBS_DIR, FIXTURE)
            for p in root.rglob("*")
            if p.suffix in {".m", ".py"} or p.parent.name == "inputs"
        }
        assert on_disk <= set(sources), STALE

    def test_each_listed_source_is_unchanged(self, sources):
        stale = []
        for path, digest in sources.items():
            file = PACKAGE / path
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                stale.append(path)
        assert not stale, f"{STALE}: {', '.join(stale)}"
