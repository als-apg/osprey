"""The link and prompt stand-ins record writes, answer reads and prompts.

``fixtures/mml_stubs/`` holds what the stand-ins' host self-test
(``fixtures/mml_stubs/mml_stub_selftest.py``) wrote: two sessions on the
synthetic functions under ``copy/``, each run through the debugger driver and
the sandbox wrapper with the stand-ins armed from ``inputs/`` and
``mask.json``. ``<case>/stubs/`` holds what the stand-ins wrote (writes,
entries, faults, prompts, places, stop.json), ``<case>/observe/`` what the
observer wrote, and ``<case>/driver.json`` the driver's result.

These tests hold that fixture without MATLAB:

- a hand-written caller writes through a synthetic generic setter to the link,
  and each write carries its source site and the joined arguments of the
  outermost generic entry;
- reads return the read-back, the monitor partner or the condition's reading;
  a read with no value is a fault whose error the caller catches, and the
  observer attributes it to the caller;
- credential writes carry the marker, by channel rule and by the mask table;
- prompts are answered by call site; an unanswered one is a fault;
- a path change that the placement cannot undo stops the session;
- with ``default_readings: zero``, a read with no value returns a double zero
  in the caller's shape and is counted per channel and source site, after the
  read-back, partner and reading rules; without it the read stays a fault;
- readings replaced for a step are the only readings in force until the armed
  ones are put back, and the stand-ins' records are numbered on through it
  (held once the self-test has recorded that session);
- the answer kinds of the second stage (the second button, an item, a
  sequence over the calls of a site, a panel set by a wait, a stop pressed by
  a pass at its Nth call) answer as the configuration says, and an answer of
  no known kind is a fault (held once the self-test has recorded the kinds
  session; until then on the stand-ins' code and configuration);
- no stubbed name, entry or rule is written into the stand-ins' code;
- the sources the fixture was made from are the sources in this tree, or the
  fixture is stale and the self-test must be run again.
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

from osprey_facility.layers.mml import record

#: The fixture folder.
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_stubs"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

#: The stand-ins and the observer.
STUBS_DIR = "src/osprey_facility/layers/mml/matlab/stubs"
OBSERVE_DIR = "src/osprey_facility/layers/mml/matlab/observe"

#: The observer's entry frame at the bottom of every stack.
ENTRY = f"<harness>/osprey/packages/osprey-facility/{OBSERVE_DIR}/mml_observe_entry.m:26"

#: Where the stand-ins raise their errors.
LINK_RAISE = f"<harness>/osprey/packages/osprey-facility/{STUBS_DIR}/mml_stub_link.m:58"
PROMPT_RAISE = f"<harness>/osprey/packages/osprey-facility/{STUBS_DIR}/mml_stub_prompt.m:46"

#: The stand-in folder in the session.
STANDIN = "<session>/stubs"

M = "<copy>/machine"
G = "<copy>/generic"
L = "<copy>/generic/link"

SETSP = "generic_entry:generic/stb_setsp.m"
SETPV = "generic_entry:generic/stb_setpv.m"
RECORD_POINT = "record_point:machine/stb_main.m:5"

#: The synthetic secret and its sites: the mask table's and the channel rule's.
SECRET = "zz-stubs-" + "fake-58"
TABLE_SITE = {"$credential": "stubs-selftest-site"}
RULE_SITE = {"$credential": "stubs-selftest-rule"}

STALE = "fixture is stale, re-run the self-test"

NO_ENTRY = {"n": [0.0], "breakpoint": "", "site": "", "source": "", "inputs": {}}


def entry(n, breakpoint, site, source, inputs) -> dict[str, Any]:
    return {"n": [float(n)], "breakpoint": breakpoint, "site": site, "source": source,
            "inputs": inputs}  # fmt: skip


def setpv(caller: str, main_line: int) -> list[str]:
    """The stack of a write through stb_setpv called at CALLER."""
    return [f"{L}/stb_setpvonline.m:6", f"{G}/stb_setpv.m:6", caller, f"{M}/stb_main.m:{main_line}",
            ENTRY]  # fmt: skip


def write(link, channel, value, wait, site, stack, joined) -> dict[str, Any]:
    return {"link": link, "channel": channel, "value": value, "type": "double", "wait": wait,
            "site": site, "stack": stack, "entry": joined}  # fmt: skip


#: The generic entries of the main session, in order: what each records.
SETSP_INPUTS = {"channels": ["SYN01:SP", "SYN02:SP"], "values": [1.5, 2.5]}
ANSWERS = ["Proceed", [2.0], [], [0.0], ["2", "3"]]
MAIN_ENTRIES = [
    {"breakpoint": SETSP, "site": f"{G}/stb_setsp.m:3", "source": f"{M}/stb_write.m:3",
     "stack": [f"{G}/stb_setsp.m:3", f"{M}/stb_write.m:3", f"{M}/stb_main.m:5", ENTRY],
     "inputs": SETSP_INPUTS},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_write.m:3",
     "stack": [f"{G}/stb_setpv.m:3", f"{G}/stb_setsp.m:4", f"{M}/stb_write.m:3",
               f"{M}/stb_main.m:5", ENTRY],
     "inputs": {"channel": "SYN01:SP", "value": [1.5]}},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_write.m:3",
     "stack": [f"{G}/stb_setpv.m:3", f"{G}/stb_setsp.m:4", f"{M}/stb_write.m:3",
               f"{M}/stb_main.m:5", ENTRY],
     "inputs": {"channel": "SYN02:SP", "value": [2.5]}},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_write.m:4",
     "stack": [f"{G}/stb_setpv.m:3", f"{M}/stb_write.m:4", f"{M}/stb_main.m:5", ENTRY],
     "inputs": {"channel": "SYN:Mode", "value": "fast", "mode": "nowait"}},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_reads.m:7",
     "stack": [f"{G}/stb_setpv.m:3", f"{M}/stb_reads.m:7", f"{M}/stb_main.m:6", ENTRY],
     "inputs": {"channel": "SYN:Echo", "value": [1.5, 1.5, 2.5, 7.5]}},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_secret.m:3",
     "stack": [f"{G}/stb_setpv.m:3", f"{M}/stb_secret.m:3", f"{M}/stb_main.m:8", ENTRY],
     "inputs": {"channel": "SYN:Secret", "value": RULE_SITE}},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_secret.m:4",
     "stack": [f"{G}/stb_setpv.m:3", f"{M}/stb_secret.m:4", f"{M}/stb_main.m:8", ENTRY],
     "inputs": {"channel": "SYN:Note", "value": TABLE_SITE}},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_secret.m:5",
     "stack": [f"{G}/stb_setpv.m:3", f"{M}/stb_secret.m:5", f"{M}/stb_main.m:8", ENTRY],
     "inputs": {"channel": "SYN:Token", "value": TABLE_SITE}},
    {"breakpoint": SETPV, "site": f"{G}/stb_setpv.m:3", "source": f"{M}/stb_ask.m:7",
     "stack": [f"{G}/stb_setpv.m:3", f"{M}/stb_ask.m:7", f"{M}/stb_main.m:9", ENTRY],
     "inputs": {"channel": "SYN:Answers", "value": ANSWERS}},
]  # fmt: skip


def joined(n: int) -> dict[str, Any]:
    """The entry a write joins: the main session's entry N, as the write records it."""
    e = MAIN_ENTRIES[n - 1]
    return entry(n, e["breakpoint"], e["site"], e["source"], e["inputs"])


#: The writes of the main session, in order.
MAIN_WRITES = [
    write("lcaPut", "SYN01:SP", [1.5], "wait", f"{M}/stb_write.m:3",
          [f"{L}/stb_setpvonline.m:6", f"{G}/stb_setpv.m:6", f"{G}/stb_setsp.m:4",
           f"{M}/stb_write.m:3", f"{M}/stb_main.m:5", ENTRY], joined(1)),
    write("lcaPut", "SYN02:SP", [2.5], "wait", f"{M}/stb_write.m:3",
          [f"{L}/stb_setpvonline.m:6", f"{G}/stb_setpv.m:6", f"{G}/stb_setsp.m:4",
           f"{M}/stb_write.m:3", f"{M}/stb_main.m:5", ENTRY], joined(1)),
    write("lcaPutNoWait", "SYN:Mode", "fast", "nowait", f"{M}/stb_write.m:4",
          [f"{L}/stb_setpvonline.m:4", f"{G}/stb_setpv.m:6", f"{M}/stb_write.m:4",
           f"{M}/stb_main.m:5", ENTRY], joined(4)),
    write("lcaPut", "SYN:A", [10.0], "wait", f"{M}/stb_write.m:5",
          [f"{L}/stb_setpvonline.m:6", f"{M}/stb_write.m:5", f"{M}/stb_main.m:5", ENTRY],
          NO_ENTRY),
    write("lcaPut", "SYN:B", [20.0], "wait", f"{M}/stb_write.m:5",
          [f"{L}/stb_setpvonline.m:6", f"{M}/stb_write.m:5", f"{M}/stb_main.m:5", ENTRY],
          NO_ENTRY),
    write("lcaPut", "SYN:Echo", [1.5, 1.5, 2.5, 7.5], "wait", f"{M}/stb_reads.m:7",
          setpv(f"{M}/stb_reads.m:7", 6), joined(5)),
    write("lcaPut", "SYN:Secret", RULE_SITE, "wait", f"{M}/stb_secret.m:3",
          setpv(f"{M}/stb_secret.m:3", 8), joined(6)),
    write("lcaPut", "SYN:Note", TABLE_SITE, "wait", f"{M}/stb_secret.m:4",
          setpv(f"{M}/stb_secret.m:4", 8), joined(7)),
    write("lcaPut", "SYN:Token", TABLE_SITE, "wait", f"{M}/stb_secret.m:5",
          setpv(f"{M}/stb_secret.m:5", 8), joined(8)),
    write("lcaPut", "SYN:Answers", ANSWERS, "wait", f"{M}/stb_ask.m:7",
          setpv(f"{M}/stb_ask.m:7", 9), joined(9)),
]  # fmt: skip

#: The fault log of the main session.
MAIN_FAULTS = [
    {"kind": "read", "name": "lcaGet", "detail": "SYN:Unknown", "site": f"{M}/stb_catch.m:4",
     "stack": [f"{G}/stb_getpv.m:3", f"{M}/stb_catch.m:4", f"{M}/stb_main.m:7", ENTRY],
     "message": "no value to read for channel SYN:Unknown"},
    {"kind": "prompt", "name": "input", "detail": f"{M}/stb_unanswered.m:4",
     "site": f"{M}/stb_unanswered.m:4",
     "stack": [f"{M}/stb_unanswered.m:4", f"{M}/stb_main.m:10", ENTRY],
     "message": f"the prompt input at {M}/stb_unanswered.m:4 has no answer"},
    {"kind": "prompt", "name": "uiwait", "detail": f"{M}/stb_unanswered.m:8",
     "site": f"{M}/stb_unanswered.m:8",
     "stack": [f"{M}/stb_unanswered.m:8", f"{M}/stb_main.m:10", ENTRY],
     "message": f"the prompt uiwait at {M}/stb_unanswered.m:8 is not to be reached"},
]  # fmt: skip

#: The prompts the main session answered.
MAIN_PROMPTS = [
    {"name": "questdlg", "site": f"{M}/stb_ask.m:3", "answer": "first", "value": ["Proceed"]},
    {"name": "menu", "site": f"{M}/stb_ask.m:4", "answer": "value", "value": [[2.0]]},
    {"name": "listdlg", "site": f"{M}/stb_ask.m:5", "answer": "cancel", "value": [[], [0.0]]},
    {"name": "inputdlg", "site": f"{M}/stb_ask.m:6", "answer": "first", "value": [["2", "3"]]},
]

#: How many names each placement checks: four link entries, seven prompts and
#: the three functions the stand-ins and the recorders call.
CHECKED = [14.0]


def caught(site, catch, handler, identifier, message, stack) -> dict[str, Any]:
    return {"kind": "caught", "site": site, "catch": catch, "handler": handler, "class": "copy",
            "identifier": identifier, "message": message, "stack": stack, "breakpoint": "",
            "recorder": "", "recorder_error": ""}  # fmt: skip


def stop(kind, site, breakpoint, recorder, stack) -> dict[str, Any]:
    return {"kind": kind, "site": site, "catch": "", "handler": "", "class": "",
            "identifier": "", "message": "", "stack": stack, "breakpoint": breakpoint,
            "recorder": recorder, "recorder_error": ""}  # fmt: skip


def generic(n: int) -> dict[str, Any]:
    e = MAIN_ENTRIES[n - 1]
    return stop("generic_entry", e["site"], e["breakpoint"], "mml_stub_entry", e["stack"])


#: The observer's hits of the main session, in order.
MAIN_HITS = [
    stop("record_point", f"{M}/stb_main.m:5", RECORD_POINT, "mml_stub_place",
         [f"{M}/stb_main.m:5", ENTRY]),
    generic(1), generic(2), generic(3), generic(4), generic(5),
    caught(LINK_RAISE, f"{M}/stb_catch.m:4", f"{M}/stb_catch.m:3", "mml_stub:read",
           "no value to read for channel SYN:Unknown",
           [LINK_RAISE, f"{STANDIN}/lcaGet.m:3", f"{G}/stb_getpv.m:3", f"{M}/stb_catch.m:4",
            f"{M}/stb_main.m:7", ENTRY]),
    generic(6), generic(7), generic(8), generic(9),
    caught(PROMPT_RAISE, f"{M}/stb_unanswered.m:4", f"{M}/stb_unanswered.m:3", "mml_stub:prompt",
           f"the prompt input at {M}/stb_unanswered.m:4 has no answer",
           [PROMPT_RAISE, f"{STANDIN}/input.m:3", f"{M}/stb_unanswered.m:4",
            f"{M}/stb_main.m:10", ENTRY]),
    caught(PROMPT_RAISE, f"{M}/stb_unanswered.m:8", f"{M}/stb_unanswered.m:7", "mml_stub:prompt",
           f"the prompt uiwait at {M}/stb_unanswered.m:8 is not to be reached",
           [PROMPT_RAISE, f"{STANDIN}/uiwait.m:3", f"{M}/stb_unanswered.m:8",
            f"{M}/stb_main.m:10", ENTRY]),
]  # fmt: skip


def plain(value: record.Value) -> Any:
    """A record value as plain Python: text, lists, dicts and numbers."""
    if isinstance(value, record.Char):
        return "\n".join(value.rows)
    if isinstance(value, record.Cell):
        return [plain(v) for v in value.data]
    if isinstance(value, record.Struct):
        assert value.size == (1, 1), f"a struct of size {value.size}"
        return {name: plain(v) for name, v in zip(value.fields, value.elements[0], strict=True)}
    if isinstance(value, record.Numeric):
        return [float(x) for x in value.to_numpy().ravel(order="F")]
    if isinstance(value, record.Credential):
        return {"$credential": value.site}
    raise AssertionError(f"unexpected class in a stand-in record: {type(value).__name__}")


def load(path: Path) -> Any:
    data = path.read_bytes()
    assert record._is_canonical(data), f"{path.name} is not in the record's canonical form"
    return plain(record.loads(data))


def numbered(folder: Path) -> list[dict[str, Any]]:
    """The records NNNN.json of FOLDER in order, each without its number."""
    found = [load(f) for f in sorted(folder.glob("*.json"))]
    for n, item in enumerate(found, 1):
        assert item.pop("n") == [float(n)], f"{folder.name}: record {n} is numbered wrongly"
    return found


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def selftest_module():
    spec = importlib.util.spec_from_file_location(
        "mml_stub_selftest", FIXTURE / "mml_stub_selftest.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outputs() -> list[Path]:
    """Every file the self-test wrote."""
    return [
        p
        for case in ("main", "shadow", "defaults", "readings", "kinds", "roots")
        for p in (FIXTURE / case).rglob("*")
        if p.is_file()
    ] + [FIXTURE / "selftest.txt", FIXTURE / "sources.sha256"]


class TestWrites:
    def test_the_writes_equal_the_expected_list(self):
        assert numbered(FIXTURE / "main/stubs/writes") == MAIN_WRITES

    def test_each_generic_entry_records_its_inputs_stack_and_source(self):
        assert numbered(FIXTURE / "main/stubs/entries") == MAIN_ENTRIES

    def test_a_write_joins_the_outermost_entry_through_a_recursive_setter(self):
        writes = numbered(FIXTURE / "main/stubs/writes")
        assert [w["entry"]["breakpoint"] for w in writes[:2]] == [SETSP, SETSP]
        assert all(w["site"] == f"{M}/stb_write.m:3" for w in writes[:2])

    def test_a_write_outside_any_entry_joins_none(self):
        writes = numbered(FIXTURE / "main/stubs/writes")
        assert [w["entry"] for w in writes if w["channel"] in ("SYN:A", "SYN:B")] == [NO_ENTRY] * 2


class TestReads:
    def test_read_back_partners_and_reading_reach_the_echo_write(self):
        writes = {w["channel"]: w for w in numbered(FIXTURE / "main/stubs/writes")}
        # SYN01:SP read back; SYN01:AM and SYN02:AM through their set points'
        # devices (the monitor list is in the other order); SYN:Lifetime from
        # the condition's readings.
        assert writes["SYN:Echo"]["value"] == [1.5, 1.5, 2.5, 7.5]

    def test_a_read_with_no_value_is_a_fault_caught_by_its_caller(self):
        faults = numbered(FIXTURE / "main/stubs/faults")
        hits = numbered(FIXTURE / "main/observe/hits")
        assert faults[0] == MAIN_FAULTS[0]
        read = [h for h in hits if h["identifier"] == "mml_stub:read"]
        assert len(read) == 1
        assert (read[0]["site"], read[0]["catch"], read[0]["class"]) == (
            LINK_RAISE,
            f"{M}/stb_catch.m:4",
            "copy",
        )


class TestCredentials:
    def test_writes_to_rule_channels_carry_the_rule_marker(self):
        rules = load_json(FIXTURE / "inputs/stubs.json")["channel_rules"]
        writes = numbered(FIXTURE / "main/stubs/writes")
        ruled = [
            (w["channel"], w["value"])
            for w in writes
            for r in rules
            if fnmatch.fnmatchcase(w["channel"], r["channel"])
        ]
        assert ruled == [("SYN:Secret", {"$credential": rules[0]["site"]})]

    def test_writes_holding_the_secret_carry_the_table_marker(self):
        writes = {w["channel"]: w for w in numbered(FIXTURE / "main/stubs/writes")}
        assert writes["SYN:Note"]["value"] == TABLE_SITE
        assert writes["SYN:Token"]["value"] == TABLE_SITE

    def test_no_output_holds_the_secret_in_any_form(self):
        forms = [SECRET, base64.b64encode(SECRET.encode()).decode()[:20]]
        for path in outputs():
            text = path.read_text(encoding="utf-8")
            for form in forms:
                assert form not in text, f"{path.relative_to(FIXTURE)} holds the secret"


class TestPrompts:
    def test_answered_prompts_equal_the_expected_list(self):
        assert numbered(FIXTURE / "main/stubs/prompts") == MAIN_PROMPTS

    def test_unanswered_prompts_are_faults(self):
        assert numbered(FIXTURE / "main/stubs/faults")[1:] == MAIN_FAULTS[1:]


class TestTheMainSession:
    def test_the_observer_hits_equal_the_expected_list(self):
        assert numbered(FIXTURE / "main/observe/hits") == MAIN_HITS

    def test_the_session_ended_ok(self):
        end = load(FIXTURE / "main/observe/end.json")
        assert end["status"] == "ok"
        assert end["hits"] == [float(len(MAIN_HITS))]
        assert end["fired"] == sorted([SETPV, SETSP, RECORD_POINT])
        assert end["fired_count"] == [8.0, 1.0, 1.0]
        assert not (FIXTURE / "main/stubs/stop.json").exists()

    def test_the_placement_after_the_path_step_finds_every_stand_in(self):
        assert numbered(FIXTURE / "main/stubs/places") == [
            {"site": "", "names": CHECKED, "shadowed": []},
            {"site": f"{M}/stb_main.m:5", "names": CHECKED, "shadowed": []},
        ]


class TestTheShadowSession:
    def test_the_check_names_the_shadowing_file_and_stops(self):
        shadowed = [{"name": "lcaPut", "resolved": "<copy>/shadow/lcaPut.m"}]
        assert numbered(FIXTURE / "shadow/stubs/places") == [
            {"site": "", "names": CHECKED, "shadowed": []},
            {"site": f"{M}/stb_shadow.m:4", "names": CHECKED, "shadowed": shadowed},
        ]
        assert load(FIXTURE / "shadow/stubs/stop.json") == {
            "status": "shadowed",
            "site": f"{M}/stb_shadow.m:4",
            "shadowed": shadowed,
        }

    def test_nothing_ran_after_the_stop(self):
        assert not (FIXTURE / "shadow/stubs/writes").exists()
        assert not (FIXTURE / "shadow/observe/end.json").exists()
        driver = load_json(FIXTURE / "shadow/driver.json")
        assert (driver["exit"], driver["timed_out"]) == (8, False)


D = f"{M}/stb_defaults.m"


def defaulted(channel, type_, elements, line, count, last) -> dict[str, Any]:
    """A defaults record without its stack."""
    return {"link": "lcaGet", "channel": channel, "type": type_, "elements": [float(elements)],
            "site": f"{D}:{line}", "count": [float(count)], "last": [float(last)]}  # fmt: skip


class TestDefaultReadings:
    def test_the_rules_answer_before_the_default_and_the_default_is_zero(self):
        writes = {w["channel"]: w["value"] for w in numbered(FIXTURE / "defaults/stubs/writes")}
        # read-back 4.5, monitor partner 4.5, reading 7.5, three defaulted reads
        # of one channel (0), two channels of four elements (2x4, no non-zero),
        # one channel as text ('0').
        assert writes["SYN:Result"] == [4.5, 4.5, 7.5, 0.0, 0.0, 0.0, 2.0, 4.0, 0.0]
        assert writes["SYN:Text"] == "0"

    def test_each_defaulted_read_is_counted_per_channel_and_site(self):
        found = numbered(FIXTURE / "defaults/stubs/defaults")
        stacks = [d.pop("stack") for d in found]
        assert found == [
            defaulted("SYN:Unknown", "double", 0, 10, 3, 3),
            defaulted("SYN:D1", "", 4, 12, 1, 4),
            defaulted("SYN:D2", "", 4, 12, 1, 5),
            defaulted("SYN:T", "char", 0, 13, 1, 6),
        ]
        # The stack runs from the innermost frame (the generic getter for the
        # first) out through the calling site.
        assert [s[0] for s in stacks] == [f"{G}/stb_getpv.m:3", f"{D}:12", f"{D}:12", f"{D}:13"]
        assert all(d["site"] in s for d, s in zip(found, stacks, strict=True))

    def test_a_defaulted_read_is_no_fault_and_the_session_ends_ok(self):
        assert not (FIXTURE / "defaults/stubs/faults").exists()
        assert not list((FIXTURE / "defaults/stubs/defaults").glob("*.part"))
        assert load(FIXTURE / "defaults/observe/end.json")["status"] == "ok"
        driver = load_json(FIXTURE / "defaults/driver.json")
        assert (driver["exit"], driver["timed_out"]) == (0, False)

    def test_without_the_option_a_read_with_no_value_stays_a_fault(self):
        assert "default_readings" not in selftest_module().stub_config("main")
        assert selftest_module().stub_config("readings")["default_readings"] == "zero"
        assert selftest_module().stub_config("defaults")["default_readings"] == "zero"
        assert not (FIXTURE / "main/stubs/defaults").exists()


R = f"{M}/stb_readings.m"


class TestReplacedReadings:
    """The session that replaces the readings and puts them back. The fixture holds
    it from the self-test run that first recorded it on."""

    @pytest.fixture(autouse=True)
    def recorded(self):
        if not (FIXTURE / "readings").is_dir():
            pytest.skip("the readings session is not recorded yet: re-run the self-test")

    def test_a_read_returns_the_reading_in_force(self):
        writes = {w["channel"]: w["value"] for w in numbered(FIXTURE / "readings/stubs/writes")}
        assert writes["SYN:Result"] == [
            7.5,  # the armed reading
            9.5, 3.0, 4.5,  # the step's readings, and the read-back ahead of them
            2.0, 0.0,  # the second table whole: the armed channel has no reading
            7.5, 0.0, 4.5,  # the armed readings again; the monitor partner as before
        ]  # fmt: skip

    def test_the_records_are_numbered_on_through_the_changes(self):
        writes = numbered(FIXTURE / "readings/stubs/writes")
        assert [w["channel"] for w in writes] == ["SYN01:SP", "SYN:Result"]
        found = numbered(FIXTURE / "readings/stubs/defaults")
        assert [(d["channel"], d["site"], d["count"], d["last"]) for d in found] == [
            ("SYN:Lifetime", f"{R}:9", [1.0], [1.0]),
            ("SYN:Step", f"{R}:11", [1.0], [2.0]),
        ]

    def test_a_change_of_the_readings_writes_no_record_and_is_no_fault(self):
        assert not (FIXTURE / "readings/stubs/faults").exists()
        assert len(numbered(FIXTURE / "readings/stubs/places")) == 2
        assert load(FIXTURE / "readings/observe/end.json")["status"] == "ok"
        driver = load_json(FIXTURE / "readings/driver.json")
        assert (driver["exit"], driver["timed_out"]) == (0, False)


#: The last frame of the session with no observer: its entry file.
ROOTS_ENTRY = f"{M}/stb_roots.m:11"


class TestTheSessionWithNoObserver:
    def test_each_write_states_its_site_from_the_roots(self):
        chain = [f"{L}/stb_setpvonline.m:6", f"{G}/stb_setpv.m:6", f"{G}/stb_setsp.m:4"]
        assert numbered(FIXTURE / "roots/stubs/writes") == [
            write("lcaPut", "SYN01:SP", [1.5], "wait", f"{M}/stb_write.m:3",
                  [*chain, f"{M}/stb_write.m:3", ROOTS_ENTRY], NO_ENTRY),
            write("lcaPut", "SYN02:SP", [2.5], "wait", f"{M}/stb_write.m:3",
                  [*chain, f"{M}/stb_write.m:3", ROOTS_ENTRY], NO_ENTRY),
            write("lcaPutNoWait", "SYN:Mode", "fast", "nowait", f"{M}/stb_write.m:4",
                  [f"{L}/stb_setpvonline.m:4", f"{G}/stb_setpv.m:6", f"{M}/stb_write.m:4",
                   ROOTS_ENTRY], NO_ENTRY),
            write("lcaPut", "SYN:A", [10.0], "wait", f"{M}/stb_write.m:5",
                  [f"{L}/stb_setpvonline.m:6", f"{M}/stb_write.m:5", ROOTS_ENTRY], NO_ENTRY),
            write("lcaPut", "SYN:B", [20.0], "wait", f"{M}/stb_write.m:5",
                  [f"{L}/stb_setpvonline.m:6", f"{M}/stb_write.m:5", ROOTS_ENTRY], NO_ENTRY),
        ]  # fmt: skip

    def test_the_writes_are_those_of_the_observed_session_but_for_the_entry(self):
        """Same call, same site and chain; the observer's entry frame and the
        generic entry a write joins are what only an observed session has."""
        observed = numbered(FIXTURE / "main/stubs/writes")[:5]
        alone = numbered(FIXTURE / "roots/stubs/writes")
        for a, b in zip(alone, observed, strict=True):
            assert a["stack"][:-1] == b["stack"][:-2]
            assert {k: v for k, v in a.items() if k not in ("stack", "entry")} == {
                k: v for k, v in b.items() if k not in ("stack", "entry")
            }

    def test_the_placement_states_its_site_from_the_roots(self):
        assert numbered(FIXTURE / "roots/stubs/places") == [
            {"site": f"{M}/stb_roots.m:10", "names": [5.0], "shadowed": []}
        ]

    def test_no_site_is_a_whole_path(self):
        for folder in ("writes", "places"):
            for item in numbered(FIXTURE / "roots/stubs" / folder):
                sites = [item["site"], *item.get("stack", [])]
                assert all(site.startswith("<") for site in sites), sites

    def test_the_session_ended_by_itself_and_wrote_no_observer_record(self):
        session = load_json(FIXTURE / "roots/session.json")
        assert (session["exit"], session["timed_out"]) == (0, False)
        assert sorted(p.name for p in (FIXTURE / "roots").iterdir()) == ["session.json", "stubs"]
        assert sorted(p.name for p in (FIXTURE / "roots/stubs").iterdir()) == ["places", "writes"]


class TestTheSelfTest:
    def test_every_check_passed(self):
        lines = (FIXTURE / "selftest.txt").read_text(encoding="ascii").splitlines()
        failed = [line for line in lines if line.startswith("FAIL ")]
        passed = [line for line in lines if line.startswith("pass ")]
        assert failed == []
        assert "failed: 0" in lines
        assert f"checks: {len(passed)}" in lines
        # One check of the syntax session, three of each recording session and
        # three of the session with no observer.
        assert "pass every shipped file parses" in passed
        module = selftest_module()
        sessions = [*module.CASES, module.ROOTS_CASE]
        assert len(passed) == 1 + 3 * sum((FIXTURE / case).is_dir() for case in sessions)

    def test_the_fixture_names_no_host_path(self):
        text = "".join(p.read_text(encoding="utf-8") for p in outputs())
        assert not re.search(r"(^|[\s\"])/(home|Users|tmp|remote)/", text, re.M)


class TestTheConfiguration:
    def test_every_stubbed_name_gets_its_kind_or_a_fault(self):
        config = selftest_module().stub_config()
        assert config["link"] == [
            {"name": "lcaGet", "kind": "read"},
            {"name": "lcaPut", "kind": "write"},
            {"name": "lcaPutNoWait", "kind": "write_nowait"},
            {"name": "lcaSetMonitor", "kind": "fault"},
        ]
        assert [p["name"] for p in config["prompts"]] == [
            "questdlg", "inputdlg", "listdlg", "menu", "input", "uiwait", "keyboard"
        ]  # fmt: skip
        assert config["generic"] == ["generic"]

    def test_the_entry_arms_the_stand_ins_with_the_configuration(self):
        module = selftest_module()
        cfg = module.config(Path("/h"), Path("/s/name"), "main")
        assert cfg["stubs"][1] == "/s/name/stubs"
        arm, run = cfg["entry"].rsplit("; ", 1)
        assert run == "stb_main"
        text = arm.removeprefix("mml_stub_arm('").removesuffix("')").replace("''", "'")
        assert json.loads(text) == module.stub_config()

    def test_the_session_with_no_observer_arms_none(self):
        module = selftest_module()
        statement = module.roots_statement(Path("/h"))
        assert "mml_observe_arm" not in statement and "dbstop" not in statement
        assert statement.endswith(f"stb_roots('/h', '{FIXTURE / 'copy'}');")
        assert f"addpath('{PACKAGE / OBSERVE_DIR}');" in statement
        assert f"addpath('{PACKAGE / STUBS_DIR}');" in statement

    def test_the_session_with_no_observer_states_its_roots_to_the_stand_ins(self):
        entry = (FIXTURE / "copy/machine/stb_roots.m").read_text(encoding="utf-8")
        assert "config.roots = struct('copy', copy, 'harness', harness);" in entry
        assert "mml_observe" not in entry

    def test_the_arm_refuses_roots_before_it_sets_any(self):
        """Held on the source text alone: no session of the self-test hands
        roots with the observer armed, so the refusal itself has not run."""
        arm = (PACKAGE / STUBS_DIR / "mml_stub_arm.m").read_text(encoding="utf-8")
        code = arm[arm.index("given = option(config, 'roots');") :]
        asked = code.index("[~, armed] = mml_observe_roots();")
        refused = code.index("'roots is for a session that does not arm the observer")
        set_ = code.index("mml_observe_roots(struct('copy'")
        assert asked < code.index("if armed") < refused < set_
        assert code.count("mml_observe_roots(struct(") == 1

    def test_the_roots_are_made_by_one_piece_of_code(self):
        """The observer's arm and the stand-ins' arm hand their roots to one
        function, so a site has one form with and without the observer."""
        matlab = (PACKAGE / STUBS_DIR).parent
        makers = [
            f.name
            for f in sorted(matlab.rglob("*.m"))
            if "'token', '<copy>'" in f.read_text(encoding="utf-8")
        ]
        assert makers == ["mml_observe_roots.m"]
        for arm in ("observe/mml_observe_arm.m", "stubs/mml_stub_arm.m"):
            code = [
                line.split("%", 1)[0]
                for line in (matlab / arm).read_text(encoding="utf-8").splitlines()
            ]
            assert "mml_observe_roots(" in "\n".join(code), arm

    def test_the_stand_ins_name_nothing_of_the_facility(self):
        config = selftest_module().stub_config("kinds")
        names = [i["name"] for i in config["link"] + config["prompts"]]
        names += [a["answer"]["stop"]["control"] for a in config["answers"]
                  if isinstance(a["answer"], dict) and "stop" in a["answer"]]  # fmt: skip
        names += [tag for a in config["answers"]
                  if isinstance(a["answer"], dict) and "panel" in a["answer"]
                  for tag in a["answer"]["panel"]]  # fmt: skip
        names += [r["site"] for r in config["channel_rules"]]
        names += [e.rsplit("/", 1)[-1].removesuffix(".m")
                  for e in selftest_module().names(FIXTURE / "inputs/generic_entries.txt")]  # fmt: skip
        code = []
        for file in sorted((PACKAGE / STUBS_DIR).rglob("*.m")):
            for line in file.read_text(encoding="utf-8").splitlines():
                code.append(line.split("%", 1)[0])
        found = [n for n in names if re.search(rf"\b{re.escape(n)}\b", "\n".join(code))]
        assert found == []


K = f"{M}/stb_kinds.m"

#: The prompts the kinds session answered, in order.
KINDS_PROMPTS = [
    {"name": "questdlg", "site": f"{K}:3", "answer": "second", "value": ["Skip"]},
    {"name": "menu", "site": f"{K}:4", "answer": "item", "value": [[3.0]]},
    {"name": "listdlg", "site": f"{K}:5", "answer": "item", "value": [[2.0], [1.0]]},
    {"name": "questdlg", "site": f"{K}:8", "answer": "first", "value": ["Yes"], "call": [1.0]},
    {"name": "questdlg", "site": f"{K}:8", "answer": "second", "value": ["No"], "call": [2.0]},
    {"name": "questdlg", "site": f"{K}:8", "answer": "value", "value": ["Maybe"], "call": [3.0]},
    {"name": "uiwait", "site": f"{K}:14", "answer": "panel", "value": [],
     "controls": {"GainEdit": "2.5", "SpeedMenu": "fast", "RampBox": [1.0]}},
    {"name": "waitfor", "site": f"{K}:16", "answer": "panel", "value": [],
     "controls": {"GainEdit": "3"}},
    {"name": "pause", "site": f"{K}:24", "answer": "stop", "value": [], "call": [3.0],
     "control": "StopButton"},
]  # fmt: skip

#: The fault of the kinds session: the answer of no known kind, caught by its caller.
KINDS_FAULTS = [
    {"kind": "prompt", "name": "questdlg", "detail": f"{K}:30", "site": f"{K}:30",
     "stack": [f"{K}:30", ENTRY],
     "message": f"the prompt questdlg at {K}:30 has the answer bogus, which is no answer kind"},
]  # fmt: skip

#: The names the placement of the kinds session checks: four link entries, the
#: seven shared prompts, a wait and two passes more, and the three functions the
#: stand-ins and the recorders call.
CHECKED_KINDS = [17.0]

#: The answer kinds of the contract, beside the first ones.
NEW_KINDS = ("second", "item", "sequence", "panel", "stop")


def prompt_code() -> str:
    """The code of the prompt stand-in, without its comments."""
    text = (PACKAGE / STUBS_DIR / "mml_stub_prompt.m").read_text(encoding="utf-8")
    return "\n".join(line.split("%", 1)[0] for line in text.splitlines())


class TestTheAnswerKinds:
    """The answer kinds of the second stage, on the stand-ins' code and the
    self-test's configuration. What each kind does in MATLAB is held by the
    kinds session below, once the self-test has recorded it."""

    def test_the_kinds_session_is_configured_with_every_new_kind(self):
        config = selftest_module().stub_config("kinds")
        given = [a["answer"] for a in config["answers"]]
        named = {a if isinstance(a, str) else next(iter(a)) for a in given}
        assert set(NEW_KINDS) <= named
        kinds = {p["name"]: p["kind"] for p in config["prompts"]}
        assert kinds["waitfor"] == "wait"
        assert kinds["pause"] == kinds["drawnow"] == "pass"

    def test_only_the_kinds_session_has_the_kinds_inputs(self):
        module = selftest_module()
        assert module.KINDS == {"kinds"}
        for case in set(module.CASES) - module.KINDS:
            config = module.stub_config(case)
            assert [p["kind"] for p in config["prompts"]].count("pass") == 0
            assert not any("stb_kinds" in a["site"] for a in config["answers"])

    def test_every_new_kind_is_answered_in_the_prompt_stand_in(self):
        code = prompt_code()
        for kind in ("item", "panel"):
            assert f"case '{kind}'" in code, kind
        assert "case 'buttons:second'" in code and "case 'choice:second'" in code
        assert "{'sequence'}" in code
        assert "'stop'" in code and "after_passes" in code

    def test_an_answer_of_no_known_kind_is_a_fault(self):
        text = (PACKAGE / STUBS_DIR / "mml_stub_prompt.m").read_text(encoding="utf-8")
        code = "\n".join(s for s in text.splitlines() if not s.lstrip().startswith("%"))
        assert code.count("which is no answer kind") == 4
        assert "'has an answer of no known kind'" in code

    def test_a_pass_runs_the_built_in_function_after_the_quiet_is_given_back(self):
        lines = prompt_code().splitlines()
        builtin = lines.index("    [varargout{1:nargout}] = builtin(name, varargin{:});")
        assert lines.index("clear restore") < builtin

    def test_the_stand_in_raises_its_fault_where_the_fixture_says(self):
        line = int(PROMPT_RAISE.rsplit(":", 1)[1])
        text = (PACKAGE / STUBS_DIR / "mml_stub_prompt.m").read_text(encoding="utf-8")
        assert text.splitlines()[line - 1].strip().startswith("error(fault.identifier")

    def test_the_arm_refuses_a_prompt_of_no_known_kind(self):
        arm = (PACKAGE / STUBS_DIR / "mml_stub_arm.m").read_text(encoding="utf-8")
        assert "prompt_kinds(S.prompt);" in arm
        known = "{'buttons', 'fields', 'list', 'choice', 'text', 'wait', 'pass'}"
        assert known in arm
        assert "exist(names{k}, 'builtin') ~= 5" in arm

    def test_the_calls_of_a_site_are_counted_from_the_arm_on(self):
        arm = (PACKAGE / STUBS_DIR / "mml_stub_arm.m").read_text(encoding="utf-8")
        state = (PACKAGE / STUBS_DIR / "private/stubs_state.m").read_text(encoding="utf-8")
        made = "containers.Map('KeyType', 'char', 'ValueType', 'double')"
        assert f"S.visits = {made};" in arm
        assert f"'visits', {made}" in state


class TestTheKindsSession:
    """The session that gives the answer kinds of the second stage. The fixture
    holds it from the self-test run that first recorded it on."""

    @pytest.fixture(autouse=True)
    def recorded(self):
        if not (FIXTURE / "kinds").is_dir():
            pytest.skip("the kinds session is not recorded yet: re-run the self-test")

    def test_the_answered_prompts_equal_the_expected_list(self):
        assert numbered(FIXTURE / "kinds/stubs/prompts") == KINDS_PROMPTS

    def test_the_answer_of_no_known_kind_is_the_one_fault(self):
        assert numbered(FIXTURE / "kinds/stubs/faults") == KINDS_FAULTS

    def test_the_caller_got_what_each_answer_gives(self):
        writes = {w["channel"]: w["value"] for w in numbered(FIXTURE / "kinds/stubs/writes")}
        assert writes["SYN:Kinds"] == [
            "Skip", [3.0], [2.0], [1.0],  # second; the items of a choice and a list
            ["Yes", "No", "Maybe"],  # one answer per call at the site
            ["2.5", [2.0], [1.0]],  # the panel the figure's wait set
            "3",  # the panel the control's wait set
            [3.0],  # the loop stopped at its third pass
            "mml_stub:prompt",  # the fault its caller caught
        ]  # fmt: skip

    def test_the_session_ended_ok_and_placed_every_stand_in(self):
        end = load(FIXTURE / "kinds/observe/end.json")
        assert end["status"] == "ok"
        assert not (FIXTURE / "kinds/stubs/stop.json").exists()
        assert numbered(FIXTURE / "kinds/stubs/places") == [
            {"site": "", "names": CHECKED_KINDS, "shadowed": []},
            {"site": f"{K}:3", "names": CHECKED_KINDS, "shadowed": []},
        ]


class TestStaleness:
    @pytest.fixture(scope="class")
    def sources(self) -> dict[str, str]:
        listed: dict[str, str] = {}
        for line in (FIXTURE / "sources.sha256").read_text(encoding="ascii").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
            assert match, f"sources.sha256 has a line that is not '<sha256>  <path>': {line!r}"
            listed[match.group(2)] = match.group(1)
        return listed

    def test_every_source_of_the_stand_ins_and_the_fixture_is_listed(self, sources):
        on_disk = {
            str(p.relative_to(PACKAGE))
            for root in (PACKAGE / STUBS_DIR, FIXTURE)
            for p in root.rglob("*")
            if p.suffix in {".m", ".py"} or p.name == "mask.json" or p.parent.name == "inputs"
        }
        assert on_disk <= set(sources), STALE

    def test_each_listed_source_is_unchanged(self, sources):
        stale = []
        for path, digest in sources.items():
            file = PACKAGE / path
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                stale.append(path)
        assert not stale, f"{STALE}: {', '.join(stale)}"
