"""The debugger driver observes caught errors, fallbacks and record points.

``fixtures/mml_observe/`` holds what the observer's host self-test
(``fixtures/mml_observe/mml_observe_selftest.py``) wrote: three sessions on the
synthetic functions under ``copy/`` and ``stubs/``, each run through the driver
and the sandbox wrapper. ``<case>/hits/`` holds one record per hit,
``<case>/end.json`` how the session ended, ``<case>/recorder/`` what the
self-test's recorder was handed, and ``<case>/driver.json`` the driver's result.

These tests hold that fixture without MATLAB:

- the recorded hits, and their sites, equal the expected list exactly;
- the uncaught session ends by itself, and the hung one by the time limit;
- the composed stdin is in the contract's order;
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
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mml_observe"

#: The package root, which the paths in ``sources.sha256`` are relative to.
PACKAGE = Path(__file__).resolve().parents[2]

#: The observer.
OBSERVE_DIR = "src/osprey_facility/layers/mml/matlab/observe"

#: The fixture's folder in the deployed harness, as a site.
HARNESS_FIXTURE = (
    "<harness>/osprey/packages/osprey-facility/tests/osprey_facility_tests/fixtures/mml_observe"
)

#: The observer's entry frame at the bottom of every stack.
ENTRY = f"<harness>/osprey/packages/osprey-facility/{OBSERVE_DIR}/mml_observe_entry.m:26"

M = "<copy>/machine"
G = "<copy>/generic"
STUBS = f"{HARNESS_FIXTURE}/stubs"

FALLBACK = "fallback:machine/obs_fallback.m:4"
RECORD_POINT = "record_point:machine/obs_record.m:4"
GENERIC_ENTRY = "generic_entry:generic/obs_gen_set.m"

STALE = "fixture is stale, re-run the self-test"


def caught(site, catch, handler, cls, identifier, message, stack) -> dict[str, Any]:
    return {
        "kind": "caught",
        "site": site,
        "catch": catch,
        "handler": handler,
        "class": cls,
        "identifier": identifier,
        "message": message,
        "stack": [*stack, ENTRY],
        "breakpoint": "",
        "recorder": "",
        "recorder_error": "",
    }


def stop(kind, site, breakpoint, recorder, stack) -> dict[str, Any]:
    return {
        "kind": kind,
        "site": site,
        "catch": "",
        "handler": "",
        "class": "",
        "identifier": "",
        "message": "",
        "stack": [*stack, ENTRY],
        "breakpoint": breakpoint,
        "recorder": recorder,
        "recorder_error": "",
    }


#: The main session's hits, in order. The undefined function's message is
#: MATLAB's own, so it is held by what it names (see the test).
UNDEFINED = "<MATLAB's message>"
MAIN_HITS = [
    caught(f"{M}/obs_loop.m:6", f"{M}/obs_loop.m:6", f"{M}/obs_loop.m:5", "copy",
           "obs:loop", "first pass", [f"{M}/obs_loop.m:6", f"{M}/obs_main.m:3"]),
    caught(f"{M}/obs_loop.m:6", f"{M}/obs_loop.m:6", f"{M}/obs_loop.m:5", "copy",
           "obs:loop", "key <credential:observe-selftest-site> in the message",
           [f"{M}/obs_loop.m:6", f"{M}/obs_main.m:3"]),
    caught(f"{M}/obs_nested.m:6", f"{M}/obs_nested.m:6", f"{M}/obs_nested.m:5", "copy",
           "obs:inner", "inner", [f"{M}/obs_nested.m:6", f"{M}/obs_main.m:4"]),
    caught(f"{M}/obs_nested.m:8", f"{M}/obs_nested.m:8", f"{M}/obs_nested.m:4", "copy",
           "obs:outer", "outer", [f"{M}/obs_nested.m:8", f"{M}/obs_main.m:4"]),
    caught(f"{M}/obs_undefined.m:4", f"{M}/obs_undefined.m:4", f"{M}/obs_undefined.m:3", "copy",
           "MATLAB:UndefinedFunction", UNDEFINED,
           [f"{M}/obs_undefined.m:4", f"{M}/obs_main.m:5"]),
    caught(f"{G}/obs_gen_raise.m:3", f"{M}/obs_catch_generic.m:4", f"{M}/obs_catch_generic.m:3",
           "copy", "obs:generic", "raised in the generic folder",
           [f"{G}/obs_gen_raise.m:3", f"{M}/obs_catch_generic.m:4", f"{M}/obs_main.m:6"]),
    caught(f"{STUBS}/obs_stub_raise.m:3", f"{M}/obs_catch_stub.m:4", f"{M}/obs_catch_stub.m:3",
           "copy", "obs:stub", "raised in a stub",
           [f"{STUBS}/obs_stub_raise.m:3", f"{M}/obs_catch_stub.m:4", f"{M}/obs_main.m:7"]),
    caught(f"{STUBS}/obs_stub_catch.m:4", f"{STUBS}/obs_stub_catch.m:4", f"{STUBS}/obs_stub_catch.m:3",
           "stubs", "obs:stubown", "raised and caught in a stub",
           [f"{STUBS}/obs_stub_catch.m:4", f"{M}/obs_stub_catches.m:3", f"{M}/obs_main.m:8"]),
    stop("fallback", f"{M}/obs_fallback.m:4", FALLBACK, "",
         [f"{M}/obs_fallback.m:4", f"{M}/obs_main.m:9"]),
    stop("record_point", f"{M}/obs_record.m:4", RECORD_POINT, "obs_recorder",
         [f"{M}/obs_record.m:4", f"{M}/obs_main.m:10"]),
    stop("generic_entry", f"{G}/obs_gen_set.m:3", GENERIC_ENTRY, "obs_recorder",
         [f"{G}/obs_gen_set.m:3", f"{M}/obs_main.m:11"]),
]  # fmt: skip

#: The error record the recorder makes of a writer refusal whose path holds the
#: mask's literal: the literal is masked in place, the class and path are kept.
MASKED_PATH = ".outputs{1}('<credential:observe-selftest-site>')"
REFUSAL = {
    "identifier": "mml_record:class",
    "message": f"class matlab.ui.Figure at {MASKED_PATH} is not a class of the typed record",
    "class": "matlab.ui.Figure",
    "path": MASKED_PATH,
}

#: What the recorder was handed: breakpoint, kind, site, the frame's variables;
#: and the error record it made.
MAIN_RECORDER = [
    {"breakpoint": RECORD_POINT, "kind": "record_point", "site": f"{M}/obs_record.m:4",
     "workspace": ["mode"], "error": REFUSAL},
    {"breakpoint": GENERIC_ENTRY, "kind": "generic_entry", "site": f"{G}/obs_gen_set.m:3",
     "workspace": ["a", "b"], "error": REFUSAL},
]  # fmt: skip

NO_UNCAUGHT = {"site": "", "identifier": "", "message": "", "stack": []}

HANG_HITS = [
    caught(f"{M}/obs_hang.m:4", f"{M}/obs_hang.m:4", f"{M}/obs_hang.m:3", "copy",
           "obs:before", "before the hang", [f"{M}/obs_hang.m:4"]),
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
    raise AssertionError(f"unexpected class in an observer record: {type(value).__name__}")


def load(path: Path) -> Any:
    data = path.read_bytes()
    assert record._is_canonical(data), f"{path.name} is not in the record's canonical form"
    return plain(record.loads(data))


def hits(case: str) -> list[dict[str, Any]]:
    files = sorted((FIXTURE / case / "hits").glob("*.json"))
    found = [load(f) for f in files]
    for n, hit in enumerate(found, 1):
        assert hit.pop("n") == [float(n)], f"{case}: hit {n} is numbered wrongly"
    return found


def driver_module():
    spec = importlib.util.spec_from_file_location(
        "mml_observe_driver", PACKAGE / OBSERVE_DIR / "mml_observe_driver.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTheMainSession:
    def test_the_recorded_hits_equal_the_expected_list(self):
        found = hits("main")
        undefined = found[4]["message"] if len(found) > 4 else ""
        if isinstance(undefined, str) and "obs_no_such_function" in undefined:
            found[4]["message"] = UNDEFINED
        assert found == MAIN_HITS

    def test_the_recorder_was_handed_the_frame(self):
        files = sorted((FIXTURE / "main" / "recorder").glob("*.json"))
        assert [load(f) for f in files] == MAIN_RECORDER

    def test_the_session_ended_ok_with_every_breakpoint_fired(self):
        end = load(FIXTURE / "main" / "end.json")
        assert end["status"] == "ok"
        assert end["uncaught"] == NO_UNCAUGHT
        assert end["hits"] == [float(len(MAIN_HITS))]
        assert end["fired"] == sorted([FALLBACK, RECORD_POINT, GENERIC_ENTRY])
        assert end["fired_count"] == [1.0, 1.0, 1.0]
        assert end["missing"] == []
        assert re.search(r"\(R\d{4}[ab]\)", end["matlab"])

    def test_the_fallback_and_handler_sets_are_apart(self):
        found = hits("main")
        handlers = {h["handler"] for h in found if h["kind"] == "caught" and h["class"] == "copy"}
        fallbacks = {h["site"] for h in found if h["kind"] == "fallback"}
        recorded = {h["site"] for h in found if h["kind"] in ("record_point", "generic_entry")}
        assert fallbacks == {f"{M}/obs_fallback.m:4"}
        assert not handlers & (fallbacks | recorded)


class TestTheUncaughtSession:
    def test_it_ends_by_itself_and_records_the_error(self):
        assert hits("uncaught") == []
        end = load(FIXTURE / "uncaught" / "end.json")
        assert end["status"] == "uncaught"
        assert end["uncaught"] == {
            "site": f"{M}/obs_uncaught.m:3",
            "identifier": "obs:uncaught",
            "message": "nobody catches this",
            "stack": [f"{M}/obs_uncaught.m:3", ENTRY],
        }
        assert end["missing"] == [RECORD_POINT]
        driver = load_json(FIXTURE / "uncaught" / "driver.json")
        assert driver["timed_out"] is False
        assert driver["exit"] == 1


class TestTheHungSession:
    def test_the_time_limit_ends_it(self):
        driver = load_json(FIXTURE / "hang" / "driver.json")
        assert driver["timed_out"] is True
        assert not (FIXTURE / "hang" / "end.json").exists()

    def test_the_hits_before_the_hang_are_kept(self):
        assert hits("hang") == HANG_HITS


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class TestTheSelfTest:
    def test_every_check_passed(self):
        lines = (FIXTURE / "selftest.txt").read_text(encoding="ascii").splitlines()
        failed = [line for line in lines if line.startswith("FAIL ")]
        passed = [line for line in lines if line.startswith("pass ")]
        assert failed == []
        assert "failed: 0" in lines
        assert f"checks: {len(passed)}" in lines
        assert len(passed) == 7

    def test_the_fixture_names_no_host_path(self):
        text = "".join(
            p.read_text(encoding="utf-8")
            for p in FIXTURE.rglob("*")
            if p.is_file() and p.suffix in {".json", ".txt", ".sha256"}
        )
        assert not re.search(r"(^|[\s\"])/(home|Users|tmp|remote)/", text, re.M)


class TestTheDriver:
    CONFIG = {
        "copy": "/c",
        "harness": "/h",
        "stubs": ["/h/s"],
        "paths": ["/h/observe", "/h/record"],
        "fallbacks": [{"file": "m/f.m", "line": 4}],
        "record_points": [{"file": "m/r.m", "line": 9, "recorder": "rec"}],
        "generic_entries": [{"file": "/abs/g/s.m", "recorder": "gen"}],
        "entry": "start('it''s')",
        "out": "${MML_SESSION}/out/observe",
        "mask": "",
    }

    def test_the_stdin_is_in_the_contracts_order(self):
        lines = driver_module().compose(self.CONFIG)
        assert lines[:6] == [
            "addpath('/h/observe');",
            "addpath('/h/record');",
            "dbstop('if', 'caught error');",
            "dbstop('in', '/c/m/f.m', 'at', '4');",
            "dbstop('in', '/c/m/r.m', 'at', '9');",
            "dbstop('in', '/abs/g/s.m');",
        ]
        assert lines[6].startswith("mml_observe_arm('{")
        assert lines[7] == "mml_observe_entry('start(''it''''s'')');"
        assert len(lines) == 8

    def test_the_arm_line_names_every_breakpoint(self):
        bps = driver_module().breakpoints(self.CONFIG)
        assert [(b["id"], b["kind"], b["file"], b["line"], b["recorder"]) for b in bps] == [
            ("fallback:m/f.m:4", "fallback", "/c/m/f.m", 4, ""),
            ("record_point:m/r.m:9", "record_point", "/c/m/r.m", 9, "rec"),
            ("generic_entry:/abs/g/s.m", "generic_entry", "/abs/g/s.m", 0, "gen"),
        ]

    def test_a_breakpoint_listed_twice_is_refused(self):
        config = dict(self.CONFIG, fallbacks=[{"file": "m/f.m", "line": 4}] * 2)
        with pytest.raises(SystemExit):
            driver_module().breakpoints(config)

    def test_the_hit_line_steps_onto_a_catch_and_otherwise_continues(self):
        assert driver_module().HIT_LINE == "if mml_observe_hit(), dbstep, else, dbcont, end"


class TestStaleness:
    @pytest.fixture(scope="class")
    def sources(self) -> dict[str, str]:
        listed: dict[str, str] = {}
        for line in (FIXTURE / "sources.sha256").read_text(encoding="ascii").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
            assert match, f"sources.sha256 has a line that is not '<sha256>  <path>': {line!r}"
            listed[match.group(2)] = match.group(1)
        return listed

    def test_every_source_of_the_observer_and_the_fixture_is_listed(self, sources):
        on_disk = {
            str(p.relative_to(PACKAGE))
            for root in (PACKAGE / OBSERVE_DIR, FIXTURE)
            for p in root.rglob("*")
            if p.suffix in {".m", ".py"} or p.name == "mask.json"
        }
        assert on_disk <= set(sources), STALE

    def test_each_listed_source_is_unchanged(self, sources):
        stale = []
        for path, digest in sources.items():
            file = PACKAGE / path
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                stale.append(path)
        assert not stale, f"{STALE}: {', '.join(stale)}"
