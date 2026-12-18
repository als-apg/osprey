"""The stand-ins' host self-test: five observed sessions on synthetic functions.

    python3 mml_stub_selftest.py --harness H --wrapper W --sessions S --out OUT

H is the harness root (this package lies at H/osprey/packages/osprey-facility),
W the sandbox wrapper (``run_isolated.sh``), S its session folder root and OUT
a new folder for the result. Each case runs one session through the debugger
driver and the wrapper, with the stand-ins armed from the synthetic inputs in
``inputs/`` (the link names, the generic entries, the kinds, channel rule,
readings, prompt answers and monitor partners) and ``mask.json``:

- ``main``: a path-setting step that puts a shadowing link entry first, undone
  by the placement at the record point after it; hand-written callers write
  through a synthetic generic setter (recursive) to the link, and around it;
  reads of a read-back, two monitor partners and a condition reading; a read
  with no value caught by its caller; credential writes masked by the channel
  rule, plainly and in base64 by the mask table; answered prompts; unanswered
  prompts caught by their caller. The session ends by itself.
- ``shadow``: a path-setting step that makes the folder of a shadowing link
  entry the current folder; the placement's check stops the session.
- ``defaults``: the stand-ins armed with ``default_readings: zero``; a
  read-back, a monitor partner and a condition reading still answer first,
  reads of channels with no value return a double zero in the caller's shape
  (one channel three times from one site, two channels of four elements, one
  channel as text) and are counted under ``stubs/defaults/``. The session
  ends by itself.
- ``readings``: the stand-ins armed with ``default_readings: zero``; the
  readings are replaced twice (``mml_stub_readings``, by a JSON text and by a
  struct) and then put back. A read returns the reading in force, a channel
  the table in force does not name reads as the default, a read-back and a
  monitor partner answer as before, and the writes and the defaults records
  are numbered on through the changes. The session ends by itself.
- ``kinds``: the stand-ins armed with the prompts and answers of
  ``inputs/kinds.json`` beside the shared ones: a wait stand-in more and two
  pass stand-ins (a step of a loop). The answers of the second stage are
  given: the second button, an item of a choice and of a list, a sequence
  over the calls of one site, a panel set by two waits (on a figure and on a
  control), a stop that presses the stop control of a loop at its third
  pass, and an answer of no known kind, a fault its caller catches. The
  session ends by itself.

OUT/<case>/ receives what the observer wrote (observe/), what the stand-ins
wrote (stubs/) and the driver's result (driver.json); OUT/selftest.txt the
checks and OUT/sources.sha256 the SHA-256 of each source the fixture depends
on. ``test_mml_stub_fixture.py`` holds the records to the expected lists,
without MATLAB. To refresh the fixture, run ``deploy_harness.sh`` and then this
script on the host, and copy OUT/* into this folder.

The first session parses every shipped .m file and runs none of them
(``mml_syntax_check``): OUT/syntax/driver.json and OUT/syntax.log. If a file
does not parse, the other sessions are not started and the self-test fails
with that one check.

The last session, ``roots``, does not arm the observer: it runs through the
wrapper alone (``-batch``), and its entry arms the stand-ins with the roots
in their configuration. OUT/roots/ receives what the stand-ins wrote
(stubs/) and the session's result (session.json); OUT/roots.log its output.
Its sites are held to the root-token form by the fixture test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

FIXTURE = Path(__file__).resolve().parent
PACKAGE = FIXTURE.parents[3]
MATLAB = PACKAGE / "src/osprey_facility/layers/mml/matlab"
OBSERVE = MATLAB / "observe"
RECORD = MATLAB / "record"
STUBS = MATLAB / "stubs"
CHECK = MATLAB / "check"

#: The time limit of the syntax session, in seconds.
SYNTAX_LIMIT = 900

#: The case with no observer: its entry function and its time limit in seconds.
ROOTS_CASE = "roots"
ROOTS_ENTRY = "stb_roots"
ROOTS_LIMIT = 900

#: Case -> (entry function, record point (file, line), time limit in seconds).
CASES = {
    "main": ("stb_main", ("machine/stb_main.m", 5), 1800),
    "shadow": ("stb_shadow", ("machine/stb_shadow.m", 4), 1800),
    "defaults": ("stb_defaults", ("machine/stb_defaults.m", 3), 1800),
    "readings": ("stb_readings", ("machine/stb_readings.m", 3), 1800),
    "kinds": ("stb_kinds", ("machine/stb_kinds.m", 3), 1800),
}

#: The exit status of each case: main ends ok, the shadow check stops its session.
EXITS = {"main": 0, "shadow": 8, "defaults": 0, "readings": 0, "kinds": 0}

#: The cases whose stand-ins return a default for a read with no value.
DEFAULTS = {"defaults", "readings"}

#: The cases armed with the prompts and answers of ``inputs/kinds.json`` too.
KINDS = {"kinds"}


def quote(text: str) -> str:
    """A MATLAB char literal."""
    return "'" + text.replace("'", "''") + "'"


def names(path: Path) -> list[str]:
    """The rows of a list file, without its '#' header lines."""
    rows = path.read_text(encoding="utf-8").splitlines()
    return [r.strip() for r in rows if r.strip() and not r.startswith("#")]


def stub_config(case: str = "main") -> dict:
    """The stand-ins' configuration of CASE, from the synthetic inputs."""
    given = json.loads((FIXTURE / "inputs/stubs.json").read_text(encoding="utf-8"))
    more = {"prompts": [], "answers": []}
    if case in KINDS:
        more = json.loads((FIXTURE / "inputs/kinds.json").read_text(encoding="utf-8"))
    kinds = given["link_kinds"]
    entries = names(FIXTURE / "inputs/generic_entries.txt")
    return {
        "folder": "${MML_SESSION}/stubs",
        "out": "${MML_SESSION}/out/stubs",
        "link": [
            {"name": n, "kind": kinds.get(n, "fault")}
            for n in names(FIXTURE / "inputs/stub_names.txt")
        ],
        "prompts": given["prompts"] + more["prompts"],
        "generic": sorted({str(PurePosixPath(e).parent) for e in entries}),
        "channel_rules": given["channel_rules"],
        "mask": str(FIXTURE / "mask.json"),
        "readings": given["readings"],
        "answers": given["answers"] + more["answers"],
        "partners": given["partners"],
        **({"default_readings": "zero"} if case in DEFAULTS else {}),
        "exit": True,
    }


def config(harness: Path, session: Path, case: str) -> dict:
    entry, (file, line), limit = CASES[case]
    copy = FIXTURE / "copy"
    stubs = json.dumps(stub_config(case), separators=(",", ":"))
    return {
        "copy": str(copy),
        "harness": str(harness),
        "stubs": [str(STUBS), str(session / "stubs")],
        "paths": [
            str(OBSERVE),
            str(RECORD),
            str(STUBS),
            str(copy / "machine"),
            str(copy / "generic"),
            str(copy / "generic" / "link"),
        ],
        "fallbacks": [],
        "record_points": [{"file": file, "line": line, "recorder": "mml_stub_place"}],
        "generic_entries": [
            {"file": e, "recorder": "mml_stub_entry"}
            for e in names(FIXTURE / "inputs/generic_entries.txt")
        ],
        "entry": f"mml_stub_arm({quote(stubs)}); {entry}",
        "out": "${MML_SESSION}/out/observe",
        "mask": str(FIXTURE / "mask.json"),
        "time_limit": limit,
    }


def roots_statement(harness: Path) -> str:
    """What MATLAB runs in the session with no observer.

    No driver, no breakpoint and no observer arm: the stand-ins are armed
    with the roots in their own configuration, by the entry function.
    """
    copy = FIXTURE / "copy"
    paths = [OBSERVE, RECORD, STUBS, copy / "machine", copy / "generic", copy / "generic" / "link"]
    lines = [f"addpath({quote(str(p))});" for p in paths]
    lines.append(f"{ROOTS_ENTRY}({quote(str(harness))}, {quote(str(copy))});")
    return " ".join(lines)


def roots_session(harness: Path, wrapper: str, name: str, log: Path) -> dict:
    """Run the session with no observer through the wrapper; its exit and whether it timed out."""
    command = [wrapper, "run", "--session", name, "--", "-batch", roots_statement(harness)]
    with log.open("w") as out:
        try:
            done = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=ROOTS_LIMIT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"exit": None, "time_limit": float(ROOTS_LIMIT), "timed_out": True}
    return {"exit": done.returncode, "time_limit": float(ROOTS_LIMIT), "timed_out": False}


def syntax_config(harness: Path) -> dict:
    """The session that parses every shipped .m file and runs none of them."""
    folders = [STUBS, OBSERVE, RECORD, CHECK, FIXTURE / "copy"]
    listed = ", ".join(quote(str(f)) for f in folders)
    return {
        "copy": str(FIXTURE / "copy"),
        "harness": str(harness),
        "paths": [str(OBSERVE), str(RECORD), str(CHECK)],
        "fallbacks": [],
        "record_points": [],
        "generic_entries": [],
        "entry": f"mml_syntax_check({{{listed}}})",
        "out": "${MML_SESSION}/out/observe",
        "mask": "",
        "time_limit": SYNTAX_LIMIT,
    }


def session(cfg_data: dict, target: Path, log: Path, wrapper: str, name: str) -> dict:
    """Run one session through the driver and the wrapper; the driver's result."""
    cfg = target / "config.json"
    cfg.write_text(json.dumps(cfg_data, indent=1))
    subprocess.run(
        [
            sys.executable,
            str(OBSERVE / "mml_observe_driver.py"),
            "--config",
            str(cfg),
            "--result",
            str(target / "driver.json"),
            "--log",
            str(log),
            "--",
            wrapper,
            "run",
            "--session",
            name,
        ],
        check=False,
    )
    cfg.unlink()
    driver = json.loads((target / "driver.json").read_text())
    driver.pop("seconds", None)
    (target / "driver.json").write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
    return driver


def sources() -> list[Path]:
    files = sorted(STUBS.rglob("*.m"))
    files += sorted(OBSERVE.rglob("*.m")) + [OBSERVE / "mml_observe_driver.py"]
    files += sorted(RECORD.rglob("*.m")) + sorted(CHECK.rglob("*.m"))
    files += sorted(
        p
        for p in FIXTURE.rglob("*")
        if p.suffix in {".m", ".py"} or p.name == "mask.json" or p.parent.name == "inputs"
    )
    return files


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("harness", "wrapper", "sessions", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    harness = Path(args.harness).resolve()
    sessions = Path(args.sessions).expanduser()
    out = Path(args.out)
    out.mkdir(parents=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    checks: list[tuple[str, bool]] = []
    # First, before any session records anything: every shipped file parses.
    syntax = out / "syntax"
    syntax.mkdir()
    parsed = session(
        syntax_config(harness),
        syntax,
        out / "syntax.log",
        args.wrapper,
        f"stubs-selftest-{stamp}-syntax",
    )
    checks.append(("every shipped file parses", parsed["exit"] == 0 and not parsed["timed_out"]))
    cases = CASES if checks[0][1] else {}
    for case in cases:
        name = f"stubs-selftest-{stamp}-{case}"
        target = out / case
        target.mkdir()
        driver = session(
            config(harness, sessions / name, case),
            target,
            out / f"{case}.log",
            args.wrapper,
            name,
        )
        for part in ("observe", "stubs"):
            written = sessions / name / "out" / part
            if written.is_dir():
                shutil.copytree(written, target / part)
        checks.append((f"the {case} session ends by itself", not driver["timed_out"]))
        checks.append((f"the {case} session exits {EXITS[case]}", driver["exit"] == EXITS[case]))
        stopped = (target / "stubs/stop.json").is_file()
        ended = (target / "observe/end.json").is_file()
        if EXITS[case] == 0:
            checks.append((f"the {case} session ran to its end", ended and not stopped))
        else:
            checks.append(("the shadow check stopped its session", stopped and not ended))
    if cases:
        # Last: the session that does not arm the observer.
        name = f"stubs-selftest-{stamp}-{ROOTS_CASE}"
        target = out / ROOTS_CASE
        target.mkdir()
        result = roots_session(harness, args.wrapper, name, out / f"{ROOTS_CASE}.log")
        (target / "session.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        written = sessions / name / "out" / "stubs"
        if written.is_dir():
            shutil.copytree(written, target / "stubs")
        checks.append((f"the {ROOTS_CASE} session ends by itself", not result["timed_out"]))
        checks.append((f"the {ROOTS_CASE} session exits 0", result["exit"] == 0))
        wrote = (target / "stubs/writes/0001.json").is_file()
        stopped = (target / "stubs/stop.json").is_file()
        checks.append((f"the {ROOTS_CASE} session wrote its records", wrote and not stopped))
    rows = []
    for file in sources():
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        rows.append(f"{digest}  {file.relative_to(PACKAGE)}")
    (out / "sources.sha256").write_text("\n".join(rows) + "\n")
    report = ["# The stand-ins' self-test. Written by mml_stub_selftest.py; do not edit."]
    report += [f"{'pass' if ok else 'FAIL'} {name}" for name, ok in checks]
    failed = sum(not ok for _, ok in checks)
    report += [f"checks: {len(checks)}", f"failed: {failed}"]
    (out / "selftest.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
