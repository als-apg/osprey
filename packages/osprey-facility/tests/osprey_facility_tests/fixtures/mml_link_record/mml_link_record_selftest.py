"""The link recorders' host self-test: two observed sessions on a synthetic library.

    python3 mml_link_record_selftest.py --harness H --wrapper W --sessions S --out OUT

H is the harness root (this package lies at H/osprey/packages/osprey-facility),
W the sandbox wrapper (``run_isolated.sh``), S its session folder root and OUT
a new folder for the result. Each case runs one session through the debugger
driver and the wrapper, with the recorders armed from ``inputs/``: the
recorded names and their kinds, the unit marker and the generic entry. The
link library is the folder ``copy/library``: plain functions that log what
they were handed (``out/library/NNNN.json``) and return fixed values.

- ``main``: two unit markers; a put that waits and one that does not, called
  from one line with one set of arguments; a put of a text and of an integer
  matrix; a call with two outputs and one whose value nobody asked for, each
  handed back to the caller; a put through a generic setter; a call the
  library refuses, caught by its caller; a call of a name that is passed on
  with no record. The session ends by itself.
- ``shadow``: a second file of a recorded name is put on the path, outside
  the library folder; the placement's check stops the session before any
  call is passed on.

OUT/<case>/ receives what the observer wrote (observe/), what the recorders
wrote (stubs/), what the library logged (library/) and the driver's result
(driver.json); OUT/selftest.txt the checks and OUT/sources.sha256 the SHA-256
of each source the fixture depends on. ``test_mml_link_record_fixture.py``
holds the records to the expected lists, without MATLAB. To refresh the
fixture, run ``deploy_harness.sh`` and then this script on the host, and copy
OUT/* into this folder.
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

#: Case -> (entry function, time limit in seconds).
CASES = {"main": ("lrc_main", 1800), "shadow": ("lrc_shadow", 1800)}

#: The exit status of each case: main ends ok, the placement stops the shadow session.
EXITS = {"main": 0, "shadow": 8}

#: What each session writes under its output folder.
PARTS = ("observe", "stubs", "library")


def quote(text: str) -> str:
    """A MATLAB char literal."""
    return "'" + text.replace("'", "''") + "'"


def names(path: Path) -> list[str]:
    """The rows of a list file, without its '#' header lines."""
    rows = path.read_text(encoding="utf-8").splitlines()
    return [r.strip() for r in rows if r.strip() and not r.startswith("#")]


def record_config() -> dict:
    """The recorders' configuration, from the synthetic inputs."""
    given = json.loads((FIXTURE / "inputs/record.json").read_text(encoding="utf-8"))
    entries = names(FIXTURE / "inputs/generic_entries.txt")
    return {
        "folder": "${MML_SESSION}/stubs",
        "out": "${MML_SESSION}/out/stubs",
        "link": given["link"],
        "library": str(FIXTURE / "copy/library"),
        "marker": given["marker"],
        "generic": sorted({str(PurePosixPath(e).parent) for e in entries}),
        "exit": True,
    }


def config(harness: Path, session: Path, case: str) -> dict:
    entry, limit = CASES[case]
    copy = FIXTURE / "copy"
    armed = json.dumps(record_config(), separators=(",", ":"))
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
            str(copy / "library"),
        ],
        "fallbacks": [],
        "record_points": [],
        "generic_entries": [
            {"file": e, "recorder": "mml_stub_entry"}
            for e in names(FIXTURE / "inputs/generic_entries.txt")
        ],
        "entry": f"mml_stub_arm({quote(armed)}); {entry}",
        "out": "${MML_SESSION}/out/observe",
        "mask": "",
        "time_limit": limit,
    }


def sources() -> list[Path]:
    files = sorted(STUBS.rglob("*.m"))
    files += sorted(OBSERVE.rglob("*.m")) + [OBSERVE / "mml_observe_driver.py"]
    files += sorted(RECORD.rglob("*.m"))
    files += sorted(
        p for p in FIXTURE.rglob("*") if p.suffix in {".m", ".py"} or p.parent.name == "inputs"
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
    for case in CASES:
        name = f"link-record-selftest-{stamp}-{case}"
        target = out / case
        target.mkdir()
        cfg = target / "config.json"
        cfg.write_text(json.dumps(config(harness, sessions / name, case), indent=1))
        subprocess.run(
            [
                sys.executable,
                str(OBSERVE / "mml_observe_driver.py"),
                "--config",
                str(cfg),
                "--result",
                str(target / "driver.json"),
                "--log",
                str(out / f"{case}.log"),
                "--",
                args.wrapper,
                "run",
                "--session",
                name,
            ],
            check=False,
        )
        cfg.unlink()
        for part in PARTS:
            written = sessions / name / "out" / part
            if written.is_dir():
                shutil.copytree(written, target / part)
        driver = json.loads((target / "driver.json").read_text())
        driver.pop("seconds", None)
        (target / "driver.json").write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
        checks.append((f"the {case} session ends by itself", not driver["timed_out"]))
        checks.append((f"the {case} session exits {EXITS[case]}", driver["exit"] == EXITS[case]))
        stopped = (target / "stubs/stop.json").is_file()
        ended = (target / "observe/end.json").is_file()
        if EXITS[case] == 0:
            checks.append((f"the {case} session ran to its end", ended and not stopped))
        else:
            checks.append((f"the placement stopped the {case} session", stopped and not ended))
    rows = []
    for file in sources():
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        rows.append(f"{digest}  {file.relative_to(PACKAGE)}")
    (out / "sources.sha256").write_text("\n".join(rows) + "\n")
    report = [
        "# The link recorders' self-test. Written by mml_link_record_selftest.py; do not edit."
    ]
    report += [f"{'pass' if ok else 'FAIL'} {name}" for name, ok in checks]
    failed = sum(not ok for _, ok in checks)
    report += [f"checks: {len(checks)}", f"failed: {failed}"]
    (out / "selftest.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
