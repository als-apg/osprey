"""The observer's host self-test: three observed sessions on synthetic functions.

    python3 mml_observe_selftest.py --harness H --wrapper W --sessions S --out OUT

H is the harness root (this package lies at H/osprey/packages/osprey-facility),
W the sandbox wrapper (``run_isolated.sh``), S its session folder root and OUT
a new folder for the result. Each case runs one session through the debugger
driver and the wrapper:

- ``main``: two caught errors in a loop, a nested try, an undefined function,
  errors raised in the generic folder and in a stub and caught in the machine
  folder, a stub that catches its own error, a fallback, a record point and a
  generic entry; the session ends by itself;
- ``uncaught``: an uncaught error; the session ends by itself;
- ``hang``: one caught error, then a loop the time limit ends.

OUT/<case>/ receives what the session wrote (hits/, recorder/, end.json) and
the driver's result (driver.json); OUT/selftest.txt the checks and
OUT/sources.sha256 the SHA-256 of each source the fixture depends on. The
recorded sites are held to the expected list by ``test_mml_observe_fixture.py``,
without MATLAB. To refresh the fixture, run ``deploy_harness.sh`` and then this
script on the host, and copy OUT/* into this folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent
PACKAGE = FIXTURE.parents[3]
MATLAB = PACKAGE / "src/osprey_facility/layers/mml/matlab"
OBSERVE = MATLAB / "observe"
RECORD = MATLAB / "record"

#: Case -> (entry, time limit in seconds).
CASES = {
    "main": ("obs_main", 1800),
    "uncaught": ("obs_uncaught", 1800),
    "hang": ("obs_hang", 420),
}


def config(harness: Path, entry: str, limit: int) -> dict:
    copy = FIXTURE / "copy"
    return {
        "copy": str(copy),
        "harness": str(harness),
        "stubs": [str(FIXTURE / "stubs")],
        "paths": [
            str(OBSERVE),
            str(RECORD),
            str(FIXTURE),
            str(copy / "machine"),
            str(copy / "generic"),
            str(FIXTURE / "stubs"),
        ],
        "fallbacks": [{"file": "machine/obs_fallback.m", "line": 4}],
        "record_points": [{"file": "machine/obs_record.m", "line": 4, "recorder": "obs_recorder"}],
        "generic_entries": [{"file": "generic/obs_gen_set.m", "recorder": "obs_recorder"}],
        "entry": entry,
        "out": "${MML_SESSION}/out/observe",
        "mask": str(FIXTURE / "mask.json"),
        "time_limit": limit,
    }


def sources() -> list[Path]:
    files = sorted(OBSERVE.rglob("*.m")) + [OBSERVE / "mml_observe_driver.py"]
    files += sorted(RECORD.rglob("*.m"))
    files += sorted(
        p for p in FIXTURE.rglob("*") if p.suffix in {".m", ".py"} or p.name == "mask.json"
    )
    return files


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("harness", "wrapper", "sessions", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    harness = Path(args.harness).resolve()
    out = Path(args.out)
    out.mkdir(parents=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    checks: list[tuple[str, bool]] = []
    for case, (entry, limit) in CASES.items():
        name = f"observe-selftest-{stamp}-{case}"
        target = out / case
        target.mkdir()
        cfg = target / "config.json"
        cfg.write_text(json.dumps(config(harness, entry, limit), indent=1))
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
        observed = Path(args.sessions).expanduser() / name / "out" / "observe"
        if observed.is_dir():
            shutil.copytree(observed, target, dirs_exist_ok=True)
        driver = json.loads((target / "driver.json").read_text())
        driver.pop("seconds", None)
        (target / "driver.json").write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
        ended = (target / "end.json").is_file()
        if case == "hang":
            checks.append(("the hang is ended by the time limit", driver["timed_out"]))
            checks.append(("the hang session wrote no end", not ended))
            checks.append(
                ("the hang session recorded its hit", (target / "hits/0001.json").is_file())
            )
        else:
            checks.append((f"the {case} session ends by itself", not driver["timed_out"] and ended))
            checks.append(
                (
                    f"the {case} session exits {0 if case == 'main' else 1}",
                    driver["exit"] == (0 if case == "main" else 1),
                )
            )
    rows = []
    for file in sources():
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        rows.append(f"{digest}  {file.relative_to(PACKAGE)}")
    (out / "sources.sha256").write_text("\n".join(rows) + "\n")
    report = ["# The observer self-test. Written by mml_observe_selftest.py; do not edit."]
    report += [f"{'pass' if ok else 'FAIL'} {name}" for name, ok in checks]
    failed = sum(not ok for _, ok in checks)
    report += [f"checks: {len(checks)}", f"failed: {failed}"]
    (out / "selftest.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
