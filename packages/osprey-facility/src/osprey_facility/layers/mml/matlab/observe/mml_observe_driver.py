"""The debugger driver: run one observed MATLAB session through a piped stdin.

    python3 mml_observe_driver.py --config CONFIG --result RESULT [--log LOG]
        [--time-limit SECONDS] [--kill NAME ...] -- COMMAND ...

COMMAND starts MATLAB under ``-nodesktop`` (never ``-batch``: ``dbstop if caught
error`` hangs under ``-batch``) and passes this process's stdin to it, for
example the sandbox wrapper. The driver writes to MATLAB's stdin, in this order:

1. ``addpath`` of each folder of ``paths`` (the observer's and the writer's
   folders first);
2. the breakpoints: ``dbstop if caught error``, then ``dbstop in <file> at
   <line>`` for each fallback, each record point and each generic entry;
3. the check line, ``mml_observe_arm(<json>)``, which refuses the session unless
   ``dbstatus`` shows every breakpoint armed at its file and line;
4. the entry, wrapped: ``mml_observe_entry(<entry>)``;
5. an unbounded stream of the hit line, ``if mml_observe_hit(), dbstep, else,
   dbcont, end``. At each ``K>>`` stop MATLAB reads one. A caught-error stop is
   at the raising line, before the error is readable, so there the hit steps
   once onto the catch and reads the error at the next stop.

CONFIG is a JSON object. Everything that names the facility is in it:

- ``copy``: the copy root; ``harness``: the harness root; ``stubs``: the stub
  folders; ``paths``: the folders to add to the path, in order;
- ``fallbacks``, ``record_points``, ``generic_entries``: lists of objects with
  ``file`` (relative to ``copy``, or absolute), ``line`` (a generic entry may
  leave it out: the file's first executable line) and, for record points and
  generic entries, ``recorder``, the function the hit calls;
- ``entry``: the MATLAB statement the session runs;
- ``out``: the output folder, as MATLAB sees it (``${MML_SESSION}/out/observe``);
- ``mask``: the mask table's path, or empty;
- ``time_limit``: seconds (``--time-limit`` overrides it).

When the session runs past its time limit, the driver kills the processes below
COMMAND whose name is one of ``--kill`` (default ``MATLAB``), so COMMAND itself
can finish (a wrapper still audits), and then COMMAND after a grace period.
MATLAB's helper processes that outlive MATLAB are killed shortly after it exits.
A session that hit its time limit is no valid run. RESULT receives
``{"exit": <COMMAND's exit status>, "time_limit": <seconds>, "timed_out": <bool>}``.

The driver uses the standard library only, so it runs on a host without the
package installed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import PurePosixPath

#: The line MATLAB reads at each stop.
HIT_LINE = "if mml_observe_hit(), dbstep, else, dbcont, end"

#: The breakpoint kinds, in the order the driver sets them.
KINDS = (
    ("fallbacks", "fallback"),
    ("record_points", "record_point"),
    ("generic_entries", "generic_entry"),
)

#: Seconds COMMAND gets to finish after its MATLAB was killed.
GRACE = 600

#: MATLAB's helper processes, which outlive MATLAB and keep a tracing wrapper
#: waiting; the driver kills them LINGER seconds after MATLAB has exited.
LINGERING = ("MathWorksServiceHost",)
LINGER = 20


def quote(text: str) -> str:
    """A MATLAB char literal."""
    return "'" + str(text).replace("'", "''") + "'"


def breakpoints(config: dict) -> list[dict]:
    """The breakpoints of CONFIG, files made absolute under the copy root."""
    copy = PurePosixPath(config["copy"])
    out = []
    for key, kind in KINDS:
        for item in config.get(key) or []:
            path = PurePosixPath(item["file"])
            name = str(path)
            file = str(path if path.is_absolute() else copy / path)
            line = int(item.get("line") or 0)
            recorder = "" if kind == "fallback" else str(item.get("recorder") or "")
            ident = f"{kind}:{name}" + (f":{line}" if line else "")
            out.append(
                {"id": ident, "kind": kind, "file": file, "line": line, "recorder": recorder}
            )
    ids = [b["id"] for b in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("mml_observe_driver: a breakpoint is listed twice")
    return out


def compose(config: dict) -> list[str]:
    """The lines before the hit-line stream, in order."""
    lines = [f"addpath({quote(p)});" for p in config.get("paths") or []]
    lines.append("dbstop('if', 'caught error');")
    bps = breakpoints(config)
    for b in bps:
        if b["line"]:
            lines.append(f"dbstop('in', {quote(b['file'])}, 'at', '{b['line']}');")
        else:
            lines.append(f"dbstop('in', {quote(b['file'])});")
    stubs = config.get("stubs") or []
    arm = {
        "copy": config["copy"],
        "harness": config["harness"],
        "stubs": list(stubs),
        "out": config["out"],
        "mask": config.get("mask") or "",
        "exit": True,
        "breakpoints": bps,
    }
    lines.append(f"mml_observe_arm({quote(json.dumps(arm, separators=(',', ':')))});")
    lines.append(f"mml_observe_entry({quote(config['entry'])});")
    return lines


def descendants(root: int) -> list[tuple[int, str]]:
    """The processes below ROOT: (pid, name), deepest last."""
    listing = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,args="], capture_output=True, text=True, check=False
    ).stdout
    children: dict[int, list[tuple[int, str]]] = {}
    for row in listing.splitlines():
        parts = row.split(None, 2)
        if len(parts) == 3:
            argv0 = parts[2].split()[0] if parts[2].split() else ""
            children.setdefault(int(parts[1]), []).append((int(parts[0]), argv0))
    found, todo = [], [root]
    while todo:
        for pid, name in children.get(todo.pop(0), []):
            found.append((pid, name))
            todo.append(pid)
    return found


def kill_session(proc: subprocess.Popen, names: list[str]) -> None:
    """Kill the session's MATLAB, then COMMAND if it does not finish."""
    below = descendants(proc.pid)
    targets = [pid for pid, name in below if os.path.basename(name) in names]
    if not targets:
        targets = [pid for pid, _ in reversed(below)]
    for pid in targets:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    # MATLAB's helpers outlive it and keep a tracing COMMAND waiting; without
    # them gone COMMAND runs into the grace period, is killed itself, and
    # leaves its own children (and any lock they hold) behind.
    deadline = time.monotonic() + GRACE
    while proc.poll() is None and time.monotonic() < deadline:
        kill_lingering(proc)
        time.sleep(2)
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def kill_lingering(proc: subprocess.Popen) -> None:
    """Kill MATLAB's helper processes below COMMAND."""
    for pid, name in descendants(proc.pid):
        if os.path.basename(name).startswith(LINGERING):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def feed(proc: subprocess.Popen, lines: list[str]) -> None:
    """Write the composed lines, then the hit line for as long as MATLAB reads."""
    stdin = proc.stdin
    if stdin is None:
        raise RuntimeError("the session was started with no pipe to write its lines to")
    try:
        for line in lines:
            stdin.write(line + "\n")
        stdin.flush()
        while proc.poll() is None:
            stdin.write(HIT_LINE + "\n")
            stdin.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass


def run(config: dict, command: list[str], log, time_limit: float, names: list[str]) -> dict:
    """Run one session; the result."""
    proc = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    threading.Thread(target=feed, args=(proc, compose(config)), daemon=True).start()
    timed_out = False
    deadline = time.monotonic() + time_limit
    seen, gone = False, None
    while proc.poll() is None:
        if time.monotonic() > deadline:
            timed_out = True
            kill_session(proc, names)
            break
        below = descendants(proc.pid)
        if any(os.path.basename(name) in names for _, name in below):
            seen, gone = True, None
        elif seen and gone is None:
            gone = time.monotonic()
        elif gone is not None and time.monotonic() - gone > LINGER:
            kill_lingering(proc)
        time.sleep(2)
    proc.wait()
    return {"exit": proc.returncode, "time_limit": time_limit, "timed_out": timed_out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--log")
    parser.add_argument("--time-limit", type=float)
    parser.add_argument("--kill", action="append")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command")
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    limit = args.time_limit or float(config.get("time_limit") or 0)
    if limit <= 0:
        parser.error("no time limit")
    started = time.monotonic()
    with open(args.log or os.devnull, "w", encoding="utf-8") as log:
        result = run(config, command, log, limit, args.kill or ["MATLAB"])
    result["seconds"] = round(time.monotonic() - started)
    with open(args.result, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1, sort_keys=True)
        handle.write("\n")
    return 0 if result["exit"] == 0 and not result["timed_out"] else 1


if __name__ == "__main__":
    sys.exit(main())
