#!/usr/bin/env python3
"""Run the model lanes of ``tests/e2e`` on this host, on a Claude login.

CI runs the lanes that reach a model only under the ``full-ci`` label. This
command runs the same lanes on a host where Claude Code is signed in to a
Claude subscription, with no API key: one lane after another, as CI runs one
job after another, so two lanes never hold the same host ports.

Which lanes those are, and which test modules each runs, is read from the lanes
``check.py`` collects (the ones whose ``why`` is ``models``). The shared lane
takes every module no other host claims, exactly as its CI job does.

Subcommands:

    list        prints each model lane and the test modules it runs.
    run [LANE ...]
                runs the named lanes, or all of them, and prints one line per
                lane, every failed test with its reason and every reason tests
                were skipped for. Each lane's pytest log and JUnit report land
                in ``--out``. Exits 1 when a test failed or errored, 0 otherwise.

A lane needs what its CI job is given: images, a payload, a key of a service
other than the model's. This command passes the environment through and sets
none of that; a test whose prerequisite is absent fails or skips with its own
message, and the summary carries it.

A launch with its own ``CLAUDE_CONFIG_DIR`` and a launch inside a container see
the login only through ``CLAUDE_CODE_OAUTH_TOKEN`` (``claude setup-token``).
Export it, or name a file that holds it with ``--token-file``.

Usage:
    uv run python scripts/model_lanes.py list
    uv run python scripts/model_lanes.py run --token-file ~/.config/claude-token
    uv run python scripts/model_lanes.py run scan-agentic-e2e agentic-per-preset
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check
from check_kit import SPENDS, Lane

FW = check.FRAMEWORK
ROOT = Path(__file__).resolve().parents[1]

#: The provider whose agent launches on a Claude login when it holds no key.
LOGIN_PROVIDER = "anthropic"

#: The model the suite's budgets are sized for.
DEFAULT_MODEL = "claude-haiku-5-5"

#: The long-lived token ``claude setup-token`` issues.
LOGIN_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"  # noqa: S105 -- names an environment variable, holds no secret

#: Variables that would take the run off the login: a key, another host, and
#: the marker of the Claude Code session this command may have been typed in.
OFF_THE_LOGIN = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDECODE")

#: The shared lane's workers, as its CI job runs it.
SHARED_SWEEP = ("-n", "4", "--dist", "loadfile")


def model_lanes(lanes: Sequence[Lane] = check.LANES) -> list[Lane]:
    """The lanes that reach a model, in declaration order."""
    return [lane for lane in lanes if lane.why == SPENDS]


def lane_modules(files: Sequence[str], lanes: Sequence[Lane] = check.LANES) -> dict[str, list[str]]:
    """Each model lane's id to the ``tests/e2e`` modules it alone runs."""
    by_lane: dict[str, list[str]] = {lane.id: [] for lane in model_lanes(lanes)}
    for path, hosts in FW.e2e_hosts(lanes, files).items():
        if len(hosts) == 1 and hosts[0] in by_lane:
            by_lane[hosts[0]].append(path)
    return by_lane


def pytest_args(
    lane_id: str, files: Sequence[str], lanes: Sequence[Lane] = check.LANES
) -> list[str]:
    """What pytest is handed for lane *lane_id*: its paths and its workers.

    The shared lane takes the whole tree minus every module another host runs,
    on the workers its CI job uses. A dedicated lane takes its own modules on
    one worker: it deploys one stack.
    """
    if lane_id == FW.SHARED_E2E_LANE:
        ignores = [f"--ignore={path}" for path in FW.e2e_shared_ignores(lanes, files)]
        if not ignores:
            raise ValueError("the shared lane ignores nothing: it would run every lane's modules")
        return ["tests/e2e/", *ignores, *SHARED_SWEEP]
    modules = lane_modules(files, lanes).get(lane_id)
    if not modules:
        raise ValueError(f"lane {lane_id!r} is no model lane, or runs no module of its own")
    return list(modules)


def login_env(environ: Mapping[str, str], model: str, token: str | None) -> dict[str, str]:
    """The environment of a run on the login: no key, one provider, one model."""
    env = {name: value for name, value in environ.items() if name not in OFF_THE_LOGIN}
    env["OSPREY_E2E_PROVIDER"] = LOGIN_PROVIDER
    env["OSPREY_E2E_FORCE_PROVIDER"] = LOGIN_PROVIDER
    env["OSPREY_E2E_FORCE_MODEL"] = model
    env["OSPREY_E2E_JUDGE_MODEL"] = model
    if token:
        env[LOGIN_TOKEN_ENV] = token
    return env


class Outcome(NamedTuple):
    """What one lane's JUnit report says."""

    passed: int
    failed: int
    skipped: int
    #: Each failed or errored test with the first line of its reason.
    failures: tuple[tuple[str, str], ...]
    #: Each reason a test was skipped for, with how many tests gave it.
    skips: tuple[tuple[str, int], ...]


def read_report(report: Path) -> Outcome | None:
    """The outcome a JUnit report holds, or ``None`` when pytest wrote none."""
    try:
        root = ET.parse(report).getroot()
    except (OSError, ET.ParseError):
        return None
    passed = failed = skipped = 0
    failures: list[tuple[str, str]] = []
    reasons: dict[str, int] = {}
    for case in root.iter("testcase"):
        bad = [child for child in case if child.tag in ("failure", "error")]
        if bad:
            failed += 1
            reason = (bad[0].get("message") or bad[0].text or "").strip().splitlines()
            name = f"{case.get('classname')}::{case.get('name')}"
            failures.append((name, reason[0] if reason else ""))
        elif skip := [child for child in case if child.tag == "skipped"]:
            skipped += 1
            why = (skip[0].get("message") or "").strip().splitlines()
            reasons[why[0] if why else ""] = reasons.get(why[0] if why else "", 0) + 1
        else:
            passed += 1
    return Outcome(passed, failed, skipped, tuple(failures), tuple(reasons.items()))


def read_token(path: str | None, environ: Mapping[str, str]) -> str | None:
    """The login token: the named file's first line, else the exported variable."""
    if path:
        return Path(path).expanduser().read_text(encoding="utf-8").strip().splitlines()[0]
    return environ.get(LOGIN_TOKEN_ENV) or None


def run_lane(
    lane_id: str, args: Sequence[str], env: Mapping[str, str], out: Path
) -> Outcome | None:
    """Run one lane's pytest, its output to ``<out>/<lane>.log``, and read its report."""
    report = out / f"{lane_id}.xml"
    command = ["uv", "run", "pytest", *args, "-v", "--tb=short", f"--junitxml={report}"]
    with (out / f"{lane_id}.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, env=dict(env), stdout=log, stderr=subprocess.STDOUT)
    return read_report(report)


def _list(files: Sequence[str]) -> int:
    by_lane = lane_modules(files)
    for lane in model_lanes():
        print(f"{lane.id}  ({lane.prefix}): {len(by_lane[lane.id])} modules")
        for path in by_lane[lane.id]:
            print(f"    {path}")
    return 0


def _run(options: argparse.Namespace, files: Sequence[str]) -> int:
    known = [lane.id for lane in model_lanes()]
    chosen = options.lanes or known
    unknown = [lane_id for lane_id in chosen if lane_id not in known]
    if unknown:
        print(f"model-lanes: no model lane named {', '.join(unknown)}; see `list`", file=sys.stderr)
        return 2
    if shutil.which("claude") is None:
        print(
            "model-lanes: `claude` is not on PATH; the run needs a signed-in Claude Code",
            file=sys.stderr,
        )
        return 2
    token = read_token(options.token_file, os.environ)
    if token is None:
        print(
            f"model-lanes: {LOGIN_TOKEN_ENV} is not set: launches with their own"
            " config directory and launches in a container will be signed out"
        )
    env = login_env(os.environ, options.model, token)
    out = Path(options.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    outcomes: dict[str, Outcome | None] = {}
    for lane_id in chosen:
        started = time.monotonic()
        print(f"model-lanes: {lane_id}: running", flush=True)
        outcomes[lane_id] = outcome = run_lane(lane_id, pytest_args(lane_id, files), env, out)
        minutes = (time.monotonic() - started) / 60
        if outcome is None:
            print(
                f"model-lanes: {lane_id}: no report after {minutes:.0f} min; see {out / lane_id}.log"
            )
        else:
            print(
                f"model-lanes: {lane_id}: {outcome.passed} passed, {outcome.failed} failed,"
                f" {outcome.skipped} skipped in {minutes:.0f} min",
                flush=True,
            )

    clean = True
    for lane_id, outcome in outcomes.items():
        if outcome is None:
            clean = False
            continue
        for why, count in outcome.skips:
            print(f"model-lanes: SKIPPED {lane_id}: {count} tests: {why[:300]}")
        for name, reason in outcome.failures:
            clean = False
            print(f"model-lanes: FAILED {lane_id}: {name}: {reason[:300]}")
    print(f"model-lanes: {'clean' if clean else 'not clean'}; logs and reports in {out}")
    return 0 if clean else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print each model lane and its test modules")
    run = commands.add_parser("run", help="run the named lanes, or all of them")
    run.add_argument("lanes", nargs="*", metavar="LANE")
    run.add_argument(
        "--model", default=DEFAULT_MODEL, help="the one model every agent and the judge run"
    )
    run.add_argument("--token-file", help=f"a file that holds {LOGIN_TOKEN_ENV}")
    run.add_argument(
        "--out",
        default=str(Path.home() / ".cache" / "osprey-model-lanes"),
        help="where each lane's log and report go",
    )
    options = parser.parse_args(argv)
    files = check.repository_files()
    return _list(files) if options.command == "list" else _run(options, files)


if __name__ == "__main__":
    raise SystemExit(main())
