"""Assertions against the parsed `.github/workflows/ci.yml`, proving the
secret-free Docker-stack e2e lanes (Tiled roundtrip, VA substrate
equivalence, demo) are correctly wired — and that every
``dockerbuild``-marked e2e file stays out of the shared e2e-tests lane.

Everything here loads ci.yml with ``yaml.safe_load`` and asserts against the
parsed structure — never a text/regex match, so re-flowing YAML style can't
fool a check. YAML 1.1 parses the bare `on:` workflow-trigger key to the
Python boolean ``True``; this module never indexes ``workflow["on"]``.

Two secret-free jobs exist because two e2e files needed one each:

* ``test_tiled_roundtrip.py`` (Task 4.1) is new in this phase and never had
  a lane at all.
* ``test_va_substrate_equivalence.py`` (Phase 1) had a CI bug: it carried no
  dedicated job and was only ever swept up by ``e2e-tests``' glob over
  ``tests/e2e/`` — contradicting its own module docstring ("never collected
  by the fast lane"). Fixing that means giving it a real lane, not just
  removing its only lane via ``--ignore``.

Every assertion is paired with a mutation test: a fresh, in-memory-mutated
copy of the parsed workflow reintroduces exactly the bug the assertion
exists to catch, and the same assertion must then fail. ci.yml itself is
never edited by this module.

One check reads a source file rather than the parsed workflow: the unit
lane's ``--dist loadgroup`` flag is only safe because ``tests/conftest.py``
overrides ``pytest_xdist_make_scheduler``, and that override lives in
Python, not in YAML. Its *behaviour* is covered by
``tests/infrastructure/test_xdist_scheduler.py``; what is pinned here is the
pairing — the flag the unit lane runs with must never outlive the scheduler
behind it.

The steps of the caller jobs (``test``, ``lint``, ``docs``, ``package``,
``frontend-js``) run ``scripts/check.py run <id>`` and spell no check. The
workflow every pin reads has each such call expanded into the commands it
resolves to, through the script's own ``resolve``, so a pin on what a step
runs reads what CI runs; the section "One check set" reads the workflow as
written and holds that its callers spell no check themselves.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import fnmatch
import functools
import importlib.util
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple
from unittest import mock

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from osprey_connectors_tests._paths import TESTS_ROOT as CONNECTORS_TESTS_ROOT
from tests._coverage_handoff import COVERAGE_HANDOFF_PREFIX
from tests._nested_pytest import outer_run_free_env

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"
CHECK_SCRIPT = "scripts/check.py"


def _load_by_path(relative: str, name: str) -> ModuleType:
    # import-time required because scripts/ is not a package: the module is
    # loaded by path, under a name no import uses, and registered in
    # sys.modules before exec so @dataclass can resolve annotations through
    # cls.__module__.
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


#: The one declaration of the repository's checks, which the caller jobs run:
#: what every checks module declares, collected.
check_set = _load_by_path(CHECK_SCRIPT, "_check_set_by_path")
#: The framework's checks module: the unit sweep's selection and the package build.
framework_checks = check_set.FRAMEWORK
#: What the shared e2e lane runs and cleans up, derived from the lanes at run time.
e2e_shared_lane = _load_by_path("scripts/ci/e2e_shared_lane.py", "_e2e_shared_lane_by_path")
#: How a check starts a tool in the project's environment, as one shell line.
CHECK_UV_RUN = shlex.join(framework_checks.UV_RUN)
#: The CANOPY integration's checks module: the contract and the marker's rules.
canopy_checks = check_set.DECLARED.modules["src/osprey/integrations/canopy/repo_checks.py"]
#: Each invariant check to the tree readers it runs, file by file.
INVARIANT_CHECKS = {
    "invariant-tests": framework_checks.INVARIANT_TESTS,
    "canopy-marker": canopy_checks.INVARIANT_TESTS,
}

#: The stack lanes' matrix job; each old lane id below names one of its cells (``lane:``).
STACK_JOB = "stack-e2e"
#: The dispatch-stack matrix job, one cell per dispatch module.
DISPATCH_STACK_JOB = "dispatch-stack-e2e"
DISPATCH_DEPLOY_LANE = "dispatch-deploy-e2e"
TILED_JOB = "tiled-roundtrip-e2e"
VA_JOB = "va-substrate-equivalence-e2e"
UNIT_TEST_JOB = "test"
#: The job that runs the suites which time the box or need a process of their
#: own, beside the unit sweep rather than after it.
SERIAL_SUITES_JOB = "serial-suites"
LIVE_CA_STEP = "Run live Channel Access suites in isolation"
E2E_TESTS_JOB = "e2e-tests"
GATE_JOB = "all-checks-passed"
SECRET_TOKEN = "secrets.ALS_APG_API_KEY"
LIFECYCLE_TEST_FILE = "tests/e2e/test_deploy_lifecycle.py"
ORM_JOB = "orm-roundtrip-e2e"
GRID_TEST_FILE = "tests/e2e/test_grid_scan_roundtrip.py"
QUEUE_JOB = "bluesky-queue-e2e"
QUEUE_TEST_FILE = "tests/e2e/test_bluesky_queue_e2e.py"
SCAN_AGENTIC_JOB = "scan-agentic-e2e"
SCAN_AGENTIC_TEST_FILE = "tests/e2e/test_plan_stack_agentic.py"
ARCHIVER_JOB = "archiver-world-e2e"
ARCHIVER_TEST_FILE = "tests/e2e/test_archiver_world_e2e.py"
#: The agent-driven half of the control-target switch (a cell of the VA live job). A separate lane
#: rather than a second step in that cell because it needs the LLM secret and the CLI,
#: and lane-level `if:` gating is the only granularity GitHub offers.
TARGET_SWITCH_AGENTIC_JOB = "target-switch-agentic-e2e"
#: Saves the qmd sidecar layer cache in main's scope; see the qmd section below.
QMD_WARMUP_JOB = "qmd-cache-warmup"
DEPLOY_CACHE_WARMUP_JOB = "deploy-cache-warmup"
VA_LIVE_JOB = "va-live-e2e"
VA_BLUESKY_JOB = "va-live-e2e[plan-deploy]"
#: The run step of each lane that executes modules from tests/va/e2e/. The
#: partition below is over this mapping and every cell of each job, so a further
#: live lane is registered here and nowhere else.
VA_LIVE_LANE_RUN_STEPS = {
    VA_LIVE_JOB: "Run the live virtual accelerator E2E",
}
VA_E2E_ENABLE_FLAG = "OSPREY_VA_E2E_ENABLE"
TWO_SHAPE_JOB = "two-shape-boot-e2e"
TWO_SHAPE_TEST_FILE = "tests/e2e/test_two_shape_boot.py"
TWO_SHAPE_BOOT_STEP = "Run two-shape boot E2E (podman)"
TWO_SHAPE_PROVIDER_STEP = "Step 0 — assert the compose provider is podman-compose 1.0.6"
#: The parse-only counterpart runs in the preset static checks job, not a lane of its own —
#: it needs no container runtime, only a renderer and a YAML parser.
PARSE_ONLY_JOB = "static-checks"
PARSE_ONLY_STEP = "Parse the merged podman topology (podman-compose config, no containers)"
#: Re-proves the recorded CLI tool inventory against the real pinned build.
INVENTORY_JOB = "static-checks"
INVENTORY_STEP = "Check the recorded CLI tool inventory against the pinned build"
#: Resumes an authored transcript under the pinned build (same job as the inventory).
RESUME_PROBE_STEP = "Resume an authored transcript under the pinned CLI"
PODMAN_PIN_STEP = "Pin podman-compose 1.0.6 as podman's compose provider"
#: Pins, forces and asserts the provider; its own suite is tests/scripts/test_podman_compose.py.
PODMAN_COMPOSE_SCRIPT = "scripts/ci/podman_compose.py"
OVERLAY_JOB = "dispatch-overlay-e2e"
CATALOG_JOB = "bluesky-catalog-e2e"
SANDBOX_JOB = "bluesky-sandbox-escape-e2e"
BENCHMARKS_JOB = "benchmarks"
BENCHMARKS_TEST_FILE = "tests/e2e/claude_code/test_channel_finder_mcp_benchmarks.py"
TIER2_JOB = BENCHMARKS_JOB
TIER2_DIR = "tests/e2e/tier2"
#: Tier 2 files that deploy a stack and run on the benchmark board only.
TIER2_BOARD_ONLY_FILES = (
    "tests/e2e/tier2/test_chart_value_reading.py",
    "tests/e2e/tier2/test_channel_directory_agentic.py",
)
FLOOR_JOB = "dependency-floor"
NEXTCLOUD_JOB = "nextcloud-talk-bridge-e2e"
NEXTCLOUD_TEST_FILE = "tests/e2e/test_nextcloud_talk_bridge_e2e.py"
NEXTCLOUD_DOCKERFILE = "tests/e2e/fixtures/Dockerfile.nextcloud_talk"
GCHAT_JOB = "gchat-bridge-e2e"
GCHAT_TEST_FILE = "tests/e2e/test_gchat_bridge_e2e.py"
GCHAT_SMOKE_FILE = "tests/e2e/fixtures/test_gchat_fixture_smoke.py"
GCHAT_EXTRA = "gchat"
PUBSUB_FIXTURE_NAME = "pubsub_emulator"
TEAMS_JOB = "teams-slack-bridge-e2e"
TEAMS_TEST_FILE = "tests/e2e/test_teams_bridge_e2e.py"
TEAMS_SMOKE_FILE = "tests/e2e/fixtures/test_teams_fixture_smoke.py"
TEAMS_EXTRA = "teams"
SLACK_JOB = TEAMS_JOB
SLACK_TEST_FILE = "tests/e2e/test_slack_bridge_e2e.py"
SLACK_SMOKE_FILE = "tests/e2e/fixtures/test_slack_fixture_smoke.py"

NO_MODEL_JOB = "e2e-no-model"
NO_MODEL_RUN_STEP = "Run the model-free E2E files"

#: The agent record's replay: model-free, but its own lane, because each case
#: deploys a whole stack and waits out a stopped source. One matrix cell per case.
RECORD_E2E_JOB = "agent-record-e2e"
RECORD_E2E_RUN_STEP = "Run the agent record replay"
RECORD_E2E_FILE = "tests/e2e/test_agent_record_e2e.py"
#: A stopped-source wait of five minutes plus a deploy, with the headroom of
#: the two-case size: the run step's floor. Below it the lane reds on its own
#: waits, not on a fault.
RECORD_E2E_MIN_STEP_MINUTES = 40
SAME_REPO_CLAUSE = "github.event.pull_request.head.repo.full_name == github.repository"

ALS_APG_BASE_URL_ENV = "ALS_APG_BASE_URL"
E2E_PROVIDER_ENV = "OSPREY_E2E_PROVIDER"
PROBE_KEY_ENV = "ALS_APG_API_KEY"
PROBE_TARGET_PATH = "/v1/messages"
#: The one gateway probe; its base-URL handling is tested in tests/scripts/test_llm_preflight_probe.py.
PROBE_SCRIPT = "scripts/ci/llm_preflight_probe.sh"
# Guards against silent under-discovery: if probe steps stop calling the script
# the count check fails loudly instead of passing over an empty list. Raise this
# when probe lanes are added.
EXPECTED_MIN_ALS_APG_PROBES = 8

#: Where the scheduler override is defined. Both conftests import it by name
#: from here (see ``test_both_conftests_import_the_scheduler_override``).
SCHEDULER_SOURCE = CONNECTORS_TESTS_ROOT / "osprey_connectors_tests" / "_harness" / "_guards.py"
#: The module both conftests import the override from.
SCHEDULER_MODULE = "osprey_connectors_tests._harness._guards"
#: The conftests that must carry the override for pytest to call it.
SCHEDULER_CONFTESTS = (
    Path(__file__).resolve().parents[1] / "conftest.py",
    CONNECTORS_TESTS_ROOT / "conftest.py",
)
PARALLEL_FLAGS = ("-n 4", "--dist loadgroup")

#: The per-test hang-breaker on the unit lane. Both halves are load-bearing and
#: pinned as literal substrings: the value has to clear a cold container image
#: pull (the ``xdist_group("docker")`` files legitimately sit in one for
#: minutes) while still ending a hang far inside the step cap, and the method
#: has to be ``signal`` — ``thread`` ends a timed-out test with ``os._exit`` of
#: the xdist worker, which is the "node down: Not properly terminated" wedge
#: osprey_connectors_tests._harness.ci_diagnostics documents.
PER_TEST_TIMEOUT_FLAGS = ("--timeout=600", "--timeout-method=signal")
SCHEDULER_HOOK = "pytest_xdist_make_scheduler"
SCHEDULER_CLASS = "FileOrGroupScheduling"

#: An xdist worker count on a pytest invocation. Used by two jobs that must
#: stay serial for different reasons, so it lives here rather than beside
#: either. The lookbehind keeps it from matching inside a longer flag.
_XDIST_WORKERS_RE = re.compile(r"(?<!\S)-n\s+\d")


@dataclass(frozen=True)
class SerialHost:
    """The one CI step that runs a lane-leaving marker, alone."""

    #: ci.yml job id.
    job: str
    #: The step's name inside that job.
    step: str
    #: What the step collects. A marked file must live under it, because the
    #: parallel lane deselects the marker everywhere and nothing else runs it.
    path: str
    #: The literal on the step's pytest line that picks the marker back up: a
    #: ``-m`` expression led by the marker, which may narrow it further. A step
    #: may hold other pytest lines beside that one; each of them deselects the
    #: marker.
    select: str


@dataclass(frozen=True)
class LaneLeavingMarker:
    """A marker whose tests cannot share a machine with xdist workers.

    Each row holds the pair: every invocation that can reach a marked file is
    one of the row's hosts or deselects the marker, and the local check
    scripts mirror both halves. A row with no marked file left is dead wiring
    and fails the module, so deleting a marker's last test deletes its row and
    its host step with it.
    """

    marker: str
    hosts: tuple[SerialHost, ...]

    def deselect_term(self) -> str:
        return f"not {self.marker}"

    def select(self) -> str:
        return f"-m {self.marker}"

    def mark_re(self) -> re.Pattern[str]:
        return re.compile(rf"pytest\.mark\.{re.escape(self.marker)}\b")

    def selected_by(self, line: str) -> bool:
        """Whether *line* is one of the row's serial runs: its ``-m`` expression
        carries the marker as a selected term."""
        return self.marker in _selected_terms(line)


#: A ``-m`` expression on a command line, double-quoted or a bare word.
_MARKER_EXPR_RE = re.compile(r'(?<!\S)-m\s+("[^"]*"|\S+)')


def _selected_terms(line: str) -> set[str]:
    """The markers *line*'s ``-m`` expressions select: their ``and`` terms
    that are not negated."""
    return {
        term
        for expression in _MARKER_EXPR_RE.findall(line)
        for term in expression.strip('"').split(" and ")
        if not term.startswith("not ")
    }


def _leading_term(select: str) -> str:
    """The marker a host's ``-m`` expression is led by: the row's marker."""
    return select.removeprefix("-m ").strip('"').split(" and ")[0]


#: Every marker that leaves the parallel lane, one row each. A new one is a row
#: here plus its serial step in ci.yml; every case below is parametrised over
#: this table.
LANE_LEAVING_MARKERS = (
    # The real-terminal suite: scenarios that assert on repaint cadence and on a
    # spinner advancing between frames.
    LaneLeavingMarker(
        "pty",
        (
            SerialHost(
                SERIAL_SUITES_JOB, "Run real-terminal pty suite serially", "tests/pty/", "-m pty"
            ),
        ),
    ),
    # Tests that read a wall clock (a latency budget or a readiness window):
    # a clock read beside loaded workers measures the workers.
    LaneLeavingMarker(
        "wallclock",
        (
            # The budgets that need the sidecar image, in the job that builds it.
            SerialHost(
                "qmd-sidecar-e2e",
                "Run the wall-clock budgets serially",
                "tests/integration/",
                '-m "wallclock and dockerbuild"',
            ),
            # The image-free budgets, on every event: the step selects them in
            # the files under every root the sweep collects that a scan finds
            # carrying the marker and not the image marker
            # (tests/_wallclock_files.py; the root conftest holds the scan to
            # what pytest marks).
            SerialHost(
                SERIAL_SUITES_JOB,
                "Run the wall-clock budgets serially",
                "tests/",
                '-m "wallclock and not dockerbuild"',
            ),
            SerialHost(
                SERIAL_SUITES_JOB,
                "Run the wall-clock budgets serially",
                "packages/osprey-connectors/tests",
                '-m "wallclock and not dockerbuild"',
            ),
        ),
    ),
    # Tests that read a built osprey-facility or osprey-panels wheel: each
    # package's standalone job builds it once and names it in
    # OSPREY_FACILITY_WHEEL or OSPREY_PANELS_WHEEL.
    LaneLeavingMarker(
        "wheel_build",
        (
            SerialHost(
                "osprey-facility-standalone",
                "Run the wheel-contents tests against the built wheel",
                "packages/osprey-facility/tests",
                "-m wheel_build",
            ),
            SerialHost(
                "osprey-panels-standalone",
                "Run the wheel-contents tests against the built wheel",
                "packages/osprey-panels/tests",
                "-m wheel_build",
            ),
        ),
    ),
)


def _row(marker: str) -> LaneLeavingMarker:
    return next(row for row in LANE_LEAVING_MARKERS if row.marker == marker)


#: The marker of the tests that need CANOPY installed. No sweep installs it and a
#: ``canopy`` test refuses to skip, so the parallel lane deselects it beside the
#: rows above and the CANOPY contract job, which installs CANOPY, runs it.
CANOPY_MARKER = "canopy"
CANOPY_DESELECT_TERM = f"not {CANOPY_MARKER}"


def _lane_deselect(rows: tuple[LaneLeavingMarker, ...]) -> str:
    """The parallel lane's marker expression for *rows*, the CANOPY term last."""
    terms = [row.deselect_term() for row in rows] + [CANOPY_DESELECT_TERM]
    return '-m "' + " and ".join(terms) + '"'


#: The parallel lane's marker expression, derived from the table. Matched as a
#: literal substring: single spaces and the quoting are part of the pin.
UNIT_LANE_DESELECT = _lane_deselect(LANE_LEAVING_MARKERS)
assert UNIT_LANE_DESELECT == (
    '-m "not pty and not wallclock and not wheel_build and not canopy"'
), UNIT_LANE_DESELECT

#: The row the terminal-only cases read (Linux gate, files that open a pty).
TERMINAL_ROW = _row("pty")
TERMINAL_HOST = TERMINAL_ROW.hosts[0]
#: One call of the check command in a step's script, up to the shell operator
#: that ends it. ``2>&1`` is a redirection of the call, not an operator.
_CHECK_CALL_RE = re.compile(
    r"(?:uv run python|python3) " + re.escape(CHECK_SCRIPT) + r"(?P<args>(?:2>&1|[^|&;\n#])*)"
)


def _uncommented_lines(run: object) -> list[str]:
    """The lines of a ``run:`` script, each without its shell comment.

    Everything from a ``#`` onward is dropped, so a flag parked in a trailing
    comment, as in ``... $COV_ARGS  # restore -n 4``, is not read as part
    of the command. Truncating at a ``#`` inside a quoted argument would only
    ever make a pin stricter, so the naive split is the safe direction to be
    wrong in.
    """
    return [line.split("#", 1)[0].rstrip() for line in str(run).splitlines()]


def _check_calls(step: dict[str, Any]) -> list[list[str]]:
    """The arguments of each ``scripts/check.py`` call in *step*, as shell words."""
    return [
        [word for word in shlex.split(match["args"]) if word != "2>&1"]
        for line in _uncommented_lines(step.get("run", ""))
        for match in _CHECK_CALL_RE.finditer(line)
    ]


def _resolved(call: list[str]) -> list[list[str]]:
    """The command lines *call* resolves to on a GitHub runner, without running them.

    A shard named by a matrix value (``"$SHARD"``, bound in the step's ``env:``) is dropped, so the unit sweep resolves
    to the selection all five shards add up to; ``$COV_ARGS`` is the empty
    string every cell but one sets.
    """
    words: list[str] = []
    skip = False
    for index, word in enumerate(call):
        if skip:
            skip = False
            continue
        if word == "--shard" and call[index + 1].startswith("$"):
            skip = True
            continue
        if word != "$COV_ARGS":
            words.append(word)
    with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
        return check_set.resolve(words)


def _render(argv: list[str]) -> str:
    """*argv* as one shell line; a word with a space and no quote is double-quoted,
    as ci.yml spells such a word."""
    words = []
    for word in argv:
        if shlex.quote(word) == word:
            words.append(word)
        elif not set(word) & set('"`\\\n'):
            words.append(f'"{word}"')
        else:
            words.append(shlex.quote(word))
    return " ".join(words)


def _expand_run(run: str) -> str:
    """*run* with each check.py call replaced by the commands it resolves to."""
    lines = []
    for line in run.splitlines():
        code = line.split("#", 1)[0]
        match = _CHECK_CALL_RE.search(code)
        if match is None:
            lines.append(line)
            continue
        call = [word for word in shlex.split(match["args"]) if word != "2>&1"]
        rendered = "\n".join(_render(argv) for argv in _resolved(call))
        tail = code[match.end() :]
        if "2>&1" in match["args"]:
            tail = " 2>&1" + tail
        lines.append(code[: match.start()] + rendered + tail)
    return "\n".join(lines) + ("\n" if run.endswith("\n") else "")


@functools.cache
def _raw_workflow() -> dict[str, Any]:
    """ci.yml as written, parsed once per process; read only through ``_load_raw_workflow``.

    Parsed by libyaml where PyYAML has it: the same safe constructor over a
    faster scanner, and this parse is paid at every worker's collection.
    """
    loaded = yaml.load(CI_YML.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    assert loaded is not None, f"{CI_YML} parsed to None"
    return _unshared(loaded)


def _unshared(node: Any) -> Any:
    """A copy with no node shared between parents. PyYAML resolves every alias
    of a ci.yml anchor to the same object, and deepcopy keeps that sharing, so
    a mutation test editing one lane's step would edit every lane's."""
    if isinstance(node, dict):
        return {key: _unshared(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_unshared(value) for value in node]
    return node


def _load_raw_workflow() -> dict[str, Any]:
    """A private deep copy of ci.yml as written: its caller steps call check.py."""
    return copy.deepcopy(_raw_workflow())


@functools.cache
def _parsed_workflow() -> dict[str, Any]:
    """ci.yml with every check.py call expanded; read only through ``_load_workflow``."""
    expanded = copy.deepcopy(_raw_workflow())
    for body in expanded["jobs"].values():
        for step in body.get("steps", []):
            if isinstance(step.get("run"), str) and CHECK_SCRIPT in step["run"]:
                step["run"] = _expand_run(step["run"])
    return expanded


def _load_workflow() -> dict[str, Any]:
    """A private deep copy of the parsed ci.yml, so a mutation test's edits
    never reach any other test."""
    return copy.deepcopy(_parsed_workflow())


@pytest.fixture()
def workflow() -> dict[str, Any]:
    return _load_workflow()


@pytest.fixture()
def pyproject() -> dict[str, Any]:
    return _load_pyproject()


def _jobs(wf: dict[str, Any]) -> dict[str, Any]:
    return wf["jobs"]


def _job_declares_secret(wf: dict[str, Any], job_name: str, token: str) -> bool:
    """Search a job's fully serialized form for a secret-expression token.

    Serializing the whole job (not just top-level keys) so the search also
    covers step-level ``env:``/``run:`` blocks, matching how
    ``ALS_APG_API_KEY`` actually appears in the secret-gated jobs (e.g.
    ``e2e-tests``'s pre-flight probe step).
    """
    return token in json.dumps(_lane_job(wf, job_name))


def _find_named_step(wf: dict[str, Any], job_name: str, step_name: str) -> dict[str, Any]:
    """The step as written: a matrix cell's lane id resolves to its job's template step."""
    for step in _jobs(wf)[_host(wf, job_name)]["steps"]:
        if step.get("name") == step_name:
            return step
    raise AssertionError(f"job '{job_name}' has no step named '{step_name}'")


_MATRIX_EXPR = re.compile(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}")


def _cells(job: dict[str, Any]) -> list[dict[str, Any]]:
    """A job's matrix cells as GitHub expands them, from the parts written out.

    An ``include:`` or ``exclude:`` written as an expression (the unit and serial
    jobs' ``${{ fromJSON(...) }}``) is decided by the event, which a wiring check
    does not have, so it is left out here: the cells are those of the axes and the
    written entries. Left out, an expression exclude keeps the cells it drops on
    some events, and an expression include adds no cell (the unit job's macOS
    cells are read from its text by ``_unit_macos_cells``). A job whose whole
    matrix is an expression has no cells here.
    """
    matrix = (job.get("strategy") or {}).get("matrix")
    if not isinstance(matrix, dict):
        return []
    return _expanded_matrix(
        {
            key: value
            for key, value in matrix.items()
            if not (key in ("include", "exclude") and isinstance(value, str))
        }
    )


def _expanded_matrix(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    """The cells GitHub expands *matrix* into, the one model of that in this file.

    The product of its axes, then each ``include:`` entry in turn: merged into every
    product cell none of whose axis values it changes, or, when it fits none of them,
    a cell of its own (GitHub's rule; a cell an entry created takes no later entry).
    An ``exclude:`` is refused, not ignored: the cells it removes would still be
    counted here. So is an ``include:`` that is an expression, whose cells only a run
    knows. ``_cells`` leaves a job's expression parts out before it calls this.
    """
    assert "exclude" not in matrix, (
        f"this matrix has an exclude, which this model does not apply: {matrix['exclude']!r}"
    )
    assert isinstance(matrix.get("include", []), list), (
        f"this matrix's include is an expression, which this model cannot expand: "
        f"{matrix['include']!r}"
    )
    axes = {k: v for k, v in matrix.items() if k != "include"}
    product = (
        [dict(zip(axes, combo, strict=True)) for combo in itertools.product(*axes.values())]
        if axes
        else []
    )
    cells = [dict(original) for original in product]
    for entry in matrix.get("include", []):
        fits = [
            cell
            for original, cell in zip(product, cells[: len(product)], strict=True)
            if all(original.get(key, value) == value for key, value in entry.items())
        ]
        for cell in fits:
            cell.update(entry)
        if not fits:
            cells.append(dict(entry))
    return cells


def _cell_lane(job_id: str, cell: dict[str, Any]) -> str:
    """A cell's lane id: its ``lane`` field (the old job id), else ``<job>[<first value>]``."""
    return str(cell["lane"]) if "lane" in cell else f"{job_id}[{next(iter(cell.values()))}]"


#: The matrix jobs whose cells are lanes of their own (each replaced one or more former jobs).
_LANE_MATRIX_JOBS = (
    "stack-e2e",
    "dispatch-stack-e2e",
    "multi-user-deploy-lifecycle-e2e",
    "va-live-e2e",
)


def _lane_cells(wf: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    """Every matrix cell that is a lane of its own, by lane id -> (job id, cell)."""
    return {
        _cell_lane(job_id, cell): (job_id, cell)
        for job_id in _LANE_MATRIX_JOBS
        if job_id in _jobs(wf)
        for cell in _cells(_jobs(wf)[job_id])
    }


def _host(wf: dict[str, Any], lane: str) -> str:
    """The job that runs *lane*: the lane itself, or the matrix job one of whose cells it is."""
    if lane in _jobs(wf):
        return lane
    cells = _lane_cells(wf)
    return cells[lane][0] if lane in cells else lane


def _substitute(value: Any, cell: dict[str, Any]) -> Any:
    if isinstance(value, str):

        def one(match: re.Match[str]) -> str:
            got = cell.get(match.group(1))
            return "" if got is None else str(got).lower() if isinstance(got, bool) else str(got)

        return _MATRIX_EXPR.sub(one, value)
    if isinstance(value, dict):
        return {k: _substitute(v, cell) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, cell) for v in value]
    return value


def _cell_condition(condition: Any, cell: dict[str, Any]) -> str | None:
    """A step ``if:`` with its matrix terms evaluated: None drops the step, "" makes it plain."""
    text = re.sub(
        r"matrix\.([\w-]+)\s*==\s*'([^']*)'",
        lambda m: "true" if str(cell.get(m.group(1))) == m.group(2) else "false",
        str(condition),
    )
    text = re.sub(
        r"matrix\.([\w-]+)", lambda m: "true" if cell.get(m.group(1)) else "false", text
    ).strip()
    if text == "false" or re.search(r"&&\s*false\b|\bfalse\s*&&", text):
        return None
    text = re.sub(r"\s*&&\s*true\b|\btrue\s*&&\s*", "", text).strip()
    return "" if text == "true" else text


def _inline_matrix_env(step: dict[str, Any]) -> dict[str, Any]:
    """*step* with each ``$VAR`` its ``run`` reads from a matrix-valued ``env:`` entry
    replaced by that entry's ``${{ matrix.* }}`` expression. A matrix value reaches the
    shell through ``env:``, never ``${{ }}`` in ``run:``; inlined, a cell's script reads
    as the cell runs it once its values are substituted. The quotes around ``"$VAR"`` go
    too: a matrix value is one word or a list split on purpose."""
    run = step.get("run")
    if not isinstance(run, str):
        return step
    for key, raw in (step.get("env") or {}).items():
        if isinstance(raw, str) and _MATRIX_EXPR.fullmatch(raw.strip()):
            pattern = rf'"\${key}"|"\$\{{{key}\}}"|\$\{{{key}\}}|\${key}\b'
            run = re.sub(pattern, raw.strip().replace("\\", "\\\\"), run)
    return {**step, "run": run}


def _expand_cell(job: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    """One cell of a matrix job as the job it runs: matrix values substituted, its steps only."""
    template = {k: v for k, v in job.items() if k != "strategy"}
    template["steps"] = [_inline_matrix_env(step) for step in job.get("steps", [])]
    expanded = _substitute(template, cell)
    steps = []
    for step in expanded.get("steps", []):
        if "if" in step:
            condition = _cell_condition(step["if"], cell)
            if condition is None:
                continue
            step = {k: v for k, v in step.items() if k != "if"}
            if condition:
                step["if"] = condition
        steps.append(step)
    expanded["steps"] = steps
    for scope in (expanded, *steps):
        cap = scope.get("timeout-minutes")
        if isinstance(cap, str) and cap.isdigit():
            scope["timeout-minutes"] = int(cap)
    return expanded


def _lane_job(wf: dict[str, Any], lane: str) -> dict[str, Any]:
    """The job *lane* runs: a plain job as written, or its matrix cell expanded."""
    cells = _lane_cells(wf)
    if lane in cells:
        job_id, cell = cells[lane]
        return _expand_cell(_jobs(wf)[job_id], cell)
    return _jobs(wf)[lane]


def _lane_jobs(wf: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every lane as the job it runs: plain jobs, and each lane cell of a matrix job expanded."""
    cells = _lane_cells(wf)
    hosts = {job_id for job_id, _ in cells.values()}
    lanes = {name: job for name, job in _jobs(wf).items() if name not in hosts}
    lanes.update({lane: _lane_job(wf, lane) for lane in cells})
    return lanes


def _cell_entry(wf: dict[str, Any], lane: str) -> dict[str, Any]:
    """The ``include:`` entry, as written, of the matrix cell that is *lane*."""
    job_id, cell = _lane_cells(wf)[lane]
    include = _jobs(wf)[job_id]["strategy"]["matrix"]["include"]
    return next(entry for entry in include if dict(entry) == cell)


def _drop_lane(wf: dict[str, Any], lane: str) -> None:
    """Remove *lane*: its job, or its cell from its matrix job's ``include:``."""
    if lane in _jobs(wf):
        del _jobs(wf)[lane]
        return
    job_id, cell = _lane_cells(wf)[lane]
    include = _jobs(wf)[job_id]["strategy"]["matrix"]["include"]
    include.remove(next(entry for entry in include if dict(entry) == cell))


def _drop_lines(text: str, dropped: Callable[[str], bool], stale: str) -> str:
    """Remove every line ``dropped`` matches, keeping each line's own ending.

    A ``"\n".join(...)`` rebuild loses a trailing newline, so it differs from
    its source even when nothing matched; this helper fails instead, with
    ``stale`` naming what the mutation expected to find."""
    lines = text.splitlines(keepends=True)
    kept = [line for line in lines if not dropped(line)]
    assert len(kept) < len(lines), f"{stale} — mutation is stale"
    return "".join(kept)


def test_drop_lines_fails_when_nothing_matches() -> None:
    with pytest.raises(AssertionError, match="no b — mutation is stale"):
        _drop_lines("a\nc\n", lambda line: "b" in line, "no b")


def test_drop_lines_keeps_the_trailing_newline() -> None:
    assert _drop_lines("a\nb\nc\n", lambda line: "b" in line, "no b") == "a\nc\n"


# ---------------------------------------------------------------------------
# (d) all-checks-passed depends on the new job(s)
# ---------------------------------------------------------------------------


def _needs_contains_both_new_jobs(wf: dict[str, Any]) -> bool:
    """Deliberately `all(...)`, not `any(...)`. An `any`-shaped check would
    pass with only one of the two new jobs wired into the gate — exactly the
    silent-partial-fix shape this phase has repeatedly caught elsewhere."""
    return all(_gated_lane(wf, job) for job in (TILED_JOB, VA_JOB))


def _gated_lane(wf: dict[str, Any], lane: str) -> bool:
    """*lane* exists (as a job or a matrix cell) and the job running it is a gate need."""
    exists = lane in _jobs(wf) or lane in _lane_cells(wf)
    return exists and _host(wf, lane) in _jobs(wf)[GATE_JOB]["needs"]


def test_all_checks_passed_needs_both_new_jobs(workflow: dict[str, Any]) -> None:
    """(g) A single job nobody depends on can go red forever without
    blocking a merge; both new e2e lanes must actually gate the merge."""
    assert _needs_contains_both_new_jobs(workflow)


def test_all_checks_passed_needs_both_new_jobs__mutation_drops_only_tiled() -> None:
    """Dropping just the tiled-roundtrip-e2e cell (VA stays) must still fail the
    'both' check — proves it isn't secretly an `any`."""
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, TILED_JOB)
    assert _gated_lane(mutated, VA_JOB)  # the other survives untouched
    with pytest.raises(AssertionError):
        assert _needs_contains_both_new_jobs(mutated)


def test_all_checks_passed_needs_both_new_jobs__mutation_drops_only_va() -> None:
    """Dropping just the va-substrate-equivalence-e2e cell (tiled stays) must also
    fail the 'both' check, confirming both entries are independently load-bearing."""
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, VA_JOB)
    assert _gated_lane(mutated, TILED_JOB)  # the other survives untouched
    with pytest.raises(AssertionError):
        assert _needs_contains_both_new_jobs(mutated)


def _gate_stands_down_only_when_cancelled(wf: dict[str, Any]) -> bool:
    """The gate runs on every run that was not cancelled. `always()` would also
    run it in a superseded run, where every need reads `cancelled` and the gate
    reports a failure nobody can act on; `success()` (the default) would skip
    it when a need fails, and a skipped required check counts as passing."""
    condition = str(_jobs(wf)[GATE_JOB].get("if", ""))
    return "".join(condition.split()) == "${{!cancelled()}}"


def test_gate_job_stands_down_only_when_the_run_is_cancelled(workflow: dict[str, Any]) -> None:
    assert _gate_stands_down_only_when_cancelled(workflow)


@pytest.mark.parametrize(
    "condition",
    ["always()", "${{ success() }}"],
    ids=["reverts_to_always", "uses_success"],
)
def test_gate_job_stands_down_only_when_the_run_is_cancelled__mutation_changes_the_condition(
    condition: str,
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[GATE_JOB]["if"] = condition
    with pytest.raises(AssertionError):
        assert _gate_stands_down_only_when_cancelled(mutated)


# ---------------------------------------------------------------------------
# The unit-test job must install the extras its tests import
# ---------------------------------------------------------------------------


def _unit_test_install_cmd(wf: dict[str, Any]) -> str:
    return _find_named_step(wf, UNIT_TEST_JOB, "Install dependencies")["run"]


def test_unit_test_job_installs_required_extras(workflow: dict[str, Any]) -> None:
    """The `virtual-accelerator` extra carries the serving stack the live
    tests/va suites need — `lume-pva-apg[ca,pva]`, which brings pcaspy and p4p
    with it. Those suites guard their imports, so without the extra they SKIP
    rather than error and the lane reports green having never touched Channel
    Access; `dev` carries pytest itself."""
    cmd = _unit_test_install_cmd(workflow)
    for extra in ("dev", "virtual-accelerator"):
        assert f"--extra {extra}" in cmd, (
            f"unit-test job must `uv sync --extra {extra}`; got: {cmd}"
        )


def test_unit_test_job_installs_required_extras__mutation_drops_extra() -> None:
    """Dropping a pinned extra must fail — otherwise the guard is decorative."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Install dependencies")
    step["run"] = step["run"].replace(" --extra virtual-accelerator", "")
    with pytest.raises(AssertionError):
        test_unit_test_job_installs_required_extras(mutated)


# ---------------------------------------------------------------------------
# rest-b starts its container images' pulls, and fetches the n10s jar, before pytest
# ---------------------------------------------------------------------------

PREPULL_STEP = "Start pulling the container suites' images"
N10S_UNIT_STEP = "Fetch the pinned neosemantics (n10s) jar for the graph suites"
#: The cell that runs the testcontainers suites (the `docker` xdist group).
CONTAINER_SHARD_IF = "matrix.shard == 'rest-b'"
_PREPULL_LOOKUP = re.compile(r"uv run python -c '([^']+)'")
#: A pull that runs in the background with every output stream sent to a file: a
#: job still holding the step's stdout or stderr would hold the step until it ends.
_BACKGROUND_PULL = re.compile(r"docker pull[^\n]*\n(?:.*\n)*?\s*\) >> \S+ 2>&1 < /dev/null &\n")


#: Where each container fixture of rest-b names its image. Read from source, not
#: imported: this module runs where no engine is (test_check.py holds that).
PREPULLED_IMAGE_CONSTANTS = (
    ("tests/_graphdb_container.py", "NEO4J_IMAGE"),
    ("tests/_mongo_container.py", "MONGO_IMAGE"),
    ("tests/_session_database.py", "SHIPPED_POSTGRES_IMAGE"),
    ("tests/integration/test_tiled_export.py", "TILED_IMAGE"),
)


def _prepull_images(wf: dict[str, Any]) -> list[str]:
    """What the pre-pull step's reference lookup prints, run on this checkout."""
    run = _find_named_step(wf, UNIT_TEST_JOB, PREPULL_STEP)["run"]
    found = _PREPULL_LOOKUP.findall(run)
    assert len(found) == 1, f"expected one `uv run python -c` lookup in {PREPULL_STEP!r}: {found}"
    out = subprocess.run(
        [sys.executable, "-c", found[0]],
        cwd=CI_YML.parents[2],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert out.returncode == 0, f"the image lookup fails on this checkout:\n{out.stderr}"
    return out.stdout.split()


def _before_the_unit_tests(wf: dict[str, Any], step_name: str) -> None:
    names = _step_names(wf, UNIT_TEST_JOB)
    assert step_name in names, f"the unit job has no {step_name!r} step"
    at = names.index(step_name)
    assert names.index("Install dependencies") < at < names.index("Run unit tests"), (
        f"{step_name!r} must run after `uv sync` (it reads through `uv run`) and before the tests"
    )
    step = _find_named_step(wf, UNIT_TEST_JOB, step_name)
    assert step.get("if") == CONTAINER_SHARD_IF, (
        f"{step_name!r} belongs to the cell that runs the container suites: if {CONTAINER_SHARD_IF}"
    )


def test_rest_b_starts_pulling_its_container_fixtures_images_before_its_tests(
    workflow: dict[str, Any],
) -> None:
    """Each testcontainers fixture pulls its image on first use, on the one worker
    the `docker` group runs on. The step starts those pulls before pytest, from
    the fixtures' own constants, and never waits for them."""
    _before_the_unit_tests(workflow, PREPULL_STEP)
    assert sorted(_prepull_images(workflow)) == sorted(
        _module_constant(REPO_ROOT / path, name) for path, name in PREPULLED_IMAGE_CONSTANTS
    )
    run = _find_named_step(workflow, UNIT_TEST_JOB, PREPULL_STEP)["run"]
    assert _BACKGROUND_PULL.search(run), (
        "each pull must run in the background with stdout, stderr and stdin off the step's own"
    )


@pytest.mark.parametrize(
    "edits",
    [
        pytest.param(
            [
                (" from tests.integration.test_tiled_export import TILED_IMAGE;", ""),
                (", TILED_IMAGE)", ")"),
            ],
            id="drops-an-image",
        ),
        pytest.param([(" 2>&1 < /dev/null &", " 2>&1 < /dev/null")], id="waits-for-each-pull"),
        pytest.param([(" >> ci-diag/image-prepull.log 2>&1", "")], id="holds-the-step-output"),
    ],
)
def test_rest_b_starts_pulling__mutation(edits: list[tuple[str, str]]) -> None:
    mutated = _load_workflow()
    step = _find_named_step(mutated, UNIT_TEST_JOB, PREPULL_STEP)
    for old, new in edits:
        assert old in step["run"]
        step["run"] = step["run"].replace(old, new)
    with pytest.raises(AssertionError):
        test_rest_b_starts_pulling_its_container_fixtures_images_before_its_tests(mutated)


def test_rest_b_starts_pulling__mutation_after_the_tests() -> None:
    mutated = _load_workflow()
    steps = _jobs(mutated)[UNIT_TEST_JOB]["steps"]
    step = _find_named_step(mutated, UNIT_TEST_JOB, PREPULL_STEP)
    steps.remove(step)
    steps.append(step)
    with pytest.raises(AssertionError):
        test_rest_b_starts_pulling_its_container_fixtures_images_before_its_tests(mutated)


def test_rest_b_fetches_the_n10s_jar_before_its_tests(workflow: dict[str, Any]) -> None:
    """Without the jar the graph session fixture downloads it itself, and a failed
    download there SKIPS every graph suite; fetched by the job, it reds the step."""
    _before_the_unit_tests(workflow, N10S_UNIT_STEP)
    assert (
        _find_named_step(workflow, UNIT_TEST_JOB, N10S_UNIT_STEP)["run"]
        == "scripts/ci/fetch_n10s_jar.sh"
    )


def test_rest_b_fetches_the_n10s_jar__mutation_on_every_shard() -> None:
    mutated = _load_workflow()
    del _find_named_step(mutated, UNIT_TEST_JOB, N10S_UNIT_STEP)["if"]
    with pytest.raises(AssertionError):
        test_rest_b_fetches_the_n10s_jar_before_its_tests(mutated)


def test_bluesky_stack_is_a_core_dependency() -> None:
    """The bridge's unit tests guard their imports with `pytest.importorskip`,
    so a missing bluesky stack does not error — it SKIPS, and the scanner,
    RunEngine-integration and Tiled fault-isolation guards vanish from CI
    silently, inside a green check. Bluesky is a core part of OSPREY: pin the
    stack in [project] dependencies so plain `uv sync` always installs it and
    those tests can never resume skipping unnoticed."""
    pyproject = tomllib.loads((CI_YML.parents[2] / "pyproject.toml").read_text())
    core_deps = pyproject["project"]["dependencies"]
    for stack_dep in ("bluesky", "ophyd-async", "tiled"):
        assert any(dep.startswith(stack_dep) for dep in core_deps), (
            f"{stack_dep} must be a core dependency"
        )


def test_lume_pyat_is_a_core_dependency() -> None:
    """`osprey.simulation.engines.pyat_model` imports lume_pyat at module level
    — PyATLatticeModel subclasses LUMEPyATModel — so the VA cannot boot
    without it. Placement, not just
    presence, is what this guards: the dev-wheel channel builds the VA image's
    dependency manifest from the wheel's base `Requires-Dist` only
    (`wheel_build._wheel_base_requirements` drops every entry gated behind an
    extra). A pin parked in an optional extra would therefore vanish from
    `osprey-local-requirements.txt` silently, and the image would build green
    and fail at runtime on the first model import."""
    pyproject = tomllib.loads((CI_YML.parents[2] / "pyproject.toml").read_text())
    core_deps = pyproject["project"]["dependencies"]
    assert any(dep.startswith("lume-pyat") for dep in core_deps), (
        "lume-pyat must be a core dependency, not an extra"
    )


# ---------------------------------------------------------------------------
# The serving package is pinned in the `virtual-accelerator` extra, with both
# transports and the platform marker its Channel Access half needs
# ---------------------------------------------------------------------------
#
# The placement is the opposite of lume-pyat's above, and deliberately so.
# lume-pyat has to be core because the VA cannot boot without it on any host;
# the serving stack can only be installed where pcaspy loads, so it belongs in
# the extra that already carries that constraint. Both Dockerfiles install
# `[virtual-accelerator]` rather than naming the package, so this extra is the
# only place either image can learn the pin — which is what these guards
# protect.


#: The two platforms with a loadable Channel Access server — linux x86_64 on
#: PyPI's wheels, linux aarch64 on the one the VA service image builds — and
#: therefore the marker the serving entry must carry. Spelled with DOUBLE
#: quotes because this is compared against ``str(Requirement(...).marker)``,
#: which is packaging's normalised rendering — pyproject.toml itself writes the
#: same marker with single quotes, and both parse to this.
LIVE_CA_MARKER = (
    'sys_platform == "linux" and (platform_machine == "x86_64" or platform_machine == "aarch64")'
)


def _load_pyproject() -> dict[str, Any]:
    return tomllib.loads((CI_YML.parents[2] / "pyproject.toml").read_text())


def _va_extra(pyproject: dict[str, Any]) -> list[str]:
    return pyproject["project"]["optional-dependencies"]["virtual-accelerator"]


def _requirement(deps: list[str], name: str) -> Requirement | None:
    """The single requirement in ``deps`` naming ``name``, or None.

    Parsed rather than string-matched: every property asserted below (extras,
    specifier, marker) lives in a different part of the grammar, and a
    ``startswith`` check would be satisfied by a line that carries none of
    them.
    """
    matches = [req for dep in deps if (req := Requirement(dep)).name == name]
    assert len(matches) <= 1, f"{name} declared more than once: {matches}"
    return matches[0] if matches else None


def test_lume_pva_is_pinned_in_the_va_extra(pyproject: dict[str, Any]) -> None:
    """The extra is what puts the serving stack in both VA images: neither
    Dockerfile names lume-pva-apg, so an entry that is not here reaches no
    image at all. Core placement would be worse than absent — the `ca` extra
    requires pcaspy unconditionally, so a core pin would drag the Channel
    Access server onto every plain `uv sync`, including the macOS hosts the
    marker it carries exists to keep clear of a source build."""
    assert _requirement(_va_extra(pyproject), "lume-pva-apg") is not None, (
        "lume-pva-apg must be pinned in the `virtual-accelerator` extra"
    )
    assert _requirement(pyproject["project"]["dependencies"], "lume-pva-apg") is None, (
        "lume-pva-apg must not be a core dependency — see the docstring"
    )


def test_lume_pva_is_pinned_in_the_va_extra__mutation_drops_the_pin() -> None:
    """Dropping the entry must fail — otherwise the guard is decorative."""
    mutated = _load_pyproject()
    mutated["project"]["optional-dependencies"]["virtual-accelerator"] = [
        dep for dep in _va_extra(mutated) if Requirement(dep).name != "lume-pva-apg"
    ]
    with pytest.raises(AssertionError):
        test_lume_pva_is_pinned_in_the_va_extra(mutated)


def test_lume_pva_is_pinned_in_the_va_extra__mutation_also_declares_it_in_core() -> None:
    """A core declaration must fail even with the extra entry left intact.

    The extra is deliberately NOT disturbed here. Removing it as well would
    trip the presence half of the assertion and the mutation would pass for a
    reason that has nothing to do with placement — leaving the core-exclusion
    half never exercised. Copying instead of moving is what aims this mutation
    at the assertion it is named for."""
    mutated = _load_pyproject()
    copied = [dep for dep in _va_extra(mutated) if Requirement(dep).name == "lume-pva-apg"]
    assert copied, "no lume-pva-apg in the extra — mutation is stale"
    mutated["project"]["dependencies"] = [*mutated["project"]["dependencies"], *copied]
    with pytest.raises(AssertionError, match="must not be a core dependency"):
        test_lume_pva_is_pinned_in_the_va_extra(mutated)


def test_lume_pva_pin_carries_both_transports(pyproject: dict[str, Any]) -> None:
    """`serving/runner.py` imports pcaspy, lume_pva_apg AND p4p at module
    scope, and the base package pulls neither transport — pcaspy arrives only
    through the `ca` extra and p4p only through `pva`. Either one missing is
    not a degraded serve, it is an ImportError at runner import, long after a
    green image build."""
    req = _requirement(_va_extra(pyproject), "lume-pva-apg")
    assert req is not None and req.extras == {"ca", "pva"}, (
        f"lume-pva-apg must carry both the `ca` and `pva` extras; got {req}"
    )


@pytest.mark.parametrize("dropped", ["ca", "pva"])
def test_lume_pva_pin_carries_both_transports__mutation_drops_one(dropped: str) -> None:
    """Dropping either transport must fail — a guard that only noticed the
    loss of both would let the p4p-typed value layer go missing silently."""
    kept = "pva" if dropped == "ca" else "ca"
    mutated = _load_pyproject()
    extra = _va_extra(mutated)
    before = list(extra)
    mutated["project"]["optional-dependencies"]["virtual-accelerator"] = [
        dep.replace("[ca,pva]", f"[{kept}]") if Requirement(dep).name == "lume-pva-apg" else dep
        for dep in extra
    ]
    assert mutated["project"]["optional-dependencies"]["virtual-accelerator"] != before, (
        "mutation matched nothing — the extras spelling moved"
    )
    with pytest.raises(AssertionError):
        test_lume_pva_pin_carries_both_transports(mutated)


def test_lume_pva_pin_carries_the_live_ca_marker(pyproject: dict[str, Any]) -> None:
    """`lume-pva-apg[ca]` requires pcaspy with no marker of its own, so an
    unmarked serving pin drags the Channel Access server onto hosts with no
    loadable wheel — verified, not assumed (resolving `lume-pva-apg[ca,pva]`
    for macOS at 3.13 selects pcaspy 0.8.1, whose only artifact there is the
    sdist, i.e. the EPICS source build). The extra names pcaspy nowhere: the
    serving pin is its only route in, and that pin's `ca` extra carries the
    floor."""
    extra = _va_extra(pyproject)
    lume_pva = _requirement(extra, "lume-pva-apg")
    # Anchored absolutely: a marker retargeted to some other platform is still
    # a marker, and only the comparison against the platforms with a loadable
    # Channel Access server rejects it.
    assert lume_pva is not None and str(lume_pva.marker) == LIVE_CA_MARKER, (
        f"lume-pva-apg must stay marked {LIVE_CA_MARKER!r} — the platforms with a "
        f"loadable Channel Access server; got {lume_pva and lume_pva.marker}"
    )
    assert _requirement(extra, "pcaspy") is None, (
        "the `virtual-accelerator` extra must not declare pcaspy directly — it arrives "
        "through lume-pva-apg[ca], which carries its floor"
    )


def test_lume_pva_pin_carries_the_live_ca_marker__mutation_unmarks_it() -> None:
    """An unmarked serving pin must fail."""
    mutated = _load_pyproject()
    extra = _va_extra(mutated)
    before = list(extra)
    mutated["project"]["optional-dependencies"]["virtual-accelerator"] = [
        dep.split(";", 1)[0].strip() if Requirement(dep).name == "lume-pva-apg" else dep
        for dep in extra
    ]
    assert mutated["project"]["optional-dependencies"]["virtual-accelerator"] != before, (
        "mutation matched nothing — the marker is already absent"
    )
    with pytest.raises(AssertionError):
        test_lume_pva_pin_carries_the_live_ca_marker(mutated)


@pytest.mark.parametrize(
    ("marker", "stale_message"),
    [
        # Retargeting the serving pin to another platform must fail. Darwin is the
        # pointed choice — it is where pcaspy's wheels exist but do not load, so a
        # plausible edit could land here.
        ("sys_platform == 'darwin'", "mutation matched nothing — the serving pin is gone"),
        # Narrowing the serving pin back to x86_64 must fail: the arm64 VA image
        # builds its own pcaspy, and without aarch64 in the marker its serving stack
        # installs nothing there.
        (
            "sys_platform == 'linux' and platform_machine == 'x86_64'",
            "mutation matched nothing — the marker is already x86_64-only",
        ),
    ],
    ids=["moves_to_another_platform", "drops_aarch64"],
)
def test_lume_pva_pin_carries_the_live_ca_marker__mutation_changes_the_marker(
    marker: str, stale_message: str
) -> None:
    mutated = _load_pyproject()
    extra = _va_extra(mutated)
    before = list(extra)
    mutated["project"]["optional-dependencies"]["virtual-accelerator"] = [
        f"{dep.split(';', 1)[0].strip()}; {marker}"
        if Requirement(dep).name == "lume-pva-apg"
        else dep
        for dep in extra
    ]
    assert mutated["project"]["optional-dependencies"]["virtual-accelerator"] != before, (
        stale_message
    )
    with pytest.raises(AssertionError, match="lume-pva-apg must stay marked"):
        test_lume_pva_pin_carries_the_live_ca_marker(mutated)


def test_lume_pva_pin_carries_the_live_ca_marker__mutation_redeclares_pcaspy() -> None:
    """A direct pcaspy entry beside the serving pin must fail, marked or not."""
    mutated = _load_pyproject()
    mutated["project"]["optional-dependencies"]["virtual-accelerator"] = [
        *_va_extra(mutated),
        "pcaspy>=0.8.1; sys_platform == 'linux' and platform_machine == 'x86_64'",
    ]
    with pytest.raises(AssertionError, match="must not declare pcaspy directly"):
        test_lume_pva_pin_carries_the_live_ca_marker(mutated)


def test_lume_pva_pin_is_exact(pyproject: dict[str, Any]) -> None:
    """Exact-pinned for the same reason as lume-base and lume-pyat: the runner
    subclass is written against one contract of a package whose extension
    seams are not yet a stable API, and a floor would let a resolve pick up a
    surface it was never written against. The version itself is not asserted —
    only that a bump is a deliberate edit rather than a resolver's choice."""
    req = _requirement(_va_extra(pyproject), "lume-pva-apg")
    assert req is not None
    assert [spec.operator for spec in req.specifier] == ["=="], (
        f"lume-pva-apg must be exact-pinned; got {req.specifier}"
    )


def test_lume_pva_pin_is_exact__mutation_relaxes_to_a_floor() -> None:
    """A `>=` floor must fail."""
    mutated = _load_pyproject()
    extra = _va_extra(mutated)
    before = list(extra)
    mutated["project"]["optional-dependencies"]["virtual-accelerator"] = [
        dep.replace("==", ">=") if Requirement(dep).name == "lume-pva-apg" else dep for dep in extra
    ]
    assert mutated["project"]["optional-dependencies"]["virtual-accelerator"] != before, (
        "mutation matched nothing — the pin is already not exact"
    )
    with pytest.raises(AssertionError):
        test_lume_pva_pin_is_exact(mutated)


# ---------------------------------------------------------------------------
# The unit-test job runs in parallel, and the scheduler that makes it safe
# still exists
# ---------------------------------------------------------------------------


def _unit_test_pytest_line(wf: dict[str, Any]) -> str:
    """The single ``pytest tests/`` invocation from the unit-test job's run
    block, isolated from the surrounding ``COV_ARGS`` shell conditional.

    Everything from an unquoted ``#`` onward is dropped first, so a flag named
    in a shell comment — whole-line or *trailing*, as in
    ``... $COV_ARGS  # TODO restore -n 4 --dist loadgroup`` — cannot satisfy
    the pin while the lane actually runs serial. Truncating at a ``#`` inside a
    quoted argument would only ever make the pin stricter, so the naive split
    is the safe direction to be wrong in.
    """
    run_text = _find_named_step(wf, UNIT_TEST_JOB, "Run unit tests")["run"]
    commands = [line.split("#", 1)[0] for line in run_text.splitlines()]
    lines = [cmd for cmd in commands if "pytest tests/" in cmd]
    assert len(lines) == 1, f"expected exactly one pytest invocation; got: {lines}"
    return lines[0]


def _missing_parallel_flags(cmd: str) -> list[str]:
    """Which of the parallel flags are absent (empty = fully wired). Both are
    load-bearing and checked independently: `-n 4` without `--dist loadgroup`
    falls back to xdist's default per-test `load` scheduling, which scatters a
    file's tests across workers and reinstates the module-state bleed."""
    return [flag for flag in PARALLEL_FLAGS if flag not in cmd]


def test_unit_test_job_runs_xdist_parallel(workflow: dict[str, Any]) -> None:
    """The unit lane was serial for as long as the suite had cross-test
    global-state bleed. That debt is paid, so the lane must actually collect
    the win — a silent revert to serial would cost ~3x wall clock on every
    push without failing anything."""
    line = _unit_test_pytest_line(workflow)
    missing = _missing_parallel_flags(line)
    assert missing == [], (
        f"the '{UNIT_TEST_JOB}' job in .github/workflows/ci.yml must invoke pytest with "
        f"{' '.join(PARALLEL_FLAGS)} — missing {missing} in: {line.strip()!r}. "
        f"Flags are matched as literal substrings (exact spelling, single spaces) on the "
        f"one `pytest tests/` line, so reflowing the command across backslash-continued "
        f"lines (the e2e lane's style) means updating _unit_test_pytest_line too."
    )


def test_unit_test_job_runs_xdist_parallel__mutation_flags_only_in_trailing_comment() -> None:
    """The hole a reviewer probe found: flags parked in a TRAILING shell
    comment while the lane runs serial. `# TODO restore ...` is exactly how a
    temporary revert gets written, so it must fail the pin, not satisfy it."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace(" -n 4 --dist loadgroup", "").replace(
        "| tee ci-diag/pytest.log", "| tee ci-diag/pytest.log  # TODO restore -n 4 --dist loadgroup"
    )
    assert step["run"] != original, "parallel invocation not found — mutation is stale"
    assert _missing_parallel_flags(_unit_test_pytest_line(mutated)) == list(PARALLEL_FLAGS)


@pytest.mark.parametrize(
    ("dropped", "reported"),
    [
        # Dropping `-n 4` (leaving `--dist loadgroup`) must be reported: without
        # a worker count xdist does not parallelize at all and the dist mode is
        # inert.
        (" -n 4", ["-n 4"]),
        # Dropping `--dist loadgroup` (leaving `-n 4`) must be reported too — the
        # dangerous half of the revert, since the lane still looks parallelized
        # while the scheduler override goes inert.
        (" --dist loadgroup", ["--dist loadgroup"]),
    ],
    ids=["worker-count", "dist-mode"],
)
def test_unit_test_job_runs_xdist_parallel__mutation_drops_a_flag(
    dropped: str, reported: list[str]
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    step["run"] = step["run"].replace(dropped, "")
    assert _missing_parallel_flags(_unit_test_pytest_line(mutated)) == reported


# ---------------------------------------------------------------------------
# The boot smoke selects a single case per cell, so the matrix and the module's
# own list are two halves of one statement
# ---------------------------------------------------------------------------

BOOT_SMOKE_JOB = "build-boot-smoke"
BOOT_SMOKE_STEP = "Run the build + MCP boot smoke for the case"
BOOT_SMOKE_TEST_FILE = "tests/integration/test_build_boot.py"
#: The module-level list of the boot module's cases, and the source the lane's
#: matrix has to reproduce one value at a time.
BOOT_SMOKE_CASES_CONSTANT = "CASES"
#: The matrix key whose value names a cell's case.
BOOT_SMOKE_MATRIX_KEY = "case"
#: The step-level env entry that binds the matrix value for the step's ``-k``.
BOOT_SMOKE_CASE_ENV = "CASE"
#: The action whose ``python-version`` input is the Python a job's steps run on.
SETUP_UV_ACTION = "./.github/actions/setup-uv"
#: A shell variable reference, ``$NAME`` or ``${NAME}``.
_SHELL_VAR_RE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")


def _boot_module_source() -> str:
    """``tests/integration/test_build_boot.py`` as text.

    Read and parsed with ``ast`` rather than imported, as the two-shape constants above
    are: the module pulls in the MCP handshake helpers and exists to shell out to a real
    build, none of which a wiring check has any business loading. The one check that
    needs the collected tests collects them in a child process.
    """
    return (CI_YML.parents[2] / BOOT_SMOKE_TEST_FILE).read_text(encoding="utf-8")


def _boot_module_cases(source: str) -> list[str]:
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == BOOT_SMOKE_CASES_CONSTANT for t in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise AssertionError(
        f"{BOOT_SMOKE_TEST_FILE} defines no module-level {BOOT_SMOKE_CASES_CONSTANT}"
    )


class _BootCell(NamedTuple):
    """A boot-smoke cell as it runs: the case it selects and the Python it installs."""

    case: str
    python: str

    def __str__(self) -> str:
        return f"{self.case} on Python {self.python or '(uv default)'}"


def _boot_smoke_matrix_cells(wf: dict[str, Any]) -> list[dict[str, Any]]:
    """The boot-smoke matrix's cells, each with its values, as GitHub expands them."""
    return _expanded_matrix(_jobs(wf)[BOOT_SMOKE_JOB]["strategy"]["matrix"])


def _boot_smoke_cell(wf: dict[str, Any], values: dict[str, Any]) -> _BootCell:
    """The case and the Python of the cell with *values*.

    The Python is the job's setup-uv ``python-version`` with the cell's values bound,
    not the cell's own ``python-version``: a cell that names 3.12 in a job whose setup
    step pins 3.11 runs on 3.11.
    """
    setups = [
        step
        for step in _jobs(wf)[BOOT_SMOKE_JOB]["steps"]
        if str(step.get("uses", "")).startswith(SETUP_UV_ACTION)
    ]
    assert len(setups) == 1, f"'{BOOT_SMOKE_JOB}' must install uv once; got {len(setups)}"
    python = _substitute(str((setups[0].get("with") or {}).get("python-version", "")), values)
    return _BootCell(str(values.get(BOOT_SMOKE_MATRIX_KEY, "")), python)


def _boot_smoke_cells(wf: dict[str, Any]) -> list[_BootCell]:
    return [_boot_smoke_cell(wf, values) for values in _boot_smoke_matrix_cells(wf)]


def _boot_smoke_cell_selection(
    wf: dict[str, Any], values: dict[str, Any]
) -> tuple[list[str], str | None]:
    """The paths and the ``-k`` expression the boot-smoke step hands pytest in the cell
    with *values*.

    Read the way the runner and bash read the step: the step's ``env`` binds the matrix
    values, and each ``$NAME`` on the pytest line expands from that env, to nothing when
    the step binds no such variable, as bash expands an unset one. The line quotes the
    expression in double quotes, where bash expands it. The step's other options
    (``-v``, ``--tb``) change nothing pytest collects. A ``-m`` or a ``-k`` spelt any
    other way is refused, because the selection here models one separate ``-k`` only.
    """
    step = _find_named_step(wf, BOOT_SMOKE_JOB, BOOT_SMOKE_STEP)
    assert "PYTEST_ADDOPTS" not in (step.get("env") or {}), (
        f"the '{BOOT_SMOKE_STEP}' step sets PYTEST_ADDOPTS, which can select tests this "
        "guard does not model; select on the pytest line"
    )
    env = {name: _substitute(str(value), values) for name, value in (step.get("env") or {}).items()}
    lines = [
        line for line in re.sub(r"\\\n[ \t]*", " ", step["run"]).splitlines() if "pytest" in line
    ]
    assert len(lines) == 1, f"the '{BOOT_SMOKE_STEP}' step has no single pytest line: {lines}"
    expanded = _SHELL_VAR_RE.sub(lambda m: env.get(m[1] or m[2], ""), lines[0])
    tokens = shlex.split(expanded)
    args = iter(tokens[tokens.index("pytest") + 1 :])
    paths: list[str] = []
    expr: str | None = None
    for arg in args:
        if not arg.startswith("-"):
            paths.append(arg)
            continue
        option, eq, value = arg.partition("=")
        assert option not in {"-m", "--keyword"} and not (
            option.startswith("-k") and option != "-k"
        ), f"the '{BOOT_SMOKE_STEP}' step selects with {arg!r}; this guard models `-k <expr>` only"
        if option in _PYTEST_VALUE_OPTIONS and not eq:
            value = next(args)
        if option == "-k":
            expr = value
    return paths, expr


#: Run as ``python -c`` from the repo root with a test module and an output path:
#: collects the module and writes, for each test (keyed by its id within the module),
#: the names a ``-k`` expression is matched against. Those names are pytest's own
#: ``KeywordMatcher.from_item`` of the collected item, which is what ``-k`` evaluates
#: in a run, so an expression evaluated against them here selects what it selects there.
_KEYWORD_NAMES_SCRIPT = """
import json
import sys

import pytest
from _pytest.mark import KeywordMatcher


class Record:
    def __init__(self):
        self.names = {}

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items):
        for item in items:
            test = item.nodeid.partition("::")[2]
            self.names[test] = sorted(KeywordMatcher.from_item(item)._names)


record = Record()
args = [sys.argv[1], "--collect-only", "-q", "-o", "addopts=", "-p", "no:cacheprovider"]
code = pytest.main(args, plugins=[record])
with open(sys.argv[2], "w", encoding="utf-8") as out:
    json.dump(record.names, out)
sys.exit(code)
"""


@functools.cache
def _boot_module_keyword_names(module: Path) -> dict[str, frozenset[str]]:
    """Each test *module* collects, by its id within the module, with the names ``-k``
    matches it on.

    Collected by pytest in a child process, so this module never imports the boot
    module. The child runs from the repo root, where the module's ``tests.*`` imports
    resolve as they do in a run. Keyed by the id after the module path, so a mutated
    copy collected from another directory is compared test for test.
    """
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "names.json"
        # Free of the outer run's options, diagnostics directory and coverage hand-off,
        # with a temporary root inside the scratch: a `PYTEST_ADDOPTS` deselecting slow
        # tests would empty the collection, and the outer run's event log is its own.
        env = outer_run_free_env(also_drop=(COVERAGE_HANDOFF_PREFIX,))
        env["PYTEST_DEBUG_TEMPROOT"] = scratch
        result = subprocess.run(
            [sys.executable, "-c", _KEYWORD_NAMES_SCRIPT, str(module), str(out)],
            cwd=CI_YML.parents[2],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        names = json.loads(out.read_text(encoding="utf-8"))
    return {test: frozenset(keywords) for test, keywords in names.items()}


def _boot_smoke_cells_by_test(wf: dict[str, Any], module: Path) -> dict[str, list[_BootCell]]:
    """Each test *module* collects, with the cells of the boot-smoke matrix that select it.

    Each cell's ``-k`` is evaluated against each test with pytest's own expression and
    matcher. An empty expression selects everything, as pytest applies no ``-k`` then.
    A cell the matrix holds twice is listed twice.
    """
    from _pytest.mark import KeywordMatcher
    from _pytest.mark.expression import Expression

    compiled: list[tuple[_BootCell, Expression | None]] = []
    for values in _boot_smoke_matrix_cells(wf):
        cell = _boot_smoke_cell(wf, values)
        paths, expr = _boot_smoke_cell_selection(wf, values)
        assert paths == [BOOT_SMOKE_TEST_FILE], (
            f"the '{BOOT_SMOKE_STEP}' step must run {BOOT_SMOKE_TEST_FILE} by path and "
            f"nothing else; in cell {cell} it runs {paths}"
        )
        stripped = (expr or "").lstrip()
        compiled.append((cell, Expression.compile(stripped) if stripped else None))
    return {
        test: [
            cell for cell, expr in compiled if expr is None or expr.evaluate(KeywordMatcher(names))
        ]
        for test, names in _boot_module_keyword_names(module).items()
    }


def test_boot_smoke_matrix_runs_every_case_the_module_parametrises(
    workflow: dict[str, Any],
) -> None:
    """The cases the matrix's cells name and the module's list have to be equal in
    both directions, and each direction fails differently. A case the module
    parametrises and no cell names is a set of tests selected by no cell, which
    passes silently; a case a cell names and the module does not selects nothing,
    which reds the lane with an empty run. A case may have a cell on more than
    one Python."""
    matrix = sorted({cell.case for cell in _boot_smoke_cells(workflow)})
    module = sorted(_boot_module_cases(_boot_module_source()))
    assert matrix == module, (
        f"the '{BOOT_SMOKE_JOB}' matrix in .github/workflows/ci.yml names "
        f"{matrix} while {BOOT_SMOKE_TEST_FILE} parametrises {module} — "
        f"a cell for every case, and no cell without one"
    )


def test_boot_smoke_matrix_runs_every_case__mutation_drops_a_matrix_case() -> None:
    """A case the module still parametrises but the matrix no longer names is
    the silent half: those tests are selected by no cell and nothing reds."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[BOOT_SMOKE_JOB]["strategy"]["matrix"][BOOT_SMOKE_MATRIX_KEY].remove("demo")
    with pytest.raises(AssertionError):
        test_boot_smoke_matrix_runs_every_case_the_module_parametrises(mutated)


def test_boot_smoke_matrix_runs_every_case__mutation_adds_a_case_no_test_names() -> None:
    """And the other direction: a cell whose ``-k`` matches nothing at all."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[BOOT_SMOKE_JOB]["strategy"]["matrix"][BOOT_SMOKE_MATRIX_KEY].append("not-a-case")
    with pytest.raises(AssertionError):
        test_boot_smoke_matrix_runs_every_case_the_module_parametrises(mutated)


def test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(
    workflow: dict[str, Any],
    module: Path = CI_YML.parents[2] / BOOT_SMOKE_TEST_FILE,
) -> None:
    """Every test the boot module collects is selected by a matrix cell, and by no
    two cells on the same Python.

    Derived rather than read off a spelling: the matrix is expanded as GitHub
    expands it, pytest collects the module, and each cell's ``-k`` (the step's own,
    with the cell's values bound) is evaluated against every collected test the way
    pytest evaluates it. A test selected by no cell runs nowhere while CI stays
    green: a test not parametrised over the cases, or one whose second parametrize
    puts more than the case into its id. A test selected by two cells on one Python
    pays its case's build twice for one result; the same test on two Pythons is two
    results. A cell that selects nothing reds its lane with an empty run.
    """
    by_test = _boot_smoke_cells_by_test(workflow, module)
    assert by_test, (
        f"{BOOT_SMOKE_TEST_FILE} collects no tests; either the module left or the collection broke"
    )
    unselected = sorted(test for test, cells in by_test.items() if not cells)
    doubled = {
        test: cells
        for test, cells in by_test.items()
        if len({cell.python for cell in cells}) < len(cells)
    }
    assert not unselected and not doubled, (
        f"each test of {BOOT_SMOKE_TEST_FILE} must be selected by a cell of "
        f"'{BOOT_SMOKE_JOB}', and by one cell per Python at most; selected by no cell: "
        f"{unselected}; selected by more than one cell on a Python: "
        + "; ".join(
            f"{test} -> {[str(cell) for cell in cells]}" for test, cells in sorted(doubled.items())
        )
    )
    idle = [
        str(cell)
        for cell in _boot_smoke_cells(workflow)
        if not any(cell in cells for cells in by_test.values())
    ]
    assert idle == [], (
        f"the '{BOOT_SMOKE_JOB}' cells {idle} select no test of {BOOT_SMOKE_TEST_FILE}, "
        f"so each reds its lane with an empty run"
    )


def test_every_boot_smoke_test_runs_in_one_cell__mutation_drops_the_include() -> None:
    """The matrix's ``include:`` cells are its own business: without them every
    test is still selected, once on each Python it runs on."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[BOOT_SMOKE_JOB]["strategy"]["matrix"].pop("include", None)
    test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(mutated)


def test_every_boot_smoke_test_runs_in_one_cell__mutation_adds_a_second_cell() -> None:
    """An ``include:`` entry written twice is two cells on one Python, each building
    the case: the entry fits no cell of the product, so GitHub adds it as a cell of
    its own both times (actionlint accepts the workflow)."""
    mutated = copy.deepcopy(_load_workflow())
    include = _jobs(mutated)[BOOT_SMOKE_JOB]["strategy"]["matrix"]["include"]
    assert include, "the matrix has no include entry to repeat — mutation is stale"
    include.append(dict(include[-1]))
    with pytest.raises(AssertionError, match="one cell per Python"):
        test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(mutated)


def test_every_boot_smoke_test_runs_in_one_cell__mutation_pins_the_python() -> None:
    """A cell is on the Python its job installs, not the one its values name: with
    the setup step pinned, a cell that names another Python repeats a case on the
    pinned one."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[BOOT_SMOKE_JOB]["steps"]
    setup = next(
        i for i, step in enumerate(steps) if str(step.get("uses", "")).startswith(SETUP_UV_ACTION)
    )
    pythons = {
        _boot_smoke_cell(mutated, values).python for values in _boot_smoke_matrix_cells(mutated)
    }
    assert len(pythons) > 1, "the matrix runs one Python; this mutation proves nothing"
    steps[setup] = {**steps[setup], "with": {**steps[setup]["with"], "python-version": "3.11"}}
    with pytest.raises(AssertionError, match="one cell per Python"):
        test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(mutated)


def test_every_boot_smoke_test_runs_in_one_cell__mutation_adds_an_exclude() -> None:
    """An ``exclude:`` is refused rather than read past: the expansion would
    count the cells it removes."""
    mutated = copy.deepcopy(_load_workflow())
    matrix = _jobs(mutated)[BOOT_SMOKE_JOB]["strategy"]["matrix"]
    matrix["exclude"] = [{BOOT_SMOKE_MATRIX_KEY: "demo"}]
    with pytest.raises(AssertionError, match="exclude"):
        test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(mutated)


@pytest.mark.parametrize(
    ("selector", "mutant"),
    [
        # A bare `-k "demo"` matches by substring: the demo cell also selects, and
        # builds, every `[demo-app]` test.
        ('-k "[$CASE]"', '-k "$CASE"'),
        # No `-k` at all: every cell runs the whole file and stays green doing it.
        (' -k "[$CASE]"', ""),
    ],
    ids=["drops-the-brackets", "drops-the-selector"],
)
def test_every_boot_smoke_test_runs_in_one_cell__mutation_changes_the_selector(
    selector: str, mutant: str
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, BOOT_SMOKE_JOB, BOOT_SMOKE_STEP)
    original = step["run"]
    step["run"] = original.replace(selector, mutant)
    assert step["run"] != original, "no such selector in the step — mutation is stale"
    with pytest.raises(AssertionError, match="one cell per Python"):
        test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(mutated)


@pytest.mark.parametrize("binding", ["hello-world", None], ids=["binds-a-constant", "drops-it"])
def test_every_boot_smoke_test_runs_in_one_cell__mutation_unbinds_the_case_env(
    binding: str | None,
) -> None:
    """A selector reading a variable the step does not bind to the matrix value
    selects the same tests in every cell, or none in any."""
    mutated = copy.deepcopy(_load_workflow())
    env = _find_named_step(mutated, BOOT_SMOKE_JOB, BOOT_SMOKE_STEP)["env"]
    assert env.pop(BOOT_SMOKE_CASE_ENV) == f"${{{{ matrix.{BOOT_SMOKE_MATRIX_KEY} }}}}", (
        "the step binds the variable some other way — mutation is stale"
    )
    if binding is not None:
        env[BOOT_SMOKE_CASE_ENV] = binding
    with pytest.raises(AssertionError, match="one cell per Python"):
        test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(mutated)


#: Tests added to the boot module that no cell selects, each a way it happens.
_CELL_FREE_ADDITIONS = (
    # A second parametrize over the cases: ids such as `[stdio-demo]`, which the
    # exact `[<case>]` of no cell matches.
    '\n\n@pytest.mark.parametrize("case", CASES, scope="module")\n'
    '@pytest.mark.parametrize("transport", ["stdio", "http"])\n'
    "def test_a_second_parametrize(case: str, transport: str) -> None:\n"
    "    pass\n",
    # A new test that forgets the case parametrize, so its id carries no case.
    "\n\ndef test_a_case_free_test() -> None:\n    pass\n",
    # The same one indent deeper: a method carries no case in its id either.
    "\n\nclass TestCaseFree:\n    def test_a_case_free_method(self) -> None:\n        pass\n",
)


def test_every_boot_smoke_test_runs_in_one_cell__mutation_adds_tests_no_cell_selects(
    tmp_path: Path,
) -> None:
    """The module, collected with each addition, reports exactly the added tests as
    selected by no cell, and nothing else."""
    source = _boot_module_source()
    mutated = tmp_path / Path(BOOT_SMOKE_TEST_FILE).name
    mutated.write_text(source + "".join(_CELL_FREE_ADDITIONS), encoding="utf-8")
    workflow = _load_workflow()
    with pytest.raises(AssertionError, match="one cell per Python"):
        test_every_boot_smoke_test_runs_in_one_matrix_cell_per_python(workflow, mutated)
    unselected = {
        test for test, cells in _boot_smoke_cells_by_test(workflow, mutated).items() if not cells
    }
    assert unselected == {
        *(
            f"test_a_second_parametrize[{transport}-{case}]"
            for case in _boot_module_cases(source)
            for transport in ("stdio", "http")
        ),
        "test_a_case_free_test",
        "TestCaseFree::test_a_case_free_method",
    }


#: The boot-smoke Python whose cells carry no Python in their check names.
BOOT_SMOKE_UNNAMED_PYTHON = "3.11"


def test_boot_smoke_cells_keep_their_check_names(workflow: dict[str, Any]) -> None:
    """Each boot-smoke cell renders a check name of its own, read through
    ``_rendered_names``, the model the gates' prefix checks run over every job. A
    3.11 cell keeps the name the job gave it before it ran a second Python,
    ``… — <case>``, which branch protection may require; a cell on another Python
    appends ``(Python <version>)``."""
    job = _jobs(workflow)[BOOT_SMOKE_JOB]
    expected = [
        f"Preset Build + MCP Boot — {cell[BOOT_SMOKE_MATRIX_KEY]}"
        + (
            ""
            if cell.get("python-version") == BOOT_SMOKE_UNNAMED_PYTHON
            else f" (Python {cell.get('python-version')})"
        )
        for cell in _boot_smoke_matrix_cells(workflow)
    ]
    rendered = _rendered_names(job)
    assert rendered == expected, f"'{BOOT_SMOKE_JOB}' renders {rendered}, not {expected}"
    assert len(set(expected)) == len(expected), f"two boot-smoke cells share a name: {expected}"


@pytest.mark.parametrize(
    ("cell", "rendered"),
    [
        ({"case": "demo", "python-version": "3.11"}, "Boot — demo"),
        ({"case": "demo", "python-version": "3.12"}, "Boot — demo (Python 3.12)"),
    ],
    ids=["condition-false", "condition-true"],
)
def test_render_name_evaluates_the_python_suffix(cell: dict[str, Any], rendered: str) -> None:
    name = (
        "Boot — ${{ matrix.case }}${{ matrix.python-version != '3.11' && "
        "format(' (Python {0})', matrix.python-version) || '' }}"
    )
    assert _render_name(name, cell) == rendered


def test_render_name_refuses_an_expression_it_does_not_evaluate() -> None:
    with pytest.raises(AssertionError, match="does not evaluate"):
        _render_name("Boot — ${{ matrix.case || 'none' }}", {"case": "demo"})


# ---------------------------------------------------------------------------
# A file the unit lane ignores by name runs somewhere that is not gated
# ---------------------------------------------------------------------------

#: Files the unit lane drops from its sweep that are NOT subject to the rule
#: below, each with the reason. A file named here runs somewhere that does not
#: run on every event the unit lane does, which is the deliberate trade in each
#: case:
#:
#:  * every live module scripts/va/live_ca/gate.py runs — its Channel Access
#:    suites, and in --pva mode its PVAccess suites too — runs one pytest
#:    process per module through that gate, in a step of the serial-suites
#:    job that is gated on Linux. libca is process-global and not
#:    thread-safe, so a shared xdist worker is precisely what they cannot have,
#:    and the gate — not a path in a run step — is what proves they ran.
UNIT_LANE_IGNORE_EXEMPTIONS = frozenset(
    {
        "tests/va/test_apply_fault.py",
        "tests/va/test_lume_pva_seam.py",
        "tests/va/test_timed_passes_live.py",
        "tests/va/test_injection_live.py",
        "tests/va/test_turn_by_turn_live.py",
        "tests/va/test_unreachable_channels_live.py",
        "tests/va/test_server_fleet_live.py",
        "tests/va/test_put_kinds_live.py",
        "tests/va/test_put_record_live.py",
        "tests/va/test_waveform_stream_live.py",
    }
)

#: An `--ignore=` argument on a pytest invocation.
_IGNORE_ARG_RE = re.compile(r"--ignore=(\S+)")


def _unit_lane_ignored_files(wf: dict[str, Any]) -> list[str]:
    """Files the unit lane's own pytest line drops by name, minus the exemptions.

    Only paths ending in ``.py`` are subject to the rule. A directory ignore is a
    different statement — ``tests/e2e`` names a suite with a whole set of lanes of its
    own and a conftest that refuses to run outside them — and it is not a file that
    could be hosted by one job.
    """
    return sorted(
        path
        for path in _IGNORE_ARG_RE.findall(_unit_test_pytest_line(wf))
        if path.endswith(".py") and path not in UNIT_LANE_IGNORE_EXEMPTIONS
    )


def _unconditional_hosts(wf: dict[str, Any], path: str) -> list[str]:
    """Jobs that run *path* by name with nothing gating the job or the step.

    Both gates are read, because either alone reinstates the hole the ignore would
    otherwise open: a job with an ``if:`` runs on a subset of the events the unit lane
    runs on, and so does an unconditional job whose step is gated on a matrix cell.

    ``--ignore=`` arguments are stripped from a step's text before the search. A lane
    that declines to run a file names it exactly as literally as one that runs it, and
    reading the first as coverage would let any file be hosted by whichever lane
    dropped it.
    """
    hosts = []
    for name, job in _jobs(wf).items():
        if name == UNIT_TEST_JOB or "if" in job:
            continue
        for step in job.get("steps", []):
            if "if" in step:
                continue
            if path in _IGNORE_ARG_RE.sub("", str(step.get("run", ""))):
                hosts.append(name)
                break
    return sorted(hosts)


def test_every_file_the_unit_lane_ignores_runs_in_an_unconditional_job(
    workflow: dict[str, Any],
) -> None:
    """An ignore is the one way to stop running a test that reports nothing and
    reds nothing: no skip, no summary line, every check still green. So each
    one has to name a file that some unconditional job runs by name. The
    exemptions above are the entries for which that is deliberately untrue, and
    they are listed with their reasons rather than skipped."""
    ignored = _unit_lane_ignored_files(workflow)
    assert ignored, (
        f"the '{UNIT_TEST_JOB}' lane's pytest line names no file outside "
        f"{sorted(UNIT_LANE_IGNORE_EXEMPTIONS)} — either this scan or the shape of that "
        f"line has gone stale, and the rule below is holding nothing"
    )
    unhosted = [path for path in ignored if not _unconditional_hosts(workflow, path)]
    assert unhosted == [], (
        f"the '{UNIT_TEST_JOB}' lane ignores {unhosted} and no unconditional job runs "
        f"them by name, so they run on fewer events than the lane does — or on none. "
        f"Give each one a job that carries no `if:` and a step that carries none "
        f"either, or add it to UNIT_LANE_IGNORE_EXEMPTIONS beside its reason."
    )


def test_every_ignored_file_has_a_host__mutation_drops_the_host_step() -> None:
    """A file whose only unconditional host step is deleted is ignored by the
    lane and run by nothing at all."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[BOOT_SMOKE_JOB]["steps"]
    _jobs(mutated)[BOOT_SMOKE_JOB]["steps"] = [
        step for step in steps if step.get("name") != BOOT_SMOKE_STEP
    ]
    assert len(_jobs(mutated)[BOOT_SMOKE_JOB]["steps"]) == len(steps) - 1, (
        f"no step named {BOOT_SMOKE_STEP!r} in {BOOT_SMOKE_JOB} — mutation is stale"
    )
    assert _unconditional_hosts(mutated, "tests/integration/test_preset_static.py"), (
        "the other ignored module must keep its host, or the mutation proves nothing "
        "about the one it removed"
    )
    with pytest.raises(AssertionError):
        test_every_file_the_unit_lane_ignores_runs_in_an_unconditional_job(mutated)


def test_every_ignored_file_has_a_host__mutation_gates_the_host_job() -> None:
    """The dangerous half: the step still names the file, so the file still
    appears to have a home — it just stopped being read on most events."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[PARSE_ONLY_JOB]["if"] = "github.event_name == 'pull_request'"
    hosting = [
        step
        for step in _jobs(mutated)[PARSE_ONLY_JOB]["steps"]
        if "tests/integration/test_preset_static.py" in str(step.get("run", ""))
    ]
    assert len(hosting) == 1 and "if" not in hosting[0], (
        f"expected one ungated step naming the file in {PARSE_ONLY_JOB}; got {hosting}"
    )
    with pytest.raises(AssertionError):
        test_every_file_the_unit_lane_ignores_runs_in_an_unconditional_job(mutated)


def test_every_ignored_file_has_a_host__mutation_gates_the_host_step() -> None:
    """A gate on the step is the same hole as a gate on the job: the file is
    read on a subset of the events the unit lane would have read it on."""
    mutated = copy.deepcopy(_load_workflow())
    assert "if" not in _jobs(mutated)[BOOT_SMOKE_JOB], (
        f"{BOOT_SMOKE_JOB} already carries an `if:` — mutation is stale"
    )
    _find_named_step(mutated, BOOT_SMOKE_JOB, BOOT_SMOKE_STEP)["if"] = (
        "matrix.case == 'hello-world'"
    )
    with pytest.raises(AssertionError):
        test_every_file_the_unit_lane_ignores_runs_in_an_unconditional_job(mutated)


def test_every_ignored_file_has_a_host__mutation_a_host_that_only_ignores_the_file() -> None:
    """A lane that spells a file in an ``--ignore=`` (the shared e2e lane, given
    one here) must not be read as covering it by a substring search of its step.

    That lane's own job gate is lifted first, and the step naming the file is
    checked to carry none either, so what keeps the lane out of the hosts is the
    stripping under test and not a gate that would have excluded it anyway.
    """
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, E2E_TESTS_JOB, "Run E2E tests")
    step["run"] = step["run"].replace("tests/e2e/ ", f"tests/e2e/ --ignore={TEAMS_TEST_FILE} ", 1)
    assert TEAMS_TEST_FILE in step["run"], "the shared lane's sweep moved; this probe is stale"
    del _jobs(mutated)[E2E_TESTS_JOB]["if"]
    naming = [
        step
        for step in _jobs(mutated)[E2E_TESTS_JOB]["steps"]
        if TEAMS_TEST_FILE in str(step.get("run", ""))
    ]
    assert naming and all("if" not in step for step in naming), (
        f"expected an ungated step naming {TEAMS_TEST_FILE} in {E2E_TESTS_JOB}, or the "
        f"probe passes on the gate rather than on the stripping; got {naming}"
    )
    assert E2E_TESTS_JOB not in _unconditional_hosts(mutated, TEAMS_TEST_FILE)


def test_every_ignored_file_has_a_host__mutation_an_unhosted_ignore_is_reported() -> None:
    """A new ignore with no host anywhere must come back named, not swallowed
    by the entries that do have one."""
    mutated = copy.deepcopy(_load_workflow())
    orphan = "tests/integration/test_nothing_else_runs_this.py"
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    line = _unit_test_pytest_line(mutated)
    step["run"] = step["run"].replace(line, f"{line} --ignore={orphan}")
    ignored = _unit_lane_ignored_files(mutated)
    assert orphan in ignored, "the appended ignore did not reach the scan"
    unhosted = [path for path in ignored if not _unconditional_hosts(mutated, path)]
    assert unhosted == [orphan]


#: The module that builds every shipped preset.
PRESET_BUILD_TEST_FILE = "tests/integration/test_preset_build.py"


def test_the_preset_build_runs_in_the_static_job_and_not_in_the_unit_lane(
    workflow: dict[str, Any],
) -> None:
    """Every preset is built once per event, by the preset static checks job, rather
    than once per cell of the unit lane's matrix."""
    assert PRESET_BUILD_TEST_FILE in _unit_lane_ignored_files(workflow)
    assert _unconditional_hosts(workflow, PRESET_BUILD_TEST_FILE) == [PARSE_ONLY_JOB]


# ---------------------------------------------------------------------------
# Coverage is measured on a cell where PEP 669 tracing is actually available
# ---------------------------------------------------------------------------


#: Below this, ``coverage.py`` cannot use ``sys.monitoring`` and silently falls
#: back to the C trace function. See ``coverage/core.py``: ``pep669`` is a bare
#: ``hasattr(sys, "monitoring")`` check, so the fallback is a warning, not an
#: error, and the lane just pays ~2x for identical numbers.
SYSMON_MIN_PYTHON = (3, 12)

#: The env var that opts into PEP 669 tracing. Not self-enabling until 3.14
#: (``coverage/env.py``: ``SYSMON_DEFAULT``), so on 3.12/3.13 it must be set
#: explicitly or the slow core is chosen by default.
SYSMON_ENV = ("COVERAGE_CORE", "sysmon")

CODECOV_STEP = "Upload coverage reports to Codecov"


def _coverage_cell_version(wf: dict[str, Any]) -> str:
    """The Python version whose ubuntu cell builds a non-empty ``COV_ARGS``."""
    step = _find_named_step(wf, UNIT_TEST_JOB, "Run unit tests")
    assert (step.get("env") or {}).get("PYTHON_VERSION") == "${{ matrix.python-version }}"
    found = re.findall(r'\[\s+"\$PYTHON_VERSION"\s*=\s*"(\d+\.\d+)"', step["run"])
    assert len(found) == 1, f"expected one coverage-cell guard in the run block; got {found}"
    return found[0]


def _codecov_upload_version(wf: dict[str, Any]) -> str:
    """The Python version the Codecov upload step is gated on."""
    condition = _find_named_step(wf, UNIT_TEST_JOB, CODECOV_STEP)["if"]
    found = re.findall(r"matrix\.python-version\s*==\s*'(\d+\.\d+)'", condition)
    assert len(found) == 1, f"expected one version gate on {CODECOV_STEP!r}; got {found}"
    return found[0]


def test_coverage_cell_and_codecov_upload_name_the_same_version(
    workflow: dict[str, Any],
) -> None:
    """One cell writes ``coverage.xml``; one cell uploads it. If they drift
    apart the upload runs on a cell that produced no file, and
    ``fail_ci_if_error: false`` turns that into a silent coverage blackout --
    green lane, no report, nobody notified. The two conditions are written out
    separately in YAML and cannot reference each other, so this is the only
    thing holding them together."""
    measured = _coverage_cell_version(workflow)
    uploaded = _codecov_upload_version(workflow)
    assert measured == uploaded, (
        f"the coverage cell measures on Python {measured} but the {CODECOV_STEP!r} step "
        f"is gated on {uploaded} -- coverage.xml would be written by one cell and looked "
        f"for by another. Move both, in .github/workflows/ci.yml."
    )


def test_coverage_cell_can_use_pep669_tracing(workflow: dict[str, Any]) -> None:
    """The coverage cell must sit on an interpreter where ``sys.monitoring``
    exists. Measuring on the floor version looks tidy and costs ~2x the lane's
    wall clock: coverage refuses sysmon below 3.12 with a warning and uses the
    C tracer instead, which is how this lane came to run 36 minutes next to a
    14-minute sibling running the same tests."""
    measured = _coverage_cell_version(workflow)
    parsed = tuple(int(part) for part in measured.split("."))
    assert parsed >= SYSMON_MIN_PYTHON, (
        f"coverage is measured on Python {measured}, below the "
        f"{'.'.join(map(str, SYSMON_MIN_PYTHON))} that `sys.monitoring` requires -- the "
        f"lane is paying the C tracer's overhead for identical numbers."
    )


def test_coverage_cell_arms_the_sysmon_core(workflow: dict[str, Any]) -> None:
    """Being eligible for PEP 669 is not the same as using it: coverage only
    defaults to sysmon at 3.14+, so on 3.12/3.13 the env var is what actually
    selects it. Dropping it re-buys the 2x without changing a single flag."""
    env = _find_named_step(workflow, UNIT_TEST_JOB, "Run unit tests").get("env", {})
    name, value = SYSMON_ENV
    assert env.get(name) == value, (
        f"the 'Run unit tests' step must set {name}: {value} -- without it coverage.py "
        f"picks the C tracer by default below Python 3.14. Found {env.get(name)!r}."
    )


def test_coverage_cell_is_a_version_the_matrix_actually_runs(workflow: dict[str, Any]) -> None:
    """A coverage cell naming a version absent from the matrix measures
    nothing at all, and would fail none of the pins above."""
    versions = workflow["jobs"][UNIT_TEST_JOB]["strategy"]["matrix"]["python-version"]
    measured = _coverage_cell_version(workflow)
    assert measured in versions, (
        f"coverage is measured on Python {measured}, which the matrix does not run "
        f"({versions}) -- no cell would produce coverage.xml."
    )


def test_coverage_cell_pins__mutation_versions_drift_apart() -> None:
    """The failure this set exists for: someone moves one condition and not
    the other."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, CODECOV_STEP)
    original = step["if"]
    step["if"] = original.replace("'3.12'", "'3.11'")
    assert step["if"] != original, "Codecov version gate not found -- mutation is stale"
    assert _coverage_cell_version(mutated) != _codecov_upload_version(mutated)


def test_coverage_cell_pins__mutation_back_to_the_floor_version() -> None:
    """Reverting the cell to 3.11 must fail the PEP 669 pin rather than pass
    quietly -- the whole point is that the slow path is invisible at runtime."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace('"$PYTHON_VERSION" = "3.12" ]', '"$PYTHON_VERSION" = "3.11" ]')
    assert step["run"] != original, "coverage-cell guard not found -- mutation is stale"
    assert _coverage_cell_version(mutated) == "3.11"


def _conftest_source() -> str:
    return SCHEDULER_SOURCE.read_text(encoding="utf-8")


def _hook_source(source: str) -> str:
    """Source of the top-level ``pytest_xdist_make_scheduler`` definition, or
    ``""`` if it is not defined.

    Parsed with ``ast`` rather than grepped because the explanatory comment
    above the hook also spells "loadgroup": a whole-file substring search
    would stay green after the guard itself was deleted.
    """
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == SCHEDULER_HOOK:
            return ast.get_source_segment(source, node) or ""
    return ""


def _missing_scheduler_parts(source: str) -> list[str]:
    """Which parts of the scheduler override are absent (empty = all present)."""
    hook = _hook_source(source)
    present = {
        f"def {SCHEDULER_HOOK}": bool(hook),
        f"class {SCHEDULER_CLASS}": f"class {SCHEDULER_CLASS}(" in source,
        "loadgroup guard": 'getoption("dist"' in hook and "loadgroup" in hook,
        f"returns {SCHEDULER_CLASS}": f"{SCHEDULER_CLASS}(config, log)" in hook,
    }
    return [label for label, ok in present.items() if not ok]


def test_conftest_defines_the_loadgroup_scheduler_override() -> None:
    """Source-level counterpart to the ci.yml pin above. `--dist loadgroup` is
    only safe for this suite because the conftests replace stock
    ``LoadGroupScheduling`` — which gives every unmarked nodeid its own scope
    — with one that falls back to file scope. Deleting the override while
    leaving the CI flag in place would parallelize the lane per-test again,
    silently, and the failures would land as intermittent reds in unrelated
    PRs."""
    assert _missing_scheduler_parts(_conftest_source()) == []


def test_both_conftests_import_the_scheduler_override() -> None:
    """The override is defined in the harness, and pytest calls a hook only from
    a conftest or a registered plugin. A conftest that stopped importing it
    would hand its tree back to stock scheduling while the definition above
    still passed."""
    for conftest in SCHEDULER_CONFTESTS:
        imported = {
            alias.name
            for node in ast.parse(conftest.read_text(encoding="utf-8")).body
            if isinstance(node, ast.ImportFrom) and node.module == SCHEDULER_MODULE
            for alias in node.names
        }
        assert SCHEDULER_HOOK in imported, f"{conftest} does not import {SCHEDULER_HOOK}"


def test_conftest_scheduler_override__mutation_renames_hook() -> None:
    """A hook pytest never calls is the same as no hook at all: renaming the
    definition must be reported, not papered over by the class still being
    defined below it."""
    source = _conftest_source()
    mutated = source.replace(f"def {SCHEDULER_HOOK}(", f"def _disabled_{SCHEDULER_HOOK}(")
    assert mutated != source, (
        f"no `def {SCHEDULER_HOOK}(` in {SCHEDULER_SOURCE} — mutation is stale"
    )
    assert _missing_scheduler_parts(mutated) == [
        f"def {SCHEDULER_HOOK}",
        "loadgroup guard",
        f"returns {SCHEDULER_CLASS}",
    ]


def test_conftest_scheduler_override__mutation_drops_loadgroup_guard() -> None:
    """The guard returns None for every dist mode but ``loadgroup``, which is
    what keeps the e2e lane's ``--dist loadfile`` (and ad-hoc ``load`` /
    ``worksteal`` runs) on stock xdist. Deleting it would silently widen the
    override's reach beyond the lane it was written for."""
    source = _conftest_source()
    mutated = _drop_lines(
        source,
        lambda line: 'getoption("dist"' in line,
        f"no dist-option guard in {SCHEDULER_SOURCE}",
    )
    assert _missing_scheduler_parts(mutated) == ["loadgroup guard"]


# ---------------------------------------------------------------------------
# Lane-leaving markers: out of the parallel lane, into a serial step
# ---------------------------------------------------------------------------

# Some tests read the machine as much as the code. ``tests/pty/`` runs osprey's
# own verbs on a real terminal and asserts that a spinner ADVANCED between two
# frames; a ``wallclock`` test reads a wall clock, for a latency budget or a
# readiness window. Beside three loaded xdist workers both measure the workers,
# so each marker is handed out of the four-worker lane and given a serial step
# of its own.
#
# Both halves of that handover are silently droppable, in opposite directions,
# which is why each is pinned here for every row of LANE_LEAVING_MARKERS. Lose
# the deselection and the tests go back to running beside loaded workers, where
# they do not fail now but flake in someone else's PR weeks later. Lose the step
# and they run nowhere at all, with every check still green: the same "an
# unnamed suite never runs" shape the rest of this module exists to prevent.

_ROW_IDS = [row.marker for row in LANE_LEAVING_MARKERS]
_HOSTED = [(row, host) for row in LANE_LEAVING_MARKERS for host in row.hosts]
_HOSTED_IDS = [f"{row.marker}-{host.job}" for row, host in _HOSTED]
_HOSTS = [host for _, host in _HOSTED]

#: A pytest invocation in a ci.yml run block, in both spellings the file uses,
#: or in the command a check-command call there resolves to.
_CI_PYTEST_RE = re.compile(
    r"(?:uv run (?:--no-sync )?|" + re.escape(f"{CHECK_UV_RUN} ") + r")pytest\b"
)
#: Where one shell command ends and the next (or a pipe) begins: a separator
#: outside quotes, so a quoted argument such as ``--no-skips-message "a; b"`` is kept whole.
_SHELL_SEPARATOR_RE = re.compile(r"""(?:\|\||&&|[|;])(?=(?:[^"']|"[^"]*"|'[^']*')*$)""")


def _ci_pytest_invocations(wf: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Every pytest invocation in ci.yml as ``(job, step, command)``.

    Everything from a ``#`` onward is dropped first, so a flag parked in a shell
    comment never counts (the same safe-direction split
    ``_unit_test_pytest_line`` makes). Backslash continuations are joined, so an
    invocation whose paths sit on the following lines is read whole. A step may
    hold more than one invocation; each is returned, cut at the next shell
    separator.
    """
    found = []
    for job, spec in _jobs(wf).items():
        for step in spec.get("steps") or []:
            run = step.get("run")
            if not run:
                continue
            text = "\n".join(line.split("#", 1)[0] for line in str(run).splitlines())
            text = re.sub(r"\\[ \t]*\n", " ", text)
            for line in text.splitlines():
                for match in _CI_PYTEST_RE.finditer(line):
                    command = _SHELL_SEPARATOR_RE.split(line[match.start() :], maxsplit=1)[0]
                    found.append((job, str(step.get("name", "")), command.strip()))
    return found


def _invocation_reaches(command: str, test_file: str) -> bool:
    """Whether *command* collects *test_file*.

    A path argument covers the file when the file is it or lies under it; a
    ``--ignore=`` argument takes it back out, and so does an ``--ignore-glob=``
    pattern that matches it or a directory above it. An invocation whose only path is
    a bare variable (``$E2E_FILTER``) is an operator-chosen debug path on a
    manual dispatch, not a lane, and reaches nothing here; an invocation with
    no path at all collects ``testpaths``, which is ``tests`` and the
    packages' own suites (:data:`PACKAGE_TEST_ROOTS`).
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    paths = [t for t in tokens if t == "tests" or t.startswith(("tests/", "packages/"))]
    ignores = [t.removeprefix("--ignore=") for t in tokens if t.startswith("--ignore=")]
    globs = [t.removeprefix("--ignore-glob=") for t in tokens if t.startswith("--ignore-glob=")]
    if not paths:
        if any(t.startswith("$") for t in tokens):
            return False
        paths = ["tests", *PACKAGE_TEST_ROOTS]

    def _covers(path: str) -> bool:
        path = path.split("::", 1)[0].rstrip("/")
        return test_file == path or test_file.startswith(f"{path}/")

    def _globbed(pattern: str) -> bool:
        parts = test_file.split("/")
        return any(
            fnmatch.fnmatchcase("/".join(parts[:n]), pattern) for n in range(1, len(parts) + 1)
        )

    return (
        any(_covers(p) for p in paths)
        and not any(_covers(i) for i in ignores)
        and not any(_globbed(g) for g in globs)
    )


def _carriers(row: LaneLeavingMarker, sources: dict[str, str]) -> list[str]:
    """Test files whose source carries the row's marker. Text scan, not a
    collection run: this module runs in the parallel lane, and importing the
    marked modules would need their optional dependencies."""
    pattern = row.mark_re()
    return sorted(name for name, source in sources.items() if pattern.search(source))


def _unhosted_carriers(row: LaneLeavingMarker, sources: dict[str, str]) -> list[str]:
    """Marked files no host step's path reaches (empty = all reachable)."""
    return [
        name
        for name in _carriers(row, sources)
        if not any(name.startswith(host.path) for host in row.hosts)
    ]


def _sole_marker(command: str) -> str | None:
    """The one marker an invocation's ``-m`` expression names, when it names
    nothing else; such an invocation collects only that marker's tests."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    for flag, expression in itertools.pairwise(tokens):
        if flag == "-m":
            return expression if re.fullmatch(r"\w+", expression) else None
    return None


def _undeselected_reaches(
    wf: dict[str, Any], row: LaneLeavingMarker, sources: dict[str, str]
) -> list[str]:
    """Non-host invocations that reach a marked file without deselecting the
    marker (empty = the row's tests run in its hosts and nowhere else).

    An invocation that selects one other marker alone reaches a marked file
    only when the file carries that marker too."""
    hosts = {(host.job, host.step) for host in row.hosts}

    def _selects(command: str, name: str) -> bool:
        sole = _sole_marker(command)
        if sole is None or sole == row.marker:
            return True
        return re.search(rf"pytest\.mark\.{re.escape(sole)}\b", sources[name]) is not None

    carriers = _carriers(row, sources)
    return [
        f"{job} · {step}: {command}"
        for job, step, command in _ci_pytest_invocations(wf)
        if (job, step) not in hosts
        and any(_invocation_reaches(command, f) and _selects(command, f) for f in carriers)
        and row.deselect_term() not in command
    ]


def _host_invocations(wf: dict[str, Any], host: SerialHost) -> list[str]:
    _find_named_step(wf, host.job, host.step)
    return [
        command
        for job, step, command in _ci_pytest_invocations(wf)
        if (job, step) == (host.job, host.step)
    ]


def _per_pr_hosts(wf: dict[str, Any], row: LaneLeavingMarker) -> tuple[SerialHost, ...]:
    """The row's hosts whose job gates the merge (``all-checks-passed.needs``).

    A host outside the merge gate runs on demand, so nothing a pull request
    triggers times its files; a local mirror owes exactly the files under the
    hosts this returns."""
    needs = set(_jobs(wf)[GATE_JOB]["needs"])
    return tuple(host for host in row.hosts if host.job in needs)


def _registered_markers(pyproject: dict[str, Any]) -> list[str]:
    """The marker NAMES declared in ``[tool.pytest.ini_options]``, without the
    ``name: description`` prose after the first colon."""
    declared = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    return [entry.split(":", 1)[0].strip() for entry in declared]


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_lane_leaving_marker_is_registered(
    row: LaneLeavingMarker, pyproject: dict[str, Any]
) -> None:
    """ci.yml and the scripts name the marker as a bare string, and pyproject
    is the only place that says what it means. Unregistered, the marked files
    collect with an unknown-mark warning under the lane's own invocation and
    error outright under ``--strict-markers``, while the deselection and the
    selection go on matching nothing but each other."""
    assert row.marker in _registered_markers(pyproject), (
        f"register the '{row.marker}' marker in [tool.pytest.ini_options].markers; "
        f"ci.yml selects and deselects it by name"
    )


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_lane_leaving_marker_is_registered__mutation_drops_it(row: LaneLeavingMarker) -> None:
    mutated = _load_pyproject()
    ini = mutated["tool"]["pytest"]["ini_options"]
    original = ini["markers"]
    ini["markers"] = [e for e in original if e.split(":", 1)[0].strip() != row.marker]
    assert ini["markers"] != original, "marker not registered; mutation is stale"
    with pytest.raises(AssertionError):
        test_lane_leaving_marker_is_registered(row, mutated)


@functools.cache
def _test_tree_paths() -> tuple[Path, ...]:
    """Every ``test_*.py`` path under ``tests/`` and the packages' own suites
    (:data:`PACKAGE_TEST_ROOTS`), walked once per process."""
    root = CI_YML.parents[2]
    return tuple(
        path for tree in ("tests", *PACKAGE_TEST_ROOTS) for path in (root / tree).rglob("test_*.py")
    )


@functools.cache
def _test_tree_sources() -> dict[Path, str]:
    """The source of every path in ``_test_tree_paths``, read once per process.

    Callers must not mutate the returned dict; ``_test_module_sources`` hands
    out a fresh one.
    """
    return {path: path.read_text(encoding="utf-8") for path in _test_tree_paths()}


def _e2e_test_sources() -> dict[Path, str]:
    """The ``tests/e2e/**/test_*.py`` subset of ``_test_tree_sources``."""
    e2e_dir = CI_YML.parents[2] / "tests" / "e2e"
    return {path: src for path, src in _test_tree_sources().items() if path.is_relative_to(e2e_dir)}


def _test_module_sources() -> dict[str, str]:
    """Every test module under ``tests/``, keyed by repo-relative posix path.

    This module excludes itself: it is the scanner, and its own source spells
    the markers it searches for: in the table above, in these docstrings, and
    in the synthetic files the mutations below invent. A scanner that found
    itself would report a permanent false positive.
    """
    root = CI_YML.parents[2]
    me = Path(__file__).resolve()
    return {
        path.relative_to(root).as_posix(): source
        for path, source in _test_tree_sources().items()
        if path.resolve() != me
    }


def _check_carried(row: LaneLeavingMarker, sources: dict[str, str]) -> None:
    assert _carriers(row, sources), (
        f"no test file carries {row.marker!r} any more. Either its last test was "
        f"removed (drop the row and its serial step with it) or the marker scan broke"
    )


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_lane_leaving_marker_is_carried(row: LaneLeavingMarker) -> None:
    """A row whose marker no test carries is wiring for nothing: a serial step
    that selects zero tests and a deselection that guards no file."""
    _check_carried(row, _test_module_sources())


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_lane_leaving_marker_is_carried__mutation_drops_the_carriers(
    row: LaneLeavingMarker,
) -> None:
    sources = _test_module_sources()
    carriers = set(_carriers(row, sources))
    assert carriers, f"no file carries {row.marker!r}; mutation is stale"
    mutated = {name: src for name, src in sources.items() if name not in carriers}
    with pytest.raises(AssertionError):
        _check_carried(row, mutated)


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_every_marked_file_lives_where_a_serial_step_looks(row: LaneLeavingMarker) -> None:
    """The deselection is repo-wide but each host selects one directory, so a
    marked file written anywhere else is dropped by the lane and picked up by
    nothing. It would not fail, it would not skip, and it would not appear in
    any summary: it would simply stop being run, which is the one outcome this
    module exists to make impossible."""
    stray = _unhosted_carriers(row, _test_module_sources())
    paths = [host.path for host in row.hosts]
    assert stray == [], (
        f"{row.marker}-marked file(s) outside {paths}: {stray}. The parallel lane "
        f"deselects the marker everywhere, so these run nowhere. Move them under a "
        f"host path or add a serial step to the row in LANE_LEAVING_MARKERS."
    )


#: The rows whose every host path is narrower than the tree. A row hosted over
#: the whole tree has no stray under tests/ by construction.
_NARROW_ROWS = [row for row in LANE_LEAVING_MARKERS if all(h.path != "tests/" for h in row.hosts)]


@pytest.mark.parametrize("row", _NARROW_ROWS, ids=[row.marker for row in _NARROW_ROWS])
def test_every_marked_file_lives_where_a_serial_step_looks__mutation_strays(
    row: LaneLeavingMarker,
) -> None:
    """A future marked file one directory over must be reported by name, not
    tolerated because the tests it was modelled on are still in place. A row
    hosted over the whole tree has no stray under tests/ by construction."""
    sources = _test_module_sources()
    phantom = f"tests/cli/test_future_{row.marker}_scenarios.py"
    sources[phantom] = f"pytestmark = [pytest.mark.{row.marker}]\n"
    assert _unhosted_carriers(row, sources) == [phantom]


def _check_host(wf: dict[str, Any], host: SerialHost) -> None:
    commands = _host_invocations(wf, host)
    assert commands, f"'{host.step}' must invoke pytest"
    host_lines = [run for run in commands if host.select in run]
    assert host_lines, (
        f"'{host.step}' must select the marker with {host.select!r}, so unmarked "
        f"files under {host.path} are not run a second time here; got: {commands!r}"
    )
    deselect = f"not {_leading_term(host.select)}"
    for run in commands:
        if run not in host_lines:
            assert deselect in run, (
                f"'{host.step}' holds a pytest line beside its host line that does not "
                f"carry {deselect!r}, so it times the marked tests among the others; "
                f"got: {run!r}"
            )
    for run in host_lines:
        assert host.path.rstrip("/") in run, f"'{host.step}' must select {host.path}; got: {run!r}"
        assert not _XDIST_WORKERS_RE.search(run), (
            f"'{host.step}' runs pytest with xdist workers; the marked tests read the "
            f"machine and must not compete with each other"
        )
        assert "--dist" not in run, f"'{host.step}' sets an xdist dist mode; it must stay serial"


@pytest.mark.parametrize(("row", "host"), _HOSTED, ids=_HOSTED_IDS)
def test_marker_runs_in_its_own_serial_step(
    row: LaneLeavingMarker, host: SerialHost, workflow: dict[str, Any]
) -> None:
    """The host step must pick the marker back up, serially. No worker count
    and no dist mode: a second marked test running alongside is the load the
    deselection was for, and running it inside this step would be no better
    than leaving it in the lane."""
    assert row.selected_by(host.select), (row.marker, host.select)
    assert _leading_term(host.select) == row.marker, host.select
    _check_host(workflow, host)


@pytest.mark.parametrize("host", _HOSTS, ids=_HOSTED_IDS)
def test_marker_runs_in_its_own_serial_step__mutation_drops_the_step(host: SerialHost) -> None:
    """Deleting the step is the failure that costs nothing at the time: the
    deselection keeps the tests out of the lane, so CI goes green over tests
    nobody runs."""
    mutated = _load_workflow()
    steps = _jobs(mutated)[host.job]["steps"]
    steps.remove(_find_named_step(mutated, host.job, host.step))
    with pytest.raises(AssertionError):
        _check_host(mutated, host)


@pytest.mark.parametrize("host", _HOSTS, ids=_HOSTED_IDS)
def test_marker_runs_in_its_own_serial_step__mutation_adds_xdist_workers(host: SerialHost) -> None:
    """Speeding the step up with ``-n 2`` reinstates precisely the contention
    the tests were moved here to escape."""
    mutated = _load_workflow()
    step = _find_named_step(mutated, host.job, host.step)
    original = step["run"]
    step["run"] = original.replace(f" {host.select}", f" {host.select} -n 2", 1)
    assert step["run"] != original, "no marker select on the host step; mutation is stale"
    with pytest.raises(AssertionError, match="xdist workers"):
        _check_host(mutated, host)


@pytest.mark.parametrize("host", _HOSTS, ids=_HOSTED_IDS)
def test_marker_runs_in_its_own_serial_step__mutation_drops_the_select(host: SerialHost) -> None:
    """Selecting the bare directory instead would re-run the unmarked files
    under it, which already ran elsewhere."""
    mutated = _load_workflow()
    step = _find_named_step(mutated, host.job, host.step)
    original = step["run"]
    step["run"] = original.replace(f" {host.select}", "")
    assert step["run"] != original, "marker selection not found; mutation is stale"
    with pytest.raises(AssertionError):
        _check_host(mutated, host)


def test_marker_runs_in_its_own_serial_step__mutation_neighbour_line_drops_the_term() -> None:
    """A host step may run other tests on a line of its own; that line without
    the term times the budgets a second time, among the others."""
    row = _row("wallclock")
    host = next(h for h in row.hosts if h.job == SERIAL_SUITES_JOB)
    mutated = _load_workflow()
    step = _find_named_step(mutated, host.job, host.step)
    assert row.deselect_term() not in step["run"], "neighbour line already present; stale"
    step["run"] = f"{step['run'].rstrip()}\nuv run pytest tests/ --ignore=tests/e2e -v\n"
    _check_host(_load_workflow(), host)
    with pytest.raises(AssertionError, match="beside its host line"):
        _check_host(mutated, host)


def _check_nothing_else_times_it(
    wf: dict[str, Any], row: LaneLeavingMarker, sources: dict[str, str] | None = None
) -> None:
    leaks = _undeselected_reaches(wf, row, _test_module_sources() if sources is None else sources)
    assert leaks == [], (
        f"pytest invocation(s) reach a {row.marker}-marked file without "
        f"{row.deselect_term()!r}: {leaks}. Only the row's serial step may run it; "
        f"every other invocation that collects the file must deselect the marker"
    )


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_nothing_else_times_it(row: LaneLeavingMarker, workflow: dict[str, Any]) -> None:
    """Every pytest invocation in ci.yml that can collect a marked file is the
    row's host or deselects the marker. This is "every parallel lane hands it
    away", and also "the step beside the host does not run it a second time".
    An invocation that collects no marked file owes nothing."""
    _check_nothing_else_times_it(workflow, row)


def _unit_lane_with(wf: dict[str, Any], replacement: str) -> dict[str, Any]:
    step = _find_named_step(wf, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace(f" {UNIT_LANE_DESELECT}", replacement)
    assert step["run"] != original, "unit-lane deselection not found; mutation is stale"
    return wf


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_nothing_else_times_it__mutation_unit_lane_drops_the_term(row: LaneLeavingMarker) -> None:
    others = tuple(r for r in LANE_LEAVING_MARKERS if r is not row)
    replacement = f" {_lane_deselect(others)}" if others else ""
    mutated = _unit_lane_with(_load_workflow(), replacement)
    with pytest.raises(AssertionError):
        _check_nothing_else_times_it(mutated, row)


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_nothing_else_times_it__mutation_parks_it_in_a_comment(row: LaneLeavingMarker) -> None:
    """A deselection that survives only in a trailing shell comment, which is
    exactly how a temporary revert gets written, must not count."""
    mutated = _unit_lane_with(_load_workflow(), f"  # TODO restore {UNIT_LANE_DESELECT}")
    with pytest.raises(AssertionError):
        _check_nothing_else_times_it(mutated, row)


def test_nothing_else_times_it__mutation_sidecar_step_drops_the_term() -> None:
    """The step beside the budget's host collects the same directory by
    keyword; without the term it would time the budget a second time, among
    the module's other tests."""
    row = _row("wallclock")
    mutated = _load_workflow()
    step = _find_named_step(mutated, "qmd-sidecar-e2e", "Run qmd sidecar E2E")
    original = step["run"]
    step["run"] = original.replace(f" and {row.deselect_term()}", "")
    assert step["run"] != original, "sidecar-step deselection not found; mutation is stale"
    with pytest.raises(AssertionError):
        _check_nothing_else_times_it(mutated, row)


def test_nothing_else_times_it__mutation_a_file_carries_both_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host that selects its own marker alone still reaches a file that
    carries another row's marker as well, and runs those tests a second time.
    The wall-clock host collects the files its scan finds, and the scan would
    find this one, so the scan is told about it too."""
    sources = _test_module_sources()
    phantom = "tests/cli/test_future_pty_wallclock_scenarios.py"
    sources[phantom] = "pytestmark = [pytest.mark.pty, pytest.mark.wallclock]\n"
    _check_nothing_else_times_it(_load_workflow(), TERMINAL_ROW)
    scanned = framework_checks.wallclock_unit_files()
    monkeypatch.setattr(framework_checks, "wallclock_unit_files", lambda: [*scanned, phantom])
    rescanned = _parsed_workflow.__wrapped__()
    with pytest.raises(AssertionError, match="Run the wall-clock budgets serially"):
        _check_nothing_else_times_it(rescanned, TERMINAL_ROW, sources)


def test_unit_lane_says_the_canopy_contract_was_not_exercised(workflow: dict[str, Any]) -> None:
    """The deselection is the check's; saying so in the run summary is the
    step's, read from the log the step tees."""
    run = _find_named_step(workflow, UNIT_TEST_JOB, "Run unit tests")["run"]
    summary = "grep -m1 '^CANOPY contract not exercised here' ci-diag/pytest.log"
    assert summary in run and "| tee ci-diag/pytest.log" in run, (
        f"the '{UNIT_TEST_JOB}' job must tee its output and copy the line that says the "
        f"CANOPY contract was not exercised into the step summary"
    )


def test_unit_lane_says_the_canopy_contract_was_not_exercised__mutation_drops_the_tee() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace(" 2>&1 | tee ci-diag/pytest.log", "")
    assert step["run"] != original, "the tee moved — mutation is stale"
    with pytest.raises(AssertionError):
        test_unit_lane_says_the_canopy_contract_was_not_exercised(mutated)


def test_pty_step_runs_only_where_a_terminal_is_real(workflow: dict[str, Any]) -> None:
    """Pinned to Linux. The scenarios self-skip where a pty is not a thing, and a
    step whose whole suite skipped reports green over nothing, so the venue is
    chosen rather than discovered: the step's job runs on ubuntu alone, with no
    matrix axis that could add another OS."""
    job = _jobs(workflow)[TERMINAL_HOST.job]
    _find_named_step(workflow, TERMINAL_HOST.job, TERMINAL_HOST.step)
    matrix = job.get("strategy", {}).get("matrix", {})
    assert job["runs-on"] == "ubuntu-latest" and not {"os", "include"} & set(matrix), (
        f"'{TERMINAL_HOST.job}' must run on ubuntu-latest alone; got runs-on "
        f"{job['runs-on']!r} and matrix keys {sorted(matrix)}"
    )


def test_pty_step_runs_only_where_a_terminal_is_real__mutation_runs_on_macos() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[TERMINAL_HOST.job]["runs-on"] = "macos-latest"
    with pytest.raises(AssertionError):
        test_pty_step_runs_only_where_a_terminal_is_real(mutated)


def test_pty_step_runs_only_where_a_terminal_is_real__mutation_adds_an_os_axis() -> None:
    mutated = _load_workflow()
    job = _jobs(mutated)[TERMINAL_HOST.job]
    job["runs-on"] = "${{ matrix.os }}"
    job["strategy"]["matrix"]["os"] = ["ubuntu-latest", "macos-latest"]
    with pytest.raises(AssertionError):
        test_pty_step_runs_only_where_a_terminal_is_real(mutated)


# The suites that time the box (pty, the image-free wall-clock budgets) and the
# live Channel Access modules, which need a process of their own, run in a job
# of their own beside the unit sweep. They used to run after the sweep in the
# rest-b cells, five minutes of that shard's critical path for nothing the sweep
# produced. The move is safe only while the job keeps what the cells gave them:
# every ubuntu Python, the same install, every event, a gate that reads it, and
# a cap that covers its steps; and only while no unit cell runs them as well.

#: The checks the serial-suites job runs, one step each, in this order.
SERIAL_SUITE_CHECKS = ("pytest-pty", "pytest-wallclock-unit", "live-ca")
#: Minutes the serial-suites job keeps outside its three capped steps: checkout,
#: uv, the install and the pinned CLI, about a minute on a healthy runner.
SERIAL_SUITES_OUTSIDE_STEPS_MINUTES = 10


def _checks_called_by(wf: dict[str, Any], job: str) -> list[str]:
    """The check ids *job*'s steps call, in step order."""
    declared = {check.id for check in check_set.CHECKS}
    return [
        word
        for step in _jobs(wf)[job]["steps"]
        for call in _check_calls(step)
        for word in (call[1:] if call[:1] == ["run"] else [])
        if word in declared
    ]


def _serial_suites_problems(wf: dict[str, Any]) -> list[str]:
    """What is wrong with the serial-suites job as the suites' home."""
    jobs = _jobs(wf)
    job, unit = jobs[SERIAL_SUITES_JOB], jobs[UNIT_TEST_JOB]
    problems = []
    called = _checks_called_by(wf, SERIAL_SUITES_JOB)
    if called != list(SERIAL_SUITE_CHECKS):
        problems.append(f"{SERIAL_SUITES_JOB} calls {called}, not {list(SERIAL_SUITE_CHECKS)}")
    in_unit = [c for c in _checks_called_by(wf, UNIT_TEST_JOB) if c in SERIAL_SUITE_CHECKS]
    if in_unit:
        problems.append(f"{UNIT_TEST_JOB} still calls {in_unit}; they would run twice")
    matrix, unit_matrix = job["strategy"]["matrix"], unit["strategy"]["matrix"]
    if sorted(matrix["python-version"]) != sorted(unit_matrix["python-version"]):
        problems.append(
            f"{SERIAL_SUITES_JOB} runs Pythons {matrix['python-version']}, the unit "
            f"cells {unit_matrix['python-version']}"
        )
    if job.get("runs-on") != "ubuntu-latest" or {"os", "include"} & set(matrix):
        problems.append(f"{SERIAL_SUITES_JOB} must run on the ubuntu cells alone")
    if "if" in job:
        problems.append(f"{SERIAL_SUITES_JOB} has a job if: {job['if']!r}; it runs on every event")
    install = _find_named_step(wf, SERIAL_SUITES_JOB, "Install dependencies")["run"]
    unit_install = _find_named_step(wf, UNIT_TEST_JOB, "Install dependencies")["run"]
    if install != unit_install:
        problems.append(
            f"{SERIAL_SUITES_JOB} installs {install!r}, the unit cells {unit_install!r}"
        )
    caps = []
    for step in job["steps"]:
        if not _check_calls(step):
            continue
        cap = step.get("timeout-minutes")
        if not isinstance(cap, int):
            problems.append(f"'{step.get('name')}' has no int timeout-minutes: {cap!r}")
        else:
            caps.append(cap)
    if sum(caps) + SERIAL_SUITES_OUTSIDE_STEPS_MINUTES > job.get("timeout-minutes", 0):
        problems.append(
            f"step caps {caps} + outside {SERIAL_SUITES_OUTSIDE_STEPS_MINUTES} exceed the "
            f"job cap {job.get('timeout-minutes')}"
        )
    return problems


def test_serial_suites_run_in_their_own_job(raw_workflow: dict[str, Any]) -> None:
    """The pty suite, the image-free wall-clock budgets and the live Channel
    Access gate run in the serial-suites job, one step each, on every Python
    and the OS the unit cells ran them on, with the same install, on every
    event; no unit cell runs them too; and the job cap covers its step caps
    plus the setup around them, so a hung step fails by its own cap."""
    assert _serial_suites_problems(raw_workflow) == []


def test_serial_suites_run_in_their_own_job__mutation_back_in_the_unit_cells() -> None:
    mutated = _load_raw_workflow()
    step = copy.deepcopy(_find_named_step(mutated, SERIAL_SUITES_JOB, TERMINAL_HOST.step))
    step["if"] = "matrix.os == 'ubuntu-latest' && matrix.shard == 'rest-b'"
    _jobs(mutated)[UNIT_TEST_JOB]["steps"].append(step)
    assert _serial_suites_problems(mutated) == [
        f"{UNIT_TEST_JOB} still calls ['pytest-pty']; they would run twice"
    ]


def test_serial_suites_run_in_their_own_job__mutation_drops_the_live_ca_step() -> None:
    mutated = _load_raw_workflow()
    steps = _jobs(mutated)[SERIAL_SUITES_JOB]["steps"]
    steps.remove(_find_named_step(mutated, SERIAL_SUITES_JOB, LIVE_CA_STEP))
    (problem,) = _serial_suites_problems(mutated)
    assert problem.startswith(f"{SERIAL_SUITES_JOB} calls ['pytest-pty', 'pytest-wallclock-unit']")


def test_serial_suites_run_in_their_own_job__mutation_drops_a_python() -> None:
    mutated = _load_raw_workflow()
    _jobs(mutated)[SERIAL_SUITES_JOB]["strategy"]["matrix"]["python-version"].remove("3.11")
    (problem,) = _serial_suites_problems(mutated)
    assert problem.startswith(f"{SERIAL_SUITES_JOB} runs Pythons")


def test_serial_suites_run_in_their_own_job__mutation_adds_macos() -> None:
    mutated = _load_raw_workflow()
    job = _jobs(mutated)[SERIAL_SUITES_JOB]
    job["runs-on"] = "${{ matrix.os }}"
    job["strategy"]["matrix"]["os"] = ["ubuntu-latest", "macos-latest"]
    assert _serial_suites_problems(mutated) == [
        f"{SERIAL_SUITES_JOB} must run on the ubuntu cells alone"
    ]


def test_serial_suites_run_in_their_own_job__mutation_gates_the_job_on_an_event() -> None:
    mutated = _load_raw_workflow()
    _jobs(mutated)[SERIAL_SUITES_JOB]["if"] = "github.event_name == 'push'"
    (problem,) = _serial_suites_problems(mutated)
    assert problem.startswith(f"{SERIAL_SUITES_JOB} has a job if:")


def test_serial_suites_run_in_their_own_job__mutation_drops_the_va_extra() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, SERIAL_SUITES_JOB, "Install dependencies")
    step["run"] = step["run"].replace(" --extra virtual-accelerator", "")
    (problem,) = _serial_suites_problems(mutated)
    assert problem.startswith(f"{SERIAL_SUITES_JOB} installs")


def test_serial_suites_run_in_their_own_job__mutation_drops_a_step_cap() -> None:
    mutated = _load_raw_workflow()
    del _find_named_step(mutated, SERIAL_SUITES_JOB, LIVE_CA_STEP)["timeout-minutes"]
    assert _serial_suites_problems(mutated) == [
        f"'{LIVE_CA_STEP}' has no int timeout-minutes: None"
    ]


def test_serial_suites_run_in_their_own_job__mutation_lowers_the_job_cap_to_the_steps() -> None:
    mutated = _load_raw_workflow()
    job = _jobs(mutated)[SERIAL_SUITES_JOB]
    job["timeout-minutes"] = sum(
        step["timeout-minutes"] for step in job["steps"] if _check_calls(step)
    )
    (problem,) = _serial_suites_problems(mutated)
    assert problem.startswith("step caps")


#: The unit-lane step that runs the readonly gate's warm-up module under 3.14 on
#: macOS, where the stdlib's lazy native loads differ from the ubuntu 3.14 cells.
READONLY_314_STEP = "Readonly gate under Python 3.14"
#: The check that step calls, declared in scripts/check.py.
READONLY_314_CHECK = "readonly-warmups-py314"
READONLY_WARMUPS_TEST_FILE = "tests/runtime/test_raw_put_block_readonly_warmups.py"
_MATRIX_TERM_RE = re.compile(r"matrix\.([\w-]+) == '([^']*)'")


def _with_check_argv(check_id: str, argv: tuple[str, ...]) -> tuple[Any, ...]:
    """``check_set.CHECKS`` with *check_id*'s command replaced by *argv*."""
    return tuple(
        replace(check, argv=argv) if check.id == check_id else check for check in check_set.CHECKS
    )


def test_readonly_314_step_runs_the_warmups_in_one_macos_cell(
    raw_workflow: dict[str, Any], checks: tuple[Any, ...] = check_set.CHECKS
) -> None:
    """One macOS cell calls the warm-up check; it runs the module alone, serially.

    The condition is a conjunction of one equality per matrix axis, so it names
    exactly one cell: the pull request's macOS cell, which every other event
    runs too. The step calls the declared check, whose command names the
    module and nothing else, with no xdist workers."""
    step = _find_named_step(raw_workflow, UNIT_TEST_JOB, READONLY_314_STEP)
    condition = step.get("if", "")
    terms = [term.strip() for term in condition.split("&&")]
    pairs = [_MATRIX_TERM_RE.fullmatch(term) for term in terms]
    assert all(pairs), f"'{READONLY_314_STEP}' if: must be matrix equalities; got {condition!r}"
    named = {match.group(1): match.group(2) for match in pairs if match}
    assert len(named) == len(terms), f"an axis is named twice in {condition!r}"
    assert set(named) == {"os", "python-version", "shard"}, (
        f"'{READONLY_314_STEP}' must pin os, python-version and shard; got {condition!r}"
    )
    cells = _unit_macos_cells(raw_workflow)
    (pr_cell,) = cells["pull_request"]
    assert named == pr_cell, f"'{READONLY_314_STEP}' must name the PR macOS cell {pr_cell}"
    assert pr_cell in cells["other"], f"the other events do not run the PR macOS cell {pr_cell}"

    assert shlex.split(step["run"]) == [
        "uv",
        "run",
        "python",
        "scripts/check.py",
        "run",
        READONLY_314_CHECK,
    ], f"'{READONLY_314_STEP}' must call the declared check; got {step['run']!r}"
    (check,) = [check for check in checks if check.id == READONLY_314_CHECK]
    tokens = list(check.argv)
    assert tokens[:2] == ["uv", "run"] and "pytest" in tokens, tokens
    assert tokens[tokens.index("--python") + 1] == "3.14", tokens
    after_pytest = tokens[tokens.index("pytest") + 1 :]
    paths = [token for token in after_pytest if not token.startswith("-")]
    assert paths == [READONLY_WARMUPS_TEST_FILE], f"the check must run only the warm-ups: {paths}"
    assert (CI_YML.parents[2] / READONLY_WARMUPS_TEST_FILE).is_file()
    assert not {"-n", "--numprocesses"} & set(after_pytest), tokens
    assert not any(t.startswith(("-n", "--numprocesses=")) for t in after_pytest), tokens


def test_readonly_314_step__mutation_drops_the_gate() -> None:
    mutated = _load_raw_workflow()
    del _find_named_step(mutated, UNIT_TEST_JOB, READONLY_314_STEP)["if"]
    with pytest.raises(AssertionError):
        test_readonly_314_step_runs_the_warmups_in_one_macos_cell(mutated)


def test_readonly_314_step__mutation_runs_on_every_macos_cell() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, UNIT_TEST_JOB, READONLY_314_STEP)
    step["if"] = "matrix.os == 'macos-latest' && matrix.shard == 'macos'"
    with pytest.raises(AssertionError, match="must pin os, python-version and shard"):
        test_readonly_314_step_runs_the_warmups_in_one_macos_cell(mutated)


def test_readonly_314_step__mutation_spells_pytest_in_the_step() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, UNIT_TEST_JOB, READONLY_314_STEP)
    step["run"] = f"uv run --isolated --python 3.14 --extra dev pytest {READONLY_WARMUPS_TEST_FILE}"
    with pytest.raises(AssertionError, match="must call the declared check"):
        test_readonly_314_step_runs_the_warmups_in_one_macos_cell(mutated)


def test_readonly_314_step__mutation_adds_xdist_workers() -> None:
    (check,) = [check for check in check_set.CHECKS if check.id == READONLY_314_CHECK]
    mutated = _with_check_argv(READONLY_314_CHECK, (*check.argv, "-n", "4"))
    with pytest.raises(AssertionError):
        test_readonly_314_step_runs_the_warmups_in_one_macos_cell(_load_raw_workflow(), mutated)


def test_readonly_314_step__mutation_widens_to_the_directory() -> None:
    (check,) = [check for check in check_set.CHECKS if check.id == READONLY_314_CHECK]
    assert READONLY_WARMUPS_TEST_FILE in check.argv, "mutation is stale"
    argv = tuple(
        "tests/runtime/" if arg == READONLY_WARMUPS_TEST_FILE else arg for arg in check.argv
    )
    mutated = _with_check_argv(READONLY_314_CHECK, argv)
    with pytest.raises(AssertionError, match="must run only the warm-ups"):
        test_readonly_314_step_runs_the_warmups_in_one_macos_cell(_load_raw_workflow(), mutated)


def _imports_stdlib_pty(source: str) -> bool:
    """Whether *source* imports the stdlib ``pty`` module, at any nesting.

    Parsed rather than grepped, for both directions. The file that does it today
    imports inside an ``if os.name == "posix":`` guard (an unguarded import
    raises at COLLECTION, which is before any ``skipif`` can apply), so a scan
    that only looked at top-level statements would miss it. And the letters
    "pty" are in every path, docstring and fixture name in that directory, so a
    substring search would match everything.
    """
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(alias.name == "pty" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "pty":
            return True
    return False


def _unmarked_terminal_files(sources: dict[str, str]) -> list[str]:
    """Files under the pty directory that open a terminal without the marker."""
    pattern = TERMINAL_ROW.mark_re()
    return sorted(
        name
        for name, source in sources.items()
        if name.startswith(TERMINAL_HOST.path)
        and _imports_stdlib_pty(source)
        and not pattern.search(source)
    )


def test_every_file_that_opens_a_terminal_carries_the_marker() -> None:
    """The other direction, and the one that fails quietly. A new file under
    ``tests/pty/`` that allocates a terminal but forgets the marker is not
    deselected, so it runs in the four-worker lane against three loaded
    siblings, and what it reports there is the runner rather than the code.

    Scoped to files that import the stdlib module rather than to the directory,
    because the exception is deliberate and must stay clean:
    ``test_stub_coverage.py`` lives here, needs no terminal, imports no ``pty``,
    and belongs in the parallel lane. ``tests/interfaces/web_terminal/`` also
    opens ptys and is correctly unmarked, which is why the scope is this
    directory and not the whole tree."""
    sources = _test_module_sources()
    terminal_files = [
        name
        for name, source in sources.items()
        if name.startswith(TERMINAL_HOST.path) and _imports_stdlib_pty(source)
    ]
    assert terminal_files, (
        f"no file under {TERMINAL_HOST.path} imports the stdlib pty module any more; "
        f"either the suite left or the import scan broke"
    )
    unmarked = _unmarked_terminal_files(sources)
    assert unmarked == [], (
        f"file(s) under {TERMINAL_HOST.path} open a terminal without the "
        f"{TERMINAL_ROW.marker!r} marker: {unmarked}. They would run in the parallel "
        f"lane, where a scenario that times its own repaints measures the runner. Add "
        f"`pytest.mark.{TERMINAL_ROW.marker}`."
    )


def test_every_file_that_opens_a_terminal_carries_the_marker__mutation_forgets_it() -> None:
    """The concrete case this is here for: a new scenario file lands under
    ``tests/pty/``, opens a pty inside the usual POSIX guard, and nobody
    notices the missing marker because it passes on an idle machine."""
    sources = _test_module_sources()
    phantom = f"{TERMINAL_HOST.path}test_future_scenarios.py"
    sources[phantom] = 'import os\n\nif os.name == "posix":\n    import pty\n'
    assert _unmarked_terminal_files(sources) == [phantom]


def test_every_file_that_opens_a_terminal_carries_the_marker__mutation_marked_is_accepted() -> None:
    """And the same file WITH the marker must pass, so the guard is reporting
    the missing marker rather than the import."""
    sources = _test_module_sources()
    sources[f"{TERMINAL_HOST.path}test_future_scenarios.py"] = (
        'import os\n\nimport pytest\n\nif os.name == "posix":\n    import pty\n'
        "\npytestmark = [pytest.mark.pty]\n"
    )
    assert _unmarked_terminal_files(sources) == []


# The same premise applied to the local check command. Its tiers run the
# identical wholesale sweep, so without the deselection a developer's
# pre-commit check is where these tests flake, and the report is unreadable
# there: no artifacts, no diagnostics, just a red that does not reproduce.

#: The tiers of the check command; each runs a parallel sweep over the suite
#: the way the CI lane does, and therefore inherits the same problem.
LOCAL_TIERS = check_set.TIERS
#: The tier that is the merge gate, and so must also run what the sweep drops.
SERIAL_MIRROR_TIERS = ("full",)


def _script_pytest_lines(source: str) -> list[str]:
    return [line for line in source.splitlines() if f"{CHECK_UV_RUN} pytest " in line]


@functools.cache
def _tier_source(tier: str, base: str | None = None) -> str:
    """The commands *tier* runs over the whole tree, one shell line each; with
    *base*, the checks that judge a range are armed against it. Resolved once
    per process: resolving scans the test tree for wall-clock budgets. Cached for
    the run, so a mutation test that patches what it reads (the wall-clock scan,
    ``check_set``) calls ``_tier_source.__wrapped__(...)``, as
    ``test_nothing_else_times_it__mutation_a_file_carries_both_markers`` does."""
    argv = [tier, "--base", base] if base else [tier]
    return "\n".join(_render(line).replace("\n", " ") for line in check_set.resolve(argv))


def _lane_invocations(source: str) -> list[str]:
    """The tier's wholesale ``pytest tests/`` sweeps, ignoring narrower runs
    and each row's serial run, which may name the same tree."""
    return [
        line
        for line in _script_pytest_lines(source)
        if "--ignore=tests/e2e" in line
        and not any(row.selected_by(line) for row in LANE_LEAVING_MARKERS)
    ]


def _sweeps_missing_the_deselection(source: str, row: LaneLeavingMarker) -> list[str]:
    """Wholesale sweeps in *source* that do not hand the row's marker away
    (empty = all of them do)."""
    return [line.strip() for line in _lane_invocations(source) if row.deselect_term() not in line]


def _drop_the_term(source: str, row: LaneLeavingMarker) -> str:
    """*source* with the row's term removed from every ``-m "..."`` expression,
    whatever it is combined with (the quick tier adds ``not slow``); an
    expression left empty is removed whole."""

    def _without(match: re.Match[str]) -> str:
        terms = [t for t in match.group(1).split(" and ") if t != row.deselect_term()]
        return f' -m "{" and ".join(terms)}"' if terms else ""

    return re.sub(r' -m "([^"]*)"', _without, source)


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", LOCAL_TIERS)
def test_every_check_tier_deselects_every_lane_leaving_marker(
    tier: str, row: LaneLeavingMarker
) -> None:
    """Every tier of the check command sweeps ``tests/`` and must hand the marker away too.
    The premise of the handover is that these tests cannot share a machine
    with four workers, and that is as true on a laptop as on a runner. It is
    worse on a laptop, in fact: there are no artifacts and no per-worker
    diagnostics there, so the flake arrives as a red that does not reproduce."""
    source = _tier_source(tier)
    assert _lane_invocations(source), (
        f"{tier} no longer runs a wholesale `pytest tests/` sweep; this pin is stale"
    )
    assert _sweeps_missing_the_deselection(source, row) == [], (
        f"{tier} sweeps tests/ without deselecting the {row.marker!r} marker: "
        f"{_sweeps_missing_the_deselection(source, row)}"
    )


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", LOCAL_TIERS)
def test_every_check_tier_deselects_every_lane_leaving_marker__mutation_drops_it(
    tier: str, row: LaneLeavingMarker
) -> None:
    source = _tier_source(tier)
    mutated = _drop_the_term(source, row)
    assert mutated != source, f"no {row.marker!r} deselection in {tier}; mutation is stale"
    assert _sweeps_missing_the_deselection(mutated, row) != []


#: Any xdist worker count on a pytest line, a digit or ``auto``. A serial run
#: carries none.
_ANY_XDIST_WORKERS_RE = re.compile(r"(?<!\S)-n\s+(auto|\d)")


def _parallelized(source: str, row: LaneLeavingMarker, count: int = 0) -> str:
    """*source* with ``-n 4`` after each ``-m`` expression that selects the
    row's marker, or after the first *count* of them."""
    added = 0

    def _add(match: re.Match[str]) -> str:
        nonlocal added
        if (count and added >= count) or not row.selected_by(match.group(0)):
            return match.group(0)
        added += 1
        return f"{match.group(0)} -n 4"

    return _MARKER_EXPR_RE.sub(_add, source)


def _missing_serial_run(source: str, row: LaneLeavingMarker) -> list[str]:
    """What the full tier's serial follow-up for *row* is missing (empty = wired)."""
    serial = [line for line in _script_pytest_lines(source) if row.selected_by(line)]
    if not serial:
        return [f"a serial {row.marker} invocation"]
    return [
        f"xdist flags on {line.strip()!r}"
        for line in serial
        if _ANY_XDIST_WORKERS_RE.search(line) or "--dist" in line
    ]


def _unreached_by_serial_runs(source: str, row: LaneLeavingMarker, files: list[str]) -> list[str]:
    """The *files* that none of the tier's serial runs for *row* collects
    (empty = every one is reached).

    Each line carrying the row's selection is read from the check's pytest up to
    the next shell separator, the way ``_ci_pytest_invocations`` cuts a ci.yml
    command, so a wrapper before it (``run_bounded.py … --``) and a ``; then``
    after it are not read as paths. A line whose only path is ``"$@"`` reaches
    nothing by ``_invocation_reaches``' shell-variable rule: a run over the
    caller's paths owes no fixed file."""
    runs = [
        _SHELL_SEPARATOR_RE.split(line[line.index(f"{CHECK_UV_RUN} pytest ") :], maxsplit=1)[0]
        for line in _script_pytest_lines(source)
        if row.selected_by(line)
    ]
    return [name for name in files if not any(_invocation_reaches(run, name) for run in runs)]


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", SERIAL_MIRROR_TIERS)
def test_the_full_tier_runs_what_the_sweep_deselects(
    tier: str, row: LaneLeavingMarker, workflow: dict[str, Any]
) -> None:
    """The full tier is the merge gate, so it owes the same serial follow-up the
    lane has. The quick tier is a documented fast sweep and legitimately stops
    at the deselection; the full tier would otherwise quietly cover less than
    CI does."""
    missing = _missing_serial_run(_tier_source(tier), row)
    assert missing == [], (
        f"{tier} deselects the {row.marker!r} marker in its sweep but does not "
        f"run it serially afterwards ({missing}): add `uv run pytest "
        f"{' '.join(host.path for host in _per_pr_hosts(workflow, row))} {row.select()}`"
    )


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", SERIAL_MIRROR_TIERS)
def test_the_full_tier_runs_what_the_sweep_deselects__mutation_drops_the_serial_run(
    tier: str, row: LaneLeavingMarker
) -> None:
    """Dropping the follow-up from the full tier leaves a
    gate that covers strictly less than it used to while reporting the same
    green."""
    source = _tier_source(tier)
    mutated = "\n".join(line for line in source.splitlines() if not row.selected_by(line))
    assert mutated != source, f"no serial {row.marker} run in {tier}; mutation is stale"
    assert _missing_serial_run(mutated, row) == [f"a serial {row.marker} invocation"]


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", SERIAL_MIRROR_TIERS)
def test_the_full_tier_runs_what_the_sweep_deselects__mutation_parallelizes_it(
    tier: str, row: LaneLeavingMarker
) -> None:
    """And speeding the follow-up in the full tier up with
    workers must be reported: it would put the tests back on a contended
    machine, which is what the sweep dropped them to avoid."""
    source = _tier_source(tier)
    mutated = _parallelized(source, row)
    assert mutated != source, f"serial {row.marker} run not found; mutation is stale"
    assert _missing_serial_run(mutated, row) != []


@pytest.mark.parametrize(
    ("marker", "jobs"),
    [
        ("pty", [SERIAL_SUITES_JOB]),
        ("wallclock", ["qmd-sidecar-e2e", SERIAL_SUITES_JOB, SERIAL_SUITES_JOB]),
    ],
)
def test_per_pr_hosts_are_the_hosts_the_merge_gate_needs(
    marker: str, jobs: list[str], workflow: dict[str, Any]
) -> None:
    """Every host gates the merge, and ``_per_pr_hosts`` is the filter that
    still holds the day an on-demand host is added."""
    assert [host.job for host in _per_pr_hosts(workflow, _row(marker))] == jobs


def test_unreached_by_serial_runs_reads_each_serial_line() -> None:
    """Each serial line is read from the check's pytest to the next separator;
    a file under neither line's path is the one reported."""
    row = _row("wallclock")
    source = (
        f"if ! uv run python scripts/run_bounded.py 900 -- {CHECK_UV_RUN} pytest tests/integration "
        "-m wallclock -v; then\n"
        f"{CHECK_UV_RUN} pytest tests/cli/test_a.py -m wallclock && echo tests/elsewhere\n"
    )
    files = ["tests/integration/test_x.py", "tests/cli/test_a.py", "tests/elsewhere/test_y.py"]
    assert _unreached_by_serial_runs(source, row, files) == ["tests/elsewhere/test_y.py"]


def _per_pr_carriers(
    wf: dict[str, Any], row: LaneLeavingMarker, sources: dict[str, str]
) -> list[str]:
    """The row's marked files under a host that runs on every pull request."""
    paths = [host.path for host in _per_pr_hosts(wf, row)]
    return [name for name in _carriers(row, sources) if any(name.startswith(p) for p in paths)]


def _check_serial_reach(
    tier: str,
    source: str,
    row: LaneLeavingMarker,
    wf: dict[str, Any],
    sources: dict[str, str],
) -> None:
    paths = [host.path for host in _per_pr_hosts(wf, row)]
    files = _per_pr_carriers(wf, row, sources)
    if paths:
        assert files, (
            f"no {row.marker}-marked file under the per-PR host paths {paths}; "
            f"the reach check is stale"
        )
    unreached = _unreached_by_serial_runs(source, row, files)
    assert unreached == [], (
        f"{tier}'s serial {row.marker} runs reach none of {unreached}, which CI "
        f"times on every pull request under {paths}: widen the check's serial path "
        f"or move the file"
    )


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", SERIAL_MIRROR_TIERS)
def test_serial_runs_reach_every_per_pr_marked_file(
    tier: str, row: LaneLeavingMarker, workflow: dict[str, Any]
) -> None:
    """A serial run that exists but collects a narrower path than CI's host
    drops the files in between: the sweep deselected them and the follow-up
    never looks there, so the tier reports green over tests it never ran."""
    _check_serial_reach(tier, _tier_source(tier), row, workflow, _test_module_sources())


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", SERIAL_MIRROR_TIERS)
def test_serial_runs_reach_every_per_pr_marked_file__mutation_narrows_the_path(
    tier: str, row: LaneLeavingMarker, workflow: dict[str, Any]
) -> None:
    source = _tier_source(tier)
    hosts = [host.path.rstrip("/") for host in _per_pr_hosts(workflow, row)]
    # A host path, or a file under one: the wall-clock check names its files.
    host_re = re.compile(rf"(?<!\S)(?:{'|'.join(map(re.escape, hosts))})(?:/\S*)?(?=\s)")
    mutated = "\n".join(
        host_re.sub("tests/_nowhere/test_x.py", line) if row.selected_by(line) else line
        for line in source.splitlines()
    )
    assert mutated != source, f"no serial {row.marker} run over {hosts} in {tier}; stale"
    files = _per_pr_carriers(workflow, row, _test_module_sources())
    assert _unreached_by_serial_runs(mutated, row, files) == files


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
@pytest.mark.parametrize("tier", SERIAL_MIRROR_TIERS)
def test_serial_runs_reach_every_per_pr_marked_file__mutation_adds_a_per_pr_directory(
    tier: str, row: LaneLeavingMarker, workflow: dict[str, Any]
) -> None:
    """A second per-PR host directory is owed too, not only the first."""
    widened = replace(
        row, hosts=(*row.hosts, SerialHost(UNIT_TEST_JOB, "x", "tests/e2e/", row.select()))
    )
    sources = _test_module_sources()
    phantom = f"tests/e2e/test_future_{row.marker}.py"
    assert phantom not in sources, f"{phantom} exists; mutation is stale"
    sources[phantom] = f"pytestmark = [pytest.mark.{row.marker}]\n"
    assert phantom in _per_pr_carriers(workflow, widened, sources)
    assert _unreached_by_serial_runs(
        _tier_source(tier), widened, _per_pr_carriers(workflow, widened, sources)
    ) == [phantom]


# The full tier is held tighter than the quick one: every pytest line it runs
# is the lane's sweep, with exactly the lane's marker expression, one table
# row's serial run, with no workers, or the invariant tests, named file by file
# with no marker and no workers. A line that is none of these (a hand-added
# term, a dropped expression, a parallelized serial run) is drift.


def _gate_lines_off_the_table(source: str) -> list[str]:
    """The tier's pytest lines that are neither the lane's sweep nor one
    row's serial run (empty = every line is on the table)."""
    off = []
    for line in _script_pytest_lines(source):
        exprs = [f"-m {expr}" for expr in _MARKER_EXPR_RE.findall(line)]
        has_workers = bool(_ANY_XDIST_WORKERS_RE.search(line))
        sweep = len(exprs) == 1 and exprs[0] == UNIT_LANE_DESELECT and has_workers
        serial = (
            len(exprs) == 1
            and any(row.selected_by(line) for row in LANE_LEAVING_MARKERS)
            and not has_workers
            and "--dist" not in line
        )
        invariant = (
            not exprs
            and not has_workers
            and any(
                all(f" {path} " in f"{line} " for path in paths)
                for paths in INVARIANT_CHECKS.values()
            )
        )
        if not (sweep or serial or invariant):
            off.append(line.strip())
    return off


def _gate_sweeps(source: str) -> list[str]:
    return [line for line in _script_pytest_lines(source) if UNIT_LANE_DESELECT in line]


def _gate_runs_missing(source: str, row: LaneLeavingMarker) -> list[str]:
    """What the tier lacks: a serial run for *row* over a tests directory, and
    the sweep over the whole suite (empty = both are wired)."""
    missing = []
    serial = [line for line in _script_pytest_lines(source) if row.selected_by(line)]
    if not any(re.search(r"(?<!\S)(?:packages/[\w.-]+/)?tests/", line) for line in serial):
        missing.append("serial run")
    if not any("--ignore=tests/e2e" in line for line in _gate_sweeps(source)):
        missing.append("sweep")
    return missing


def test_the_gate_runs_exactly_the_lane_expression() -> None:
    """The full tier is the one local spelling of the merge gate, so it runs
    exactly what the lane runs: a term the lane does not carry is a test the
    gate skips and CI runs."""
    source = _tier_source("full")
    assert _script_pytest_lines(source), "the full tier runs no pytest line; this pin is stale"
    assert _gate_lines_off_the_table(source) == [], (
        f"the full tier runs pytest lines that are neither the lane's sweep "
        f"({UNIT_LANE_DESELECT}, with workers) nor one row's serial run (no workers): "
        f"{_gate_lines_off_the_table(source)}"
    )


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_the_gate_runs_every_row_serially(row: LaneLeavingMarker) -> None:
    """The sweep deselects every row, so the full tier runs every row serially."""
    missing = _gate_runs_missing(_tier_source("full"), row)
    assert missing == [], f"the full tier lacks, for {row.marker!r}: {missing}"


def test_the_gate_runs_exactly_the_lane_expression__mutation_adds_a_term() -> None:
    source = _tier_source("full")
    expr = UNIT_LANE_DESELECT[:-1]
    mutated = source.replace(UNIT_LANE_DESELECT, f'{expr} and not browser"', 1)
    assert mutated != source, "no lane sweep in the full tier; mutation is stale"
    assert _gate_lines_off_the_table(mutated) != []


def test_the_gate_runs_exactly_the_lane_expression__mutation_drops_the_expression() -> None:
    source = _tier_source("full")
    mutated = source.replace(f" {UNIT_LANE_DESELECT}", "", 1)
    assert mutated != source, "no lane sweep in the full tier; mutation is stale"
    assert _gate_lines_off_the_table(mutated) != []


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_the_gate_runs_every_row_serially__mutation_drops_the_serial_run(
    row: LaneLeavingMarker,
) -> None:
    source = _tier_source("full")
    mutated = "\n".join(line for line in source.splitlines() if not row.selected_by(line))
    assert mutated != source, f"no serial {row.marker} run in the full tier; mutation is stale"
    assert "serial run" in _gate_runs_missing(mutated, row)


@pytest.mark.parametrize("row", LANE_LEAVING_MARKERS, ids=_ROW_IDS)
def test_the_gate_runs_exactly_the_lane_expression__mutation_parallelizes_a_serial_run(
    row: LaneLeavingMarker,
) -> None:
    source = _tier_source("full")
    mutated = _parallelized(source, row, count=1)
    assert mutated != source, f"no serial {row.marker} run in the full tier; mutation is stale"
    assert _gate_lines_off_the_table(mutated) != []


# ---------------------------------------------------------------------------
# (e) the dockerbuild --ignore guard
# ---------------------------------------------------------------------------


def _dockerbuild_marked_e2e_files() -> list[str]:
    """Every ``tests/e2e/`` file whose source carries the ``dockerbuild``
    marker. Text scan, not collection: importing the files would need their
    (heavy, optional) e2e dependencies, and the marker is always spelled
    literally at module or test level."""
    e2e_dir = CI_YML.parents[2] / "tests" / "e2e"
    return sorted(
        (p.relative_to(e2e_dir.parents[1])).as_posix()
        for p, source in _e2e_test_sources().items()
        if "pytest.mark.dockerbuild" in source
    )


def _left_in_shared_lane(files: list[str], lanes: tuple[Any, ...] | None = None) -> list[str]:
    """The *files* the shared ``e2e-tests`` lane runs: those no other host claims.

    Read through ``repo_checks.e2e_hosts``, the function that lane's ``--ignore``
    list is rendered from at run time (``scripts/ci/e2e_shared_lane.py``), so
    what this reports is what the lane runs. That each claimed module is run by
    its claiming job and nowhere else is the invariant in tests/scripts/test_check.py.
    """
    lanes = check_set.LANES if lanes is None else lanes
    hosts = framework_checks.e2e_hosts(lanes, files)
    return [f for f in files if hosts.get(f) == (framework_checks.SHARED_E2E_LANE,)]


def test_every_dockerbuild_marked_file_leaves_the_shared_lane() -> None:
    """A ``dockerbuild``-marked e2e file runs a real image build + full-stack
    deploy; swept into the shared e2e-tests lane it leaves host-global residue
    (fixed ``<prefix>-web-<user>``/``<prefix>-nginx`` container names and named
    store volumes whose credentials are pinned on first init) that breaks later
    tests on the same runner. There is no marker-expression equivalent
    (``-m "not dockerbuild"`` would also drop legit in-lane ``slow``-marked tests
    sharing files), so a lane of its own in ``LANES`` is the mechanism; this
    guard makes it total: every marked file, present or future, needs one."""
    files = _dockerbuild_marked_e2e_files()
    assert files, "expected at least one dockerbuild-marked e2e file (marker scan broke?)"
    left = _left_in_shared_lane(files)
    assert left == [], (
        f"dockerbuild-marked e2e file(s) the '{E2E_TESTS_JOB}' lane still runs: {left} — "
        f"give each a lane in scripts/repo_checks.py LANES and a job that runs it"
    )


def test_every_dockerbuild_marked_file_leaves__mutation_a_lane_drops_its_claim() -> None:
    """A lane whose claim on a marked file goes returns that file, and only it."""
    dropped = "multi-user-deploy-lifecycle-e2e"
    lanes = tuple(lane for lane in check_set.LANES if lane.job != dropped)
    assert len(lanes) == len(check_set.LANES) - 1, f"no {dropped} lane; stale"
    assert _left_in_shared_lane(_dockerbuild_marked_e2e_files(), lanes) == [LIFECYCLE_TEST_FILE]


def test_every_dockerbuild_marked_file_leaves__mutation_new_marked_file() -> None:
    """A future dockerbuild-marked file no lane claims is reported — the exact
    'leaked into the shared lane' shape this guard exists to catch before it
    costs a 50-minute red run."""
    phantom = "tests/e2e/test_future_dockerbuild_stack.py"
    assert _left_in_shared_lane([*_dockerbuild_marked_e2e_files(), phantom]) == [phantom]


# ---------------------------------------------------------------------------
# (f) e2e-lane slimming: orm-roundtrip-e2e + dispatch-overlay-e2e extractions,
# the on-demand channel-finder benchmarks, and the no-advisory-tier gate
# ---------------------------------------------------------------------------


def test_orm_roundtrip_job_runs_the_grid_scan_module(workflow: dict[str, Any]) -> None:
    """The grid-scan roundtrip's ``dockerbuild`` marker takes it OUT of the
    shared lane; this job is where it went. The blanket marker->--ignore guard
    proves it left, and nothing else proves it arrived — delete the ``Run grid
    scan roundtrip`` step and every other wiring test still passes while the
    module runs nowhere at all."""
    assert GRID_TEST_FILE in json.dumps(_jobs(workflow)[ORM_JOB]["steps"])


def test_orm_roundtrip_job_runs_the_grid_scan_module__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[ORM_JOB]["steps"]
    kept = [step for step in steps if GRID_TEST_FILE not in json.dumps(step)]
    assert len(kept) == len(steps) - 1, "expected exactly one step to name the grid module"
    _jobs(mutated)[ORM_JOB]["steps"] = kept
    with pytest.raises(AssertionError):
        test_orm_roundtrip_job_runs_the_grid_scan_module(mutated)


def test_dispatch_overlay_job_declares_llm_secret(workflow: dict[str, Any]) -> None:
    """Inverse of the secret-free checks: the overlay test runs a REAL agent
    turn, and its fixture skips outright without ALS_APG_API_KEY — a job
    missing the secret would green-wash the lane by skipping its only test."""
    assert _job_declares_secret(workflow, OVERLAY_JOB, SECRET_TOKEN)


def test_dispatch_overlay_job_declares_llm_secret__mutation_strips_secret() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"][DISPATCH_STACK_JOB] = json.loads(
        json.dumps(mutated["jobs"][DISPATCH_STACK_JOB]).replace("secrets.ALS_APG_API_KEY", "")
    )
    with pytest.raises(AssertionError):
        assert _job_declares_secret(mutated, OVERLAY_JOB, SECRET_TOKEN)


def test_benchmarks_job_is_dispatch_gated_and_lane_ignores_it(workflow: dict[str, Any]) -> None:
    """The channel-finder benchmarks are a statistical quality score, not a
    per-PR correctness gate: they must be ignored by the shared e2e-tests
    lane AND still exist as a manually-dispatched job behind the
    ``run_benchmarks`` input (otherwise the --ignore silently deletes the
    only benchmark signal). The e2e-tests lane must honor the same input in
    the opposite direction, so the benchmark button doesn't also burn a full
    ~19-min LLM lane run."""
    assert _left_in_shared_lane([BENCHMARKS_TEST_FILE]) == []
    job_if = _jobs(workflow)[BENCHMARKS_JOB]["if"]
    assert "workflow_dispatch" in job_if and "run_benchmarks" in job_if, (
        f"'{BENCHMARKS_JOB}' must gate on the run_benchmarks dispatch input; got: {job_if!r}"
    )
    lane_if = _jobs(workflow)[E2E_TESTS_JOB]["if"]
    assert "run_benchmarks" in lane_if, (
        f"'{E2E_TESTS_JOB}' must exclude run_benchmarks dispatches; got: {lane_if!r}"
    )


def test_tier2_job_is_dispatch_gated_and_lane_ignores_it(workflow: dict[str, Any]) -> None:
    """Tier 2 tests score a model, not a change: a fair task a capable model may
    still miss. The shared e2e-tests lane must ignore their directory, or a
    model's miss reds a PR, AND the on-demand job must exist behind the
    ``run_benchmarks`` input and run that directory, or the --ignore silently
    deletes the only place Tier 2 runs."""
    tier2 = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in _e2e_test_sources()
        if path.relative_to(REPO_ROOT).as_posix().startswith(f"{TIER2_DIR.rstrip('/')}/")
    ]
    assert tier2, f"no test module under {TIER2_DIR}; stale"
    assert _left_in_shared_lane(tier2) == []
    job = _jobs(workflow)[TIER2_JOB]
    assert "workflow_dispatch" in job["if"] and "run_benchmarks" in job["if"], (
        f"'{TIER2_JOB}' must gate on the run_benchmarks dispatch input; got: {job['if']!r}"
    )
    run_text = "\n".join(step.get("run", "") for step in job["steps"])
    assert f"pytest {TIER2_DIR}" in run_text, f"'{TIER2_JOB}' must run {TIER2_DIR}"


def test_tier2_job_is_dispatch_gated__mutation_drops_job() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _jobs(mutated)[TIER2_JOB]
    with pytest.raises((AssertionError, KeyError)):
        test_tier2_job_is_dispatch_gated_and_lane_ignores_it(mutated)


def test_tier2_job_is_dispatch_gated__mutation_runs_on_every_pr() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[TIER2_JOB]["if"] = "always()"
    with pytest.raises(AssertionError):
        test_tier2_job_is_dispatch_gated_and_lane_ignores_it(mutated)


def _tier2_run_text(wf: dict[str, Any]) -> str:
    return _find_named_step(wf, TIER2_JOB, "Run Tier 2 model benchmarks")["run"]


def test_tier2_job_leaves_the_stack_benchmarks_to_the_board(workflow: dict[str, Any]) -> None:
    """A tier-2 file that deploys a stack needs Docker, the VA extra and a host
    lock the on-demand job does not have; the job ignores each one."""
    run_text = _tier2_run_text(workflow)
    missing = [f for f in TIER2_BOARD_ONLY_FILES if f"--ignore={f}" not in run_text]
    assert missing == [], f"'{TIER2_JOB}' runs board-only stack benchmarks: {missing}"


def test_tier2_job_leaves_the_stack_benchmarks_to_the_board__mutation_drops_ignore() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, TIER2_JOB, "Run Tier 2 model benchmarks")
    board_only = TIER2_BOARD_ONLY_FILES[-1]
    step["run"] = _drop_lines(
        step["run"], lambda line: f"--ignore={board_only}" in line, f"no --ignore={board_only}"
    )
    with pytest.raises(AssertionError):
        test_tier2_job_leaves_the_stack_benchmarks_to_the_board(mutated)


def _gate_run_text(wf: dict[str, Any]) -> str:
    return _find_named_step(wf, GATE_JOB, "Check all jobs status")["run"]


def _gate_exit(
    wf: dict[str, Any], results: dict[str, str] | None = None, **env: str
) -> tuple[int, str, str]:
    """Run the gate's own script on fake ``needs`` results (unnamed jobs ``success``)
    under a pull-request event unless *env* says otherwise; return its exit code,
    its output and the step summary it wrote."""
    needs = {
        job: {"result": (results or {}).get(job, "success"), "outputs": {}}
        for job in _jobs(wf)[GATE_JOB]["needs"]
    }
    with tempfile.TemporaryDirectory() as tmp:
        summary = Path(tmp) / "summary"
        defaults = {"EVENT_NAME": "pull_request", "REVALIDATE": "", "PR_AUTHOR": "someone"}
        done = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", _gate_run_text(wf)],
            env={
                **os.environ,
                **defaults,
                "HAS_FULL_CI": "true",
                "HEAD_BRANCH": "some-branch",
                "PR_NUMBER": "7",
                "NEEDS": json.dumps(needs),
                "GITHUB_STEP_SUMMARY": str(summary),
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        return done.returncode, done.stdout + done.stderr, summary.read_text()


def _gate_checks_lane(wf: dict[str, Any], job: str) -> bool:
    """Does the gate fail, naming *job*, when *job* fails and every other lane passes?"""
    code, out, _ = _gate_exit(wf, {job: "failure"})
    return code != 0 and f"{job}: failure" in out


def test_gate_checks_every_needed_job(workflow: dict[str, Any]) -> None:
    """Completeness: the gate reads every needed job's result, so a failure of any
    one of them fails it. A needs entry the script never reads is decorative — the
    job could go red forever inside a green check."""
    env = _find_named_step(workflow, GATE_JOB, "Check all jobs status")["env"]
    assert env["NEEDS"] == "${{ toJSON(needs) }}"
    unchecked = [
        job for job in _jobs(workflow)[GATE_JOB]["needs"] if not _gate_checks_lane(workflow, job)
    ]
    assert unchecked == [], f"gate never examines: {unchecked}"


def test_gate_checks_every_needed_job__mutation_ignores_one_lane() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    original = step["run"]
    step["run"] = original.replace(
        "'$needs | to_entries[] | select",
        f'\'$needs | del(.["{SLACK_JOB}"]) | to_entries[] | select',
    )
    assert step["run"] != original, "no result filter in the gate — mutation is stale"
    with pytest.raises(AssertionError, match=SLACK_JOB):
        test_gate_checks_every_needed_job(mutated)


def test_gate_checks_every_needed_job__mutation_reads_a_subset_of_needs() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, GATE_JOB, "Check all jobs status")["env"]["NEEDS"] = (
        "${{ toJSON(needs.test) }}"
    )
    with pytest.raises(AssertionError):
        test_gate_checks_every_needed_job(mutated)


def test_the_gate_rule(workflow: dict[str, Any]) -> None:
    """One rule over every needed job: a failure or a cancel fails the gate, a skip
    passes it (the lane's `if:` did not match the event) except on a revalidation,
    and every bad lane is named, not only the first."""
    reval = {"EVENT_NAME": "workflow_dispatch", "REVALIDATE": "true"}
    assert _gate_exit(workflow)[0] == 0
    assert _gate_exit(workflow, **reval)[0] == 0
    for event in ("pull_request", "push", "workflow_dispatch"):
        code, _, summary = _gate_exit(workflow, {SLACK_JOB: "skipped"}, EVENT_NAME=event)
        assert code == 0, f"a skipped lane fails the gate on {event}"
        assert f"| {SLACK_JOB} | skipped |" in summary, "the results table hides a skipped lane"
    code, out, _ = _gate_exit(workflow, {SLACK_JOB: "skipped"}, **reval)
    assert code != 0, "a skipped lane passes the gate on a revalidation run"
    assert f"{SLACK_JOB}: skipped" in out
    for result in ("failure", "cancelled"):
        code, out, _ = _gate_exit(workflow, {SLACK_JOB: result})
        assert code != 0, f"a '{result}' lane passes the gate"
        assert f"{SLACK_JOB}: {result}" in out
    _, out, _ = _gate_exit(workflow, {SLACK_JOB: "failure", CANOPY_CONTRACT_JOB: "cancelled"})
    assert f"{SLACK_JOB}: failure" in out, "the gate names only the first bad lane"
    assert f"{CANOPY_CONTRACT_JOB}: cancelled" in out, "the gate names only the first bad lane"


def test_the_gate_rule__mutation_passes_a_skip_on_a_revalidation_run() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    kept = [line for line in step["run"].splitlines(keepends=True) if "REVALIDATE" not in line]
    assert len(kept) == len(step["run"].splitlines()) - 1, "expected exactly one line dropped"
    step["run"] = "".join(kept)
    with pytest.raises(AssertionError, match="passes the gate on a revalidation run"):
        test_the_gate_rule(mutated)


def test_the_gate_rule__mutation_passes_a_cancel() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    original = step["run"]
    step["run"] = original.replace(
        'passing=\'["success", "skipped"]\'', 'passing=\'["success", "skipped", "cancelled"]\''
    )
    assert step["run"] != original, "no passing list in the gate — mutation is stale"
    with pytest.raises(AssertionError, match="'cancelled' lane passes the gate"):
        test_the_gate_rule(mutated)


def test_the_gate_rule__mutation_names_only_the_first_bad_lane() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    original = step["run"]
    step["run"] = original.replace('echo "$bad"', "echo \"${bad%%$'\\n'*}\"")
    assert step["run"] != original, "no report of the bad lanes — mutation is stale"
    with pytest.raises(AssertionError, match="only the first bad lane"):
        test_the_gate_rule(mutated)


def test_the_gate_holds_the_baseline_push(workflow: dict[str, Any] | None = None) -> None:
    """A failed or cancelled baseline push fails the gate: a PR whose new baseline never
    reached its branch is not green. Its skip passes on every event, a revalidation
    included, because it runs only when a same-repo PR rendered a baseline; that
    exemption is the push job's alone (``test_the_gate_rule`` holds every other lane)."""
    wf = workflow if workflow is not None else _load_workflow()
    assert BASELINE_PUSH_JOB in _jobs(wf)[GATE_JOB]["needs"], "the gate does not wait for the push"
    reval = {"EVENT_NAME": "workflow_dispatch", "REVALIDATE": "true"}
    for env in ({}, reval):
        for result in ("failure", "cancelled"):
            code, out, _ = _gate_exit(wf, {BASELINE_PUSH_JOB: result}, **env)
            assert code != 0 and f"{BASELINE_PUSH_JOB}: {result}" in out, (
                f"a '{result}' baseline push passes the gate"
            )
    for env in ({}, {"EVENT_NAME": "push"}, reval, {"PR_AUTHOR": "dependabot[bot]"}):
        code, out, _ = _gate_exit(wf, {BASELINE_PUSH_JOB: "skipped"}, **env)
        assert code == 0, f"a skipped baseline push fails the gate under {env}: {out}"


def test_the_gate_holds_the_baseline_push__mutation_drops_it_from_needs() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[GATE_JOB]["needs"].remove(BASELINE_PUSH_JOB)
    with pytest.raises(AssertionError, match="does not wait for the push"):
        test_the_gate_holds_the_baseline_push(mutated)


def test_the_gate_holds_the_baseline_push__mutation_fails_its_skip() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    original = step["run"]
    step["run"] = original.replace('| select(.key != $push or .value.result != "skipped") ', "")
    assert step["run"] != original, "no push exemption in the gate — mutation is stale"
    with pytest.raises(AssertionError, match="skipped baseline push fails the gate"):
        test_the_gate_holds_the_baseline_push(mutated)


def test_the_gate_holds_the_baseline_push__mutation_exempts_every_skip() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    original = step["run"]
    step["run"] = original.replace(".key != $push or ", "")
    assert step["run"] != original, "no push exemption in the gate — mutation is stale"
    with pytest.raises(AssertionError, match="passes the gate on a revalidation run"):
        test_the_gate_rule(mutated)


def test_the_gate_holds_the_baseline_push__mutation_passes_its_failure() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    original = step["run"]
    step["run"] = original.replace(
        '.value.result != "skipped"', '(.value.result | IN("skipped", "failure") | not)'
    )
    assert step["run"] != original, "no push exemption in the gate — mutation is stale"
    with pytest.raises(AssertionError, match="'failure' baseline push passes the gate"):
        test_the_gate_holds_the_baseline_push(mutated)


def _always_on_lanes_that_can_skip_unseen(wf: dict[str, Any]) -> list[str]:
    """Needed jobs with no `if:` whose upstream could skip them without failing the gate.

    Such a job skips only when something it needs did not succeed; if every job
    upstream of it is itself needed, always on and gated, that cause already fails
    the gate, so passing its skip loses nothing."""
    jobs, gated = _jobs(wf), set(_jobs(wf)[GATE_JOB]["needs"])
    problems = []
    for job in sorted(gated):
        if "if" in jobs[job]:
            continue
        todo, seen = [job], set()
        while todo:
            upstream = jobs[todo.pop()].get("needs") or []
            for up in [upstream] if isinstance(upstream, str) else upstream:
                if up not in seen:
                    seen.add(up)
                    todo.append(up)
        problems += [f"{job} <- {up}" for up in sorted(seen) if up not in gated or "if" in jobs[up]]
    return problems


def test_an_always_on_lane_never_skips_past_the_gate(workflow: dict[str, Any]) -> None:
    """The rule passes a skip, so a job that must run (no job-level `if:`) may skip
    only behind an upstream failure the gate already fails on."""
    assert "connectors-compat" in _jobs(workflow)[GATE_JOB]["needs"]  # the case this guards
    assert _always_on_lanes_that_can_skip_unseen(workflow) == []


def test_an_always_on_lane_never_skips_past_the_gate__mutation_conditions_the_upstream() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)["connectors-compat-plan"]["if"] = "github.event_name == 'push'"
    assert _always_on_lanes_that_can_skip_unseen(mutated) == [
        "connectors-compat <- connectors-compat-plan",
        "framework-at-connectors-floor <- connectors-compat-plan",
        # The facility floor lane installs the connectors floor too.
        "framework-at-facility-floor <- connectors-compat-plan",
    ]


def test_an_always_on_lane_never_skips_past_the_gate__mutation_ungates_the_upstream() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[GATE_JOB]["needs"].remove("connectors-compat-plan")
    with pytest.raises(AssertionError):
        test_an_always_on_lane_never_skips_past_the_gate(mutated)


def test_gate_has_no_advisory_tier(workflow: dict[str, Any]) -> None:
    """No lane result may be waved through as 'non-blocking': every checked
    lane either passes, is legitimately skipped (its ``if:`` didn't match the
    event), or fails the gate. The literal advisory marker phrase from the
    old gate must never reappear."""
    run_text = _gate_run_text(workflow)
    assert "non-blocking" not in run_text
    assert "exit 1" in run_text


def _gating_e2e_jobs(wf: dict[str, Any]) -> list[str]:
    return [j for j in (ORM_JOB, OVERLAY_JOB, CATALOG_JOB, SANDBOX_JOB) if _gated_lane(wf, j)]


def test_all_checks_passed_needs_promoted_and_new_lanes(workflow: dict[str, Any]) -> None:
    """The two extracted lanes AND the two bluesky lanes must all gate the
    merge. Deliberately `all`, not `any` — the same
    silent-partial-fix guard shape as ``_needs_contains_both_new_jobs``."""
    assert _gating_e2e_jobs(workflow) == [ORM_JOB, OVERLAY_JOB, CATALOG_JOB, SANDBOX_JOB]


def test_all_checks_passed_needs_promoted_lanes__mutation_drops_sandbox() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, SANDBOX_JOB)
    assert _gated_lane(mutated, CATALOG_JOB)  # the other survives untouched
    with pytest.raises(AssertionError):
        assert _gating_e2e_jobs(mutated) == [ORM_JOB, OVERLAY_JOB, CATALOG_JOB, SANDBOX_JOB]


# ---------------------------------------------------------------------------
# dependency-floor lane: the declared pandas/numpy minimums are actually run
# ---------------------------------------------------------------------------


def test_dependency_floor_job_pins_the_versions_pyproject_declares() -> None:
    """The lane certifies nothing if its pin drifts from the declared floor."""
    pyproject = tomllib.loads((CI_YML.parents[2] / "pyproject.toml").read_text())
    declared = {
        dep.split(">=")[0]: dep.split(">=")[1]
        for dep in pyproject["project"]["dependencies"]
        if dep.startswith(("pandas>=", "numpy>="))
    }
    assert declared, "pyproject no longer declares pandas/numpy floors"

    job = json.dumps(_jobs(_load_workflow())[FLOOR_JOB])
    for package, floor in declared.items():
        assert f"{package}=={floor}" in job, (
            f"{FLOOR_JOB} does not pin {package}=={floor}; pyproject declares >={floor}"
        )


def test_dependency_floor_job_keeps_the_pin_when_running_tests() -> None:
    """A bare ``uv run`` re-syncs and silently restores the newest pandas,
    so every ``uv run`` in the job must carry ``--no-sync``.
    """
    steps = _jobs(_load_workflow())[FLOOR_JOB]["steps"]
    uv_runs = [s["run"] for s in steps if "uv run" in s.get("run", "")]
    assert uv_runs, f"{FLOOR_JOB} has no `uv run` step"
    for run in uv_runs:
        assert "uv run --no-sync" in run, f"`uv run` without --no-sync would undo the pin: {run!r}"


# ---------------------------------------------------------------------------
# (i) Nextcloud fixture image-pin drift guard
# ---------------------------------------------------------------------------
#
# .github/workflows/build-nextcloud-fixture.yml already cross-checks the four
# values that live INSIDE the Dockerfile and refuses to publish on any
# disagreement. What no workflow can see is the fifth value: the ghcr tag the
# e2e module asks for at run time. That constant is what binds the published
# image to the pins it claims to carry, so a bump that moves `FROM`/`ARG`
# without moving the tag (or the reverse) yields an image whose name lies about
# its contents. The comparison below is therefore always against the
# authoritative `FROM`/`ARG`, never against the `# ..._PIN=` comments — a guard
# that validated a comment against a comment would constrain nothing.

_FROM_RE = re.compile(r"^FROM\s+nextcloud:(\S+)-apache\s*$", re.MULTILINE)
_ARG_RE = re.compile(r"^ARG\s+SPREED_VERSION=(\S+)\s*$", re.MULTILINE)
_NEXTCLOUD_COMMENT_RE = re.compile(r"^#\s*NEXTCLOUD_PIN=(\S+)\s*$", re.MULTILINE)
_SPREED_COMMENT_RE = re.compile(r"^#\s*SPREED_PIN=(\S+)\s*$", re.MULTILINE)


def _dockerfile_text() -> str:
    return (CI_YML.parents[2] / NEXTCLOUD_DOCKERFILE).read_text(encoding="utf-8")


def _sole_match(pattern: re.Pattern[str], text: str, label: str) -> str:
    found = pattern.findall(text)
    assert len(found) == 1, f"expected exactly one {label} in {NEXTCLOUD_DOCKERFILE}; got {found}"
    return found[0]


def _e2e_fixture_image() -> str:
    """The image reference constant from the e2e module, imported not regexed.

    The module imports cleanly with no container runtime present: its only
    module-level runtime touch is ``shutil.which`` inside a ``skipif`` marker,
    and the daemon/image checks are ``pytest.skip`` calls inside a fixture
    body. So the real object is available, and a source parse would only be a
    second, weaker spelling of the same fact. Loaded under a private module
    name so it can never collide with pytest's own collection of that file.
    """
    spec = importlib.util.spec_from_file_location(
        "_nextcloud_e2e_pin_probe", CI_YML.parents[2] / NEXTCLOUD_TEST_FILE
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before exec_module: @dataclass resolves annotations through
    # sys.modules[cls.__module__] and raises AttributeError without it.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return str(module.NEXTCLOUD_FIXTURE_IMAGE)
    finally:
        sys.modules.pop(spec.name, None)


def _assert_fixture_pins_agree(dockerfile_text: str, image_reference: str) -> None:
    """The whole pin contract in one place, parameterized on its two inputs so
    a mutation can feed it a drifted copy of either side."""
    nextcloud = _sole_match(_FROM_RE, dockerfile_text, "FROM nextcloud:<ver>-apache")
    spreed = _sole_match(_ARG_RE, dockerfile_text, "ARG SPREED_VERSION=<ver>")
    nextcloud_comment = _sole_match(_NEXTCLOUD_COMMENT_RE, dockerfile_text, "# NEXTCLOUD_PIN=")
    spreed_comment = _sole_match(_SPREED_COMMENT_RE, dockerfile_text, "# SPREED_PIN=")

    assert nextcloud == nextcloud_comment, (
        f"Dockerfile FROM pins nextcloud {nextcloud} but the NEXTCLOUD_PIN comment "
        f"says {nextcloud_comment}"
    )
    assert spreed == spreed_comment, (
        f"Dockerfile ARG pins spreed {spreed} but the SPREED_PIN comment says {spreed_comment}"
    )

    expected_tag = f"{nextcloud}-spreed{spreed}"
    actual_tag = image_reference.rsplit(":", 1)[-1]
    assert actual_tag == expected_tag, (
        f"{NEXTCLOUD_TEST_FILE}'s NEXTCLOUD_FIXTURE_IMAGE is tagged {actual_tag!r}, but the "
        f"authoritative FROM/ARG in {NEXTCLOUD_DOCKERFILE} build {expected_tag!r} — the "
        f"published image would advertise contents it does not have"
    )


def test_nextcloud_fixture_pins_agree_across_dockerfile_and_e2e_module() -> None:
    _assert_fixture_pins_agree(_dockerfile_text(), _e2e_fixture_image())


def test_nextcloud_fixture_pins__mutation_bumps_from_without_the_tag() -> None:
    """The real drift shape: someone bumps the base image (and dutifully the
    NEXTCLOUD_PIN comment with it) but leaves the module's ghcr tag behind."""
    text = _dockerfile_text()
    mutated = text.replace("FROM nextcloud:33.0.7-apache", "FROM nextcloud:33.0.8-apache").replace(
        "NEXTCLOUD_PIN=33.0.7", "NEXTCLOUD_PIN=33.0.8"
    )
    assert mutated != text, "mutation matched nothing — the pin spelling moved"
    with pytest.raises(AssertionError, match="advertise contents it does not have"):
        _assert_fixture_pins_agree(mutated, _e2e_fixture_image())


def test_nextcloud_fixture_pins__mutation_bumps_spreed_arg_without_the_tag() -> None:
    """Same failure from the other authoritative value, proving both halves of
    the derived tag are independently load-bearing."""
    text = _dockerfile_text()
    mutated = text.replace("ARG SPREED_VERSION=23.0.9", "ARG SPREED_VERSION=23.1.0").replace(
        "SPREED_PIN=23.0.9", "SPREED_PIN=23.1.0"
    )
    assert mutated != text, "mutation matched nothing — the pin spelling moved"
    with pytest.raises(AssertionError, match="advertise contents it does not have"):
        _assert_fixture_pins_agree(mutated, _e2e_fixture_image())


def test_nextcloud_fixture_pins__mutation_comment_drifts_from_authoritative_from() -> None:
    """Bumping only the comment must fail on the comment/authoritative check —
    and must NOT be waved through by the tag check, which is deliberately
    derived from FROM/ARG and would still agree here."""
    text = _dockerfile_text()
    mutated = text.replace("NEXTCLOUD_PIN=33.0.7", "NEXTCLOUD_PIN=33.0.8")
    assert mutated != text, "mutation matched nothing — the pin spelling moved"
    with pytest.raises(AssertionError, match="NEXTCLOUD_PIN comment"):
        _assert_fixture_pins_agree(mutated, _e2e_fixture_image())


def test_nextcloud_fixture_pins__mutation_tag_drifts_from_dockerfile() -> None:
    """And the inverse: the module's tag moves while the Dockerfile stands
    still. Feeding a drifted reference through the same helper proves the tag
    comparison, not just the comment comparison, is doing work."""
    with pytest.raises(AssertionError, match="advertise contents it does not have"):
        _assert_fixture_pins_agree(
            _dockerfile_text(), "ghcr.io/als-apg/nextcloud-talk-fixture:33.0.7-spreed23.1.0"
        )


# ---------------------------------------------------------------------------
# (j) gchat-bridge-e2e lane
# ---------------------------------------------------------------------------


def _emulator_container_e2e_files() -> list[str]:
    """Every ``tests/e2e/`` file that reaches the fixed-name Pub/Sub emulator
    container, found by the fixture's own name.

    The scan token is the FIXTURE name, not the module name, and deliberately
    so: ``tests/e2e/fixtures/conftest.py`` registers ``pubsub_emulator``
    directory-wide, so a file there can reach the container by taking it as a
    test argument without importing anything. ``pubsub_emulator`` is a
    substring of ``gchat_pubsub_emulator``, so this one token covers the
    import spelling and the fixture-argument spelling at once.

    Text scan rather than collection, for the same reason as the
    ``dockerbuild`` scan above: importing these files needs their heavy
    optional e2e dependencies, and both spellings are always literal.
    """
    e2e_dir = CI_YML.parents[2] / "tests" / "e2e"
    return sorted(
        p.relative_to(e2e_dir.parents[1]).as_posix()
        for p, source in _e2e_test_sources().items()
        if PUBSUB_FIXTURE_NAME in source
    )


def test_every_emulator_container_file_leaves_the_shared_lane() -> None:
    """The collision this guard exists for: ``PubSubEmulator.start()`` pre-cleans
    by ``rm -f``-ing the exact container name it is about to use, and every file
    below reaches that same name. The shared e2e lane runs ``-n 4 --dist
    loadfile``, which keeps a file's tests on one worker but runs different
    FILES concurrently — so two of these landing in that lane means one file's
    pre-clean kills the other's live emulator mid-test. Ignoring only the
    bridge module would fix today's pair and leave the hazard armed for the
    next file to use the fixture, so the guard is over the whole scan."""
    files = _emulator_container_e2e_files()
    assert set(files) >= {GCHAT_SMOKE_FILE, GCHAT_TEST_FILE}, (
        f"emulator-fixture scan found {files} — expected at least the two Google Chat "
        f"files; the fixture module was renamed or the scan broke"
    )
    left = _left_in_shared_lane(files)
    assert left == [], (
        f"file(s) using the fixed-name Pub/Sub emulator container the '{E2E_TESTS_JOB}' "
        f"lane still runs: {left} — they would run concurrently there and tear down "
        f"each other's emulator"
    )


def _gchat_pytest_steps(wf: dict[str, Any]) -> list[dict[str, Any]]:
    """The gchat job's pytest invocations, in the order Actions will run them.

    Matched on the full ``uv run pytest`` invocation rather than a bare
    ``pytest`` substring, so a step that only MENTIONS pytest — in a comment,
    or in a message naming the command a developer should run locally — is not
    mistaken for one that runs it. A false positive there would be read as an
    unguarded emulator user and fail the sequencing check for no reason.
    """
    return [s for s in _jobs(wf)[GCHAT_JOB]["steps"] if "uv run pytest " in s.get("run", "")]


def _emulator_files_per_step(wf: dict[str, Any]) -> list[list[str]]:
    """For each pytest step, which emulator-using files it selects."""
    files = _emulator_container_e2e_files()
    return [sorted(f for f in files if f in step["run"]) for step in _gchat_pytest_steps(wf)]


def test_emulator_files_run_one_per_sequential_step(workflow: dict[str, Any]) -> None:
    """Having moved both files out of the parallel lane, the job they moved
    INTO must not reintroduce the same overlap. Two properties make that
    provable rather than incidental: one file per pytest step (Actions runs
    steps strictly in order, in separate processes, so two steps can never
    overlap), and no xdist flags (which would parallelize within a step). A
    single pytest invocation naming both files would satisfy neither — it puts
    two module-scoped emulator fixtures in one process, where teardown order
    decides whether they overlap."""
    per_step = _emulator_files_per_step(workflow)
    assert [len(selected) for selected in per_step] == [1] * len(per_step), (
        f"each pytest step in '{GCHAT_JOB}' must select exactly one emulator-using file; "
        f"got {per_step}"
    )
    assert sorted(f for selected in per_step for f in selected) == (
        _emulator_container_e2e_files()
    ), f"'{GCHAT_JOB}' must run every emulator-using file exactly once; got {per_step}"
    for step in _gchat_pytest_steps(workflow):
        assert not _XDIST_WORKERS_RE.search(step["run"]), (
            f"step {step.get('name')!r} runs pytest with xdist workers; the emulator's "
            f"fixed container name cannot survive parallel workers"
        )
        assert "--dist" not in step["run"], (
            f"step {step.get('name')!r} sets an xdist dist mode; this job must stay serial"
        )


def test_emulator_files_run_one_per_step__mutation_merges_both_into_one_step() -> None:
    """The tempting simplification — one pytest call listing both files — must
    fail, because it makes non-overlap depend on fixture teardown order rather
    than on the job's structure."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _gchat_pytest_steps(mutated)
    assert len(steps) == 2, f"expected two pytest steps to merge; got {len(steps)}"
    steps[0]["run"] = steps[0]["run"].replace(
        GCHAT_SMOKE_FILE, f"{GCHAT_SMOKE_FILE} {GCHAT_TEST_FILE}"
    )
    _jobs(mutated)[GCHAT_JOB]["steps"].remove(steps[1])
    with pytest.raises(AssertionError):
        test_emulator_files_run_one_per_sequential_step(mutated)


def test_emulator_files_run_one_per_step__mutation_adds_xdist_workers() -> None:
    """Speeding the job up with ``-n 2`` reinstates the collision inside a
    single step, so the pin must reject it."""
    mutated = copy.deepcopy(_load_workflow())
    step = _gchat_pytest_steps(mutated)[0]
    step["run"] = step["run"].replace("-v --tb=short", "-v --tb=short -n 2")
    with pytest.raises(AssertionError, match="xdist workers"):
        test_emulator_files_run_one_per_sequential_step(mutated)


def _gchat_install_cmd(wf: dict[str, Any]) -> str:
    return _find_named_step(wf, GCHAT_JOB, "Install osprey")["run"]


def test_gchat_job_installs_the_gchat_extra(workflow: dict[str, Any]) -> None:
    """The e2e module drives a REAL ``google-cloud-pubsub`` client against the
    emulator and guards that with a module-level ``skipif``, so a job that
    syncs only ``dev`` skips the entire file and reports success — a green
    check over zero executed tests, confirmed live before this lane existed."""
    cmd = _gchat_install_cmd(workflow)
    assert f"--extra {GCHAT_EXTRA}" in cmd, (
        f"'{GCHAT_JOB}' must `uv sync --extra {GCHAT_EXTRA}`; got: {cmd}"
    )


def test_gchat_job_installs_the_gchat_extra__mutation_drops_extra() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GCHAT_JOB, "Install osprey")
    step["run"] = step["run"].replace(f" --extra {GCHAT_EXTRA}", "")
    with pytest.raises(AssertionError):
        test_gchat_job_installs_the_gchat_extra(mutated)


def test_gchat_bridge_job_declares_llm_secret(workflow: dict[str, Any]) -> None:
    """Same shape as the dispatch-overlay check, for the same reason: the
    agentic tier in this module runs a REAL agent turn and is marked
    ``requires_als_apg``, which the root conftest turns into a skip when the
    key is absent. The zero-skip gate would catch that, but only as "something
    skipped"; this assertion names the cause, and fails at the one place a
    reviewer would look for it."""
    assert _job_declares_secret(workflow, GCHAT_JOB, SECRET_TOKEN)


def test_gchat_bridge_job_declares_llm_secret__mutation_strips_secret() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"][GCHAT_JOB] = json.loads(
        json.dumps(mutated["jobs"][GCHAT_JOB]).replace("secrets.ALS_APG_API_KEY", "")
    )
    with pytest.raises(AssertionError):
        assert _job_declares_secret(mutated, GCHAT_JOB, SECRET_TOKEN)


# ---------------------------------------------------------------------------
# (k) teams-bridge-e2e lane
# ---------------------------------------------------------------------------


#: Matches both ``uv run pytest`` and ``uv run --no-sync pytest`` so the
#: ``--no-sync`` pin below still FINDS the step it is asserting about after the
#: flag is mutated away — a finder keyed on the flag would silently find no
#: steps and pass.
_UV_PYTEST_RE = re.compile(r"uv run [^\n]*\bpytest ")


def _teams_pytest_steps(wf: dict[str, Any]) -> list[dict[str, Any]]:
    """The Teams job's pytest invocations, in the order Actions will run them."""
    return [s for s in _jobs(wf)[TEAMS_JOB]["steps"] if _UV_PYTEST_RE.search(s.get("run", ""))]


def test_teams_job_runs_both_teams_files(workflow: dict[str, Any]) -> None:
    """Having moved both files out of the shared lane, this is the lane they
    moved INTO — so it must actually name both. Dropping either leaves a file
    that runs nowhere while every check stays green, which is the same
    silent-coverage-loss shape the ``--ignore`` guard above defends from the
    other side. How many steps they are split across is deliberately not
    pinned: this lane starts no container and binds no host port, so nothing
    makes one arrangement safer than another."""
    selected = " ".join(step["run"] for step in _teams_pytest_steps(workflow))
    missing = [f for f in (TEAMS_SMOKE_FILE, TEAMS_TEST_FILE) if f not in selected]
    assert missing == [], f"'{TEAMS_JOB}' runs no pytest step naming: {missing}"


def test_teams_job_runs_both_teams_files__mutation_drops_the_module() -> None:
    """The tempting half-lane: fixtures prove the fakes answer, and the bridge
    cells — the thing the lane exists for — quietly stop running."""
    mutated = copy.deepcopy(_load_workflow())
    step = _teams_pytest_steps(mutated)[0]
    kept = [line for line in step["run"].splitlines(keepends=True) if TEAMS_TEST_FILE not in line]
    assert len(kept) == len(step["run"].splitlines()) - 1, "expected exactly one line dropped"
    step["run"] = "".join(kept)
    assert TEAMS_SMOKE_FILE in step["run"]  # the fixture half survives
    with pytest.raises(AssertionError):
        test_teams_job_runs_both_teams_files(mutated)


def _teams_install_cmd(wf: dict[str, Any]) -> str:
    return _find_named_step(wf, TEAMS_JOB, "Install osprey")["run"]


def test_teams_job_installs_the_teams_extra(workflow: dict[str, Any]) -> None:
    """Load-bearing at COLLECTION time, which makes it stricter than the Google
    Chat case: that module skips itself without its extra, this one imports
    ``azure.servicebus`` at module scope and errors. A job that syncs only
    ``dev`` therefore reds — but it reds with an import traceback that reads
    like a code bug, so the requirement is pinned where the cause is named."""
    cmd = _teams_install_cmd(workflow)
    assert f"--extra {TEAMS_EXTRA}" in cmd, (
        f"'{TEAMS_JOB}' must `uv sync --extra {TEAMS_EXTRA}`; got: {cmd}"
    )


def test_teams_job_installs_the_teams_extra__mutation_drops_extra() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, TEAMS_JOB, "Install osprey")
    step["run"] = step["run"].replace(f" --extra {TEAMS_EXTRA}", "")
    with pytest.raises(AssertionError):
        test_teams_job_installs_the_teams_extra(mutated)


def test_teams_job_runs_pytest_without_resyncing(workflow: dict[str, Any]) -> None:
    """The other half of the extra, and the half that looks like nothing: a bare
    ``uv run pytest`` re-syncs the environment to the project's default extras
    first, which strips ``azure-servicebus`` straight back out of the venv the
    step above just built. The lane then fails at collection with the extra
    plainly installed in its own log. ``--no-sync`` is what makes the install
    step mean something."""
    steps = _teams_pytest_steps(workflow)
    assert steps, f"'{TEAMS_JOB}' runs no pytest step at all"
    unsynced = [s.get("name") for s in steps if "uv run --no-sync pytest" not in s["run"]]
    assert unsynced == [], (
        f"pytest step(s) in '{TEAMS_JOB}' missing `--no-sync`: {unsynced} — a bare "
        f"`uv run` re-syncs and drops the '{TEAMS_EXTRA}' extra"
    )


def test_teams_job_runs_pytest_without_resyncing__mutation_drops_the_flag() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _teams_pytest_steps(mutated)[0]
    step["run"] = step["run"].replace("uv run --no-sync pytest", "uv run pytest")
    assert _teams_pytest_steps(mutated), "the finder must still see the step it asserts about"
    with pytest.raises(AssertionError, match="missing `--no-sync`"):
        test_teams_job_runs_pytest_without_resyncing(mutated)


def test_teams_bridge_job_runs_on_every_pull_request(workflow: dict[str, Any]) -> None:
    """The whole point of a secret-free, container-free bridge lane: no ``if:``
    gate, so it also runs on fork and Dependabot pull requests, where every
    label-gated lane skips. An ``if:`` added here would not fail anything —
    the lane would simply stop running on most PRs while reporting success as a
    skip, which is the failure mode the gated lanes accept in exchange for the
    money they save and this one has no reason to."""
    assert "if" not in _jobs(workflow)[TEAMS_JOB], (
        f"'{TEAMS_JOB}' declares an `if:` gate: {_jobs(workflow)[TEAMS_JOB].get('if')!r} — "
        f"it spends no model tokens and pulls no image, so it runs unconditionally"
    )


def test_teams_bridge_job_runs_on_every_pull_request__mutation_adds_label_gate() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[TEAMS_JOB]["if"] = FULL_CI_LABEL_CLAUSE
    with pytest.raises(AssertionError, match="declares an `if:` gate"):
        test_teams_bridge_job_runs_on_every_pull_request(mutated)


# ---------------------------------------------------------------------------
# (k2) slack-bridge-e2e lane
# ---------------------------------------------------------------------------
#
# The Teams lane's shape minus its extra: the Slack adapter's one third-party
# need is a core dependency, so there is no install to pin. What is pinned is
# the rest — both files leave the shared lane and arrive here, every skip
# fails the job, no `if:` gate (pinned once by the Teams test above: Slack runs
# in the same `teams-slack-bridge-e2e` job), and the merge gate reads the result.


def _slack_pytest_steps(wf: dict[str, Any]) -> list[dict[str, Any]]:
    """The Slack job's pytest invocations, in the order Actions will run them."""
    return [s for s in _jobs(wf)[SLACK_JOB]["steps"] if _UV_PYTEST_RE.search(s.get("run", ""))]


def test_slack_job_runs_both_slack_files(workflow: dict[str, Any]) -> None:
    """The lane the two files moved INTO must name both; dropping either leaves
    a file that runs nowhere while every check stays green."""
    selected = " ".join(step["run"] for step in _slack_pytest_steps(workflow))
    missing = [f for f in (SLACK_SMOKE_FILE, SLACK_TEST_FILE) if f not in selected]
    assert missing == [], f"'{SLACK_JOB}' runs no pytest step naming: {missing}"


def test_slack_job_runs_both_slack_files__mutation_drops_the_module() -> None:
    """Fixtures still prove the fakes answer while the bridge cells stop running."""
    mutated = copy.deepcopy(_load_workflow())
    step = _slack_pytest_steps(mutated)[0]
    kept = [line for line in step["run"].splitlines(keepends=True) if SLACK_TEST_FILE not in line]
    assert len(kept) == len(step["run"].splitlines()) - 1, "expected exactly one line dropped"
    step["run"] = "".join(kept)
    assert SLACK_SMOKE_FILE in step["run"]  # the fixture half survives
    with pytest.raises(AssertionError):
        test_slack_job_runs_both_slack_files(mutated)


# ---------------------------------------------------------------------------
# the model-free end-to-end lane: the tests/e2e files that reach no gateway
# ---------------------------------------------------------------------------


def _model_free_selected_paths(lanes: tuple[Any, ...] = check_set.LANES) -> list[str]:
    """The paths the model-free lane's run step hands pytest: its lane's modules,
    derived at run time by ``scripts/ci/e2e_shared_lane.py modules``."""
    return e2e_shared_lane.modules(NO_MODEL_JOB, lanes)


def _with_model_free_modules(*modules: str) -> tuple[Any, ...]:
    """The lanes, with the model-free lane naming *modules* instead of its own."""
    return tuple(
        replace(lane, modules=modules) if lane.id == NO_MODEL_JOB else lane
        for lane in check_set.LANES
    )


def _record_lane_paths(wf: dict[str, Any]) -> list[str]:
    """The paths the agent record lane's run step hands pytest to collect."""
    run_text = _find_named_step(wf, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)["run"]
    return [token for token in run_text.split() if token.startswith("tests/")]


def _model_free_lanes_paths(wf: dict[str, Any]) -> list[str]:
    """Every path either model-free lane runs."""
    return [*_model_free_selected_paths(), *_record_lane_paths(wf)]


#: A child's pytest run with a plugin that writes, per collected test, whether it
#: carries the ``model_free`` marker. ``iter_markers`` is what ``-m`` matches a
#: bare marker name against, so the marked lines are what ``-m model_free``
#: would select from the same collection.
_MARKED_COLLECTION = """
import sys
import pytest

class _Marks:
    def pytest_collection_finish(self, session):
        with open(sys.argv[1], "w", encoding="utf-8") as out:
            for item in session.items:
                marked = next(item.iter_markers("model_free"), None) is not None
                out.write(("1" if marked else "0") + "\\t" + item.nodeid + "\\n")

sys.exit(pytest.main(sys.argv[2:], plugins=[_Marks()]))
"""


def _collected_marks(args: list[str], scratch: Path) -> dict[str, bool]:
    """Each node id pytest collects for ``args``, from the repo root, with
    whether it carries the ``model_free`` marker; one collection.

    ``--collect-only`` is exempt from the e2e provider refusal, so no provider
    has to be named. The child starts without the outer run's options and
    diagnostics directory, which are the outer run's own, and, since it only
    collects test code, without coverage's subprocess hand-off.
    """
    listing = scratch / "collected-marks.tsv"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _MARKED_COLLECTION,
            str(listing),
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            *args,
        ],
        cwd=CI_YML.parents[2],
        capture_output=True,
        text=True,
        timeout=300,
        env=outer_run_free_env(also_drop=(COVERAGE_HANDOFF_PREFIX,)),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [line.split("\t", 1) for line in listing.read_text(encoding="utf-8").splitlines()]
    return {nodeid: flag == "1" for flag, nodeid in rows}


def test_the_model_free_marker_equals_the_model_free_lane_selection(
    workflow: dict[str, Any], tmp_path: Path
) -> None:
    """A run that names no provider may select only ``model_free`` tests, and
    the lane is where those tests run. A test the lane runs without the marker
    would be refused in a run with no provider; a marked test the lane leaves
    out claims a lane that never runs it."""
    paths = _model_free_lanes_paths(workflow)
    collected = _collected_marks(paths, tmp_path)
    assert collected, "the model-free lanes collect no test; this equality is vacuous"
    marked = {nodeid for nodeid, is_marked in collected.items() if is_marked}
    selected = set(collected)
    lanes = f"'{NO_MODEL_JOB}'/'{RECORD_E2E_JOB}'"
    assert marked == selected, (
        f"marked model_free but not run by {lanes}: {sorted(marked - selected)}; "
        f"run by {lanes} but not marked model_free: {sorted(selected - marked)}"
    )


def test_only_the_model_free_lane_files_carry_the_marker(workflow: dict[str, Any]) -> None:
    """The equality above collects only the lane's own files; a marked module
    anywhere else under ``tests/e2e/`` is read from source instead of from a
    whole-directory collection."""
    root = CI_YML.parents[2]
    # A module no CI job runs claims no lane, and runs with no provider named.
    lane = {*_model_free_lanes_paths(workflow), *framework_checks.E2E_OFF_CI}
    stray = sorted(
        path.relative_to(root).as_posix()
        for path in (root / "tests" / "e2e").rglob("test_*.py")
        if "mark.model_free" in path.read_text(encoding="utf-8")
        and path.relative_to(root).as_posix() not in lane
    )
    assert stray == [], (
        f"marked model_free but neither a module of the '{NO_MODEL_JOB}' lane in LANES "
        f"(scripts/repo_checks.py) nor named in '{RECORD_E2E_RUN_STEP}': {stray}"
    )


#: How the model-free step derives its paths: the lane's modules, read at run time.
NO_MODEL_MODULES_CMD = f"python3 scripts/ci/e2e_shared_lane.py modules {NO_MODEL_JOB}"
NO_MODEL_SPLICE = 'uv run pytest "${modules[@]}"'


def _model_free_step_problems(wf: dict[str, Any]) -> list[str]:
    """Why the model-free step would not run exactly its lane's modules, if it would not."""
    run = _find_named_step(wf, NO_MODEL_JOB, NO_MODEL_RUN_STEP)["run"]
    asked = re.search(rf"{re.escape(NO_MODEL_MODULES_CMD)}\s", run)
    derive, splice = asked.start() if asked else -1, run.find(NO_MODEL_SPLICE)
    problems = []
    if derive < 0:
        problems.append(f"does not run {NO_MODEL_MODULES_CMD!r}")
    if splice < 0:
        problems.append("hands pytest no derived list")
    if named := [token for token in run.split() if token.startswith("tests/")]:
        problems.append(f"names {named} itself")
    return problems


def test_model_free_step_runs_its_lanes_modules(workflow: dict[str, Any]) -> None:
    """The step takes its paths from the lane, as the shared lane takes its
    ``--ignore`` list. Handed no path, pytest would collect the whole tree, and
    the conftest's provider refusal would not stop it: ci.yml names
    ``OSPREY_E2E_PROVIDER`` workflow-wide. So an empty list never gets there:
    the script refuses a lane that names no modules and ``bash -e`` ends the
    step (tests/scripts/test_e2e_shared_lane.py), and the marker tests above
    red on a lane emptied while its modules keep ``model_free``. Past both,
    only the lane's ``-p no_skips`` gate would red the run, at its end."""
    assert _model_free_step_problems(workflow) == []


def test_model_free_step_runs_its_lanes_modules__mutation_asks_another_lane() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, NO_MODEL_JOB, NO_MODEL_RUN_STEP)
    step["run"] = step["run"].replace(NO_MODEL_MODULES_CMD, NO_MODEL_MODULES_CMD + "-x")
    assert _model_free_step_problems(mutated) == [f"does not run {NO_MODEL_MODULES_CMD!r}"]


def test_model_free_step_runs_its_lanes_modules__mutation_names_a_path_again() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, NO_MODEL_JOB, NO_MODEL_RUN_STEP)
    step["run"] = step["run"].replace(
        NO_MODEL_SPLICE, f"{NO_MODEL_SPLICE} tests/e2e/test_scripted_model.py"
    )
    assert _model_free_step_problems(mutated) == [
        "names ['tests/e2e/test_scripted_model.py'] itself"
    ]


def test_model_free_lane_exists(workflow: dict[str, Any]) -> None:
    assert NO_MODEL_JOB in _jobs(workflow)


def test_model_free_lane_exists__mutation_drops_job() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del mutated["jobs"][NO_MODEL_JOB]
    with pytest.raises(AssertionError):
        assert NO_MODEL_JOB in _jobs(mutated)


def test_model_free_lane_runs_on_fork_pull_requests(workflow: dict[str, Any]) -> None:
    """Every image the lane pulls is public and it declares no gateway key, so
    nothing in it needs a token a fork run does not hold: a same-repo clause
    would take the proof off contributors' pull requests for no reason, and a
    label clause would put a lane that can honestly run on every pull request
    back on the few that are labelled."""
    condition = _jobs(workflow)[NO_MODEL_JOB]["if"]
    assert "github.event_name == 'pull_request'" in condition, (
        f"'{NO_MODEL_JOB}' must run on pull requests"
    )
    assert SAME_REPO_CLAUSE not in condition, (
        f"'{NO_MODEL_JOB}' is limited to same-repo pull requests but pulls only "
        f"public images, so it must run on fork pull requests too"
    )
    assert FULL_CI_LABEL_CLAUSE not in condition, (
        f"'{NO_MODEL_JOB}' is label-gated but spends no model tokens"
    )


def test_model_free_lane_runs_on_fork_pull_requests__mutation_adds_the_label_gate() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[NO_MODEL_JOB]
    job["if"] = job["if"] + f" && {FULL_CI_LABEL_CLAUSE}"
    assert SAME_REPO_CLAUSE not in job["if"]  # the other half survives untouched
    with pytest.raises(AssertionError, match="spends no model tokens"):
        test_model_free_lane_runs_on_fork_pull_requests(mutated)


def test_model_free_lane_runs_on_fork_pull_requests__mutation_re_adds_the_same_repo_clause() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[NO_MODEL_JOB]
    job["if"] = job["if"] + f" && {SAME_REPO_CLAUSE}"
    assert FULL_CI_LABEL_CLAUSE not in job["if"]  # the other half survives untouched
    with pytest.raises(AssertionError, match="fork pull requests too"):
        test_model_free_lane_runs_on_fork_pull_requests(mutated)


def test_record_lane_shares_the_model_free_gate(workflow: dict[str, Any]) -> None:
    """The record replay is model-free too and pulls only public images: it runs on
    the same pull requests as the model-free lane, forks included (one anchor)."""
    jobs = _jobs(workflow)
    assert jobs[RECORD_E2E_JOB]["if"] == jobs[NO_MODEL_JOB]["if"], (
        f"'{RECORD_E2E_JOB}' gates differently from '{NO_MODEL_JOB}': "
        f"{jobs[RECORD_E2E_JOB]['if']!r}"
    )


def test_record_lane_shares_the_model_free_gate__mutation_same_repo_only() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[RECORD_E2E_JOB]
    job["if"] = job["if"] + f" && {SAME_REPO_CLAUSE}"
    with pytest.raises(AssertionError, match="gates differently"):
        test_record_lane_shares_the_model_free_gate(mutated)


def test_model_free_lane_carries_no_dependabot_guard(workflow: dict[str, Any]) -> None:
    """The actor guard is a secret guard: the lanes that carry it resolve
    ``ALS_APG_API_KEY``, and a Dependabot run resolves secrets against the
    Dependabot store rather than the Actions one. This lane resolves none,
    and every image it pulls is public. A neighbouring lane's condition copied here
    would drop the model-free proof from the pull requests that move the
    dependency set, and every other pin on this lane would stay green while
    it did. Absence is asserted only while the premise holds: a lane that
    grows an Actions secret fails the first half and wants the guard."""
    assert not _job_declares_secret(workflow, NO_MODEL_JOB, SECRET_TOKEN), (
        f"'{NO_MODEL_JOB}' now declares an Actions secret — the guard this case "
        f"asserts is absent belongs here"
    )
    condition = _jobs(workflow)[NO_MODEL_JOB]["if"]
    assert _DEPENDABOT_GUARD not in condition, (
        f"'{NO_MODEL_JOB}' excludes Dependabot but needs no Actions secret"
    )


def test_model_free_lane_carries_no_dependabot_guard__mutation_adds_the_actor_guard() -> None:
    """A neighbouring lane's actor guard appended to this condition. The
    existing pin on the same condition still passes — neither the same-repo
    clause nor the label clause is there — which is why the absence needs a pin
    of its own."""
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[NO_MODEL_JOB]
    job["if"] = job["if"] + f" && {_DEPENDABOT_GUARD}"
    test_model_free_lane_runs_on_fork_pull_requests(mutated)  # still green
    with pytest.raises(AssertionError, match="needs no Actions secret"):
        test_model_free_lane_carries_no_dependabot_guard(mutated)


def test_model_free_lane_carries_no_dependabot_guard__mutation_adds_the_gateway_key() -> None:
    """A lane that grows a secret wants the guard, so the case must stop
    asserting its absence rather than pin the lane into a red it cannot
    escape."""
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"][NO_MODEL_JOB]["steps"].append(
        {"name": "inject", "env": {"ALS_APG_API_KEY": "${{ secrets.ALS_APG_API_KEY }}"}}
    )
    assert _DEPENDABOT_GUARD not in _jobs(mutated)[NO_MODEL_JOB]["if"]  # guard half untouched
    with pytest.raises(AssertionError, match="now declares an Actions secret"):
        test_model_free_lane_carries_no_dependabot_guard(mutated)


# ---------------------------------------------------------------------------
# The agent record replay: its own model-free lane
# ---------------------------------------------------------------------------


def test_record_lane_runs_exactly_the_replay(workflow: dict[str, Any]) -> None:
    """Each replay case deploys a stack on the module's one port block, so it
    runs alone, serially, and by path — a path that stops existing exits
    pytest 4 instead of selecting nothing."""
    paths = _record_lane_paths(workflow)
    assert paths == [RECORD_E2E_FILE], f"'{RECORD_E2E_RUN_STEP}' runs {paths}, not the replay alone"
    assert (REPO_ROOT / RECORD_E2E_FILE).is_file(), f"{RECORD_E2E_FILE} is not on disk"
    run = _find_named_step(workflow, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)["run"]
    assert not re.search(r"(^|\s)(-n|--numprocesses)\b", run), (
        f"'{RECORD_E2E_RUN_STEP}' runs under xdist; its cases share one port block"
    )


def test_record_lane_runs_exactly_the_replay__mutation_adds_xdist() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)
    step["run"] = step["run"].replace("--durations=15", "--durations=15 -n 2")
    with pytest.raises(AssertionError, match="xdist"):
        test_record_lane_runs_exactly_the_replay(mutated)


def test_record_lane_runs_exactly_the_replay__mutation_adds_a_file() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)
    step["run"] = step["run"].replace(
        RECORD_E2E_FILE, f"{RECORD_E2E_FILE} tests/e2e/test_scripted_model.py"
    )
    with pytest.raises(AssertionError, match="replay alone"):
        test_record_lane_runs_exactly_the_replay(mutated)


def _record_lane_cases(wf: dict[str, Any]) -> list[str]:
    """The case names the record lane's matrix cells select, one per cell."""
    return [str(cell["case"]) for cell in _cells(_jobs(wf)[RECORD_E2E_JOB])]


def _record_file_cases() -> set[str]:
    """The test functions the replay module defines, read from source."""
    tree = ast.parse((REPO_ROOT / RECORD_E2E_FILE).read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    }


def test_record_lane_cells_cover_every_case_once(workflow: dict[str, Any]) -> None:
    """The lane runs one case per matrix cell, picked by ``-k``: every case in
    the module is one cell's, no cell's name is a substring of another case
    (``-k`` matches substrings), the cells do not cancel each other, and the
    run step selects the cell's case."""
    cases = _record_lane_cases(workflow)
    defined = _record_file_cases()
    assert sorted(cases) == sorted(defined), (
        f"'{RECORD_E2E_JOB}' cells run {sorted(cases)}; {RECORD_E2E_FILE} defines {sorted(defined)}"
    )
    for case in cases:
        assert [c for c in defined if case in c] == [case], f"-k {case!r} selects more than itself"
    strategy = _jobs(workflow)[RECORD_E2E_JOB]["strategy"]
    assert strategy.get("fail-fast") is False, "a red cell must not cancel the other backend"
    step = _find_named_step(workflow, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)
    assert (step.get("env") or {}).get("CASE") == "${{ matrix.case }}", (
        f"'{RECORD_E2E_RUN_STEP}' does not bind its cell's case"
    )
    assert '-k "$CASE"' in step["run"], f"'{RECORD_E2E_RUN_STEP}' does not select its cell's case"


def test_record_lane_cells_cover_every_case_once__mutation_drops_a_cell() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[RECORD_E2E_JOB]["strategy"]["matrix"]["include"].pop()
    with pytest.raises(AssertionError, match="defines"):
        test_record_lane_cells_cover_every_case_once(mutated)


def test_record_lane_cells_cover_every_case_once__mutation_fails_fast() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[RECORD_E2E_JOB]["strategy"]["fail-fast"] = True
    with pytest.raises(AssertionError, match="must not cancel"):
        test_record_lane_cells_cover_every_case_once(mutated)


def test_record_lane_is_not_in_the_model_free_lane(
    lanes: tuple[Any, ...] = check_set.LANES,
) -> None:
    """One file, one lane: in both it is deployed twice per pull request."""
    assert RECORD_E2E_FILE not in _model_free_selected_paths(lanes), (
        f"'{NO_MODEL_JOB}' still runs {RECORD_E2E_FILE}, which has its own lane"
    )


def test_record_lane_is_not_in_the_model_free_lane__mutation_names_it_there() -> None:
    mutated = _with_model_free_modules(RECORD_E2E_FILE, *_model_free_selected_paths())
    with pytest.raises(AssertionError, match="has its own lane"):
        test_record_lane_is_not_in_the_model_free_lane(mutated)


def test_record_lane_timeout_covers_its_waits(workflow: dict[str, Any]) -> None:
    """The run step's cap holds the two five-minute stopped-source waits and
    both deploys; the job's cap sits above it so a hang fails the run step and
    the diagnostics capture still runs."""
    job = _jobs(workflow)[RECORD_E2E_JOB]
    step = _find_named_step(workflow, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)
    step_cap = int(step.get("timeout-minutes", 0))
    assert step_cap >= RECORD_E2E_MIN_STEP_MINUTES, (
        f"'{RECORD_E2E_RUN_STEP}' caps at {step_cap} min, under the "
        f"{RECORD_E2E_MIN_STEP_MINUTES} min its waits need"
    )
    assert int(job.get("timeout-minutes", 0)) > step_cap, (
        f"'{RECORD_E2E_JOB}' job cap must sit above its run step's {step_cap} min"
    )


def test_record_lane_timeout_covers_its_waits__mutation_shrinks_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)["timeout-minutes"] = 25
    with pytest.raises(AssertionError, match="its waits need"):
        test_record_lane_timeout_covers_its_waits(mutated)


def test_record_lane_timeout_covers_its_waits__mutation_job_cap_under_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, RECORD_E2E_JOB, RECORD_E2E_RUN_STEP)
    _jobs(mutated)[RECORD_E2E_JOB]["timeout-minutes"] = step["timeout-minutes"]
    with pytest.raises(AssertionError, match="must sit above"):
        test_record_lane_timeout_covers_its_waits(mutated)


def test_record_lane_runs_on_every_pull_request_without_a_key(workflow: dict[str, Any]) -> None:
    """Model-free: no label, no actor guard, no gateway key; the revalidation
    dispatch runs it too, as it runs every lane a push skips."""
    job = _jobs(workflow)[RECORD_E2E_JOB]
    expected = f"(github.event_name == 'pull_request') || {REVALIDATION_ARM}"
    assert " ".join(str(job.get("if")).split()) == expected, job.get("if")
    assert not _job_declares_secret(workflow, RECORD_E2E_JOB, SECRET_TOKEN), (
        f"'{RECORD_E2E_JOB}' declares the gateway key; it reaches no model"
    )


def test_record_lane_runs_on_every_pull_request_without_a_key__mutation_adds_a_label() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[RECORD_E2E_JOB]
    job["if"] = f"{job['if']} && {FULL_CI_LABEL_CLAUSE}"
    with pytest.raises(AssertionError):
        test_record_lane_runs_on_every_pull_request_without_a_key(mutated)


# ---------------------------------------------------------------------------
# als-apg endpoint-override drift guard
# ---------------------------------------------------------------------------


def _als_apg_probe_steps(wf: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Every step that probes the als-apg gateway inline, as ``(job, step name,
    run text)``: keyed on what a probe *does*, POST an authenticated request to
    ``/v1/messages``, so a hand-rolled probe is found whatever it is named.
    """
    found: list[tuple[str, str, str]] = []
    for job_name, job in _jobs(wf).items():
        for step in job.get("steps") or []:
            run = step.get("run")
            if isinstance(run, str) and PROBE_TARGET_PATH in run and PROBE_KEY_ENV in run:
                found.append((job_name, step.get("name", "<unnamed>"), run))
    return found


def test_workflow_exports_the_als_apg_base_url_override(workflow: dict[str, Any]) -> None:
    """The workflow-level ``env:`` block is what lets a single repository
    variable retarget every LLM-touching job at once. Without it the probes
    below would each need their own endpoint and the override would silently
    do nothing — green locally, wrong in CI.

    The exported value is pinned exactly, not merely searched for the
    variable: the endpoint is repository data, and a ``|| 'https://…'`` tail
    added beside the variable would point every fork that has not set it at
    somebody else's gateway while still reading ``vars.``. ci.yml is outside
    the roots the shipped-literal guard walks, so this assertion is the only
    thing standing between that tail and a merge."""
    env = workflow.get("env") or {}
    exported = env.get(ALS_APG_BASE_URL_ENV)
    assert exported == "${{ vars." + ALS_APG_BASE_URL_ENV + " }}", (
        f"ci.yml must export {ALS_APG_BASE_URL_ENV} from the repository variable "
        f"at workflow level, with no fallback behind it; found {exported!r}"
    )


def test_workflow_exports_the_als_apg_base_url_override__mutation_drops_export() -> None:
    mutated = copy.deepcopy(_load_workflow())
    (mutated.get("env") or {}).pop(ALS_APG_BASE_URL_ENV, None)
    with pytest.raises(AssertionError, match="must export"):
        test_workflow_exports_the_als_apg_base_url_override(mutated)


def test_workflow_exports_the_als_apg_base_url_override__mutation_adds_a_fallback() -> None:
    """A fallback behind the variable is the regression that matters: it reads
    ``vars.`` and still bakes an endpoint into every fork of the workflow."""
    mutated = copy.deepcopy(_load_workflow())
    (mutated.get("env") or {})[ALS_APG_BASE_URL_ENV] = (
        "${{ vars." + ALS_APG_BASE_URL_ENV + " || 'https://gateway.example.org' }}"
    )
    with pytest.raises(AssertionError, match="no fallback"):
        test_workflow_exports_the_als_apg_base_url_override(mutated)


def _e2e_provider_overrides(wf: dict[str, Any]) -> list[str]:
    """Every job or step that redefines the end-to-end provider, as labels."""
    found: list[str] = []
    for job_name, job in _jobs(wf).items():
        if E2E_PROVIDER_ENV in (job.get("env") or {}):
            found.append(f"job {job_name}")
        for step in job.get("steps") or []:
            if E2E_PROVIDER_ENV in (step.get("env") or {}):
                found.append(f"step {job_name} / {step.get('name', '<unnamed>')}")
    return found


def test_the_workflow_names_the_end_to_end_provider(workflow: dict[str, Any]) -> None:
    """Every lane that collects ``tests/e2e/`` states what it builds with.

    There is no constant behind the variable any more — a run that names no
    provider is refused when it selects a test not marked model_free — so the
    name has to be stated
    somewhere, and workflow level is the one place that covers every lane at
    once. A fork driving its own gateway changes this line and nothing else,
    which is also why the value is a plain name rather than an expression: a
    ``vars.`` lookup a fork has not set would resolve to empty and refuse every
    e2e lane in the fork.

    The second half is the one that rots quietly: a job or step that sets the
    variable itself would build against a different gateway than the one whose
    key the lane holds, and the failure would read as a credential problem."""
    named = (workflow.get("env") or {}).get(E2E_PROVIDER_ENV)
    assert isinstance(named, str) and named.strip(), (
        f"ci.yml must name {E2E_PROVIDER_ENV} in its workflow-level env block; found {named!r}"
    )
    assert "${{" not in named, (
        f"{E2E_PROVIDER_ENV} must be a plain provider name, not an expression; found {named!r}"
    )
    overrides = _e2e_provider_overrides(workflow)
    assert not overrides, (
        f"no job or step may override {E2E_PROVIDER_ENV} — one provider for every e2e "
        f"lane; found: {', '.join(overrides)}"
    )


def test_the_workflow_names_the_end_to_end_provider__mutation_drops_the_name() -> None:
    mutated = copy.deepcopy(_load_workflow())
    (mutated.get("env") or {}).pop(E2E_PROVIDER_ENV, None)
    with pytest.raises(AssertionError, match="must name"):
        test_the_workflow_names_the_end_to_end_provider(mutated)


def test_the_workflow_names_the_end_to_end_provider__mutation_overrides_it_in_a_job() -> None:
    """The dangerous half: the workflow-level name survives, so the block still
    reads right, while one lane quietly builds somewhere else."""
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[E2E_TESTS_JOB]
    job["env"] = {**(job.get("env") or {}), E2E_PROVIDER_ENV: "somewhere-else"}
    with pytest.raises(AssertionError, match="may override"):
        test_the_workflow_names_the_end_to_end_provider(mutated)


def test_every_als_apg_probe_runs_the_shared_script(workflow: dict[str, Any]) -> None:
    """Every gateway probe is the one script, which derives its base from
    ``$ALS_APG_BASE_URL`` (tests/scripts/test_llm_preflight_probe.py). An inline
    probe could curl a literal URL, which is how a hardcoded endpoint survived
    review once already: such a lane fails against a healthy gateway and reads
    as an outage."""
    inline = [f"{job} / {step}" for job, step, _ in _als_apg_probe_steps(workflow)]
    assert inline == [], f"inline als-apg probes; call {PROBE_SCRIPT} instead: {inline}"
    probes = [
        job
        for job, spec in _jobs(workflow).items()
        for step in spec.get("steps") or []
        if str(step.get("run", "")).strip() == PROBE_SCRIPT
    ]
    assert len(probes) >= EXPECTED_MIN_ALS_APG_PROBES, (
        f"expected at least {EXPECTED_MIN_ALS_APG_PROBES} steps running {PROBE_SCRIPT}, "
        f"found {len(probes)} — discovery has drifted and this guard is now vacuous"
    )


def test_every_als_apg_probe_runs_the_shared_script__mutation_inlines_a_probe() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[E2E_TESTS_JOB]["steps"].append(
        {
            "name": "hand-rolled probe",
            "run": f'curl -X POST "https://hardcoded.example{PROBE_TARGET_PATH}" '
            f'-H "Authorization: Bearer ${PROBE_KEY_ENV}"',
        }
    )
    with pytest.raises(AssertionError, match="inline als-apg probes"):
        test_every_als_apg_probe_runs_the_shared_script(mutated)


# ---------------------------------------------------------------------------
# YAML 1.1 `on:` gotcha regression guard
# ---------------------------------------------------------------------------


def test_workflow_on_key_parses_to_bool_true_not_string(workflow: dict[str, Any]) -> None:
    """Documents the YAML 1.1 footgun this module deliberately avoids: the
    bare `on:` trigger key parses to the Python bool True, not the string
    'on'. Indexing workflow['on'] would KeyError; every fixture/helper above
    only ever indexes workflow['jobs']."""
    assert True in workflow
    assert "on" not in workflow


# ---------------------------------------------------------------------------
# (h) multi-user login-flow browser test: collected by a browser-lane step,
# which is the only way it is ever collected
# ---------------------------------------------------------------------------

BROWSER_JOB = "visual-theming"
#: The browser lane's second job, run beside the first: the watchdog suite and
#: the visual-regression suite with its baseline steps.
BROWSER_AGENT_JOB = "visual-theming-agent"
#: The job that pushes what BROWSER_AGENT_JOB rendered: the one job holding a write scope.
BASELINE_PUSH_JOB = "visual-baselines-push"
BROWSER_JOBS = (BROWSER_JOB, BROWSER_AGENT_JOB)
BROWSER_RUN_STEP = "Run behavioral theming suite"
#: The serial step of the browser lane's second job: the suites that start
#: containers, kept out of the parallel run step (see (h3b)).
BROWSER_CONTAINER_STEP = "Run the container-backed browser suites"
AUTH_BROWSER_TEST_FILE = "tests/interfaces/web_terminal/test_auth_login_browser.py"


#: What makes a step of the browser jobs one that runs suites. The lane runs
#: its suites in more than one step and more than one job — the
#: visual-regression step stands apart so its baseline upload and commit steps
#: can follow it — so a suite named by any of them is run by the lane, and
#: matching the invocation rather than listing step names keeps a further step
#: from being named by the lane and invisible to every guard below.
_BROWSER_PYTEST_INVOCATION = "uv run pytest "


def _browser_pytest_steps(wf: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (job, step)
        for job in BROWSER_JOBS
        for step in _jobs(wf)[job]["steps"]
        if _BROWSER_PYTEST_INVOCATION in step.get("run", "")
    ]


#: The pytest options of the browser steps that take their value as the next argument.
_PYTEST_VALUE_OPTIONS = frozenset({"-n", "--dist", "-m", "-k", "-p", "--ignore", "--tb"})


def _pytest_selection(run: str) -> tuple[list[str], list[str], str | None]:
    """The paths, ``--ignore`` paths and ``-m`` expression of *run*'s pytest call."""
    joined = re.sub(r"\\\n[ \t]*", " ", run)
    argv = shlex.split(joined.split(_BROWSER_PYTEST_INVOCATION, 1)[1].splitlines()[0])
    paths: list[str] = []
    ignores: list[str] = []
    expr: str | None = None
    args = iter(argv)
    for arg in args:
        if not arg.startswith("-"):
            paths.append(arg.rstrip("/"))
            continue
        option, eq, value = arg.partition("=")
        if option in _PYTEST_VALUE_OPTIONS and not eq:
            value = next(args)
        if option == "--ignore":
            ignores.append(value.rstrip("/"))
        elif option == "-m":
            expr = value
    return paths, ignores, expr


def _is_under(module: str, path: str) -> bool:
    return module == path or module.startswith(f"{path}/")


@functools.cache
def _module_marks_at(path: Path) -> frozenset[str]:
    return frozenset(_module_marks(_test_tree_sources()[path]))


def _modules_collected_by(run: str) -> set[str]:
    """The test modules *run*'s pytest call collects, read the way pytest reads its
    arguments: under a path argument, under no ``--ignore``, and holding a test the
    ``-m`` expression selects (the module's own marks; no browser suite marks per test)."""
    from _pytest.mark.expression import Expression

    paths, ignores, expr = _pytest_selection(run)
    selects = Expression.compile(expr) if expr else None
    collected = set()
    for path in _test_tree_paths():
        module = path.relative_to(REPO_ROOT).as_posix()
        if not any(_is_under(module, p) for p in paths):
            continue
        if any(_is_under(module, i) for i in ignores):
            continue
        marks = _module_marks_at(path)
        if selects is not None and not selects.evaluate(marks.__contains__):
            continue
        collected.add(module)
    return collected


def _browser_collectors(wf: dict[str, Any]) -> dict[str, list[str]]:
    """Every module a browser-lane step collects, with the ``job / step`` of each
    step that collects it."""
    found: dict[str, list[str]] = {}
    for job, step in _browser_pytest_steps(wf):
        for module in _modules_collected_by(step["run"]):
            found.setdefault(module, []).append(f"{job} / {step.get('name')}")
    return found


def _browser_step_collecting(wf: dict[str, Any], test_file: str) -> dict[str, Any]:
    """The browser-lane step that collects *test_file*."""
    for _, step in _browser_pytest_steps(wf):
        if test_file in _modules_collected_by(step["run"]):
            return step
    raise AssertionError(f"no browser-lane step collects {test_file}")


def _ignore_in_its_step(wf: dict[str, Any], test_file: str) -> None:
    """Add ``--ignore=<test_file>`` to the browser step that collects it."""
    step = _browser_step_collecting(wf, test_file)
    step["run"] = step["run"].replace(
        _BROWSER_PYTEST_INVOCATION, f"{_BROWSER_PYTEST_INVOCATION}--ignore={test_file} ", 1
    )


# ---------------------------------------------------------------------------
# (h0) the browser lane carries no condition: a skipped step reports as a step
# success and a job whose steps all skipped reports as a job success, and this
# lane sits in the merge gate's always-on tier
# ---------------------------------------------------------------------------

#: Any `if:` that reads another step's output. A lane whose steps can be
#: switched off by an earlier step is a lane that can report success having
#: proven nothing.
_STEP_OUTPUT_CONDITION = re.compile(r"steps\.[A-Za-z0-9_-]+\.outputs")

#: The one step a step output may switch off: saving the Playwright cache. It
#: proves nothing and installs nothing, and skipping it on an exact cache hit
#: only spares re-uploading what the cache already holds.
_CACHE_SAVE_ACTION = "actions/cache/save@"


def _browser_steps_gated_on_outputs(wf: dict[str, Any], job: str = BROWSER_JOB) -> list[str | None]:
    return [
        step.get("name")
        for step in _jobs(wf)[job]["steps"]
        if _STEP_OUTPUT_CONDITION.search(str(step.get("if", "")))
        and not str(step.get("uses", "")).startswith(_CACHE_SAVE_ACTION)
    ]


@pytest.mark.parametrize("browser_job", BROWSER_JOBS)
def test_the_browser_lane_runs_unconditionally(workflow: dict[str, Any], browser_job: str) -> None:
    """Three ways this lane could stop running, all of them silent.

    A job-level ``if:`` skips the job; a paths-filter step lets a later step
    decide it has nothing to do; an ``if:`` on a step reading that step's
    output does the same one step at a time. Each reports as success, and
    ``all-checks-passed`` requires this lane to be ``success``, so any of the
    three turns the browser proof off at exactly the moment a reviewer is
    reading a green check."""
    job = _jobs(workflow)[browser_job]
    assert "if" not in job, f"the '{browser_job}' lane carries a job-level condition"
    filters = [
        step.get("name")
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("dorny/paths-filter")
    ]
    assert filters == [], f"the '{browser_job}' lane computes a paths filter: {filters}"
    gated = _browser_steps_gated_on_outputs(workflow, browser_job)
    assert gated == [], (
        f"steps of the '{browser_job}' lane gated on another step's output, which would "
        f"report the lane green having run nothing: {gated}"
    )


def test_the_browser_lane_runs_unconditionally__mutation_adds_a_filter_step() -> None:
    """Reintroducing the filter step must be reported."""
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[BROWSER_JOB]
    job["steps"].insert(
        1,
        {
            "name": "Detect design-system changes",
            "id": "changes",
            "uses": "dorny/paths-filter@v4",
            "with": {"filters": "theming:\n  - 'src/osprey/interfaces/**'\n"},
        },
    )
    filters = [
        step.get("name")
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("dorny/paths-filter")
    ]
    assert filters == ["Detect design-system changes"]


def test_the_browser_lane_runs_unconditionally__mutation_gates_the_run_step() -> None:
    """Gating the run step on a step output must be reported."""
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, BROWSER_JOB, BROWSER_RUN_STEP)["if"] = (
        "steps.changes.outputs.theming == 'true'"
    )
    assert _browser_steps_gated_on_outputs(mutated) == [BROWSER_RUN_STEP]


def test_the_browser_lane_runs_unconditionally__mutation_gates_an_install_on_the_cache_hit() -> (
    None
):
    """The cache-save exemption is by action, not by condition: an install
    skipped on a cache hit must still be reported."""
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, BROWSER_JOB, "Install Playwright webkit")["if"] = (
        "steps.playwright-cache.outputs.cache-hit != 'true'"
    )
    assert _browser_steps_gated_on_outputs(mutated) == ["Install Playwright webkit"]


COMBOBOX_BROWSER_TEST_FILE = "tests/interfaces/bluesky_web/test_channel_combobox_browser.py"
HISTORY_BROWSER_TEST_FILE = "tests/interfaces/history/test_history_page_browser.py"

#: The browser suites (h) and its siblings each pin by name: the login flow, the
#: channel combobox and the history page.
_NAMED_BROWSER_TEST_FILES = [
    AUTH_BROWSER_TEST_FILE,
    COMBOBOX_BROWSER_TEST_FILE,
    HISTORY_BROWSER_TEST_FILE,
]


@pytest.mark.parametrize("test_file", _NAMED_BROWSER_TEST_FILES)
def test_browser_test_runs_in_the_browser_lane(workflow: dict[str, Any], test_file: str) -> None:
    """A browser-lane step has to collect the suite: the unit lane skips it (no
    chromium), so a suite no browser step collects reports green by running
    nothing at all."""
    assert test_file in _browser_collectors(workflow)


@pytest.mark.parametrize("test_file", _NAMED_BROWSER_TEST_FILES)
def test_browser_test_runs_in_the_browser_lane__mutation_ignores_the_file(test_file: str) -> None:
    """An ``--ignore`` for the file must fail the guard: the vacuous-green shape above."""
    mutated = copy.deepcopy(_load_workflow())
    _ignore_in_its_step(mutated, test_file)
    assert test_file not in _browser_collectors(mutated)


# ---------------------------------------------------------------------------
# (h3) every browser suite on disk is collected by exactly one browser-lane
# step: a module that marks itself ``browser`` is skipped by the unit lane for
# want of a chromium binary, so one no step collects runs nowhere, and one two
# steps collect runs twice.
# ---------------------------------------------------------------------------

TESTS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TESTS_ROOT.parent
#: Workspace packages' own suites, which the root ``testpaths`` lists beside
#: ``tests``. Each is one entry of the unit shards' partition, like a top-level
#: ``tests/<dir>``.
PACKAGE_TEST_ROOTS = (
    "packages/osprey-connectors/tests",
    "packages/osprey-facility/tests",
    "packages/osprey-panels/tests",
)


#: The marker a module applies to itself to say it drives a browser. It is
#: what makes the unit lane skip the module — there is no chromium binary
#: there — so it is also what decides which lane has to name it.
BROWSER_MARKER = "browser"


def _identifier_text(source: str) -> str:
    """*source* as Python reads its identifiers (NFKC-normalized), so a name it
    reads is a substring: the text a literal prefilter checks."""
    return source if source.isascii() else unicodedata.normalize("NFKC", source)


def _module_marks(source: str) -> set[str]:
    """The pytest marker names a module applies to every test it defines.

    Read with ``ast`` rather than by importing: a browser suite pulls in
    playwright and starts the interface server it drives, neither of which a
    workflow-wiring check has any business doing. Both ``pytestmark = [...]``
    and the annotated spelling are read, and a bare ``pytestmark =
    pytest.mark.browser`` is one mark rather than none.

    A module that never spells ``pytestmark`` is not parsed: the name is one
    identifier token, read after NFKC normalization, so it applies no mark.
    """
    marks: set[str] = set()
    if "pytestmark" not in _identifier_text(source):
        return marks
    for node in ast.parse(source).body:
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if value is None:
            continue
        if not any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
            continue
        for sub in ast.walk(value):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Attribute)
                and sub.value.attr == "mark"
                and isinstance(sub.value.value, ast.Name)
                and sub.value.value.id == "pytest"
            ):
                marks.add(sub.attr)
    return marks


def _browser_suites_on_disk() -> list[str]:
    """A fresh list of ``_browser_suites_on_disk_once``, safe for the caller to edit."""
    return list(_browser_suites_on_disk_once())


@functools.cache
def _browser_suites_on_disk_once() -> tuple[str, ...]:
    """Every test module that marks itself ``browser``, repo-relative, POSIX-spelled.

    Discovery follows the marker, never the filename: the marker is the
    module's own declaration that it needs a browser, and a suite is free to
    be called anything. A filename convention accounts only for the modules
    that follow it and passes over every other in silence. A module that never
    spells the marker's name cannot apply it, so it is not parsed.
    """
    return tuple(
        sorted(
            path.relative_to(REPO_ROOT).as_posix()
            for path, source in _test_tree_sources().items()
            if "__pycache__" not in path.parts
            and BROWSER_MARKER in _identifier_text(source)
            and BROWSER_MARKER in _module_marks(source)
        )
    )


#: The number of browser-marked modules in the tree. A discovery that reads
#: the marker wrongly still returns a plausible-looking list, and every guard
#: below it would then pass over the difference, so the floor is worth what
#: the distance between it and the count is worth: a suite added raises this
#: and a suite deliberately deleted lowers it, both by hand.
BROWSER_SUITE_FLOOR = 40


def test_browser_suite_discovery_has_a_floor() -> None:
    """A discovery that finds nothing, or finds a fraction, would make the
    guards below vacuous rather than red."""
    found = _browser_suites_on_disk()
    assert AUTH_BROWSER_TEST_FILE in found
    assert COMBOBOX_BROWSER_TEST_FILE in found
    assert len(found) >= BROWSER_SUITE_FLOOR, found


def test_browser_suite_discovery_covers_every_suite_named_like_one() -> None:
    """A module called ``test_*_browser.py`` says the same thing its marker
    says, so the marker has to find all of them. This is the floor that
    maintains itself: the naming convention is a subset of the marker, and a
    walk that silently stops reading one of the two spellings of
    ``pytestmark`` fails here without anyone remembering to raise a count."""
    found = set(_browser_suites_on_disk())
    named_like_one = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in _test_tree_paths()
        if path.match("test_*_browser.py") and "__pycache__" not in path.parts
    )
    missing = [suite for suite in named_like_one if suite not in found]
    assert missing == [], f"browser suites the marker discovery does not find: {missing}"


def test_the_marker_discovery_reads_the_marker_not_the_name() -> None:
    """The helper the guards rest on, exercised directly: a module is a
    browser suite because of what it declares, and a module that declares
    nothing is not one however it is named."""
    assert BROWSER_MARKER in _module_marks(
        "import pytest\n\npytestmark = [pytest.mark.browser, pytest.mark.slow]\n"
    )
    assert BROWSER_MARKER in _module_marks("import pytest\n\npytestmark = pytest.mark.browser\n")
    assert BROWSER_MARKER not in _module_marks("import pytest\n\npytestmark = [pytest.mark.slow]\n")
    assert _module_marks("x = 1\n") == set()
    assert BROWSER_MARKER in _module_marks(
        "import pytest\n\n\uff50ytestmark = pytest.mark.browser\n"
    ), "a name the prefilter skips must be one Python would not read as pytestmark"


def test_every_browser_suite_is_collected_by_exactly_one_browser_step(
    workflow: dict[str, Any],
) -> None:
    collectors = _browser_collectors(workflow)
    # A module no CI job runs is collected by no step, and by exactly none.
    wrong = {
        suite: collectors.get(suite, [])
        for suite in _browser_suites_on_disk()
        if len(collectors.get(suite, [])) != (0 if suite in framework_checks.E2E_OFF_CI else 1)
    }
    assert wrong == {}, (
        f"browser suites not collected by exactly one browser-lane step (the unit lane "
        f"skips them without chromium, so none runs them nowhere): {wrong}"
    )


def test_browser_steps_collect_only_browser_suites(workflow: dict[str, Any]) -> None:
    """The unit lanes run every other module; a browser step that collects one
    runs it twice, and a step that drops its ``-m browser`` collects them all."""
    suites = set(_browser_suites_on_disk())
    strays = sorted(set(_browser_collectors(workflow)) - suites)
    assert strays == [], f"browser-lane steps collect modules not marked browser: {strays}"


def test_every_browser_suite_is_collected_once__mutation_ignores_one_suite() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _ignore_in_its_step(mutated, POSTURE_BROWSER_TEST_FILE)
    with pytest.raises(AssertionError, match=re.escape(POSTURE_BROWSER_TEST_FILE)):
        test_every_browser_suite_is_collected_by_exactly_one_browser_step(mutated)


def test_every_browser_suite_is_collected_once__mutation_collects_an_agent_suite_twice() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, BROWSER_JOB, BROWSER_RUN_STEP)
    before = step["run"]
    step["run"] = before.replace(f"--ignore={AUTH_BROWSER_TEST_FILE}", "")
    assert step["run"] != before, "no ignore for the login suite — mutation is stale"
    with pytest.raises(AssertionError, match=re.escape(AUTH_BROWSER_TEST_FILE)):
        test_every_browser_suite_is_collected_by_exactly_one_browser_step(mutated)


def test_browser_steps_collect_only_browser_suites__mutation_drops_the_marker() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, BROWSER_JOB, BROWSER_RUN_STEP)
    before = step["run"]
    step["run"] = before.replace(" -m browser ", " ")
    assert step["run"] != before, "no `-m browser` in the run step — mutation is stale"
    with pytest.raises(AssertionError, match="not marked browser"):
        test_browser_steps_collect_only_browser_suites(mutated)


def test_pytest_selection_reads_paths_ignores_and_the_marker() -> None:
    run = (
        "uv run pytest -n 4 --dist loadfile -m 'browser and not slow' tests/a \\\n"
        "  --ignore=tests/a/x.py --ignore tests/a/y.py tests/b.py -v --tb=short\n"
    )
    assert _pytest_selection(run) == (
        ["tests/a", "tests/b.py"],
        ["tests/a/x.py", "tests/a/y.py"],
        "browser and not slow",
    )


# ---------------------------------------------------------------------------
# (h3b) no suite that starts a container runs in the parallel run step: a
# container's veth interface coming or going is a network change to every
# Chromium on the host, which fails its in-flight requests with
# ERR_NETWORK_CHANGED, so a page another worker is loading never boots
# ---------------------------------------------------------------------------

#: What a suite that starts containers imports: the repo's docker helpers or
#: testcontainers itself.
_CONTAINER_IMPORT = re.compile(
    r"^\s*(?:from|import)\s+(?:tests\._container_support|testcontainers)\b", re.MULTILINE
)


def _parallel_step_container_suites(wf: dict[str, Any]) -> list[str]:
    run = _find_named_step(wf, BROWSER_JOB, BROWSER_RUN_STEP)["run"]
    return sorted(
        module
        for module in _modules_collected_by(run)
        if _CONTAINER_IMPORT.search((REPO_ROOT / module).read_text())
    )


def test_no_container_backed_suite_runs_in_the_parallel_step(workflow: dict[str, Any]) -> None:
    assert _parallel_step_container_suites(workflow) == []
    container_step = _find_named_step(workflow, BROWSER_AGENT_JOB, BROWSER_CONTAINER_STEP)
    assert AUTH_BROWSER_TEST_FILE in container_step["run"]
    assert " -n " not in container_step["run"]


def test_no_container_backed_suite_runs_in_the_parallel_step__mutation_moves_one_back() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, BROWSER_JOB, BROWSER_RUN_STEP)
    step["run"] = step["run"].replace(f"--ignore={AUTH_BROWSER_TEST_FILE}", "")
    assert _parallel_step_container_suites(mutated) == [AUTH_BROWSER_TEST_FILE]


# ---------------------------------------------------------------------------
# (h4) every browser engine a fixture launches is installed by the lane: a
# fixture whose engine binary is absent skips every test that asks for it, and
# a lane whose tests all skipped reports green having proved nothing.
# ---------------------------------------------------------------------------

_INTERFACES_CONFTEST = TESTS_ROOT / "interfaces" / "conftest.py"


def _browser_engines() -> tuple[str, ...]:
    """``BROWSER_ENGINES`` from the interfaces conftest, read with ``ast``.

    Not imported, for the reason :func:`_module_marks` gives: the conftest pulls
    in playwright and the interface servers, which a workflow-wiring check has
    no business loading.
    """
    for node in ast.parse(_INTERFACES_CONFTEST.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == "BROWSER_ENGINES" for t in targets):
            continue
        assert isinstance(value, ast.Tuple), "BROWSER_ENGINES is not a tuple literal"
        return tuple(
            elt.value
            for elt in value.elts
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
        )
    raise AssertionError(f"no BROWSER_ENGINES in {_INTERFACES_CONFTEST}")


def _engines_the_lane_installs(wf: dict[str, Any]) -> set[str]:
    """Every engine named after ``playwright install`` in the browser job's steps.

    Flags (``--with-deps``) are dropped, so an option is never read as an engine.
    """
    engines: set[str] = set()
    for step in _jobs(wf)[BROWSER_JOB].get("steps", []):
        run = step.get("run")
        if not isinstance(run, str):
            continue
        for match in re.finditer(r"playwright install([^\n;&|]*)", run):
            engines.update(tok for tok in match.group(1).split() if not tok.startswith("-"))
    return engines


def test_browser_engine_discovery_finds_both_engines() -> None:
    """The floor: a mis-parse that found nothing would make the next guard vacuous."""
    assert _browser_engines() == ("chromium", "webkit")


def test_every_engine_a_fixture_launches_is_installed_by_the_browser_lane(
    workflow: dict[str, Any],
) -> None:
    missing = set(_browser_engines()) - _engines_the_lane_installs(workflow)
    assert missing == set(), (
        f"browser engines the '{BROWSER_JOB}' lane never installs: {sorted(missing)}. "
        "An engine the lane does not install skips every test that asks for it, "
        "and the lane still reports green."
    )


def test_every_engine_is_installed__mutation_drops_the_webkit_install() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[BROWSER_JOB]
    job["steps"] = [s for s in job["steps"] if s.get("name") != "Install Playwright webkit"]
    assert set(_browser_engines()) - _engines_the_lane_installs(mutated) == {"webkit"}


# ---------------------------------------------------------------------------
# (h4) the browser lane's installs are cached and capped: their `--with-deps`
# debs come from an Ubuntu mirror that some days crawls, and an uncapped,
# uncached install then eats the whole job timeout before a test runs
# ---------------------------------------------------------------------------

_PLAYWRIGHT_INSTALL_STEPS = ("Install Playwright chromium", "Install Playwright webkit")
_PLAYWRIGHT_INSTALL_CAP_MINUTES = 10
_APT_ARCHIVES_SETTING = re.compile(r'Dir::Cache::Archives\s+"\$HOME/([^"]+)"')
#: Writes the apt.conf snippet that names the debs directory.
_PLAYWRIGHT_APT_SCRIPT = "scripts/ci/configure_playwright_apt.sh"


def _run_with_apt_script(step: dict[str, Any]) -> str:
    """A step's ``run`` text, with the apt script's own text where it calls it."""
    run = str(step.get("run", ""))
    if _PLAYWRIGHT_APT_SCRIPT in run:
        run += (CI_YML.parents[2] / _PLAYWRIGHT_APT_SCRIPT).read_text(encoding="utf-8")
    return run


def _browser_cache_problems(wf: dict[str, Any]) -> list[str]:
    """Every way the Playwright cache fails to cover the installs.

    The restore has to come before both installs and the save after them but
    before any suite, so a failing suite still leaves the next run a warm
    cache; both have to name the same key and paths; and the paths have to
    hold the browsers and the directory apt is told to keep its debs in.
    Between the installs and the save, that directory has to be handed back
    to the runner user: apt leaves it root-owned, and a save that cannot read
    it only warns, so the cache would silently never be written.
    """
    steps = _jobs(wf)[BROWSER_JOB]["steps"]

    def where(pred: Callable[[dict[str, Any]], bool]) -> list[int]:
        return [i for i, s in enumerate(steps) if pred(s)]

    restores = where(lambda s: str(s.get("uses", "")).startswith("actions/cache/restore@"))
    saves = where(lambda s: str(s.get("uses", "")).startswith(_CACHE_SAVE_ACTION))
    installs = where(lambda s: s.get("name") in _PLAYWRIGHT_INSTALL_STEPS)
    suites = where(lambda s: _BROWSER_PYTEST_INVOCATION in s.get("run", ""))
    archives = [
        m.group(1) for s in steps for m in _APT_ARCHIVES_SETTING.finditer(_run_with_apt_script(s))
    ]
    if len(restores) != 1 or len(saves) != 1 or len(archives) != 1:
        return [f"restores={restores} saves={saves} apt archive dirs={archives}"]
    restore, save = steps[restores[0]], steps[saves[0]]
    problems = []
    if not restores[0] < min(installs) or not max(installs) < saves[0] < min(suites):
        problems.append("order")
    if restore["with"]["key"] != save["with"]["key"]:
        problems.append("key")
    paths = set(restore["with"]["path"].split())
    if paths != set(save["with"]["path"].split()):
        problems.append("paths")
    if not {"~/.cache/ms-playwright", f"~/{archives[0]}"} <= paths:
        problems.append("coverage")
    handbacks = where(
        lambda s: "chown" in s.get("run", "") and f"~/{archives[0]}" in s.get("run", "")
    )
    if not any(max(installs) < i < saves[0] for i in handbacks):
        problems.append("ownership")
    return problems


def test_the_playwright_cache_brackets_the_installs(workflow: dict[str, Any]) -> None:
    assert _browser_cache_problems(workflow) == []


def _playwright_cache_writers(wf: dict[str, Any]) -> list[str]:
    return [
        name
        for name, job in _jobs(wf).items()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith(_CACHE_SAVE_ACTION)
        and "ms-playwright" in str(step.get("with", {}).get("path", ""))
    ]


def test_one_job_writes_the_playwright_cache(workflow: dict[str, Any]) -> None:
    """The other browser lanes only restore it: two writers would store a
    second copy under the same key prefix, and a writer that installs one engine
    would save a cache missing the other."""
    assert _playwright_cache_writers(workflow) == [BROWSER_JOB]


def test_one_job_writes_the_playwright_cache__mutation_adds_a_second_save() -> None:
    mutated = copy.deepcopy(_load_workflow())
    save = next(
        s
        for s in _jobs(mutated)[BROWSER_JOB]["steps"]
        if str(s.get("uses", "")).startswith(_CACHE_SAVE_ACTION)
    )
    _jobs(mutated)[BROWSER_AGENT_JOB]["steps"].append(copy.deepcopy(save))
    assert _playwright_cache_writers(mutated) == [BROWSER_JOB, BROWSER_AGENT_JOB]


def test_the_playwright_cache_brackets_the_installs__mutation_saves_after_the_suites() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[BROWSER_JOB]["steps"]
    save = next(s for s in steps if str(s.get("uses", "")).startswith(_CACHE_SAVE_ACTION))
    steps.remove(save)
    steps.append(save)
    assert _browser_cache_problems(mutated) == ["order"]


def test_the_playwright_cache_brackets_the_installs__mutation_drops_the_apt_archive() -> None:
    mutated = copy.deepcopy(_load_workflow())
    for step in _jobs(mutated)[BROWSER_JOB]["steps"]:
        if str(step.get("uses", "")).startswith("actions/cache/"):
            step["with"]["path"] = "~/.cache/ms-playwright\n"
    assert _browser_cache_problems(mutated) == ["coverage"]


def test_the_playwright_cache_brackets_the_installs__mutation_drops_the_handback() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[BROWSER_JOB]
    job["steps"] = [s for s in job["steps"] if "chown" not in s.get("run", "")]
    assert _browser_cache_problems(mutated) == ["ownership"]


def test_the_playwright_installs_carry_their_own_cap(workflow: dict[str, Any]) -> None:
    """A stalled mirror has to fail the install in minutes, not after the job's
    whole timeout, so the log points at the install rather than the job."""
    job = _jobs(workflow)[BROWSER_JOB]
    caps = {
        name: _find_named_step(workflow, BROWSER_JOB, name).get("timeout-minutes")
        for name in _PLAYWRIGHT_INSTALL_STEPS
    }
    assert all(
        isinstance(cap, int) and cap <= _PLAYWRIGHT_INSTALL_CAP_MINUTES for cap in caps.values()
    ), caps
    assert sum(c for c in caps.values() if isinstance(c, int)) < job["timeout-minutes"], (
        caps,
        job["timeout-minutes"],
    )


def test_the_playwright_installs_carry_their_own_cap__mutation_drops_one() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, BROWSER_JOB, "Install Playwright webkit")["timeout-minutes"]
    with pytest.raises(AssertionError):
        test_the_playwright_installs_carry_their_own_cap(mutated)


def test_every_browser_engine_has_its_fixture() -> None:
    functions = {
        node.name
        for node in ast.parse(_INTERFACES_CONFTEST.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef)
    }
    missing = [e for e in _browser_engines() if f"{e}_browser" not in functions]
    assert missing == [], f"engines in BROWSER_ENGINES with no <engine>_browser fixture: {missing}"


# ---------------------------------------------------------------------------
# (i) bluesky-queue-e2e: the queue stack's own lane, secret-free
# ---------------------------------------------------------------------------


def test_bluesky_queue_job_exists(workflow: dict[str, Any]) -> None:
    """``test_bluesky_queue_e2e.py`` is ``--ignore``'d by the shared e2e-tests
    lane (it deploys the whole queue stack twice), so this dedicated job is the
    only place it runs at all — without it the file is collected nowhere. The
    job existing is not enough: one of its steps has to actually name the
    module, or the lane reports green having run nothing."""
    assert QUEUE_JOB in _lane_cells(workflow)
    assert QUEUE_TEST_FILE in json.dumps(_lane_job(workflow, QUEUE_JOB))


def test_bluesky_queue_job_exists__mutation_drops_job() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, QUEUE_JOB)
    with pytest.raises(AssertionError):
        test_bluesky_queue_job_exists(mutated)


def test_bluesky_queue_job_exists__mutation_drops_the_run_step() -> None:
    """The vacuous-green half: the job survives, but nothing in it names the
    e2e module any more."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _lane_job(mutated, QUEUE_JOB)["steps"]
    kept = [step["name"] for step in steps if QUEUE_TEST_FILE not in json.dumps(step)]
    assert len(kept) == len(steps) - 1, "expected exactly one step to name the e2e module"
    host = _jobs(mutated)[STACK_JOB]
    host["steps"] = [step for step in host["steps"] if step.get("name") in kept]
    with pytest.raises(AssertionError):
        test_bluesky_queue_job_exists(mutated)


# ---------------------------------------------------------------------------
# (k) scan-agentic-e2e: the agent-driven plan lane, a dispatch-stack cell, secret-gated
# ---------------------------------------------------------------------------


def test_scan_agentic_job_exists(workflow: dict[str, Any]) -> None:
    """``test_plan_stack_agentic.py`` is ``--ignore``'d by the shared e2e-tests
    lane (its two live tests deploy the VA/bridge/queue stack on fixed host
    ports), so this dispatch-stack cell is the only place any of it runs — the
    offline floor and judge checks included, since they live in the same
    module. The cell existing is not enough: one of its steps has to name the
    module, or the lane reports green having run nothing.

    Unlike the queue lane above, nothing bespoke holds that ``--ignore`` in
    place: the module's live tests carry the ``dockerbuild`` marker, so the
    blanket guard in section (e)
    (``test_every_dockerbuild_marked_file_is_ignored_in_e2e_lane``) is what
    pins it. This check is the other half of that pair — (e) proves the module
    left the shared lane, and only this one proves it arrived somewhere."""
    assert SCAN_AGENTIC_JOB in _lane_cells(workflow)
    assert SCAN_AGENTIC_TEST_FILE in json.dumps(_lane_job(workflow, SCAN_AGENTIC_JOB))


def test_scan_agentic_job_exists__mutation_drops_job() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, SCAN_AGENTIC_JOB)
    with pytest.raises(AssertionError):
        test_scan_agentic_job_exists(mutated)


def test_scan_agentic_job_exists__mutation_drops_the_run_step() -> None:
    """The vacuous-green half: the job survives, but nothing in it names the
    e2e module any more."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _lane_job(mutated, SCAN_AGENTIC_JOB)["steps"]
    kept = [step["name"] for step in steps if SCAN_AGENTIC_TEST_FILE not in json.dumps(step)]
    assert len(kept) == len(steps) - 1, "expected exactly one step to name the e2e module"
    host = _jobs(mutated)[DISPATCH_STACK_JOB]
    host["steps"] = [step for step in host["steps"] if step.get("name") in kept]
    with pytest.raises(AssertionError):
        test_scan_agentic_job_exists(mutated)


def test_scan_agentic_job_declares_llm_secret(workflow: dict[str, Any]) -> None:
    """Both live tests drive a real agent and then a real judge, and both are
    ``requires_als_apg``-marked — without the secret they skip, so a job
    missing it would green-wash the lane down to its offline checks."""
    assert _job_declares_secret(workflow, SCAN_AGENTIC_JOB, SECRET_TOKEN)


def test_scan_agentic_job_declares_llm_secret__mutation_strips_secret() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"][DISPATCH_STACK_JOB] = json.loads(
        json.dumps(mutated["jobs"][DISPATCH_STACK_JOB]).replace("secrets.ALS_APG_API_KEY", "")
    )
    with pytest.raises(AssertionError):
        assert _job_declares_secret(mutated, SCAN_AGENTIC_JOB, SECRET_TOKEN)


# ---------------------------------------------------------------------------
# (l) every CLI-dependent lane installs the pinned Claude Code CLI
# ---------------------------------------------------------------------------

#: Lanes that run Claude Code on the runner itself: agent tests gated on
#: ``is_claude_code_available()``, which shells ``claude --version`` off PATH,
#: and the unit lane's real-binary checks. OSPREY points every agent run at an
#: installed ``claude`` that reports the pinned version and refuses to start
#: otherwise, so each lane installs that version before running pytest — on a
#: bare runner the gated tests would skip and the lane green having executed
#: nothing, and the ungated ones would fail. The chat-bridge lanes belong here
#: too: each starts a real dispatch worker on the runner, and the worker refuses
#: to start without that install.
CLI_DEPENDENT_JOBS = (
    "test",
    "plugin-smoke",
    "agentic-per-preset",
    "e2e-tests",
    BENCHMARKS_JOB,
    NO_MODEL_JOB,
    RECORD_E2E_JOB,
    # dispatch-stack-e2e cells; the cells that drive no host CLI skip the step (`matrix.cli`).
    "host-record-e2e",
    SCAN_AGENTIC_JOB,
    TARGET_SWITCH_AGENTIC_JOB,
    NEXTCLOUD_JOB,
    GCHAT_JOB,
    TEAMS_JOB,
)

PINNED_CLI_STEP = "Install the pinned Claude Code CLI"
PINNED_CLI_ACTION = "./.github/actions/install-pinned-claude-code"
PINNED_CLI_ACTION_FILE = (
    Path(__file__).resolve().parents[2]
    / ".github"
    / "actions"
    / "install-pinned-claude-code"
    / "action.yml"
)


def _pinned_cli_action() -> dict[str, Any]:
    return yaml.safe_load(PINNED_CLI_ACTION_FILE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("job_name", CLI_DEPENDENT_JOBS)
def test_cli_dependent_lane_installs_the_pinned_claude(
    job_name: str, workflow: dict[str, Any] | None = None
) -> None:
    """A lane running Claude Code must install the pinned version first.

    Without it the lane is vacuously green or needlessly red: pytest skips
    every test gated on a ``claude`` on PATH, and fails every one that is not.
    Pinned by content, not just by step name: the step must use the one action
    that installs and verifies the pin, after the project venv is synced (the
    action reads the pin out of it) and ahead of the lane's tests.
    """
    wf = workflow if workflow is not None else _load_workflow()
    steps = _lane_job(wf, job_name)["steps"]
    found = [s for s in steps if s.get("name") == PINNED_CLI_STEP]
    assert len(found) == 1, f"{job_name}: runs {len(found)} '{PINNED_CLI_STEP}' steps, expected 1"
    step = found[0]
    assert step.get("uses") == PINNED_CLI_ACTION, (
        f"{job_name}: the step must use {PINNED_CLI_ACTION}, got {step.get('uses')!r}"
    )
    at = steps.index(step)
    assert any("uv sync" in (s.get("run") or "") for s in steps[:at]), (
        f"{job_name}: the venv must be synced before the pinned CLI is installed"
    )
    uses_claude = "claude plugin" if job_name == "plugin-smoke" else "pytest"
    assert any(uses_claude in (s.get("run") or "") for s in steps[at:]), (
        f"{job_name}: nothing after the install step runs {uses_claude}"
    )


@pytest.mark.parametrize("job_name", CLI_DEPENDENT_JOBS)
def test_cli_dependent_lane_installs_the_pinned_claude__mutation_drops_step(job_name: str) -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[_host(mutated, job_name)]["steps"]
    kept = [s for s in steps if s.get("name") != PINNED_CLI_STEP]
    assert len(kept) == len(steps) - 1, "expected exactly one step dropped"
    _jobs(mutated)[_host(mutated, job_name)]["steps"] = kept
    with pytest.raises(AssertionError):
        test_cli_dependent_lane_installs_the_pinned_claude(job_name, mutated)


def test_cli_dependent_lane_installs_the_pinned_claude__mutation_a_cell_opts_out() -> None:
    """A dispatch-stack cell whose `cli` flag goes skips the install step."""
    mutated = copy.deepcopy(_load_workflow())
    del _cell_entry(mutated, "host-record-e2e")["cli"]
    with pytest.raises(AssertionError, match="runs 0"):
        test_cli_dependent_lane_installs_the_pinned_claude("host-record-e2e", mutated)


@pytest.mark.parametrize("job_name", CLI_DEPENDENT_JOBS)
def test_cli_dependent_lane_installs_the_pinned_claude__mutation_other_action(
    job_name: str,
) -> None:
    """The quiet half: the step keeps its name but no longer installs the pin."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, job_name, PINNED_CLI_STEP)
    step["uses"] = "actions/setup-node@v7"
    with pytest.raises(AssertionError):
        test_cli_dependent_lane_installs_the_pinned_claude(job_name, mutated)


def test_the_pinned_cli_action_installs_and_verifies_the_one_pinned_version() -> None:
    """The action installs the pin the gate resolver reads and puts on PATH the
    directory that resolver finds, so CI and a local gate verify it one way."""
    action = _pinned_cli_action()
    assert action["runs"]["using"] == "composite"
    steps = action["runs"]["steps"]
    assert any(str(s.get("uses", "")).startswith("actions/setup-node@") for s in steps)
    (install,) = [s for s in steps if "npm install" in (s.get("run") or "")]
    run = install["run"]
    assert "set -euo pipefail" in run
    assert not re.search(r"claude-code@[0-9]", run), "the action spells a version of its own"
    assert 'npm install -g "@anthropic-ai/claude-code@$pin"' in run
    assert "scripts/pinned_claude.py --pin" in run
    # The resolver is the verification: it fails the step when nothing reports the pin.
    assert re.search(r"scripts/pinned_claude\.py\)", run), "the action never resolves the CLI"
    # npm leaves the executable out, exiting 0, when its download stalls: an
    # install the resolver refuses is removed and made again, each download bounded.
    assert re.search(r"if dir=\"\$\(uv run --locked python scripts/pinned_claude\.py\)\"", run)
    assert 'npm uninstall -g "@anthropic-ai/claude-code"' in run
    assert "NPM_CONFIG_FETCH_TIMEOUT=" in run
    assert '>> "$GITHUB_PATH"' in run


def test_no_lane_reaches_for_the_agent_sdks_bundled_cli() -> None:
    """One Claude Code per lane: nothing puts the SDK's own copy on PATH."""
    text = CI_YML.read_text(encoding="utf-8")
    assert "_bundled" not in text
    assert "_bundled" not in PINNED_CLI_ACTION_FILE.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# (g) the archiver-world lane: its own job, secret-free, and gated on both halves
# ---------------------------------------------------------------------------


def test_archiver_world_job_installs_osprey(workflow: dict[str, Any]) -> None:
    """The staged bring-up preflights pymongo before any image build, so a lane
    that never installed osprey would abort in seconds with an install hint
    instead of running — a green-looking job that tested nothing. pymongo is a
    core dependency, so a plain sync is enough; there is no extra to select."""
    installed = json.dumps(_lane_job(workflow, ARCHIVER_JOB))
    assert "uv sync" in installed, f"the '{ARCHIVER_JOB}' lane must install osprey"


def test_archiver_world_job_installs_osprey__mutation_drops_sync() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"][STACK_JOB] = json.loads(
        json.dumps(mutated["jobs"][STACK_JOB]).replace("uv sync", "true")
    )
    with pytest.raises(AssertionError):
        test_archiver_world_job_installs_osprey(mutated)


def test_archiver_world_job_runs_pytest_unbuffered(workflow: dict[str, Any]) -> None:
    """``-s`` is what puts this lane's measured budgets in the log on a GREEN run.

    Pytest captures stdout and replays it only for failures, so without this the
    seed duration, store size and write->read latency appear exactly when nobody
    can act on them any more. The budgets are the lane's product — a run that
    hides them still passes, and the trend that precedes a breach is invisible.
    """
    steps = json.dumps(_lane_job(workflow, ARCHIVER_JOB)["steps"])
    assert ARCHIVER_TEST_FILE in steps
    assert " -s " in steps or steps.rstrip().endswith(" -s"), (
        f"the '{ARCHIVER_JOB}' lane must run pytest with -s so the MEASURED "
        "budget lines reach the log on a passing run"
    )


def test_archiver_world_job_runs_pytest_unbuffered__mutation_drops_the_flag() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _cell_entry(mutated, ARCHIVER_JOB)["pytest_args"]
    with pytest.raises(AssertionError):
        test_archiver_world_job_runs_pytest_unbuffered(mutated)


# ---------------------------------------------------------------------------
# CI diagnostics: the evidence a killed lane leaves behind
# ---------------------------------------------------------------------------
#
# A lane that FAILS explains itself in the job log. A lane that is KILLED — job
# timeout, runner OOM, a wedged xdist worker held to the cap — explains nothing,
# because the signal lands while pytest's output is still buffered. Everything
# pinned below exists to make that second case readable, and every piece of it
# is silently droppable: removing a step, raising a timeout, or restoring an ini
# option costs no test failure of its own. Hence these pins.

CAPTURE_ACTION = "./.github/actions/capture-ci-diagnostics"
CAPTURE_ACTION_YML = REPO_ROOT / ".github" / "actions" / "capture-ci-diagnostics" / "action.yml"
DIAG_DIR_ENV = "OSPREY_CI_DIAG_DIR"
#: A step that runs pytest. Plain ``\bpytest\b`` would also match a shell
#: comment or a message that only names it.
_PYTEST_RUN = re.compile(r"\b(?:uv run(?: --no-sync)?|python3? -m) pytest\b")
CAPTURE_STEP = "Capture failure diagnostics"
WRITEBACK_JOB = "deploy-writeback-e2e"
PODMAN_LIFECYCLE_JOB = "multi-user-deploy-lifecycle-e2e[podman]"
DOCKER_LIFECYCLE_JOB = "multi-user-deploy-lifecycle-e2e[docker]"
#: Jobs that name a container engine without running one — the gate lists the
#: Docker lanes in its human-readable status strings.
NON_CONTAINER_JOBS = {GATE_JOB}
#: Container jobs whose failure record is their own upload rather than the
#: capture action, by the step that uploads it. The unit job's containers are
#: testcontainers fixtures the tests remove themselves; ``_harness/ci_diagnostics.py``
#: snapshots them at a failure into ``ci-diag/``, and the step named here uploads
#: that directory whatever the outcome. (Its pre-pull step is where ci.yml first
#: names the engine for it; the containers were there before.)
OWN_DIAGNOSTICS_UPLOAD = {UNIT_TEST_JOB: "Upload lane diagnostics"}


def _container_jobs(wf: dict[str, Any]) -> set[str]:
    """Jobs that touch a container engine, derived rather than listed.

    Derived on purpose: a hand-maintained list is exactly what a newly added
    Docker lane forgets to join. YAML comments cannot pollute the match because
    ``yaml.safe_load`` has already dropped them — but a ``#`` line *inside* a
    ``run:`` block is part of the shell script, so it is data and it does match.
    Prose about the engine belongs above the ``run:`` key for that reason. A call
    of the shared stack cleanup script is a docker call.
    """
    pattern = re.compile(r"\b(docker|podman)\b|scripts/ci/cleanup_stacks\.sh")
    return {
        name
        for name, job in _lane_jobs(wf).items()
        if name not in NON_CONTAINER_JOBS and pattern.search(json.dumps(job))
    }


def _capture_step_index(job: dict[str, Any]) -> int | None:
    for index, step in enumerate(job.get("steps") or []):
        if step.get("uses") == CAPTURE_ACTION:
            return index
    return None


def test_every_container_job_captures_diagnostics(workflow: dict[str, Any]) -> None:
    """No Docker lane may fail without leaving its container logs behind.

    Before this action existed, the only ``if: always()`` steps on these lanes
    were teardown blocks — so a red lane deleted the containers holding the
    explanation and uploaded nothing at all.
    """
    missing = sorted(
        name
        for name in _container_jobs(workflow)
        if name not in OWN_DIAGNOSTICS_UPLOAD
        and _capture_step_index(_lane_jobs(workflow)[name]) is None
    )
    assert missing == [], (
        f"these jobs run containers but have no '{CAPTURE_STEP}' step: {missing}. "
        f"Add `uses: {CAPTURE_ACTION}` with `if: failure()`, positioned before any "
        f"teardown step — or add the job to NON_CONTAINER_JOBS if it only names an "
        f"engine in a status string."
    )
    for name, step_name in OWN_DIAGNOSTICS_UPLOAD.items():
        upload = _find_named_step(workflow, name, step_name)
        assert upload.get("if") == "always()", f"{name}'s {step_name!r} must run whatever failed"
        assert upload["with"]["path"].rstrip("/") == _capture_upload_dir(), (
            f"{name}'s {step_name!r} must upload what the failure-time snapshot writes"
        )


def test_every_container_job_captures_diagnostics__mutation_drops_the_own_upload() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[UNIT_TEST_JOB]["steps"]
    steps.remove(_find_named_step(mutated, UNIT_TEST_JOB, OWN_DIAGNOSTICS_UPLOAD[UNIT_TEST_JOB]))
    with pytest.raises(AssertionError):
        test_every_container_job_captures_diagnostics(mutated)


def test_every_container_job_captures_diagnostics__mutation_drops_a_lane() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[_host(mutated, WRITEBACK_JOB)]
    del job["steps"][_capture_step_index(job)]
    with pytest.raises(AssertionError):
        test_every_container_job_captures_diagnostics(mutated)


def test_capture_runs_before_teardown(workflow: dict[str, Any]) -> None:
    """Ordering is the whole point: the teardown blocks ``docker rm -f`` the very
    containers whose logs are the diagnosis. Capture after cleanup captures
    nothing."""
    late = []
    for name in sorted(_container_jobs(workflow)):
        steps = _lane_jobs(workflow)[name]["steps"]
        capture = _capture_step_index(_lane_jobs(workflow)[name])
        teardown = [i for i, step in enumerate(steps) if step.get("if") == "always()"]
        if capture is not None and teardown and capture > min(teardown):
            late.append(name)
    assert late == [], (
        f"'{CAPTURE_STEP}' runs after an `if: always()` teardown step in {late} — "
        f"by then the containers it reads have been removed."
    )


def test_capture_runs_before_teardown__mutation_moves_it_after_cleanup() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[_host(mutated, WRITEBACK_JOB)]
    job["steps"].append(job["steps"].pop(_capture_step_index(job)))
    with pytest.raises(AssertionError):
        test_capture_runs_before_teardown(mutated)


WRITEBACK_E2E_MODULE = REPO_ROOT / "tests" / "e2e" / "test_deploy_writeback_e2e.py"
#: A ``stack-e2e`` cell, so its cleanup is the stack lanes' shared step.
WRITEBACK_CLEANUP_STEP = "Clean up any stranded stack resources"
WRITEBACK_PROJECT_PREFIX = "osprey-e2e-wb-"


def _writeback_project_cases() -> set[str]:
    """The suffix of every ``PROJECT_*`` compose project the write-back e2e creates.

    Read with ``ast``, never by import: the module needs Docker fixtures.
    """
    tree = ast.parse(WRITEBACK_E2E_MODULE.read_text(encoding="utf-8"))
    return {
        node.value.value.removeprefix(WRITEBACK_PROJECT_PREFIX)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id.startswith("PROJECT_") for t in node.targets)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and node.value.value.startswith(WRITEBACK_PROJECT_PREFIX)
    }


def test_writeback_cleanup_sweeps_every_project_the_test_creates(
    workflow: dict[str, Any],
) -> None:
    """The cleanup tears down exactly the projects the e2e module names, so
    renaming a project cannot leave its containers and volumes behind."""
    run = _cleanup_step_run(workflow, WRITEBACK_JOB, WRITEBACK_CLEANUP_STEP)
    cases = _writeback_project_cases()
    assert cases, f"no PROJECT_* constants found in {WRITEBACK_E2E_MODULE}"
    assert _compose_downs(_cleanup_trace(run)) == {
        f"{WRITEBACK_PROJECT_PREFIX}{case}" for case in cases
    }


def test_writeback_cleanup_sweeps_every_project_the_test_creates__mutation_stale_case() -> None:
    mutated = _load_workflow()
    cell = _cell_entry(mutated, WRITEBACK_JOB)
    before = cell["cleanup"]
    cell["cleanup"] = before.replace(f"{WRITEBACK_PROJECT_PREFIX}render", "osprey-e2e-wb-orphan")
    assert cell["cleanup"] != before, "no render project in the cell's cleanup — mutation is stale"
    with pytest.raises(AssertionError):
        test_writeback_cleanup_sweeps_every_project_the_test_creates(mutated)


def test_capture_steps_run_on_failure(workflow: dict[str, Any]) -> None:
    """``if: failure()`` and not the default: a step with no condition is skipped
    the moment anything upstream fails, which is the only time it matters."""
    wrong = {}
    for name in sorted(_container_jobs(workflow)):
        index = _capture_step_index(_lane_jobs(workflow)[name])
        if index is None:
            continue
        condition = _lane_jobs(workflow)[name]["steps"][index].get("if")
        if condition != "failure()":
            wrong[name] = condition
    assert wrong == {}, f"capture steps must carry `if: failure()`; got {wrong}"


def test_capture_steps_run_on_failure__mutation_drops_the_condition() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[STACK_JOB]
    del job["steps"][_capture_step_index(job)]["if"]
    with pytest.raises(AssertionError):
        test_capture_steps_run_on_failure(mutated)


def _capture_artifact_name(wf: dict[str, Any], lane: str, job: dict[str, Any]) -> str | None:
    """The artifact suffix *lane*'s capture step uploads under: its ``name``, or the job id."""
    index = _capture_step_index(job)
    if index is None:
        return None
    return str((job["steps"][index].get("with") or {}).get("name") or _host(wf, lane))


def test_capture_artifact_names_are_unique(workflow: dict[str, Any]) -> None:
    """Artifact names collide silently within a run — two lanes sharing one name
    means one lane's evidence overwrites the other's. A step without ``name``
    uploads under the job id, which every cell of a matrix job shares, so a
    matrix job names each cell's artifact from its matrix values."""
    names = []
    for lane in sorted(_container_jobs(workflow)):
        name = _capture_artifact_name(workflow, lane, _lane_jobs(workflow)[lane])
        if name is not None:
            names.append(name)
    duplicates = sorted({n for n in names if names.count(n) > 1})
    assert duplicates == [], f"duplicate capture artifact names: {duplicates}"
    unnamed_cells = sorted(
        job_id
        for job_id, job in _jobs(workflow).items()
        if "matrix" in (job.get("strategy") or {})
        and _capture_step_index(job) is not None
        and "${{ matrix." not in str(_capture_artifact_name(workflow, job_id, job))
    )
    assert unnamed_cells == [], f"matrix jobs whose cells share one artifact: {unnamed_cells}"


def test_capture_artifact_names_are_unique__mutation_collides_two_lanes() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[STACK_JOB]
    job["steps"][_capture_step_index(job)] = {
        **job["steps"][_capture_step_index(job)],
        "with": {"name": VA_JOB},
    }
    with pytest.raises(AssertionError, match="duplicate"):
        test_capture_artifact_names_are_unique(mutated)


def test_capture_artifact_names_are_unique__mutation_defaults_a_matrix_job() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[RECORD_E2E_JOB]
    index = _capture_step_index(job)
    job["steps"][index] = {k: v for k, v in job["steps"][index].items() if k != "with"}
    with pytest.raises(AssertionError, match="share one artifact"):
        test_capture_artifact_names_are_unique(mutated)


def test_capture_name_defaults_to_the_job_id() -> None:
    """An input's default cannot read ``github.job``, so the action resolves an
    empty ``name`` to ``$GITHUB_JOB`` and uploads under that."""
    action = _load_action_yml(CAPTURE_ACTION_YML)
    assert action["inputs"]["name"].get("required") is False
    assert action["inputs"]["name"].get("default") == ""
    steps = action["runs"]["steps"]
    resolve = next(step for step in steps if step.get("id") == "artifact")
    assert resolve["env"]["NAME"] == "${{ inputs.name }}"
    assert "${NAME:-$GITHUB_JOB}" in resolve["run"], resolve["run"]
    upload = next(s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact"))
    assert upload["with"]["name"] == "${{ steps.artifact.outputs.name }}"


def test_capture_name_defaults_to_the_job_id__resolves_in_bash(tmp_path: Path) -> None:
    resolve = next(
        step
        for step in _load_action_yml(CAPTURE_ACTION_YML)["runs"]["steps"]
        if step.get("id") == "artifact"
    )
    for given, expected in (("", "ci-diag-the-job"), ("cell-a", "ci-diag-cell-a")):
        out = tmp_path / f"out-{given or 'empty'}"
        env = {"PATH": os.environ["PATH"], "NAME": given, "GITHUB_JOB": "the-job"}
        env["GITHUB_OUTPUT"] = str(out)
        subprocess.run(["bash", "-c", resolve["run"]], env=env, check=True)
        assert out.read_text() == f"name={expected}\n"


def test_podman_lane_captures_with_podman(workflow: dict[str, Any]) -> None:
    """The podman lane has no ``docker`` binary; asking for one captures nothing."""
    job = _lane_job(workflow, PODMAN_LIFECYCLE_JOB)
    step = job["steps"][_capture_step_index(job)]
    assert step["with"]["engine"] == "podman"


def test_podman_lane_captures_with_podman__mutation_asks_for_docker() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[_host(mutated, PODMAN_LIFECYCLE_JOB)]
    job["steps"][_capture_step_index(job)]["with"]["engine"] = "docker"
    with pytest.raises(AssertionError):
        test_podman_lane_captures_with_podman(mutated)


def _capture_upload_dir() -> str:
    """The directory the capture action uploads, read from the action itself."""
    for step in _load_action_yml(CAPTURE_ACTION_YML)["runs"]["steps"]:
        if str(step.get("uses", "")).startswith("actions/upload-artifact"):
            return str(step["with"]["path"]).rstrip("/")
    raise AssertionError(f"{CAPTURE_ACTION_YML} has no upload-artifact step")


def _resolved_env(
    wf: dict[str, Any], job: dict[str, Any], step: dict[str, Any], key: str
) -> str | None:
    """``key`` as Actions resolves it for ``step``: step, then job, then workflow."""
    for scope in (step, job, wf):
        env = scope.get("env") or {}
        if key in env:
            return None if env[key] is None else str(env[key])
    return None


def test_container_lanes_write_diagnostics_where_the_capture_uploads(
    workflow: dict[str, Any],
) -> None:
    """Every pytest step in a container lane arms the failure-time snapshot.

    That snapshot is the only record of a failing test's containers: the
    module's fixtures remove them inside the pytest step, before any step after
    it runs, so the capture step can only upload what pytest wrote.
    """
    expected = _capture_upload_dir()
    offenders = [
        (name, step.get("name"), _resolved_env(workflow, job, step, DIAG_DIR_ENV))
        for name, job in _lane_jobs(workflow).items()
        if name in _container_jobs(workflow)
        for step in job.get("steps") or []
        if _PYTEST_RUN.search(str(step.get("run", "")))
        and _resolved_env(workflow, job, step, DIAG_DIR_ENV) != expected
    ]
    assert not offenders, (
        f"pytest steps whose {DIAG_DIR_ENV} is not {expected!r}: {offenders}. "
        "Such a step leaves no failure-time container snapshot for the capture "
        "step to upload."
    )


def test_container_lanes_write_diagnostics_where_the_capture_uploads__mutation_drops_the_workflow_default() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    mutated["env"].pop(DIAG_DIR_ENV, None)
    with pytest.raises(AssertionError):
        test_container_lanes_write_diagnostics_where_the_capture_uploads(mutated)


def test_container_lanes_write_diagnostics_where_the_capture_uploads__mutation_points_a_lane_elsewhere() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, TILED_JOB, "Run the stack E2E module").setdefault("env", {})[
        DIAG_DIR_ENV
    ] = "elsewhere"
    with pytest.raises(AssertionError):
        test_container_lanes_write_diagnostics_where_the_capture_uploads(mutated)


# ---------------------------------------------------------------------------
# The unit lane's own survivability
# ---------------------------------------------------------------------------


def test_unit_test_step_timeout_is_below_the_job_cap(workflow: dict[str, Any]) -> None:
    """A JOB timeout is a hard cancel — the collection steps never dependably
    run, which is how a frozen lane ends up recorded as ``cancelled`` with
    nothing to read. A STEP timeout fails cleanly and leaves the rest of the
    job's time for the summary and upload steps."""
    job = _jobs(workflow)[UNIT_TEST_JOB]
    step = _find_named_step(workflow, UNIT_TEST_JOB, "Run unit tests")
    step_cap = step.get("timeout-minutes")
    assert step_cap is not None, (
        "the 'Run unit tests' step needs its own `timeout-minutes`; without one a "
        "wedged worker is killed by the job cap and takes the evidence with it"
    )
    assert step_cap < job["timeout-minutes"], (
        f"step cap ({step_cap}m) must leave headroom under the job cap "
        f"({job['timeout-minutes']}m) for the diagnostics steps to run"
    )


def test_unit_test_step_timeout_is_below_the_job_cap__mutation_drops_it() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")["timeout-minutes"]
    with pytest.raises(AssertionError):
        test_unit_test_step_timeout_is_below_the_job_cap(mutated)


def test_unit_test_step_timeout_is_below_the_job_cap__mutation_raises_it_to_the_cap() -> None:
    """Equal is as bad as absent: no headroom means no collection phase."""
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[UNIT_TEST_JOB]
    _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")["timeout-minutes"] = job[
        "timeout-minutes"
    ]
    with pytest.raises(AssertionError):
        test_unit_test_step_timeout_is_below_the_job_cap(mutated)


def test_unit_lane_arms_the_diagnostics_recorder(workflow: dict[str, Any]) -> None:
    """``osprey_connectors_tests._harness.ci_diagnostics`` installs nothing unless
    this variable is set, so without it the lane runs exactly as blind as before.
    Read as Actions resolves it for the pytest step: step, job, then workflow."""
    job = _jobs(workflow)[UNIT_TEST_JOB]
    step = _find_named_step(workflow, UNIT_TEST_JOB, "Run unit tests")
    assert _resolved_env(workflow, job, step, DIAG_DIR_ENV), (
        f"the unit lane's pytest step must see {DIAG_DIR_ENV} to enable the "
        "per-worker event log and stack dumps"
    )


def test_unit_lane_arms_the_diagnostics_recorder__mutation_drops_the_workflow_env() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del mutated["env"][DIAG_DIR_ENV]
    with pytest.raises(AssertionError):
        test_unit_lane_arms_the_diagnostics_recorder(mutated)


def test_unit_lane_arms_the_diagnostics_recorder__mutation_blanks_it_on_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    step.setdefault("env", {})[DIAG_DIR_ENV] = ""
    with pytest.raises(AssertionError):
        test_unit_lane_arms_the_diagnostics_recorder(mutated)


#: The runner-disk scratch directory, as the step-level env has to spell it.
#: ``runner.temp`` is on the same filesystem as uv's cache, so the project
#: venvs the real-build tests install there are hardlinked rather than copied.
RUNNER_DISK_TMPDIR = "${{ runner.temp }}"
#: Every step that runs real ``osprey build``s under pytest's basetemp: each
#: installs a ~2 GB project venv there, and on the Ubuntu 26.04 image /tmp is a
#: RAM-backed tmpfs with a ~6.3 GB per-user quota (actions/runner-images#14777).
REAL_BUILD_STEPS = (
    (UNIT_TEST_JOB, "Run unit tests"),
    (BOOT_SMOKE_JOB, BOOT_SMOKE_STEP),
)


@pytest.mark.parametrize(("job", "step_name"), REAL_BUILD_STEPS)
def test_real_build_lanes_keep_scratch_on_the_runner_disk(
    workflow: dict[str, Any], job: str, step_name: str
) -> None:
    """A lane that builds real project venvs under ``tmp_path`` must not do
    so under ``/tmp``: on ubuntu-latest that is a quota-limited tmpfs, and
    the venvs overran it with ``[Errno 122] Disk quota exceeded``."""
    env = _find_named_step(workflow, job, step_name).get("env", {})
    assert env.get("TMPDIR") == RUNNER_DISK_TMPDIR, (
        f"step '{step_name}' of job '{job}' must set TMPDIR to {RUNNER_DISK_TMPDIR}: its "
        "real builds install gigabytes of project venvs under pytest's basetemp, which "
        "lands on the runner's tmpfs /tmp otherwise"
    )


@pytest.mark.parametrize(("job", "step_name"), REAL_BUILD_STEPS)
def test_real_build_lanes_keep_scratch_on_the_runner_disk__mutation_drops_tmpdir(
    job: str, step_name: str
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, job, step_name)["env"]["TMPDIR"]
    with pytest.raises(AssertionError):
        test_real_build_lanes_keep_scratch_on_the_runner_disk(mutated, job, step_name)


@pytest.mark.parametrize(("job", "step_name"), REAL_BUILD_STEPS)
def test_real_build_lanes_keep_scratch_on_the_runner_disk__mutation_points_back_at_tmp(
    job: str, step_name: str
) -> None:
    """Set but to the tmpfs itself is the regression, not a variant of the fix."""
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, job, step_name)["env"]["TMPDIR"] = "/tmp"
    with pytest.raises(AssertionError):
        test_real_build_lanes_keep_scratch_on_the_runner_disk(mutated, job, step_name)


def test_unit_lane_uploads_its_diagnostics(workflow: dict[str, Any]) -> None:
    """``always()``, not ``failure()``: a lane killed by the job cap is recorded
    as ``cancelled``, and a ``failure()`` step would not run for it."""
    upload = _find_named_step(workflow, UNIT_TEST_JOB, "Upload lane diagnostics")
    assert upload["if"] == "always()"
    assert upload["with"]["path"].rstrip("/") == "ci-diag"
    summary = _find_named_step(workflow, UNIT_TEST_JOB, "Summarise lane diagnostics")
    assert summary["if"] == "always()"
    crashes = _find_named_step(workflow, UNIT_TEST_JOB, "Collect macOS crash reports")
    assert crashes["if"] == "always() && runner.os == 'macOS'"
    names = [step.get("name") for step in workflow["jobs"][UNIT_TEST_JOB]["steps"]]
    assert names.index(crashes["name"]) < names.index(upload["name"])


def test_unit_lane_uploads_its_diagnostics__mutation_narrows_to_failure() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, UNIT_TEST_JOB, "Upload lane diagnostics")["if"] = "failure()"
    with pytest.raises(AssertionError):
        test_unit_lane_uploads_its_diagnostics(mutated)


#: The step that uploads a passing lane's agent transcripts.
TRANSCRIPT_UPLOAD_STEP = "Upload agent transcripts"


def test_agentic_lanes_upload_their_transcripts_on_pass(workflow: dict[str, Any]) -> None:
    """A passing agentic run is the baseline a failing one is read against, so
    its transcripts are uploaded too. The capture step runs on failure only and
    already carries them then; this one runs on success, under a per-cell name,
    and uploads nothing in a cell that wrote none."""
    upload = _find_named_step(workflow, DISPATCH_STACK_JOB, TRANSCRIPT_UPLOAD_STEP)
    assert upload["if"] == "success()"
    assert str(upload["uses"]).startswith("actions/upload-artifact@")
    assert upload["with"]["path"].rstrip("/") == "ci-diag/agent"
    assert "${{ matrix.lane }}" in upload["with"]["name"]
    assert upload["with"]["if-no-files-found"] == "ignore"


def test_agentic_lanes_upload_their_transcripts_on_pass__mutation_narrows_to_failure() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, DISPATCH_STACK_JOB, TRANSCRIPT_UPLOAD_STEP)["if"] = "failure()"
    with pytest.raises(AssertionError):
        test_agentic_lanes_upload_their_transcripts_on_pass(mutated)


def test_unit_lane_does_not_set_faulthandler_timeout(workflow: dict[str, Any]) -> None:
    """The subtle one: the ini option arms a watchdog that kills workers.

    pytest implements ``faulthandler_timeout`` with
    ``faulthandler.dump_traceback_later``, whose watchdog walks every thread's
    frames without holding the GIL. A sample landing inside one of the parsers
    this suite lives in — PyYAML, ruamel, Jinja2 — reads a frame that is being
    freed and takes the worker down with it, which xdist reports only as ``node
    down: Not properly terminated``.
    ``osprey_connectors_tests._harness.ci_diagnostics`` samples from an ordinary
    Python thread for that reason, and setting this option would put
    the unsafe watchdog back, on a per-test timer.

    Its dumps would also reach only the job log, which is exactly what a
    cancelled job truncates.
    """
    line = _unit_test_pytest_line(workflow)
    assert "faulthandler_timeout" not in line, (
        "the unit lane must not pass `-o faulthandler_timeout`: pytest implements it "
        "with faulthandler.dump_traceback_later, whose GIL-free watchdog segfaults "
        "workers that are inside a YAML or Jinja parser. See the docstring of "
        "osprey_connectors_tests._harness.ci_diagnostics."
    )


def test_unit_lane_passes_per_test_timeout(workflow: dict[str, Any]) -> None:
    """The complement of the pin above: no watchdog in-process, but a real cap.

    Without one, a single hung test is indistinguishable from "still running"
    until the step cap fires 40 minutes later and cancels the job — which
    truncates the log, so the run ends with no name for the test that hung
    (#743). ``--timeout=600`` turns that into a named failure inside ten
    minutes and still clears a cold image pull, so the container-starting
    files need no exemption.

    ``--timeout-method=signal`` is the other half. pytest-timeout's ``thread``
    method ends the test with ``os._exit`` of the worker, and a dead worker
    under ``--dist loadgroup`` takes the whole lane with it rather than one
    test — see the docstring of ``osprey_connectors_tests._harness.ci_diagnostics``.
    The cost of ``signal`` is that it cannot interrupt a hang inside a C extension holding the GIL;
    for that case the step cap is still the backstop.
    """
    line = _unit_test_pytest_line(workflow)
    missing = [flag for flag in PER_TEST_TIMEOUT_FLAGS if flag not in line]
    assert missing == [], (
        f"the '{UNIT_TEST_JOB}' job in .github/workflows/ci.yml must invoke pytest with "
        f"{' '.join(PER_TEST_TIMEOUT_FLAGS)} — missing {missing} in: {line.strip()!r}. "
        f"The timeout belongs on this line and not in [tool.pytest.ini_options]: an ini "
        f"default would also apply to every e2e lane, whose tests wait on a stack for longer."
    )


def _deploy_cell_and_step(wf: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The Deploy cell as written, and the step that runs its module."""
    step = _sole_heavy_step(_jobs(wf)[DISPATCH_STACK_JOB])
    assert step is not None, f"'{DISPATCH_STACK_JOB}' no longer has exactly one pytest step"
    return _cell_entry(wf, DISPATCH_DEPLOY_LANE), step


def test_dispatch_deploy_cell_bounds_each_test_below_its_step(workflow: dict[str, Any]) -> None:
    """The Deploy module's deploy may wait an hour; its step is cancelled before that.

    A cancelled step ends the run with no failure report: the fixture's own
    diagnostics and its ``down`` never run. A per-test timeout below the step cap
    fails the hung deploy as a test instead, with room left for the teardown, the
    capture step and the cleanup. The method is ``signal``: ``thread`` ends the
    process with ``os._exit``, which skips the same diagnostics and teardown.
    """
    cell, step = _deploy_cell_and_step(workflow)
    args = str(cell.get("pytest_args", "")).split()
    seconds = [int(a.split("=", 1)[1]) for a in args if a.startswith("--timeout=")]
    assert len(seconds) == 1, f"the Deploy cell must pass one --timeout=<seconds>: {args}"
    assert "--timeout-method=signal" in args, f"the Deploy cell's timeout must use signal: {args}"
    assert int(cell["step_timeout"]) - seconds[0] / 60 >= 10, (
        f"the Deploy cell's per-test timeout ({seconds[0]}s) must end at least 10 min before its "
        f"step cap ({cell['step_timeout']} min), so the teardown still runs inside the step"
    )
    reaches_pytest = (step.get("env") or {}).get(
        "PYTEST_ARGS"
    ) == "${{ matrix.pytest_args }}" and re.search(
        r"uv run pytest [^\n]*\$PYTEST_ARGS", str(step["run"])
    )
    assert reaches_pytest, f"the cell's pytest_args must reach the pytest line: {step['run']!r}"


@pytest.mark.parametrize(
    "pytest_args",
    [
        None,
        "--timeout=1800",
        "--timeout=1800 --timeout-method=thread",
        "--timeout=3300 --timeout-method=signal",
    ],
)
def test_dispatch_deploy_cell_bounds_each_test__mutations(pytest_args: str | None) -> None:
    mutated = copy.deepcopy(_load_workflow())
    cell, _ = _deploy_cell_and_step(mutated)
    if pytest_args is None:
        del cell["pytest_args"]
    else:
        cell["pytest_args"] = pytest_args
    with pytest.raises(AssertionError):
        test_dispatch_deploy_cell_bounds_each_test_below_its_step(mutated)


def test_dispatch_deploy_cell_bounds_each_test__mutation_drops_the_args_from_the_line() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _, step = _deploy_cell_and_step(mutated)
    original = step["run"]
    step["run"] = original.replace(" $PYTEST_ARGS", "")
    assert step["run"] != original, "the pytest line moved; mutation is stale"
    with pytest.raises(AssertionError, match="must reach the pytest line"):
        test_dispatch_deploy_cell_bounds_each_test_below_its_step(mutated)


def _sole_heavy_step(job: dict[str, Any]) -> dict[str, Any] | None:
    """The lane's single pytest-running step, or None if there isn't exactly one.

    Lanes with several heavy steps are excluded on purpose: capping them means
    splitting one job budget between them, which is a per-lane runtime judgement
    rather than something derivable, and a wrong split reds a healthy run.
    """
    heavy = [s for s in (job.get("steps") or []) if "uv run pytest" in str(s.get("run", ""))]
    return heavy[0] if len(heavy) == 1 else None


def test_capped_container_lanes_cap_their_heavy_step(workflow: dict[str, Any]) -> None:
    """Same argument as the unit lane, applied to the e2e lanes.

    Without a step cap the hang is killed by the JOB cap, which is a hard cancel
    — and the capture step never runs, so the containers are torn down by the
    runner with their logs unread. That is the exact blind spot the capture step
    exists to close, so a capped lane must not leave it open.
    """
    missing = []
    for name in sorted(_container_jobs(workflow)):
        job = _lane_jobs(workflow)[name]
        job_cap = job.get("timeout-minutes")
        step = _sole_heavy_step(job)
        if not job_cap or step is None:
            continue
        step_cap = step.get("timeout-minutes")
        if step_cap is None or step_cap >= job_cap:
            missing.append((name, step.get("name"), step_cap, job_cap))
    assert missing == [], (
        "these lanes declare a job cap and have one heavy step, so that step needs its "
        f"own smaller `timeout-minutes`: {missing}"
    )


def test_capped_container_lanes_cap_their_heavy_step__mutation_drops_a_step_cap() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _sole_heavy_step(_jobs(mutated)[STACK_JOB])["timeout-minutes"]
    with pytest.raises(AssertionError):
        test_capped_container_lanes_cap_their_heavy_step(mutated)


def test_capped_container_lanes_cap_their_heavy_step__mutation_raises_it_to_the_job_cap() -> None:
    """No headroom is the same as no cap — the capture step still never runs."""
    mutated = copy.deepcopy(_load_workflow())
    cell = _cell_entry(mutated, TILED_JOB)
    cell["step_timeout"] = cell["timeout"]
    with pytest.raises(AssertionError):
        test_capped_container_lanes_cap_their_heavy_step(mutated)


def test_unit_lane_does_not_set_faulthandler_timeout__mutation_restores_the_ini_option() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace(
        " --dist loadgroup", " --dist loadgroup -o faulthandler_timeout=300"
    )
    assert step["run"] != original, "the unit line moved; mutation is stale"
    with pytest.raises(AssertionError):
        test_unit_lane_does_not_set_faulthandler_timeout(mutated)


def test_unit_lane_passes_per_test_timeout__mutation_drops_it() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    for flag in PER_TEST_TIMEOUT_FLAGS:
        step["run"] = step["run"].replace(f" {flag}", "")
    assert step["run"] != original, "timeout flags not found; mutation is stale"
    with pytest.raises(AssertionError):
        test_unit_lane_passes_per_test_timeout(mutated)


def test_unit_lane_passes_per_test_timeout__mutation_switches_to_the_thread_method() -> None:
    """The method is pinned, not just the presence of a timeout: ``thread`` is
    the variant that ``os._exit``s the xdist worker, turning "one hung test"
    into "the lane is wedged"."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace("--timeout-method=signal", "--timeout-method=thread")
    assert step["run"] != original, "method flag not found; mutation is stale"
    with pytest.raises(AssertionError):
        test_unit_lane_passes_per_test_timeout(mutated)


# The two-shape boot lane: podman-compose forced and PROVEN, the network axis
# run under it, and an epic-base trigger so it runs where the axis is built
# ---------------------------------------------------------------------------
#
# Two jobs are asserted here because the coverage is deliberately split in two.
# `two-shape-boot-e2e` is the real thing — it boots the dispatcher/worker pair
# twice, once per network shape, on a rootless podman runner. The parse-only
# step in `static-checks` is the cheap half: it renders the same kind of
# deployment and hands podman-compose OSPREY's own argv, so a merged document
# that no longer parses, or an env chain that stops interpolating, is caught in
# the preset static checks job in seconds rather than after a ~20-minute image build.
#
# The provider is the load-bearing fact for both. `podman compose` delegates to
# whichever external provider it finds, and on a GitHub runner the first one is
# the docker-compose CLI plugin — the engine the docker lanes already cover,
# and one that accepts the `--project-directory` this argv deliberately omits.
# A lane that quietly ran the plugin would report green having tested nothing
# new, which is why the pin, the force and the assertion are each checked
# independently below.


def _step_names(wf: dict[str, Any], job_name: str) -> list[str]:
    return [step.get("name", "") for step in _jobs(wf)[job_name]["steps"]]


def test_two_shape_boot_job_runs_the_module_under_podman(workflow: dict[str, Any]) -> None:
    """The module reads its runtime off ``OSPREY_E2E_RUNTIME`` and defaults to
    docker. Without that variable the lane would install podman-compose, force
    it, assert it — and then run the whole boot against the runner's docker
    daemon, certifying the provider it was written to leave behind."""
    step = _find_named_step(workflow, TWO_SHAPE_JOB, TWO_SHAPE_BOOT_STEP)
    assert TWO_SHAPE_TEST_FILE in step["run"]
    assert step.get("env", {}).get("OSPREY_E2E_RUNTIME") == "podman", (
        f"the '{TWO_SHAPE_JOB}' boot step must set OSPREY_E2E_RUNTIME=podman; got {step.get('env')}"
    )


def test_two_shape_boot_job_runs_the_module_under_podman__mutation_drops_the_runtime() -> None:
    """Dropping the variable while leaving the step must fail — the exact shape
    of a lane that silently reverts to docker."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, TWO_SHAPE_JOB, TWO_SHAPE_BOOT_STEP)
    del step["env"]["OSPREY_E2E_RUNTIME"]
    assert TWO_SHAPE_TEST_FILE in step["run"]  # the module is still named
    with pytest.raises(AssertionError):
        test_two_shape_boot_job_runs_the_module_under_podman(mutated)


def test_two_shape_boot_job_runs_the_module_under_podman__mutation_drops_the_step() -> None:
    """A lane with no pytest step passes every other check in this section and
    runs nothing at all."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[TWO_SHAPE_JOB]["steps"]
    _jobs(mutated)[TWO_SHAPE_JOB]["steps"] = [
        s for s in steps if s.get("name") != TWO_SHAPE_BOOT_STEP
    ]
    with pytest.raises(AssertionError, match="no step named"):
        test_two_shape_boot_job_runs_the_module_under_podman(mutated)


#: Each job that speaks podman-compose: its pin step's command, then the step
#: that claims the provider and the subcommand it runs. ``static-checks`` gates
#: every PR, so its pin is ``--optional`` (a runner without podman skips the
#: parse); the lane's is not, so a runner that lost podman still reds there.
PODMAN_COMPOSE_JOBS = {
    PARSE_ONLY_JOB: (
        f"python3 {PODMAN_COMPOSE_SCRIPT} pin --optional",
        PARSE_ONLY_STEP,
        "parse-check",
    ),
    TWO_SHAPE_JOB: (
        f"python3 {PODMAN_COMPOSE_SCRIPT} pin",
        TWO_SHAPE_PROVIDER_STEP,
        "assert-provider",
    ),
}


def test_podman_compose_jobs_pin_then_probe_through_the_script(
    workflow: dict[str, Any] | None = None,
) -> None:
    """The pin, the force and the probe live in ``scripts/ci/podman_compose.py``,
    whose suite holds each of them; what ci.yml owes is calling them, in order:
    the pin before the step that claims the provider, under ``CONTAINER_RUNTIME
    =podman`` (or the probe finds the runner's docker first), and the lane's
    probe before the boot it certifies, so a wrong engine is caught before the
    image build is spent under it. No job installs podman-compose inline, where
    the pin would have a second, unchecked spelling."""
    wf = workflow if workflow is not None else _load_workflow()
    for job, (pin_run, probe_step, subcommand) in PODMAN_COMPOSE_JOBS.items():
        names = _step_names(wf, job)
        pin = _find_named_step(wf, job, PODMAN_PIN_STEP)
        assert pin["run"].strip() == pin_run, f"{job}: the pin step runs {pin['run']!r}"
        probe = _find_named_step(wf, job, probe_step)
        assert probe["run"].strip() == f"uv run python {PODMAN_COMPOSE_SCRIPT} {subcommand}"
        assert probe.get("env", {}).get("CONTAINER_RUNTIME") == "podman", f"{job}: {probe_step}"
        assert names.index(PODMAN_PIN_STEP) < names.index(probe_step), f"{job}: probe before pin"
    names = _step_names(wf, TWO_SHAPE_JOB)
    assert names.index(TWO_SHAPE_PROVIDER_STEP) < names.index(TWO_SHAPE_BOOT_STEP), (
        "the provider assertion must run BEFORE the boot it certifies"
    )
    inline = [
        job_id
        for job_id, job in _jobs(wf).items()
        for step in job.get("steps") or []
        if re.search(r"\bpip3? install\b[^\n]*\bpodman-compose", str(step.get("run", "")))
    ]
    assert inline == [], f"podman-compose installed inline, not through the script: {inline}"


def test_podman_compose_jobs__mutation_guards_the_lane_too() -> None:
    """Guarding the LANE as well would make podman's absence invisible
    everywhere: both halves would skip and the gate would stay green."""
    mutated = _load_workflow()
    _find_named_step(mutated, TWO_SHAPE_JOB, PODMAN_PIN_STEP)["run"] += " --optional"
    with pytest.raises(AssertionError, match=TWO_SHAPE_JOB):
        test_podman_compose_jobs_pin_then_probe_through_the_script(mutated)


def test_podman_compose_jobs__mutation_moves_the_probe_after_the_boot() -> None:
    mutated = _load_workflow()
    steps = _jobs(mutated)[TWO_SHAPE_JOB]["steps"]
    probe = _find_named_step(mutated, TWO_SHAPE_JOB, TWO_SHAPE_PROVIDER_STEP)
    steps.remove(probe)
    steps.append(probe)
    with pytest.raises(AssertionError, match="BEFORE the boot"):
        test_podman_compose_jobs_pin_then_probe_through_the_script(mutated)


def test_podman_compose_jobs__mutation_installs_inline() -> None:
    mutated = _load_workflow()
    _jobs(mutated)["e2e-tests"]["steps"].append(
        {"name": "Install", "run": "pip install --user podman-compose"}
    )
    with pytest.raises(AssertionError, match="installed inline"):
        test_podman_compose_jobs_pin_then_probe_through_the_script(mutated)


#: The bases the workflow's ``pull_request`` trigger admits. The same-repo gate carries no base
#: clause on the strength of this list: "a same-repo PR" means "a same-repo PR into main or epic/**".
TRIGGER_PR_BASES = ["main", "epic/**"]


def _accepts_an_epic_base(job_if: str) -> bool:
    """Whether a job's ``if:`` admits a PR whose base is an ``epic/*`` branch: it names no
    base at all (every base the trigger admits), or names ``epic/``."""
    return "base.ref" not in job_if or "epic/" in job_if


def test_same_repo_gate_matches_the_trigger_bases(workflow: dict[str, Any] | None = None) -> None:
    """The same-repo gate admits a PR into any base the trigger fires on, which is "PRs into
    main or epic/**" only while the trigger lists exactly those. A branch added to
    ``on.pull_request.branches`` would start every same-repo lane (image builds, the auth
    safety lanes) on PRs into it: decide whether they belong there, give the gate a base
    clause if not, then update TRIGGER_PR_BASES."""
    wf = workflow if workflow is not None else _load_workflow()
    triggers = wf[True]["pull_request"]["branches"]
    # A set: the gate's meaning depends on which bases, not on their order.
    assert set(triggers) == set(TRIGGER_PR_BASES), (
        f"the pull_request trigger admits {triggers}, not {TRIGGER_PR_BASES}: the same-repo "
        "gate's assumption changed (it has no base clause)"
    )
    gate = " ".join(str(_jobs(wf)[STACK_JOB]["if"]).split())
    assert "base.ref" not in gate, f"the same-repo gate grew a base clause: {gate}"


def test_same_repo_gate_matches_the_trigger_bases__mutation_adds_a_base() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated[True]["pull_request"]["branches"].append("release/**")
    with pytest.raises(AssertionError, match="assumption changed"):
        test_same_repo_gate_matches_the_trigger_bases(mutated)


def test_same_repo_gate_matches_the_trigger_bases__reordered_bases_still_pass() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated[True]["pull_request"]["branches"].reverse()
    test_same_repo_gate_matches_the_trigger_bases(mutated)


def test_same_repo_gate_matches_the_trigger_bases__mutation_adds_a_base_clause() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[STACK_JOB]
    job["if"] = job["if"].replace(
        SAME_REPO_CLAUSE, f"{SAME_REPO_CLAUSE} && github.event.pull_request.base.ref == 'main'"
    )
    with pytest.raises(AssertionError, match="grew a base clause"):
        test_same_repo_gate_matches_the_trigger_bases(mutated)


def test_two_shape_lane_triggers_on_epic_base_prs(workflow: dict[str, Any]) -> None:
    """Both halves of the trigger, and neither is sufficient alone.

    The workflow must fire at all for a PR into an epic base — that is the
    ``pull_request.branches`` list — and this job's own ``if:`` must then admit
    it. The network axis and the podman-compose provider are built on phase
    branches whose PRs target ``epic/<name>``, so a lane scoped to main alone
    would skip on every PR that changes what it covers and first run once the
    work had already landed. That is the opposite of a gate.
    """
    triggers = workflow[True]["pull_request"]["branches"]
    assert "epic/**" in triggers, f"the workflow must fire on PRs into an epic base; got {triggers}"
    job_if = _jobs(workflow)[TWO_SHAPE_JOB]["if"]
    assert _accepts_an_epic_base(job_if), (
        f"'{TWO_SHAPE_JOB}' must admit PRs based on epic/*; got: {job_if!r}"
    )


def test_two_shape_lane_triggers_on_epic_base_prs__mutation_drops_the_job_clause() -> None:
    """Narrowing the job to main alone must fail even with the workflow-level
    trigger left intact — the lane would be present, wired, and permanently
    skipped on exactly the PRs it exists for."""
    mutated = copy.deepcopy(_load_workflow())
    job_if = _jobs(mutated)[TWO_SHAPE_JOB]["if"]
    narrowed = job_if.replace(
        "github.event.pull_request.head.repo.full_name == github.repository",
        "github.event.pull_request.head.repo.full_name == github.repository"
        " && github.event.pull_request.base.ref == 'main'",
    )
    assert narrowed != job_if, "no same-repo clause in the job's if: — mutation is stale"
    _jobs(mutated)[TWO_SHAPE_JOB]["if"] = narrowed
    assert "epic/**" in mutated[True]["pull_request"]["branches"]  # workflow trigger survives
    with pytest.raises(AssertionError, match="must admit PRs based on"):
        test_two_shape_lane_triggers_on_epic_base_prs(mutated)


def test_two_shape_lane_triggers_on_epic_base_prs__mutation_drops_the_workflow_trigger() -> None:
    """The other half: a job clause that would admit an epic base is inert if
    the workflow never runs on those pull requests at all."""
    mutated = copy.deepcopy(_load_workflow())
    mutated[True]["pull_request"]["branches"] = ["main"]
    assert _accepts_an_epic_base(_jobs(mutated)[TWO_SHAPE_JOB]["if"])  # job clause survives
    with pytest.raises(AssertionError, match="must fire on PRs into an epic base"):
        test_two_shape_lane_triggers_on_epic_base_prs(mutated)


#: Literal shapes with no flag grammar to respect.
#:
#: ``"*"`` is deliberately BLUNT: it fires on any asterisk anywhere in the job's
#: parsed form, shell comments inside ``run:`` blocks included. That is the
#: right trade for a container-ops guard — a false positive costs one reworded
#: comment and forces a human to look at a wildcard, while a false negative is a
#: glob-matched removal on a host holding someone else's containers. It caught
#: exactly one false positive in this lane (a comment naming a ``conf.d`` glob),
#: which was reworded rather than the check being loosened.
_PRUNE_LITERALS = ("prune", "*")

#: The flag half, matched on WORD BOUNDARIES rather than as a substring. A tuple
#: entry like ``" -a "`` cannot express "flag": it requires a trailing space, so
#: it misses the two most natural spellings — a flag at end of line (``podman
#: volume rm -a``) and a fused cluster (``podman rmi -af``). Both sailed past
#: every assertion in this module until a mutation was written for them.
#: ``-\w*a\w*`` catches any short cluster containing ``a``; the lookarounds are
#: what make it a flag rather than any substring.
_BLANKET_FLAG_RE = re.compile(r"(?<!\S)(-\w*a\w*|--all)(?!\S)")


def _strings_in(value: Any) -> Iterator[str]:
    """Every string leaf in a parsed-YAML structure.

    The flag match MUST run against these rather than against ``json.dumps`` of
    the job: serializing puts a closing quote immediately after a trailing
    flag, so ``podman volume rm -a`` becomes ``...rm -a"`` and the ``(?!\\S)``
    boundary can never fire. That is not hypothetical — it is why the first
    version of this guard passed its own mutations.
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings_in(item)


def _blanket_removal_shapes(wf: dict[str, Any], job_name: str) -> list[str]:
    """Blanket-removal shapes present in a job (empty = exact-named throughout).

    Reads the job's PARSED form, so YAML comments are invisible to it — which is
    why the lane's prose may discuss prunes while the guard stays green. A step
    NAME carrying one of these would legitimately trip it.
    """
    found: list[str] = []
    for text in _strings_in(_jobs(wf)[job_name]):
        found.extend(shape for shape in _PRUNE_LITERALS if shape in text)
        found.extend(match.group(0) for match in _BLANKET_FLAG_RE.finditer(text))
    return found


def test_two_shape_lane_cleanup_is_exact_named(workflow: dict[str, Any]) -> None:
    """The module documents a container-ops guardrail — every resource it
    creates is exact-named, and nothing it runs is a prune, an ``-a``/``--all``
    removal or a wildcard match. The lane's belt-and-suspenders cleanup runs on
    a shared-shape runner and must honour the same rule: a blanket sweep here
    would be indistinguishable from the module's own teardown right up until it
    ran on a host that had something else on it."""
    found = _blanket_removal_shapes(workflow, TWO_SHAPE_JOB)
    assert found == [], f"'{TWO_SHAPE_JOB}' contains blanket-removal shape(s) {found}"


@pytest.mark.parametrize(
    "swept",
    [
        "podman system prune -f",
        # The shapes the substring tuple missed. Each sweeps every volume or image
        # on the host rather than the six this lane owns, and each left all of this
        # module's assertions green before the boundary match replaced the tuple. The
        # gap existed precisely because it had never been mutated.
        "podman volume rm -a",  # trailing flag: the substring tuple's blind spot
        "podman rmi -af",  # fused cluster: likewise
        "podman rm --all",
    ],
)
def test_two_shape_lane_cleanup_is_exact_named__mutation_adds_a_blanket_removal(
    swept: str,
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[TWO_SHAPE_JOB]["steps"].append({"name": "sweep", "run": swept})
    with pytest.raises(AssertionError, match="blanket-removal"):
        test_two_shape_lane_cleanup_is_exact_named(mutated)


def test_blanket_flag_match_respects_word_boundaries() -> None:
    """The guard must not fire on the lane's legitimate argv. ``-f``, ``--type``
    and a hyphenated path are all things the real steps run; a guard that
    reddened on those would be reverted within a week, which is how a safety
    check dies."""
    for benign in ("podman rm -f name", "podman inspect --type container x", "/usr/bin/a-name"):
        assert _BLANKET_FLAG_RE.search(benign) is None, f"false positive on {benign!r}"
    for blanket in ("podman rmi -af", "podman volume rm -a", "podman rm --all"):
        assert _BLANKET_FLAG_RE.search(blanket) is not None, f"missed {blanket!r}"


# ---------------------------------------------------------------------------
# The lane spells the module's resource names and ports by hand — so they are
# pinned to the module's own constants rather than to a reader's memory
# ---------------------------------------------------------------------------


def _two_shape_module_constant(name: str) -> Any:
    """A module-level literal from ``tests/e2e/test_two_shape_boot.py``.

    Read with ``ast``, not imported: importing that module pulls in its e2e
    dependencies and executes its runtime-selection guard, neither of which
    this lane-wiring check has any business doing.
    """
    source = (CI_YML.parents[2] / TWO_SHAPE_TEST_FILE).read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        # AnnAssign as well as Assign: `DISPATCHER_PORT: int = 21781` is a
        # spelling already used elsewhere in this codebase, and handling only
        # the bare form would make this helper RAISE the day someone annotates
        # a constant. Loud rather than silent, but still a needless break.
        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name and node.value:
                return ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{TWO_SHAPE_TEST_FILE} defines no module-level {name}")


def _two_shape_resource_names() -> list[str]:
    """The exact resource names the lane hardcodes, derived the way the module
    derives them. ``resolve_project_name`` is what turns the project name into
    the compose prefix that the volume and network carry, so it is called here
    rather than re-spelled.

    Ports are deliberately NOT in this list — see
    ``test_two_shape_lane_ports_match_the_module`` for why they need a narrower
    scope than these do.
    """
    from osprey.deployment.compose_generator import resolve_project_name

    project = _two_shape_module_constant("PROJECT_NAME")
    compose_project = resolve_project_name({"project_name": project})
    return [
        f"{project}-event-dispatcher",
        f"{project}-dispatch-worker-1",
        f"{compose_project}_dispatch_workspace_1",
        f"{compose_project}_osprey-network",
        f"{project}:local",
        f"{project}-dispatch:local",
    ]


def test_two_shape_lane_names_match_the_module(workflow: dict[str, Any]) -> None:
    """The lane's cleanup names resources the module creates, and YAML cannot
    import a Python constant — so the two are pinned together here or not at
    all. The drift fails quietly: a cleanup naming a container that no longer
    exists removes nothing and reports success, leaving the real one stranded
    to break the next run.

    Job-wide scope is safe for these because no step NAME contains a container,
    volume, network or image name; the only place they appear is the argv that
    removes them.
    """
    job_text = json.dumps(_jobs(workflow)[TWO_SHAPE_JOB])
    missing = [name for name in _two_shape_resource_names() if name not in job_text]
    assert missing == [], (
        f"the '{TWO_SHAPE_JOB}' lane does not name {missing} — these come from "
        f"{TWO_SHAPE_TEST_FILE}'s own constants and must be kept in step with them"
    )


def test_two_shape_lane_names_match_the_module__mutation_drifts_a_name() -> None:
    mutated = copy.deepcopy(_load_workflow())
    volume = f"{_two_shape_module_constant('PROJECT_NAME')}_dispatch_workspace_1"
    mutated["jobs"][TWO_SHAPE_JOB] = json.loads(
        json.dumps(mutated["jobs"][TWO_SHAPE_JOB]).replace(volume, "stale_volume_name")
    )
    with pytest.raises(AssertionError, match="dispatch_workspace_1"):
        test_two_shape_lane_names_match_the_module(mutated)


def test_two_shape_lane_names_match_the_module__mutation_drops_the_network() -> None:
    """The network is the one resource ``osprey down`` normally removes, which
    is exactly why the belt-and-suspenders line matters: it exists for the run
    where ``down`` failed midway."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[TWO_SHAPE_JOB]["steps"]
    cleanup = steps[-1]
    cleanup["run"] = _drop_lines(
        cleanup["run"], lambda line: "network rm" in line, "no network removal in the cleanup"
    )
    with pytest.raises(AssertionError, match="osprey-network"):
        test_two_shape_lane_names_match_the_module(mutated)


def test_two_shape_lane_cleanup_runs_on_failure(workflow: dict[str, Any]) -> None:
    """Without ``if: always()`` the cleanup is present but skipped on exactly
    the runs it exists for — a failed boot is when something is left behind."""
    cleanup = _jobs(workflow)[TWO_SHAPE_JOB]["steps"][-1]
    assert cleanup.get("if") == "always()", (
        f"the '{TWO_SHAPE_JOB}' cleanup must carry `if: always()`; got {cleanup.get('if')!r}"
    )


def test_two_shape_lane_cleanup_runs_on_failure__mutation_drops_the_condition() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _jobs(mutated)[TWO_SHAPE_JOB]["steps"][-1]["if"]
    with pytest.raises(AssertionError, match="must carry"):
        test_two_shape_lane_cleanup_runs_on_failure(mutated)


def test_two_shape_boot_step_shares_step_zero_environment(workflow: dict[str, Any]) -> None:
    """No ``DOCKER_HOST`` export in the boot step — the one environment delta
    that could ever separate the step that PROVES the provider from the step
    that USES it.

    It cannot flip the provider today: selection is a file with an absolute
    path, and podman-compose drives the ``podman`` CLI, which ignores
    ``DOCKER_HOST``. That is an argument for deleting it rather than keeping
    it. A future provider that DID consult the variable would reintroduce the
    delegation this lane exists to prevent, with step 0 still green because
    step 0 never sees it. The neighbouring multi-user podman lane exports it
    legitimately — it runs the docker-compose plugin, which needs the socket —
    so this guard exists because copying from that lane is the obvious mistake.
    """
    boot_run = _find_named_step(workflow, TWO_SHAPE_JOB, TWO_SHAPE_BOOT_STEP)["run"]
    assert "DOCKER_HOST" not in boot_run, (
        "the boot step must not export DOCKER_HOST — see this test's docstring"
    )
    assert "podman system service" not in boot_run, (
        "the API socket belongs to the docker-compose-plugin lane, not this one"
    )


def test_two_shape_boot_step_shares_step_zero_environment__mutation_readds_the_socket() -> None:
    """Re-adding the neighbour's four lines must fail, whichever half returns."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, TWO_SHAPE_JOB, TWO_SHAPE_BOOT_STEP)
    step["run"] = (
        'podman system service --time=0 &\nexport DOCKER_HOST="unix://$SOCK"\n' + (step["run"])
    )
    with pytest.raises(AssertionError, match="must not export DOCKER_HOST"):
        test_two_shape_boot_step_shares_step_zero_environment(mutated)


# ---------------------------------------------------------------------------
# The parse-only counterpart: same provider, no containers, in a fast job
# ---------------------------------------------------------------------------


def test_parse_only_step_lives_in_a_fast_job(workflow: dict[str, Any]) -> None:
    """The step's whole value is being cheap enough to run on every push while
    the boot lane is PR-scoped. Parked in a lane that only runs on same-repo
    PRs it would add nothing the boot lane does not already cover, so the host
    job is asserted, not just the step's existence.

    ``static-checks`` qualifies because it carries no ``if:`` at all — it runs
    on pushes, schedules and fork PRs alike.
    """
    assert PARSE_ONLY_STEP in _step_names(workflow, PARSE_ONLY_JOB)
    assert "if" not in _jobs(workflow)[PARSE_ONLY_JOB], (
        f"'{PARSE_ONLY_JOB}' has grown an if: — the parse step no longer runs unconditionally"
    )


def test_parse_only_step_lives_in_a_fast_job__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[PARSE_ONLY_JOB]["steps"]
    _jobs(mutated)[PARSE_ONLY_JOB]["steps"] = [s for s in steps if s.get("name") != PARSE_ONLY_STEP]
    with pytest.raises(AssertionError):
        test_parse_only_step_lives_in_a_fast_job(mutated)


def test_parse_only_step_lives_in_a_fast_job__mutation_gates_the_host_job() -> None:
    """Giving the host job a PR-only ``if:`` must fail: the step would survive
    every other check here while quietly ceasing to run on pushes."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[PARSE_ONLY_JOB]["if"] = "github.event_name == 'pull_request'"
    assert PARSE_ONLY_STEP in _step_names(mutated, PARSE_ONLY_JOB)  # the step survives
    with pytest.raises(AssertionError, match="grown an if:"):
        test_parse_only_step_lives_in_a_fast_job(mutated)


def test_parse_only_job_has_a_timeout(workflow: dict[str, Any]) -> None:
    """The job now shells out to `osprey init`, `osprey build` and a compose
    parse. None can hang in principle, but all are new shapes for the preset static checks job
    that otherwise inherits the 6-hour default."""
    assert "timeout-minutes" in _jobs(workflow)[PARSE_ONLY_JOB], (
        f"'{PARSE_ONLY_JOB}' must bound its runtime"
    )


def test_parse_only_job_has_a_timeout__mutation_drops_it() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _jobs(mutated)[PARSE_ONLY_JOB]["timeout-minutes"]
    with pytest.raises(AssertionError, match="must bound its runtime"):
        test_parse_only_job_has_a_timeout(mutated)


# ---------------------------------------------------------------------------
# The proxied build inside dockerfile-e2e
# ---------------------------------------------------------------------------
#
# The nine template Dockerfiles bridge the uppercase proxy variables a facility
# hands a build into the lowercase ones apt reads. Nothing about that bridge is
# observable from a build's exit status on a runner with open egress: delete
# the export and apt simply fetches directly, and the build still succeeds. The
# lane therefore routes a real build through a tinyproxy and asserts on the
# PROXY'S ACCESS LOG. Each step is ``scripts/ci/proxied_build.sh <subcommand>``,
# and tests/scripts/test_proxied_build.py holds what each subcommand proves;
# what is pinned here is that the lane keeps running all of them, in order,
# and tears the proxy down whatever happened.

DOCKERFILE_E2E_JOB = "dockerfile-e2e"
DOCKERFILE_AGENT_JOB = "dockerfile-agent-e2e"
PROXIED_BUILD_SCRIPT = "scripts/ci/proxied_build.sh"
#: The five steps, each with the subcommand it runs. They are one proof split
#: across steps for readability, and each is droppable in a way that leaves the
#: lane green: without ``start`` the build is unproxied, without ``probe`` the
#: log assertion can be satisfied by the runtime rather than the Dockerfile,
#: without ``assert`` the build's exit status is all that is left, and without
#: ``stop`` a fixed-name container keeps its port on a shared runner.
PROXY_SEQUENCE = (
    ("Start a logging forward proxy (tinyproxy)", "start"),
    ("Assert the uppercase-only proxy contract reaches the build", "probe"),
    ("Build the web-terminal auth sidecar through the proxy", "build"),
    ("Assert apt and pip traffic went through the proxy", "assert"),
    ("Stop the forward proxy", "stop"),
)


def test_dockerfile_e2e_runs_the_whole_proxied_sequence(
    workflow: dict[str, Any] | None = None,
) -> None:
    """Every step, in order, each running its own subcommand; the teardown
    under ``if: always()``, since a teardown that only ran on success would
    leave the proxy behind for precisely the run that failed."""
    wf = workflow if workflow is not None else _load_workflow()
    steps = _jobs(wf)[DOCKERFILE_E2E_JOB]["steps"]
    ran = [
        (step.get("name"), step["run"].strip())
        for step in steps
        if PROXIED_BUILD_SCRIPT in str(step.get("run", ""))
    ]
    expected = [(name, f"{PROXIED_BUILD_SCRIPT} {sub}") for name, sub in PROXY_SEQUENCE]
    assert ran == expected, f"the proxied sequence is {ran}"
    stop = _find_named_step(wf, DOCKERFILE_E2E_JOB, PROXY_SEQUENCE[-1][0])
    assert stop.get("if") == "always()", f"the proxy teardown runs under {stop.get('if')!r}"


@pytest.mark.parametrize(("dropped", "_sub"), PROXY_SEQUENCE)
def test_dockerfile_e2e_runs_the_whole_proxied_sequence__mutation_drops_one(
    dropped: str, _sub: str
) -> None:
    """Dropping any single step must fail, so the sequence cannot be
    dismantled one step at a time."""
    mutated = _load_workflow()
    _jobs(mutated)[DOCKERFILE_E2E_JOB]["steps"].remove(
        _find_named_step(mutated, DOCKERFILE_E2E_JOB, dropped)
    )
    with pytest.raises(AssertionError, match="proxied sequence"):
        test_dockerfile_e2e_runs_the_whole_proxied_sequence(mutated)


def test_dockerfile_e2e_runs_the_whole_proxied_sequence__mutation_asserts_before_the_build() -> (
    None
):
    mutated = _load_workflow()
    steps = _jobs(mutated)[DOCKERFILE_E2E_JOB]["steps"]
    check = _find_named_step(mutated, DOCKERFILE_E2E_JOB, PROXY_SEQUENCE[3][0])
    steps.remove(check)
    steps.insert(
        steps.index(_find_named_step(mutated, DOCKERFILE_E2E_JOB, PROXY_SEQUENCE[2][0])), check
    )
    with pytest.raises(AssertionError, match="proxied sequence"):
        test_dockerfile_e2e_runs_the_whole_proxied_sequence(mutated)


def test_dockerfile_e2e_runs_the_whole_proxied_sequence__mutation_drops_the_condition() -> None:
    mutated = _load_workflow()
    del _find_named_step(mutated, DOCKERFILE_E2E_JOB, PROXY_SEQUENCE[-1][0])["if"]
    with pytest.raises(AssertionError, match="teardown"):
        test_dockerfile_e2e_runs_the_whole_proxied_sequence(mutated)


# ---------------------------------------------------------------------------
# The Dockerfile lanes install the commit they checked out
# ---------------------------------------------------------------------------
#
# Both lanes build the image from ``OSPREY_E2E_PIP_SPEC`` and run their module
# from the checked-out tree, and ``test_dockerfile_e2e.py`` lays a wheel built
# from that tree over the image's dependency layer. A pull request's checkout
# is the merge with its base, so a spec naming the PR head made the two differ
# on every branch behind its base, and a dependency pin that had landed on the
# base in between failed the wheel install. The spec is therefore read from
# the tree, and the checkout keeps its default ref. That also serves the
# revalidation dispatch, where the event carries no pull request to name.

#: Each Dockerfile lane with the step that runs its module.
DOCKERFILE_MODULE_STEPS = (
    (DOCKERFILE_E2E_JOB, "Run Dockerfile E2E"),
    (DOCKERFILE_AGENT_JOB, "Run Dockerfile agent E2E"),
)
CHECKED_OUT_SPEC_LINES = (
    "checked_out=$(git rev-parse HEAD)",
    'export OSPREY_E2E_PIP_SPEC="git+${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}.git@${checked_out}"',
)


def _dockerfile_lanes_off_the_checked_out_commit(wf: dict[str, Any]) -> list[str]:
    problems = []
    for job, step_name in DOCKERFILE_MODULE_STEPS:
        step = _find_named_step(wf, job, step_name)
        lines = [line for line in _uncommented_lines(step.get("run")) if line]
        pytest_at = next((i for i, line in enumerate(lines) if "pytest" in line), len(lines))
        if tuple(lines[:pytest_at]) != CHECKED_OUT_SPEC_LINES:
            problems.append(f"{job}: the spec is not read from the checked-out tree")
        if "OSPREY_E2E_PIP_SPEC" in step.get("env", {}):
            problems.append(f"{job}: the step's env names the spec")
        checkout = next(
            s for s in _jobs(wf)[job]["steps"] if "actions/checkout" in str(s.get("uses"))
        )
        if "ref" in checkout.get("with", {}):
            problems.append(f"{job}: the checkout names a ref")
    return problems


def test_dockerfile_lanes_install_the_checked_out_commit(workflow: dict[str, Any]) -> None:
    assert _dockerfile_lanes_off_the_checked_out_commit(workflow) == []


@pytest.mark.parametrize(("job", "step_name"), DOCKERFILE_MODULE_STEPS)
def test_dockerfile_lanes_install_the_checked_out_commit__mutation_pins_the_pr_head(
    job: str, step_name: str
) -> None:
    """The spec this section replaced: the PR head from the event, in ``env``."""
    mutated = _load_workflow()
    step = _find_named_step(mutated, job, step_name)
    step["run"] = "\n".join(
        line for line in step["run"].splitlines() if "pytest" in line or line.startswith(" ")
    )
    step.setdefault("env", {})["OSPREY_E2E_PIP_SPEC"] = (
        "git+https://github.com/${{ github.repository }}.git"
        "@${{ github.event.pull_request.head.sha || github.sha }}"
    )
    assert _dockerfile_lanes_off_the_checked_out_commit(mutated) == [
        f"{job}: the spec is not read from the checked-out tree",
        f"{job}: the step's env names the spec",
    ]


@pytest.mark.parametrize(("job", "_step_name"), DOCKERFILE_MODULE_STEPS)
def test_dockerfile_lanes_install_the_checked_out_commit__mutation_checks_out_the_pr_head(
    job: str, _step_name: str
) -> None:
    mutated = _load_workflow()
    checkout = next(
        s for s in _jobs(mutated)[job]["steps"] if "actions/checkout" in str(s.get("uses"))
    )
    checkout["with"]["ref"] = "${{ github.event.pull_request.head.sha }}"
    assert _dockerfile_lanes_off_the_checked_out_commit(mutated) == [
        f"{job}: the checkout names a ref"
    ]


# ---------------------------------------------------------------------------
# (p) privilege-split-e2e gates the merge, and the gate has no orphan jobs
# ---------------------------------------------------------------------------

PRIVSPLIT_JOB = "privilege-split-e2e"

#: Jobs deliberately OUTSIDE ``all-checks-passed.needs``. Every entry needs a
#: reason: ``benchmarks`` is a manually dispatched quality score and model
#: benchmark (pinned by ``test_benchmarks_job_is_dispatch_gated_and_lane_ignores_it``
#: and ``test_tier2_job_is_dispatch_gated_and_lane_ignores_it``), ``qmd-cache-warmup``
#: and ``deploy-cache-warmup`` run on main pushes only, whose own run their failure already turns red (needed,
#: it failed every revalidation as a skipped lane), ``stop-on-failed-cheap-lane`` only cancels
#: the run (pinned by ``test_cheap_lanes_cancel_a_failed_pull_request_run``), and the gate
#: cannot depend on itself. Anything else that is not in
#: ``needs`` can go red forever inside a green check — the 17 privilege-split
#: Docker tests did exactly that for a phase.
JOBS_OUTSIDE_THE_GATE = frozenset(
    {
        BENCHMARKS_JOB,
        TIER2_JOB,
        QMD_WARMUP_JOB,
        DEPLOY_CACHE_WARMUP_JOB,
        GATE_JOB,
        "stop-on-failed-cheap-lane",
    }
)


def _jobs_missing_from_the_gate(wf: dict[str, Any]) -> list[str]:
    needs = set(_jobs(wf)[GATE_JOB]["needs"])
    return sorted(set(_jobs(wf)) - needs - JOBS_OUTSIDE_THE_GATE)


def test_every_job_is_gated_or_deliberately_excluded(workflow: dict[str, Any]) -> None:
    """The reverse of ``test_gate_checks_every_needed_job``: that one proves
    ``needs`` ⊆ checked, this one proves jobs ⊆ ``needs`` ∪ allowlist. A new
    lane that nobody adds to ``needs`` is otherwise invisible — the roll-up
    stays green whatever the lane does."""
    assert _jobs_missing_from_the_gate(workflow) == []


def test_every_job_is_gated_or_deliberately_excluded__mutation_adds_orphan_job() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)["orphan-lane"] = {"runs-on": "ubuntu-latest", "steps": []}
    assert _jobs_missing_from_the_gate(mutated) == ["orphan-lane"]


# ---------------------------------------------------------------------------
# (q) posture-toggle browser test: collected by the browser lane (same vacuous-
# green shape as (h)/(h2) — the unit lane skips it without chromium)
# ---------------------------------------------------------------------------

POSTURE_BROWSER_TEST_FILE = "tests/interfaces/web_terminal/test_posture_toggle_browser.py"


def test_posture_toggle_browser_test_runs_in_the_browser_lane(workflow: dict[str, Any]) -> None:
    """The toggle's only end-to-end proof (badge agrees with the store) must be
    collected by a browser-lane step; nowhere else in CI has Chromium installed."""
    assert POSTURE_BROWSER_TEST_FILE in _browser_collectors(workflow)


def test_posture_toggle_browser_test_runs_in_the_browser_lane__mutation_ignores_the_file() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _ignore_in_its_step(mutated, POSTURE_BROWSER_TEST_FILE)
    assert POSTURE_BROWSER_TEST_FILE not in _browser_collectors(mutated)


# ---------------------------------------------------------------------------
# The live virtual-accelerator lanes: every suite in tests/va/e2e/ is named by
# exactly one of them
# ---------------------------------------------------------------------------
#
# The directory's conftest skips every test in it unless
# ``OSPREY_VA_E2E_ENABLE`` is set, so a module here that no lane names is
# collected on every unit cell, green on every unit cell, and has never run a
# line of its own body. The lanes' explicit file lists are therefore checked
# against a glob over the tree rather than against each other: a module added
# to the directory is red here rather than silently never executed.

VA_LIVE_SUITE_DIR = "tests/va/e2e"


def _va_live_suites_on_disk() -> list[str]:
    """Every ``tests/va/e2e/test_*.py``, repo-relative, POSIX-spelled."""
    return sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in (TESTS_ROOT / "va" / "e2e").glob("test_*.py")
        if "__pycache__" not in path.parts
    )


def _va_live_lane_named_files(wf: dict[str, Any], job_name: str) -> list[str]:
    """The pytest file arguments of *job_name*'s run step, one token at a time.

    Split on whitespace rather than searched for as substrings: a substring
    search lets ``test_full_sweep.py`` be satisfied by a file whose name merely
    ends with it.

    A list rather than a set: a file named twice in one lane is a duplicate
    the partition check below must still see.

    A lane split into matrix cells names its files in each cell's ``suites``
    and the run step reads them as ``$SUITES``, bound to ``${{ matrix.suites }}``; the lane's files
    are then every cell's, concatenated, so a file in two cells is a duplicate
    too.
    """
    run = _inline_matrix_env(_find_named_step(wf, job_name, VA_LIVE_LANE_RUN_STEPS[job_name]))[
        "run"
    ]
    if VA_LIVE_MATRIX_SUITES in run:
        cells = " ".join(str(cell["suites"]) for cell in _va_live_cells(wf, job_name))
        run = run.replace(VA_LIVE_MATRIX_SUITES, cells)
    return [token for token in run.split() if token.endswith(".py")]


VA_LIVE_MATRIX_SUITES = "${{ matrix.suites }}"


def _va_live_cells(wf: dict[str, Any], job_name: str = VA_LIVE_JOB) -> list[dict[str, Any]]:
    """The matrix cells of a live lane that runs its suites split across runners."""
    return _cells(_jobs(wf)[job_name])


def _va_live_entries(wf: dict[str, Any]) -> list[dict[str, Any]]:
    """Mutation handle: the VA live job's ``include:`` entries as written, edited in place."""
    return list(_jobs(wf)[VA_LIVE_JOB]["strategy"]["matrix"]["include"])


def _drop_va_live_suite(wf: dict[str, Any], path: str) -> None:
    """Mutation helper: take *path* out of whichever VA live cell names it."""
    for cell in _va_live_entries(wf):
        tokens = str(cell["suites"]).split()
        if path in tokens:
            cell["suites"] = " ".join(t for t in tokens if t != path)
            return
    raise AssertionError(f"no {VA_LIVE_JOB} cell names {path}")


def _va_live_suites_named_by_any_lane(wf: dict[str, Any]) -> list[str]:
    return [f for job in VA_LIVE_LANE_RUN_STEPS for f in _va_live_lane_named_files(wf, job)]


def test_va_live_suite_discovery_has_a_floor() -> None:
    """A glob that finds nothing would make the guards below vacuous rather
    than red. One anchor per lane, so the floor covers all three parts of the
    partition rather than whichever part happens to be largest."""
    found = _va_live_suites_on_disk()
    assert f"{VA_LIVE_SUITE_DIR}/test_target_switch.py" in found, found
    assert f"{VA_LIVE_SUITE_DIR}/test_substrate_parity.py" in found, found
    assert f"{VA_LIVE_SUITE_DIR}/test_bluesky_lanes.py" in found, found


def test_every_live_va_suite_is_named_by_one_lane(workflow: dict[str, Any]) -> None:
    """The covering half of the partition, as one equality rather than two
    containment checks, so it catches both directions at once: a module on
    disk that no lane runs, and a lane naming a path that is not there."""
    named = _va_live_suites_named_by_any_lane(workflow)
    on_disk = _va_live_suites_on_disk()
    unrun = sorted(set(on_disk) - set(named))
    absent = sorted(set(named) - set(on_disk))
    assert sorted(named) == on_disk, (
        f"suites on disk that no live lane runs (the unit lane collects them and skips every "
        f"one, so nothing executes them anywhere): {unrun}; "
        f"paths named by a live lane that do not exist: {absent}"
    )


def test_every_live_va_suite_is_named_by_one_lane__mutation_drops_one_suite() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _drop_va_live_suite(mutated, f"{VA_LIVE_SUITE_DIR}/test_full_sweep.py")
    with pytest.raises(AssertionError):
        test_every_live_va_suite_is_named_by_one_lane(mutated)


def test_no_live_va_suite_is_named_by_two_lanes(workflow: dict[str, Any]) -> None:
    """The disjointness half, and the reason the helper returns a list.

    Naming a module in two lanes is the cheap way to make the covering check
    above pass, and it buys a second container boot and a second copy of every
    assertion for nothing.
    """
    named = _va_live_suites_named_by_any_lane(workflow)
    repeats = sorted({f for f in named if named.count(f) > 1})
    assert sorted(named) == sorted(set(named)), (
        f"suites named by more than one live lane: {repeats}"
    )


def test_no_live_va_suite_is_named_by_two_lanes__mutation_names_a_suite_in_both_lanes() -> None:
    """Both halves fail on this mutation, which is what pins that they are
    genuinely independent rather than one check written twice."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, VA_LIVE_JOB, VA_LIVE_LANE_RUN_STEPS[VA_LIVE_JOB])
    step["run"] = f"{step['run']} {VA_LIVE_SUITE_DIR}/test_target_switch.py\n"
    with pytest.raises(AssertionError):
        test_no_live_va_suite_is_named_by_two_lanes(mutated)
    with pytest.raises(AssertionError):
        test_every_live_va_suite_is_named_by_one_lane(mutated)


# The VA live lane runs its suites split across matrix cells, one runner and
# one image build each, balanced by measured module time. The partition above
# already sees every cell's files (a file in two cells is a duplicate, a file
# in none is unrun); this pins the rest of the split: the run step reads its
# cell's files, every cell runs something, no cell's red cancels another, and
# the real-facility lane runs in exactly one cell.


def test_va_live_cells_split_the_suites_once(workflow: dict[str, Any]) -> None:
    cells = _va_live_cells(workflow)
    groups = [str(cell["group"]) for cell in cells]
    assert len(groups) == len(set(groups)), f"'{VA_LIVE_JOB}' repeats a cell: {groups}"
    per_cell = {str(cell["group"]): str(cell["suites"]).split() for cell in cells}
    for group, files in per_cell.items():
        assert files, f"'{VA_LIVE_JOB}' cell {group!r} runs no suite"
        assert all(f.endswith(".py") for f in files), f"cell {group!r} names {files}"
    seen = [f for files in per_cell.values() for f in files]
    repeats = sorted({f for f in seen if seen.count(f) > 1})
    assert not repeats, f"suites in more than one '{VA_LIVE_JOB}' cell: {repeats}"
    strategy = _jobs(workflow)[VA_LIVE_JOB]["strategy"]
    assert strategy.get("fail-fast") is False, "a red cell must not cancel the other cells"
    run = _inline_matrix_env(
        _find_named_step(workflow, VA_LIVE_JOB, VA_LIVE_LANE_RUN_STEPS[VA_LIVE_JOB])
    )["run"]
    named_in_run = [t for t in run.replace(VA_LIVE_MATRIX_SUITES, "").split() if t.endswith(".py")]
    assert VA_LIVE_MATRIX_SUITES in run and not named_in_run, (
        f"'{VA_LIVE_LANE_RUN_STEPS[VA_LIVE_JOB]}' must run its cell's suites and only them"
    )
    als = [group for group, cell in zip(groups, cells, strict=True) if cell.get("als_lane") is True]
    assert len(als) == 1, f"the real-facility lane must run in exactly one cell; runs in {als}"
    assert _find_named_step(workflow, VA_LIVE_JOB, ALS_LANE_STEP).get("if") == "matrix.als_lane"


def test_va_live_cells_split_the_suites_once__mutation_names_a_suite_in_two_cells() -> None:
    mutated = copy.deepcopy(_load_workflow())
    first, second = _va_live_entries(mutated)[:2]
    second["suites"] = f"{second['suites']} {str(first['suites']).split()[0]}"
    with pytest.raises(AssertionError, match="more than one"):
        test_va_live_cells_split_the_suites_once(mutated)
    with pytest.raises(AssertionError):
        test_no_live_va_suite_is_named_by_two_lanes(mutated)


def test_va_live_cells_split_the_suites_once__mutation_drops_a_cell() -> None:
    """Covered by the partition rather than the split: its files go unrun."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[VA_LIVE_JOB]["strategy"]["matrix"]["include"].pop(0)
    with pytest.raises(AssertionError, match="no live lane runs"):
        test_every_live_va_suite_is_named_by_one_lane(mutated)


def test_va_live_cells_split_the_suites_once__mutation_fails_fast() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[VA_LIVE_JOB]["strategy"]["fail-fast"] = True
    with pytest.raises(AssertionError, match="must not cancel"):
        test_va_live_cells_split_the_suites_once(mutated)


def test_va_live_cells_split_the_suites_once__mutation_names_a_suite_in_the_run_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, VA_LIVE_JOB, VA_LIVE_LANE_RUN_STEPS[VA_LIVE_JOB])
    step["run"] = step["run"].replace("$SUITES", f"$SUITES {CHAIN_BOOT_MODULE}")
    with pytest.raises(AssertionError, match="only them"):
        test_va_live_cells_split_the_suites_once(mutated)


@pytest.mark.parametrize("cells_running_it", [0, 2])
def test_va_live_cells_split_the_suites_once__mutation_moves_the_real_facility_lane(
    cells_running_it: int,
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    for index, cell in enumerate(_va_live_entries(mutated)):
        cell["als_lane"] = index < cells_running_it
    with pytest.raises(AssertionError, match="exactly one cell"):
        test_va_live_cells_split_the_suites_once(mutated)


def test_va_live_cells_split_the_suites_once__mutation_runs_the_real_facility_lane_everywhere() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, VA_LIVE_JOB, ALS_LANE_STEP)["if"]
    with pytest.raises(AssertionError):
        test_va_live_cells_split_the_suites_once(mutated)


# The chain's boot half runs in the lane whose job builds the image it boots.
# The partition above is satisfied by any one lane naming the module, so the
# lane is pinned here by name, with the collection floor the run step's
# comment promises of every module it names.
CHAIN_BOOT_MODULE = f"{VA_LIVE_SUITE_DIR}/test_chain_boot.py"
_COLLECTED_FLOOR_RE = re.compile(r"^MIN_COLLECTED_TESTS = (\d+)$", re.MULTILINE)
_CHAIN_BOOT_FLOOR_GUARD = "assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)"


def test_chain_boot_suite_runs_in_the_va_live_run_step(
    workflow: dict[str, Any] | None = None,
) -> None:
    """The VA live job's run step names the chain's boot module by path."""
    wf = workflow if workflow is not None else _load_workflow()
    assert (REPO_ROOT / CHAIN_BOOT_MODULE).is_file()
    named = _va_live_lane_named_files(wf, VA_LIVE_JOB)
    assert CHAIN_BOOT_MODULE in named, f"'{VA_LIVE_LANE_RUN_STEPS[VA_LIVE_JOB]}' runs {named}"


def _collected_floor_errors(source: str, *, guard: str) -> list[str]:
    """What a module's collection floor is missing, read from its text.

    Read rather than imported: a lane module may resolve its lane at import,
    and the floor is a fact about its source. ``guard`` is the text of the
    module's own assertion of its collection against the floor.
    """
    errors: list[str] = []
    match = _COLLECTED_FLOOR_RE.search(source)
    if match is None or int(match.group(1)) < 1:
        errors.append("declares no positive MIN_COLLECTED_TESTS")
    if guard not in source:
        errors.append("never asserts its collection against MIN_COLLECTED_TESTS")
    return errors


# The chain-boot module's collection floor is pinned in the live-module table, below
# (`test_live_module_carries_its_collection_floor[chain-boot]`).


# The measurement tools' live proofs run in the same lane as the chain: the
# guarded runs of `pyaml_measure` and check B. Each is pinned to the run step by
# path and carries the collection floor the step's comment promises.
MEASUREMENT_MODULES = (
    f"{VA_LIVE_SUITE_DIR}/test_pyaml_measure_guarded.py",
    f"{VA_LIVE_SUITE_DIR}/test_check_b_served.py",
)


@pytest.mark.parametrize("module", MEASUREMENT_MODULES)
def test_each_measurement_suite_runs_in_the_va_live_run_step(
    module: str, workflow: dict[str, Any]
) -> None:
    assert (REPO_ROOT / module).is_file()
    named = _va_live_lane_named_files(workflow, VA_LIVE_JOB)
    assert module in named, f"'{VA_LIVE_LANE_RUN_STEPS[VA_LIVE_JOB]}' runs {named}"


@pytest.mark.parametrize("module", MEASUREMENT_MODULES)
def test_each_measurement_suite_runs_in_the_va_live_run_step__mutation_drops_it(
    module: str,
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    _drop_va_live_suite(mutated, module)
    with pytest.raises(AssertionError):
        test_each_measurement_suite_runs_in_the_va_live_run_step(module, mutated)


@pytest.mark.parametrize("module", MEASUREMENT_MODULES)
def test_each_measurement_module_carries_its_collection_floor(module: str) -> None:
    source = (REPO_ROOT / module).read_text(encoding="utf-8")
    assert _collected_floor_errors(source, guard=_CHAIN_BOOT_FLOOR_GUARD) == []


@pytest.mark.parametrize("job_name", sorted(VA_LIVE_LANE_RUN_STEPS))
def test_live_va_lane_enables_the_directory_flag(
    job_name: str, workflow: dict[str, Any] | None = None
) -> None:
    """Without the flag the directory conftest skips every test the lane
    names, and the lane goes green having built an image and measured nothing.

    The value is compared as a string because YAML would otherwise parse a
    bare ``1`` to an integer the shell never sees as the flag's expected
    value.
    """
    wf = workflow if workflow is not None else _load_workflow()
    step = _find_named_step(wf, job_name, VA_LIVE_LANE_RUN_STEPS[job_name])
    value = step.get("env", {}).get(VA_E2E_ENABLE_FLAG)
    assert value == "1", (
        f"{job_name}: the run step must set {VA_E2E_ENABLE_FLAG} to the string '1'; got {value!r}"
    )


@pytest.mark.parametrize("job_name", sorted(VA_LIVE_LANE_RUN_STEPS))
def test_live_va_lane_enables_the_directory_flag__mutation_drops_the_flag(job_name: str) -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, job_name, VA_LIVE_LANE_RUN_STEPS[job_name])
    del step["env"][VA_E2E_ENABLE_FLAG]
    with pytest.raises(AssertionError):
        test_live_va_lane_enables_the_directory_flag(job_name, mutated)


# ---------------------------------------------------------------------------
# The real-facility lane, on the committed NSLS-II stand-in
# ---------------------------------------------------------------------------
#
# The real-facility lane installs an export that never enters the repository,
# so in CI it runs over a committed stand-in tree: the same import, build and
# boot, on the VA live job's image. It is a step of its own rather than a path
# in the run step above, because that step's suites are the tests/va/e2e
# partition and this module is not one of them. Without its variable the
# module skips by design, so its step loads the same no-skips gate (NO_SKIPS_GATED).

ALS_LANE_STEP = "Run the real-facility lane on the NSLS-II stand-in"
ALS_LANE_MODULE = "tests/cli/test_als_lane.py"
ALS_STAND_IN_ENV = "OSPREY_ALS_LANE_STAND_IN"
ALS_STAND_IN = "tests/fixtures/mml/nsls2"
_ALS_LANE_FLOOR_GUARD = "len(collected) >= MIN_COLLECTED_TESTS"


def test_als_lane_runs_on_the_stand_in_in_the_va_live_job(
    workflow: dict[str, Any] | None = None,
) -> None:
    """The step exists, runs the lane module alone, and names the committed stand-in."""
    wf = workflow if workflow is not None else _load_workflow()
    step = _find_named_step(wf, VA_LIVE_JOB, ALS_LANE_STEP)
    named = [token for token in step["run"].split() if token.endswith(".py")]
    assert named == [ALS_LANE_MODULE], f"'{ALS_LANE_STEP}' runs {named}"
    assert "uv run pytest" in step["run"], step["run"]
    value = step.get("env", {}).get(ALS_STAND_IN_ENV)
    assert value == ALS_STAND_IN, f"'{ALS_LANE_STEP}' sets {ALS_STAND_IN_ENV} to {value!r}"
    assert (REPO_ROOT / ALS_STAND_IN / "imported" / "mml" / "mapping.yaml").is_file()

    names = _step_names(wf, VA_LIVE_JOB)
    image = names.index(next(n for n in names if n.startswith("Build the virtual accelerator")))
    assert names.index(ALS_LANE_STEP) > image, "the lane boots the image this job builds"


def test_als_lane_runs_on_the_stand_in__mutation_drops_the_variable() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, VA_LIVE_JOB, ALS_LANE_STEP)["env"][ALS_STAND_IN_ENV]
    with pytest.raises(AssertionError):
        test_als_lane_runs_on_the_stand_in_in_the_va_live_job(mutated)


def test_als_lane_runs_on_the_stand_in__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[VA_LIVE_JOB]
    job["steps"] = [s for s in job["steps"] if s.get("name") != ALS_LANE_STEP]
    with pytest.raises(AssertionError):
        test_als_lane_runs_on_the_stand_in_in_the_va_live_job(mutated)


#: The live modules that carry a collection floor, each with its own guard text.
_FLOORED_LIVE_MODULES = [
    pytest.param(CHAIN_BOOT_MODULE, _CHAIN_BOOT_FLOOR_GUARD, id="chain-boot"),
    pytest.param(ALS_LANE_MODULE, _ALS_LANE_FLOOR_GUARD, id="als-lane"),
]


@pytest.mark.parametrize(("module", "guard"), _FLOORED_LIVE_MODULES)
def test_live_module_carries_its_collection_floor(module: str, guard: str) -> None:
    source = (REPO_ROOT / module).read_text(encoding="utf-8")
    assert _collected_floor_errors(source, guard=guard) == []


@pytest.mark.parametrize(("module", "guard"), _FLOORED_LIVE_MODULES)
def test_live_module_carries_its_collection_floor__mutation_drops_the_floor(
    module: str, guard: str
) -> None:
    source = (REPO_ROOT / module).read_text(encoding="utf-8")
    assert _collected_floor_errors(_COLLECTED_FLOOR_RE.sub("", source), guard=guard)
    assert _collected_floor_errors(source.replace(guard, "collected"), guard=guard)


#: Minutes the VA live job keeps for everything outside its two pytest steps:
#: checkout, uv sync, the image build (a few minutes on a runner) and the
#: capture step that must run after a step times out.
VA_LIVE_OUTSIDE_STEPS_MINUTES = 10


def _va_live_facility_cells(wf: dict[str, Any]) -> list[dict[str, Any]]:
    """The VA live cells that run the real-facility step too, each as the job it runs."""
    return [
        job
        for job in (_expand_cell(_jobs(wf)[VA_LIVE_JOB], c) for c in _cells(_jobs(wf)[VA_LIVE_JOB]))
        if any(step.get("name") == ALS_LANE_STEP for step in job["steps"])
    ]


def _facility_cell_entry(wf: dict[str, Any]) -> dict[str, Any]:
    return next(cell for cell in _va_live_entries(wf) if cell.get("als_lane") is True)


def test_va_live_step_caps_leave_the_job_room_for_the_build_and_the_capture(
    workflow: dict[str, Any] | None = None,
) -> None:
    """In a cell with two pytest steps, both caps plus the outside budget fit under the job cap.

    Such a cell has two heavy steps, so the generic one-heavy-step check passes it
    by. A step that hangs must fail by its own cap, with the image build
    already spent and the capture step still to run.
    """
    wf = workflow if workflow is not None else _load_workflow()
    cells = _va_live_facility_cells(wf)
    assert cells, f"no {VA_LIVE_JOB} cell runs '{ALS_LANE_STEP}'"
    for job in cells:
        job_cap = job["timeout-minutes"]
        steps = {step.get("name"): step for step in job["steps"]}
        run_step = steps[VA_LIVE_LANE_RUN_STEPS[VA_LIVE_JOB]]
        run_cap = run_step.get("timeout-minutes")
        als_cap = steps[ALS_LANE_STEP].get("timeout-minutes")
        assert isinstance(run_cap, int), (
            f"'{run_step['name']}' has no int timeout-minutes: {run_cap!r}"
        )
        assert isinstance(als_cap, int), (
            f"'{ALS_LANE_STEP}' has no int timeout-minutes: {als_cap!r}"
        )
        assert run_cap + als_cap + VA_LIVE_OUTSIDE_STEPS_MINUTES <= job_cap, (
            f"run step {run_cap} + real-facility step {als_cap} + outside "
            f"{VA_LIVE_OUTSIDE_STEPS_MINUTES} exceeds the job cap {job_cap}"
        )


def test_va_live_step_caps_leave_the_job_room__mutation_drops_the_real_facility_step_cap() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, VA_LIVE_JOB, ALS_LANE_STEP)["timeout-minutes"]
    with pytest.raises(AssertionError):
        test_va_live_step_caps_leave_the_job_room_for_the_build_and_the_capture(mutated)


def test_va_live_step_caps_leave_the_job_room__mutation_raises_the_run_step_to_the_job_cap() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    cell = _facility_cell_entry(mutated)
    cell["step_timeout"] = cell["timeout"]
    with pytest.raises(AssertionError):
        test_va_live_step_caps_leave_the_job_room_for_the_build_and_the_capture(mutated)


def test_va_live_step_caps_leave_the_job_room__mutation_lowers_the_job_to_the_two_steps() -> None:
    mutated = copy.deepcopy(_load_workflow())
    als_step = _find_named_step(mutated, VA_LIVE_JOB, ALS_LANE_STEP)
    cell = _facility_cell_entry(mutated)
    cell["timeout"] = int(cell["step_timeout"]) + als_step["timeout-minutes"]
    with pytest.raises(AssertionError):
        test_va_live_step_caps_leave_the_job_room_for_the_build_and_the_capture(mutated)


# ---------------------------------------------------------------------------
# The virtual accelerator image: one recipe, four lanes
# ---------------------------------------------------------------------------
#
# Four lanes boot a container of this image, and Actions jobs are isolated, so
# each of them builds one. What they share is the recipe and the layer cache,
# and every way of breaking that sharing is silent: a lane building under a
# different tag boots nothing and fails somewhere else, a lane whose cache key
# diverges pays for a second copy of identical layers, and a build that never
# rotates its export directory saves back the layers it restored instead of
# the ones it produced. None of the three reds a job on its own.
#
# Two more pieces sit either side of the recipe. The builder is the action's,
# and is the job's default afterwards, so a lane's own later build inherits
# it; the removal cannot be the action's at all, because a composite action
# has no post hook, so each lane calls a second action and says which of its
# own builds that call has to cover.


def _module_constant(path: Path, name: str) -> str:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return str(ast.literal_eval(node.value))
    raise AssertionError(f"{path} has no module-level `{name}` assignment")


def _action_step_scripts(source: str) -> list[dict[str, Any]]:
    loaded = yaml.safe_load(source)
    assert isinstance(loaded, dict), "the action parsed to no mapping"
    return list(loaded["runs"]["steps"])


def _tag_the_build_action_builds(source: str) -> str:
    """The word after the sole ``--tag`` in the build action's step scripts."""
    steps = _action_step_scripts(source)
    build = _sole_step_whose_script(steps, "--tag ", "builds the image under a `--tag`")
    tags = re.findall(r"--tag\s+(\S+)", str(steps[build]["run"]))
    assert len(tags) == 1, f"expected one `--tag <word>` in the build step; found {tags}"
    return tags[0]


def _tag_the_remove_action_removes(source: str) -> str:
    """The one fixed word of the removal loop, ahead of the caller's extra tags."""
    script = "\n".join(str(step.get("run", "")) for step in _action_step_scripts(source))
    loops = re.findall(r"^\s*for tag in (.*) \$EXTRA_TAGS; do$", script, flags=re.MULTILINE)
    assert len(loops) == 1, f"expected one `for tag in <tag> $EXTRA_TAGS; do` line; found {loops}"
    words = loops[0].split()
    assert len(words) == 1, f"the loop removes exactly one fixed tag; found {words}"
    return words[0]


def _tag_the_developer_builder_defaults_to(source: str) -> str:
    """The literal of the script's sole top-level ``IMAGE="<tag>"`` line."""
    tags = re.findall(r'^IMAGE="([^"$]+)"$', source, flags=re.MULTILINE)
    assert len(tags) == 1, f'expected one top-level `IMAGE="<tag>"` line; found {tags}'
    return tags[0]


VA_IMAGE_ACTION = "./.github/actions/build-virtual-accelerator-image"
VA_IMAGE_ACTION_YML = (
    REPO_ROOT / ".github" / "actions" / "build-virtual-accelerator-image" / "action.yml"
)
VA_REMOVE_ACTION = "./.github/actions/remove-virtual-accelerator-images"
VA_REMOVE_ACTION_YML = (
    REPO_ROOT / ".github" / "actions" / "remove-virtual-accelerator-images" / "action.yml"
)
BENCH_IOC_ACTION = "./.github/actions/build-bench-ioc-image"
BENCH_IOC_ACTION_YML = REPO_ROOT / ".github" / "actions" / "build-bench-ioc-image" / "action.yml"
#: The image's tag in the registry layer cache, beside the deploy recipes' keys.
BENCH_IOC_CACHE_KEY = "bench-ioc"
BENCH_IOC_CONTAINERFILE = "docker/bench-ioc/Containerfile"
#: The tag the bench fixture starts, read from source like ``VA_IMAGE_TAG``.
BENCH_IOC_TAG = _module_constant(REPO_ROOT / "tests" / "fixtures" / "bench_ioc.py", "IMAGE")
#: Matched as a prefix, so a version bump of the setup action does not have
#: to be made here as well.
BUILDX_ACTION = "docker/setup-buildx-action@"
#: The image's tag in the registry layer cache, beside the deploy recipes' keys.
VA_CACHE_KEY = "va-full"
#: The fixture constant the built tag has to agree with, and the tag itself,
#: read from source rather than restated, for the reason the xdist pairing is
#: read from source.
VA_E2E_IMAGE_OWNER = REPO_ROOT / "tests" / "va" / "e2e" / "_image.py"
VA_E2E_IMAGE_CONSTANT = "DEFAULT_IMAGE"
VA_IMAGE_TAG = _module_constant(VA_E2E_IMAGE_OWNER, VA_E2E_IMAGE_CONSTANT)
#: The developer build that ``IMAGE_REMEDY`` in the owner module names.
VA_BUILD_SCRIPT = REPO_ROOT / "scripts" / "va" / "build_and_boot_check.sh"
#: Every file outside Python that builds or removes the image, and how its tag
#: is read from its own source text.
VA_TAG_SITES: dict[str, tuple[Path, Callable[[str], str]]] = {
    "build-action": (VA_IMAGE_ACTION_YML, _tag_the_build_action_builds),
    "remove-action": (VA_REMOVE_ACTION_YML, _tag_the_remove_action_removes),
    "build-script": (VA_BUILD_SCRIPT, _tag_the_developer_builder_defaults_to),
}


def _load_action_yml(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text())
    assert loaded is not None, f"{path} parsed to None"
    return loaded


def _load_va_image_action() -> dict[str, Any]:
    return _load_action_yml(VA_IMAGE_ACTION_YML)


def _load_va_remove_action() -> dict[str, Any]:
    return _load_action_yml(VA_REMOVE_ACTION_YML)


@pytest.fixture()
def va_image_action() -> dict[str, Any]:
    return _load_va_image_action()


@pytest.fixture()
def va_remove_action() -> dict[str, Any]:
    return _load_va_remove_action()


def _va_image_jobs(wf: dict[str, Any]) -> set[str]:
    """Jobs with business in this image, derived rather than listed.

    Derived for the reason the diagnostics set is: a hand-kept list is what
    the next lane forgets to join. A job cannot inherit this image from
    another job, so naming it, building it and removing it are one
    requirement. Calling either shared action counts as naming it — a lane
    that calls both mentions the tag nowhere in its own body, because
    ``yaml.safe_load`` has already dropped the comments that do.
    """
    return {
        name
        for name, job in _jobs(wf).items()
        if any(
            needle in json.dumps(job)
            for needle in (VA_IMAGE_TAG, VA_IMAGE_ACTION, VA_REMOVE_ACTION)
        )
    }


def _sole_step_whose_script(steps: list[dict[str, Any]], needle: str, what: str) -> int:
    found = [i for i, step in enumerate(steps) if needle in str(step.get("run", ""))]
    assert len(found) == 1, f"expected exactly one step that {what}; found {len(found)}"
    return found[0]


def _steps_using(wf: dict[str, Any], job_name: str, action: str) -> list[int]:
    steps = _jobs(wf)[job_name]["steps"]
    return [i for i, step in enumerate(steps) if step.get("uses") == action]


def _va_action_steps(wf: dict[str, Any], job_name: str) -> list[int]:
    return _steps_using(wf, job_name, VA_IMAGE_ACTION)


def _step_scripts(step: dict[str, Any]) -> list[str]:
    """What a step runs: its own ``run:``, or the ``run:`` steps of the local
    composite action it calls, which is where a shared build's command lives."""
    uses = str(step.get("uses", ""))
    if uses.startswith("./.github/actions/"):
        action = _load_action_yml(REPO_ROOT / uses.removeprefix("./") / "action.yml")
        return [str(inner.get("run", "")) for inner in action["runs"]["steps"]]
    return [str(step.get("run", ""))]


def test_every_virtual_accelerator_lane_builds_through_the_shared_action(
    workflow: dict[str, Any],
) -> None:
    """Every lane that needs this image gets it from the one shared recipe.

    At the baseline the lanes are ``target-switch-agentic-e2e`` and
    ``va-live-e2e`` (whose cells include the target switch), with main's
    ``deploy-cache-warmup`` building the same recipe to write its layers. The
    set is derived rather than listed: another job joins it by naming the
    image, not by being added here.
    """
    wrong = {
        name: len(_va_action_steps(workflow, name)) for name in sorted(_va_image_jobs(workflow))
    }
    wrong = {name: count for name, count in wrong.items() if count != 1}
    assert wrong == {}, (
        f"these jobs name {VA_IMAGE_TAG} but do not build it through the shared action "
        f"exactly once: {wrong}. Add `uses: {VA_IMAGE_ACTION}`."
    )
    overridden = sorted(
        name
        for name in _va_image_jobs(workflow)
        for index in _va_action_steps(workflow, name)
        if "with" in _jobs(workflow)[name]["steps"][index]
    )
    assert overridden == [], (
        f"the action declares no inputs, so a `with:` at the call sites in {overridden} is a "
        f"lane asking for a different image than its siblings build."
    )


def test_every_virtual_accelerator_lane_builds_through_the_shared_action__mutation_drops_the_action_from_a_lane() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[VA_LIVE_JOB]["steps"]
    # The job still names the tag in its cleanup step, so it stays in the set.
    del steps[_va_action_steps(mutated, VA_LIVE_JOB)[0]]
    with pytest.raises(AssertionError):
        test_every_virtual_accelerator_lane_builds_through_the_shared_action(mutated)


def test_every_virtual_accelerator_lane_builds_through_the_shared_action__mutation_overrides_the_tag_at_a_call_site() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[TARGET_SWITCH_AGENTIC_JOB]["steps"]
    steps[_va_action_steps(mutated, TARGET_SWITCH_AGENTIC_JOB)[0]]["with"] = {
        "tag": "osprey-va-full:experiment"
    }
    with pytest.raises(AssertionError):
        test_every_virtual_accelerator_lane_builds_through_the_shared_action(mutated)


def _cache_flags_an_action_build_passes(
    script: str, key: str, environ: dict[str, str]
) -> list[str]:
    """The layer-cache flags an image action's build step computes under *environ*.

    Runs the step's own flag helper, the one ``python -c`` that names *key*,
    under this interpreter, so what is asserted is what the step would hand
    ``docker buildx build`` and not a restatement of it.
    """
    helpers = [
        code for code in re.findall(r"uv run python -c '([^']+)'", script) if "build_cache" in code
    ]
    assert len(helpers) == 1, f"expected one layer-cache flag helper in the step; found {helpers}"
    assert f'build_cache_args("docker", "{key}")' in helpers[0], (
        f"the build no longer reads the registry cache under the key {key!r}: {helpers[0]}"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("OSPREY_BUILD_CACHE_")}
    done = subprocess.run(
        [sys.executable, "-c", helpers[0]],
        env=env | environ,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    # As the step reads it: `$(...)` drops the trailing newline, and an empty result adds no flag.
    flags = done.stdout.rstrip("\n")
    return flags.split("\n") if flags else []


def _assert_an_image_action_caches_through_the_registry(
    action: dict[str, Any], tag: str, key: str
) -> str:
    """The shape both image actions share; returns the build step's script."""
    assert action["runs"]["using"] == "composite"
    steps = action["runs"]["steps"]

    unshelled = [
        step.get("name") for step in steps if "run" in step and step.get("shell") != "bash"
    ]
    assert unshelled == [], (
        f"every `run:` step of a composite action needs `shell: bash`; {unshelled} lack it, "
        f"which is a workflow-parse error at the moment a lane calls the action."
    )
    assert "inputs" not in action, (
        "the action takes no inputs: what it reads and writes is the job's environment's to say"
    )

    actions_cache = [
        step.get("name") for step in steps if str(step.get("uses", "")).startswith("actions/cache")
    ]
    assert actions_cache == [], (
        f"the layers live in the registry cache main writes; an Actions cache entry saved by a "
        f"pull request is readable by that pull request alone: {actions_cache}"
    )

    build = _sole_step_whose_script(steps, f"--tag {tag}", f"builds {tag}")
    script = steps[build]["run"]
    assert "type=local" not in script, "the build still names a local cache directory"
    assert "--load" in script, f"the lanes run {tag} from the job's image store"
    assert '"${cache_flags[@]}"' in script, "the build no longer passes the layer-cache flags"
    assert 'flags="$(uv run python -c' in script, (
        "the flag helper runs in an assignment, where its failure stops the step"
    )

    source = f"type=registry,ref=registry.example/cache:{key}"
    sink = f"{source},mode=max"
    spec = "type=registry,ref=registry.example/cache:{key}"
    # A job that names no cache builds cold; a lane reads; main's warm-up reads and writes.
    assert _cache_flags_an_action_build_passes(script, key, {}) == []
    assert _cache_flags_an_action_build_passes(script, key, {"OSPREY_BUILD_CACHE_FROM": spec}) == [
        "--cache-from",
        source,
    ]
    assert _cache_flags_an_action_build_passes(
        script,
        key,
        {"OSPREY_BUILD_CACHE_FROM": spec, "OSPREY_BUILD_CACHE_TO": f"{spec},mode=max"},
    ) == ["--cache-from", source, "--cache-to", sink]
    return script


def test_the_shared_action_builds_the_tag_through_the_registry_cache(
    va_image_action: dict[str, Any],
) -> None:
    """The recipe itself, pinned where its quiet failure lives.

    A build that lost its cache flags stays green and costs a full build on
    every run that follows. The flags are the job's environment's, read through
    ``osprey.deployment.build_cache`` as every ``osprey up`` build reads them:
    a lane names the source and reads main's layers, and only the warm-up on
    main names a sink.
    """
    _assert_an_image_action_caches_through_the_registry(va_image_action, VA_IMAGE_TAG, VA_CACHE_KEY)


def test_the_shared_action_builds_the_tag_through_the_registry_cache__mutation_restores_an_actions_cache() -> (
    None
):
    """The arrangement this replaced: an entry no other pull request can read."""
    mutated = copy.deepcopy(_load_va_image_action())
    mutated["runs"]["steps"].insert(
        1, {"name": "Cache the layers", "uses": "actions/cache/restore@v6", "with": {"path": "/x"}}
    )
    with pytest.raises(AssertionError, match="that pull request alone"):
        test_the_shared_action_builds_the_tag_through_the_registry_cache(mutated)


def test_the_shared_action_builds_the_tag_through_the_registry_cache__mutation_drops_the_flags() -> (
    None
):
    mutated = copy.deepcopy(_load_va_image_action())
    steps = mutated["runs"]["steps"]
    build = _sole_step_whose_script(steps, f"--tag {VA_IMAGE_TAG}", "builds the image")
    steps[build]["run"] = steps[build]["run"].replace('"${cache_flags[@]}" \\\n', "")
    with pytest.raises(AssertionError, match="no longer passes the layer-cache flags"):
        test_the_shared_action_builds_the_tag_through_the_registry_cache(mutated)


def test_the_shared_action_builds_the_tag_through_the_registry_cache__mutation_changes_the_built_tag() -> (
    None
):
    mutated = copy.deepcopy(_load_va_image_action())
    steps = mutated["runs"]["steps"]
    build = _sole_step_whose_script(steps, f"--tag {VA_IMAGE_TAG}", "builds the image")
    steps[build]["run"] = steps[build]["run"].replace(VA_IMAGE_TAG, "osprey-va-full:experiment")
    with pytest.raises(AssertionError):
        test_the_shared_action_builds_the_tag_through_the_registry_cache(mutated)


def test_the_shared_action_builds_the_tag_through_the_registry_cache__mutation_reads_another_recipes_key() -> (
    None
):
    """Under the project image's key the build would read layers it cannot use
    and, on main, overwrite the ones the deploy lanes can."""
    mutated = copy.deepcopy(_load_va_image_action())
    steps = mutated["runs"]["steps"]
    build = _sole_step_whose_script(steps, f"--tag {VA_IMAGE_TAG}", "builds the image")
    steps[build]["run"] = steps[build]["run"].replace(f'"{VA_CACHE_KEY}"', '"project"')
    with pytest.raises(AssertionError, match="under the key"):
        test_the_shared_action_builds_the_tag_through_the_registry_cache(mutated)


def test_the_shared_action_sets_up_the_builder_before_it_builds(
    va_image_action: dict[str, Any],
) -> None:
    """The builder is a precondition of the build, not a companion to it.

    Where main writes the registry cache, ``--cache-to`` needs a builder that
    can export one, and the classic image store's own builder errors rather
    than skipping the export — so the setup is a precondition of the build, and
    a setup placed after it is no setup at all.
    """
    steps = va_image_action["runs"]["steps"]
    setup = [i for i, step in enumerate(steps) if BUILDX_ACTION in str(step.get("uses", ""))]
    assert len(setup) == 1, (
        f"expected exactly one `{BUILDX_ACTION}` step in the action; found {len(setup)}"
    )
    build = _sole_step_whose_script(steps, f"--tag {VA_IMAGE_TAG}", f"builds {VA_IMAGE_TAG}")
    assert setup[0] < build, (
        f"the builder setup is a precondition of the build, not a companion to it: it sits at "
        f"index {setup[0]} and the build at index {build}, and a `--cache-to` against the "
        f"classic image store's builder errors rather than skipping the export."
    )


def test_the_shared_action_sets_up_the_builder_before_it_builds__mutation_drops_the_builder_setup() -> (
    None
):
    mutated = copy.deepcopy(_load_va_image_action())
    steps = mutated["runs"]["steps"]
    steps.pop(next(i for i, step in enumerate(steps) if BUILDX_ACTION in str(step.get("uses", ""))))
    with pytest.raises(AssertionError):
        test_the_shared_action_sets_up_the_builder_before_it_builds(mutated)


def test_the_shared_action_sets_up_the_builder_before_it_builds__mutation_sets_the_builder_up_after_the_build() -> (
    None
):
    mutated = copy.deepcopy(_load_va_image_action())
    steps = mutated["runs"]["steps"]
    setup = next(i for i, step in enumerate(steps) if BUILDX_ACTION in str(step.get("uses", "")))
    steps.append(steps.pop(setup))
    with pytest.raises(AssertionError):
        test_the_shared_action_sets_up_the_builder_before_it_builds(mutated)


def test_no_virtual_accelerator_lane_sets_up_its_own_builder(workflow: dict[str, Any]) -> None:
    """The builder these lanes build on is the action's, and only the action's.

    The set is derived, so this constrains only the lanes that use this image:
    ``qmd-sidecar-e2e`` builds a different image, never calls the action and
    gets its builder from its own shared action.
    """
    own = {}
    for name in sorted(_va_image_jobs(workflow)):
        setups = [
            step.get("name")
            for step in _jobs(workflow)[name]["steps"]
            if BUILDX_ACTION in str(step.get("uses", ""))
        ]
        if setups:
            own[name] = setups
    assert own == {}, (
        f"the action sets up the builder these lanes build on, so a lane that sets up its own "
        f"creates a second BuildKit container and hands its later builds a builder the "
        f"action's cache was not exported through: {own}"
    )


def test_no_virtual_accelerator_lane_sets_up_its_own_builder__mutation_gives_a_lane_its_own_builder() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[VA_LIVE_JOB]["steps"].append(
        {"name": "Set up Docker Buildx", "uses": "docker/setup-buildx-action@v3"}
    )
    with pytest.raises(AssertionError):
        test_no_virtual_accelerator_lane_sets_up_its_own_builder(mutated)


def test_every_lane_builds_after_the_shared_builder(workflow: dict[str, Any]) -> None:
    """A lane's own later build runs on the builder the action set up.

    These lanes have no builder of their own, so the one their bench IOC build
    runs on is the action's; a build placed before the action call gets the
    default docker driver, not the one the cached layers were written through.
    """
    early = {}
    for name in sorted(_va_image_jobs(workflow)):
        steps = _jobs(workflow)[name]["steps"]
        action = _va_action_steps(workflow, name)
        if not action:
            continue
        builds = [
            i
            for i, step in enumerate(steps)
            if any("docker buildx build" in script for script in _step_scripts(step))
        ]
        too_early = [i for i in builds if i < action[0]]
        if too_early:
            early[name] = too_early
    assert early == {}, (
        f"these lanes build before the action that sets the builder up, so the build gets the "
        f"default docker driver, not the one the cached layers were written through: {early}"
    )


def test_every_lane_builds_after_the_shared_builder__mutation_moves_a_bench_build_before_the_action() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[VA_LIVE_JOB]["steps"]
    steps.insert(0, steps.pop(_steps_using(mutated, VA_LIVE_JOB, BENCH_IOC_ACTION)[0]))
    with pytest.raises(AssertionError):
        test_every_lane_builds_after_the_shared_builder(mutated)


def _bench_ioc_jobs(wf: dict[str, Any]) -> set[str]:
    """Jobs with business in the bench IOC image: they name its tag (the
    switch lanes pass it to the shared removal) or call its build action."""
    return {
        name
        for name, job in _jobs(wf).items()
        if any(needle in json.dumps(job) for needle in (BENCH_IOC_TAG, BENCH_IOC_ACTION))
    }


def test_every_bench_ioc_lane_builds_through_the_shared_action(workflow: dict[str, Any]) -> None:
    """One recipe for the bench IOC image, as for the virtual accelerator's.

    The two switch lanes used to carry their own copies of the build steps,
    and the copies' comments had already drifted apart. A lane that names the
    image calls the action once, and no job spells the build itself.
    """
    lanes = _bench_ioc_jobs(workflow)
    # The switch cell runs in the VA live job, so that job is the one naming the image.
    assert {VA_LIVE_JOB, TARGET_SWITCH_AGENTIC_JOB} <= lanes, (
        f"both switch lanes run against {BENCH_IOC_TAG}; the derived set is {sorted(lanes)}"
    )
    wrong = {
        name: count
        for name in sorted(lanes)
        if (count := len(_steps_using(workflow, name, BENCH_IOC_ACTION))) != 1
    }
    assert wrong == {}, (
        f"these jobs name {BENCH_IOC_TAG} but do not build it through the shared action "
        f"exactly once: {wrong}. Add `uses: {BENCH_IOC_ACTION}`."
    )
    inline = sorted(
        f"{name}: {step.get('name')}"
        for name, job in _jobs(workflow).items()
        for step in job.get("steps", [])
        if BENCH_IOC_CONTAINERFILE in str(step.get("run", ""))
    )
    assert inline == [], f"these steps build {BENCH_IOC_TAG} inline: {inline}"


def test_every_bench_ioc_lane_builds_through_the_shared_action__mutation_inlines_the_steps() -> (
    None
):
    """The drift this action removed: one lane spells the steps out again."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[TARGET_SWITCH_AGENTIC_JOB]["steps"]
    call = _steps_using(mutated, TARGET_SWITCH_AGENTIC_JOB, BENCH_IOC_ACTION)[0]
    inlined = [
        {key: value for key, value in step.items() if key != "shell"}
        for step in _load_action_yml(BENCH_IOC_ACTION_YML)["runs"]["steps"]
    ]
    steps[call : call + 1] = inlined
    with pytest.raises(AssertionError):
        test_every_bench_ioc_lane_builds_through_the_shared_action(mutated)


@pytest.fixture()
def bench_ioc_action() -> dict[str, Any]:
    return _load_action_yml(BENCH_IOC_ACTION_YML)


def test_the_bench_ioc_action_builds_the_tag_through_the_registry_cache(
    bench_ioc_action: dict[str, Any],
) -> None:
    """The recipe, pinned where its quiet failures live, as the virtual
    accelerator action's is. It sets up no builder: it builds on the one that
    action leaves as the job's default."""
    steps = bench_ioc_action["runs"]["steps"]
    setups = [step.get("name") for step in steps if BUILDX_ACTION in str(step.get("uses", ""))]
    assert setups == [], f"the action builds on the caller's builder; it sets up its own: {setups}"
    script = _assert_an_image_action_caches_through_the_registry(
        bench_ioc_action, BENCH_IOC_TAG, BENCH_IOC_CACHE_KEY
    )
    assert f"-f {BENCH_IOC_CONTAINERFILE}" in script


def test_the_bench_ioc_action_builds_the_tag_through_the_registry_cache__mutation_shares_the_va_key() -> (
    None
):
    """One tag for two recipes: each warm-up export would replace the other's layers."""
    mutated = copy.deepcopy(_load_action_yml(BENCH_IOC_ACTION_YML))
    steps = mutated["runs"]["steps"]
    build = _sole_step_whose_script(steps, f"--tag {BENCH_IOC_TAG}", "builds the image")
    steps[build]["run"] = steps[build]["run"].replace(
        f'"{BENCH_IOC_CACHE_KEY}"', f'"{VA_CACHE_KEY}"'
    )
    with pytest.raises(AssertionError, match="under the key"):
        test_the_bench_ioc_action_builds_the_tag_through_the_registry_cache(mutated)


def test_the_bench_ioc_action_builds_the_tag_through_the_registry_cache__mutation_sets_up_a_builder() -> (
    None
):
    mutated = copy.deepcopy(_load_action_yml(BENCH_IOC_ACTION_YML))
    mutated["runs"]["steps"].insert(
        0, {"name": "Set up Docker Buildx", "uses": "docker/setup-buildx-action@v3"}
    )
    with pytest.raises(AssertionError, match="caller's builder"):
        test_the_bench_ioc_action_builds_the_tag_through_the_registry_cache(mutated)


@pytest.mark.parametrize("site", sorted(VA_TAG_SITES))
def test_every_image_site_names_the_tag_the_live_fixtures_boot(
    site: str, source: str | None = None
) -> None:
    """A pairing, not a second copy of a string.

    ``tests/va/e2e/_image.py`` assigns ``DEFAULT_IMAGE`` as a literal, and
    every module that boots the image boots it unless ``OSPREY_VA_E2E_IMAGE``
    names another, which nothing in CI sets. The build action, the removal
    action and the developer build script each name that tag in their own
    language, so a tag that drifts on any side leaves lanes building an image
    nothing starts, removing one nobody built, or a developer reproducing a
    lane against the wrong image. Each is read from source, as this module's
    other pins read theirs, and a site that stops naming a tag fails too.
    """
    path, read = VA_TAG_SITES[site]
    text = path.read_text(encoding="utf-8") if source is None else source
    image = _module_constant(VA_E2E_IMAGE_OWNER, VA_E2E_IMAGE_CONSTANT)
    tag = read(text)
    assert tag == image, (
        f"{path.relative_to(REPO_ROOT)} names {tag!r}, but the live fixtures boot "
        f"`{VA_E2E_IMAGE_CONSTANT}` = {image!r} from tests/va/e2e/_image.py."
    )


@pytest.mark.parametrize("site", sorted(VA_TAG_SITES))
def test_every_image_site_names_the_tag_the_live_fixtures_boot__mutation_names_a_tag_no_fixture_boots(
    site: str,
) -> None:
    path, _ = VA_TAG_SITES[site]
    mutated = path.read_text(encoding="utf-8").replace(VA_IMAGE_TAG, "osprey-va-full:experiment")
    with pytest.raises(AssertionError):
        test_every_image_site_names_the_tag_the_live_fixtures_boot(site, mutated)


@pytest.mark.parametrize("site", sorted(VA_TAG_SITES))
def test_every_image_site_names_the_tag_the_live_fixtures_boot__mutation_names_no_tag(
    site: str,
) -> None:
    path, _ = VA_TAG_SITES[site]
    mutated = "\n".join(
        line for line in path.read_text(encoding="utf-8").splitlines() if VA_IMAGE_TAG not in line
    )
    with pytest.raises(AssertionError):
        test_every_image_site_names_the_tag_the_live_fixtures_boot(site, mutated)


@pytest.fixture()
def va_build_script_text() -> str:
    return VA_BUILD_SCRIPT.read_text(encoding="utf-8")


def test_the_developer_builder_takes_the_tag_as_an_argument(va_build_script_text: str) -> None:
    """The script builds and boots whatever tag it is given, and its own default otherwise.

    A developer reproducing a lane that boots another tag has to be able to
    build that tag with the remedy the live suites print, so ``IMAGE`` is
    assigned twice -- the default and the ``--tag`` branch -- and both the build
    and the run read it rather than a literal.
    """
    assignments = [
        line.strip() for line in va_build_script_text.splitlines() if re.match(r"\s*IMAGE=", line)
    ]
    assert len(assignments) == 2, (
        f"`IMAGE` is assigned in exactly two places, the default and the `--tag` branch; "
        f"found {assignments}"
    )
    assert any(re.fullmatch(r'IMAGE="\$\{?2\}?"', line) for line in assignments), (
        f"one assignment takes the word after `--tag`; found {assignments}"
    )
    lines = {line.strip() for line in va_build_script_text.splitlines()}
    assert any(line.startswith('-t "${IMAGE}"') for line in lines), (
        'the build tags the image `-t "${IMAGE}"`'
    )
    assert '"${IMAGE}" >/dev/null' in lines, 'the run starts `"${IMAGE}"`'


def test_the_developer_builder_takes_the_tag_as_an_argument__mutation_drops_the_tag_branch(
    va_build_script_text: str,
) -> None:
    kept = "\n".join(
        line
        for line in va_build_script_text.splitlines()
        if not re.match(r'\s*IMAGE="\$\{?2\}?"', line)
    )
    with pytest.raises(AssertionError):
        test_the_developer_builder_takes_the_tag_as_an_argument(kept)


@pytest.mark.parametrize(
    ("argv", "stop"),
    [(["--tag"], "--tag needs a value"), (["--no-such-option"], "unknown option")],
    ids=["tag-without-value", "unknown-option"],
)
def test_the_developer_builder_refuses_a_bad_argument_before_any_runtime(
    argv: list[str], stop: str
) -> None:
    refused = subprocess.run(
        ["bash", str(VA_BUILD_SCRIPT), *argv],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert refused.returncode == 1, refused.stdout + refused.stderr
    fatal = [line for line in refused.stderr.splitlines() if line.startswith("FATAL")]
    assert len(fatal) == 1 and stop in fatal[0], refused.stderr


@pytest.fixture()
def wiring_module_source() -> str:
    return Path(__file__).read_text(encoding="utf-8")


def test_this_module_reads_the_image_from_its_owner(wiring_module_source: str) -> None:
    """The tag is read from ``tests/va/e2e/_image.py``, never restated here.

    A string constant here equal to the owner's value is a second copy that a
    rename on the owner's side leaves behind, and every pin in this block would
    then check the workflow against the stale copy. Constants only, so a
    comment naming the tag and the deliberately different replacement tags of
    the mutation twins do not count.
    """
    image = _module_constant(VA_E2E_IMAGE_OWNER, VA_E2E_IMAGE_CONSTANT)
    spelled = sorted(
        node.lineno
        for node in ast.walk(ast.parse(wiring_module_source))
        if isinstance(node, ast.Constant) and node.value == image
    )
    assert spelled == [], (
        f"lines {spelled} spell {image!r}; read it with "
        f"`_module_constant(VA_E2E_IMAGE_OWNER, VA_E2E_IMAGE_CONSTANT)`."
    )


def test_this_module_reads_the_image_from_its_owner__mutation_restates_the_tag() -> None:
    image = _module_constant(VA_E2E_IMAGE_OWNER, VA_E2E_IMAGE_CONSTANT)
    planted = f"VA_IMAGE_TAG = {image!r}\n"
    with pytest.raises(AssertionError):
        test_this_module_reads_the_image_from_its_owner(planted)


def test_every_virtual_accelerator_lane_removes_the_image_it_built(
    workflow: dict[str, Any],
) -> None:
    """The one piece that cannot move into the build action, pinned at each call site.

    A composite action has no ``post:`` hook, so the removal cannot be a step
    the build action contributes — the only always-run step an action can
    contribute is one that runs where the action runs, before the lane's tests
    rather than after them. It is a second action, and the ``if:`` belongs at
    the call site because a composite action cannot carry a condition on its
    caller's behalf.
    """
    missing = []
    for name in sorted(_va_image_jobs(workflow)):
        steps = _jobs(workflow)[name]["steps"]
        build = _va_action_steps(workflow, name)
        removals = [
            i
            for i in _steps_using(workflow, name, VA_REMOVE_ACTION)
            if steps[i].get("if") == "always()"
        ]
        if not removals or not build or max(removals) < build[0]:
            missing.append(name)
    assert missing == [], (
        f"these jobs build {VA_IMAGE_TAG} but never remove it on every outcome: {missing}. "
        f"Add `uses: {VA_REMOVE_ACTION}` with `if: always()` after the build."
    )


def test_every_virtual_accelerator_lane_removes_the_image_it_built__mutation_makes_a_removal_conditional() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[VA_LIVE_JOB]["steps"]
    for index in _steps_using(mutated, VA_LIVE_JOB, VA_REMOVE_ACTION):
        # The removal survives, but stops running on a red lane.
        del steps[index]["if"]
    with pytest.raises(AssertionError):
        test_every_virtual_accelerator_lane_removes_the_image_it_built(mutated)


def test_each_lane_removes_every_image_it_built(workflow: dict[str, Any]) -> None:
    """``extra-tags`` is derived from the lane's own ``--tag`` flags.

    It is not a lane preference: it is the list of images this lane built that
    the shared removal cannot know about. So a lane that gains a second build
    gains its removal, and a lane that loses one stops asking for a removal
    with no subject. Per job, not per cell: the VA live job builds
    ``bench-ioc:latest`` in its target-switch cell and every cell passes it,
    since removing a tag a cell never built is a no-op.
    """
    unpaired = {}
    for name in sorted(_va_image_jobs(workflow)):
        steps = _jobs(workflow)[name]["steps"]
        built = {VA_IMAGE_TAG}
        for step in steps:
            for script in _step_scripts(step):
                built.update(re.findall(r"--tag\s+(\S+)", script))
        removed = {VA_IMAGE_TAG}
        for index in _steps_using(workflow, name, VA_REMOVE_ACTION):
            removed.update(str((steps[index].get("with") or {}).get("extra-tags", "")).split())
        if built != removed:
            unpaired[name] = {"built": sorted(built), "removed": sorted(removed)}
    assert unpaired == {}, (
        f"every image a lane builds is an image that lane removes, and `extra-tags` carries "
        f"the ones the shared removal cannot know about: {unpaired}"
    )


def test_each_lane_removes_every_image_it_built__mutation_drops_the_extra_tag() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[VA_LIVE_JOB]["steps"]
    for index in _steps_using(mutated, VA_LIVE_JOB, VA_REMOVE_ACTION):
        del steps[index]["with"]
    with pytest.raises(AssertionError):
        test_each_lane_removes_every_image_it_built(mutated)


def test_each_lane_removes_every_image_it_built__mutation_asks_for_a_tag_the_lane_never_built() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[VA_LIVE_JOB]["steps"]
    for index in _steps_using(mutated, VA_LIVE_JOB, VA_REMOVE_ACTION):
        steps[index]["with"] = {"extra-tags": f"{BENCH_IOC_TAG} osprey-never-built:latest"}
    with pytest.raises(AssertionError):
        test_each_lane_removes_every_image_it_built(mutated)


def test_the_removal_action_removes_exact_tags_only(va_remove_action: dict[str, Any]) -> None:
    """The guardrail the script's own comment claims, made load-bearing.

    Exact tags only, never a prune or a wildcard. The action removes images on
    behalf of four lanes at once, so a sweep introduced here would reach
    whatever else the runner holds — on shared self-hosted runners too.
    """
    assert va_remove_action["runs"]["using"] == "composite"
    steps = va_remove_action["runs"]["steps"]

    unshelled = [
        step.get("name") for step in steps if "run" in step and step.get("shell") != "bash"
    ]
    assert unshelled == [], (
        f"every `run:` step of a composite action needs `shell: bash`; {unshelled} lack it, "
        f"which is a workflow-parse error at the moment a lane calls the action."
    )

    inputs = va_remove_action.get("inputs") or {}
    assert set(inputs) == {"extra-tags"}, (
        f"the only thing a lane knows that the action does not is which further tags it built; "
        f"got {sorted(inputs)}"
    )
    assert not inputs["extra-tags"].get("required"), (
        "a lane that built only the shared image calls this action with no `with:` at all, so "
        "the input cannot be required."
    )
    assert inputs["extra-tags"].get("default") == "", (
        f"the default has to be the empty string: an empty unquoted expansion contributes zero "
        f"words and the loop runs once. Got {inputs['extra-tags'].get('default')!r}."
    )

    script = "\n".join(str(step.get("run", "")) for step in steps)
    assert VA_IMAGE_TAG in script, (
        f"every caller builds {VA_IMAGE_TAG}, so the action removes it without being asked."
    )
    for sweep in ("prune", "-a ", "--all", "*"):
        assert sweep not in script, (
            f"exact tags only: `{sweep}` in this script reaches whatever else the runner holds, "
            f"which is the container-ops guardrail every lane here observes."
        )


def test_the_removal_action_removes_exact_tags_only__mutation_sweeps_by_pattern() -> None:
    mutated = copy.deepcopy(_load_va_remove_action())
    mutated["runs"]["steps"][0]["run"] = "docker image prune -af"
    with pytest.raises(AssertionError):
        test_the_removal_action_removes_exact_tags_only(mutated)


def test_the_removal_action_removes_exact_tags_only__mutation_requires_the_extra_tags() -> None:
    mutated = copy.deepcopy(_load_va_remove_action())
    mutated["inputs"]["extra-tags"]["required"] = True
    del mutated["inputs"]["extra-tags"]["default"]
    with pytest.raises(AssertionError):
        test_the_removal_action_removes_exact_tags_only(mutated)


def test_no_lane_removes_the_virtual_accelerator_image_inline(workflow: dict[str, Any]) -> None:
    """The removal's counterpart to the inline-build guard.

    A fifth lane that pastes the removal rather than calling the action
    reintroduces the divergence the action ends, and nothing else would red.
    Scoped to this one tag on purpose: other lanes in this workflow
    legitimately run their own ``docker rmi``, and two of them even sweep by
    pattern, which is exactly why the exact-tags assertion above is scoped to
    the action rather than to the workflow.
    """
    inline = sorted(
        name
        for name, job in _jobs(workflow).items()
        for step in job.get("steps") or []
        if f"rmi -f {VA_IMAGE_TAG}" in str(step.get("run", ""))
    )
    assert inline == [], (
        f"these jobs remove {VA_IMAGE_TAG} inline: {inline}. Use "
        f"`uses: {VA_REMOVE_ACTION}` instead, so the tags removed stay paired with the tags "
        f"built."
    )


def test_no_lane_removes_the_virtual_accelerator_image_inline__mutation_pastes_the_removal_back() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[VA_LIVE_JOB]["steps"].append(
        {
            "name": "Clean up the target images",
            "if": "always()",
            "run": f"docker rmi -f {VA_IMAGE_TAG} || true",
        }
    )
    with pytest.raises(AssertionError):
        test_no_lane_removes_the_virtual_accelerator_image_inline(mutated)


def test_no_lane_builds_the_virtual_accelerator_image_inline(workflow: dict[str, Any]) -> None:
    """The guard against arriving back here by the route that got us here.

    A fifth lane that pastes the build block rather than calling the action
    reintroduces every divergence the action exists to prevent, and nothing
    else would red.
    """
    inline = sorted(
        name
        for name, job in _jobs(workflow).items()
        for step in job.get("steps") or []
        if f"--tag {VA_IMAGE_TAG}" in str(step.get("run", ""))
    )
    assert inline == [], (
        f"these jobs build {VA_IMAGE_TAG} inline: {inline}. Use `uses: {VA_IMAGE_ACTION}` "
        f"instead, so the tag, the cache key and the rotation stay one recipe."
    )


def test_no_lane_builds_the_virtual_accelerator_image_inline__mutation_pastes_the_build_back() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[VA_LIVE_JOB]["steps"].append(
        {
            "name": "Build the virtual accelerator image (staged context)",
            "run": f"docker buildx build --tag {VA_IMAGE_TAG} .",
        }
    )
    with pytest.raises(AssertionError):
        test_no_lane_builds_the_virtual_accelerator_image_inline(mutated)


# ---------------------------------------------------------------------------
# deploy-e2e runs the engine-package lane as several parts on runners of their own; a case no
# part lists would run nowhere.
def _engine_lane_default_cases() -> list[str]:
    script = (REPO_ROOT / "scripts" / "va" / "engine_package_check.sh").read_text(encoding="utf-8")
    match = re.search(r'^CASES="\$\{ENGINE_LANE_CASES:-([a-z0-9 ]+)\}"$', script, re.MULTILINE)
    assert match, "engine_package_check.sh no longer states its default cases in CASES="
    return match.group(1).split()


def _deploy_parts_engine_cases(wf: dict[str, Any]) -> list[str]:
    cells = _jobs(wf)["deploy-e2e"]["strategy"]["matrix"]["include"]
    return [case for cell in cells for case in str(cell.get("engine_cases", "")).split()]


def test_the_deploy_parts_run_every_engine_lane_case(workflow: dict[str, Any]) -> None:
    """Each case of the engine-package lane runs in exactly one part of deploy-e2e, and the
    lane step hands its part's list to the script."""
    assert sorted(_deploy_parts_engine_cases(workflow)) == sorted(_engine_lane_default_cases())
    steps = _jobs(workflow)["deploy-e2e"]["steps"]
    lane = next(step for step in steps if step.get("name") == "Engine package lane")
    assert lane["env"]["ENGINE_LANE_CASES"] == "${{ matrix.engine_cases }}"
    assert lane["if"] == "matrix.engine_cases"


def test_the_deploy_parts_run_every_engine_lane_case__mutation_a_case_dropped() -> None:
    mutated = _load_workflow()
    cells = _jobs(mutated)["deploy-e2e"]["strategy"]["matrix"]["include"]
    cell = next(cell for cell in cells if "dt4acc" in str(cell.get("engine_cases", "")))
    cell["engine_cases"] = cell["engine_cases"].replace("dt4acc", "").strip()
    with pytest.raises(AssertionError):
        test_the_deploy_parts_run_every_engine_lane_case(mutated)


# deploy-e2e holds no key and runs on Dependabot; lint proves the lockfile before sync can heal it
# ---------------------------------------------------------------------------

DEPLOY_JOB = "deploy-e2e"
LINT_JOB = "lint"
LOCK_CHECK_STEP = "Lockfile is current with pyproject"
INSTALL_STEP = "Install dependencies"
_DEPENDABOT_GUARD = "github.event.pull_request.user.login != 'dependabot[bot]'"


def test_deploy_e2e_boots_on_a_placeholder_key_and_runs_on_dependabot(
    workflow: dict[str, Any],
) -> None:
    """`osprey up`'s .env preflight refuses an EMPTY provider key, and that is
    all the lane needs it for: nothing it runs calls a model. So it gets a
    non-empty value that is not a secret, and with no secret to withhold it
    keeps no PR-author guard: a Dependabot bump is exactly the change whose
    build-and-deploy this lane should prove. The key must not go empty, or the
    preflight reds every run."""
    job = _jobs(workflow)[DEPLOY_JOB]
    assert SECRET_TOKEN not in json.dumps(job), "deploy-e2e holds the gateway secret"
    key = str((job.get("env") or {}).get("ALS_APG_API_KEY", "")).strip()
    assert key and "${{" not in key, f"deploy-e2e's key is not a non-empty literal: {key!r}"
    assert _DEPENDABOT_GUARD not in job["if"], "deploy-e2e skips Dependabot with no secret"
    assert "inputs.revalidate_secret_lanes" in job["if"]


def test_deploy_e2e_placeholder__mutation_restores_the_secret() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[DEPLOY_JOB]["env"]["ALS_APG_API_KEY"] = "${{ secrets.ALS_APG_API_KEY }}"
    with pytest.raises(AssertionError, match="holds the gateway secret"):
        test_deploy_e2e_boots_on_a_placeholder_key_and_runs_on_dependabot(mutated)


def test_deploy_e2e_placeholder__mutation_drops_the_key() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _jobs(mutated)[DEPLOY_JOB]["env"]["ALS_APG_API_KEY"]
    with pytest.raises(AssertionError, match="non-empty literal"):
        test_deploy_e2e_boots_on_a_placeholder_key_and_runs_on_dependabot(mutated)


def test_lint_checks_the_lockfile_before_installing(workflow: dict[str, Any]) -> None:
    """`uv lock --check` names a pyproject/uv.lock split, the same check the
    local quick tier runs; every lane's `uv sync --locked` then fails on it
    too. Ordering is the pin's sharp edge — a sync that re-locks rewrites the
    lock on disk, so a check placed after the install step always passes."""
    step = _find_named_step(workflow, LINT_JOB, LOCK_CHECK_STEP)
    assert "uv lock --check" in step["run"]
    names = _step_names(workflow, LINT_JOB)
    assert names.index(LOCK_CHECK_STEP) < names.index(INSTALL_STEP)


def test_lint_checks_the_lockfile__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[LINT_JOB]["steps"]
    steps[:] = [s for s in steps if s.get("name") != LOCK_CHECK_STEP]
    with pytest.raises(AssertionError):
        test_lint_checks_the_lockfile_before_installing(mutated)


def test_lint_checks_the_lockfile__mutation_moves_it_after_sync() -> None:
    """The subtle regression: the step survives a refactor but lands after
    `uv sync`, which has just healed the very staleness it was checking for."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[LINT_JOB]["steps"]
    (check,) = [s for s in steps if s.get("name") == LOCK_CHECK_STEP]
    steps.remove(check)
    steps.insert(next(i for i, s in enumerate(steps) if s.get("name") == INSTALL_STEP) + 1, check)
    with pytest.raises(AssertionError):
        test_lint_checks_the_lockfile_before_installing(mutated)


# ---------------------------------------------------------------------------
# Every lane installs the versions uv.lock holds
# ---------------------------------------------------------------------------
#
# CI tests the dependency versions uv.lock records, and only those. A plain
# `uv sync`, or a `uv run` before any sync, re-locks a stale lockfile on the
# runner and installs that fresh resolution: with pyproject.toml and uv.lock
# split, every lane but lint would go green against versions nobody locked.
# `--locked` turns the split into a failure of every lane that installs. Read
# from the files as written, for every workflow and every local action; the
# lanes that move off the lock on purpose do it with `uv pip install` after a
# locked sync, which these statements leave to their own tests.

GITHUB_DIR = REPO_ROOT / ".github"
LOCAL_ACTION_PREFIX = "./.github/actions/"
#: One `uv sync` or `uv run` command, up to the end of its shell command.
_UV_COMMAND_RE = re.compile(r"\buv (?P<verb>sync|run)\b[^\n;&|]*")
#: The `uv run` flags under which it re-locks nothing: it checks the lock is
#: current first (`--locked`), reads it as written (`--frozen`, and
#: `--no-sync`, which implies it), or ignores the project (`--no-project`).
_UV_RUN_LOCK_SAFE_FLAGS = frozenset({"--locked", "--frozen", "--no-sync", "--no-project"})


def _github_documents() -> dict[str, dict[str, Any]]:
    """Every workflow and local action under `.github/`, parsed, by repo path."""
    paths = sorted(
        [*(GITHUB_DIR / "workflows").glob("*.y*ml"), *(GITHUB_DIR / "actions").rglob("action.y*ml")]
    )
    return {str(path.relative_to(REPO_ROOT)): yaml.safe_load(path.read_text()) for path in paths}


def _uv_commands(script: str) -> Iterator[tuple[str, str]]:
    """``(verb, command)`` for each `uv sync` / `uv run` of a script, comments left out."""
    for line in script.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for match in _UV_COMMAND_RE.finditer(line):
            yield match["verb"], match.group(0).strip()


def _expanded_step_scripts(
    step: dict[str, Any], documents: dict[str, dict[str, Any]]
) -> Iterator[tuple[str, str]]:
    """``(where, script)`` a step runs; a local composite action's steps run in its place."""
    if isinstance(step.get("run"), str):
        yield str(step.get("name", "")), step["run"]
    uses = str(step.get("uses", ""))
    if uses.startswith(LOCAL_ACTION_PREFIX):
        action = next(
            path
            for path in documents
            if path.startswith(f"{uses[2:].rstrip('/')}/") and Path(path).stem == "action"
        )
        for inner in documents[action]["runs"].get("steps") or []:
            for where, script in _expanded_step_scripts(inner, documents):
                yield f"{uses} > {where}", script


def _every_step(document: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """``(job id or "", step)`` for each step of a workflow or composite action."""
    for job_id, job in (document.get("jobs") or {}).items():
        for step in job.get("steps") or []:
            yield job_id, step
    for step in (document.get("runs") or {}).get("steps") or []:
        yield "", step


def _unlocked_syncs(documents: dict[str, dict[str, Any]]) -> list[str]:
    """Each `uv sync` of the workflows and actions that lacks `--locked`."""
    return [
        f"{path}: {job_id}/{step.get('name', '')}: {command}"
        for path, document in documents.items()
        for job_id, step in _every_step(document)
        if isinstance(step.get("run"), str)
        for verb, command in _uv_commands(step["run"])
        if verb == "sync" and "--locked" not in command.split()
    ]


def _runs_before_a_locked_sync(documents: dict[str, dict[str, Any]]) -> list[str]:
    """Each `uv run` that can re-lock, in a job no `uv sync --locked` has yet
    run in. A `uv run` after one meets a lock just proven current."""
    found: list[str] = []
    for path, document in documents.items():
        for job_id, job in (document.get("jobs") or {}).items():
            locked = False
            for step in job.get("steps") or []:
                for where, script in _expanded_step_scripts(step, documents):
                    for verb, command in _uv_commands(script):
                        flags = set(command.split())
                        if verb == "sync":
                            locked = locked or "--locked" in flags
                        elif not locked and flags.isdisjoint(_UV_RUN_LOCK_SAFE_FLAGS):
                            found.append(f"{path}: {job_id}/{where}: {command}")
    return found


def test_every_uv_sync_is_locked() -> None:
    """A `uv sync` without `--locked` re-locks a stale lockfile and installs
    versions the lock does not hold; with it, the stale lock fails the lane."""
    documents = _github_documents()
    syncs = [
        command
        for document in documents.values()
        for _, step in _every_step(document)
        if isinstance(step.get("run"), str)
        for verb, command in _uv_commands(step["run"])
        if verb == "sync"
    ]
    assert len(syncs) > 30, (
        f"the scan found only {len(syncs)} `uv sync` commands; it has gone blind"
    )
    assert _unlocked_syncs(documents) == []


def test_every_uv_sync_is_locked__mutation_drops_the_flag() -> None:
    documents = _github_documents()
    steps = documents[".github/workflows/docs.yml"]["jobs"]["build"]["steps"]
    (step,) = [s for s in steps if "uv sync --locked" in str(s.get("run", ""))]
    step["run"] = step["run"].replace("uv sync --locked", "uv sync")
    assert _unlocked_syncs(documents) == [
        f".github/workflows/docs.yml: build/{step['name']}: uv sync --extra docs"
    ]


def test_every_uv_sync_is_locked__mutation_adds_one_to_an_action() -> None:
    documents = _github_documents()
    action = documents[".github/actions/install-pinned-claude-code/action.yml"]
    action["runs"]["steps"].append({"name": "sync", "run": "uv sync --extra dev\n"})
    assert _unlocked_syncs(documents) == [
        ".github/actions/install-pinned-claude-code/action.yml: /sync: uv sync --extra dev"
    ]


def test_no_uv_run_relocks() -> None:
    """Every `uv run` that would lock and sync on its own runs after the job's
    `uv sync --locked`, or carries a flag under which it re-locks nothing. A
    local action's commands count where its caller runs it: the virtual
    accelerator's build action runs a bare `uv run`, held by its callers'
    locked syncs."""
    assert _runs_before_a_locked_sync(_github_documents()) == []


def test_no_uv_run_relocks__mutation_runs_before_the_sync() -> None:
    documents = _github_documents()
    steps = documents[".github/workflows/ci.yml"]["jobs"]["build-boot-smoke"]["steps"]
    steps.insert(0, {"name": "early", "run": "uv run pytest tests/integration\n"})
    assert _runs_before_a_locked_sync(documents) == [
        ".github/workflows/ci.yml: build-boot-smoke/early: uv run pytest tests/integration"
    ]


def test_no_uv_run_relocks__mutation_unlocks_an_action_and_its_caller() -> None:
    """The action's own `--locked` and the caller's locked sync each hold the
    line: with both gone, the action's `uv run` re-locks in the caller's job."""
    documents = _github_documents()
    action = documents[".github/actions/install-pinned-claude-code/action.yml"]
    for step in action["runs"]["steps"]:
        if "run" in step:
            step["run"] = step["run"].replace("uv run --locked", "uv run")
    caller = documents[".github/workflows/ci.yml"]["jobs"]["plugin-smoke"]
    for step in caller["steps"]:
        if "run" in step:
            step["run"] = step["run"].replace("uv sync --locked", "uv sync")
    found = _runs_before_a_locked_sync(documents)
    assert found and all("plugin-smoke/" in line for line in found), found


# ---------------------------------------------------------------------------
# the changelog-fragment gate runs in lint, and the quick tier runs the same
# ---------------------------------------------------------------------------
#
# One rule, two callers: `scripts/changelog_fragments.py check` decides whether
# a PR that touches a gated directory carries a fragment in changelog.d/ and
# whether anyone hand-edited CHANGELOG.md's [Unreleased] block. The local check
# has to run the *same command* as the lane, or the pre-PR sweep goes green on
# work CI then rejects.

CHANGELOG_STEP = "Run changelog-fragment guard"
CHANGELOG_SCRIPT = "scripts/changelog_fragments.py"
#: How a local run names its base; the quick tier is the pre-commit check.
LOCAL_BASE = "$BASE"
#: What the CRITICAL block used to be: proof that CHANGELOG.md was *touched*,
#: which the fragment workflow makes both unsatisfiable (fragments are the
#: entry) and meaningless (touching the file proves nothing about content).
_CHANGELOG_TOUCH_GREP = "grep -q CHANGELOG.md"


@pytest.fixture()
def quick_source() -> str:
    return _tier_source("quick", LOCAL_BASE)


def test_lint_runs_the_changelog_fragment_guard(workflow: dict[str, Any]) -> None:
    """Four things at once, because each has its own way of silently going
    missing: the step exists and calls `check`; the base ref reaches the shell
    through ``env:`` and never through ``${{ }}`` inside ``run:`` (a branch
    name is attacker-controlled text — interpolated into the run line it is
    executed); the env value comes from the pull-request event rather than a
    hardcoded ``main``; and ``!cancelled()`` keeps a ruff failure above from
    hiding a missing fragment and buying a second full CI cycle."""
    step = _find_named_step(workflow, LINT_JOB, CHANGELOG_STEP)
    assert CHANGELOG_SCRIPT + " check --base" in step["run"]
    assert "${{" not in step["run"], (
        f"{CHANGELOG_STEP} interpolates an expression into `run:`: {step['run']!r}"
    )
    assert "github.event.pull_request.base.ref" in step["env"]["BASE"]
    assert "!cancelled()" in step["if"]
    assert "pull_request" in step["if"]


def test_lint_runs_the_changelog_fragment_guard__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[LINT_JOB]["steps"]
    steps[:] = [s for s in steps if s.get("name") != CHANGELOG_STEP]
    with pytest.raises(AssertionError):
        test_lint_runs_the_changelog_fragment_guard(mutated)


def test_lint_runs_the_changelog_fragment_guard__mutation_interpolates_the_base_ref_into_run() -> (
    None
):
    """The regression the ``env:`` indirection exists to prevent: the same
    command, written the obvious way. A PR from a branch named with shell
    metacharacters then runs them on the lint runner."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, LINT_JOB, CHANGELOG_STEP)
    step["run"] = step["run"].replace(
        '"$BASE"', '"origin/${{ github.event.pull_request.base.ref }}"'
    )
    assert "${{" in step["run"], "the run line no longer uses $BASE; this mutation is stale"
    with pytest.raises(AssertionError):
        test_lint_runs_the_changelog_fragment_guard(mutated)


def test_the_quick_tier_runs_the_same_gate(quick_source: str) -> None:
    """The local sweep must run the gate itself, not a proxy for it. Its old
    CRITICAL check grepped the diff for CHANGELOG.md, which under the fragment
    workflow is red on every ordinary PR and green on a PR that hand-edited
    [Unreleased] — wrong in both directions."""
    assert CHANGELOG_SCRIPT in quick_source
    assert "check --base" in quick_source
    assert _CHANGELOG_TOUCH_GREP not in quick_source


def test_the_quick_tier_runs_the_same_gate__mutation_restores_the_grep() -> None:
    source = _tier_source("quick", LOCAL_BASE)
    mutated = source.replace(
        f'python3 {CHANGELOG_SCRIPT} check --base "$BASE"',
        f"git diff $BASE...HEAD --name-only | {_CHANGELOG_TOUCH_GREP}",
    )
    assert mutated != source, "the gate invocation moved; this mutation is stale"
    with pytest.raises(AssertionError):
        test_the_quick_tier_runs_the_same_gate(mutated)


# ---------------------------------------------------------------------------
# the plugin version gate runs in lint as one call to the script
# ---------------------------------------------------------------------------
#
# One rule, one implementation: the lint step calls the script and states no
# part of the rule itself. `scripts/plugin_version.py check` decides whether a
# PR that changes the plugin tree carries a version newer than its base's; a copy
# of that rule written inline beside the call is a second answer to the same
# question, free to drift from the first.

PLUGIN_VERSION_STEP = "Run plugin version-bump gate"
PLUGIN_VERSION_SCRIPT = "scripts/plugin_version.py"


def test_lint_runs_the_plugin_version_check(workflow: dict[str, Any]) -> None:
    """The step runs on pull requests and on pushes to main and calls ``check``
    against the event's base: the pull request's own base ref, or on a push the
    first parent, so a landing that does not raise the version past main's
    previous tip goes red on the landing commit. The base reaches the shell
    through ``env:`` and never through ``${{ }}`` inside ``run:``,
    ``!cancelled()`` keeps an earlier failure from hiding a missing bump, and
    the run line restates no part of the rule."""
    step = _find_named_step(workflow, LINT_JOB, PLUGIN_VERSION_STEP)
    run = step["run"]
    assert PLUGIN_VERSION_SCRIPT + ' check --base "$BASE"' in run
    assert "${{" not in run, (
        f"{PLUGIN_VERSION_STEP} interpolates an expression into `run:`: {run!r}"
    )
    base = step["env"]["BASE"]
    assert "github.event.pull_request.base.ref" in base
    assert "format('origin/{0}'" in base
    assert "'HEAD^1'" in base, f"{PLUGIN_VERSION_STEP} has no first-parent base on push: {base!r}"
    assert "!cancelled()" in step["if"]
    assert "'pull_request'" in step["if"]
    assert "'push'" in step["if"], f"{PLUGIN_VERSION_STEP} does not run on push: {step['if']!r}"
    assert "git diff" not in run, f"{PLUGIN_VERSION_STEP} restates the rule inline: {run!r}"
    assert "json.load" not in run, f"{PLUGIN_VERSION_STEP} restates the rule inline: {run!r}"


def test_lint_runs_the_plugin_version_check__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[LINT_JOB]["steps"]
    steps[:] = [s for s in steps if s.get("name") != PLUGIN_VERSION_STEP]
    with pytest.raises(AssertionError):
        test_lint_runs_the_plugin_version_check(mutated)


@pytest.mark.parametrize(
    ("replacement", "expected_in_run", "stale_message"),
    [
        (
            '"${{ env.BASE }}"',
            "${{",
            "the run line no longer uses $BASE; this mutation is stale",
        ),
        ("origin/main", "origin/main", "the run line moved; this mutation is stale"),
    ],
    ids=["interpolates_the_base_ref_into_run", "hardcodes_main"],
)
def test_lint_runs_the_plugin_version_check__mutation_replaces_the_base_ref(
    replacement: str, expected_in_run: str, stale_message: str
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, LINT_JOB, PLUGIN_VERSION_STEP)
    step["run"] = step["run"].replace('"$BASE"', replacement)
    assert expected_in_run in step["run"], stale_message
    with pytest.raises(AssertionError):
        test_lint_runs_the_plugin_version_check(mutated)


def test_lint_runs_the_plugin_version_check__mutation_drops_the_push_event() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, LINT_JOB, PLUGIN_VERSION_STEP)
    original = step["if"]
    step["if"] = original.replace(" || github.event_name == 'push'", "")
    assert step["if"] != original, "the push clause moved; this mutation is stale"
    with pytest.raises(AssertionError):
        test_lint_runs_the_plugin_version_check(mutated)


def test_lint_runs_the_plugin_version_check__mutation_drops_the_first_parent_base() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, LINT_JOB, PLUGIN_VERSION_STEP)
    original = step["env"]["BASE"]
    step["env"]["BASE"] = original.replace("'HEAD^1'", "'origin/main'")
    assert step["env"]["BASE"] != original, "the first-parent base moved; this mutation is stale"
    with pytest.raises(AssertionError):
        test_lint_runs_the_plugin_version_check(mutated)


def test_lint_runs_the_plugin_version_check__mutation_restates_the_rule_inline() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, LINT_JOB, PLUGIN_VERSION_STEP)
    original = step["run"]
    step["run"] += '\ngit diff --name-only "$BASE...HEAD" -- plugins'
    assert step["run"] != original
    with pytest.raises(AssertionError):
        test_lint_runs_the_plugin_version_check(mutated)


def test_the_quick_tier_runs_the_plugin_version_check(quick_source: str) -> None:
    """The local check runs the same check as the lane, against its own base,
    or it goes green on a branch the lint job then refuses."""
    assert PLUGIN_VERSION_SCRIPT + ' check --base "$BASE"' in quick_source


def test_the_quick_tier_runs_the_plugin_version_check__mutation_drops_the_line() -> None:
    source = _tier_source("quick", LOCAL_BASE)
    mutated = "\n".join(
        line for line in source.splitlines() if PLUGIN_VERSION_SCRIPT + " check" not in line
    )
    assert mutated != source, "the check invocation moved; this mutation is stale"
    with pytest.raises(AssertionError):
        test_the_quick_tier_runs_the_plugin_version_check(mutated)


# ---------------------------------------------------------------------------
# the merge gate: each CI step that needs no secret or Docker calls one check
# ---------------------------------------------------------------------------
#
# scripts/check.py runs the merge gate from what the checks modules declare,
# and each check CI runs without a secret or a container is one step that calls
# it by id. Which step calls which check is read from ci.yml itself (see "One
# check set" below); the full tier runs each call's command too, so a
# contributor's `check.py full` is the command CI runs.

FRONTEND_JS_JOB = "frontend-js"
FRONTEND_JS_STEP = "Run tsc, eslint, prettier, vitest and the app check over a panel"
DOCS_JOB = "docs"
#: How a caller step names the comparison base of the diff checks: the
#: event's base, read from ``env:``.
CI_BASE = "$BASE"


def _first_index(commands: list[str], predicate: Callable[[str], bool]) -> int:
    return next((i for i, command in enumerate(commands) if predicate(command)), len(commands))


def test_the_gate_checks_the_lockfile_before_any_uv_run(gate_source: str | None = None) -> None:
    """Any ``uv run`` re-locks a stale lockfile, so the check that the lockfile
    is current comes before the first of them, as it comes before the install
    step in CI."""
    source = _tier_source("full", CI_BASE) if gate_source is None else gate_source
    commands = source.splitlines()
    lock = _first_index(commands, lambda command: command == "uv lock --check")
    first_run = _first_index(commands, lambda command: "uv run " in command)
    assert lock < len(commands), "the full tier never checks the lockfile"
    assert lock < first_run, "the full tier runs `uv run` before `uv lock --check`"


def test_the_gate_checks_the_lockfile_before_any_uv_run__mutation_moves_it_after_ruff() -> None:
    lines = _tier_source("full", CI_BASE).splitlines()
    lines.remove("uv lock --check")
    ruff = max(i for i, line in enumerate(lines) if line.startswith(f"{CHECK_UV_RUN} ruff "))
    lines.insert(ruff + 1, "uv lock --check")
    with pytest.raises(AssertionError):
        test_the_gate_checks_the_lockfile_before_any_uv_run("\n".join(lines))


#: A vitest ``include`` glob's test-file extension set: ``*.test.{js,mjs}``.
_VITEST_INCLUDE_EXT_RE = re.compile(r"\.test\.(?:\{([^}]*)\}|(\w+))['\"]")
VITEST_CONFIG = CI_YML.parents[2] / "vitest.config.js"
#: Extensions a named test file could plausibly carry.
_CANDIDATE_EXTENSIONS = ("js", "mjs", "cjs", "ts", "jsx")

Router = Callable[[list[str]], dict[str, list[str]]]


def _vitest_include_extensions() -> set[str]:
    (include,) = re.findall(r"include:\s*\[([^\]]*)\]", VITEST_CONFIG.read_text(encoding="utf-8"))
    extensions: set[str] = set()
    for braced, single in _VITEST_INCLUDE_EXT_RE.findall(include):
        extensions.update(ext.strip() for ext in (braced or single).split(","))
    return extensions


def _routed_js_extensions(route: Router) -> set[str]:
    """The extensions the check command sends a named test file to vitest by."""
    routed = set()
    for ext in _CANDIDATE_EXTENSIONS:
        try:
            if route([f"tests/x.test.{ext}"])["vitest"]:
                routed.add(ext)
        except check_set.Refused:
            continue
    return routed


def test_the_gate_sends_vitest_exactly_the_files_vitest_includes(
    route: Router | None = None,
) -> None:
    """A JS test is sent to vitest by the extensions vitest's own ``include``
    lists: an extension the split lacks is a named test refused, one vitest
    lacks is a named test vitest never finds."""
    assert _vitest_include_extensions(), "vitest.config.js lists no test extension"
    routed = _routed_js_extensions(route or check_set._route_named)
    assert routed == _vitest_include_extensions()


def test_the_gate_sends_vitest_exactly_the_files_vitest_includes__mutation_drops_mjs() -> None:
    def narrowed(named: list[str]) -> dict[str, list[str]]:
        if any(path.endswith(".mjs") for path in named):
            raise check_set.Refused("no runner")
        return check_set._route_named(named)

    with pytest.raises(AssertionError):
        test_the_gate_sends_vitest_exactly_the_files_vitest_includes(narrowed)


def test_the_gate_hands_vitest_only_the_js_tests(route: Router | None = None) -> None:
    """Named tests reach vitest as the JS list, never every argument: a Python
    path handed to vitest is a filter that matches no file."""
    routed = (route or check_set._route_named)(["tests/a/test_b.py", "tests/c.test.js"])
    assert routed["vitest"] == ["tests/c.test.js"]
    assert routed["pytest"] == ["tests/a/test_b.py"]


def test_the_gate_hands_vitest_only_the_js_tests__mutation_hands_every_argument() -> None:
    def everything(named: list[str]) -> dict[str, list[str]]:
        return {"pytest": list(named), "vitest": list(named)}

    with pytest.raises(AssertionError):
        test_the_gate_hands_vitest_only_the_js_tests(everything)


def _run_check_with_tool_tripwires(
    tmp_path: Path, *args: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the check command with ``uv``, ``npm``, ``npx`` and ``node`` replaced
    by stand-ins that leave a mark, so a stop can be proven to come before any
    of them."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mark = tmp_path / "a tool ran"
    for tool in ("uv", "npm", "npx", "node"):
        stand_in = bin_dir / tool
        stand_in.write_text(f'#!/bin/sh\necho "$0" >> "{mark}"\nexit 99\n', encoding="utf-8")
        stand_in.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / CHECK_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    return result, mark


@pytest.mark.parametrize(
    ("flag", "value", "refusal"),
    [
        ("--", "tests/x.txt", "check: refused: tests/x.txt: not a test file"),
        ("--base", "no/such/ref", "check: refused: no/such/ref does not resolve to a commit"),
    ],
    ids=["a-test-no-runner-takes", "a-base-that-does-not-resolve"],
)
def test_the_gate_refuses_before_any_tool_runs(
    tmp_path: Path, flag: str, value: str, refusal: str
) -> None:
    result, mark = _run_check_with_tool_tripwires(tmp_path, "full", flag, value)
    assert result.returncode == 2, result.stdout + result.stderr
    assert refusal in result.stderr
    assert not mark.exists(), f"a tool ran before the stop: {mark.read_text()}"


#: The written-down copies of a check a contributor or a skill runs by hand,
#: each held to the check's declared command.
DOCUMENTED_GATE_STEPS = (("plugins/osprey/skills/doc-sync/SKILL.md", "docs"),)


def _documented_commands(source: str) -> list[list[str]]:
    """The doc's shell lines, each split at ``&&`` into commands, as shell words."""
    commands = []
    for line in source.splitlines():
        for part in line.split("&&"):
            try:
                commands.append(shlex.split(part))
            except ValueError:
                continue
    return commands


@pytest.mark.parametrize(
    ("path", "check"), DOCUMENTED_GATE_STEPS, ids=[p for p, _ in DOCUMENTED_GATE_STEPS]
)
def test_documented_gate_steps_are_the_ci_line(
    path: str, check: str, doc_source: str | None = None
) -> None:
    """A documented copy of a check is the command a reader runs, so it is the
    declared command, not a variant of it."""
    declared = list(next(c for c in check_set.CHECKS if c.id == check).argv)
    source = (REPO_ROOT / path).read_text(encoding="utf-8") if doc_source is None else doc_source
    assert declared in _documented_commands(source), f"{path} no longer documents {declared!r}"


@pytest.mark.parametrize(
    ("path", "check"), DOCUMENTED_GATE_STEPS, ids=[p for p, _ in DOCUMENTED_GATE_STEPS]
)
def test_documented_gate_steps_are_the_ci_line__mutation_drops_a_flag(
    path: str, check: str
) -> None:
    source = (REPO_ROOT / path).read_text(encoding="utf-8")
    mutated = source.replace(' SPHINXOPTS="-W --keep-going"', "", 1)
    assert mutated != source, f"{path} documents no docs build; mutation is stale"
    with pytest.raises(AssertionError):
        test_documented_gate_steps_are_the_ci_line(path, check, mutated)


# ---------------------------------------------------------------------------
# (j) every dockerbuild-marked module reaches a lane that gates the merge
# ---------------------------------------------------------------------------
#
# Section (e) proves a marked module LEFT the shared e2e lane. Nothing proved it
# ARRIVED anywhere: the per-lane "job exists"/"needs"/"gate reads it" assertions
# above are hand-written one lane at a time, so a lane nobody remembered to pin
# could be deleted whole and this module stayed green. That is not hypothetical
# — it was true of both halves of the auth/audit wiring (the full-chain lane and
# the audit two-container step) until this section existed.
#
# The general guard below closes it for every marked module, present and future,
# in the same shape as (e): scan the marker, then require the file to be named by
# some job's run step, that job to appear in the gate's `needs:`, and the gate
# script to actually examine its result. The `needs:` half is self-enforcing (a
# dangling needs entry is a workflow error); the other two are not. The per-lane
# assertions that follow are redundant with it on purpose — a partial removal
# then names the lane it broke instead of only reporting a set.

FULL_CHAIN_JOB = "full-chain-auth-e2e"
FULL_CHAIN_TEST_FILE = "tests/e2e/test_full_chain_auth.py"
FULL_CHAIN_RUN_STEP = "Run full-chain auth E2E"
#: The two lanes full-chain-auth strictly subsumes, both ``stack-e2e`` cells: each
#: builds ONE real image (the deployed sidecar Dockerfile / the production project
#: image), this one builds both in a single job. Its budget must therefore exceed
#: both of theirs, which is the property pinned below — not the particular minute counts.
SINGLE_BUILD_AUTH_JOBS = ("auth-perimeter-e2e", "terminal-auth-multiuser-e2e")
PRIVSPLIT_JOB = "privilege-split-e2e"
PRIVSPLIT_TEST_FILE = "tests/e2e/test_privilege_split.py"
AUDIT_2C_TEST_FILE = "tests/e2e/test_audit_two_container.py"
AUDIT_2C_STEP = "Run audit two-container mechanism E2E"
#: `success() || failure()`, never the default `success()`: the module runs as a
#: SECOND step behind test_privilege_split.py, so a red first step would skip it
#: — and a skipped step reads like a passing one in a run summary.
AUDIT_2C_STEP_IF = "success() || failure()"


def _jobs_running_e2e_file(wf: dict[str, Any], test_file: str) -> list[str]:
    """Job names with a step whose ``run`` actually EXECUTES *test_file*.

    ``--ignore=<file>`` is stripped before matching, so the shared ``e2e-tests``
    lane — which names every marked file precisely to skip it — is never counted
    as a home. That subtraction is what makes this the "arrived" half of the
    marker guard rather than a restatement of the "left" half.

    A matrix job's cells are lanes of their own, read with their values
    substituted, so a module named only as ``${{ matrix.module }}`` has a home.
    """
    homes = []
    for name, spec in _lane_jobs(wf).items():
        for step in spec.get("steps") or []:
            if test_file in str(step.get("run", "")).replace(f"--ignore={test_file}", ""):
                homes.append(name)
                break
    return sorted(homes)


def _unwired_dockerbuild_modules(wf: dict[str, Any]) -> dict[str, list[str]]:
    """Marked e2e files with no lane that both runs them and gates the merge."""
    needs = _jobs(wf)[GATE_JOB]["needs"]
    unwired = {}
    for test_file in _dockerbuild_marked_e2e_files():
        homes = _jobs_running_e2e_file(wf, test_file)
        gating = [j for j in homes if _host(wf, j) in needs and _gate_checks_lane(wf, _host(wf, j))]
        if not gating:
            unwired[test_file] = homes
    return unwired


def test_every_dockerbuild_marked_module_reaches_a_gating_lane(workflow: dict[str, Any]) -> None:
    """A marked module is ``--ignore``'d out of the shared lane, so the only
    thing that can run it is a job of its own — and the only thing that makes
    that job's result matter is the gate. Delete either end and the module
    silently runs nowhere, or runs and is never looked at, while every check
    stays green. This is the guard the e2e modules' own CI-HONESTY docstrings
    point at, in the general form: a lane added tomorrow is covered the day the
    marker lands, not whenever someone remembers to hand-write four assertions.
    """
    files = _dockerbuild_marked_e2e_files()
    assert files, "expected at least one dockerbuild-marked e2e file (marker scan broke?)"
    unwired = _unwired_dockerbuild_modules(workflow)
    assert unwired == {}, (
        "dockerbuild-marked e2e module(s) with no lane that runs them AND gates the "
        f"merge (file -> jobs that run it): {unwired} — each needs a job and a "
        f"`needs:` entry on '{GATE_JOB}'"
    )


def test_every_dockerbuild_marked_module_reaches_a_gating_lane__mutation_lane_stops_running_it() -> (
    None
):
    """The lane survives as a green job that no longer runs the module — the
    cheapest way to lose an e2e lane, and invisible to every other check here."""
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, FULL_CHAIN_JOB, FULL_CHAIN_RUN_STEP)["run"] = "echo LANE-DELETED\n"
    assert FULL_CHAIN_TEST_FILE in _unwired_dockerbuild_modules(mutated)
    assert AUDIT_2C_TEST_FILE not in _unwired_dockerbuild_modules(mutated)  # others survive
    with pytest.raises(AssertionError):
        test_every_dockerbuild_marked_module_reaches_a_gating_lane(mutated)


def test_every_dockerbuild_marked_module_reaches_a_gating_lane__mutation_gate_drops_the_need() -> (
    None
):
    """Dropping a lane's ``needs`` entry unhooks BOTH modules that ride it."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[GATE_JOB]["needs"].remove(PRIVSPLIT_JOB)
    assert sorted(_unwired_dockerbuild_modules(mutated)) == [
        AUDIT_2C_TEST_FILE,
        PRIVSPLIT_TEST_FILE,
    ]
    with pytest.raises(AssertionError):
        test_every_dockerbuild_marked_module_reaches_a_gating_lane(mutated)


def test_every_dockerbuild_marked_module_reaches_a_gating_lane__mutation_drops_a_matrix_cell() -> (
    None
):
    """A module the run step names only as ``${{ matrix.module }}`` is homed by its
    cell, so dropping the cell leaves it running nowhere."""
    assert ARCHIVER_TEST_FILE in _dockerbuild_marked_e2e_files()
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, ARCHIVER_JOB)
    assert _unwired_dockerbuild_modules(mutated) == {ARCHIVER_TEST_FILE: []}


def test_every_dockerbuild_marked_module_reaches_a_gating_lane__mutation_gate_stops_checking() -> (
    None
):
    """The ``needs`` entry stays (so the roll-up still waits) but the gate stops
    reading the result, and a red lane sits inside a green merge gate."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    step["run"] = step["run"].replace(
        "'$needs | to_entries[] | select",
        f'\'$needs | del(.["{FULL_CHAIN_JOB}"]) | to_entries[] | select',
    )
    assert FULL_CHAIN_JOB in _jobs(mutated)[GATE_JOB]["needs"]  # the self-enforcing half survives
    with pytest.raises(AssertionError):
        test_every_dockerbuild_marked_module_reaches_a_gating_lane(mutated)


def test_full_chain_auth_job_runs_its_module(workflow: dict[str, Any]) -> None:
    """The named step is the lane's whole point; the generic guard above reports
    the module as homeless if it goes, this one says which step to look at."""
    assert (
        FULL_CHAIN_TEST_FILE
        in _find_named_step(workflow, FULL_CHAIN_JOB, FULL_CHAIN_RUN_STEP)["run"]
    )


def test_full_chain_auth_job_runs_its_module__mutation_drops_the_module() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, FULL_CHAIN_JOB, FULL_CHAIN_RUN_STEP)
    step["run"] = step["run"].replace(FULL_CHAIN_TEST_FILE, "tests/e2e/test_something_else.py")
    with pytest.raises(AssertionError):
        test_full_chain_auth_job_runs_its_module(mutated)


def test_privilege_split_job_runs_the_audit_two_container_module(workflow: dict[str, Any]) -> None:
    """The audit two-container module rides as a SECOND step in an existing lane
    rather than a job of its own, so neither the ``needs`` half nor the
    gate half says anything about it: delete the step and the lane keeps
    its green check. It must also run on a red first step — the default
    ``success()`` would skip it, and skipped reads like passed."""
    step = _find_named_step(workflow, PRIVSPLIT_JOB, AUDIT_2C_STEP)
    assert AUDIT_2C_TEST_FILE in step["run"]
    assert step.get("if") == AUDIT_2C_STEP_IF, (
        f"'{AUDIT_2C_STEP}' must carry `if: {AUDIT_2C_STEP_IF}` so a red "
        f"'{PRIVSPLIT_TEST_FILE}' step cannot hide it; got {step.get('if')!r}"
    )


def test_privilege_split_job_runs_the_audit_two_container_module__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[PRIVSPLIT_JOB]["steps"]
    kept = [s for s in steps if s.get("name") != AUDIT_2C_STEP]
    assert len(kept) == len(steps) - 1, "expected exactly one step to run the audit module"
    _jobs(mutated)[PRIVSPLIT_JOB]["steps"] = kept
    with pytest.raises(AssertionError):
        test_privilege_split_job_runs_the_audit_two_container_module(mutated)


def test_privilege_split_job_runs_the_audit_two_container_module__mutation_defaults_the_if() -> (
    None
):
    """The quiet half of the same regression: the step survives but only runs
    when the module ahead of it passed, so one red step hides the other."""
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, PRIVSPLIT_JOB, AUDIT_2C_STEP)["if"]
    with pytest.raises(AssertionError, match="must carry"):
        test_privilege_split_job_runs_the_audit_two_container_module(mutated)


#: The pytest targets of the full-chain lane's run step: its own module and
#: nothing else, so the stack it builds once serves exactly the cases written
#: for it (the history proofs among them).
FULL_CHAIN_PYTEST_FILES = (FULL_CHAIN_TEST_FILE,)
FULL_CHAIN_PLAYWRIGHT_STEP = "Install Playwright chromium"


def _pytest_targets(run: str) -> tuple[str, ...]:
    """The ``tests/...py`` paths a step's ``pytest`` invocation names, in order."""
    return tuple(re.findall(r"(tests/[\w/.-]+\.py)", run))


def test_full_chain_auth_lane_runs_exactly_its_own_module(workflow: dict[str, Any]) -> None:
    run = _find_named_step(workflow, FULL_CHAIN_JOB, FULL_CHAIN_RUN_STEP)["run"]
    assert _pytest_targets(run) == FULL_CHAIN_PYTEST_FILES, (
        f"'{FULL_CHAIN_JOB}' runs {_pytest_targets(run)}; its stack is built for "
        f"{FULL_CHAIN_PYTEST_FILES} alone"
    )


def test_full_chain_auth_lane_runs_exactly_its_own_module__mutation_adds_a_file() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, FULL_CHAIN_JOB, FULL_CHAIN_RUN_STEP)
    step["run"] = step["run"].replace(
        FULL_CHAIN_TEST_FILE, f"{FULL_CHAIN_TEST_FILE} {RECORD_E2E_FILE}"
    )
    with pytest.raises(AssertionError, match="alone"):
        test_full_chain_auth_lane_runs_exactly_its_own_module(mutated)


def test_full_chain_auth_lane_installs_chromium_before_its_module(
    workflow: dict[str, Any],
) -> None:
    """The history proofs drive a real browser against the lane's stack."""
    steps = _jobs(workflow)[FULL_CHAIN_JOB]["steps"]
    names = [step.get("name") for step in steps]
    assert FULL_CHAIN_PLAYWRIGHT_STEP in names, f"'{FULL_CHAIN_JOB}' installs no browser"
    install = steps[names.index(FULL_CHAIN_PLAYWRIGHT_STEP)]
    assert re.search(r"playwright install\b[^\n]*\bchromium\b", install.get("run", "")), install
    assert names.index(FULL_CHAIN_PLAYWRIGHT_STEP) < names.index(FULL_CHAIN_RUN_STEP), (
        f"'{FULL_CHAIN_JOB}' installs the browser after the module runs"
    )


def test_full_chain_auth_lane_installs_chromium_before_its_module__mutation_drops_it() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[FULL_CHAIN_JOB]
    job["steps"] = [s for s in job["steps"] if s.get("name") != FULL_CHAIN_PLAYWRIGHT_STEP]
    with pytest.raises(AssertionError, match="installs no browser"):
        test_full_chain_auth_lane_installs_chromium_before_its_module(mutated)


def test_full_chain_auth_lane_caps_and_reads_the_playwright_install(
    workflow: dict[str, Any],
) -> None:
    """A trickling apt mirror has to fail the install in minutes, not after the
    lane's 85; the Playwright cache is restored before it and never saved here,
    so this lane cannot write a second copy of what the browser lane stores."""
    steps = _jobs(workflow)[FULL_CHAIN_JOB]["steps"]
    names = [step.get("name") for step in steps]
    install = names.index(FULL_CHAIN_PLAYWRIGHT_STEP)
    cap = steps[install].get("timeout-minutes")
    assert isinstance(cap, int) and cap <= 10, f"'{FULL_CHAIN_JOB}' install cap is {cap!r}"
    uses = [str(step.get("uses", "")) for step in steps]
    restores = [i for i, u in enumerate(uses) if u.startswith("actions/cache/restore@")]
    assert len(restores) == 1 and restores[0] < install, (
        f"'{FULL_CHAIN_JOB}' restores the Playwright cache at {restores}, install at {install}"
    )
    assert not any(u.startswith(("actions/cache/save@", "actions/cache@")) for u in uses), (
        f"'{FULL_CHAIN_JOB}' saves a cache of its own"
    )


def test_full_chain_auth_lane_caps_and_reads_the_playwright_install__mutation_uncapped() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, FULL_CHAIN_JOB, FULL_CHAIN_PLAYWRIGHT_STEP)["timeout-minutes"]
    with pytest.raises(AssertionError, match="install cap"):
        test_full_chain_auth_lane_caps_and_reads_the_playwright_install(mutated)


def test_full_chain_auth_lane_caps_and_reads_the_playwright_install__mutation_saves() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[FULL_CHAIN_JOB]["steps"]
    steps.append({"uses": "actions/cache/save@v6", "with": {"path": "~/apt-archives"}})
    with pytest.raises(AssertionError, match="saves a cache"):
        test_full_chain_auth_lane_caps_and_reads_the_playwright_install(mutated)


def test_full_chain_auth_lane_outbudgets_the_single_build_lanes(workflow: dict[str, Any]) -> None:
    """The lane builds BOTH real framework images — the deployed sidecar
    Dockerfile and the production project image — where each sibling below
    builds one (the cold single-build figure is in docs/source/contributing/workflow.rst,
    "Measured CI Figures"). Held to the SAME cap as a one-build lane, the worst legal in-test path
    runs past the ceiling and the lane reds on wall clock rather than on
    anything it asserts. What is pinned is the relation, not the minute counts:
    strictly more work must carry strictly more budget, at both the job cap and
    the step cap under it."""
    jobs = _jobs(workflow)
    job_cap = jobs[FULL_CHAIN_JOB]["timeout-minutes"]
    step_cap = _sole_heavy_step(jobs[FULL_CHAIN_JOB])["timeout-minutes"]
    for sibling in SINGLE_BUILD_AUTH_JOBS:
        sibling_job = _lane_job(workflow, sibling)
        sibling_job_cap = sibling_job["timeout-minutes"]
        sibling_step_cap = _sole_heavy_step(sibling_job)["timeout-minutes"]
        assert job_cap > sibling_job_cap, (
            f"'{FULL_CHAIN_JOB}' builds two images where '{sibling}' builds one, but "
            f"carries the same or less job budget ({job_cap} vs {sibling_job_cap} minutes)"
        )
        assert step_cap > sibling_step_cap, (
            f"'{FULL_CHAIN_JOB}''s pytest step carries the same or less budget than "
            f"'{sibling}''s ({step_cap} vs {sibling_step_cap} minutes)"
        )


def test_full_chain_auth_lane_outbudgets_the_single_build_lanes__mutation_back_to_sibling_cap() -> (
    None
):
    """The shipped-before state: two builds held to a one-build lane's ceiling."""
    mutated = copy.deepcopy(_load_workflow())
    sibling = _lane_job(mutated, SINGLE_BUILD_AUTH_JOBS[0])
    job = _jobs(mutated)[FULL_CHAIN_JOB]
    job["timeout-minutes"] = sibling["timeout-minutes"]
    _sole_heavy_step(job)["timeout-minutes"] = _sole_heavy_step(sibling)["timeout-minutes"]
    with pytest.raises(AssertionError, match="job budget"):
        test_full_chain_auth_lane_outbudgets_the_single_build_lanes(mutated)


#: The full-chain lane's measured caps, in minutes: the job, and its one pytest
#: step under it. The wall clock they were sized against is in
#: docs/source/contributing/workflow.rst, "Measured CI Figures"; a change to
#: either is a re-measurement.
FULL_CHAIN_JOB_CAP = 85
FULL_CHAIN_STEP_CAP = 75


def test_full_chain_auth_lane_caps_are_the_measured_ones(workflow: dict[str, Any]) -> None:
    job = _jobs(workflow)[FULL_CHAIN_JOB]
    caps = (job["timeout-minutes"], _sole_heavy_step(job)["timeout-minutes"])
    assert caps == (FULL_CHAIN_JOB_CAP, FULL_CHAIN_STEP_CAP), (
        f"'{FULL_CHAIN_JOB}' carries caps {caps}, not the measured "
        f"{(FULL_CHAIN_JOB_CAP, FULL_CHAIN_STEP_CAP)}: re-measure the lane and pin both"
    )


def test_full_chain_auth_lane_caps_are_the_measured_ones__mutation_step_cap() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _sole_heavy_step(_jobs(mutated)[FULL_CHAIN_JOB])["timeout-minutes"] = FULL_CHAIN_STEP_CAP + 1
    with pytest.raises(AssertionError, match="re-measure"):
        test_full_chain_auth_lane_caps_are_the_measured_ones(mutated)


#: The full-chain lane's cleanup and what its history page leaves: the page's
#: container, a compose service of the project (``<project>-history``), and the
#: project image ``osprey up`` builds, which the page runs
#: (``tests/e2e/test_full_chain_auth.py`` pins the render's tag).
FULL_CHAIN_CLEANUP_STEP = "Clean up any stranded full-chain-auth resources"
FULL_CHAIN_PROJECT = "osprey-e2e-full-chain-auth"
FULL_CHAIN_PROJECT_IMAGE = "osprey-e2e-full-chain-auth:local"


def test_full_chain_auth_cleanup_removes_the_history_page_and_its_image(
    workflow: dict[str, Any],
) -> None:
    trace = _cleanup_trace(_cleanup_step_run(workflow, FULL_CHAIN_JOB, FULL_CHAIN_CLEANUP_STEP))
    assert FULL_CHAIN_PROJECT in _compose_downs(trace), (
        f"'{FULL_CHAIN_CLEANUP_STEP}' never tears down {FULL_CHAIN_PROJECT}, whose "
        f"history service is the page"
    )
    assert FULL_CHAIN_PROJECT_IMAGE in _IMAGE_REMOVAL.findall(trace), (
        f"'{FULL_CHAIN_CLEANUP_STEP}' never removes the history page's image "
        f"{FULL_CHAIN_PROJECT_IMAGE}"
    )


def test_full_chain_auth_cleanup_removes_the_history_page_and_its_image__mutation_drops_rmi() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, FULL_CHAIN_JOB, FULL_CHAIN_CLEANUP_STEP)
    original = step["run"]
    step["run"] = original.replace(f"--image {FULL_CHAIN_PROJECT_IMAGE} ", "")
    assert step["run"] != original, "no project-image removal — mutation is stale"
    with pytest.raises(AssertionError, match="history page's image"):
        test_full_chain_auth_cleanup_removes_the_history_page_and_its_image(mutated)


# ---------------------------------------------------------------------------
# Model-spending lanes: `full-ci` on a pull request, the revalidation dispatch on main
# ---------------------------------------------------------------------------
#
# The SPENDING_LANES jobs drive real Claude sessions through the gateway.
# Their cost scales as turns x context times push volume (the measurement is
# recorded in docs/source/contributing/workflow.rst, "Model-Spending Lanes"),
# so the lever is WHEN, not WHAT: each of these lanes runs on a labeled PR or on
# the revalidation dispatch — and on nothing else. Both arms are pinned
# below, and so is the absence of a third: ci.yml has no schedule arm and no
# `schedule` trigger. Main's nightly run is the revalidation dispatch, started
# by main-full-ci.yml, which spends nothing itself, dispatches only when main
# has moved, and turns a red into an issue. Dropping the label clause is the
# other regression — the lane is back on every push, and so is the bill.

#: Each spending lane to the prefix of its rendered job name: the lanes the
#: LANES tables mark ``why="models"``, held below against ci.yml and release.yml.
SPENDING_PREFIXES = check_set.kit.spending(check_set.LANES)
#: The spending lane ids: a job id, or a cell's ``lane:`` in a job hosting several lanes.
SPENDING_LANES = frozenset(SPENDING_PREFIXES)
#: The ci.yml jobs that run the spending lanes.
SPENDING_JOBS = frozenset(lane.job for lane in check_set.LANES if lane.id in SPENDING_LANES)
# Lanes that carry the secret but spend nothing worth gating: the two benchmark
# jobs run only on a deliberate run_benchmarks dispatch, never on a PR. A NEW
# secret-bearing lane must be listed in one set or the other, on purpose. A lane
# that calls a model on a PR is a spending lane, however cheap the call:
# dockerfile-e2e's one agent turn moved to dockerfile-agent-e2e for that reason.
# A lane that needs a key only to pass a preflight gets a placeholder, as
# deploy-e2e does, and holds no secret at all.
NON_SPENDING_KEY_LANES = frozenset({BENCHMARKS_JOB, TIER2_JOB})
FULL_CI_LABEL_CLAUSE = "contains(github.event.pull_request.labels.*.name, 'full-ci')"
SCHEDULE_ARM = "github.event_name == 'schedule'"
# The pre-gating shape: the PR conjunction closed right after the actor guard.
# Its absence is what proves the label clause sits INSIDE that conjunction,
# not OR-ed beside it (where it would admit every PR again).
_UNLABELED_PR_ARM_CLOSE = "&& github.event.pull_request.user.login != 'dependabot[bot]')"


def _secret_bearing_jobs(wf: dict[str, Any]) -> set[str]:
    return {name for name in _jobs(wf) if _job_declares_secret(wf, name, SECRET_TOKEN)}


def test_every_secret_bearing_lane_declares_its_spend_posture(workflow: dict[str, Any]) -> None:
    """A lane that holds the gateway key is either a spending lane (label /
    revalidation) or listed as holding it without spending. No third category: a new
    agentic lane that nobody classifies would run on every push by default,
    which is exactly how the bill got where it was."""
    unclassified = _secret_bearing_jobs(workflow) - SPENDING_JOBS - NON_SPENDING_KEY_LANES
    assert unclassified == set(), (
        f"secret-bearing lanes with no declared posture: {sorted(unclassified)}"
    )
    # and the classification is not stale the other way either
    assert SPENDING_JOBS <= _secret_bearing_jobs(workflow)


def test_every_secret_bearing_lane_declares_its_spend_posture__mutation_adds_unclassified_lane() -> (
    None
):
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"]["new-agentic-lane"] = copy.deepcopy(mutated["jobs"][DISPATCH_STACK_JOB])
    with pytest.raises(AssertionError, match="no declared posture"):
        test_every_secret_bearing_lane_declares_its_spend_posture(mutated)


@pytest.mark.parametrize("lane", sorted(SPENDING_LANES))
def test_spending_lane_runs_only_under_label_or_revalidation(
    workflow: dict[str, Any], lane: str
) -> None:
    """Both arms, no schedule arm, and the label INSIDE the pull-request arm."""
    condition = _lane_job(workflow, lane)["if"]
    assert FULL_CI_LABEL_CLAUSE in condition, f"{lane}: no full-ci label clause"
    assert SCHEDULE_ARM not in condition, f"{lane}: schedule arm — an unattended run"
    assert _DEPENDABOT_GUARD in condition, f"{lane}: Dependabot guard dropped"
    assert "workflow_dispatch" in condition, f"{lane}: dispatch arm dropped"
    assert _UNLABELED_PR_ARM_CLOSE not in condition, (
        f"{lane}: the pull-request arm closes before the label clause — "
        "an unlabeled PR would run this lane again"
    )


def test_spending_lane_gating__mutation_drops_the_label_clause() -> None:
    """The regression that restores the bill: the PR arm admits every push."""
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[DISPATCH_STACK_JOB]
    job["if"] = job["if"].replace(f"\n  && {FULL_CI_LABEL_CLAUSE}", "")
    assert FULL_CI_LABEL_CLAUSE not in job["if"], "mutation is stale"
    with pytest.raises(AssertionError, match="label clause|closes before"):
        test_spending_lane_runs_only_under_label_or_revalidation(mutated, SCAN_AGENTIC_JOB)


def test_spending_lane_gating__mutation_ors_the_label_beside_the_pr_arm() -> None:
    """The subtler regression: the clause is present but OR-ed outside the
    pull-request conjunction, which admits every same-repo PR exactly as
    before and reads as gated."""
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[DISPATCH_STACK_JOB]
    job["if"] = job["if"].replace(
        f"\n  && {FULL_CI_LABEL_CLAUSE})", f")\n|| {FULL_CI_LABEL_CLAUSE}"
    )
    assert _UNLABELED_PR_ARM_CLOSE in job["if"], "mutation is stale"
    with pytest.raises(AssertionError, match="closes before the label clause"):
        test_spending_lane_runs_only_under_label_or_revalidation(mutated, SCAN_AGENTIC_JOB)


def test_spending_lane_gating__mutation_adds_a_schedule_arm() -> None:
    """The other failure: a lane that runs unattended."""
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)["agentic-per-preset"]
    job["if"] = job["if"] + f" || {SCHEDULE_ARM}"
    with pytest.raises(AssertionError, match="schedule arm"):
        test_spending_lane_runs_only_under_label_or_revalidation(mutated, "agentic-per-preset")


def test_spending_lanes_name_no_base_ref(workflow: dict[str, Any]) -> None:
    """The label is the only pull-request gate on a spending lane: no clause
    names the base branch. Widening the workflow trigger to another base
    therefore cannot start a spending lane on an unlabeled pull request."""
    scoped = sorted(job for job in SPENDING_JOBS if "base.ref" in _jobs(workflow)[job]["if"])
    assert scoped == [], f"spending lanes whose if: names a base ref: {scoped}"


def test_spending_lanes_name_no_base_ref__mutation_adds_an_integration_base() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[DISPATCH_STACK_JOB]
    job["if"] = job["if"] + " || startsWith(github.event.pull_request.base.ref, 'integration/')"
    with pytest.raises(AssertionError, match="names a base ref"):
        test_spending_lanes_name_no_base_ref(mutated)


def test_workflow_has_no_schedule_trigger(workflow: dict[str, Any]) -> None:
    """ci.yml keeps no cron: every run is a push, a pull request or a
    dispatch. The schedule lives in main-full-ci.yml, which spends nothing
    itself and dispatches the revalidation run only when main moved, so a
    cron here would be a second, ungated spender. The lane `if:` checks above
    pin the arm, this pins the event."""
    assert "schedule" not in workflow[True], "workflow declares a schedule trigger"


def test_workflow_has_no_schedule_trigger__mutation_adds_a_cron() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated[True]["schedule"] = [{"cron": "0 7 * * *"}]
    with pytest.raises(AssertionError, match="schedule trigger"):
        test_workflow_has_no_schedule_trigger(mutated)


def test_secret_free_lanes_keep_the_per_pr_shape(workflow: dict[str, Any]) -> None:
    """deploy-e2e and dockerfile-e2e are the per-PR proof that a render builds
    and boots; they cost runner minutes, not tokens, and must not hide behind
    the label (dockerfile-agent-e2e carries the image's one model call)."""
    for lane in ("deploy-e2e", "dockerfile-e2e"):
        condition = _jobs(workflow)[lane]["if"]
        assert FULL_CI_LABEL_CLAUSE not in condition, f"{lane}: label-gated but spends nothing"
        assert "pull_request" in condition


def test_secret_free_lanes_keep_the_per_pr_shape__mutation_gates_deploy_by_label() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)["deploy-e2e"]["if"] = _jobs(mutated)[DISPATCH_STACK_JOB]["if"]
    with pytest.raises(AssertionError, match="spends nothing"):
        test_secret_free_lanes_keep_the_per_pr_shape(mutated)


# The Dockerfile image is proven in two lanes: dockerfile-e2e, every same-repo
# PR, holds no key and runs the model-free module; dockerfile-agent-e2e, a
# spending lane, runs the one module that drives an agent turn through the
# image. The split is by file, so the model-free lane cannot skip its way past
# the turn: the turn is not in what it runs.

DOCKERFILE_MODULE = "tests/e2e/test_dockerfile_e2e.py"
DOCKERFILE_AGENT_MODULE = "tests/e2e/test_dockerfile_agent_e2e.py"
_MODEL_MARK = "requires_als_apg"


def _pytest_modules(wf: dict[str, Any], job: str) -> list[str]:
    """Every ``tests/`` path a pytest call in *job* names, in step order."""
    runs = [str(step.get("run", "")) for step in _jobs(wf)[job]["steps"]]
    return [
        path
        for run in runs
        if "pytest" in run
        for path in re.findall(r"(?<![=\w/])tests/[\w./-]+\.py\b", run)
    ]


def _model_marked_tests(module: str) -> dict[str, bool]:
    """Each test function in *module* to whether it carries ``requires_als_apg``."""
    tree = ast.parse((REPO_ROOT / module).read_text())
    return {
        node.name: any(_MODEL_MARK in ast.unparse(d) for d in node.decorator_list)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    }


def test_the_dockerfile_agent_turn_runs_only_in_its_spending_lane(
    workflow: dict[str, Any] | None = None,
) -> None:
    wf = workflow if workflow is not None else _load_workflow()
    assert DOCKERFILE_AGENT_JOB in SPENDING_LANES, "the agent turn is not a spending lane"
    assert _pytest_modules(wf, DOCKERFILE_E2E_JOB) == [DOCKERFILE_MODULE]
    assert _pytest_modules(wf, DOCKERFILE_AGENT_JOB) == [DOCKERFILE_AGENT_MODULE], (
        f"{DOCKERFILE_AGENT_JOB} runs {_pytest_modules(wf, DOCKERFILE_AGENT_JOB)}"
    )
    assert "secrets." not in json.dumps(_jobs(wf)[DOCKERFILE_E2E_JOB]), (
        f"{DOCKERFILE_E2E_JOB} holds a secret"
    )
    free, agent = (
        _model_marked_tests(DOCKERFILE_MODULE),
        _model_marked_tests(DOCKERFILE_AGENT_MODULE),
    )
    assert free and not any(free.values()), f"a model-calling test in {DOCKERFILE_MODULE}"
    assert agent and all(agent.values()), f"an unmarked test in {DOCKERFILE_AGENT_MODULE}"
    # The turn skips without the key, so the lane fails on any skip: NO_SKIPS_GATED holds it.
    assert DOCKERFILE_AGENT_JOB in NO_SKIPS_GATED, f"{DOCKERFILE_AGENT_JOB} has no skip gate"


def test_the_dockerfile_agent_turn__mutation_hands_the_model_free_lane_the_key() -> None:
    mutated = _load_workflow()
    step = _find_named_step(mutated, DOCKERFILE_E2E_JOB, "Run Dockerfile E2E")
    step.setdefault("env", {})["ALS_APG_API_KEY"] = "${{ secrets.ALS_APG_API_KEY }}"
    with pytest.raises(AssertionError, match="holds a secret"):
        test_the_dockerfile_agent_turn_runs_only_in_its_spending_lane(mutated)


def test_the_dockerfile_agent_turn__mutation_runs_both_modules_in_the_model_free_lane() -> None:
    mutated = _load_workflow()
    step = _find_named_step(mutated, DOCKERFILE_E2E_JOB, "Run Dockerfile E2E")
    step["run"] = step["run"].replace(DOCKERFILE_MODULE, "tests/e2e/test_dockerfile_*.py")
    step["run"] += f" {DOCKERFILE_AGENT_MODULE}"
    with pytest.raises(AssertionError):
        test_the_dockerfile_agent_turn_runs_only_in_its_spending_lane(mutated)


# ---------------------------------------------------------------------------
# The write token sits in one job that runs no code under test
# ---------------------------------------------------------------------------
#
# The workflow token is read-only, and no job but the canceller (actions: write),
# the deploy layer-cache warm-up (packages: write) and the baseline push widens
# it. The warm-up runs repo code, but only on pushes to main: merged code, never
# a PR's, holds its token, and the builds that run under it never read the
# credential (BuildKit uses it for the registry push alone). visual-theming-agent renders the Linux
# baselines from the PR's code, so its checkout keeps no credentials;
# visual-baselines-push, the only job with a write scope, checks out the PR
# branch, downloads what the test job uploaded and commits it through the
# pinned auto-commit action, and runs no step of its own.

BASELINE_ARTIFACT = "visual-baselines-linux"
BASELINE_DIR = "tests/interfaces/design_system/baselines"
#: The push job's one step of its own: pure git, it skips the push when the branch moved.
BASELINE_HEAD_GUARD = "Skip the commit if the branch moved past the rendered commit"
_PUSH_JOB_ACTIONS = (
    "actions/checkout@",
    "actions/download-artifact@",
    "stefanzweifel/git-auto-commit-action@",
)
_SAME_REPO_PR_CLAUSES = (
    "github.event_name == 'pull_request'",
    "github.event.pull_request.head.repo.full_name == github.repository",
)


def _write_scopes(wf: dict[str, Any]) -> dict[str, set[str]]:
    """``{job: write scopes}`` for each job of *wf* that holds any."""
    return {
        name: scopes
        for name, job in wf["jobs"].items()
        if (scopes := {s for s, v in (job.get("permissions") or {}).items() if v == "write"})
    }


def _step_using(job: dict[str, Any], action: str) -> dict[str, Any]:
    steps = [s for s in job["steps"] if str(s.get("uses", "")).startswith(action)]
    assert len(steps) == 1, f"expected one {action} step, found {len(steps)}"
    return steps[0]


def test_only_the_baseline_push_job_can_write_and_it_runs_no_repo_code(
    workflow: dict[str, Any] | None = None,
) -> None:
    wf = workflow if workflow is not None else _load_workflow()
    assert wf["permissions"] == {"contents": "read"}, "the workflow token is not read-only"
    # The canceller's actions: write cancels the run and nothing else (pinned with it).
    assert _write_scopes(wf) == {
        BASELINE_PUSH_JOB: {"contents"},
        CANCEL_JOB: {"actions"},
        DEPLOY_CACHE_WARMUP_JOB: {"packages"},
    }, f"write scopes outside the push job: {_write_scopes(wf)}"
    # The warm-up's packages: write is merged code's alone.
    assert _jobs(wf)[DEPLOY_CACHE_WARMUP_JOB].get("if") == QMD_WARMUP_CONDITION, (
        f"{DEPLOY_CACHE_WARMUP_JOB} holds packages: write on more than pushes to main"
    )
    persisting = [
        name
        for name, job in _jobs(wf).items()
        if name != BASELINE_PUSH_JOB
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
        and (step.get("with") or {}).get("persist-credentials") is not False
    ]
    assert persisting == [], f"checkouts that keep the token in the git config: {persisting}"
    push = _jobs(wf)[BASELINE_PUSH_JOB]
    own = [s for s in push["steps"] if "uses" not in s]
    assert [s.get("name") for s in own] == [BASELINE_HEAD_GUARD], (
        f"the push job runs steps of its own: {[s.get('name') for s in own]}"
    )
    assert [str(s["uses"]).split("@")[0] + "@" for s in push["steps"] if "uses" in s] == list(
        _PUSH_JOB_ACTIONS
    )
    # The one step of its own is git and shell builtins: nothing the PR could have changed runs
    # under the write token.
    commands = {
        line.split()[0]
        for line in own[0]["run"].splitlines()
        if line.strip() and not line.lstrip().startswith(("if ", "else", "fi", "head="))
    }
    assert commands <= {"echo"}, f"the guard runs {commands}"
    head_lines = [s.strip() for s in own[0]["run"].splitlines() if s.lstrip().startswith("head=")]
    assert head_lines == ['head="$(git rev-parse HEAD)"'], f"the guard runs {head_lines}"
    assert "${{" not in own[0]["run"], "the guard reads its sha through env:"


def test_only_the_baseline_push_job_can_write__mutation_test_job_writes() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[BROWSER_AGENT_JOB]["permissions"] = {"contents": "write"}
    with pytest.raises(AssertionError, match="write scopes outside the push job"):
        test_only_the_baseline_push_job_can_write_and_it_runs_no_repo_code(mutated)


def test_only_the_baseline_push_job_can_write__mutation_warmup_runs_on_prs() -> None:
    mutated = _load_workflow()
    job = _jobs(mutated)[DEPLOY_CACHE_WARMUP_JOB]
    job["if"] = f"{job['if']} || github.event_name == 'pull_request'"
    with pytest.raises(AssertionError, match="more than pushes to main"):
        test_only_the_baseline_push_job_can_write_and_it_runs_no_repo_code(mutated)


def test_only_the_baseline_push_job_can_write__mutation_test_checkout_persists() -> None:
    mutated = _load_workflow()
    checkout = _step_using(_jobs(mutated)[BROWSER_AGENT_JOB], "actions/checkout@")
    del checkout["with"]["persist-credentials"]
    with pytest.raises(AssertionError, match=BROWSER_AGENT_JOB):
        test_only_the_baseline_push_job_can_write_and_it_runs_no_repo_code(mutated)


def test_only_the_baseline_push_job_can_write__mutation_push_job_runs_repo_code() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[BASELINE_PUSH_JOB]["steps"].insert(
        1, {"name": "Install deps", "run": "uv sync --locked --extra dev"}
    )
    with pytest.raises(AssertionError, match="steps of its own"):
        test_only_the_baseline_push_job_can_write_and_it_runs_no_repo_code(mutated)


#: The test job's step that stages the PNGs the suite added or changed, and its id.
BASELINE_STAGE_STEP = "Stage the baselines the suite wrote"
BASELINE_STAGE_DIR = "${{ runner.temp }}/rendered-baselines"
#: Beyond same-repo PRs: Dependabot's token cannot push, and a run that rendered nothing skips.
_PUSH_ONLY_WHAT_RENDERED_CLAUSES = (
    "github.event.pull_request.user.login != 'dependabot[bot]'",
    f"needs.{BROWSER_AGENT_JOB}.outputs.rendered == 'true'",
)


def test_the_baseline_push_commits_what_the_test_job_rendered(
    workflow: dict[str, Any] | None = None,
) -> None:
    """Same-repo PRs only, after the suites passed and only when they wrote a
    baseline, the staged PNGs laid at the paths they were rendered at, and the
    commit the in-job step made before the split."""
    wf = workflow if workflow is not None else _load_workflow()
    test_job, push = _jobs(wf)[BROWSER_AGENT_JOB], _jobs(wf)[BASELINE_PUSH_JOB]
    assert push["needs"] in (BROWSER_AGENT_JOB, [BROWSER_AGENT_JOB])
    condition = " ".join(str(push["if"]).split())
    assert all(c in condition for c in _SAME_REPO_PR_CLAUSES) and "||" not in condition, (
        f"the push is not gated to same-repo PRs only: {condition}"
    )
    missing = [c for c in _PUSH_ONLY_WHAT_RENDERED_CLAUSES if c not in condition]
    assert missing == [], f"the push runs without {missing}: {condition}"
    stage = _find_named_step(wf, BROWSER_AGENT_JOB, BASELINE_STAGE_STEP)
    assert test_job["outputs"] == {"rendered": f"${{{{ steps.{stage['id']}.outputs.rendered }}}}"}
    assert stage["env"] == {"STAGE": BASELINE_STAGE_DIR}
    assert "git-auto-commit-action" not in json.dumps(test_job), "the test job still pushes"
    upload = _step_using(test_job, "actions/upload-artifact@")["with"]
    download = _step_using(push, "actions/download-artifact@")["with"]
    assert upload["name"] == download["name"] == BASELINE_ARTIFACT
    # The upload's root is the staging dir, so the artifact holds repo-relative paths and the
    # checkout root lays each one where it was rendered.
    assert (upload["path"].rstrip("/"), download["path"]) == (BASELINE_STAGE_DIR, "."), (
        "the artifact is not the staged PNGs laid at their rendered paths"
    )
    checkout = _step_using(push, "actions/checkout@")["with"]
    assert checkout["ref"] == "${{ github.head_ref }}", "the push job checks out another ref"
    commit = _step_using(push, "stefanzweifel/git-auto-commit-action@")
    guard = _find_named_step(wf, BASELINE_PUSH_JOB, BASELINE_HEAD_GUARD)
    assert guard["env"] == {"RENDERED_SHA": "${{ github.event.pull_request.head.sha }}"}
    # Only the head guard gates the download and the commit: the baselines land on the
    # commit that rendered them, or not at all.
    for step in (_step_using(push, "actions/download-artifact@"), commit):
        assert step.get("if") == f"steps.{guard['id']}.outputs.current == 'true'", step.get("name")
    assert commit["with"]["file_pattern"] == f"{BASELINE_DIR}/*.png"
    assert commit["with"]["commit_message"].endswith("[skip ci]")
    assert "branch" not in commit["with"], "the action's default branch is the PR head"


def test_the_baseline_push__mutation_runs_on_a_dispatch() -> None:
    mutated = _load_workflow()
    job = _jobs(mutated)[BASELINE_PUSH_JOB]
    job["if"] = f"({job['if']}) || github.event_name == 'workflow_dispatch'"
    with pytest.raises(AssertionError, match="same-repo PRs only"):
        test_the_baseline_push_commits_what_the_test_job_rendered(mutated)


def test_the_baseline_push__mutation_commits_past_a_moved_branch() -> None:
    mutated = _load_workflow()
    del _step_using(_jobs(mutated)[BASELINE_PUSH_JOB], "stefanzweifel/git-auto-commit-action@")[
        "if"
    ]
    with pytest.raises(AssertionError, match="Commit"):
        test_the_baseline_push_commits_what_the_test_job_rendered(mutated)


def test_the_baseline_push__mutation_guard_runs_repo_code() -> None:
    mutated = _load_workflow()
    guard = _find_named_step(mutated, BASELINE_PUSH_JOB, BASELINE_HEAD_GUARD)
    guard["run"] = "python3 scripts/ci/check_head.py\n" + guard["run"]
    with pytest.raises(AssertionError, match="the guard runs"):
        test_only_the_baseline_push_job_can_write_and_it_runs_no_repo_code(mutated)


def test_the_baseline_push__mutation_guard_reads_head_from_repo_code() -> None:
    mutated = _load_workflow()
    guard = _find_named_step(mutated, BASELINE_PUSH_JOB, BASELINE_HEAD_GUARD)
    guard["run"] = guard["run"].replace(
        'head="$(git rev-parse HEAD)"', 'head="$(python3 scripts/ci/check_head.py)"'
    )
    with pytest.raises(AssertionError, match="the guard runs"):
        test_only_the_baseline_push_job_can_write_and_it_runs_no_repo_code(mutated)


def test_the_baseline_push__mutation_downloads_elsewhere() -> None:
    mutated = _load_workflow()
    _step_using(_jobs(mutated)[BASELINE_PUSH_JOB], "actions/download-artifact@")["with"]["path"] = (
        BASELINE_DIR
    )
    with pytest.raises(AssertionError, match="rendered paths"):
        test_the_baseline_push_commits_what_the_test_job_rendered(mutated)


def test_the_baseline_push__mutation_uploads_the_whole_tree() -> None:
    mutated = _load_workflow()
    upload = _step_using(_jobs(mutated)[BROWSER_AGENT_JOB], "actions/upload-artifact@")
    upload["with"]["path"] = f"{BASELINE_DIR}/*.png"
    with pytest.raises(AssertionError, match="rendered paths"):
        test_the_baseline_push_commits_what_the_test_job_rendered(mutated)


def test_the_baseline_push__mutation_runs_when_nothing_rendered() -> None:
    mutated = _load_workflow()
    job = _jobs(mutated)[BASELINE_PUSH_JOB]
    clause = _PUSH_ONLY_WHAT_RENDERED_CLAUSES[1]
    job["if"] = str(job["if"]).replace(f" &&\n{clause}", "").replace(f" && {clause}", "")
    assert clause not in job["if"], "no rendered clause in the push condition — mutation is stale"
    with pytest.raises(AssertionError, match="runs without"):
        test_the_baseline_push_commits_what_the_test_job_rendered(mutated)


def _stage_rendered_baselines(
    wf: dict[str, Any], change: Callable[[Path], None]
) -> tuple[set[str], str]:
    """Run the stage step in a scratch repo holding two committed baselines, after
    *change* edits its tree; return the staged paths and the step's outputs."""
    run = _find_named_step(wf, BROWSER_AGENT_JOB, BASELINE_STAGE_STEP)["run"]
    with tempfile.TemporaryDirectory() as tmp:
        repo, stage, out = Path(tmp) / "repo", Path(tmp) / "stage", Path(tmp) / "out"
        baselines = repo / BASELINE_DIR
        baselines.mkdir(parents=True)
        for name in ("kept.png", "changed.png"):
            (baselines / name).write_bytes(b"main")
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo)]
        subprocess.run([*git[:-2], "init", "-q", str(repo)], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-qm", "base"], check=True)
        change(repo)
        subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", run],
            cwd=repo,
            env={**os.environ, "STAGE": str(stage), "GITHUB_OUTPUT": str(out)},
            check=True,
            capture_output=True,
        )
        staged = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()}
        return staged, out.read_text()


def _render_one_new_and_one_changed(repo: Path) -> None:
    (repo / BASELINE_DIR / "changed.png").write_bytes(b"rendered")
    (repo / BASELINE_DIR / "new.png").write_bytes(b"rendered")
    (repo / "elsewhere.png").write_bytes(b"not a baseline")


def test_the_baseline_stage_holds_only_what_the_suite_wrote(
    workflow: dict[str, Any] | None = None,
) -> None:
    """The checkout is the merge commit, so its unchanged baselines are main's: staging
    them would lay main's PNGs over the PR branch. Only a PNG the suite added or
    changed is staged, at its repo-relative path, and a run that wrote none says so."""
    wf = workflow if workflow is not None else _load_workflow()
    staged, outputs = _stage_rendered_baselines(wf, _render_one_new_and_one_changed)
    assert staged == {f"{BASELINE_DIR}/changed.png", f"{BASELINE_DIR}/new.png"}, (
        f"staged beyond what the suite wrote: {sorted(staged)}"
    )
    assert outputs.splitlines() == ["rendered=true"]
    staged, outputs = _stage_rendered_baselines(wf, lambda repo: None)
    assert staged == set(), f"staged beyond what the suite wrote: {sorted(staged)}"
    assert outputs.splitlines() == ["rendered=false"]


def test_the_baseline_stage__mutation_stages_every_baseline() -> None:
    mutated = _load_workflow()
    step = _find_named_step(mutated, BROWSER_AGENT_JOB, BASELINE_STAGE_STEP)
    original = step["run"]
    step["run"] = original.replace(" --others --modified --exclude-standard", " --cached --others")
    assert step["run"] != original, "no ls-files filter in the stage step — mutation is stale"
    with pytest.raises(AssertionError, match="staged beyond"):
        test_the_baseline_stage_holds_only_what_the_suite_wrote(mutated)


def test_workflow_fires_when_the_full_ci_label_is_applied(workflow: dict[str, Any]) -> None:
    """A label clause in a job's ``if:`` is inert unless the workflow subscribes
    to the ``labeled`` activity: with the three default types only, adding
    ``full-ci`` starts nothing and the lanes wait for the next push."""
    types = workflow[True]["pull_request"]["types"]
    assert "labeled" in types, f"pull_request.types must include 'labeled'; got {types}"
    # the defaults survive — the workflow still runs on open / push / reopen
    assert {"opened", "synchronize", "reopened"} <= set(types)


def test_workflow_fires_when_the_full_ci_label_is_applied__mutation_drops_types() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del mutated[True]["pull_request"]["types"]
    with pytest.raises(KeyError):
        test_workflow_fires_when_the_full_ci_label_is_applied(mutated)


def test_workflow_fires_when_the_full_ci_label_is_applied__mutation_drops_labeled() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated[True]["pull_request"]["types"] = ["opened", "synchronize", "reopened"]
    with pytest.raises(AssertionError, match="must include 'labeled'"):
        test_workflow_fires_when_the_full_ci_label_is_applied(mutated)


def test_gate_summary_says_how_to_run_the_skipped_lanes(workflow: dict[str, Any]) -> None:
    """A green gate with skipped lanes prints the one command that runs them: the
    label on an unlabelled pull request, the revalidation dispatch for Dependabot."""
    step = _find_named_step(workflow, GATE_JOB, "Check all jobs status")
    assert step["env"]["HAS_FULL_CI"] == "${{ " + FULL_CI_LABEL_CLAUSE + " }}"
    _, out, summary = _gate_exit(workflow, HAS_FULL_CI="false")
    assert "gh pr edit 7 --add-label full-ci" in summary, out
    _, out, summary = _gate_exit(workflow, HAS_FULL_CI="false", PR_AUTHOR="dependabot[bot]")
    assert "gh workflow run ci.yml --ref some-branch -f revalidate_secret_lanes=true" in summary, (
        out
    )
    assert "--add-label" not in summary, "Dependabot cannot run the lanes with the label"
    _, out, summary = _gate_exit(workflow)
    assert "gh " not in summary, "a labelled pull request ran every lane"


def test_gate_summary_says_how_to_run_the_skipped_lanes__mutation_drops_the_command() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, GATE_JOB, "Check all jobs status")
    step["run"] = step["run"].replace("--add-label full-ci", "")
    with pytest.raises(AssertionError):
        test_gate_summary_says_how_to_run_the_skipped_lanes(mutated)


# ---------------------------------------------------------------------------
# The tag gate in release.yml reads these lanes by their rendered job names
# ---------------------------------------------------------------------------
#
# `release.yml`'s `verify-full-ci` job refuses to publish a tag unless every
# spending lane concluded `success` on the tagged tree, and it finds those
# lanes by matching a prefix of each job's rendered `name:`. That string lives
# in one workflow and is defined in another, so a rename would otherwise go
# unnoticed until it failed a release — which is the worst possible moment.
# Both directions are pinned here: the gate covers every spending lane, and
# every prefix still names exactly one job in ci.yml.

RELEASE_YML = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "release.yml"
RELEASE_GATE_JOB = "verify-full-ci"
#: The gate both release workflows run, and the env var each one lists its lanes in.
GREEN_LANES_SCRIPT = "scripts/ci/require_green_lanes.py"
GREEN_LANES_ENV = "REQUIRED_LANES"


@functools.cache
def _green_lanes_module() -> Any:
    """``scripts/ci/require_green_lanes.py``, loaded by path (``scripts/`` is no package)."""
    path = Path(__file__).resolve().parents[2] / GREEN_LANES_SCRIPT
    spec = importlib.util.spec_from_file_location("require_green_lanes", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gate_step(release: dict[str, Any], job: str) -> dict[str, Any]:
    """The one step of *job* that runs the shared lane gate."""
    steps = [s for s in release["jobs"][job]["steps"] if GREEN_LANES_SCRIPT in s.get("run", "")]
    assert len(steps) == 1, f"{job} must run {GREEN_LANES_SCRIPT} in exactly one step"
    return steps[0]


def _gate_lanes(release: dict[str, Any], job: str) -> dict[str, str]:
    """``{ci.yml job id: rendered-name prefix}`` the gate in *job* requires, read by
    the gate script's own parser so the test and the gate cannot read it apart."""
    step = _gate_step(release, job)
    assert f'--lanes "${GREEN_LANES_ENV}"' in step["run"], (
        f"{job} does not pass ${GREEN_LANES_ENV} to the gate"
    )
    return _green_lanes_module().parse_lanes(step["env"][GREEN_LANES_ENV])


def _required_lane_prefixes() -> dict[str, str]:
    return _gate_lanes(yaml.safe_load(RELEASE_YML.read_text()), RELEASE_GATE_JOB)


def test_the_tag_gate_covers_every_spending_lane() -> None:
    """A lane added to the label gate but not to the tag gate is a lane a
    release can skip silently."""
    assert _required_lane_prefixes() == SPENDING_PREFIXES


def _assert_lane_prefixes_match(
    workflow: dict[str, Any], lanes: dict[str, str], source: str = "release.yml"
) -> None:
    """Each ``{lane id: prefix}`` names its own checks and nothing else.

    A lane id is a job (every cell of it must render under the prefix) or a
    lane cell of a matrix job (that cell alone). No other rendered check, a
    sibling cell included, may start with the prefix, and no prefix may start
    another lane's: either would let one lane's job stand in for another's."""
    rendered = [
        (job_id, name) for job_id, job in _jobs(workflow).items() for name in _rendered_names(job)
    ]
    for lane, prefix in lanes.items():
        nested = sorted(o for o, p in lanes.items() if o != lane and p.startswith(prefix))
        assert nested == [], f"{lane}: {prefix!r} is ambiguous, it starts the prefix of {nested}"
        own = _lane_names(workflow, lane)
        assert own, f"{lane}: {source} names a lane ci.yml does not run"
        for name in own:
            assert name.startswith(prefix), (
                f"{lane}: {source} looks for {prefix!r}, ci.yml renders {name!r}"
            )
        others = sorted({j for j, name in rendered if name not in own and name.startswith(prefix)})
        assert others == [], f"{prefix!r} also matches {others}"


#: The one conditional a check name holds, ``build-boot-smoke``'s Python suffix:
#: ``${{ matrix.<key> != '<text>' && format('<template>', matrix.<key>) || '' }}``.
#: ``a && b || ''`` gives ``b`` when ``a`` holds and ``b`` is not empty, else ``''``.
_NAME_CONDITIONAL_EXPR = re.compile(
    r"\$\{\{\s*matrix\.([\w-]+)\s*(==|!=)\s*'([^']*)'\s*&&\s*"
    r"format\(\s*'([^']*)'\s*,\s*matrix\.([\w-]+)\s*\)\s*\|\|\s*''\s*\}\}"
)


def _render_name(name: str, cell: dict[str, Any]) -> str:
    """*name* as GitHub renders it for *cell*.

    Evaluates bare ``${{ matrix.<key> }}`` terms and the conditional above, and
    nothing else: a name left with another expression is refused rather than
    returned with the expression in it. GitHub compares strings ignoring case, and
    a key the cell lacks is null, which renders as nothing.
    """

    def text(key: str) -> str:
        return str(_substitute(f"${{{{ matrix.{key} }}}}", cell))

    def conditional(match: re.Match[str]) -> str:
        key, operator, literal, template, argument = match.groups()
        holds = (text(key).casefold() == literal.casefold()) == (operator == "==")
        return template.replace("{0}", text(argument)) if holds else ""

    rendered = str(_substitute(_NAME_CONDITIONAL_EXPR.sub(conditional, name), cell))
    assert "${{" not in rendered, (
        f"the check name {name!r} holds an expression this model does not evaluate: {rendered!r}"
    )
    return rendered


def _rendered_names(job: dict[str, Any]) -> list[str]:
    """The check name of each of a job's matrix cells, or of the job when it has none."""
    name = str(job.get("name", ""))
    cells = _cells(job)
    return [_render_name(name, cell) for cell in cells] if cells else [name]


def _lane_names(wf: dict[str, Any], lane: str) -> list[str]:
    """The check names *lane* renders: its own cell's, or every cell of its job."""
    cells = _lane_cells(wf)
    if lane in cells:
        job_id, cell = cells[lane]
        return [_render_name(str(_jobs(wf)[job_id].get("name", "")), cell)]
    return _rendered_names(_jobs(wf)[lane]) if lane in _jobs(wf) else []


def test_the_tag_gate_names_match_the_rendered_job_names(workflow: dict[str, Any]) -> None:
    """Each prefix identifies its own lane and nothing else. The matrix lane
    renders a job for every preset, so a prefix is the only stable handle."""
    _assert_lane_prefixes_match(workflow, _required_lane_prefixes())


def test_the_tag_gate_names_match__mutation_renames_a_lane() -> None:
    """The regression this exists for: ci.yml renames a lane, release.yml is
    left looking for a job that no run will ever contain, and the gate then
    fails a release instead of a test."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)["nextcloud-talk-bridge-e2e"]["name"] = "Nextcloud (Talk bridge)"
    with pytest.raises(AssertionError, match="release.yml looks for"):
        test_the_tag_gate_names_match_the_rendered_job_names(mutated)


def test_the_tag_gate_names_match__mutation_renames_a_cell() -> None:
    """A spending cell renamed in ci.yml: its lane's prefix finds no job."""
    mutated = copy.deepcopy(_load_workflow())
    _cell_entry(mutated, SCAN_AGENTIC_JOB)["name"] = "Plan Stack Agentic"
    with pytest.raises(AssertionError, match=f"{SCAN_AGENTIC_JOB}: release.yml looks for"):
        test_the_tag_gate_names_match_the_rendered_job_names(mutated)


def test_the_tag_gate_names_match__mutation_a_sibling_cell_takes_a_prefix() -> None:
    """A cell of the same job rendering under another cell's prefix is a match too."""
    mutated = copy.deepcopy(_load_workflow())
    entry = _cell_entry(mutated, "dispatch-overlay-e2e")
    entry["name"] = "Host Record overlay"
    with pytest.raises(AssertionError, match=re.escape(f"also matches ['{DISPATCH_STACK_JOB}']")):
        _assert_lane_prefixes_match(
            mutated, {"host-record-e2e": SPENDING_PREFIXES["host-record-e2e"]}
        )


def test_the_tag_gate_names_match__mutation_an_ambiguous_prefix() -> None:
    """A prefix that starts another lane's prefix matches that lane's job as well."""
    lanes = {**_required_lane_prefixes(), "dispatch-deploy-e2e": "Dispatch Stack E2E"}
    with pytest.raises(AssertionError, match="is ambiguous"):
        _assert_lane_prefixes_match(_load_workflow(), lanes)


def test_the_tag_gate_names_match__mutation_a_cell_renders_another_lanes_prefix() -> None:
    """A matrix cell is a check of its own, so its rendered name counts as a match too.

    The stack cells render under the job's fixed ``Stack E2E — `` prefix, so the
    mutation that reaches another lane's prefix is one to the job's template."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[STACK_JOB]["name"] = "E2E Tests — ${{ matrix.name }}"
    with pytest.raises(AssertionError, match=re.escape(f"also matches ['{STACK_JOB}']")):
        test_the_tag_gate_names_match_the_rendered_job_names(mutated)


def test_every_cell_of_a_spending_matrix_job_is_a_spending_lane(
    workflow: dict[str, Any] | None = None,
) -> None:
    """A job hosting several spending lanes is never one lane: each cell is a
    spending lane of its own, so the gates require it by its own prefix, and a
    cell LANES does not name would be a cell no gate requires."""
    wf = workflow if workflow is not None else _load_workflow()
    hosted: dict[str, set[str]] = {}
    for lane in check_set.LANES:
        if lane.id != lane.job:
            hosted.setdefault(lane.job, set()).add(lane.id)
    assert hosted, "no job hosts several lanes: drop this test with the last one"
    for job_id, ids in hosted.items():
        lanes = {_cell_lane(job_id, cell) for cell in _cells(_jobs(wf)[job_id])}
        assert lanes == ids, f"{job_id}: cells {sorted(lanes)} but LANES names {sorted(ids)}"
        spending = {i for i in ids if i in SPENDING_PREFIXES}
        assert spending in (set(), ids), f"{job_id}: only {sorted(spending)} of its cells spend"


def test_every_cell_of_a_spending_matrix_job__mutation_adds_an_unregistered_cell() -> None:
    mutated = copy.deepcopy(_load_workflow())
    include = _jobs(mutated)[DISPATCH_STACK_JOB]["strategy"]["matrix"]["include"]
    include.append({**include[0], "lane": "new-dispatch-e2e", "name": "New"})
    with pytest.raises(AssertionError, match="but LANES names"):
        test_every_cell_of_a_spending_matrix_job_is_a_spending_lane(mutated)


def test_the_tag_gate_requires_every_dispatch_stack_cell() -> None:
    """Each dispatch cell is a lane the gate requires by its own name: one red
    or skipped cell is that lane missing, and a skipped matrix job, which GitHub
    renders once with its name template unexpanded, satisfies none of them."""
    wf = _load_workflow()
    lanes = {
        lane: prefix
        for lane, prefix in _required_lane_prefixes().items()
        if _host(wf, lane) == DISPATCH_STACK_JOB
    }
    assert set(lanes) == {
        _cell_lane(DISPATCH_STACK_JOB, c) for c in _cells(_jobs(wf)[DISPATCH_STACK_JOB])
    }
    gate = _green_lanes_module()
    cells = [
        {"name": name, "conclusion": "success"}
        for name in _rendered_names(_jobs(wf)[DISPATCH_STACK_JOB])
    ]
    assert len(cells) == len(lanes) == 5
    assert gate.missing_lanes(cells, lanes) == {}
    cells[3]["conclusion"] = "skipped"
    assert gate.missing_lanes(cells, lanes) == {"host-record-e2e": "skipped"}
    skipped_job = [{"name": _jobs(wf)[DISPATCH_STACK_JOB]["name"], "conclusion": "skipped"}]
    assert gate.missing_lanes(skipped_job, lanes) == dict.fromkeys(lanes, "no such job in the run")


RELEASE_FLOOR_JOB = "verify-component-floors"
RELEASE_FLOOR_PLAN = "Plan the component floors"
RELEASE_FLOOR_INSTALL = "Install the built wheels with every floor together"
RELEASE_FLOOR_SCAN = "Scan the built framework for component names the floors lack"
#: The scan step's interpreter, swapped for a stand-in when a test runs the step.
RELEASE_FLOOR_PYTHON = "/tmp/floor-check/bin/python -I"


def _release_floor_step(release: dict[str, Any], name: str) -> dict[str, Any]:
    return next(s for s in release["jobs"][RELEASE_FLOOR_JOB]["steps"] if s.get("name") == name)


def _root_requirement(dist: str) -> str:
    """The root pyproject.toml's requirement on ``dist``, as written."""
    deps = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    return next(d for d in deps if canonicalize_name(Requirement(d).name) == dist)


def _root_connectors_floor() -> str:
    (spec,) = Requirement(_root_requirement("osprey-connectors")).specifier
    assert spec.operator == ">=", spec
    return spec.version


def _release_floor_root(
    tmp_path: Path, deps: list[str], *, facility_requires: list[str] | None = None
) -> Path:
    """A tagged scratch tree for ``compat_matrix.py --root``: ``deps`` as the
    root's dependencies, the connectors window as at HEAD, and a release tag for
    every ``>=`` floor in ``deps``."""
    root = tmp_path / "release-root"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "scratch"\ndependencies = {json.dumps(deps)}\n'
    )
    for dist, listed, retired in (
        ("osprey-facility", [], []),
        ("osprey-connectors", ["2026.11.1"], ["2026.11.0"]),
    ):
        project = ""
        if dist == "osprey-facility" and facility_requires is not None:
            project = (
                f'[project]\nname = "{dist}"\ndependencies = {json.dumps(facility_requires)}\n'
            )
        (root / "packages" / dist).mkdir(parents=True)
        (root / "packages" / dist / "pyproject.toml").write_text(
            f"{project}[tool.{dist}.compat]\nframeworks = {json.dumps(listed)}\n"
            f"retired = {json.dumps(retired)}\n"
        )
    for argv in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "scratch"]):
        subprocess.run([*_SCRATCH_GIT, "-C", str(root), *argv], check=True, timeout=60)
    tags = ["v2026.11.0", "v2026.11.1"]
    for dep in deps:
        requirement = Requirement(dep)
        tags += [
            f"{requirement.name}-v{s.version}" for s in requirement.specifier if s.operator == ">="
        ]
    for tag in tags:
        subprocess.run([*_SCRATCH_GIT, "-C", str(root), "tag", tag], check=True, timeout=60)
    return root


class _FloorPlan(NamedTuple):
    returncode: int
    log: str
    outputs: dict[str, str]


def _run_release_floor_plan(release: dict[str, Any], root: Path) -> _FloorPlan:
    """The job's plan step, run as written in ``root`` with this checkout's scripts."""
    script = _release_floor_step(release, RELEASE_FLOOR_PLAN)["run"].replace(
        "scripts/ci", str(REPO_ROOT / "scripts" / "ci")
    )
    output = root.parent / "github-output"
    output.write_text("")
    env = {**os.environ, "GITHUB_OUTPUT": str(output)}
    done = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return _FloorPlan(done.returncode, done.stdout + done.stderr, outputs)


def _run_release_floor_scan(
    release: dict[str, Any], scans: str, python: str, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """The job's scan step over ``scans``, in this checkout, ``python`` as its interpreter."""
    script = _release_floor_step(release, RELEASE_FLOOR_SCAN)["run"]
    assert RELEASE_FLOOR_PYTHON in script, "the scan no longer runs the floor venv's python -I"
    script = script.replace(RELEASE_FLOOR_PYTHON, python)
    return subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=REPO_ROOT,
        env={**os.environ, **env, "SCANS": scans},
        capture_output=True,
        text=True,
        timeout=600,
    )


def _release_floor_scan_argv(release: dict[str, Any], scans: str, tmp_path: Path) -> dict[str, str]:
    """``{target: the scan's argument line}``, the interpreter a stub that echoes."""
    stub = tmp_path / "echo-python"
    stub.write_text('#!/bin/sh\necho "ARGV $*"\n')
    stub.chmod(0o755)
    done = _run_release_floor_scan(release, scans, '"$SCAN_PYTHON"', {"SCAN_PYTHON": str(stub)})
    assert done.returncode == 0, done.stdout + done.stderr
    lines = [line[5:] for line in done.stdout.splitlines() if line.startswith("ARGV ")]
    return {shlex.split(line)[shlex.split(line).index("--target") + 1]: line for line in lines}


def _release_floor_install_calls(
    release: dict[str, Any], requirements: str, tmp_path: Path
) -> list[str]:
    """Every ``uv`` call the install step makes for ``requirements``, ``uv`` stubbed."""
    bin_dir = tmp_path / "stub-bin"
    bin_dir.mkdir()
    log = tmp_path / "uv-calls"
    (bin_dir / "uv").write_text(f'#!/bin/sh\necho "$*" >> {shlex.quote(str(log))}\n')
    (bin_dir / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "REQUIREMENTS": requirements,
    }
    script = _release_floor_step(release, RELEASE_FLOOR_INSTALL)["run"]
    subprocess.run(["bash", "-e", "-c", script], cwd=tmp_path, env=env, check=True, timeout=60)
    return log.read_text().splitlines()


def test_the_floor_scan_blocks_the_publish_and_runs_as_a_release_scan(tmp_path: Path) -> None:
    """A tag is refused while the framework imports connectors code its floor
    lacks. Without ``--release`` the scan forgives every such import that has a
    stand-in, which is the case the job exists to refuse. Run against a tree
    declaring the root's own requirements, the job holds the connectors scan to
    the root's connectors floor and reads both of its floor consumers."""
    release = _load_release()
    assert RELEASE_FLOOR_JOB in release["jobs"]["publish-to-pypi"]["needs"], (
        f"publish-to-pypi does not wait for {RELEASE_FLOOR_JOB}"
    )
    runs = " ".join(step.get("run", "") for step in release["jobs"][RELEASE_FLOOR_JOB]["steps"])
    assert "scan_framework_imports.py" in runs
    assert "--release" in runs, "the floor scan forgives imports a stand-in covers"
    assert "compat_matrix.py" in runs and '"floor"' in runs, "the scan is not held to the floor"
    deps = [_root_requirement("osprey-connectors"), _root_requirement("osprey-facility")]
    plan = _run_release_floor_plan(release, _release_floor_root(tmp_path, deps))
    assert plan.returncode == 0, plan.log
    floor = _root_connectors_floor()
    assert f"osprey-connectors=={floor}" in plan.outputs["requirements"].split(), (
        "the scan is not held to the floor"
    )
    scanned = _release_floor_scan_argv(release, plan.outputs["scans"], tmp_path)
    assert "osprey_connectors" in scanned, scanned
    argv = shlex.split(scanned["osprey_connectors"])
    assert "--release" in argv, "the floor scan forgives imports a stand-in covers"
    for package in ("osprey", "pyaml_cs_osprey"):
        assert f"--package {package}" in scanned["osprey_connectors"], (
            f"the floor scan does not read {package}"
        )


def test_the_component_floors_plan_needs_the_connectors_floor(
    tmp_path: Path, deps: list[str] | None = None
) -> None:
    """With the root's requirements the plan succeeds and stands osprey-facility
    down with its reason logged, while the root lists it without a floor."""
    if deps is None:
        deps = [_root_requirement("osprey-connectors"), _root_requirement("osprey-facility")]
    plan = _run_release_floor_plan(_load_release(), _release_floor_root(tmp_path, deps))
    assert plan.returncode == 0, f"the floor plan failed: {plan.log}"
    if Requirement(_root_requirement("osprey-facility")).specifier:
        return  # the root declares a facility floor: nothing stands down
    assert "osprey-facility stands down" in plan.log, plan.log
    assert "osprey-facility==" not in plan.outputs["requirements"]


def test_the_component_floors_plan__mutation_removes_the_connectors_floor(tmp_path: Path) -> None:
    deps = ["osprey-connectors", _root_requirement("osprey-facility")]
    with pytest.raises(AssertionError, match="the floor plan failed") as failure:
        test_the_component_floors_plan_needs_the_connectors_floor(tmp_path, deps)
    assert "::error::osprey-connectors" in str(failure.value)


#: A stand-in facility floor, declared only in a scratch root.
STAND_IN_FACILITY_FLOOR = "2026.12.0"


def _armed_release_floor_plan(
    release: dict[str, Any], tmp_path: Path, *, facility_requires: list[str] | None = None
) -> _FloorPlan:
    """The plan over a root that adds ``osprey-facility>=`` the stand-in floor."""
    deps = [_root_requirement("osprey-connectors"), f"osprey-facility>={STAND_IN_FACILITY_FLOOR}"]
    if facility_requires is None:
        facility_requires = [_root_requirement("osprey-connectors")]
    root = _release_floor_root(tmp_path, deps, facility_requires=facility_requires)
    plan = _run_release_floor_plan(release, root)
    assert plan.returncode == 0, plan.log
    return plan


def test_the_component_floors_job_checks_a_declared_facility_floor(
    tmp_path: Path, release: dict[str, Any] | None = None
) -> None:
    """Declaring an ``osprey-facility>=`` floor in the root pyproject.toml is
    all it takes: with no workflow edit the job installs the facility floor
    together with the connectors floor and the framework wheel, and scans the
    facility's floor consumers for its names."""
    release = release if release is not None else _load_release()
    plan = _armed_release_floor_plan(release, tmp_path)
    connectors = f"osprey-connectors=={_root_connectors_floor()}"
    facility = f"osprey-facility=={STAND_IN_FACILITY_FLOOR}"
    assert facility in plan.outputs["requirements"].split(), (
        f"the job does not check the facility floor: {plan.outputs}"
    )
    calls = [
        c
        for c in _release_floor_install_calls(release, plan.outputs["requirements"], tmp_path)
        if "osprey_framework-" in c
    ]
    assert len(calls) == 1 and {connectors, facility} <= set(calls[0].split()), (
        f"the floors are not installed together: {calls}"
    )
    assert "within the framework's connectors floor" in plan.log, plan.log
    scanned = _release_floor_scan_argv(release, plan.outputs["scans"], tmp_path)
    assert sorted(scanned) == ["osprey_connectors", "osprey_facility"], scanned
    facility_argv = shlex.split(scanned["osprey_facility"])
    packages = [facility_argv[i + 1] for i, a in enumerate(facility_argv) if a == "--package"]
    (stream,) = (s for s in _stream_table().STREAMS if s.key == "facility")
    assert packages == list(stream.floor_consumers) == ["osprey"], packages
    assert "--release" in facility_argv


def test_the_component_floors_job__mutation_checks_connectors_only(tmp_path: Path) -> None:
    mutated = _load_release()
    step = _release_floor_step(mutated, RELEASE_FLOOR_PLAN)
    old = "(s for s in STREAMS if s.compat)"
    assert old in step["run"]
    step["run"] = step["run"].replace(old, '(s for s in STREAMS if s.key == "connectors")')
    with pytest.raises(AssertionError, match="does not check the facility floor"):
        test_the_component_floors_job_checks_a_declared_facility_floor(tmp_path, mutated)


def test_the_component_floors_job__mutation_installs_one_floor(tmp_path: Path) -> None:
    mutated = _load_release()
    step = _release_floor_step(mutated, RELEASE_FLOOR_INSTALL)
    assert '"${floors[@]}"' in step["run"]
    step["run"] = step["run"].replace('"${floors[@]}"', '"${floors[0]}"')
    with pytest.raises(AssertionError, match="not installed together"):
        test_the_component_floors_job_checks_a_declared_facility_floor(tmp_path, mutated)


def test_the_component_floors_plan_reports_a_facility_connectors_requirement_above_the_floor(
    tmp_path: Path,
) -> None:
    """A facility whose own connectors requirement is above the framework's
    connectors floor is named before the install that would fail on it."""
    above = "2099.1.0"
    plan = _armed_release_floor_plan(
        _load_release(), tmp_path, facility_requires=[f"osprey-connectors>={above}"]
    )
    assert (
        f"osprey-facility at HEAD requires osprey-connectors>={above}, above the framework's"
        f" connectors floor {_root_connectors_floor()}"
    ) in plan.log, plan.log


# Every hatch-vcs wheel build of the checkout writes its src/*/_version.py.
@pytest.mark.xdist_group("real-checkout-wheel")
def test_the_component_floors_facility_scan_passes_over_the_real_trees(
    tmp_path: Path, head_facility_wheel: Path
) -> None:
    """The job's real facility scan command, armed by a stand-in floor, over the
    real floor-consumer trees with HEAD facility as that floor, exits 0."""
    release = _load_release()
    plan = _armed_release_floor_plan(release, tmp_path)
    facility = [s for s in plan.outputs["scans"].split() if s.startswith("osprey_facility:")]
    assert facility == ["osprey_facility:osprey"], plan.outputs
    # `-I` ignores PYTHONPATH, so the unpacked wheel goes in by an explicit path.
    done = _run_release_floor_scan(
        release,
        facility[0],
        '"$SCAN_PYTHON" -c "$ON_PATH" "$SITE"',
        {"SCAN_PYTHON": sys.executable, "ON_PATH": _ON_PATH, "SITE": str(head_facility_wheel)},
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_tag_gate_blocks_the_publish() -> None:
    """The gate is only a gate if the jobs that build and publish wait on it."""
    release = yaml.safe_load(RELEASE_YML.read_text())
    for job in ("build", "publish-to-pypi"):
        assert RELEASE_GATE_JOB in release["jobs"][job]["needs"], (
            f"{job} does not wait for {RELEASE_GATE_JOB}"
        )
    assert release["jobs"][RELEASE_GATE_JOB]["permissions"]["actions"] == "read", (
        "reading another workflow's runs needs the actions:read scope"
    )


# ---------------------------------------------------------------------------
# A job's display name says what it tests; its `if:` alone says when it runs
# ---------------------------------------------------------------------------
#
# A check name is read on every PR, but the condition that decides when the job
# runs lives in its `if:`. A name that restates that condition goes stale the
# moment the `if:` gains an arm, and then tells the reader something false. The
# phrases below are trigger-scope wording only; product words such as "dispatch"
# are deliberately absent.

WORKFLOWS_DIR = CI_YML.parent

_TRIGGER_SCOPE_PHRASE = re.compile(
    r"PRs? into|\b(on|to) main\b|nightly|workflow_dispatch|pull[ _-]request|\bschedul"
    r"|on[ -]demand|\bpush(es)? to\b",
    re.IGNORECASE,
)


def _job_display_names(path: Path, wf: dict[str, Any]) -> dict[tuple[str, str], str]:
    return {
        (path.name, job_id): str(job["name"]) for job_id, job in _jobs(wf).items() if "name" in job
    }


def _assert_no_display_name_states_when_it_runs(names: dict[tuple[str, str], str]) -> None:
    for (file, job_id), name in sorted(names.items()):
        match = _TRIGGER_SCOPE_PHRASE.search(name)
        assert match is None, (
            f"{file}: job {job_id!r} is named {name!r}, which states when it runs "
            f"({match.group(0)!r}); a job's `if:` is where when lives, its name says what it tests"
        )


def test_no_job_display_name_states_when_it_runs() -> None:
    """Every job in every workflow is named for what it tests, never for the
    events that run it."""
    names: dict[tuple[str, str], str] = {}
    for path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        names.update(_job_display_names(path, yaml.safe_load(path.read_text())))
    assert names, f"no job display names found under {WORKFLOWS_DIR}"
    _assert_no_display_name_states_when_it_runs(names)


def test_no_job_display_name_states_when_it_runs__mutation_names_a_trigger() -> None:
    """A lifecycle lane named for one trigger while its `if:` also runs it on
    the revalidation dispatch fails the check."""
    mutated = _load_workflow()
    _jobs(mutated)["multi-user-deploy-lifecycle-e2e"]["name"] = (
        "Multi-User Deploy Lifecycle E2E (PRs into main, real container runtime)"
    )
    with pytest.raises(AssertionError, match="PRs into"):
        _assert_no_display_name_states_when_it_runs(_job_display_names(CI_YML, mutated))


def _assert_matrix_names_end_in_their_cell(names: dict[tuple[str, str], str]) -> None:
    """A matrix job is `<Class> — <cells>`: GitHub shows a skipped matrix job's name
    template unexpanded, so the class before the one em dash must read on its own."""
    for (file, job_id), name in sorted(names.items()):
        if "${{" not in name:
            continue
        cls, dash, _cells = name.partition(" — ")
        assert dash and "${{" not in cls and name.count("—") == 1, (
            f"{file}: matrix job {job_id!r} is named {name!r}; name it `<Class> — <cells>`, "
            "with no expression before the one em dash"
        )


def test_matrix_job_names_end_in_their_cell() -> None:
    names: dict[tuple[str, str], str] = {}
    for path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        names.update(_job_display_names(path, yaml.safe_load(path.read_text())))
    _assert_matrix_names_end_in_their_cell(names)


@pytest.mark.parametrize(
    "name",
    [
        "Test Python ${{ matrix.python-version }} on ubuntu-latest — ${{ matrix.shard }}",
        "Connectors HEAD under framework ${{ matrix.framework }}",
        "Tier 1 — Build — ${{ matrix.preset }}",
    ],
)
def test_matrix_job_names_end_in_their_cell__mutation(name: str) -> None:
    """An expression before the dash, no dash at all, or a dash inside the class fails."""
    with pytest.raises(AssertionError, match="<Class> — <cells>"):
        _assert_matrix_names_end_in_their_cell({("ci.yml", "x"): name})


# ---------------------------------------------------------------------------
# The publish uploads every member before the framework, and can be resumed
# ---------------------------------------------------------------------------
#
# The framework declares a hard dependency on each workspace member, and PyPI
# accepts files one at a time. Uploading the framework first would leave it live
# with a dependency nothing satisfies whenever a member upload is refused (an
# unregistered trusted publisher, a name conflict). Members go first, from a
# directory holding only their files; the framework goes last. `skip-existing`
# on both lets a re-pushed tag finish a publish that stopped halfway instead of
# failing on "File already exists".

PUBLISH_JOB = "publish-to-pypi"
PUBLISH_ACTION = "pypa/gh-action-pypi-publish"


def _load_release() -> dict[str, Any]:
    return yaml.safe_load(RELEASE_YML.read_text())


def _publish_steps(release: dict[str, Any]) -> list[dict[str, Any]]:
    steps = release["jobs"][PUBLISH_JOB]["steps"]
    return [s for s in steps if str(s.get("uses", "")).startswith(PUBLISH_ACTION)]


def _packages_dir(step: dict[str, Any]) -> str:
    return str(step.get("with", {}).get("packages-dir", "dist/")).rstrip("/")


def test_the_publish_uploads_members_before_the_framework(
    release: dict[str, Any] | None = None,
) -> None:
    """The first upload carries only member files; the framework's upload is the last."""
    release = release if release is not None else _load_release()
    publishes = _publish_steps(release)
    assert len(publishes) >= 2, "members and the framework must upload in separate steps"
    member_dir = _packages_dir(publishes[0])
    assert member_dir != "dist", "the first upload must not be the whole dist/"
    assert _packages_dir(publishes[-1]) == "dist", "the framework uploads last, from dist/"

    steps = release["jobs"][PUBLISH_JOB]["steps"]
    first_publish = steps.index(publishes[0])
    stagers = [s for s in steps[:first_publish] if member_dir in s.get("run", "")]
    assert stagers, f"no step before the first upload stages files into {member_dir}/"
    script = stagers[-1]["run"]
    assert "osprey_framework-" in script and "mv " in script, (
        "the member directory must be staged by moving every file except the framework's"
    )


def test_every_publish_step_skips_existing_files(release: dict[str, Any] | None = None) -> None:
    """A re-pushed tag must be able to complete a partial publish."""
    release = release if release is not None else _load_release()
    publishes = _publish_steps(release)
    assert publishes, f"{PUBLISH_JOB} has no {PUBLISH_ACTION} step"
    for step in publishes:
        assert step.get("with", {}).get("skip-existing") is True, (
            f"{step.get('name')!r} must set skip-existing: true"
        )


def test_the_publish_order__mutation_one_upload_of_all_of_dist() -> None:
    """The single upload over dist/ is the shape that goes framework-first."""
    mutated = copy.deepcopy(_load_release())
    steps = mutated["jobs"][PUBLISH_JOB]["steps"]
    publishes = _publish_steps(mutated)
    for step in publishes[:-1]:
        steps.remove(step)
    with pytest.raises(AssertionError, match="separate steps"):
        test_the_publish_uploads_members_before_the_framework(mutated)


def test_the_publish_order__mutation_framework_first() -> None:
    mutated = copy.deepcopy(_load_release())
    steps = mutated["jobs"][PUBLISH_JOB]["steps"]
    first, last = _publish_steps(mutated)[0], _publish_steps(mutated)[-1]
    i, j = steps.index(first), steps.index(last)
    steps[i], steps[j] = last, first
    with pytest.raises(AssertionError):
        test_the_publish_uploads_members_before_the_framework(mutated)


def test_the_publish_order__mutation_drops_skip_existing() -> None:
    mutated = copy.deepcopy(_load_release())
    del _publish_steps(mutated)[0]["with"]["skip-existing"]
    with pytest.raises(AssertionError, match="skip-existing"):
        test_every_publish_step_skips_existing_files(mutated)


# Only the upstream repository publishes. A version tag is both the version
# source and the publish trigger, so any copy of the repository that receives
# one would otherwise run the whole release chain. Every job carries the
# repository guard as a top-level conjunct of its `if:`, so the guard fails
# closed: a later edit that rewires `needs` cannot un-gate a publish.

UPSTREAM_REPOSITORY = "als-apg/osprey"
_REPOSITORY_GUARD = f"github.repository == '{UPSTREAM_REPOSITORY}'"


def _top_level_conjuncts(expression: str) -> list[str] | None:
    """Split an Actions expression on `&&` outside parentheses and quotes.

    Returns None when the expression has a top-level `||`: an OR'd guard
    does not fail closed, so it never counts as a guard.
    """
    text = expression.strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2]
    parts: list[str] = []
    depth = 0
    quoted = False
    start = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == "'":
            quoted = not quoted
        elif not quoted and char == "(":
            depth += 1
        elif not quoted and char == ")":
            depth -= 1
        elif not quoted and depth == 0 and text.startswith("||", i):
            return None
        elif not quoted and depth == 0 and text.startswith("&&", i):
            parts.append(text[start:i])
            start = i + 2
            i += 1
        i += 1
    parts.append(text[start:])
    return [" ".join(part.split()) for part in parts]


# The same invariant over every workflow: whatever a job is called and
# whichever file holds it, a job that publishes (to PyPI, a release, gh-pages or
# a container registry) runs only upstream. Publishers are found by the shape
# of their steps, never by a list of file names, so a new workflow is covered
# the moment it exists. The guard is product behaviour on every copy of the
# repository, not scaffolding for one copy: a mirror or fork builds and tests
# but publishes nothing.

WORKFLOWS_DIR = RELEASE_YML.parent

_PUBLISHING_ACTIONS = (
    "pypa/gh-action-pypi-publish@",
    "peaceiris/actions-gh-pages@",
    "softprops/action-gh-release@",
)


def _all_workflows() -> dict[str, dict[str, Any]]:
    """Every workflow under `.github/workflows/`, keyed by file name."""
    paths = sorted([*WORKFLOWS_DIR.glob("*.yml"), *WORKFLOWS_DIR.glob("*.yaml")])
    return {path.name: yaml.safe_load(path.read_text()) for path in paths}


def _run_publishes(script: str) -> bool:
    """Whether a `run:` script pushes an artifact somewhere public."""
    if "docker push" in script or "buildx imagetools create" in script:
        return True
    if "docker buildx build" in script and "--push" in script:
        return True
    if "gh release create" in script or "twine upload" in script:
        return True
    return "git push" in script and "gh-pages" in script


def _step_publishes(step: dict[str, Any]) -> bool:
    uses = step.get("uses")
    run = step.get("run")
    return (isinstance(uses, str) and uses.startswith(_PUBLISHING_ACTIONS)) or (
        isinstance(run, str) and _run_publishes(run)
    )


def _step_name(step: dict[str, Any], index: int) -> str:
    return str(step.get("name") or f"step {index}")


def _publishing_steps(job: dict[str, Any]) -> list[str]:
    """Names of the steps in `job` that publish, judged by declared step shape."""
    return [
        _step_name(step, index)
        for index, step in enumerate(job.get("steps") or [])
        if _step_publishes(step)
    ]


def _has_repository_guard(condition: object) -> bool:
    conjuncts = _top_level_conjuncts(condition) if isinstance(condition, str) else None
    return conjuncts is not None and _REPOSITORY_GUARD in conjuncts


def _calls_a_publisher(job: dict[str, Any], workflows: dict[str, dict[str, Any]]) -> bool:
    """Whether a job-level `uses:` calls a local workflow that has a publishing job."""
    uses = job.get("uses")
    if not isinstance(uses, str) or not uses.startswith("./.github/workflows/"):
        return False
    called = workflows.get(uses.removeprefix("./.github/workflows/"))
    if called is None:
        return False
    return any(
        _publishing_steps(inner) or _calls_a_publisher(inner, workflows)
        for inner in (called.get("jobs") or {}).values()
    )


def _unguarded_publishers(workflows: dict[str, dict[str, Any]]) -> list[str]:
    """Publishing jobs and steps whose `if:` does not require the upstream repository.

    A job is named `<file>:<job>`, a step `<file>:<job>/<step name>`. A guard on
    the job covers its steps; otherwise each publishing step needs its own.
    """
    unguarded = []
    for file_name, workflow in workflows.items():
        for job_name, job in (workflow.get("jobs") or {}).items():
            if _has_repository_guard(job.get("if")):
                continue
            if _calls_a_publisher(job, workflows):
                unguarded.append(f"{file_name}:{job_name}")
            for index, step in enumerate(job.get("steps") or []):
                if _step_publishes(step) and not _has_repository_guard(step.get("if")):
                    unguarded.append(f"{file_name}:{job_name}/{_step_name(step, index)}")
    return unguarded


def _publishing_jobs(workflows: dict[str, dict[str, Any]]) -> list[str]:
    return [
        f"{file_name}:{job_name}"
        for file_name, workflow in workflows.items()
        for job_name, job in (workflow.get("jobs") or {}).items()
        if _publishing_steps(job) or _calls_a_publisher(job, workflows)
    ]


def test_every_publishing_job_runs_only_upstream() -> None:
    """A mirror or fork publishes nothing, from any workflow, on any trigger."""
    workflows = _all_workflows()
    assert _publishing_jobs(workflows), "the publisher detector matches no job at all"
    assert _unguarded_publishers(workflows) == []


def test_every_publishing_job_runs_only_upstream__mutation_unguards_the_docs_deploy() -> None:
    workflows = _all_workflows()
    for step in workflows["docs.yml"]["jobs"]["build"]["steps"]:
        if step.get("name") == "Deploy to GitHub Pages":
            step["if"] = "steps.plan.outputs.deploy == 'true'"
    assert _unguarded_publishers(workflows) == ["docs.yml:build/Deploy to GitHub Pages"]


def test_every_publishing_job_runs_only_upstream__mutation_ors_the_guard() -> None:
    workflows = _all_workflows()
    for step in workflows["docs.yml"]["jobs"]["build"]["steps"]:
        if step.get("name") == "Deploy to GitHub Pages":
            step["if"] = f"{_REPOSITORY_GUARD} || steps.plan.outputs.deploy == 'true'"
    assert _unguarded_publishers(workflows) == ["docs.yml:build/Deploy to GitHub Pages"]


def test_every_publishing_job_runs_only_upstream__mutation_unguards_the_nextcloud_fixture() -> None:
    workflows = _all_workflows()
    del workflows["build-nextcloud-fixture.yml"]["jobs"]["build"]["if"]
    assert _unguarded_publishers(workflows) == [
        "build-nextcloud-fixture.yml:build/Build and push the fixture"
    ]


def test_every_publishing_job_runs_only_upstream__mutation_unguards_the_pypi_publish() -> None:
    workflows = _all_workflows()
    workflows["release.yml"]["jobs"]["publish-to-pypi"]["if"] = (
        "startsWith(github.ref, 'refs/tags/v')"
    )
    assert _unguarded_publishers(workflows) == [
        "release.yml:publish-to-pypi/Publish workspace members to PyPI",
        "release.yml:publish-to-pypi/Publish framework to PyPI",
    ]


def test_every_publishing_job_runs_only_upstream__mutation_adds_a_pushing_job_to_ci() -> None:
    workflows = _all_workflows()
    workflows["ci.yml"]["jobs"]["push-image"] = {
        "runs-on": "ubuntu-latest",
        "steps": [{"name": "Push", "run": "docker push x"}],
    }
    assert _unguarded_publishers(workflows) == ["ci.yml:push-image/Push"]


# ---------------------------------------------------------------------------
# Every published component package releases from its own tags, through one workflow
# ---------------------------------------------------------------------------
#
# osprey-connectors and osprey-facility each have their own calendar stream on
# `<dist>-v2*` tags, and both publish from the one parameterised
# release-package.yml (osprey-panels is not published and has no stream): a `resolve` job turns the tag into the
# stream's record in scripts/ci/release_streams.py, and every later job reads
# its outputs. What is pinned, for every stream: the workflow fires on the two
# tag globs and nothing else (no dispatch, never a framework `v*` tag); every
# job is guarded fail-closed on the repository and those refs; the gate requires
# the stream's own lanes; a stream's tag builds, checks, installs and publishes
# that stream's package and no other, under its own PyPI environment, with the
# OIDC scope on the publish job alone; the version check refuses a build that is
# not the tag; and the GitHub release reads the package's own changelog and is
# never Latest. The release.yml tests further down pin the framework release.
#
# The environment names, dists and lane sets below are independent pins, typed
# here rather than read from STREAMS, so an edit to the stream table alone
# cannot move what a tag publishes to: the environments are the ones the owner
# registers on PyPI and GitHub.

PACKAGE_RELEASE_YML = RELEASE_YML.with_name("release-package.yml")
RESOLVE_JOB = "resolve"
PACKAGE_GATE_JOB = "verify-ci"
PACKAGE_BUILD_JOB = "build"
PACKAGE_INSTALL_JOB = "verify-install"
RELEASE_JOB = "create-github-release"
VERSION_STEP = "Verify built versions match tag"
BUILD_STEP = "Build package"
PACKAGE_INSTALL_STEP = "Install the wheel with deps from PyPI and import-walk it"
NOTES_STEP = "Extract release notes from the package CHANGELOG"
PRERELEASE_FLAG = "${{ needs.resolve.outputs.prerelease == 'true' }}"
LEAN_CHECK_VENV = "/tmp/lean-check"
LEAN_WALK_SCRIPT = "scripts/ci/lean_import_walk.py"
#: Each package-check walk: (bare venv interpreter, stream key).
LEAN_WALKS = (
    ("{scratch}/lean/bin/python", "connectors"),
    ("{scratch}/facility/bin/python", "facility"),
)
PANELS_STANDALONE_JOB = "osprey-panels-standalone"
RELEASE_STREAMS_PATH = REPO_ROOT / "scripts" / "ci" / "release_streams.py"
#: The version every stream's tag is resolved at below.
TAGGED = "2026.12.0"

#: Independent pins (not read from STREAMS).
PACKAGE_TAG_GLOBS = ("osprey-connectors-v2*", "osprey-facility-v2*")
PACKAGE_ENVIRONMENTS = {
    "connectors": "pypi-connectors",
    "facility": "pypi-facility",
}
PACKAGE_DISTS = {
    "connectors": "osprey-connectors",
    "facility": "osprey-facility",
}
#: What verify-install adds to the wheel: the extras the lean walk imports under.
PACKAGE_INSTALL_EXTRAS = {"facility": "osprey-facility[mml]"}
#: The lanes each stream's gate requires: the always-on lanes that prove the
#: package and, for a stream with a compatibility contract, its compat lane and
#: the framework at its floor. Facility also requires the framework at the
#: connectors floor, the lane in which HEAD facility runs at its own floor.
PACKAGE_LANES = {
    "connectors": frozenset(
        {
            "test",
            "lint",
            "package",
            "connectors-standalone",
            "connectors-compat",
            "connectors-v1-contract",
            "framework-at-connectors-floor",
        }
    ),
    "facility": frozenset(
        {
            "test",
            "lint",
            "package",
            "osprey-facility-standalone",
            "facility-compat",
            "framework-at-facility-floor",
            "framework-at-connectors-floor",
        }
    ),
}


def _stream_table() -> ModuleType:
    """scripts/ci/release_streams.py, under the module name the compat section
    loads it by, so both sections read one module object."""
    name = "_wiring_release_streams"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RELEASE_STREAMS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # the frozen dataclasses resolve their module
    spec.loader.exec_module(module)
    return module


#: Every stream key, in table order: the generic checks run once per stream.
PACKAGE_STREAMS = tuple(s.key for s in _stream_table().STREAMS)


def _load_package_release() -> dict[str, Any]:
    return yaml.safe_load(PACKAGE_RELEASE_YML.read_text())


def _table_stream(key: str) -> Any:
    return next(s for s in _stream_table().STREAMS if s.key == key)


def _ref(key: str, version: str = TAGGED) -> str:
    """The full ``GITHUB_REF`` of *key*'s tag at *version*."""
    return f"{_stream_table().TAG_REF_PREFIX}{_table_stream(key).tag_prefix}{version}"


def _stream_outputs(key: str, version: str = TAGGED) -> dict[str, str]:
    """What the ``resolve`` job outputs for *key*'s tag at *version*."""
    return dict(_stream_table().resolve_outputs(_ref(key, version)))


def _file_prefix(key: str) -> str:
    """The wheel/sdist file-name prefix, from the pinned dist."""
    return PACKAGE_DISTS[key].replace("-", "_") + "-"


_RESOLVE_OUTPUT = re.compile(r"\$\{\{\s*needs\.resolve\.outputs\.(\w+)\s*\}\}")


def _render_resolved(value: object, outputs: dict[str, str]) -> str:
    """*value* as Actions renders it for a run whose ``resolve`` job output
    *outputs*. Any other expression is refused: these values read the stream
    from ``resolve`` and nothing else."""

    def sub(match: re.Match[str]) -> str:
        assert match.group(1) in outputs, f"{match.group(0)} names no resolve output"
        return outputs[match.group(1)]

    rendered = _RESOLVE_OUTPUT.sub(sub, str(value))
    assert "${{" not in rendered, f"{value!r} reads more than the resolve outputs"
    return rendered


def _named_step(release: dict[str, Any], job: str, name: str) -> dict[str, Any]:
    found = [s for s in release["jobs"][job]["steps"] if s.get("name") == name]
    assert len(found) == 1, f"{job} has no single {name!r} step"
    return found[0]


def _python3_on_path(tmp_path: Path) -> str:
    """A PATH whose ``python3`` is this interpreter (a runner's bare python3)."""
    shim = tmp_path / "python3-shim"
    shim.mkdir(exist_ok=True)
    link = shim / "python3"
    if not link.exists():
        link.symlink_to(sys.executable)
    return f"{shim}{os.pathsep}{os.environ['PATH']}"


def _package_tag_guard() -> str:
    """``repo && (A || B)``: one tag-ref prefix per stream, from STREAMS."""
    table = _stream_table()
    arms = " || ".join(
        f"startsWith(github.ref, '{table.TAG_REF_PREFIX}{s.tag_glob.removesuffix('*')}')"
        for s in table.STREAMS
    )
    return f"{_REPOSITORY_GUARD} && ({arms})"


def _github_tag_glob_matches(pattern: str, tag: str) -> bool:
    """A GitHub tag filter: ``*`` matches any run of characters but ``/``."""
    regex = "".join("[^/]*" if c == "*" else re.escape(c) for c in pattern)
    return re.fullmatch(regex, tag) is not None


def _tag_filters(release: dict[str, Any]) -> list[str]:
    # YAML 1.1 reads the bare `on:` key as True.
    return release[True]["push"]["tags"]


def test_the_stream_table_carries_the_pinned_names(streams: tuple[Any, ...] | None = None) -> None:
    """The table the workflow reads names the environments the owner registers,
    the dists, the tag globs, and each stream's lanes."""
    streams = streams if streams is not None else _stream_table().STREAMS
    environments = {s.key: s.environment for s in streams}
    assert environments == PACKAGE_ENVIRONMENTS, (
        f"the stream table names environments {environments}"
    )
    assert {s.key: s.dist for s in streams} == PACKAGE_DISTS
    assert tuple(s.tag_glob for s in streams) == PACKAGE_TAG_GLOBS
    lanes = {s.key: frozenset(job for job, _ in s.required_lanes) for s in streams}
    assert lanes == PACKAGE_LANES, f"the stream table requires lanes {lanes}"


def test_the_stream_table_carries_the_pinned_names__mutation_misspelt_environment() -> None:
    streams = tuple(
        replace(s, environment="pypi-facilty") if s.key == "facility" else s
        for s in _stream_table().STREAMS
    )
    with pytest.raises(AssertionError, match="names environments"):
        test_the_stream_table_carries_the_pinned_names(streams)


@pytest.mark.parametrize("key", ["connectors", "facility"])
def test_the_stream_table_carries_the_pinned_names__mutation_drops_a_compat_lane(key: str) -> None:
    streams = tuple(
        replace(
            s, required_lanes=tuple(lane for lane in s.required_lanes if lane[0] != f"{key}-compat")
        )
        if s.key == key
        else s
        for s in _stream_table().STREAMS
    )
    with pytest.raises(AssertionError, match="requires lanes"):
        test_the_stream_table_carries_the_pinned_names(streams)


def _assert_fires(tag: str, stream: str | None, framework: bool, release: dict[str, Any]) -> None:
    fires = {
        "package": any(_github_tag_glob_matches(p, tag) for p in _tag_filters(release)),
        "framework": any(_github_tag_glob_matches(p, tag) for p in _tag_filters(_load_release())),
    }
    assert fires == {"package": stream is not None, "framework": framework}, f"{tag} fires {fires}"
    if stream is not None:
        resolved = _stream_table().stream_for(_stream_table().TAG_REF_PREFIX + tag)[0].key
        assert resolved == stream, f"{tag} resolves to the {resolved} stream"


@pytest.mark.parametrize(
    ("tag", "stream", "framework"),
    [
        pytest.param(tag, stream, framework, id=tag)
        for tag, stream, framework in (
            ("osprey-connectors-v2026.10.0", "connectors", False),
            ("osprey-connectors-v2026.10.0b1", "connectors", False),
            ("osprey-connectors-v2027.1.3rc2", "connectors", False),
            ("osprey-connectors-v0.1.0", None, False),  # retired; PyPI carries 0.1.0
            ("osprey-facility-v2026.12.0", "facility", False),
            ("osprey-facility-v2026.12.0rc1", "facility", False),
            # osprey-panels is not published: its tag fires nothing.
            ("osprey-panels-v2026.12.0", None, False),
            ("osprey-panels-v2027.2.1b2", None, False),
            ("v2026.10.0", None, True),
            ("v2026.9.0b3", None, True),
            ("checkpoint-2026-10-01", None, False),
        )
    ],
)
def test_each_release_workflow_fires_only_on_its_own_tags(
    tag: str, stream: str | None, framework: bool
) -> None:
    """A stream's tag fires release-package.yml and resolves to that stream; a
    framework tag fires release.yml alone."""
    _assert_fires(tag, stream, framework, _load_package_release())


def test_each_release_workflow_fires__mutation_framework_glob() -> None:
    mutated = _load_package_release()
    _tag_filters(mutated).append("v*")
    with pytest.raises(AssertionError, match="v2026.10.0 fires"):
        _assert_fires("v2026.10.0", None, True, mutated)


def test_the_package_release_has_no_other_trigger(release: dict[str, Any] | None = None) -> None:
    """No dispatch: nothing publishes a commit nobody tagged."""
    release = release if release is not None else _load_package_release()
    triggers = release[True]
    assert triggers == {"push": {"tags": list(PACKAGE_TAG_GLOBS)}}, (
        f"the release fires on {triggers}"
    )
    assert _tag_filters(release) == [s.tag_glob for s in _stream_table().STREAMS]


def test_the_package_release_has_no_other_trigger__mutation_dispatch() -> None:
    mutated = _load_package_release()
    mutated[True]["workflow_dispatch"] = None
    with pytest.raises(AssertionError, match="the release fires on"):
        test_the_package_release_has_no_other_trigger(mutated)


def test_every_package_release_job_runs_only_on_a_stream_tag(
    release: dict[str, Any] | None = None,
) -> None:
    """``repo && (A || B)``: the repository is a top-level conjunct, so the
    guard fails closed, and the tag arms are the streams' prefixes."""
    release = release if release is not None else _load_package_release()
    guard = _package_tag_guard()
    assert RESOLVE_JOB in release["jobs"], "the release has no resolve job"
    for name, job in release["jobs"].items():
        condition = str(job.get("if", ""))
        conjuncts = _top_level_conjuncts(condition)
        assert conjuncts is not None and _REPOSITORY_GUARD in conjuncts, (
            f"{name} is not guarded fail-closed: the repository is no top-level conjunct "
            f"of {condition!r}"
        )
        assert condition == guard, f"{name} is not guarded on the repository and the tag refs"


def test_every_package_release_job__mutation_drops_a_guard() -> None:
    mutated = _load_package_release()
    del mutated["jobs"]["publish-to-pypi"]["if"]
    with pytest.raises(AssertionError, match="publish-to-pypi is not guarded"):
        test_every_package_release_job_runs_only_on_a_stream_tag(mutated)


def test_every_package_release_job__mutation_drops_the_parentheses() -> None:
    mutated = _load_package_release()
    job = mutated["jobs"]["build"]
    job["if"] = job["if"].replace("&& (", "&& ").removesuffix(")")
    with pytest.raises(AssertionError, match="build is not guarded fail-closed"):
        test_every_package_release_job_runs_only_on_a_stream_tag(mutated)


def test_every_package_release_job__mutation_drops_a_stream() -> None:
    mutated = _load_package_release()
    job = mutated["jobs"]["verify-install"]
    dropped = job["if"].replace(" || startsWith(github.ref, 'refs/tags/osprey-facility-v2')", "")
    assert dropped != job["if"], "the facility arm moved; this mutation is stale"
    job["if"] = dropped
    with pytest.raises(AssertionError, match="verify-install is not guarded on the repository"):
        test_every_package_release_job_runs_only_on_a_stream_tag(mutated)


def test_the_resolve_job_hands_every_stream_output_on(
    release: dict[str, Any] | None = None,
) -> None:
    """``resolve`` runs the table on the full ref and forwards each of its
    outputs; a job that reads one needs ``resolve`` directly, as Actions requires."""
    release = release if release is not None else _load_package_release()
    job = release["jobs"][RESOLVE_JOB]
    steps = [s for s in job["steps"] if "release_streams.py" in s.get("run", "")]
    assert len(steps) == 1, "resolve does not run the stream table once"
    assert steps[0]["run"].strip() == 'python3 scripts/ci/release_streams.py resolve "$GITHUB_REF"'
    names = [name for name, _ in _stream_table().resolve_outputs(_ref("connectors"))]
    expected = {n: f"${{{{ steps.{steps[0]['id']}.outputs.{n} }}}}" for n in names}
    assert job.get("outputs") == expected, f"resolve does not forward {sorted(names)}"
    for name, other in release["jobs"].items():
        if "needs.resolve." in yaml.safe_dump(other):
            assert RESOLVE_JOB in other.get("needs", []), (
                f"{name} reads resolve outputs without needing {RESOLVE_JOB}"
            )


def test_the_resolve_job__mutation_a_reader_skips_resolve() -> None:
    mutated = _load_package_release()
    mutated["jobs"]["verify-install"]["needs"] = ["build"]
    with pytest.raises(AssertionError, match="verify-install reads resolve outputs"):
        test_the_resolve_job_hands_every_stream_output_on(mutated)


def test_the_resolve_job__mutation_drops_an_output() -> None:
    mutated = _load_package_release()
    del mutated["jobs"][RESOLVE_JOB]["outputs"]["lean_extras"]
    with pytest.raises(AssertionError, match="resolve does not forward"):
        test_the_resolve_job_hands_every_stream_output_on(mutated)


def _run_resolve(
    tmp_path: Path, ref: str, release: dict[str, Any] | None = None
) -> tuple[int, str]:
    release = release if release is not None else _load_package_release()
    step = next(s for s in release["jobs"][RESOLVE_JOB]["steps"] if "run" in s)
    output = tmp_path / "github-output"
    output.write_text("")
    env = {
        **os.environ,
        "GITHUB_REF": ref,
        "GITHUB_OUTPUT": str(output),
        "PATH": _python3_on_path(tmp_path),
    }
    done = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done.returncode, output.read_text()


def test_the_resolve_job_refuses_a_non_canonical_tag(
    tmp_path: Path, release: dict[str, Any] | None = None
) -> None:
    """``-rc1`` fires the trigger but is not the version the wheel carries, so
    the run stops at ``resolve``, before anything is built."""
    code, written = _run_resolve(tmp_path, "refs/tags/osprey-facility-v2026.12.0-rc1", release)
    assert code != 0 and written == "", f"resolve accepted a non-canonical tag (exit {code})"
    for key in PACKAGE_STREAMS:
        code, written = _run_resolve(tmp_path, _ref(key), release)
        assert code == 0 and f"key={key}\n" in written, f"resolve refused the {key} tag"


def test_the_resolve_job__mutation_ignores_a_refusal(tmp_path: Path) -> None:
    mutated = _load_package_release()
    step = next(s for s in mutated["jobs"][RESOLVE_JOB]["steps"] if "run" in s)
    step["run"] = step["run"].rstrip() + " || true\n"
    with pytest.raises(AssertionError, match="accepted a non-canonical tag"):
        test_the_resolve_job_refuses_a_non_canonical_tag(tmp_path, mutated)


@pytest.mark.parametrize("key", PACKAGE_STREAMS)
def test_the_package_publish_is_gated_and_scoped(
    key: str, release: dict[str, Any] | None = None, outputs: dict[str, str] | None = None
) -> None:
    """The upload waits on the CI gate, the build and the install check; it
    runs in the stream's own environment, which its PyPI trusted publisher
    names; and it alone holds the OIDC scope."""
    release = release if release is not None else _load_package_release()
    outputs = outputs if outputs is not None else _stream_outputs(key)
    publish = release["jobs"]["publish-to-pypi"]
    assert {PACKAGE_GATE_JOB, PACKAGE_BUILD_JOB, PACKAGE_INSTALL_JOB} <= set(publish["needs"]), (
        f"the publish needs {publish['needs']}"
    )
    environment = _render_resolved(publish["environment"]["name"], outputs)
    assert environment == PACKAGE_ENVIRONMENTS[key], (
        f"the {key} publish runs in environment {environment!r}"
    )
    url = _render_resolved(publish["environment"]["url"], outputs)
    assert url == f"https://pypi.org/project/{PACKAGE_DISTS[key]}/{outputs['version']}/", (
        f"the {key} publish links {url}"
    )
    assert publish.get("permissions") == {"id-token": "write"}, "publish must hold id-token"
    assert "id-token" not in release.get("permissions", {}), (
        "id-token is granted at workflow level, so every job can mint a PyPI token"
    )
    holders = [n for n, j in release["jobs"].items() if "id-token" in j.get("permissions", {})]
    assert holders == ["publish-to-pypi"], f"id-token held by {holders}"
    test_every_publish_step_skips_existing_files({"jobs": {PUBLISH_JOB: publish}})


def test_the_package_publish__mutation_workflow_level_id_token() -> None:
    mutated = _load_package_release()
    mutated["permissions"]["id-token"] = "write"
    with pytest.raises(AssertionError, match="workflow level"):
        test_the_package_publish_is_gated_and_scoped("connectors", mutated)


def test_the_package_publish__mutation_ungated() -> None:
    mutated = _load_package_release()
    mutated["jobs"]["publish-to-pypi"]["needs"] = [RESOLVE_JOB, PACKAGE_BUILD_JOB]
    with pytest.raises(AssertionError, match="the publish needs"):
        test_the_package_publish_is_gated_and_scoped("connectors", mutated)


def test_the_package_publish__mutation_framework_environment() -> None:
    mutated = _load_package_release()
    mutated["jobs"]["publish-to-pypi"]["environment"]["name"] = "pypi"
    with pytest.raises(AssertionError, match="runs in environment 'pypi'"):
        test_the_package_publish_is_gated_and_scoped("connectors", mutated)


def test_the_package_publish__mutation_connectors_environment_for_every_stream() -> None:
    """The shape a copy of the old connectors workflow would have."""
    mutated = _load_package_release()
    mutated["jobs"]["publish-to-pypi"]["environment"]["name"] = "pypi-connectors"
    with pytest.raises(AssertionError, match="facility publish runs in environment"):
        test_the_package_publish_is_gated_and_scoped("facility", mutated)


def test_the_package_publish__mutation_misspelt_environment() -> None:
    outputs = {**_stream_outputs("facility"), "environment": "pypi-facilty"}
    with pytest.raises(AssertionError, match="runs in environment 'pypi-facilty'"):
        test_the_package_publish_is_gated_and_scoped("facility", outputs=outputs)


def _run_gate(
    tmp_path: Path, ref: str, release: dict[str, Any] | None = None, table: str | None = None
) -> tuple[int, list[str] | None]:
    """Run verify-ci's lane-gate step for *ref*, with the real stream table (or
    *table*) and a stand-in gate that records its arguments. Returns the exit
    code and the stand-in's arguments, ``None`` when it never ran."""
    release = release if release is not None else _load_package_release()
    step = _gate_step(release, PACKAGE_GATE_JOB)
    scripts = tmp_path / "scripts" / "ci"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "release_streams.py").write_text(table or RELEASE_STREAMS_PATH.read_text())
    (scripts / "require_green_lanes.py").write_text(
        "import json, sys\nopen('gate-args.json', 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    recorded = tmp_path / "gate-args.json"
    recorded.unlink(missing_ok=True)
    env = {**os.environ, "GITHUB_REF": ref, "PATH": _python3_on_path(tmp_path)}
    done = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done.returncode, json.loads(recorded.read_text()) if recorded.exists() else None


@pytest.mark.parametrize("key", PACKAGE_STREAMS)
def test_the_package_gate_requires_each_streams_lanes(
    key: str,
    workflow: dict[str, Any],
    tmp_path: Path,
    release: dict[str, Any] | None = None,
    table: str | None = None,
) -> None:
    """The lanes the gate step hands the shared gate for a stream's tag are
    that stream's pinned lanes, each rendered by ci.yml under its prefix."""
    code, args = _run_gate(tmp_path, _ref(key), release, table)
    assert code == 0 and args is not None, f"the {key} gate step failed (exit {code})"
    assert len(args) == 2 and args[0] == "--lanes", f"the gate runs with {args}"
    lanes = _green_lanes_module().parse_lanes(args[1])
    assert set(lanes) == PACKAGE_LANES[key], f"the {key} gate requires {sorted(lanes)}"
    _assert_lane_prefixes_match(workflow, lanes, PACKAGE_RELEASE_YML.name)


@pytest.mark.parametrize("key", ["connectors", "facility"])
def test_the_package_gate__mutation_a_compat_lane_lands_ungated(key: str, tmp_path: Path) -> None:
    """ci.yml carries a compatibility lane the stream's gate does not list."""
    text = RELEASE_STREAMS_PATH.read_text()
    mutated = "\n".join(line for line in text.splitlines() if f'("{key}-compat", ' not in line)
    assert mutated != text, f"no {key}-compat lane in the table; this mutation is stale"
    with pytest.raises(AssertionError, match=f"the {key} gate requires"):
        test_the_package_gate_requires_each_streams_lanes(
            key, _load_workflow(), tmp_path, table=mutated
        )


def test_the_package_gate__mutation_renames_a_lane(tmp_path: Path) -> None:
    workflow = _load_workflow()
    _jobs(workflow)["connectors-standalone"]["name"] = "Standalone connectors suite"
    with pytest.raises(AssertionError, match="release-package.yml looks for"):
        test_the_package_gate_requires_each_streams_lanes("connectors", workflow, tmp_path)


def test_the_package_gate_fails_when_the_table_refuses_the_ref(
    tmp_path: Path, release: dict[str, Any] | None = None
) -> None:
    """The lanes are assigned before the gate runs, under ``set -e``, so a ref
    the table refuses fails the step and never reaches the gate."""
    code, args = _run_gate(tmp_path, "refs/tags/osprey-facility-v2026.12.0-rc1", release)
    assert code != 0 and args is None, f"a refused ref reached the gate with {args}"


def test_the_package_gate_fails__mutation_no_errexit(tmp_path: Path) -> None:
    mutated = _load_package_release()
    step = _gate_step(mutated, PACKAGE_GATE_JOB)
    step["run"] = step["run"].replace("set -euo pipefail\n", "")
    with pytest.raises(AssertionError, match="a refused ref reached the gate"):
        test_the_package_gate_fails_when_the_table_refuses_the_ref(tmp_path, mutated)


def test_the_package_gate_blocks_the_build(release: dict[str, Any] | None = None) -> None:
    release = release if release is not None else _load_package_release()
    jobs = release["jobs"]
    assert jobs[PACKAGE_GATE_JOB]["needs"] == [RESOLVE_JOB]
    needs = jobs[PACKAGE_BUILD_JOB]["needs"]
    assert needs == [RESOLVE_JOB, PACKAGE_GATE_JOB, UPGRADE_CHECK_JOB], f"the build needs {needs}"
    assert jobs[PACKAGE_GATE_JOB]["permissions"]["actions"] == "read"


def test_the_package_gate_blocks_the_build__mutation_ungated_build() -> None:
    mutated = _load_package_release()
    mutated["jobs"][PACKAGE_BUILD_JOB]["needs"] = [RESOLVE_JOB]
    with pytest.raises(AssertionError, match="the build needs"):
        test_the_package_gate_blocks_the_build(mutated)


def test_both_release_workflows_run_the_shared_lane_gate() -> None:
    for release, job in (
        (_load_release(), RELEASE_GATE_JOB),
        (_load_package_release(), PACKAGE_GATE_JOB),
    ):
        step = _gate_step(release, job)
        assert "python3 - <<" not in step["run"], f"{job} still carries an inline gate"


def _run_version_check(
    tmp_path: Path, key: str, files: list[str], release: dict[str, Any] | None = None
) -> int:
    release = release if release is not None else _load_package_release()
    step = _named_step(release, PACKAGE_BUILD_JOB, VERSION_STEP)
    outputs = _stream_outputs(key)
    dist = tmp_path / "dist"
    dist.mkdir()
    for name in files:
        (dist / name).write_text("")
    env = {**os.environ, **{k: _render_resolved(v, outputs) for k, v in step["env"].items()}}
    return subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    ).returncode


def _version_check_files(key: str, case: str) -> list[str]:
    own = _file_prefix(key)
    other = _file_prefix(next(k for k in PACKAGE_DISTS if k != key))
    return {
        "own": [f"{own}{TAGGED}-py3-none-any.whl", f"{own}{TAGGED}.tar.gz"],
        "post": [f"{own}2026.11.0.post4-py3-none-any.whl", f"{own}2026.11.0.post4.tar.gz"],
        "no-sdist": [f"{own}{TAGGED}-py3-none-any.whl"],
        "framework-wheel": [
            f"{own}{TAGGED}-py3-none-any.whl",
            f"{own}{TAGGED}.tar.gz",
            f"osprey_framework-{TAGGED}-py3-none-any.whl",
        ],
        # A stream's tag never ships another stream's package.
        "another-stream": [f"{other}{TAGGED}-py3-none-any.whl", f"{other}{TAGGED}.tar.gz"],
    }[case]


_VERSION_CASES = (
    ("own", True),
    ("post", False),
    ("no-sdist", False),
    ("framework-wheel", False),
    ("another-stream", False),
)


@pytest.mark.parametrize(
    ("key", "case", "ok"),
    [pytest.param(k, c, ok, id=f"{k}-{c}") for k in PACKAGE_STREAMS for c, ok in _VERSION_CASES],
)
def test_the_package_version_check_refuses_anything_but_the_tag(
    tmp_path: Path, key: str, case: str, ok: bool
) -> None:
    """Exactly one wheel and one sdist of the tagged stream's package, both at the tag."""
    assert (_run_version_check(tmp_path, key, _version_check_files(key, case)) == 0) is ok


def test_the_package_version_check__mutation_connectors_glob(tmp_path: Path) -> None:
    """The check the connectors-only workflow had refuses a facility build."""
    mutated = _load_package_release()
    step = _named_step(mutated, PACKAGE_BUILD_JOB, VERSION_STEP)
    step["run"] = step["run"].replace('"$PREFIX"', "osprey_connectors-")
    assert (
        _run_version_check(tmp_path, "facility", _version_check_files("facility", "own"), mutated)
        != 0
    )


@pytest.mark.parametrize("key", PACKAGE_STREAMS)
def test_the_package_build_builds_its_stream_alone(
    key: str, release: dict[str, Any] | None = None
) -> None:
    """A stream's tag builds that stream's package and no other member, at the
    tag minus its prefix, which ``resolve`` refuses rather than normalises."""
    release = release if release is not None else _load_package_release()
    steps = release["jobs"][PACKAGE_BUILD_JOB]["steps"]
    runs = [s.get("run", "") for s in steps]
    build = _named_step(release, PACKAGE_BUILD_JOB, BUILD_STEP)
    assert build["run"].strip() == 'uv build --package "$DIST"', f"the build runs {build['run']!r}"
    dist = _render_resolved(build["env"]["DIST"], _stream_outputs(key))
    assert dist == PACKAGE_DISTS[key], f"a {key} tag builds {dist}"
    assert not any("--all-packages" in r for r in runs)
    assert not any("packaging" in r for r in runs), "the build normalises the version again"
    for version in (TAGGED, "2026.12.0rc1", "2027.1.3b2"):
        assert _stream_outputs(key, version)["version"] == version, (
            "the version is not derived from the tag minus its prefix"
        )


def test_the_package_build__mutation_builds_connectors_for_every_tag() -> None:
    mutated = _load_package_release()
    _named_step(mutated, PACKAGE_BUILD_JOB, BUILD_STEP)["env"]["DIST"] = "osprey-connectors"
    with pytest.raises(AssertionError, match="a facility tag builds osprey-connectors"):
        test_the_package_build_builds_its_stream_alone("facility", mutated)


_RECORDER = """#!/bin/sh
{ printf '%s' "$0"; for arg in "$@"; do printf '\\t%s' "$arg"; done; printf '\\n'; } >> "$CALLS"
"""


def _run_install_check(
    tmp_path: Path, key: str, release: dict[str, Any] | None = None, installed: str | None = None
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    """Run verify-install's step for *key* with ``uv`` and the bare venv stood
    in by recorders. Returns the run and every command it ran, the venv spelled
    back as ``/tmp/lean-check``."""
    release = release if release is not None else _load_package_release()
    step = _named_step(release, PACKAGE_INSTALL_JOB, PACKAGE_INSTALL_STEP)
    outputs = _stream_outputs(key)
    venv = tmp_path / "venv"
    tools = tmp_path / "tools"
    for directory in (venv / "bin", tools, tmp_path / "dist"):
        directory.mkdir(parents=True)
    recorders = [
        (tools / "uv", ""),
        (venv / "bin" / "python", 'case "$*" in *__version__*) echo "$FAKE_VERSION";; esac\n'),
    ]
    for path, extra in recorders:
        path.write_text(_RECORDER + extra)
        path.chmod(0o755)
    for name in _version_check_files(key, "own"):
        (tmp_path / "dist" / name).write_text("")
    calls = tmp_path / "calls.log"
    run = step["run"].replace(LEAN_CHECK_VENV, str(venv))
    assert run != step["run"], f"verify-install no longer installs into {LEAN_CHECK_VENV}"
    env = {
        **os.environ,
        **{k: _render_resolved(v, outputs) for k, v in step["env"].items()},
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "CALLS": str(calls),
        "FAKE_VERSION": installed or outputs["version"],
    }
    done = subprocess.run(
        ["bash", "-c", run], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )
    lines = calls.read_text().splitlines() if calls.exists() else []
    spelled = [
        line.replace(str(tools / "uv"), "uv").replace(str(venv), LEAN_CHECK_VENV).split("\t")
        for line in lines
    ]
    return done, spelled


@pytest.mark.parametrize("key", PACKAGE_STREAMS)
def test_the_package_install_check_walks_and_probes_the_wheel(
    key: str, tmp_path: Path, release: dict[str, Any] | None = None, installed: str | None = None
) -> None:
    """The stream's wheel (with its extras as a separate requirement) goes into
    the bare venv, the shared walk runs on the stream's key, and the installed
    ``__version__`` must be the tag's."""
    done, calls = _run_install_check(tmp_path, key, release, installed)
    assert done.returncode == 0, f"the {key} install check failed: {done.stdout}{done.stderr}"
    venv_python = f"{LEAN_CHECK_VENV}/bin/python"
    module = PACKAGE_DISTS[key].replace("-", "_")
    extras = [PACKAGE_INSTALL_EXTRAS[key]] if key in PACKAGE_INSTALL_EXTRAS else []
    expected = [
        ["uv", "venv", LEAN_CHECK_VENV, "--python", "3.11"],
        [
            "uv",
            "pip",
            "install",
            "--python",
            venv_python,
            f"dist/{_file_prefix(key)}{TAGGED}-py3-none-any.whl",
            *extras,
        ],
        [venv_python, "-I", LEAN_WALK_SCRIPT, key],
        [venv_python, "-I", "-c", f"import {module}; print({module}.__version__)"],
    ]
    assert calls == expected, f"the {key} install check runs {calls}"


def test_the_package_install_check__mutation_drops_the_extras(tmp_path: Path) -> None:
    mutated = _load_package_release()
    step = _named_step(mutated, PACKAGE_INSTALL_JOB, PACKAGE_INSTALL_STEP)
    run = step["run"]
    step["run"] = run.replace('install+=("${DIST}[${LEAN_EXTRAS}]")', ":")
    assert step["run"] != run, "the extras moved; this mutation is stale"
    with pytest.raises(AssertionError, match="the facility install check runs"):
        test_the_package_install_check_walks_and_probes_the_wheel("facility", tmp_path, mutated)


def test_the_package_install_check__mutation_installed_version_differs(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="the connectors install check failed"):
        test_the_package_install_check_walks_and_probes_the_wheel(
            "connectors", tmp_path, installed="2026.11.0.post4"
        )


def _lean_walk_invocations(steps: list[dict[str, Any]]) -> list[str]:
    return [s["run"] for s in steps if LEAN_WALK_SCRIPT in s.get("run", "")]


def test_both_lean_wheel_checks_run_the_shared_walk(
    package_steps: tuple[tuple[str, ...], ...] | None = None,
) -> None:
    """The wheel a tag publishes passes the check every PR runs, isolated from the
    checkout. Every PR runs it through the package check, whose steps are
    declared once, in ``PACKAGE_STEPS`` of scripts/check.py: one walk per
    stream the check builds, each named by its key in the stream table."""
    steps = framework_checks.PACKAGE_STEPS if package_steps is None else package_steps
    walks = [step for step in steps if LEAN_WALK_SCRIPT in step]
    assert walks == [(python, "-I", LEAN_WALK_SCRIPT, key) for python, key in LEAN_WALKS], (
        f"the package check must run {LEAN_WALK_SCRIPT} once per stream, in isolated mode "
        f"from its bare venv; it runs {walks}"
    )
    assert (
        "uv",
        "pip",
        "install",
        "--python",
        "{scratch}/lean/bin/python",
        "dist/osprey_connectors-*.whl",
    ) in steps
    # The release half: one walk, on the resolved stream key, from the bare venv
    # the wheel went into. test_the_package_install_check_walks_and_probes_the_wheel
    # runs it per stream.
    install = _load_package_release()["jobs"][PACKAGE_INSTALL_JOB]
    runs = _lean_walk_invocations(install["steps"])
    where = f"{PACKAGE_RELEASE_YML.name} {PACKAGE_INSTALL_JOB}"
    assert len(runs) == 1, f"{where} does not run {LEAN_WALK_SCRIPT}"
    assert f'{LEAN_CHECK_VENV}/bin/python -I {LEAN_WALK_SCRIPT} "$KEY"\n' in runs[0], (
        f"{where} must run the walk in isolated mode from the bare venv"
    )
    assert f'uv pip install --python {LEAN_CHECK_VENV}/bin/python "${{install[@]}}"' in runs[0]
    step = _named_step(
        {"jobs": {PACKAGE_INSTALL_JOB: install}}, PACKAGE_INSTALL_JOB, PACKAGE_INSTALL_STEP
    )
    assert step["env"]["KEY"] == "${{ needs.resolve.outputs.key }}"


def test_both_lean_wheel_checks_run_the_shared_walk__mutation_inline_probe() -> None:
    """The regression: the package check walks the wheel with a copy of its own."""
    steps = tuple(
        ("{scratch}/lean/bin/python", "-c", "import osprey_connectors")
        if LEAN_WALK_SCRIPT in step and "connectors" in step
        else step
        for step in framework_checks.PACKAGE_STEPS
    )
    assert steps != framework_checks.PACKAGE_STEPS, "no connectors walk; this mutation is stale"
    with pytest.raises(AssertionError, match="must run scripts/ci/lean_import_walk"):
        test_both_lean_wheel_checks_run_the_shared_walk(steps)


def test_both_lean_wheel_checks_run_the_shared_walk__mutation_drops_the_stream_key() -> None:
    """A walk with no key walks no stream: the script refuses it, so the step
    must name the stream."""
    steps = tuple(
        step[:-1] if LEAN_WALK_SCRIPT in step and step[-1] == "facility" else step
        for step in framework_checks.PACKAGE_STEPS
    )
    assert steps != framework_checks.PACKAGE_STEPS, "no facility walk; this mutation is stale"
    with pytest.raises(AssertionError, match="once per stream"):
        test_both_lean_wheel_checks_run_the_shared_walk(steps)


def _facility_lean_wheel_install_missing(steps: tuple[tuple[str, ...], ...]) -> list[str]:
    """What the facility walk's install lacks (empty = only local OSPREY wheels)."""
    python = {key: py for py, key in LEAN_WALKS}["facility"]
    installs = [s for s in steps if s[:3] == ("uv", "pip", "install") and python in s]
    if len(installs) != 1:
        return [f"one install into {python}"]
    install = installs[0]
    missing = [
        part
        for part in (
            "dist/osprey_facility-*.whl",
            "osprey-facility[mml]",
            "dist/osprey_connectors-*.whl",
        )
        if part not in install
    ]
    if "--find-links" not in install or install[install.index("--find-links") + 1] != "dist":
        missing.append("--find-links dist")
    # A bracket glob is a character class to the shell and to _expand alike.
    missing += [f"no glob extra ({part})" for part in install if "*" in part and "[" in part]
    missing += [f"no framework wheel ({part})" for part in install if "osprey_framework" in part]
    return missing


def test_the_facility_lean_wheel_installs_only_local_osprey_wheels() -> None:
    """The facility walk judges this tree's wheel and its ``mml`` extra, with the
    connectors wheel this check built: the wheel and the extra are separate
    parts, and ``--find-links dist`` plus the named connectors wheel keep every
    OSPREY package off PyPI. Third-party dependencies come from the index."""
    assert _facility_lean_wheel_install_missing(framework_checks.PACKAGE_STEPS) == []
    steps = framework_checks.PACKAGE_STEPS
    build = steps.index(("uv", "build", "--package", "osprey-facility"))
    twine = steps.index(
        ("uvx", "twine", "check", "dist/osprey_facility-*.tar.gz", "dist/osprey_facility-*.whl")
    )
    walk = steps.index(("{scratch}/facility/bin/python", "-I", LEAN_WALK_SCRIPT, "facility"))
    probe = next(
        i
        for i, step in enumerate(steps)
        if step[:3] == ("{scratch}/facility/bin/python", "-I", "-c")
        and "osprey_facility.__version__" in step[-1]
    )
    assert build < twine < walk < probe


def test_the_facility_lean_wheel_installs_only_local_osprey_wheels__mutation_glob_extra() -> None:
    steps = tuple(
        tuple("dist/osprey_facility-*.whl[mml]" if p == "osprey-facility[mml]" else p for p in s)
        for s in framework_checks.PACKAGE_STEPS
    )
    assert steps != framework_checks.PACKAGE_STEPS, "no facility extra; this mutation is stale"
    assert _facility_lean_wheel_install_missing(steps) != []


def test_the_facility_lean_wheel_installs_only_local_osprey_wheels__mutation_no_find_links() -> (
    None
):
    steps = tuple(
        tuple(p for p in s if p not in ("--find-links", "dist"))
        if "{scratch}/facility/bin/python" in s and s[:3] == ("uv", "pip", "install")
        else s
        for s in framework_checks.PACKAGE_STEPS
    )
    assert steps != framework_checks.PACKAGE_STEPS, "no facility install; this mutation is stale"
    assert "--find-links dist" in _facility_lean_wheel_install_missing(steps)


def _panels_lane_runs(workflow: dict[str, Any] | None = None) -> str:
    wf = _load_workflow() if workflow is None else workflow
    return "\n".join(s.get("run", "") for s in _jobs(wf)[PANELS_STANDALONE_JOB]["steps"])


def _panels_lean_wheel_missing(runs: str) -> list[str]:
    """What the panels lane's wheel checks lack (empty = all present, in order)."""
    wanted = (
        "uv build --package osprey-panels --out-dir dist/",
        '[ "${#wheels[@]}" -eq 1 ]',
        '[ "${#sdists[@]}" -eq 1 ]',
        'uvx twine check "${sdists[0]}" "${wheels[0]}"',
        "uv pip install --python /tmp/panels-lean/bin/python dist/osprey_panels-*.whl",
        f"/tmp/panels-lean/bin/python -I {LEAN_WALK_SCRIPT} panels\n",
        "/tmp/panels-lean/bin/python -I -c 'import osprey_panels; print(osprey_panels.__version__)'",
    )
    missing = [line for line in wanted if line not in runs]
    if missing:
        return missing
    positions = [runs.index(line) for line in wanted]
    if positions != sorted(positions):
        return ["the build, twine check, install, walk and version probe in that order"]
    if "--wheel" in runs.split("uv build --package osprey-panels", 1)[1].split("\n", 1)[0]:
        return ["an sdist build (the wheel built from it)"]
    return []


def test_the_panels_lane_lean_wheel_walks_the_wheel_it_builds() -> None:
    """Panels is not built by the package check; its standalone lane builds the
    sdist and the wheel from it, has twine judge
    exactly one of each, and walks that wheel from a bare venv. The walk refuses
    the framework and the other component packages."""
    assert _panels_lean_wheel_missing(_panels_lane_runs()) == []


def test_the_panels_lane_lean_wheel_walks_the_wheel_it_builds__mutation_wheel_only() -> None:
    runs = _panels_lane_runs()
    mutated = runs.replace(
        "uv build --package osprey-panels --out-dir dist/",
        "uv build --package osprey-panels --wheel --out-dir dist/",
    )
    assert mutated != runs, "the panels build moved; this mutation is stale"
    assert _panels_lean_wheel_missing(mutated) != []


def test_the_panels_lane_lean_wheel_walks_the_wheel_it_builds__mutation_drops_the_walk() -> None:
    runs = _panels_lane_runs()
    mutated = runs.replace(f"-I {LEAN_WALK_SCRIPT} panels", "-I -c 'import osprey_panels'")
    assert mutated != runs, "the panels walk moved; this mutation is stale"
    assert _panels_lean_wheel_missing(mutated) != []


def test_the_package_jobs_that_read_tags_fetch_them(
    release: dict[str, Any] | None = None,
) -> None:
    """The gate walks the tag's parents and the build describes the package's
    tags; a shallow checkout has neither and builds a wrong version silently."""
    release = release if release is not None else _load_package_release()
    for job in (PACKAGE_GATE_JOB, PACKAGE_BUILD_JOB):
        checkout = next(
            s
            for s in release["jobs"][job]["steps"]
            if str(s.get("uses", "")).startswith("actions/checkout@")
        )
        assert checkout.get("with", {}).get("fetch-depth") == 0, f"{job} checks out shallow"


def test_the_package_jobs_that_read_tags_fetch_them__mutation_shallow_build() -> None:
    mutated = _load_package_release()
    for step in mutated["jobs"][PACKAGE_BUILD_JOB]["steps"]:
        if str(step.get("uses", "")).startswith("actions/checkout@"):
            step.pop("with")
    with pytest.raises(AssertionError, match="build checks out shallow"):
        test_the_package_jobs_that_read_tags_fetch_them(mutated)


def test_the_package_artifacts_travel_under_the_streams_name(
    release: dict[str, Any] | None = None,
) -> None:
    """The upload and both downloads name one artifact, the stream's."""
    release = release if release is not None else _load_package_release()
    for key in PACKAGE_STREAMS:
        outputs = _stream_outputs(key)
        names = {
            f"{job}/{step['uses'].split('@')[0]}": _render_resolved(step["with"]["name"], outputs)
            for job, spec in release["jobs"].items()
            for step in spec["steps"]
            if str(step.get("uses", "")).startswith(
                ("actions/upload-artifact@", "actions/download-artifact@")
            )
        }
        assert len(names) == 3 and set(names.values()) == {f"{key}-distributions"}, (
            f"the {key} artifacts travel as {names}"
        )


def test_the_package_artifacts__mutation_a_fixed_name() -> None:
    mutated = _load_package_release()
    for step in mutated["jobs"]["publish-to-pypi"]["steps"]:
        if str(step.get("uses", "")).startswith("actions/download-artifact@"):
            step["with"]["name"] = "connectors-distributions"
    with pytest.raises(AssertionError, match="the facility artifacts travel"):
        test_the_package_artifacts_travel_under_the_streams_name(mutated)


def test_both_release_workflows_extract_notes_with_the_shared_script() -> None:
    for release, changelog in (
        (_load_release(), "CHANGELOG.md"),
        (_load_package_release(), '"$CHANGELOG"'),
    ):
        runs = " ".join(s.get("run", "") for s in release["jobs"][RELEASE_JOB]["steps"])
        assert f'python3 scripts/ci/release_notes.py {changelog} "$VERSION"' in runs
        assert "sed -n" not in runs, "an inline sed extractor drops a last section's last line"


@pytest.mark.parametrize("key", PACKAGE_STREAMS)
def test_the_package_release_notes_come_from_its_own_changelog(
    key: str, release: dict[str, Any] | None = None
) -> None:
    """The notes are the package's own changelog section; the release is named
    ``<dist> v<version>`` and never becomes Latest."""
    release = release if release is not None else _load_package_release()
    outputs = _stream_outputs(key)
    job = release["jobs"][RELEASE_JOB]
    notes = _named_step(release, RELEASE_JOB, NOTES_STEP)
    changelog = _render_resolved(notes["env"]["CHANGELOG"], outputs)
    assert changelog == f"packages/{PACKAGE_DISTS[key]}/CHANGELOG.md", (
        f"the {key} notes come from {changelog}"
    )
    assert _render_resolved(notes["env"]["VERSION"], outputs) == outputs["version"]
    create = next(s for s in job["steps"] if str(s.get("uses", "")).startswith("softprops/"))
    assert create["with"]["make_latest"] is False, f"a {key} release must not become Latest"
    name = _render_resolved(create["with"]["name"], outputs)
    assert name == f"{PACKAGE_DISTS[key]} v{outputs['version']}", (
        f"the {key} release is named {name!r}"
    )
    assert job["permissions"] == {"contents": "write"}


def test_the_package_release_notes__mutation_connectors_changelog() -> None:
    mutated = _load_package_release()
    notes = _named_step(mutated, RELEASE_JOB, NOTES_STEP)
    notes["env"]["CHANGELOG"] = "packages/osprey-connectors/CHANGELOG.md"
    with pytest.raises(AssertionError, match="the facility notes come from"):
        test_the_package_release_notes_come_from_its_own_changelog("facility", mutated)


def test_the_package_release_notes__mutation_becomes_latest() -> None:
    mutated = _load_package_release()
    for step in mutated["jobs"][RELEASE_JOB]["steps"]:
        if str(step.get("uses", "")).startswith("softprops/"):
            step["with"]["make_latest"] = True
    with pytest.raises(AssertionError, match="must not become Latest"):
        test_the_package_release_notes_come_from_its_own_changelog("facility", mutated)


@pytest.mark.parametrize("key", PACKAGE_STREAMS)
def test_the_package_release_flags_its_prereleases(
    key: str, release: dict[str, Any] | None = None
) -> None:
    """Exactly ``X.Y.Z`` is a final release, the whitelist release.yml uses;
    every other version is flagged a pre-release on the GitHub release."""
    release = release if release is not None else _load_package_release()
    create = next(
        s
        for s in release["jobs"][RELEASE_JOB]["steps"]
        if str(s.get("uses", "")).startswith("softprops/")
    )
    assert create["with"]["prerelease"] == PRERELEASE_FLAG, (
        f"the release flags prerelease as {create['with']['prerelease']!r}"
    )
    for version, flagged in (
        (TAGGED, "false"),
        ("2026.12.0rc1", "true"),
        ("2026.12.0b2", "true"),
        ("2026.12.0a1", "true"),
        ("2026.12.0.dev3", "true"),
    ):
        assert _stream_outputs(key, version)["prerelease"] == flagged, (
            f"{key} {version} is misflagged"
        )


def test_the_package_release_flags__mutation_inverted() -> None:
    mutated = _load_package_release()
    for step in mutated["jobs"][RELEASE_JOB]["steps"]:
        if str(step.get("uses", "")).startswith("softprops/"):
            step["with"]["prerelease"] = "${{ needs.resolve.outputs.prerelease == 'false' }}"
    with pytest.raises(AssertionError, match="flags prerelease as"):
        test_the_package_release_flags_its_prereleases("connectors", mutated)


def _framework_build_commands(release: dict[str, Any]) -> list[str]:
    step = next(s for s in release["jobs"]["build"]["steps"] if s.get("name") == "Build packages")
    return [line.strip() for line in step["run"].splitlines() if line.strip()]


def test_the_framework_release_builds_its_lockstep_members_only(
    release: dict[str, Any] | None = None,
) -> None:
    """Every workspace member but the component packages (osprey-connectors
    and osprey-facility, each released from its own tags by
    release-package.yml, and osprey-panels, which is not published) rides the
    v-tag; a member added later fails here until the release builds it."""
    release = release if release is not None else _load_release()
    members = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["uv"]["workspace"][
        "members"
    ]
    components = {p.dist for p in _stream_table().PACKAGES}
    assert {"osprey-connectors", "osprey-facility", "osprey-panels"} <= components
    lockstep = sorted(Path(m).name for m in members if Path(m).name not in components)
    expected = ["uv build", *(f"uv build --package {m}" for m in lockstep)]
    assert _framework_build_commands(release) == expected, (
        f"the framework release builds {_framework_build_commands(release)}"
    )
    text = yaml.safe_dump(release)
    assert "--all-packages" not in text, "release.yml builds every package again"


def test_the_framework_release_builds__mutation_all_packages() -> None:
    mutated = _load_release()
    step = next(s for s in mutated["jobs"]["build"]["steps"] if s.get("name") == "Build packages")
    step["run"] = "uv build --all-packages\n"
    with pytest.raises(AssertionError, match="the framework release builds"):
        test_the_framework_release_builds_its_lockstep_members_only(mutated)


def _component_dists() -> str:
    """What build's `List the component packages` step exports as `component_dists`."""
    release = _load_release()
    step = next(s for s in release["jobs"]["build"]["steps"] if s.get("id") == "streams")
    assert "release_streams.py dists --joined" in step["run"]
    assert release["jobs"]["build"]["outputs"]["component_dists"] == (
        "${{ steps.streams.outputs.component_dists }}"
    )
    return subprocess.run(
        [sys.executable, str(RELEASE_STREAMS_PATH), "dists", "--joined"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout.strip()


def test_the_framework_version_check_refuses_a_connectors_artifact(tmp_path: Path) -> None:
    """The refusal is derived from PACKAGES: a wheel of any component package
    in dist/, published or not, fails the check, and an empty list fails it
    rather than checking nothing."""
    step = next(
        s for s in _load_release()["jobs"]["build"]["steps"] if s.get("name") == VERSION_STEP
    )
    assert step["env"]["COMPONENT_DISTS"] == "${{ steps.streams.outputs.component_dists }}"
    dists = _component_dists()
    assert dists.split() == [p.dist_prefix for p in _stream_table().PACKAGES]
    assert "osprey_panels-" in dists.split(), "an unpublished panels wheel is not refused"
    dist = tmp_path / "dist"
    dist.mkdir()

    def run(component_dists: str = dists) -> int:
        env = {
            **os.environ,
            "GITHUB_REF": "refs/tags/v2026.10.0",
            "COMPONENT_DISTS": component_dists,
        }
        return subprocess.run(
            ["bash", "-c", step["run"]],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        ).returncode

    for name in (
        "osprey_framework-2026.10.0-py3-none-any.whl",
        "pyaml_cs_osprey-2026.10.0-py3-none-any.whl",
    ):
        (dist / name).write_text("")
    assert run() == 0
    assert run("") != 0, "an empty stream list leaves the refusal checking nothing"
    for prefix in dists.split():
        component = dist / f"{prefix}2026.10.0-py3-none-any.whl"
        component.write_text("")
        assert run() != 0, f"the version check accepts {component.name}"
        component.unlink()


# ---------------------------------------------------------------------------
# Both release workflows: least privilege, tag guards, tags on main
# ---------------------------------------------------------------------------
#
# The jobs that install from PyPI and run what they installed must hold no
# write scope, so nothing at workflow level writes: only the PyPI upload mints
# an OIDC token and only the GitHub release writes contents. Every framework
# job is guarded on a tag ref, not a ref name a branch could carry. And both
# gates refuse a tag main cannot reach, which the lane gate alone lets through
# whenever the off-main commit's tree had a green run.

#: ``{job: write scopes}`` each release workflow may grant, and nothing else.
RELEASE_WRITE_SCOPES = {
    "publish-to-pypi": {"id-token"},
    "create-github-release": {"contents"},
}
FRAMEWORK_TAG_GUARD = f"{_REPOSITORY_GUARD} && startsWith(github.ref, 'refs/tags/v')"
ON_MAIN_STEP = "Require the tagged commit on main"


def _both_releases() -> list[tuple[str, dict[str, Any], str]]:
    """``(file name, workflow, gate job)`` for each release workflow."""
    return [
        (RELEASE_YML.name, _load_release(), RELEASE_GATE_JOB),
        (PACKAGE_RELEASE_YML.name, _load_package_release(), PACKAGE_GATE_JOB),
    ]


def _assert_least_privilege(name: str, release: dict[str, Any]) -> None:
    assert release.get("permissions") == {"contents": "read"}, (
        f"{name} grants {release.get('permissions')} at workflow level"
    )
    assert _write_scopes(release) == RELEASE_WRITE_SCOPES, (
        f"{name} write scopes: {_write_scopes(release)}"
    )


@pytest.mark.parametrize("index", [0, 1], ids=["release.yml", "release-package.yml"])
def test_each_release_workflow_writes_only_where_it_must(index: int) -> None:
    name, release, _ = _both_releases()[index]
    _assert_least_privilege(name, release)


def test_release_least_privilege__mutation_workflow_level_write() -> None:
    """The shape release.yml had: both scopes for every job."""
    release = _load_release()
    release["permissions"] = {"contents": "write", "id-token": "write"}
    with pytest.raises(AssertionError, match="at workflow level"):
        _assert_least_privilege("release.yml", release)


def test_release_least_privilege__mutation_a_job_escalates() -> None:
    release = _load_release()
    release["jobs"]["verify-pypi-resolvable"]["permissions"] = {"id-token": "write"}
    with pytest.raises(AssertionError, match="write scopes"):
        _assert_least_privilege("release.yml", release)


def test_the_reusable_install_docs_check_needs_no_write_scope() -> None:
    """A called workflow gets at most its caller's scopes; it must not need more."""
    called = yaml.safe_load((WORKFLOWS_DIR / "validate-install-docs.yml").read_text())
    for job in called["jobs"].values():
        assert not _write_scopes({"jobs": {"_": job}}), job


def test_every_framework_release_job_runs_only_on_a_version_tag(
    release: dict[str, Any] | None = None,
) -> None:
    """`github.ref_name` is also a branch's name; `refs/tags/v` is a tag only."""
    release = release if release is not None else _load_release()
    for name, job in release["jobs"].items():
        assert job.get("if") == FRAMEWORK_TAG_GUARD, (
            f"{name} is not guarded on the repository and the tag ref"
        )


def test_every_framework_release_job__mutation_ref_name_guard() -> None:
    mutated = _load_release()
    mutated["jobs"]["build"]["if"] = f"{_REPOSITORY_GUARD} && startsWith(github.ref_name, 'v')"
    with pytest.raises(AssertionError, match="build is not guarded"):
        test_every_framework_release_job_runs_only_on_a_version_tag(mutated)


def _on_main_step(release: dict[str, Any], job: str) -> dict[str, Any]:
    steps = release["jobs"][job]["steps"]
    found = [s for s in steps if s.get("name") == ON_MAIN_STEP]
    assert len(found) == 1, f"{job} has no {ON_MAIN_STEP!r} step"
    assert steps.index(found[0]) < steps.index(_gate_step(release, job)), (
        f"{job} checks main only after the lane gate"
    )
    return found[0]


def test_both_release_gates_require_the_tag_on_main() -> None:
    """One check, two copies held equal, ahead of the lane gate it covers for."""
    steps = [_on_main_step(release, job) for _, release, job in _both_releases()]
    assert steps[0]["run"] == steps[1]["run"], "the two on-main checks differ"
    assert steps[0]["env"] == steps[1]["env"]


def test_both_release_gates_require_the_tag_on_main__mutation_drops_one() -> None:
    release = _load_package_release()
    steps = release["jobs"][PACKAGE_GATE_JOB]["steps"]
    steps[:] = [s for s in steps if s.get("name") != ON_MAIN_STEP]
    with pytest.raises(AssertionError, match="has no"):
        _on_main_step(release, PACKAGE_GATE_JOB)


def _git_in(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return done.stdout.strip()


def test_the_on_main_check_refuses_a_commit_main_cannot_reach(tmp_path: Path) -> None:
    """Run against a scratch origin: a commit on main passes, one on a side branch does not."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git_in(origin, "init", "-q", "-b", "main")
    _git_in(origin, "commit", "-q", "--allow-empty", "-m", "a")
    _git_in(origin, "commit", "-q", "--allow-empty", "-m", "b")
    on_main = _git_in(origin, "rev-parse", "HEAD")
    _git_in(origin, "checkout", "-q", "-b", "side", "HEAD~1")
    _git_in(origin, "commit", "-q", "--allow-empty", "-m", "c")
    off_main = _git_in(origin, "rev-parse", "HEAD")
    clone = tmp_path / "clone"
    _git_in(tmp_path, "clone", "-q", "--no-checkout", str(origin), str(clone))
    _git_in(clone, "fetch", "-q", "origin", off_main)

    script = _on_main_step(_load_release(), RELEASE_GATE_JOB)["run"]

    def run(sha: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "TAG_SHA": sha, "TAG_NAME": "v2026.10.0"}
        return subprocess.run(
            ["bash", "-c", script], cwd=clone, env=env, capture_output=True, text=True, timeout=60
        )

    assert run(on_main).returncode == 0
    refused = run(off_main)
    assert refused.returncode == 1
    assert "v2026.10.0" in refused.stdout and "is not on main" in refused.stdout


# ---------------------------------------------------------------------------
# Neither release workflow publishes while the upgrade ledger is not ready
# ---------------------------------------------------------------------------
#
# `scripts/check_upgrade_release.py` judges the tag. Both workflows run it in a
# job of the same name that the build and the publish wait for. An
# osprey-connectors tag has nothing to judge: there the job skips its steps and
# succeeds, because a job skipped whole would skip the build and the publish.

UPGRADE_CHECK_JOB = "verify-upgrade-release"
UPGRADE_CHECK_RUN = 'uv run python scripts/check_upgrade_release.py --tag "$TAG_NAME"'
UPGRADE_CHECK_SYNC = "uv sync --locked --extra dev"
#: The `if:` of each step after the checkout in release-package.yml.
NOT_CONNECTORS = "needs.resolve.outputs.key != 'connectors'"

_RELEASE_LOADERS: dict[str, Callable[[], dict[str, Any]]] = {
    RELEASE_YML.name: _load_release,
    PACKAGE_RELEASE_YML.name: _load_package_release,
}
_each_release_workflow = pytest.mark.parametrize("name", sorted(_RELEASE_LOADERS))


@_each_release_workflow
def test_the_upgrade_check_blocks_the_build_and_the_publish(
    name: str, release: dict[str, Any] | None = None
) -> None:
    jobs = (release if release is not None else _RELEASE_LOADERS[name]())["jobs"]
    for job in ("build", PUBLISH_JOB):
        assert UPGRADE_CHECK_JOB in jobs[job]["needs"], (
            f"{name}: {job} does not wait for {UPGRADE_CHECK_JOB}"
        )


@_each_release_workflow
@pytest.mark.parametrize("job", ["build", PUBLISH_JOB])
def test_the_upgrade_check_blocks__mutation_drops_the_need(name: str, job: str) -> None:
    mutated = _RELEASE_LOADERS[name]()
    mutated["jobs"][job]["needs"].remove(UPGRADE_CHECK_JOB)
    with pytest.raises(AssertionError, match=f"{job} does not wait for"):
        test_the_upgrade_check_blocks_the_build_and_the_publish(name, mutated)


@_each_release_workflow
def test_the_upgrade_check_judges_the_tag_from_the_locked_project(
    name: str, release: dict[str, Any] | None = None
) -> None:
    """The job installs the lock file's versions over the full history, runs the
    script on the pushed tag, and a refusal fails it."""
    release = release if release is not None else _RELEASE_LOADERS[name]()
    job = release["jobs"][UPGRADE_CHECK_JOB]
    checkout, uv, sync, check = job["steps"]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["fetch-depth"] == 0, f"{name}: the upgrade check checks out shallow"
    assert uv["uses"] == "./.github/actions/setup-uv"
    assert sync["run"].strip() == UPGRADE_CHECK_SYNC
    assert check["run"].strip() == UPGRADE_CHECK_RUN, f"{name}: the job runs {check['run']!r}"
    assert check["env"] == {"TAG_NAME": "${{ github.ref_name }}"}
    assert not [part for part in (job, *job["steps"]) if "continue-on-error" in part], (
        f"{name}: a refusal does not fail the job"
    )


@_each_release_workflow
def test_the_upgrade_check_judges_the_tag__mutation_shallow_checkout(name: str) -> None:
    mutated = _RELEASE_LOADERS[name]()
    mutated["jobs"][UPGRADE_CHECK_JOB]["steps"][0]["with"]["fetch-depth"] = 1
    with pytest.raises(AssertionError, match="checks out shallow"):
        test_the_upgrade_check_judges_the_tag_from_the_locked_project(name, mutated)


@_each_release_workflow
def test_the_upgrade_check_judges_the_tag__mutation_ignores_a_refusal(name: str) -> None:
    mutated = _RELEASE_LOADERS[name]()
    mutated["jobs"][UPGRADE_CHECK_JOB]["continue-on-error"] = True
    with pytest.raises(AssertionError, match="a refusal does not fail the job"):
        test_the_upgrade_check_judges_the_tag_from_the_locked_project(name, mutated)


def test_the_upgrade_check_stands_down_for_connectors_alone(
    release: dict[str, Any] | None = None, package: dict[str, Any] | None = None
) -> None:
    """Every step of release.yml's job runs. In release-package.yml a connectors
    tag skips all but the checkout, and every other stream runs all of them."""
    release = release if release is not None else _load_release()
    package = package if package is not None else _load_package_release()
    assert "connectors" in PACKAGE_STREAMS, "no stream has the key the job stands down for"
    assert [s.get("if") for s in release["jobs"][UPGRADE_CHECK_JOB]["steps"]] == [None] * 4
    job = package["jobs"][UPGRADE_CHECK_JOB]
    assert job["needs"] == [RESOLVE_JOB]
    conditions = [s.get("if") for s in job["steps"]]
    assert conditions == [None, *[NOT_CONNECTORS] * 3], f"the steps run on {conditions}"


def test_the_upgrade_check_stands_down__mutation_a_connectors_tag_installs() -> None:
    mutated = _load_package_release()
    del mutated["jobs"][UPGRADE_CHECK_JOB]["steps"][2]["if"]
    with pytest.raises(AssertionError, match="the steps run on"):
        test_the_upgrade_check_stands_down_for_connectors_alone(package=mutated)


def test_the_upgrade_check_stands_down__mutation_a_facility_tag_is_not_judged() -> None:
    mutated = _load_package_release()
    mutated["jobs"][UPGRADE_CHECK_JOB]["steps"][3]["if"] = "needs.resolve.outputs.key == 'panels'"
    with pytest.raises(AssertionError, match="the steps run on"):
        test_the_upgrade_check_stands_down_for_connectors_alone(package=mutated)


# ---------------------------------------------------------------------------
# The type check's stubs are declared where CI installs them: the dev extra
# ---------------------------------------------------------------------------
#
# An import in `src/` that ships no inline types needs its stub distribution in
# the `dev` extra. Without it the checker reports a per-module `import-untyped`
# error ("Library stubs not installed for ...") and gives every value from that
# library the type `Any`, and `scripts/mypy_gate.py` refuses to judge a run
# carrying one: it exits 2 rather than pass a report in which those values are
# `Any`. So an undeclared stub distribution turns the type-check lane red
# instead of quietly widening the modules that import it.


#: Stub distributions the `dev` extra carries, keyed by the import each one
#: serves. Silencing the diagnostic instead — disabling the `import-untyped`
#: code for these modules — buys a green gate over a report in which every
#: value from these libraries is `Any`, which is the opposite of checking the
#: modules that import them.
STUB_DISTRIBUTIONS = {
    "types-PyYAML": "yaml",
    "types-Markdown": "markdown",
}


def _dev_extra(pyproject: dict[str, Any]) -> list[str]:
    return pyproject["project"]["optional-dependencies"]["dev"]


def _declared_names(deps: list[str]) -> set[str]:
    return {canonicalize_name(Requirement(dep).name) for dep in deps}


def test_the_type_check_declares_a_stub_for_every_stubless_import(
    pyproject: dict[str, Any],
) -> None:
    """Every import named here appears in `src/` and ships no types of its own,
    so an undeclared stub distribution costs the run its verdict: the checker
    reports `import-untyped` for that import and the gate refuses to judge
    what it produced."""
    declared = _declared_names(_dev_extra(pyproject))
    for distribution, module in STUB_DISTRIBUTIONS.items():
        assert canonicalize_name(distribution) in declared, (
            f"the `dev` extra must declare {distribution} — without it every "
            f"`import {module}` in src/ reports `import-untyped` and the type-check "
            f"gate refuses to judge the run"
        )


@pytest.mark.parametrize("distribution", sorted(STUB_DISTRIBUTIONS))
def test_the_type_check_declares_a_stub__mutation_drops_one(distribution: str) -> None:
    """Dropping either one must fail: one absent stub is refused by the gate
    exactly as thoroughly as both are."""
    mutated = _load_pyproject()
    mutated["project"]["optional-dependencies"]["dev"] = [
        dep
        for dep in _dev_extra(mutated)
        if canonicalize_name(Requirement(dep).name) != canonicalize_name(distribution)
    ]
    with pytest.raises(AssertionError, match=distribution):
        test_the_type_check_declares_a_stub_for_every_stubless_import(mutated)


def test_the_type_checker_is_pinned_to_one_minor(pyproject: dict[str, Any]) -> None:
    """The gate holds the tree to zero errors under one checker, so the checker is
    named as precisely as that verdict. A floor alone lets a new minor report errors
    no diff introduced, and the gate would blame the change."""
    requirements = [
        Requirement(dep)
        for dep in _dev_extra(pyproject)
        if canonicalize_name(Requirement(dep).name) == canonicalize_name("mypy")
    ]
    assert requirements, "the `dev` extra must declare mypy"
    operators = {spec.operator for spec in requirements[0].specifier}
    assert ">=" in operators, "the mypy requirement must carry a lower bound"
    assert "<" in operators, (
        "the mypy requirement must carry an upper bound — an unpinned minor "
        "can red the gate on a change that introduced nothing"
    )


def test_the_type_checker_is_pinned__mutation_drops_the_ceiling() -> None:
    """A bare `mypy` is the state this guard exists to refuse."""
    mutated = _load_pyproject()
    mutated["project"]["optional-dependencies"]["dev"] = [
        "mypy" if canonicalize_name(Requirement(dep).name) == canonicalize_name("mypy") else dep
        for dep in _dev_extra(mutated)
    ]
    with pytest.raises(AssertionError):
        test_the_type_checker_is_pinned_to_one_minor(mutated)


# ---------------------------------------------------------------------------
# The type check completes: it does not follow an installed package the
# configured Python cannot parse
# ---------------------------------------------------------------------------
#
# A syntax error raised while mypy parses a followed dependency is fatal to the
# whole run: the checker stops with "errors prevented further checking" and
# examines no module. Nothing in this tree imports
# sphinx; mypy reaches it through bokeh's own property module, bokeh ships
# types, so `ignore_missing_imports` never applies. Sphinx's source uses syntax
# newer than the `python_version` this project targets, and that floor is the
# point of the check — so the package mypy cannot parse is the thing that gives,
# not the version it is parsed against.


def _mypy_overrides(pyproject: dict[str, Any]) -> list[dict[str, Any]]:
    return pyproject["tool"]["mypy"]["overrides"]


def test_the_type_check_completes_over_the_declared_targets(
    pyproject: dict[str, Any],
) -> None:
    """Pinned so the block cannot be dropped as mysterious: without it the run
    ends in "errors prevented further checking" and no module is examined."""
    skipped = [
        override for override in _mypy_overrides(pyproject) if "sphinx.*" in override["module"]
    ]
    assert skipped, "[tool.mypy] must carry an override for `sphinx.*`"
    for override in skipped:
        assert override.get("follow_imports") == "skip", (
            'the `sphinx.*` override must set follow_imports = "skip" — '
            "ignore_missing_imports does not apply to a package that ships types"
        )


def test_the_type_check_completes__mutation_drops_the_override() -> None:
    mutated = _load_pyproject()
    mutated["tool"]["mypy"]["overrides"] = [
        override for override in _mypy_overrides(mutated) if "sphinx.*" not in override["module"]
    ]
    with pytest.raises(AssertionError, match="sphinx"):
        test_the_type_check_completes_over_the_declared_targets(mutated)


def test_the_type_check_completes__mutation_weakens_the_override() -> None:
    """Swapping the skip for `ignore_missing_imports` must fail: bokeh's
    dependency ships types, so the import is never missing and the run still
    follows it into syntax it cannot parse."""
    mutated = _load_pyproject()
    for override in _mypy_overrides(mutated):
        if "sphinx.*" in override["module"]:
            del override["follow_imports"]
            override["ignore_missing_imports"] = True
    with pytest.raises(AssertionError, match="follow_imports"):
        test_the_type_check_completes_over_the_declared_targets(mutated)


# ---------------------------------------------------------------------------
# The type check resolves the same packages however it is invoked
# ---------------------------------------------------------------------------
#
# `osprey_connectors` lives in this repository under `packages/`, but it also
# sits in the environment as an installed wheel. Which of the two mypy resolves
# decides whether values crossing that boundary carry their real types or
# collapse to `Any` — and with `warn_return_any` on, the collapsed ones surface
# as `no-any-return` at every return site that touches them. Declaring the
# source roots is what makes a run naming a single file report the same thing a
# whole-tree run reports.


#: The roots `mypy_path` must carry, in the order it searches them: the
#: framework source and the sibling package's source, not its installed wheel.
MYPY_SOURCE_ROOTS = ("src", "packages/osprey-connectors/src")


def test_the_type_check_declares_its_source_roots(pyproject: dict[str, Any]) -> None:
    """`explicit_package_bases` is half the pair: without it mypy derives a
    module's name from its own directory rather than from these roots, and the
    roots buy nothing."""
    mypy_config = pyproject["tool"]["mypy"]
    assert mypy_config.get("explicit_package_bases") is True, (
        "[tool.mypy] must set explicit_package_bases = true so module names are "
        "derived from the declared roots"
    )
    declared = mypy_config.get("mypy_path", "").split(":")
    for root in MYPY_SOURCE_ROOTS:
        assert root in declared, (
            f"mypy_path must name {root!r} — without it a run naming a single file "
            "resolves less than a whole-tree run and reports errors it does not"
        )


def test_the_type_check_declares_its_source_roots__mutation_drops_the_bases() -> None:
    mutated = _load_pyproject()
    del mutated["tool"]["mypy"]["explicit_package_bases"]
    with pytest.raises(AssertionError, match="explicit_package_bases"):
        test_the_type_check_declares_its_source_roots(mutated)


@pytest.mark.parametrize("root", MYPY_SOURCE_ROOTS)
def test_the_type_check_declares_its_source_roots__mutation_drops_a_root(root: str) -> None:
    mutated = _load_pyproject()
    mutated["tool"]["mypy"]["mypy_path"] = ":".join(
        entry for entry in MYPY_SOURCE_ROOTS if entry != root
    )
    with pytest.raises(AssertionError, match=re.escape(root)):
        test_the_type_check_declares_its_source_roots(mutated)


# ---------------------------------------------------------------------------
# mypy target drift guard
# ---------------------------------------------------------------------------

MYPY_JOB = "lint"
#: The lint step whose one check.py call runs mypy among the base-free checks.
MYPY_STEP = "Run ruff, import boundaries, tracked-ignored, mypy and actionlint"


def _load_mypy_gate() -> Any:
    """The gate script, loaded by path — ``scripts/`` is not a package."""
    spec = importlib.util.spec_from_file_location(
        "_mypy_gate_probe", CI_YML.parents[2] / "scripts" / "mypy_gate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(spec.name, None)


def test_the_type_check_step_runs_the_gate(workflow: dict[str, Any]) -> None:
    """The build runs the type check through the gate.

    The gate reads the declared trees and refuses a run without the declared stubs,
    which a bare ``mypy`` invocation does neither of.
    """
    run = _find_named_step(workflow, MYPY_JOB, MYPY_STEP)["run"]
    assert "scripts/mypy_gate.py" in run, (
        "the type-check step must run scripts/mypy_gate.py, not a bare mypy"
    )


def test_the_type_check_step_runs_the_gate__mutation_restores_a_bare_run() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, MYPY_JOB, MYPY_STEP)
    step["run"] = "uv run mypy src/ packages/osprey-connectors/src/ --no-error-summary"
    with pytest.raises(AssertionError):
        test_the_type_check_step_runs_the_gate(mutated)


def test_the_type_check_step_is_not_advisory(workflow: dict[str, Any]) -> None:
    """A check whose result cannot fail the job reports to no one.

    Both ways of discarding it are refused: ``continue-on-error`` on the step, and a
    shell suffix that swallows the command's own status.
    """
    step = _find_named_step(workflow, MYPY_JOB, MYPY_STEP)
    assert "continue-on-error" not in step, "the type-check step must be able to fail the lint job"
    run = step["run"]
    assert "|| true" not in run and "|| :" not in run, (
        "the type-check step must not swallow its own exit status"
    )


def test_the_type_check_step_is_not_advisory__mutation_restores_continue_on_error() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, MYPY_JOB, MYPY_STEP)["continue-on-error"] = True
    with pytest.raises(AssertionError):
        test_the_type_check_step_is_not_advisory(mutated)


def test_the_type_check_step_is_not_advisory__mutation_restores_the_suffix() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, MYPY_JOB, MYPY_STEP)
    step["run"] = step["run"].rstrip() + " || true"
    with pytest.raises(AssertionError):
        test_the_type_check_step_is_not_advisory(mutated)


def test_the_gate_reads_its_targets_from_the_declared_files(pyproject: dict[str, Any]) -> None:
    """CI and a bare local ``mypy`` check the same trees, by construction.

    The build names no trees at all any more, so there is nothing for CI and a local
    run to disagree about. What has to hold instead is that the gate keeps deriving
    them from ``[tool.mypy] files`` rather than growing a list of its own.
    """
    gate = _load_mypy_gate()
    declared = list(pyproject["tool"]["mypy"]["files"])
    assert gate.declared_targets(CI_YML.parents[2] / "pyproject.toml") == declared


def test_the_gate_reads_its_targets_from_the_declared_files__mutation_drops_a_tree(
    tmp_path: Path,
) -> None:
    pyproject = _load_pyproject()
    trimmed = [
        entry
        for entry in pyproject["tool"]["mypy"]["files"]
        if entry != "packages/osprey-connectors/src"
    ]
    mutated = tmp_path / "pyproject.toml"
    mutated.write_text(f"[tool.mypy]\nfiles = {json.dumps(trimmed)}\n")
    gate = _load_mypy_gate()
    assert gate.declared_targets(mutated) != pyproject["tool"]["mypy"]["files"]


# ---------------------------------------------------------------------------
# the local package check judges this tree's artifacts, by twine's own verdict
# ---------------------------------------------------------------------------
#
# ci.yml's `package` job gets both properties from the runner for nothing: a
# fresh checkout hands it an empty dist/, and a `run:` step fails its job on a
# non-zero exit. A local run of the check is handed neither. dist/ is
# gitignored, so it outlives a branch switch and holds the artifacts of other
# commits; and a shell pipeline reports the status of its LAST command, so a
# verdict read through a grep is the grep's verdict rather than the checker's.

PACKAGE_BUILD_STEP = ("uv", "build")
TWINE_CHECK_STEP = ("uvx", "twine", "check", "dist/*")
DIST_CLEAN = "clean dist"


def _package_events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What ``_check_package`` does, in order: the dist/ clean and each command."""
    events: list[str] = []

    class _Shutil:
        @staticmethod
        def rmtree(path: object, ignore_errors: bool = False) -> None:
            if Path(str(path)) == check_set.ROOT / "dist":
                events.append(DIST_CLEAN)

    def _run(argv: list[str], *_: object) -> int:
        events.append(" ".join(argv))
        return 0

    monkeypatch.setattr(framework_checks, "shutil", _Shutil)
    monkeypatch.setattr(check_set.kit, "run", _run)
    assert framework_checks._check_package(check_set.Context()) == 0
    return events


def _dist_clean_missing(events: list[str]) -> list[str]:
    """What the package check's clean is missing (empty = it precedes the build)."""
    build = " ".join(PACKAGE_BUILD_STEP)
    first = next((i for i, event in enumerate(events) if event == build), None)
    if first is None:
        return ["a package build"]
    if DIST_CLEAN not in events[:first]:
        return ["a dist/ clean before the build"]
    return []


def test_the_package_check_builds_into_an_empty_dist(monkeypatch: pytest.MonkeyPatch) -> None:
    """The check judges what this tree built, not what the directory happens to
    hold. `uv build` writes into dist/ without clearing it and dist/ is
    gitignored, so without the clean the twine check can be answered by a
    wheel from another commit — and answered green."""
    assert _dist_clean_missing(_package_events(monkeypatch)) == []


def test_the_package_check_builds_into_an_empty_dist__mutation_drops_the_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _package_events(monkeypatch)
    mutated = [event for event in events if event != DIST_CLEAN]
    assert mutated != events, "no dist/ clean in the package check; this mutation is stale"
    assert _dist_clean_missing(mutated) == ["a dist/ clean before the build"]


def test_the_package_check_builds_into_an_empty_dist__mutation_moves_it_after_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Order is the whole rule: a clean that runs after the build deletes the
    artifacts the next step was going to check."""
    events = _package_events(monkeypatch)
    events.insert(2, events.pop(events.index(DIST_CLEAN)))
    assert _dist_clean_missing(events) == ["a dist/ clean before the build"]


def _twine_verdict_missing(steps: tuple[tuple[str, ...], ...]) -> list[str]:
    """What the twine check is missing (empty = its own status decides)."""
    if TWINE_CHECK_STEP not in steps:
        return ["a twine check"]
    # Every twine step is twine itself, argv for argv over dist/ artifacts:
    # the framework's dist/* and any one package's own sdist and wheel.
    return [
        f"twine's own status on {step!r}"
        for step in steps
        if any("twine" in part for part in step)
        and not (
            step[:3] == TWINE_CHECK_STEP[:3]
            and len(step) > 3
            and all(part.startswith("dist/") for part in step[3:])
        )
    ]


def test_the_package_check_reports_twines_own_verdict() -> None:
    """The checker decides, and says why. A pipeline reports its last command's
    status, so anything downstream of twine answers for it — and twine reports
    per artifact, so a downstream match on a passing line is satisfied by one
    good artifact beside a broken one."""
    assert _twine_verdict_missing(framework_checks.PACKAGE_STEPS) == []


def test_the_package_check_reports_twines_own_verdict__mutation_restores_the_grep() -> None:
    steps = framework_checks.PACKAGE_STEPS
    piped = ("sh", "-c", 'uvx twine check dist/* 2>&1 | grep -q "PASSED"')
    mutated = tuple(piped if step == TWINE_CHECK_STEP else step for step in steps)
    assert mutated != steps, "the twine step moved; this mutation is stale"
    assert _twine_verdict_missing(mutated) != []


# ---------------------------------------------------------------------------
# a broken documentation link fails the run, by the checker's own status
# ---------------------------------------------------------------------------
#
# A check can fail open in three independent ways: the status a pipeline
# reports is its LAST command's, so a verdict read through a grep or an
# `|| true` is not the checker's; a step marked `continue-on-error` reports a
# failure and passes the job; and a check that is in no tier a contributor runs
# cannot reach the verdict at all.

LINKCHECK_CHECK = "linkcheck"
LINKCHECK_COMMAND = f"{CHECK_UV_RUN} make linkcheck"
LINKCHECK_STEP = "Check for broken links"
DOCS_BUILD_STEP = "Build documentation"
DOCS_UPLOAD_STEP = "Upload documentation artifact"
_SHELLS = frozenset({"sh", "bash", "zsh"})


def _linkcheck_verdict_missing(commands: list[list[str]]) -> list[str]:
    """What the full tier's link check is missing (empty = sphinx's own status decides).

    *commands* are the argument vectors the tier resolves to. The check
    command runs each one without a shell and fails the run on any non-zero
    exit, so the checker's status decides exactly when it is its own command.
    """
    checks = [argv for argv in commands if LINKCHECK_COMMAND in shlex.join(argv)]
    if not checks:
        return ["a link check"]
    return [
        f"the checker's own status on {shlex.join(argv)!r}"
        for argv in checks
        if argv[0] in _SHELLS or shlex.join(argv) != LINKCHECK_COMMAND
    ]


@functools.cache
def _full_tier_commands_once() -> tuple[tuple[str, ...], ...]:
    """The full tier's commands, cached for the run: a mutation test that patches
    what it reads calls ``_full_tier_commands_once.__wrapped__()``."""
    return tuple(tuple(argv) for argv in check_set.resolve(["full"]))


def _full_tier_commands() -> list[list[str]]:
    """The full tier's commands, a fresh copy per call of one resolve per process."""
    return [list(argv) for argv in _full_tier_commands_once()]


def test_the_full_tier_blocks_on_a_broken_documentation_link() -> None:
    """A link the docs publish and no reader can follow fails the run a push
    needs, by the checker's own status and in the checker's own words."""
    assert _linkcheck_verdict_missing(_full_tier_commands()) == []
    linkcheck = {check.id: check for check in check_set.CHECKS}[LINKCHECK_CHECK]
    assert linkcheck.workdir == "docs"


def test_the_full_tier_blocks_on_a_broken_documentation_link__mutation_restores_the_grep() -> None:
    piped = f'{LINKCHECK_COMMAND} 2>&1 | grep -q "build succeeded"'
    mutated = [
        ["sh", "-c", piped] if shlex.join(argv) == LINKCHECK_COMMAND else argv
        for argv in _full_tier_commands()
    ]
    assert _linkcheck_verdict_missing(mutated) == [
        f"the checker's own status on {shlex.join(['sh', '-c', piped])!r}"
    ]


def test_the_full_tier_blocks_on_a_broken_documentation_link__mutation_drops_the_check() -> None:
    """A link check no tier runs is advisory, whatever its verdict says."""
    commands = _full_tier_commands()
    mutated = [argv for argv in commands if shlex.join(argv) != LINKCHECK_COMMAND]
    assert mutated != commands, "no link check in the full tier; mutation is stale"
    assert _linkcheck_verdict_missing(mutated) == ["a link check"]


def _linkcheck_step_problems(wf: dict[str, Any]) -> list[str]:
    """What lets the docs job's link check pass over a broken link (empty = nothing)."""
    step = _find_named_step(wf, DOCS_JOB, LINKCHECK_STEP)
    problems = []
    if "continue-on-error" in step:
        problems.append("the link-check step carries continue-on-error")
    if str(step.get("run", "")).strip() != f"python3 {CHECK_SCRIPT} run {LINKCHECK_CHECK}":
        problems.append(f"the link-check step is not exactly a call of {CHECK_SCRIPT}")
    return problems


def test_the_link_check_can_fail_the_docs_job(raw_workflow: dict[str, Any]) -> None:
    """The docs job runs the link check as the check command declares it, and
    its failure fails the job."""
    assert _linkcheck_step_problems(raw_workflow) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"continue-on-error": True}, "the link-check step carries continue-on-error"),
        (
            {"run": f"python3 {CHECK_SCRIPT} run {LINKCHECK_CHECK} || true"},
            f"the link-check step is not exactly a call of {CHECK_SCRIPT}",
        ),
    ],
)
def test_the_link_check_can_fail_the_docs_job__mutation(
    change: dict[str, Any], problem: str
) -> None:
    mutated = _load_raw_workflow()
    _find_named_step(mutated, DOCS_JOB, LINKCHECK_STEP).update(change)
    assert _linkcheck_step_problems(mutated) == [problem]


def test_docs_preview_uploads_before_the_link_check(workflow: dict[str, Any]) -> None:
    """A broken link must not cost the reader the preview that shows it: the
    built pages are uploaded after the build and before the link check, so a
    red link check still fails the job and the preview is still published."""
    names = _step_names(workflow, DOCS_JOB)
    for step in (DOCS_BUILD_STEP, DOCS_UPLOAD_STEP, LINKCHECK_STEP):
        assert step in names, f"no {step!r} step in the {DOCS_JOB} job; got {names}"
    assert (
        names.index(DOCS_BUILD_STEP) < names.index(DOCS_UPLOAD_STEP) < names.index(LINKCHECK_STEP)
    ), "the documentation preview must upload after the build and BEFORE the link check"


def test_docs_preview_uploads_before_the_link_check__mutation_moves_it_last() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[DOCS_JOB]["steps"]
    upload = next(s for s in steps if s.get("name") == DOCS_UPLOAD_STEP)
    steps.remove(upload)
    steps.append(upload)
    with pytest.raises(AssertionError, match="BEFORE the link check"):
        test_docs_preview_uploads_before_the_link_check(mutated)


# ---------------------------------------------------------------------------
# the secret scan runs the gitleaks the pre-commit hook pins
# ---------------------------------------------------------------------------

PRE_COMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"
GITLEAKS_HOOK_REPO = "https://github.com/gitleaks/gitleaks"
#: The lint job's two steps for the secret scan: the binary, then the call.
GITLEAKS_INSTALL_STEP = "Install gitleaks"
GITLEAKS_SCAN_STEP = "Run gitleaks (secret scan)"


def _hook_gitleaks_rev(config: dict[str, Any]) -> str:
    """The ``rev`` of the gitleaks hook repository in a parsed pre-commit config."""
    revs = [repo["rev"] for repo in config["repos"] if repo.get("repo") == GITLEAKS_HOOK_REPO]
    assert len(revs) == 1, f"expected one {GITLEAKS_HOOK_REPO} entry; got {revs}"
    return str(revs[0])


def _hook_and_ci_gitleaks_disagree(config: dict[str, Any], wf: dict[str, Any]) -> list[str]:
    step = _find_named_step(wf, LINT_JOB, GITLEAKS_INSTALL_STEP)
    hook, installed = _hook_gitleaks_rev(config), f"v{step['env']['GITLEAKS_VERSION']}"
    return [] if hook == installed else [f"the hook runs gitleaks {hook}; CI installs {installed}"]


def test_ci_installs_the_gitleaks_the_hook_pins(workflow: dict[str, Any]) -> None:
    """The secret scan CI runs and the pre-commit hook's scan use one gitleaks.
    Two versions carry different rules, so a commit the hook passed can fail
    the scan. The hook's ``rev`` is the repository's statement of the version:
    CI installs that release, and raising gitleaks moves both together."""
    config = yaml.safe_load(PRE_COMMIT_CONFIG.read_text(encoding="utf-8"))
    assert _hook_and_ci_gitleaks_disagree(config, workflow) == []


def test_ci_installs_the_gitleaks_the_hook_pins__mutation_the_hook_moves_ahead() -> None:
    wf = _load_workflow()
    installed = _find_named_step(wf, LINT_JOB, GITLEAKS_INSTALL_STEP)["env"]["GITLEAKS_VERSION"]
    config = {"repos": [{"repo": GITLEAKS_HOOK_REPO, "rev": "v99.0.0"}, {"repo": "x", "rev": "v1"}]}
    assert _hook_and_ci_gitleaks_disagree(config, wf) == [
        f"the hook runs gitleaks v99.0.0; CI installs v{installed}"
    ]
    config["repos"][0]["rev"] = f"v{installed}"
    assert _hook_and_ci_gitleaks_disagree(config, wf) == []


# ---------------------------------------------------------------------------
# one JS toolchain: the project's prettier and one stated Node major
# ---------------------------------------------------------------------------

NVMRC = REPO_ROOT / ".nvmrc"
SETUP_NODE_ACTION = "actions/setup-node@"


def _ci_step_lists() -> dict[str, dict[str, Any]]:
    """Every workflow and composite action under ``.github``, parsed, by repo-relative path."""
    github = REPO_ROOT / ".github"
    paths = sorted(github.glob("workflows/*.yml")) + sorted(github.glob("actions/*/action.yml"))
    return {
        str(path.relative_to(REPO_ROOT)): yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in paths
    }


def _steps_of(doc: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for job in (doc.get("jobs") or {}).values():
        yield from job.get("steps") or []
    yield from (doc.get("runs") or {}).get("steps") or []


def _setup_node_steps(docs: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (name, step)
        for name, doc in docs.items()
        for step in _steps_of(doc)
        if str(step.get("uses", "")).startswith(SETUP_NODE_ACTION)
    ]


def _setup_node_steps_off_the_nvmrc(docs: dict[str, dict[str, Any]]) -> list[str]:
    problems = []
    for name, step in _setup_node_steps(docs):
        with_ = step.get("with") or {}
        label = f"{name}: {step.get('name', step['uses'])}"
        if "node-version" in with_:
            problems.append(f"{label} states node-version")
        if with_.get("node-version-file") != ".nvmrc":
            problems.append(f"{label} does not read .nvmrc")
    return problems


def test_every_setup_node_step_reads_the_nvmrc() -> None:
    """The Node major is stated once, in ``.nvmrc``, and every ``setup-node``
    step in the workflows and composite actions reads it through
    ``node-version-file``. A literal ``node-version`` is a second statement
    that moves on its own, so CI and a contributor's nvm/fnm/volta would run
    different Nodes. The file holds a bare major, which setup-node resolves
    to the latest release of that line."""
    docs = _ci_step_lists()
    assert _setup_node_steps(docs), "no setup-node step found under .github"
    assert _setup_node_steps_off_the_nvmrc(docs) == []
    assert re.fullmatch(r"\d+", NVMRC.read_text(encoding="utf-8").strip())


def test_every_setup_node_step_reads_the_nvmrc__mutation_a_step_states_its_own_node() -> None:
    step = {"name": "Set up Node", "uses": f"{SETUP_NODE_ACTION}v7", "with": {"node-version": "22"}}
    docs = {"wf.yml": {"jobs": {"j": {"steps": [{"run": "true"}, step]}}}}
    assert _setup_node_steps_off_the_nvmrc(docs) == [
        "wf.yml: Set up Node states node-version",
        "wf.yml: Set up Node does not read .nvmrc",
    ]
    step["with"] = {"node-version-file": ".nvmrc"}
    assert _setup_node_steps_off_the_nvmrc(docs) == []


def _prettier_hook_problems(config: dict[str, Any]) -> list[str]:
    hooks = [
        hook
        for repo in config["repos"]
        for hook in repo.get("hooks", [])
        if hook.get("id") == "prettier"
    ]
    if len(hooks) != 1:
        return [f"expected one prettier hook; got {len(hooks)}"]
    hook, problems = hooks[0], []
    if hook.get("language") != "system":
        problems.append(f"the prettier hook's language is {hook.get('language')}, not system")
    if "additional_dependencies" in hook:
        problems.append("the prettier hook installs its own prettier")
    if not str(hook.get("entry", "")).startswith("node_modules/.bin/prettier "):
        problems.append("the prettier hook does not run node_modules/.bin/prettier")
    if "prettier" not in (config.get("ci") or {}).get("skip", []):
        problems.append("pre-commit.ci does not skip the prettier hook")
    return problems


def test_the_prettier_hook_runs_the_projects_install() -> None:
    """The prettier hook runs the prettier ``package-lock.json`` locks, from
    ``node_modules``, the same install ``scripts/check.py``'s prettier check
    runs. A hook with its own install formats with a second version, so a
    commit the hook formatted can fail the check. pre-commit.ci does not build
    ``node_modules``, so it skips the hook and CI's frontend job runs the check."""
    config = yaml.safe_load(PRE_COMMIT_CONFIG.read_text(encoding="utf-8"))
    assert _prettier_hook_problems(config) == []


def test_the_prettier_hook_runs_the_projects_install__mutation_its_own_install() -> None:
    config = yaml.safe_load(PRE_COMMIT_CONFIG.read_text(encoding="utf-8"))
    [hook] = [h for r in config["repos"] for h in r.get("hooks", []) if h.get("id") == "prettier"]
    hook.update(language="node", additional_dependencies=["prettier@3.9.9"])
    assert _prettier_hook_problems(config) == [
        "the prettier hook's language is node, not system",
        "the prettier hook installs its own prettier",
    ]


# ---------------------------------------------------------------------------
# CLI tool inventory check runs on every push
# ---------------------------------------------------------------------------


def test_cli_tool_inventory_check_runs_on_every_push(workflow: dict[str, Any]) -> None:
    """The recorded inventories are re-proved against the real builds on every
    run; a job-level ``if:`` would let a stale inventory pass unseen."""
    step = _find_named_step(workflow, INVENTORY_JOB, INVENTORY_STEP)
    assert "scripts/cli_tool_inventory.py --check" in step.get("run", ""), (
        f"'{INVENTORY_STEP}' must run the inventory check"
    )
    assert "if" not in _jobs(workflow)[INVENTORY_JOB], f"'{INVENTORY_JOB}' must carry no `if:`"


def test_cli_tool_inventory_check_runs_on_every_push__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[INVENTORY_JOB]["steps"]
    steps[:] = [s for s in steps if s.get("name") != INVENTORY_STEP]
    with pytest.raises(AssertionError):
        test_cli_tool_inventory_check_runs_on_every_push(mutated)


def test_cli_tool_inventory_check_runs_on_every_push__mutation_writes_instead() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, INVENTORY_JOB, INVENTORY_STEP)
    step["run"] = step["run"].replace("--check", "--write")
    with pytest.raises(AssertionError):
        test_cli_tool_inventory_check_runs_on_every_push(mutated)


# ---------------------------------------------------------------------------
# Transcript resume probe runs on every push, beside the inventory check
# ---------------------------------------------------------------------------


def test_transcript_resume_probe_runs_on_every_push(workflow: dict[str, Any]) -> None:
    """Seeded transcripts are proved against the pinned build on every run, in the
    job that re-proves its tool inventory; a job-level ``if:`` would let a build
    that no longer resumes them pass unseen."""
    step = _find_named_step(workflow, INVENTORY_JOB, RESUME_PROBE_STEP)
    run = step.get("run", "")
    assert run.strip() == "uv run python scripts/transcript_resume_probe.py", (
        f"'{RESUME_PROBE_STEP}' must run the probe against the pinned build"
    )
    assert "if" not in step, f"'{RESUME_PROBE_STEP}' must carry no `if:`"
    assert "if" not in _jobs(workflow)[INVENTORY_JOB], f"'{INVENTORY_JOB}' must carry no `if:`"


def test_transcript_resume_probe_runs_on_every_push__mutation_drops_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[INVENTORY_JOB]["steps"]
    steps[:] = [s for s in steps if s.get("name") != RESUME_PROBE_STEP]
    with pytest.raises(AssertionError):
        test_transcript_resume_probe_runs_on_every_push(mutated)


def test_transcript_resume_probe_runs_on_every_push__mutation_probes_another_cli() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, INVENTORY_JOB, RESUME_PROBE_STEP)
    step["run"] += " --cli /usr/local/bin/claude"
    with pytest.raises(AssertionError):
        test_transcript_resume_probe_runs_on_every_push(mutated)


def test_transcript_resume_probe_runs_on_every_push__mutation_gates_the_step() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, INVENTORY_JOB, RESUME_PROBE_STEP)
    step["if"] = "contains(github.event.pull_request.labels.*.name, 'full-ci')"
    with pytest.raises(AssertionError):
        test_transcript_resume_probe_runs_on_every_push(mutated)


# ---------------------------------------------------------------------------
# Web-terminal cleanup steps tear down the compose project that names the containers
# ---------------------------------------------------------------------------

#: Every belt-and-suspenders cleanup step that removes web-terminal containers,
#: with the compose project names its lane deploys. A web-terminal container is
#: ``<project>-web-<user>`` / ``<project>-nginx`` / ``<project>-auth``, a
#: service of that compose project, so the project's ``compose down`` removes it.
WEB_TERMINAL_CLEANUP_STEPS: dict[tuple[str, str], tuple[str, ...]] = {
    (
        DOCKER_LIFECYCLE_JOB,
        "Clean up any stranded lifecycle-e2e resources",
    ): ("osprey-e2e-mus-p3",),
    (
        PODMAN_LIFECYCLE_JOB,
        "Clean up any stranded lifecycle-e2e resources",
    ): ("osprey-e2e-mus-p3",),
    (
        "qmd-sidecar-e2e",
        "Clean up any stranded shared-bundle e2e resources",
    ): ("osprey-e2e-mus-p3",),
    (
        "full-chain-auth-e2e",
        "Clean up any stranded full-chain-auth resources",
    ): ("osprey-e2e-full-chain-auth",),
    # stack-e2e cells: the stack lanes' shared cleanup step.
    ("auth-perimeter-e2e", "Clean up any stranded stack resources"): ("osprey-e2e-auth-perimeter",),
    ("terminal-auth-multiuser-e2e", "Clean up any stranded stack resources"): (
        "osprey-e2e-token-multiuser",
        "osprey-e2e-open-multiuser",
    ),
    ("jupyter-panel-e2e", "Clean up any stranded stack resources"): ("osprey-e2e-jnb",),
    ("optimizer-environments-e2e", "Clean up any stranded stack resources"): (
        "osprey-e2e-optimizer-roster",
        "osprey-e2e-optimizer-single",
        "osprey-e2e-optimizer-published",
    ),
}

#: The lanes whose deploy builds the auth sidecar, which is ``<project>-auth``
#: running ``<project>-auth:local``.
AUTH_SIDECAR_CLEANUP_STEPS = (
    ("auth-perimeter-e2e", "Clean up any stranded stack resources"),
    ("full-chain-auth-e2e", "Clean up any stranded full-chain-auth resources"),
)

WEB_TERMINAL_COMPOSE_TEMPLATE = (
    REPO_ROOT / "src/osprey/templates/modules/web_terminals/docker-compose.web.yml.j2"
)
#: The web-terminal services' container names, each spelled off the compose project.
_WEB_TERMINAL_CONTAINER_NAMES = (
    "{{ project_name }}-web-{{ svc.user }}",
    "{{ project_name }}-nginx",
    "{{ project_name }}-auth",
)

#: A removal in a cleanup trace. A prefix sweep reads as its filter, ``^<prefix>``.
_CONTAINER_REMOVAL = re.compile(r'\b(?:docker|podman) rm -f "?([^"\s]+)"?')
_VOLUME_REMOVAL = re.compile(r"\b(?:docker|podman) volume rm (?:-f )?\"?([^\"\s]+)\"?")
_IMAGE_REMOVAL = re.compile(r"\b(?:docker|podman) rmi -f (\S+)")
_COMPOSE_DOWN_PROJECT = re.compile(r"\b(?:docker|podman) compose -p (\S+) down\b")


def _cleanup_step_run(wf: dict[str, Any], job: str, step_name: str) -> str:
    """The step's ``run`` as *job* runs it: a matrix cell's with its values substituted."""
    for step in _lane_job(wf, job)["steps"]:
        if step.get("name") == step_name:
            return str(step.get("run", ""))
    raise AssertionError(f"job '{job}' has no step named '{step_name}'")


def _removes(removed: list[str], name: str) -> bool:
    """Whether *removed* (from a trace) names *name* exactly or sweeps a prefix of it."""
    return any(r == name or (r.startswith("^") and name.startswith(r[1:])) for r in removed)


def _compose_downs(trace: str) -> set[str]:
    return set(_COMPOSE_DOWN_PROJECT.findall(trace))


def _web_terminal_containers_off_the_project(template: str) -> list[str]:
    return [
        name
        for name in _WEB_TERMINAL_CONTAINER_NAMES
        if f"container_name: {name}\n" not in template
    ]


def test_web_terminal_containers_are_services_named_by_the_project() -> None:
    """What lets a cleanup's ``compose -p <project> down`` stand for removing
    them by name."""
    template = WEB_TERMINAL_COMPOSE_TEMPLATE.read_text(encoding="utf-8")
    assert _web_terminal_containers_off_the_project(template) == []


def test_web_terminal_containers_are_services_named_by_the_project__mutation_bare_name() -> None:
    template = WEB_TERMINAL_COMPOSE_TEMPLATE.read_text(encoding="utf-8")
    mutated = template.replace("container_name: {{ project_name }}-nginx", "container_name: nginx")
    assert mutated != template, "no project-named nginx service — mutation is stale"
    assert _web_terminal_containers_off_the_project(mutated) == ["{{ project_name }}-nginx"]


def test_web_terminal_cleanup_removes_project_named_containers(
    workflow: dict[str, Any],
) -> None:
    """Each cleanup step tears down every compose project its lane deploys,
    which removes the project's per-user, nginx and auth containers."""
    for (job, step_name), projects in WEB_TERMINAL_CLEANUP_STEPS.items():
        downs = _compose_downs(_cleanup_trace(_cleanup_step_run(workflow, job, step_name)))
        for project in projects:
            assert project in downs, (
                f"'{job}' / '{step_name}' does not tear down compose project {project}"
            )


def test_web_terminal_cleanup_removes_only_project_named_containers(
    workflow: dict[str, Any],
) -> None:
    """No removal in these steps, exact or by prefix, is spelled off anything
    but one of the step's own compose project names."""
    for (job, step_name), projects in WEB_TERMINAL_CLEANUP_STEPS.items():
        trace = _cleanup_trace(_cleanup_step_run(workflow, job, step_name))
        removed = [name.removeprefix("^") for name in _CONTAINER_REMOVAL.findall(trace)]
        assert removed, f"'{job}' / '{step_name}' removes no container"
        strays = [
            name
            for name in removed
            if not any(name.startswith(f"{project}-") for project in projects)
        ]
        assert not strays, (
            f"'{job}' / '{step_name}' removes containers not named by its project: {strays}"
        )


def test_auth_sidecar_cleanup_removes_project_named_sidecar(workflow: dict[str, Any]) -> None:
    """The auth lanes tear down ``<project>-auth``'s project and remove its
    ``<project>-auth:local`` image."""
    for job, step_name in AUTH_SIDECAR_CLEANUP_STEPS:
        (project,) = WEB_TERMINAL_CLEANUP_STEPS[(job, step_name)]
        trace = _cleanup_trace(_cleanup_step_run(workflow, job, step_name))
        assert project in _compose_downs(trace), f"'{job}' does not tear down {project}"
        assert f"{project}-auth:local" in _IMAGE_REMOVAL.findall(trace), (
            f"'{job}' does not remove the {project}-auth:local image"
        )


def test_web_terminal_cleanup_removes_project_named_containers__mutation_prefix_spelling() -> None:
    mutated = copy.deepcopy(_load_workflow())
    cell = _cell_entry(mutated, "auth-perimeter-e2e")
    original = cell["cleanup"]
    cell["cleanup"] = re.sub(r"(?<!\S)osprey-e2e-auth-perimeter$", "authe2e", original)
    assert cell["cleanup"] != original, "no project in the cell's cleanup — mutation is stale"
    with pytest.raises(AssertionError):
        test_web_terminal_cleanup_removes_project_named_containers(mutated)


def test_web_terminal_cleanup_removes_only_project_named_containers__mutation_stray() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(
        mutated,
        "multi-user-deploy-lifecycle-e2e",
        "Clean up any stranded lifecycle-e2e resources",
    )
    step["run"] += "\ndocker rm -f e2e-nginx || true\n"
    with pytest.raises(AssertionError):
        test_web_terminal_cleanup_removes_only_project_named_containers(mutated)


def test_auth_sidecar_cleanup_removes_project_named_sidecar__mutation_prefix_image() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(
        mutated, "full-chain-auth-e2e", "Clean up any stranded full-chain-auth resources"
    )
    original = step["run"]
    step["run"] = original.replace("osprey-e2e-full-chain-auth-auth:local", "fullchain-auth:local")
    assert step["run"] != original, "no project-named sidecar image — mutation is stale"
    with pytest.raises(AssertionError):
        test_auth_sidecar_cleanup_removes_project_named_sidecar(mutated)


#: The lifecycle module's stub registry: a plain ``run`` of the test's, in no
#: compose project, so only a prefix sweep removes it.
_REGISTRY_CLEANUP_STEPS = [
    key
    for key, projects in WEB_TERMINAL_CLEANUP_STEPS.items()
    if projects == ("osprey-e2e-mus-p3",)
]
PODMAN_LIFECYCLE_JOB = "multi-user-deploy-lifecycle-e2e[podman]"


def test_lifecycle_cleanup_removes_the_stub_registry(workflow: dict[str, Any]) -> None:
    registry = _module_constant(REPO_ROOT / LIFECYCLE_TEST_FILE, "REGISTRY_CONTAINER")
    missing = [
        job
        for job, step_name in _REGISTRY_CLEANUP_STEPS
        if not _removes(
            _CONTAINER_REMOVAL.findall(_cleanup_trace(_cleanup_step_run(workflow, job, step_name))),
            registry,
        )
    ]
    assert missing == [], f"cleanup steps that leave {registry} behind: {missing}"


def test_lifecycle_cleanup_removes_the_stub_registry__mutation_drops_the_sweep() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job, step_name = next(key for key in _REGISTRY_CLEANUP_STEPS if key[0] == PODMAN_LIFECYCLE_JOB)
    step = _find_named_step(mutated, job, step_name)
    before = step["run"]
    step["run"] = before.replace("--sweep ", "")
    assert step["run"] != before, "no --sweep in the podman cleanup — mutation is stale"
    with pytest.raises(AssertionError, match=re.escape(PODMAN_LIFECYCLE_JOB)):
        test_lifecycle_cleanup_removes_the_stub_registry(mutated)


def test_podman_lane_cleanup_runs_podman(workflow: dict[str, Any]) -> None:
    """Docker holds nothing of the podman lane's; a cleanup run against it removes nothing."""
    (key,) = [k for k in _REGISTRY_CLEANUP_STEPS if k[0] == PODMAN_LIFECYCLE_JOB]
    trace = _cleanup_trace(_cleanup_step_run(workflow, *key))
    engines = {line.split()[0] for line in trace.splitlines()}
    assert engines == {"podman"}, f"'{PODMAN_LIFECYCLE_JOB}' cleans up with {sorted(engines)}"


def test_podman_lane_cleanup_runs_podman__mutation_drops_the_engine() -> None:
    mutated = copy.deepcopy(_load_workflow())
    (key,) = [k for k in _REGISTRY_CLEANUP_STEPS if k[0] == PODMAN_LIFECYCLE_JOB]
    step = _find_named_step(mutated, *key)
    before = step["run"]
    step["run"] = before.replace('ENGINE="$RUNTIME" ', "")
    assert step["run"] != before, "no matrix ENGINE in the cleanup — mutation is stale"
    with pytest.raises(AssertionError, match="docker"):
        test_podman_lane_cleanup_runs_podman(mutated)


#: The privilege-split lane's two modules start hand-named containers, volumes
#: and image tags under their ``TAG_PREFIX``; none belongs to a compose project.
PRIVSPLIT_CLEANUP_STEP = "Clean up any stranded resources from either module"
_PRIVSPLIT_MODULES = ("tests/e2e/test_privilege_split.py", "tests/e2e/test_audit_two_container.py")


def test_privilege_split_cleanup_sweeps_each_module_prefix(workflow: dict[str, Any]) -> None:
    trace = _cleanup_trace(
        _cleanup_step_run(workflow, "privilege-split-e2e", PRIVSPLIT_CLEANUP_STEP)
    )
    containers = _CONTAINER_REMOVAL.findall(trace)
    volumes = _VOLUME_REMOVAL.findall(trace)
    images = _IMAGE_REMOVAL.findall(trace)
    gaps = []
    for module in _PRIVSPLIT_MODULES:
        prefix = _module_constant(REPO_ROOT / module, "TAG_PREFIX")
        if not _removes(containers, f"{prefix}-x"):
            gaps.append(f"{prefix}-* containers")
        if not _removes(volumes, f"{prefix}-x"):
            gaps.append(f"{prefix}-* volumes")
        if not any(fnmatch.fnmatch(f"{prefix}-x", ref) for ref in images):
            gaps.append(f"{prefix}* images")
    assert gaps == [], f"'{PRIVSPLIT_CLEANUP_STEP}' leaves {gaps}"


def test_privilege_split_cleanup_sweeps_each_module_prefix__mutation_drops_the_sweep() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, "privilege-split-e2e", PRIVSPLIT_CLEANUP_STEP)
    before = step["run"]
    step["run"] = before.replace("--sweep", "")
    assert step["run"] != before, "no --sweep in the cleanup — mutation is stale"
    with pytest.raises(AssertionError, match="containers"):
        test_privilege_split_cleanup_sweeps_each_module_prefix(mutated)


# ---------------------------------------------------------------------------
# The compose projects each stack lane's cleanup step owes
# ---------------------------------------------------------------------------

#: The belt-and-suspenders cleanup step of a lane whose modules deploy a stack
#: under their own compose projects. A killed run otherwise leaves that stack
#: holding its ports and volumes on a self-hosted or reused runner.
STACK_CLEANUP_STEP = "Clean up any stranded stack resources"

#: The compose projects of the lanes whose modules deploy a stack, each from
#: its module's ``PROJECT_NAME``.
_STACK_LANE_PROJECTS: dict[str, tuple[str, ...]] = {
    "bluesky-queue-e2e": ("queue-e2e",),
    "bluesky-deploy-e2e": ("osprey-e2e-bluesky-deploy",),
    "bluesky-catalog-e2e": ("osprey-e2e-catalog",),
    "tiled-roundtrip-e2e": ("osprey-e2e-tiled",),
    "bluesky-web-deploy-e2e": ("panels-proj",),
    "scan-agentic-e2e": ("plan-agentic",),
    "orm-roundtrip-e2e": (
        "orm-roundtrip",
        "grid-scan-roundtrip",
        "bump-roundtrip",
        "preflight-probe",
    ),
    "bluesky-sandbox-escape-e2e": ("sandbox-escape",),
    "dispatch-deploy-e2e": ("osprey-e2e-dispatch",),
    "dispatch-overlay-e2e": ("osprey-e2e-overlay",),
    "single-user-narrowing-e2e": ("suproj",),
    "host-record-e2e": ("osprey-e2e-host-record",),
    "va-substrate-equivalence-e2e": ("osprey-e2e-va-substrate",),
    VA_BLUESKY_JOB: ("lane-e2e",),
    RECORD_E2E_JOB: ("osprey-e2e-agent-record",),
}

#: Where each lane's projects come from: the module constant they must equal.
_STACK_PROJECT_SOURCES: dict[str, str] = {
    "queue-e2e": "tests/e2e/test_bluesky_queue_e2e.py",
    "osprey-e2e-bluesky-deploy": "tests/e2e/test_bluesky_deploy.py",
    "osprey-e2e-catalog": "tests/e2e/test_bluesky_catalog_e2e.py",
    "osprey-e2e-tiled": "tests/e2e/test_tiled_roundtrip.py",
    "panels-proj": "tests/e2e/test_bluesky_web_deploy.py",
    "plan-agentic": "tests/e2e/test_plan_stack_agentic.py",
    "orm-roundtrip": "tests/e2e/test_orm_roundtrip.py",
    "grid-scan-roundtrip": "tests/e2e/test_grid_scan_roundtrip.py",
    "bump-roundtrip": "tests/e2e/test_bump_roundtrip.py",
    "preflight-probe": "tests/e2e/test_preflight_probe.py",
    "sandbox-escape": "tests/e2e/test_bluesky_sandbox_escape_e2e.py",
    "osprey-e2e-dispatch": "tests/e2e/test_dispatch_deploy.py",
    "osprey-e2e-overlay": "tests/e2e/test_dispatch_overlay_visibility.py",
    "suproj": "tests/e2e/test_single_user_narrowing_e2e.py",
    "osprey-e2e-va-substrate": "tests/e2e/test_va_substrate_equivalence.py",
    "lane-e2e": "tests/va/e2e/test_bluesky_lanes.py",
    "osprey-e2e-agent-record": RECORD_E2E_FILE,
    "osprey-e2e-host-record": "tests/e2e/test_host_record_e2e.py",
}

#: Every such cleanup step, with the compose projects its lane deploys: the
#: stack lanes above, plus the lanes whose cleanup step carries its own name.
STACK_CLEANUP_STEPS: dict[tuple[str, str], tuple[str, ...]] = {
    (
        DOCKER_LIFECYCLE_JOB,
        "Clean up any stranded lifecycle-e2e resources",
    ): ("osprey-e2e-mus-p3",),
    (
        PODMAN_LIFECYCLE_JOB,
        "Clean up any stranded lifecycle-e2e resources",
    ): ("osprey-e2e-mus-p3",),
    (
        "full-chain-auth-e2e",
        "Clean up any stranded full-chain-auth resources",
    ): ("osprey-e2e-full-chain-auth",),
    ("jupyter-panel-e2e", STACK_CLEANUP_STEP): ("osprey-e2e-jnb",),
    **{(job, STACK_CLEANUP_STEP): projects for job, projects in _STACK_LANE_PROJECTS.items()},
    # The shared lane's cleanup derives its projects from the modules the run selected
    # (scripts/ci/e2e_shared_lane.py stacks); these are the default sweep's.
    ("e2e-tests", STACK_CLEANUP_STEP): tuple(
        e2e_shared_lane.stacks(e2e_shared_lane.check.repository_files(), "")
    ),
}


def test_stack_lane_projects_match_their_modules() -> None:
    """A renamed ``PROJECT_NAME`` would leave the cleanup removing names no
    deploy uses any more."""
    stale = {
        project: source
        for project, source in _STACK_PROJECT_SOURCES.items()
        if _module_constant(REPO_ROOT / source, "PROJECT_NAME") != project
    }
    assert stale == {}, f"cleanup projects that differ from their module's PROJECT_NAME: {stale}"
    listed = {p for projects in _STACK_LANE_PROJECTS.values() for p in projects}
    assert listed == set(_STACK_PROJECT_SOURCES)


# ---------------------------------------------------------------------------
# Every lane that can bring up a stack removes the agent record by exact name
# ---------------------------------------------------------------------------

#: The step that tears down what ``deploy-e2e``'s ``osprey up`` started, and
#: the step that does the same for ``archiver-world-e2e``.
DEPLOY_STACK_CLEANUP_STEP = "Clean up any stranded hello-world resources"
ARCHIVER_CLEANUP_STEP = STACK_CLEANUP_STEP
TWO_SHAPE_CLEANUP_STEP = "Clean up any stranded two-shape resources"


def _deploy_e2e_project(wf: dict[str, Any]) -> str:
    """The project ``deploy-e2e`` creates, read off its own ``osprey init``."""
    for step in _jobs(wf)[DEPLOY_JOB]["steps"]:
        found = re.search(r"\bosprey init (\S+)", str(step.get("run", "")))
        if found:
            return found.group(1)
    raise AssertionError(f"'{DEPLOY_JOB}' runs no `osprey init <project>`")


def _record_cleanup_steps(wf: dict[str, Any]) -> dict[tuple[str, str], tuple[str, ...]]:
    """Every belt-and-suspenders cleanup step of a lane that can bring up a
    stack, with the compose projects that lane deploys.

    The agent record renders into every deployment, so every lane that runs
    ``osprey up`` (directly or through its module) owes it, whichever other
    services the lane also deploys.
    """
    return {
        **STACK_CLEANUP_STEPS,
        **WEB_TERMINAL_CLEANUP_STEPS,
        (WRITEBACK_JOB, WRITEBACK_CLEANUP_STEP): tuple(
            f"{WRITEBACK_PROJECT_PREFIX}{case}" for case in sorted(_writeback_project_cases())
        ),
        (TWO_SHAPE_JOB, TWO_SHAPE_CLEANUP_STEP): (_two_shape_module_constant("PROJECT_NAME"),),
        (ARCHIVER_JOB, ARCHIVER_CLEANUP_STEP): (
            _module_constant(REPO_ROOT / ARCHIVER_TEST_FILE, "PROJECT_NAME"),
        ),
        (DEPLOY_JOB, DEPLOY_STACK_CLEANUP_STEP): (_deploy_e2e_project(wf),),
        (DEPLOY_CACHE_WARMUP_JOB, "Clean up any stranded warm-up resources"): (
            "deploy-cache-warmup",
        ),
    }


#: Lanes that run a docker-backed module or carry a docker cleanup step but
#: never run ``osprey up``, so no agent record can exist there to strand.
RECORD_CLEANUP_EXEMPT: dict[str, str] = {
    "execution-environment-parity-e2e": "builds and runs the project image only",
    "graph-reseed-e2e": "runs the graph store container only",
    "nextcloud-talk-bridge-e2e": "runs fixture containers and the bridge process only",
    "target-switch-agentic-e2e": "runs the VA and an agent turn; no osprey up deployment",
    "privilege-split-e2e": "starts hand-named containers and sweeps their name prefix",
}

_OSPREY_UP = re.compile(r"\bosprey (?:deploy )?up\b")
_COMPOSE_DOWN = re.compile(r"\b(?:docker|podman)[ -]compose\b[^\n]*\bdown\b")


#: The script the stack lanes' cleanup steps run, one compose project per argument.
STACK_CLEANUP_SCRIPT = "scripts/ci/cleanup_stacks.sh"

#: A ``docker`` / ``podman`` that logs each call it gets. A listing answers with
#: its own name filter and ``images`` with its reference, so a prefix sweep
#: reads as ``rm -f ^<prefix>`` and an image removal as ``rmi -f <ref>``.
_FAKE_ENGINE = """#!/usr/bin/env bash
echo "${0##*/} $*" >> "$CLEANUP_TRACE_LOG"
case "$1 $2" in
  "ps -aq" | "volume ls")
    for arg in "$@"; do if [[ $arg == name=* ]]; then echo "${arg#name=}"; fi; done ;;
  "images --format") echo "${!#}" ;;
esac
exit 0
"""


@functools.cache
def _cleanup_trace(run: str, script: str | None = None) -> str:
    """The engine calls *run* makes, one per line, ``cleanup_stacks.sh`` calls
    included: *run* runs under bash against a fake ``docker`` and ``podman``.

    *script* stands in for the script's text (a mutation of it).
    """
    with tempfile.TemporaryDirectory() as tmp:
        bin_dir = Path(tmp)
        for engine in ("docker", "podman"):
            (bin_dir / engine).write_text(_FAKE_ENGINE)
            (bin_dir / engine).chmod(0o755)
        log = bin_dir / "trace.log"
        log.touch()
        if script is not None:
            (bin_dir / "cleanup.sh").write_text(script)
            run = run.replace(STACK_CLEANUP_SCRIPT, f"bash {bin_dir / 'cleanup.sh'}")
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "CLEANUP_TRACE_LOG": str(log),
        }
        env.pop("ENGINE", None)
        subprocess.run(["bash", "-c", run], cwd=REPO_ROOT, env=env, check=True, timeout=60)
        return log.read_text()


def _record_cleanup_gaps(run: str, project: str, script: str | None = None) -> list[str]:
    """What *run* fails to remove of *project*'s agent record, its ClickHouse
    store and the store's data volume.

    The volume counts as removed when the step names it exactly or sweeps a
    prefix of it (the project's own ``^<project>_``).
    """
    from osprey.deployment.compose_generator import resolve_project_name

    trace = _cleanup_trace(run, script)
    removed = _CONTAINER_REMOVAL.findall(trace)
    name = resolve_project_name({"project_name": project})
    gaps = [
        container
        for container in (f"{name}-agent-record", f"{name}-agent-record-clickhouse")
        if container not in removed
    ]
    volume = f"{name}_agent_record_clickhouse_data"
    if not _removes(_VOLUME_REMOVAL.findall(trace), volume):
        gaps.append(volume)
    return gaps


def _stack_capable_jobs(wf: dict[str, Any]) -> set[str]:
    """Every job that can bring up a stack: it runs a docker-backed e2e module,
    runs ``osprey up`` itself, or carries an ``if: always()`` docker or podman
    cleanup step."""
    jobs = {job for f in _dockerbuild_marked_e2e_files() for job in _jobs_running_e2e_file(wf, f)}
    for job, spec in _lane_jobs(wf).items():
        for step in spec.get("steps") or []:
            run = str(step.get("run", ""))
            if _OSPREY_UP.search(run):
                jobs.add(job)
            if step.get("if") == "always()" and (
                STACK_CLEANUP_SCRIPT in run
                or _CONTAINER_REMOVAL.search(run)
                or _COMPOSE_DOWN.search(run)
                or re.search(r"\b(?:docker|podman) ps -aq\b", run)
            ):
                jobs.add(job)
    return jobs


def test_every_stack_lane_owes_the_record_cleanup(workflow: dict[str, Any]) -> None:
    """A lane that can bring up a stack and has no record cleanup leaves the
    record container holding the next lane's port and volume after a failed
    run. Each such lane is either in the record-cleanup table or exempt with
    a reason; an exemption for a lane outside the rule is stale."""
    covered = {job for job, _ in _record_cleanup_steps(workflow)}
    unowned = sorted(_stack_capable_jobs(workflow) - covered - set(RECORD_CLEANUP_EXEMPT))
    assert unowned == [], f"stack lanes with no agent-record cleanup: {unowned}"
    stale = sorted(
        job
        for job in RECORD_CLEANUP_EXEMPT
        if job in covered or job not in _stack_capable_jobs(workflow)
    )
    assert stale == [], f"record-cleanup exemptions that no longer apply: {stale}"


def test_stack_lanes_remove_the_agent_record_by_name(workflow: dict[str, Any]) -> None:
    """Each cleanup step removes ``<project>-agent-record``,
    ``<project>-agent-record-clickhouse`` and the store's data volume for every
    project its lane deploys."""
    gaps = {
        job: missing
        for (job, step_name), projects in _record_cleanup_steps(workflow).items()
        if (
            missing := [
                gap
                for project in projects
                for gap in _record_cleanup_gaps(
                    _cleanup_step_run(workflow, job, step_name), project
                )
            ]
        )
    }
    assert gaps == {}, f"cleanup steps that do not remove the agent record: {gaps}"


def test_record_cleanup_steps_run_always_after_the_failure_capture(
    workflow: dict[str, Any],
) -> None:
    """The record cleanup runs on a failed or cancelled run, and only after the
    failure capture has read the containers' logs."""
    misplaced = []
    for job, step_name in _record_cleanup_steps(workflow):
        steps = _lane_job(workflow, job)["steps"]
        step = next(s for s in steps if s.get("name") == step_name)
        captures = [
            i for i, s in enumerate(steps) if "capture-ci-diagnostics" in str(s.get("uses", ""))
        ]
        if step.get("if") != "always()" or any(i > steps.index(step) for i in captures):
            misplaced.append(job)
    assert misplaced == [], (
        f"record cleanup not always() or before the failure capture: {misplaced}"
    )


def test_stack_lanes_remove_the_agent_record_by_name__mutation_drops_the_cleanup_step() -> None:
    """A stack lane whose cleanup step is gone is named by the rule."""
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[_host(mutated, ARCHIVER_JOB)]["steps"]
    before = len(steps)
    steps[:] = [s for s in steps if s.get("name") != ARCHIVER_CLEANUP_STEP]
    assert len(steps) == before - 1, "no archiver-world cleanup step — mutation is stale"
    with pytest.raises(AssertionError, match=f"has no step named '{ARCHIVER_CLEANUP_STEP}'"):
        test_stack_lanes_remove_the_agent_record_by_name(mutated)


def test_every_stack_lane_owes_the_record_cleanup__mutation_adds_an_unowned_lane() -> None:
    """A new lane that runs ``osprey up`` with no table entry is named."""
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)["stray-stack-e2e"] = {
        "steps": [{"name": "boot", "run": "uv run osprey up -d --dev"}]
    }
    with pytest.raises(AssertionError, match="stray-stack-e2e"):
        test_every_stack_lane_owes_the_record_cleanup(mutated)


def test_every_stack_lane_owes_the_record_cleanup__mutation_stale_exemption() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, "graph-reseed-e2e")
    with pytest.raises(AssertionError, match="graph-reseed-e2e"):
        test_every_stack_lane_owes_the_record_cleanup(mutated)


@pytest.mark.parametrize(
    ("job", "step_name", "dropped"),
    [
        (TWO_SHAPE_JOB, TWO_SHAPE_CLEANUP_STEP, "osprey-e2e-two-shape-agent-record-clickhouse"),
        (TWO_SHAPE_JOB, TWO_SHAPE_CLEANUP_STEP, "osprey-e2e-two-shape-agent-record"),
    ],
)
def test_stack_lanes_remove_the_agent_record_by_name__mutation_drops_a_removal(
    job: str, step_name: str, dropped: str
) -> None:
    """Dropping one record removal from one lane is a gap naming that lane."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, job, step_name)
    before = step["run"]
    step["run"] = "\n".join(
        line for line in before.splitlines() if not line.rstrip().endswith(f"{dropped} || true")
    )
    assert step["run"] != before, f"no {dropped} removal in '{job}' — mutation is stale"
    with pytest.raises(
        AssertionError, match=rf"'{re.escape(job)}': \[[^\]]*'{re.escape(dropped)}'"
    ):
        test_stack_lanes_remove_the_agent_record_by_name(mutated)


@pytest.mark.parametrize(
    ("job", "step_name", "project", "dropped"),
    [
        ("bluesky-queue-e2e", STACK_CLEANUP_STEP, "queue-e2e", "queue-e2e-agent-record"),
        (
            "auth-perimeter-e2e",
            STACK_CLEANUP_STEP,
            "osprey-e2e-auth-perimeter",
            "osprey-e2e-auth-perimeter-agent-record",
        ),
        (
            WRITEBACK_JOB,
            WRITEBACK_CLEANUP_STEP,
            "osprey-e2e-wb-render",
            "osprey-e2e-wb-render-agent-record",
        ),
        (
            DEPLOY_JOB,
            DEPLOY_STACK_CLEANUP_STEP,
            "hello-world-test",
            "hello-world-test-agent-record",
        ),
        (ARCHIVER_JOB, ARCHIVER_CLEANUP_STEP, "archiver-world", "archiver-world-agent-record"),
    ],
)
def test_stack_lanes_remove_the_agent_record_by_name__mutation_drops_a_project_from_the_call(
    job: str, step_name: str, project: str, dropped: str
) -> None:
    """A project left off a lane's cleanup-script call (or its matrix cell's
    ``cleanup``) is a gap naming that lane."""
    mutated = copy.deepcopy(_load_workflow())
    if job in _lane_cells(mutated):
        cell = _cell_entry(mutated, job)
        tokens = str(cell.get("cleanup", "")).split()
        assert project in tokens, f"'{job}'s cell cleans no {project} — stale"
        cell["cleanup"] = " ".join(t if t != project else "some-other-project" for t in tokens)
    else:
        step = _find_named_step(mutated, job, step_name)
        before = step["run"]
        step["run"] = re.sub(
            rf"(?<=[ \t]){re.escape(project)}(?=[ \t]*(?:\\)?$)", "", before, flags=re.MULTILINE
        )
        assert step["run"] != before, f"no {project} in '{job}'s cleanup call — mutation is stale"
    with pytest.raises(
        AssertionError, match=rf"'{re.escape(job)}': \[[^\]]*'{re.escape(dropped)}'"
    ):
        test_stack_lanes_remove_the_agent_record_by_name(mutated)


def test_the_shared_lane_cleanup_removes_what_its_filter_brought_up(
    workflow: dict[str, Any],
) -> None:
    """``E2E_FILTER`` can bring a dedicated lane's module into the shared lane, and
    its stack with it; the cleanup step then removes that module's project."""
    run = _cleanup_step_run(workflow, E2E_TESTS_JOB, STACK_CLEANUP_STEP)
    narrowed = (
        f"export E2E_FILTER='tests/e2e/test_single_user_narrowing_e2e.py -k narrowing'\n{run}"
    )
    assert _record_cleanup_gaps(narrowed, "suproj") == []
    elsewhere = f"export E2E_FILTER='{TEAMS_TEST_FILE}'\n{run}"
    assert _record_cleanup_gaps(elsewhere, "suproj") == [
        "suproj-agent-record",
        "suproj-agent-record-clickhouse",
        "suproj_agent_record_clickhouse_data",
    ]


def test_stack_lanes_remove_the_agent_record_by_name__mutation_script_drops_a_removal() -> None:
    """The removals live in the script, so a removal dropped there is a gap in every
    lane that calls it."""
    script = (REPO_ROOT / STACK_CLEANUP_SCRIPT).read_text()
    mutated = "\n".join(
        line for line in script.splitlines() if "agent-record-clickhouse" not in line
    )
    assert mutated != script, "no store removal in the script — mutation is stale"
    run = _cleanup_step_run(_load_workflow(), "bluesky-queue-e2e", STACK_CLEANUP_STEP)
    assert _record_cleanup_gaps(run, "queue-e2e") == []
    assert _record_cleanup_gaps(run, "queue-e2e", mutated) == ["queue-e2e-agent-record-clickhouse"]


def test_stack_lanes_remove_the_agent_record_by_name__mutation_script_drops_the_volume_sweep() -> (
    None
):
    """The record's volume goes by the script's project-prefix sweep."""
    script = (REPO_ROOT / STACK_CLEANUP_SCRIPT).read_text()
    mutated = script.replace('prefixes=("${project}_")', "prefixes=()")
    assert mutated != script, "no project volume sweep in the script — mutation is stale"
    run = _cleanup_step_run(_load_workflow(), ARCHIVER_JOB, ARCHIVER_CLEANUP_STEP)
    assert _record_cleanup_gaps(run, "archiver-world") == []
    assert _record_cleanup_gaps(run, "archiver-world", mutated) == [
        "archiver-world_agent_record_clickhouse_data"
    ]


def test_record_cleanup_steps_run_always_after_the_failure_capture__mutation_drops_always() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, DEPLOY_JOB, DEPLOY_STACK_CLEANUP_STEP)["if"]
    with pytest.raises(AssertionError, match=DEPLOY_JOB):
        test_record_cleanup_steps_run_always_after_the_failure_capture(mutated)


def test_cleanup_trace_reads_loops_options_and_prefix_sweeps() -> None:
    run = (
        "for user in a b; do\n"
        '  docker rm -f "p-web-${user}" || true\n'
        "done\n"
        f"ENGINE=podman {STACK_CLEANUP_SCRIPT} --sweep --image 'p-*' p\n"
    )
    trace = _cleanup_trace(run)
    assert _CONTAINER_REMOVAL.findall(trace) == [
        "p-web-a",
        "p-web-b",
        "p-agent-record",
        "p-agent-record-clickhouse",
        "^p-",
    ]
    assert _VOLUME_REMOVAL.findall(trace) == ["^p_", "^p-"]
    assert _IMAGE_REMOVAL.findall(trace) == ["p-*"]
    assert _compose_downs(trace) == {"p"}
    assert _removes(_CONTAINER_REMOVAL.findall(trace), "p-registry")
    assert not _removes(_CONTAINER_REMOVAL.findall(trace), "q-registry")


_YAML_KEY_LINE = re.compile(r"^\s*[A-Za-z_][\w-]*:(?:\s|$)")


def _last_script_line(run: str) -> str:
    """The last non-blank line of a run script, where a spliced key lands."""
    lines = [line for line in run.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def test_no_run_script_absorbs_a_step_key(workflow: dict[str, Any]) -> None:
    """A step key spliced below a `run: |` block becomes the script's last
    line: the YAML still parses, the key is lost, and bash exits 127 on it.
    Only the last line is read, so a heredoc's own ``try:`` or ``else:`` is
    never mistaken for one."""
    absorbed = [
        (job_name, step.get("name"), line)
        for job_name, job in workflow["jobs"].items()
        for step in job.get("steps", [])
        if _YAML_KEY_LINE.match(line := _last_script_line(str(step.get("run", ""))))
    ]
    assert absorbed == [], f"run scripts holding a bare `key:` line: {absorbed}"


def test_no_run_script_absorbs_a_step_key__mutation_splices_a_key() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, DEPLOY_JOB, DEPLOY_STACK_CLEANUP_STEP)
    step["run"] = step["run"].rstrip("\n") + "\nengine: docker\n"
    with pytest.raises(AssertionError, match="engine: docker"):
        test_no_run_script_absorbs_a_step_key(mutated)


def test_no_run_script_absorbs_a_step_key__a_heredoc_block_is_not_a_key() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, DEPLOY_JOB, DEPLOY_STACK_CLEANUP_STEP)
    step["run"] = "python - <<'PY'\ntry:\n    pass\nfinally:\n    pass\nPY\n" + step["run"]
    test_no_run_script_absorbs_a_step_key(mutated)


# ---------------------------------------------------------------------------
# the graph-reseed lane: its own stack-e2e cell, secret-free, out of the shared lane, gated
# ---------------------------------------------------------------------------

GRAPH_RESEED_JOB = "graph-reseed-e2e"
GRAPH_RESEED_TEST_FILE = "tests/e2e/test_graph_reseed_stamp.py"
GRAPH_RESEED_STEP = "Run the stack E2E module"


def test_graph_reseed_job_runs_its_file_in_a_named_step(workflow: dict[str, Any]) -> None:
    run = _cleanup_step_run(workflow, GRAPH_RESEED_JOB, GRAPH_RESEED_STEP)
    assert f"pytest {GRAPH_RESEED_TEST_FILE}" in run


def test_graph_reseed_job_runs_its_file_in_a_named_step__mutation_drops_job() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, GRAPH_RESEED_JOB)
    with pytest.raises((AssertionError, KeyError)):
        test_graph_reseed_job_runs_its_file_in_a_named_step(mutated)


# ---------------------------------------------------------------------------
# The pyAML control-system member: coverage, wheel and release
# ---------------------------------------------------------------------------
#
# `pyaml-cs-osprey` is the second workspace member, and every place the first
# member is wired by name is a place the second can silently be missing from:
# the coverage cell measures only the source trees it names, the package job
# walks only the wheels it builds, and the release gate offers only the sibling
# wheels it stages. Each is pinned here with a mutation that removes exactly
# that wiring.

PYAML_COVERAGE_FLAG = "--cov=packages/pyaml-cs-osprey/src/pyaml_cs_osprey"
PACKAGE_JOB = "package"
PYAML_WHEEL_GLOBS = (
    "dist/osprey_framework-*.whl",
    "dist/osprey_connectors-*.whl",
    "dist/osprey_facility-*.whl",
    "dist/pyaml_cs_osprey-*.whl",
)
RELEASE_VERIFY_JOB = "verify-pypi-resolvable"
RELEASE_SIBLING_DIR = "/tmp/sibling"


def _coverage_cell_flags(wf: dict[str, Any]) -> list[str]:
    """The ``--cov=`` flags the coverage cell's ``COV_ARGS`` carries."""
    run_text = _find_named_step(wf, UNIT_TEST_JOB, "Run unit tests")["run"]
    found = re.findall(r'COV_ARGS="([^"]+)"', run_text)
    assert len(found) == 1, f"expected one non-empty COV_ARGS assignment; got {found}"
    return [flag for flag in found[0].split() if flag.startswith("--cov=")]


def test_the_coverage_cell_measures_the_pyaml_member(workflow: dict[str, Any]) -> None:
    """Coverage measures only the trees named on the command line, so a member
    left off it reports nothing -- not zero, nothing -- and the upload stays green."""
    flags = _coverage_cell_flags(workflow)
    assert PYAML_COVERAGE_FLAG in flags, (
        f"the coverage cell does not measure the pyAML member; COV_ARGS names {flags}"
    )
    assert "--cov=packages/osprey-connectors/src/osprey_connectors" in flags
    assert "--cov=packages/osprey-facility/src/osprey_facility" in flags
    assert "--cov=packages/osprey-panels/src/osprey_panels" in flags


def test_the_coverage_cell_measures_the_pyaml_member__mutation_drops_the_flag() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    assert PYAML_COVERAGE_FLAG in step["run"], "the flag moved; this mutation is stale"
    step["run"] = step["run"].replace(f" {PYAML_COVERAGE_FLAG}", "")
    with pytest.raises(AssertionError, match="does not measure the pyAML member"):
        test_the_coverage_cell_measures_the_pyaml_member(mutated)


PackageSteps = tuple[tuple[str, ...], ...]
PYAML_BUILD_STEP = ("uv", "build", "--package", "pyaml-cs-osprey")
LEAN_PYTHON = "{scratch}/lean/bin/python"
PYAML_PYTHON = "{scratch}/pyaml/bin/python"
PACKAGE_UPLOAD_STEP = "Upload package artifacts"
#: What the uploaded ``package`` artifact holds: the framework's own artifacts.
FRAMEWORK_ARTIFACTS = "dist/osprey_framework-*"


def _step_index(
    steps: PackageSteps, predicate: Callable[[tuple[str, ...]], bool], what: str
) -> int:
    for i, step in enumerate(steps):
        if predicate(step):
            return i
    raise AssertionError(f"the package check has no step that {what}")


def _installs_into(python: str) -> Callable[[tuple[str, ...]], bool]:
    return lambda step: step[:3] == ("uv", "pip", "install") and python in step


def test_the_package_job_import_walks_the_pyaml_wheel(
    workflow: dict[str, Any], steps: PackageSteps | None = None
) -> None:
    """The pyAML wheel is built and every module in it imported, in a venv that
    holds the framework and connectors wheels too -- it imports the framework
    by design -- while the lean check keeps the connectors wheel alone. The
    package check runs it after twine has judged the framework-only dist/, and
    the job uploads the framework's artifacts alone."""
    steps = framework_checks.PACKAGE_STEPS if steps is None else steps
    twine = _step_index(steps, lambda step: step == TWINE_CHECK_STEP, "runs twine")
    build = _step_index(steps, lambda step: step == PYAML_BUILD_STEP, "builds the pyAML wheel")
    lean = _step_index(steps, lambda step: step[0] == LEAN_PYTHON, "runs the lean probe")
    walk = _step_index(steps, lambda step: step[0] == PYAML_PYTHON, "import-walks the pyAML wheel")
    install = _step_index(steps, _installs_into(PYAML_PYTHON), "fills the pyAML venv")
    lean_install = _step_index(steps, _installs_into(LEAN_PYTHON), "fills the lean venv")
    upload = _find_named_step(workflow, PACKAGE_JOB, PACKAGE_UPLOAD_STEP)
    assert twine < build and walk > lean and upload["with"]["path"] == FRAMEWORK_ARTIFACTS, (
        "the pyAML wheel must be built after twine judges the framework-only dist/, the "
        "upload must carry the framework-only dist/, and its import-walk must not precede "
        "the lean check"
    )
    for glob in PYAML_WHEEL_GLOBS:
        assert glob in steps[install], f"the pyAML import-walk venv does not install {glob}"
    script = steps[walk][-1]
    assert "pkgutil.walk_packages(pyaml_cs_osprey.__path__" in script
    assert "onerror=_raise" in script, (
        "walk_packages swallows a package import error unless onerror raises"
    )
    lean_words = " ".join(steps[lean_install])
    assert "osprey_framework" not in lean_words and "pyaml_cs_osprey" not in lean_words, (
        "the lean check must install the connectors wheel alone; a framework in its venv "
        "satisfies every osprey.* import it exists to refuse"
    )


def _replace_step(steps: PackageSteps, index: int, new: tuple[str, ...]) -> PackageSteps:
    return (*steps[:index], new, *steps[index + 1 :])


def test_the_package_job_import_walks_the_pyaml_wheel__mutation_drops_the_step() -> None:
    steps = tuple(s for s in framework_checks.PACKAGE_STEPS if s[0] != PYAML_PYTHON)
    with pytest.raises(AssertionError, match="no step that"):
        test_the_package_job_import_walks_the_pyaml_wheel(_load_workflow(), steps)


def test_the_package_job_import_walks_the_pyaml_wheel__mutation_walks_without_framework() -> None:
    steps = framework_checks.PACKAGE_STEPS
    index = _step_index(steps, _installs_into(PYAML_PYTHON), "fills the pyAML venv")
    narrowed = tuple(word for word in steps[index] if word != "dist/osprey_framework-*.whl")
    with pytest.raises(AssertionError, match="does not install dist/osprey_framework"):
        test_the_package_job_import_walks_the_pyaml_wheel(
            _load_workflow(), _replace_step(steps, index, narrowed)
        )


def test_the_package_job_import_walks_the_pyaml_wheel__mutation_lean_venv_gets_framework() -> None:
    steps = framework_checks.PACKAGE_STEPS
    index = _step_index(steps, _installs_into(LEAN_PYTHON), "fills the lean venv")
    widened = (*steps[index], "dist/osprey_framework-*.whl")
    with pytest.raises(AssertionError, match="connectors wheel alone"):
        test_the_package_job_import_walks_the_pyaml_wheel(
            _load_workflow(), _replace_step(steps, index, widened)
        )


def test_the_package_job_import_walks_the_pyaml_wheel__mutation_built_before_twine() -> None:
    steps = [s for s in framework_checks.PACKAGE_STEPS if s != PYAML_BUILD_STEP]
    steps.insert(steps.index(TWINE_CHECK_STEP), PYAML_BUILD_STEP)
    with pytest.raises(AssertionError, match="framework-only dist/"):
        test_the_package_job_import_walks_the_pyaml_wheel(_load_workflow(), tuple(steps))


def test_the_package_job_import_walks_the_pyaml_wheel__mutation_uploads_all_of_dist() -> None:
    mutated = _load_workflow()
    _find_named_step(mutated, PACKAGE_JOB, PACKAGE_UPLOAD_STEP)["with"]["path"] = "dist/"
    with pytest.raises(AssertionError, match="framework-only dist/"):
        test_the_package_job_import_walks_the_pyaml_wheel(mutated)


def _release_staging_script(release: dict[str, Any]) -> str:
    """The sibling-staging lines of the release gate, up to the install itself."""
    steps = release["jobs"][RELEASE_VERIFY_JOB]["steps"]
    staging = [s for s in steps if RELEASE_SIBLING_DIR in str(s.get("run", ""))]
    assert len(staging) == 1, f"expected one step staging {RELEASE_SIBLING_DIR}; got {staging}"
    script = staging[0]["run"]
    assert "uv tool install" in script, "the staging step no longer installs the framework"
    return script.split("uv tool install", 1)[0]


def _staged_siblings(release: dict[str, Any], tmp_path: Path) -> list[str]:
    """Run the staging lines against a dist/ holding every artifact a tag builds,
    and return what they offer as find-links."""
    dist = tmp_path / "dist"
    dist.mkdir()
    for name in (
        "osprey_framework-2026.9.1-py3-none-any.whl",
        "osprey_framework-2026.9.1.tar.gz",
        "osprey_connectors-2026.9.1-py3-none-any.whl",
        "osprey_connectors-2026.9.1.tar.gz",
        "osprey_facility-2026.9.1-py3-none-any.whl",
        "osprey_facility-2026.9.1.tar.gz",
        "osprey_panels-2026.9.1-py3-none-any.whl",
        "osprey_panels-2026.9.1.tar.gz",
        "osprey_optimizer-2026.9.1-py3-none-any.whl",
        "osprey_optimizer-2026.9.1.tar.gz",
        "pyaml_cs_osprey-2026.9.1-py3-none-any.whl",
        "pyaml_cs_osprey-2026.9.1.tar.gz",
    ):
        (dist / name).write_text("")
    sibling = tmp_path / "sibling"
    script = _release_staging_script(release).replace(RELEASE_SIBLING_DIR, str(sibling))
    env = {**os.environ, "COMPONENT_DISTS": _component_dists()}
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script], cwd=tmp_path, env=env, check=True, timeout=60
    )
    return sorted(p.name for p in sibling.iterdir())


def _assert_release_stages_every_member_wheel(release: dict[str, Any], tmp_path: Path) -> None:
    # Every component package's wheel is absent even from a dist/ that holds it:
    # a stream releases on its own tags, so the framework's floor on it must
    # resolve from PyPI, and osprey-panels is not published.
    assert _staged_siblings(release, tmp_path) == [
        "osprey_optimizer-2026.9.1-py3-none-any.whl",
        "pyaml_cs_osprey-2026.9.1-py3-none-any.whl",
    ], "the release gate stages the wrong sibling set"


def _with_staging(release: dict[str, Any], staging: str) -> dict[str, Any]:
    """``release`` with the staging lines replaced and the install kept."""
    mutated = copy.deepcopy(release)
    for step in mutated["jobs"][RELEASE_VERIFY_JOB]["steps"]:
        if RELEASE_SIBLING_DIR in str(step.get("run", "")):
            tail = step["run"].split("uv tool install", 1)[1]
            step["run"] = f"mkdir -p {RELEASE_SIBLING_DIR}\n{staging}\nuv tool install{tail}"
    return mutated


def test_the_release_gate_stages_every_member_wheel_but_the_framework(tmp_path: Path) -> None:
    """The framework depends on every lockstep member, so a sibling left out of
    the find-links fails the gate on the tag that first ships it; the
    framework's own wheel, any sdist, or a component wheel (connectors,
    facility, panels) staged there would let an unpublished pin resolve."""
    _assert_release_stages_every_member_wheel(yaml.safe_load(RELEASE_YML.read_text()), tmp_path)


@pytest.mark.parametrize(
    "staging",
    [
        f"cp dist/osprey_connectors-*.whl {RELEASE_SIBLING_DIR}/",
        # Staging by exclusion of the framework alone, as before the split.
        f'for wheel in dist/*.whl; do case "$(basename "$wheel")" in '
        f'osprey_framework-*) ;; *) cp "$wheel" {RELEASE_SIBLING_DIR}/ ;; esac; done',
        f"cp dist/* {RELEASE_SIBLING_DIR}/",
    ],
    ids=["connectors_only", "offers_connectors", "whole_dist"],
)
def test_the_release_gate_stages_every_member_wheel__mutation_stages_the_wrong_set(
    tmp_path: Path, staging: str
) -> None:
    mutated = _with_staging(yaml.safe_load(RELEASE_YML.read_text()), staging)
    with pytest.raises(AssertionError, match="wrong sibling set"):
        _assert_release_stages_every_member_wheel(mutated, tmp_path)


def test_the_release_resolves_osprey_facility_from_pypi_only(
    release: dict[str, Any] | None = None,
) -> None:
    """osprey-facility releases on its own tags, so the framework release
    builds no wheel of it and the PyPI gate never installs it from the
    checkout: a framework that needs it publishes only once PyPI has it. The
    gate's staging excludes its wheel by name through the refusal derived from
    PACKAGES (build's `component_dists`), not by a literal in the step, and
    gets no checkout to build one from."""
    release = release if release is not None else _load_release()
    names = ("osprey-facility", "osprey_facility")
    built = [c for c in _framework_build_commands(release) if any(n in c for n in names)]
    assert not built, f"the framework release builds osprey-facility: {built}"
    assert "osprey_facility-" in _component_dists().split(), (
        "the derived refusal does not name osprey-facility"
    )
    steps = release["jobs"][RELEASE_VERIFY_JOB]["steps"]
    (staging,) = (s for s in steps if RELEASE_SIBLING_DIR in str(s.get("run", "")))
    assert (staging.get("env") or {}).get("COMPONENT_DISTS") == (
        "${{ needs.build.outputs.component_dists }}"
    ), f"{RELEASE_VERIFY_JOB} does not read the derived refusal"
    # The one checkout the job may make is of the uv setup action alone: a
    # sparse checkout outside cone mode leaves no file of the tree's root.
    for checkout in (s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@")):
        given = checkout.get("with") or {}
        assert (
            given.get("sparse-checkout") == ".github/actions/setup-uv/"
            and given.get("sparse-checkout-cone-mode") is False
        ), f"{RELEASE_VERIFY_JOB} checks out the tree"
    verify = yaml.safe_dump(steps)
    assert not any(n in verify for n in names), (
        f"{RELEASE_VERIFY_JOB} installs osprey-facility from the checkout"
    )
    with tempfile.TemporaryDirectory() as scratch:
        staged = _staged_siblings(release, Path(scratch))
    assert not [w for w in staged if w.startswith("osprey_facility-")], (
        f"{RELEASE_VERIFY_JOB} installs osprey-facility from the checkout: {staged}"
    )
    needs = release["jobs"][PUBLISH_JOB]["needs"]
    needs = [needs] if isinstance(needs, str) else needs
    assert RELEASE_VERIFY_JOB in needs, f"{PUBLISH_JOB} publishes without {RELEASE_VERIFY_JOB}"


def test_the_release_resolves_osprey_facility__mutation_builds_it() -> None:
    mutated = _load_release()
    step = next(s for s in mutated["jobs"]["build"]["steps"] if s.get("name") == "Build packages")
    step["run"] += "uv build --package osprey-facility\n"
    with pytest.raises(AssertionError, match="the framework release builds osprey-facility"):
        test_the_release_resolves_osprey_facility_from_pypi_only(mutated)


def test_the_release_resolves_osprey_facility__mutation_installs_it_locally() -> None:
    mutated = _load_release()
    for step in mutated["jobs"][RELEASE_VERIFY_JOB]["steps"]:
        if RELEASE_SIBLING_DIR in str(step.get("run", "")):
            step["run"] = (
                f"uv build --package osprey-facility --out-dir {RELEASE_SIBLING_DIR}\n"
                + step["run"]
            )
    with pytest.raises(AssertionError, match="installs osprey-facility from the checkout"):
        test_the_release_resolves_osprey_facility_from_pypi_only(mutated)


def test_the_release_resolves_osprey_facility__mutation_publish_skips_the_gate() -> None:
    mutated = _load_release()
    job = mutated["jobs"][PUBLISH_JOB]
    job["needs"] = [n for n in job["needs"] if n != RELEASE_VERIFY_JOB]
    with pytest.raises(AssertionError, match="publishes without"):
        test_the_release_resolves_osprey_facility_from_pypi_only(mutated)


# ---------------------------------------------------------------------------
# The two-uid simulator log case runs in the unit lane's Linux cells
# ---------------------------------------------------------------------------
#
# The case that two uids sharing a log directory's group both append to one
# model log runs two `docker run --user` writers, so only a Linux runner with an
# engine can run it, and it skips everywhere else. A skip on the cells that must
# run it would be silent, so the lane, the shard and the case's own name are
# pinned here.

TWO_UID_LOG_FILE = "tests/deployment/test_var_simulator_provisioning.py"
TWO_UID_LOG_CASE = "test_two_uids_in_one_group_append_to_one_log_from_two_containers"
TWO_UID_LOG_OS = "ubuntu-latest"
TWO_UID_LOG_SHARD = "rest-a"


def test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell(
    workflow: dict[str, Any], unit: Any = None
) -> None:
    """The unit lane's ubuntu `rest-a` cells collect the case, deselect it by no
    marker, and leave `CI` to the runner, which is what turns a missing engine
    into a failure there."""
    lane = f"the '{UNIT_TEST_JOB}' job in .github/workflows/ci.yml"
    job = _jobs(workflow)[UNIT_TEST_JOB]
    matrix = job["strategy"]["matrix"]
    assert TWO_UID_LOG_OS in matrix["os"], (
        f"{lane} has no {TWO_UID_LOG_OS} cell for {TWO_UID_LOG_FILE}"
    )
    assert TWO_UID_LOG_SHARD in matrix["shard"], (
        f"{lane} has no '{TWO_UID_LOG_SHARD}' shard to collect {TWO_UID_LOG_FILE}"
    )
    assert _shard_reaches(TWO_UID_LOG_SHARD, TWO_UID_LOG_FILE, unit), (
        f"{lane}'s '{TWO_UID_LOG_SHARD}' shard does not collect {TWO_UID_LOG_FILE}"
    )
    exclude = matrix.get("exclude", "")
    exclude_text = (
        exclude if isinstance(exclude, str) else json.dumps(exclude, separators=(",", ":"))
    )
    assert '"os":"ubuntu-latest"' not in exclude_text, (
        f"{lane} excludes an {TWO_UID_LOG_OS} cell that runs {TWO_UID_LOG_FILE}"
    )
    step = _find_named_step(workflow, UNIT_TEST_JOB, "Run unit tests")
    # The ignores the pinned shard runs under: the line every shard shares and
    # the shard's own arguments, not the ignores that spell another shard.
    shard_line = f"{_unit_test_pytest_line(workflow)} {_unit_shards(unit)[TWO_UID_LOG_SHARD]}"
    for ignored in re.findall(r"--ignore=([^\s\"';]+)", shard_line):
        assert not (
            TWO_UID_LOG_FILE == ignored or TWO_UID_LOG_FILE.startswith(ignored.rstrip("/") + "/")
        ), f"{lane} ignores {ignored}, which holds {TWO_UID_LOG_FILE}"
    selections = re.findall(r'-m "[^"]*"', _unit_test_pytest_line(workflow))
    assert selections == [UNIT_LANE_DESELECT], (
        f"{lane} selects {selections} rather than {UNIT_LANE_DESELECT}, "
        f"which can deselect {TWO_UID_LOG_FILE}"
    )
    for where, env in (("job", job.get("env")), ("step", step.get("env"))):
        assert "CI" not in (env or {}), (
            f"{lane} sets CI in its {where} env, which decides whether {TWO_UID_LOG_FILE} "
            f"fails or skips without an engine"
        )


def test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell__mutation_ignores_the_file() -> (
    None
):
    mutated = _unit_lane_with(
        _load_workflow(), f" --ignore={TWO_UID_LOG_FILE} {UNIT_LANE_DESELECT}"
    )
    with pytest.raises(AssertionError, match="ignores tests/deployment/test_var_simulator"):
        test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell(mutated)


def test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell__mutation_ignores_tests_deployment() -> (
    None
):
    mutated = _unit_lane_with(_load_workflow(), f" --ignore=tests/deployment {UNIT_LANE_DESELECT}")
    with pytest.raises(AssertionError, match="ignores tests/deployment, which holds"):
        test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell(mutated)


def test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell__mutation_drops_the_ubuntu_cells() -> (
    None
):
    mutated = _load_workflow()
    matrix = _jobs(mutated)[UNIT_TEST_JOB]["strategy"]["matrix"]
    assert matrix["os"] != ["macos-latest"], "the unit lane is macOS-only; mutation is stale"
    matrix["os"] = ["macos-latest"]
    with pytest.raises(AssertionError, match=f"has no {TWO_UID_LOG_OS} cell"):
        test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell(mutated)


def test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell__mutation_deselects_by_another_marker() -> (
    None
):
    mutated = _unit_lane_with(_load_workflow(), f' {UNIT_LANE_DESELECT[:-1]} and not slow"')
    with pytest.raises(AssertionError, match="which can deselect"):
        test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell(mutated)


def test_the_two_uid_log_case_is_a_docker_group_case(source: str | None = None) -> None:
    """The case carries the docker xdist group, so the lane's scheduler keeps
    it with the other container-starting tests."""
    text = (REPO_ROOT / TWO_UID_LOG_FILE).read_text() if source is None else source
    cases = [
        node
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name == TWO_UID_LOG_CASE
    ]
    assert cases, f"{TWO_UID_LOG_FILE} has no case named {TWO_UID_LOG_CASE}"
    grouped = [
        dec
        for dec in cases[0].decorator_list
        if isinstance(dec, ast.Call)
        and ast.unparse(dec.func) == "pytest.mark.xdist_group"
        and [ast.literal_eval(arg) for arg in dec.args] == ["docker"]
    ]
    assert grouped, f"{TWO_UID_LOG_FILE}::{TWO_UID_LOG_CASE} is not in the docker xdist group"


def test_the_two_uid_log_case_is_a_docker_group_case__mutation_renames_the_case() -> None:
    source = (REPO_ROOT / TWO_UID_LOG_FILE).read_text()
    mutated = source.replace(f"def {TWO_UID_LOG_CASE}(", f"def {TWO_UID_LOG_CASE}_renamed(")
    assert mutated != source, f"{TWO_UID_LOG_CASE} not found; mutation is stale"
    with pytest.raises(AssertionError, match="has no case named"):
        test_the_two_uid_log_case_is_a_docker_group_case(mutated)


def test_the_two_uid_log_case_is_a_docker_group_case__mutation_drops_the_group() -> None:
    source = (REPO_ROOT / TWO_UID_LOG_FILE).read_text()
    mutated = source.replace('@pytest.mark.xdist_group("docker")\n', "", 1)
    assert mutated != source, "docker group decorator not found; mutation is stale"
    with pytest.raises(AssertionError, match="not in the docker xdist group"):
        test_the_two_uid_log_case_is_a_docker_group_case(mutated)


# ---------------------------------------------------------------------------
# The unit lane's shards cover tests/ exactly once
# ---------------------------------------------------------------------------
#
# The unit lane runs each matrix cell as several jobs, one per set of
# directories, named by `matrix.shard` in "Run unit tests" and defined by the
# check's ``UNIT_SELECTION.shards``. A directory two shards name runs twice and
# costs a slow runner its margin under the step cap; a directory no shard names
# runs nowhere with every check green. The last shard is spelled as ignores of
# every directory another shard names, so a new directory falls into it; what
# is pinned here is that the spellings still partition the tree. tests/cli is
# split between two shards by module name (an ``--ignore-glob`` each), so that
# directory is checked module by module.


def _unit_shards(unit: Any = None) -> dict[str, str]:
    """Each shard's own pytest selection, its paths and its own ignores, keyed
    by its name. The ignores every shard shares are left out: they narrow the
    lane, not the partition."""
    unit = unit or framework_checks.UNIT_SELECTION
    return {
        name: " ".join(["pytest", *paths, *map(framework_checks.ignore_flag, ignores)])
        for name, (paths, ignores) in unit.shards.items()
    }


def _shard_reaches(shard: str, test_file: str, unit: Any = None) -> bool:
    return _invocation_reaches(_unit_shards(unit).get(shard, ""), test_file)


def _test_tree_entries(root: Path = TESTS_ROOT) -> list[str]:
    """The top level of ``tests/`` as the shards see it: every directory that
    holds a test module somewhere below it, and every test module directly in
    ``tests/``, as repo-relative posix paths, plus each package suite in
    :data:`PACKAGE_TEST_ROOTS`."""
    entries = {
        package for package in PACKAGE_TEST_ROOTS if any((root.parent / package).rglob("test_*.py"))
    }
    for pattern in ("test_*.py", "*_test.py"):
        for path in root.rglob(pattern):
            if "__pycache__" in path.parts:
                continue
            top = path.relative_to(root).parts[0]
            entries.add(f"tests/{top}")
    return sorted(entries)


def _split_entries(shards: dict[str, str]) -> set[str]:
    """The top-level entries a shard names a path or ignore below: an ignore
    one level deeper takes files out of the shard that names the directory, and
    only a file-by-file check sees whether another shard picks them up."""
    split = set()
    for command in shards.values():
        for token in command.split()[1:]:
            path = re.sub(r"^--ignore(-glob)?=", "", token).rstrip("/")
            if path.startswith("tests/") and path.count("/") > 1:
                split.add("/".join(path.split("/")[:2]))
    return split


def _probes(entry: str, split: set[str]) -> list[str]:
    """The files that stand for *entry*: a probe file below a directory entry
    (a root module is its own probe), and every test module of a split one."""
    if entry.endswith(".py"):
        return [entry]
    probes = [f"{entry}/test_probe.py"]
    if entry in split:
        root = REPO_ROOT / entry
        probes += sorted(
            path.relative_to(REPO_ROOT).as_posix()
            for pattern in ("test_*.py", "*_test.py")
            for path in root.rglob(pattern)
            if "__pycache__" not in path.parts
        )
    return probes


def _shard_coverage_problems(wf: dict[str, Any], entries: list[str], unit: Any = None) -> list[str]:
    """Why the shards do not partition *entries* (empty = each entry in exactly
    one shard, and the declared shards are the matrix's shards).

    The partition is checked at the top level of ``tests/``, with a probe file
    standing for each directory. A directory a shard reaches below (tests/cli,
    split by module name) is checked over every test module it holds as well."""
    shards = _unit_shards(unit)
    matrix = sorted(_jobs(wf)[UNIT_TEST_JOB]["strategy"]["matrix"]["shard"])
    problems = []
    if sorted(shards) != matrix:
        problems.append(f"declared shards {sorted(shards)} are not the matrix shards {matrix}")
    split = _split_entries(shards)
    for entry in entries:
        for probe in _probes(entry, split):
            holders = [n for n, command in shards.items() if _invocation_reaches(command, probe)]
            if len(holders) != 1:
                problems.append(f"{probe} is in {len(holders)} shards: {holders}")
    return problems


def test_the_unit_shards_cover_the_test_tree_exactly_once(
    workflow: dict[str, Any], unit: Any = None
) -> None:
    entries = _test_tree_entries()
    assert "tests/cli" in entries and len(entries) > 10, f"test tree scan broke: {entries}"
    assert "tests/cli" in _split_entries(_unit_shards(unit)), "tests/cli is no longer split"
    assert set(PACKAGE_TEST_ROOTS) <= set(entries), f"package suite scan broke: {entries}"
    problems = _shard_coverage_problems(workflow, entries, unit)
    assert problems == [], "the unit lane's shards do not partition tests/:\n" + "\n".join(problems)


def _with_shard(shard: str, paths: tuple[str, ...], ignores: tuple[str, ...]) -> Any:
    """The declared selection with *shard* redefined."""
    unit = framework_checks.UNIT_SELECTION
    assert shard in unit.shards, f"no '{shard}' shard declared; mutation is stale"
    return replace(unit, shards={**unit.shards, shard: (paths, ignores)})


def _last_shard() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """The shard spelled by exclusion: its name, paths and ignored directories."""
    for name, (paths, ignores) in framework_checks.UNIT_SELECTION.shards.items():
        if "tests/" in paths:
            return name, paths, ignores
    raise AssertionError("no unit shard is spelled by exclusion")


def test_the_unit_shards_cover_the_test_tree__mutation_drops_an_ignore() -> None:
    """The last shard forgets one directory another shard names: it runs twice."""
    name, paths, ignores = _last_shard()
    dropped = ignores[-1]
    mutated = _with_shard(name, paths, ignores[:-1])
    with pytest.raises(AssertionError, match=rf"{re.escape(dropped)}/test_probe.py is in 2 shards"):
        test_the_unit_shards_cover_the_test_tree_exactly_once(_load_workflow(), mutated)


def test_the_unit_shards_cover_the_test_tree__mutation_lists_the_last_shard() -> None:
    """The last shard is spelled as a list of directories instead of by
    exclusion: every directory nobody listed runs nowhere."""
    name, _, _ = _last_shard()
    mutated = _with_shard(name, ("tests/pty", "tests/va"), ())
    with pytest.raises(AssertionError, match=r"is in 0 shards"):
        test_the_unit_shards_cover_the_test_tree_exactly_once(_load_workflow(), mutated)


def test_the_unit_shards_cover_the_test_tree__mutation_new_directory_lands_once() -> None:
    """The positive half of spelling the last shard by exclusion: a directory
    added to the tree is in exactly one shard without anyone editing ci.yml."""
    entries = [*_test_tree_entries(), "tests/a_directory_added_later"]
    assert _shard_coverage_problems(_load_workflow(), entries) == []


def test_the_unit_shards_cover_the_test_tree__mutation_drops_a_matrix_shard() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[UNIT_TEST_JOB]["strategy"]["matrix"]["shard"].pop()
    with pytest.raises(AssertionError, match="are not the matrix shards"):
        test_the_unit_shards_cover_the_test_tree_exactly_once(mutated)


# ---------------------------------------------------------------------------
# The unit lane's macOS cells are one job each
# ---------------------------------------------------------------------------
#
# The account's macOS ceiling is 5 concurrent jobs, so a macOS cell is one
# `include` job running the check's `macos` subset, never os x shard.

UNIT_MACOS_SUBSET = "macos"

#: macOS jobs per event against the ceiling of 5: one push and three PRs fit.
UNIT_MACOS_BUDGET = {"pull_request": 1, "other": 2}


def _unit_macos_cells(wf: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """The unit matrix's `include` cells per event, from the two JSON arrays
    in its fromJSON expression (pull request first)."""
    include = str(_jobs(wf)[UNIT_TEST_JOB]["strategy"]["matrix"].get("include", ""))
    arrays = re.findall(r"'(\[[^']*\])'", include)
    assert re.search(r"github\.event_name\s*==\s*'pull_request'\s*&&", include) and (
        len(arrays) == 2
    ), f"unit matrix include is not the per-event fromJSON: {include!r}"
    return {"pull_request": json.loads(arrays[0]), "other": json.loads(arrays[1])}


def _macos_cell_problems(wf: dict[str, Any]) -> list[str]:
    matrix = _jobs(wf)[UNIT_TEST_JOB]["strategy"]["matrix"]
    problems = []
    if "macos-latest" in matrix["os"]:
        problems.append(
            f"macos-latest is on the os axis, so each shard is a macOS job: {matrix['os']}"
        )
    if UNIT_MACOS_SUBSET in matrix["shard"]:
        problems.append(f"'{UNIT_MACOS_SUBSET}' is on the shard axis, so ubuntu runs it too")
    if UNIT_MACOS_SUBSET not in framework_checks.UNIT_SELECTION.subsets:
        problems.append(f"the check declares no '{UNIT_MACOS_SUBSET}' subset")
    cells = _unit_macos_cells(wf)
    for event, event_cells in cells.items():
        for cell in event_cells:
            if cell != {**cell, "os": "macos-latest", "shard": UNIT_MACOS_SUBSET}:
                problems.append(f"{event} cell is not one macOS '{UNIT_MACOS_SUBSET}' job: {cell}")
        if len(event_cells) > UNIT_MACOS_BUDGET[event]:
            problems.append(
                f"{event} runs {len(event_cells)} macOS jobs, over its "
                f"{UNIT_MACOS_BUDGET[event]} of the account's 5"
            )
    # Paired with the ubuntu coverage cell, a PR macOS failure isolates to the OS.
    coverage = _coverage_cell_version(wf)
    pr_versions = [cell.get("python-version") for cell in cells["pull_request"]]
    if pr_versions != [coverage]:
        problems.append(
            f"the pull request's macOS cell runs {pr_versions}, not the coverage cell's {coverage}"
        )
    return problems


def test_the_unit_macos_cells_are_one_job_each(workflow: dict[str, Any]) -> None:
    assert _macos_cell_problems(workflow) == []


def test_the_unit_macos_cells_are_one_job_each__mutation_puts_macos_on_the_axis() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[UNIT_TEST_JOB]["strategy"]["matrix"]["os"].append("macos-latest")
    assert any("on the os axis" in p for p in _macos_cell_problems(mutated))


def test_the_unit_macos_cells_are_one_job_each__mutation_runs_a_shard() -> None:
    mutated = _load_workflow()
    matrix = _jobs(mutated)[UNIT_TEST_JOB]["strategy"]["matrix"]
    matrix["include"] = matrix["include"].replace('"shard":"macos"', '"shard":"cli-a"', 1)
    assert any("is not one macOS 'macos' job" in p for p in _macos_cell_problems(mutated))


def test_the_unit_macos_cells_are_one_job_each__mutation_moves_the_pr_cell() -> None:
    """Off the coverage cell's interpreter, a PR macOS failure no longer
    isolates to the OS."""
    mutated = _load_workflow()
    matrix = _jobs(mutated)[UNIT_TEST_JOB]["strategy"]["matrix"]
    original = matrix["include"]
    matrix["include"] = original.replace(
        '&& \'[{"python-version":"3.12"', '&& \'[{"python-version":"3.11"', 1
    )
    assert matrix["include"] != original, "PR macOS cell not found -- mutation is stale"
    assert any("not the coverage cell's" in p for p in _macos_cell_problems(mutated))


def test_the_unit_macos_cells_are_one_job_each__mutation_adds_a_pr_cell() -> None:
    """A second PR macOS cell lets one push and three PRs exceed the ceiling."""
    mutated = _load_workflow()
    matrix = _jobs(mutated)[UNIT_TEST_JOB]["strategy"]["matrix"]
    original = matrix["include"]
    cell = '{"python-version":"3.11","os":"macos-latest","shard":"macos"}'
    matrix["include"] = original.replace("&& '[", f"&& '[{cell},", 1)
    assert matrix["include"] != original, "PR include array not found -- mutation is stale"
    assert any("over its 1" in p for p in _macos_cell_problems(mutated))


# ---------------------------------------------------------------------------
# Pull requests run the ubuntu cells on the coverage cell's Python alone
# ---------------------------------------------------------------------------

#: The arms that keep every Python on a pull request.
UNIT_FULL_MATRIX_ARMS = (
    "github.event.pull_request.user.login != 'dependabot[bot]'",
    "!contains(github.event.pull_request.labels.*.name, 'full-ci')",
)


def _python_exclude_problems(wf: dict[str, Any]) -> list[str]:
    jobs = _jobs(wf)
    matrix = jobs[UNIT_TEST_JOB]["strategy"]["matrix"]
    exclude = str(matrix.get("exclude", ""))
    arrays = re.findall(r"'(\[[^']*\])'", exclude)
    if not re.search(r"github\.event_name\s*==\s*'pull_request'\s*&&", exclude) or len(arrays) != 2:
        return [f"unit matrix exclude is not the per-event fromJSON: {exclude!r}"]
    problems = [
        f"exclude lacks the arm {arm!r}" for arm in UNIT_FULL_MATRIX_ARMS if arm not in exclude
    ]
    pr = sorted(cell.get("python-version") for cell in json.loads(arrays[0]))
    expected = sorted(v for v in matrix["python-version"] if v != _coverage_cell_version(wf))
    if pr != expected:
        problems.append(f"pull requests exclude {pr}, not every Python but the coverage cell's")
    if json.loads(arrays[1]):
        problems.append(f"other events exclude {arrays[1]}; they run every Python")
    serial = jobs[SERIAL_SUITES_JOB]["strategy"]["matrix"].get("exclude")
    if serial != matrix["exclude"]:
        problems.append(f"{SERIAL_SUITES_JOB} excludes {serial!r}, not the unit cells' exclude")
    return problems


def test_pull_requests_run_one_python(workflow: dict[str, Any]) -> None:
    """3.11 and 3.14 run on main and the nightly revalidation; a pull request
    runs them only under `full-ci` or from Dependabot."""
    assert _python_exclude_problems(workflow) == []


def test_pull_requests_run_one_python__mutation_excludes_the_coverage_cell() -> None:
    mutated = _load_workflow()
    for job in (UNIT_TEST_JOB, SERIAL_SUITES_JOB):
        matrix = _jobs(mutated)[job]["strategy"]["matrix"]
        matrix["exclude"] = matrix["exclude"].replace('"3.14"', '"3.12"', 1)
    assert any("not every Python but" in p for p in _python_exclude_problems(mutated))


def test_pull_requests_run_one_python__mutation_drops_the_label_arm() -> None:
    mutated = _load_workflow()
    for job in (UNIT_TEST_JOB, SERIAL_SUITES_JOB):
        matrix = _jobs(mutated)[job]["strategy"]["matrix"]
        matrix["exclude"] = matrix["exclude"].replace(f" && {UNIT_FULL_MATRIX_ARMS[1]}", "", 1)
    assert any("lacks the arm" in p for p in _python_exclude_problems(mutated))


def test_pull_requests_run_one_python__mutation_serial_suites_runs_every_python() -> None:
    mutated = _load_workflow()
    del _jobs(mutated)[SERIAL_SUITES_JOB]["strategy"]["matrix"]["exclude"]
    assert any(f"{SERIAL_SUITES_JOB} excludes" in p for p in _python_exclude_problems(mutated))


def test_the_unit_lane_runs_the_two_uid_log_case__mutation_moves_it_to_another_shard() -> None:
    """The case's directory leaves the shard the pin names, so the pinned
    shard name no longer says where the case runs."""
    directory = "/".join(TWO_UID_LOG_FILE.split("/")[:2])
    paths, ignores = framework_checks.UNIT_SELECTION.shards[TWO_UID_LOG_SHARD]
    kept = tuple(path for path in paths if path != directory)
    assert len(kept) == len(paths) - 1, (
        f"{directory} not named by '{TWO_UID_LOG_SHARD}'; mutation is stale"
    )
    mutated = _with_shard(TWO_UID_LOG_SHARD, kept, ignores)
    with pytest.raises(AssertionError, match="shard does not collect"):
        test_the_unit_lane_runs_the_two_uid_log_case_on_a_linux_cell(_load_workflow(), mutated)


def test_the_unit_shards_cover_the_test_tree__mutation_ignores_below_the_top_level() -> None:
    """A shard ignores a subdirectory of a directory it names: those files run in
    no shard, and a top-level check alone would still see the directory once."""
    paths, ignores = framework_checks.UNIT_SELECTION.shards[TWO_UID_LOG_SHARD]
    deeper = "tests/deployment/web_terminals"
    assert "tests/deployment" in paths, "rest-a no longer names tests/deployment"
    mutated = _with_shard(TWO_UID_LOG_SHARD, paths, (*ignores, deeper))
    with pytest.raises(AssertionError, match=rf"{deeper}/test_\w+\.py is in 0 shards"):
        test_the_unit_shards_cover_the_test_tree_exactly_once(_load_workflow(), mutated)


def test_the_unit_shards_cover_the_test_tree__mutation_cli_b_keeps_templates() -> None:
    """cli-b stops ignoring tests/cli/templates: those modules run in both cli shards."""
    paths, ignores = framework_checks.UNIT_SELECTION.shards["cli-b"]
    kept = tuple(i for i in ignores if i != "tests/cli/templates")
    assert len(kept) == len(ignores) - 1, "cli-b no longer ignores templates; mutation is stale"
    mutated = _with_shard("cli-b", paths, kept)
    with pytest.raises(AssertionError, match=r"tests/cli/templates/test_\w+\.py is in 2 shards"):
        test_the_unit_shards_cover_the_test_tree_exactly_once(_load_workflow(), mutated)


def test_the_unit_shards_cover_the_test_tree__mutation_cli_globs_disagree() -> None:
    """cli-b's glob takes one letter more than cli-a's complement leaves it:
    the modules of that letter run in no shard."""
    paths, ignores = framework_checks.UNIT_SELECTION.shards["cli-b"]
    widened = tuple(i.replace("[a-h]", "[a-i]") for i in ignores)
    assert widened != ignores, "cli-b's glob is not [a-h]; mutation is stale"
    mutated = _with_shard("cli-b", paths, widened)
    with pytest.raises(AssertionError, match=r"tests/cli/test_i\w*\.py is in 0 shards"):
        test_the_unit_shards_cover_the_test_tree_exactly_once(_load_workflow(), mutated)


# ---------------------------------------------------------------------------
# The revalidation dispatch runs every lane a push skips
# ---------------------------------------------------------------------------
#
# A push to main runs only the jobs with no `if:`. Every other lane is scoped
# to pull requests, so main's coverage of those lanes comes from one place:
# the `revalidate_secret_lanes` dispatch. Each such lane carries the dispatch
# arm beside its pull-request arm, and the set of lanes that must carry it is
# derived from the workflow, not listed: a new pull-request-only lane without
# the arm fails here. The benchmark lanes run on their own dispatch input, the
# roll-up gate runs on every event, and the cheap-lane canceller and the
# baseline push are no lanes, so none of them is in the set.

REVALIDATION_ARM = "(github.event_name == 'workflow_dispatch' && inputs.revalidate_secret_lanes)"
#: e2e-tests runs on every dispatch that is not a benchmark run, which
#: includes the revalidation dispatch.
_E2E_DISPATCH_ARM = "(github.event_name == 'workflow_dispatch' && !inputs.run_benchmarks)"


def _lanes_a_push_skips(wf: dict[str, Any]) -> set[str]:
    """Jobs whose `if:` names no push arm, minus the benchmarks, the gate, the canceller
    and the baseline push (no lane: it delivers a PR's baselines, so it has no main run)."""
    return {
        name
        for name, job in _jobs(wf).items()
        if "if" in job
        and "push" not in str(job["if"])
        and name not in {BENCHMARKS_JOB, TIER2_JOB, GATE_JOB, CANCEL_JOB, BASELINE_PUSH_JOB}
    }


def test_every_lane_a_push_skips_runs_on_the_revalidation_dispatch(
    workflow: dict[str, Any],
) -> None:
    lanes = _lanes_a_push_skips(workflow)
    assert len(lanes) > len(SPENDING_LANES), f"derived set looks empty: {sorted(lanes)}"
    missing = sorted(
        name
        for name in lanes
        if not any(
            arm in " ".join(str(_jobs(workflow)[name]["if"]).split())
            for arm in (REVALIDATION_ARM, _E2E_DISPATCH_ARM)
        )
    )
    assert missing == [], f"lanes with no revalidation arm: {missing}"


def test_every_lane_a_push_skips_runs_on_the_revalidation_dispatch__mutation_strips_queue() -> None:
    mutated = copy.deepcopy(_load_workflow())
    job = _jobs(mutated)[STACK_JOB]
    stripped = re.sub(rf"\s*\|\|\s*{re.escape(REVALIDATION_ARM)}", "", str(job["if"]))
    assert stripped != job["if"], "no revalidation arm on the stack lanes — mutation is stale"
    job["if"] = stripped
    with pytest.raises(AssertionError, match=STACK_JOB):
        test_every_lane_a_push_skips_runs_on_the_revalidation_dispatch(mutated)


def test_the_gate_fails_a_skipped_lane_on_a_revalidation_run(workflow: dict[str, Any]) -> None:
    """A green revalidation run vouches for every lane on its sha, so a lane
    that skipped there fails the gate. Elsewhere a skip still passes."""
    env = _find_named_step(workflow, GATE_JOB, "Check all jobs status")["env"]
    assert env["REVALIDATE"] == "${{ inputs.revalidate_secret_lanes }}"
    assert env["EVENT_NAME"] == "${{ github.event_name }}"
    skipped = {STACK_JOB: "skipped"}
    assert _gate_exit(workflow, skipped, EVENT_NAME="workflow_dispatch", REVALIDATE="true")[0] != 0
    assert _gate_exit(workflow, skipped, EVENT_NAME="workflow_dispatch", REVALIDATE="false")[0] == 0
    assert _gate_exit(workflow, skipped, EVENT_NAME="push", REVALIDATE="true")[0] == 0


# ---------------------------------------------------------------------------
# main-full-ci.yml: the change-gated nightly revalidation of main
# ---------------------------------------------------------------------------
#
# The nightly spends nothing itself: its only `gh workflow run` dispatches
# ci.yml's revalidation run against main, and only in a step gated on the
# lookup's `dispatch` answer. Its red reaches a person through the report job,
# and the lookup module's lane map is the tag gate's map, so a renamed lane
# fails here rather than in a nightly that silently finds nothing.

MAIN_FULL_CI_YML = CI_YML.parent / "main-full-ci.yml"
FULL_CI_ON_MAIN_PY = CI_YML.parents[2] / "scripts" / "ci" / "full_ci_on_main.py"
_DISPATCH_COMMAND = "gh workflow run ci.yml --ref main -f revalidate_secret_lanes=true"


def _load_main_full_ci() -> dict[str, Any]:
    return yaml.safe_load(MAIN_FULL_CI_YML.read_text(encoding="utf-8"))


def _full_ci_on_main_lanes() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("full_ci_on_main", FULL_CI_ON_MAIN_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SPENDING_LANES


def test_the_nightly_dispatches_only_the_revalidation_run_and_only_when_main_moved(
    nightly: dict[str, Any] | None = None,
) -> None:
    wf = nightly if nightly is not None else _load_main_full_ci()
    dispatching = [
        (name, step)
        for name, job in wf["jobs"].items()
        for step in job["steps"]
        if "gh workflow run" in step.get("run", "")
    ]
    assert len(dispatching) == 1, f"expected one `gh workflow run` step; got {len(dispatching)}"
    job_name, step = dispatching[0]
    assert step["run"].strip() == _DISPATCH_COMMAND, f"dispatches {step['run'].strip()!r}"
    assert step.get("if") == "steps.decide.outputs.decision == 'dispatch'", (
        "the dispatch is not conditioned on the should-dispatch answer"
    )
    decide = next(s for s in wf["jobs"][job_name]["steps"] if s.get("id") == "decide")
    assert "full_ci_on_main.py should-dispatch" in decide["run"]
    assert wf["jobs"][job_name]["permissions"]["actions"] == "write"
    triggers = wf[True]
    assert len(triggers["schedule"]) == 1, "one cron a day"
    assert "workflow_dispatch" in triggers


def test_the_nightly_dispatch__mutation_drops_the_ref() -> None:
    mutated = _load_main_full_ci()
    step = mutated["jobs"]["dispatch"]["steps"][-1]
    step["run"] = step["run"].replace(" --ref main", "")
    with pytest.raises(AssertionError, match="dispatches"):
        test_the_nightly_dispatches_only_the_revalidation_run_and_only_when_main_moved(mutated)


def test_the_nightly_dispatch__mutation_drops_the_condition() -> None:
    mutated = _load_main_full_ci()
    del mutated["jobs"]["dispatch"]["steps"][-1]["if"]
    with pytest.raises(AssertionError, match="not conditioned"):
        test_the_nightly_dispatches_only_the_revalidation_run_and_only_when_main_moved(mutated)


def test_a_finished_revalidation_run_files_its_verdict(
    nightly: dict[str, Any] | None = None,
) -> None:
    """A completed dispatch of CI on main runs `report`, which may write issues."""
    wf = nightly if nightly is not None else _load_main_full_ci()
    reporting = [
        job
        for job in wf["jobs"].values()
        if any("full_ci_on_main.py report" in s.get("run", "") for s in job["steps"])
        and "github.event_name == 'workflow_run'" in " ".join(str(job.get("if", "")).split())
    ]
    assert len(reporting) == 1, "no job files the verdict of a finished revalidation run"
    job = reporting[0]
    condition = " ".join(str(job["if"]).split())
    assert "github.event_name == 'workflow_run'" in condition
    assert "github.event.workflow_run.event == 'workflow_dispatch'" in condition
    assert job["permissions"]["issues"] == "write"
    assert wf[True]["workflow_run"] == {
        "workflows": ["CI"],
        "types": ["completed"],
        "branches": ["main"],
    }
    assert _load_workflow()["name"] == "CI", "workflow_run names a workflow ci.yml no longer is"


def test_a_finished_revalidation_run_files_its_verdict__mutation_drops_the_job() -> None:
    mutated = _load_main_full_ci()
    del mutated["jobs"]["report"]
    with pytest.raises(AssertionError, match="no job files the verdict"):
        test_a_finished_revalidation_run_files_its_verdict(mutated)


def test_the_lookup_lane_map_is_the_spending_lane_set(
    lanes: dict[str, str] | None = None,
) -> None:
    """Same pin as the tag gate's map: every spending lane, each prefix naming
    its own rendered job and no other."""
    lanes = lanes if lanes is not None else _full_ci_on_main_lanes()
    assert lanes == SPENDING_PREFIXES, (
        f"full_ci_on_main.py lanes differ from SPENDING_LANES: "
        f"{sorted(set(lanes.items()) ^ set(SPENDING_PREFIXES.items()))}"
    )
    _assert_lane_prefixes_match(_load_workflow(), lanes, "full_ci_on_main.py")


def test_the_lookup_lane_map__mutation_renames_a_key() -> None:
    lanes = dict(_full_ci_on_main_lanes())
    lanes["scan-agentic"] = lanes.pop(SCAN_AGENTIC_JOB)
    with pytest.raises(AssertionError, match="differ from SPENDING_LANES"):
        test_the_lookup_lane_map_is_the_spending_lane_set(lanes)


# ---------------------------------------------------------------------------
# Compatibility lanes, one set per stream released with a compat window
# (release_streams.py `compat=True`): Lane A runs the HEAD package under every
# supported framework release, Lane B runs HEAD framework at the package's
# floor, and the nightly runs Lane A for each stream and the connectors
# release's own tests. Each stands down until data lifts it.
# ---------------------------------------------------------------------------

RELEASE_STREAMS_SCRIPT = REPO_ROOT / "scripts" / "ci" / "release_streams.py"
COMPAT_MATRIX_SCRIPT = REPO_ROOT / "scripts" / "ci" / "compat_matrix.py"
COMPAT_LANE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "compat_lane.py"
V1_FREEZE_SCRIPT = REPO_ROOT / "scripts" / "check_connectors_v1_freeze.py"
#: The per-PR job that runs the V1 contract release's contract_v1 tests against the
#: connectors built at HEAD.
CONTRACT_JOB = "connectors-v1-contract"
NIGHTLY_YML = REPO_ROOT / ".github" / "workflows" / "compat-nightly.yml"
SCAN_SCRIPT = (
    "packages/osprey-connectors/tests/osprey_connectors_tests/compat/scan_framework_imports.py"
)
COMPAT_LISTED = "matrix.framework != ''"
COMPAT_UNLISTED = "matrix.framework == ''"
NIGHTLY_LANE_JOBS = ("connectors-compat", "facility-compat")
NIGHTLY_REPORT_JOB = "report-failure"
#: The tree each floor-consumer import name is scanned at.
CONSUMER_TREES = {
    "osprey": "src/osprey",
    "pyaml_cs_osprey": "packages/pyaml-cs-osprey/src/pyaml_cs_osprey",
    "osprey_facility": "packages/osprey-facility/src/osprey_facility",
}
#: The framework suites `framework-at-facility-floor` runs against the floor.
FACILITY_FLOOR_SUITE = (
    "tests/cli/test_facility_validate.py",
    "tests/cli/test_facility_name_resolution.py",
    "tests/cli/test_facility_error_output.py",
    "tests/cli/test_facility_cmd_machine_root.py",
    "tests/build_pipeline/test_facility_render_roots.py",
)


def _load_script(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # the frozen dataclasses resolve their module
    spec.loader.exec_module(module)
    return module


def _compat_matrix_module() -> Any:
    return _load_script("_wiring_compat_matrix", COMPAT_MATRIX_SCRIPT)


def _compat_lane_module() -> Any:
    return _load_script("_wiring_compat_lane", COMPAT_LANE_SCRIPT)


def _release_streams() -> Any:
    return _load_script("_wiring_release_streams", RELEASE_STREAMS_SCRIPT)


COMPAT_STREAMS = tuple(s.key for s in _release_streams().STREAMS if s.compat)


def _stream(key: str) -> Any:
    return next(s for s in _release_streams().STREAMS if s.key == key)


def _plan_job(key: str) -> str:
    return f"{key}-compat-plan"


def _compat_job(key: str) -> str:
    return f"{key}-compat"


def _floor_job(key: str) -> str:
    return f"framework-at-{key}-floor"


def _nightly_plan_job(key: str) -> str:
    return f"{key}-plan"


def _floor_armed(key: str) -> str:
    return f"needs.{_plan_job(key)}.outputs.floor-applicable == 'true'"


def _floor_disarmed(key: str) -> str:
    return f"needs.{_plan_job(key)}.outputs.floor-applicable != 'true'"


def _compat_lane(key: str) -> str:
    return f"python3 scripts/ci/compat_lane.py --package {key}"


#: What each floor lane needs: the facility floor lane installs the connectors floor too.
FLOOR_NEEDS = {
    "connectors": "connectors-compat-plan",
    "facility": ["facility-compat-plan", "connectors-compat-plan"],
}
#: The nightly plan each nightly lane reads.
NIGHTLY_PLAN_OF = {
    "connectors-compat": "connectors-plan",
    "facility-compat": "facility-plan",
}


def _load_nightly() -> dict[str, Any]:
    return yaml.safe_load(NIGHTLY_YML.read_text())


@pytest.fixture()
def nightly() -> dict[str, Any]:
    return _load_nightly()


def _on(wf: dict[str, Any]) -> dict[str, Any]:
    # PyYAML reads the bare key `on` as the boolean True.
    return wf.get("on", wf.get(True))


def _stand_down_problems(wf: dict[str, Any], job_name: str, armed: str, disarmed: str) -> list[str]:
    """Why the job's one stand-down step is not the only thing its gate decides.

    The first step runs when disarmed and does nothing but say so; every other
    step runs exactly when armed. Anything else is a lane that can report
    success with part of it switched off once the gate lifts.
    """
    steps = _jobs(wf)[job_name]["steps"]
    problems = []
    if steps[0].get("if") != disarmed or "uses" in steps[0]:
        problems.append(f"first step {steps[0].get('name')!r} is not the '{disarmed}' stand-down")
    for step in steps[1:]:
        if step.get("if") != armed:
            problems.append(f"step {step.get('name')!r} runs on {step.get('if')!r}, not '{armed}'")
    return problems


def _runs(wf: dict[str, Any], job_name: str) -> str:
    return " ".join(str(step.get("run", "")) for step in _jobs(wf)[job_name]["steps"])


def _floor_step(wf: dict[str, Any], key: str, prefix: str) -> dict[str, Any]:
    steps = [s for s in _jobs(wf)[_floor_job(key)]["steps"] if s.get("name", "").startswith(prefix)]
    assert len(steps) == 1, (key, prefix)
    return steps[0]


def _floor_install(wf: dict[str, Any], key: str) -> str:
    return _floor_step(wf, key, "Install the framework with the floor")["run"]


def _floor_scan(wf: dict[str, Any], key: str) -> str:
    return _floor_step(wf, key, "Scan the framework for")["run"]


def _scan_trees(scan: str) -> tuple[str | None, list[str]]:
    """The scan's ``--target`` (``None``: the default, the connectors) and its trees."""
    argv = shlex.split(scan)
    assert argv[:2] == [".venv/bin/python", "-I"] and argv[2] == SCAN_SCRIPT, argv
    target, trees, rest = None, [], argv[3:]
    while rest:
        arg = rest.pop(0)
        if arg == "--target":
            target = rest.pop(0)
        else:
            assert not arg.startswith("-"), arg
            trees.append(arg)
    return target, trees


def _floor_install_problems(wf: dict[str, Any], key: str) -> list[str]:
    """What the floor lane's install gets wrong about which packages are the floor.

    ``--no-sources`` drops every workspace source (``--no-sources-package`` alone
    leaves the root's pyaml-cs-osprey one, which ``uv pip install`` of the root
    refuses), so the workspace members that are not under test are named by
    path or they would come from PyPI. Connectors: the floor connectors and the
    editable HEAD facility. Facility: the floor facility with the connectors
    floor beside it, and no editable facility.
    """
    install = _floor_install(wf, key)
    needed = ["--no-sources ", "-e ./packages/pyaml-cs-osprey ", "-e ./packages/osprey-optimizer "]
    if key == "connectors":
        needed += ["-e ./packages/osprey-facility ", '"osprey-connectors==$FLOOR"']
        refused = []
    else:
        needed += ['"osprey-facility==$FLOOR"', '"osprey-connectors==$CONNECTORS_FLOOR"']
        refused = ["./packages/osprey-facility", "./packages/osprey-connectors"]
    return [f"missing {n.strip()!r}" for n in needed if n not in install] + [
        f"installs {r!r}" for r in refused if r in install
    ]


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_the_compat_lanes_read_the_plan(workflow: dict[str, Any], key: str) -> None:
    jobs = _jobs(workflow)
    assert jobs[_compat_job(key)]["needs"] == _plan_job(key)
    assert jobs[_floor_job(key)]["needs"] == FLOOR_NEEDS[key]
    assert jobs[_compat_job(key)]["strategy"]["matrix"] == (
        f"${{{{ fromJSON(needs.{_plan_job(key)}.outputs.matrix) }}}}"
    )
    plan_runs = [step.get("run", "") for step in jobs[_plan_job(key)]["steps"]]
    assert f"python3 scripts/ci/compat_matrix.py --package {key} github-output" in plan_runs
    env = jobs[_floor_job(key)]["env"]
    assert env["FLOOR"] == f"${{{{ needs.{_plan_job(key)}.outputs.floor }}}}"
    if key == "facility":
        assert env["CONNECTORS_FLOOR"] == "${{ needs.connectors-compat-plan.outputs.floor }}"


@pytest.mark.parametrize(
    ("source", "key"), [(s, k) for s in ("ci", "nightly") for k in COMPAT_STREAMS]
)
def test_the_plan_reads_the_full_history(source: str, key: str) -> None:
    """The plan holds the declarations to every tag reachable from HEAD, which a
    shallow checkout hides (the script refuses one)."""
    wf, job = (
        (_load_workflow(), _plan_job(key))
        if source == "ci"
        else (_load_nightly(), _nightly_plan_job(key))
    )
    checkout = _jobs(wf)[job]["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout.get("with", {}).get("fetch-depth") == 0


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_the_compat_lanes_carry_no_job_level_condition(workflow: dict[str, Any], key: str) -> None:
    """A job-level ``if:`` would skip the lane, which the gate reads as red; the
    stand-down is a step so the lane is green for the reason its log states."""
    for job_name in (_plan_job(key), _compat_job(key), _floor_job(key)):
        assert "if" not in _jobs(workflow)[job_name], job_name


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_a_stands_down_only_on_the_empty_cell(workflow: dict[str, Any], key: str) -> None:
    assert _stand_down_problems(workflow, _compat_job(key), COMPAT_LISTED, COMPAT_UNLISTED) == []


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_a_stands_down_only_on_the_empty_cell__mutation_gates_a_step_elsewhere(
    key: str,
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[_compat_job(key)]["steps"][-1]["if"] = "github.event_name == 'push'"
    assert len(_stand_down_problems(mutated, _compat_job(key), COMPAT_LISTED, COMPAT_UNLISTED)) == 1


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_b_stands_down_only_while_the_floor_predates_independence(
    workflow: dict[str, Any], key: str
) -> None:
    """Connectors: until the floor names an independent release. Facility: also
    while the root lists it with no floor at all (FLOOR_OPTIONAL); the plan
    prints ``floor-applicable=false`` for both, and a required floor that is
    missing fails the plan instead."""
    assert (
        _stand_down_problems(workflow, _floor_job(key), _floor_armed(key), _floor_disarmed(key))
        == []
    )


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_b_stands_down_only_while__mutation_ungates_a_step(key: str) -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)[_floor_job(key)]["steps"][-1].pop("if")
    assert (
        len(_stand_down_problems(mutated, _floor_job(key), _floor_armed(key), _floor_disarmed(key)))
        == 1
    )


def test_only_an_optional_floor_stands_lane_b_down_when_missing() -> None:
    """The connectors floor is required: listed bare, the plan fails rather than
    standing the lane down green. The facility floor is optional."""
    compat = _compat_matrix_module()
    assert compat.CONNECTORS.floor_optional is False
    assert compat.FACILITY.floor_optional is True
    bare = {"project": {"dependencies": ["osprey-connectors", "osprey-facility"]}}
    assert compat.floor(compat.FACILITY, bare) is None
    with pytest.raises(ValueError, match="expected one 'osprey-connectors>='"):
        compat.floor(compat.CONNECTORS, bare)


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_the_empty_cell_prints_the_reason_the_plan_gives(key: str) -> None:
    """One wording, the script's: the stand-down step echoes the cell's reason."""
    nightly_jobs = [j for j in NIGHTLY_LANE_JOBS if NIGHTLY_PLAN_OF[j] == _nightly_plan_job(key)]
    for wf, job in [(_load_workflow(), _compat_job(key))] + [
        (_load_nightly(), j) for j in nightly_jobs
    ]:
        step = _jobs(wf)[job]["steps"][0]
        assert step["env"] == {"REASON": "${{ matrix.reason }}"}, job
        assert step["run"].strip() == 'echo "$REASON"', job
    compat = _compat_matrix_module()
    assert compat.matrix(compat.PACKAGES[key], [])["include"][0]["reason"]


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_a_runs_the_shared_steps(workflow: dict[str, Any], key: str) -> None:
    """The nightly's dry run exercises Lane A only if both run the same driver;
    the driver runs every compat script ``python -I`` (test_compat_lane.py)."""
    for wf, job in ((workflow, _compat_job(key)), (_load_nightly(), _compat_job(key))):
        runs = _runs(wf, job)
        assert f"{_compat_lane(key)} install" in runs, job
        assert f"{_compat_lane(key)} check" in runs, job
        assert "osprey_connectors_tests/compat" not in runs, job


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_a_installs_the_wheel_built_at_head(workflow: dict[str, Any], key: str) -> None:
    runs = _runs(workflow, _compat_job(key))
    assert f"uv build --package {_stream(key).dist} --wheel --out-dir dist/" in runs
    assert "--under-test head" in runs


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_b_installs_the_published_metadata_at_the_floor(
    workflow: dict[str, Any], key: str
) -> None:
    assert _floor_install_problems(workflow, key) == []


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_b_installs_the_published_metadata__mutation_swaps_the_floors(key: str) -> None:
    """Connectors' lane losing its editable facility, facility's losing the
    connectors floor or gaining the editable facility: each is caught."""
    mutated = copy.deepcopy(_load_workflow())
    step = _floor_step(mutated, key, "Install the framework with the floor")
    if key == "connectors":
        step["run"] = step["run"].replace("-e ./packages/osprey-facility ", "")
        assert _floor_install_problems(mutated, key) == ["missing '-e ./packages/osprey-facility'"]
    else:
        step["run"] = step["run"].replace(
            '"osprey-connectors==$CONNECTORS_FLOOR"', "-e ./packages/osprey-facility"
        )
        assert len(_floor_install_problems(mutated, key)) == 2


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_b_holds_the_suites_to_the_floor(workflow: dict[str, Any], key: str) -> None:
    stream = _stream(key)
    runs = _runs(workflow, _floor_job(key))
    assert (
        f"{_compat_lane(key)} assert-installed --python .venv/bin/python "
        f'--module {stream.import_name} --version "$FLOOR"'
    ) in runs
    assert (
        f"{_compat_lane(key)} pytest --python .venv/bin/python --installed {stream.import_name} --"
        in runs
    )
    scan = _floor_scan(workflow, key)
    assert scan.startswith(".venv/bin/python -I ")
    target, trees = _scan_trees(scan)
    consumers = [CONSUMER_TREES[name] for name in stream.floor_consumers]
    assert trees[: len(consumers)] == consumers
    if key == "connectors":
        assert target is None
        assert "src/osprey packages/pyaml-cs-osprey/src/pyaml_cs_osprey" in scan
        assert trees == [*consumers, CONSUMER_TREES["osprey_facility"]]
    else:
        # pyaml_cs_osprey has no osprey_facility import site, and the scan
        # exits 2 on a tree without one.
        assert target == "osprey_facility"
        assert trees == consumers


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_lane_b_holds_the_suites__mutation_scans_another_tree(key: str) -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _floor_step(mutated, key, "Scan the framework for")
    step["run"] = step["run"].replace("src/osprey", "src/osprey_other", 1)
    with pytest.raises(AssertionError):
        test_lane_b_holds_the_suites_to_the_floor(mutated, key)


def test_the_facility_floor_lane_runs_the_named_framework_suite(workflow: dict[str, Any]) -> None:
    """Named suites, not tests/facility: the package's own tests there hold only
    at HEAD, and test_facility_json_schema.py imports osprey_panels, which a
    ``.[dev]`` install does not carry. The source-text tests are deselected by
    the driver (``compat_lane.py pytest``)."""
    runs = _runs(workflow, _floor_job("facility"))
    argv = shlex.split(runs.split("--installed osprey_facility --", 1)[1])
    suites = [a for a in argv if a.startswith("tests/")]
    assert tuple(suites) == FACILITY_FLOOR_SUITE
    assert "tests/facility" not in suites
    for suite in suites:
        assert (REPO_ROOT / suite).is_file(), suite


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_the_stand_down_lifts_once_the_floor_is_an_independent_release(key: str) -> None:
    """The declarations agree with the tags this checkout carries. Only the plan
    job is authoritative for the tag rules: a shallow checkout, or one with no
    framework tag after the cutoff, checks what it can."""
    compat = _compat_matrix_module()
    package = compat.PACKAGES[key]
    try:
        tags: list[str] | None = compat.reachable_tags()
    except ValueError:
        tags = None
    if tags is not None and not compat.framework_releases(package, tags):
        tags = None
    assert (
        compat.problems(
            package,
            compat.supported_frameworks(package),
            compat.retired_frameworks(package),
            compat.floor(package),
            tags,
        )
        == []
    )


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_the_stand_down_lifts__mutation_raises_the_floor_without_its_tag(key: str) -> None:
    compat = _compat_matrix_module()
    package = compat.PACKAGES[key]
    assert compat.problems(package, [], [], package.first_independent or "2099.1.0", []) != []


def _required_lane_problems(wf: dict[str, Any]) -> list[str]:
    """Each stream's required lane that is not a ci.yml job of that rendered
    name the gate waits for, and each compat plan job the gate does not wait for."""
    jobs = _jobs(wf)
    needs = set(jobs["all-checks-passed"]["needs"])
    problems = []
    for stream in _release_streams().STREAMS:
        for job_id, prefix in stream.required_lanes:
            if job_id not in jobs:
                problems.append(f"{stream.key}: no ci.yml job {job_id}")
                continue
            if not str(jobs[job_id].get("name", "")).startswith(prefix):
                problems.append(f"{stream.key}: {job_id} is not named {prefix!r}…")
            if job_id not in needs:
                problems.append(f"{stream.key}: all-checks-passed does not need {job_id}")
    for key in COMPAT_STREAMS:
        if _plan_job(key) not in needs:
            problems.append(f"all-checks-passed does not need {_plan_job(key)}")
    return problems


def test_every_streams_required_lanes_are_ci_jobs_of_their_names(
    workflow: dict[str, Any],
) -> None:
    assert _required_lane_problems(workflow) == []


def test_every_streams_required_lanes__mutation_renames_and_drops_lanes() -> None:
    mutated = copy.deepcopy(_load_workflow())
    jobs = _jobs(mutated)
    jobs["facility-compat"]["name"] = "Facility compatibility"
    jobs["all-checks-passed"]["needs"].remove("framework-at-facility-floor")
    jobs["all-checks-passed"]["needs"].remove("facility-compat-plan")
    assert _required_lane_problems(mutated) == [
        "facility: facility-compat is not named 'Facility Compat'…",
        "facility: all-checks-passed does not need framework-at-facility-floor",
        "all-checks-passed does not need facility-compat-plan",
    ]


def _connectors_compat_scans_facility_problems(wf: dict[str, Any], lane: Any) -> list[str]:
    """`connectors-compat` holds an installed osprey_facility to the HEAD
    connectors: the cell runs the connectors driver's check, whose probe names
    osprey_facility whenever it is installed, and the check scans each package
    the probe names."""
    problems = []
    if f"{_compat_lane('connectors')} check" not in _runs(wf, "connectors-compat"):
        problems.append("connectors-compat does not run the connectors check")
    probe = json.loads(
        subprocess.run(
            [sys.executable, "-I", "-c", lane._PROBE],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        ).stdout
    )
    if "osprey_facility" not in probe["packages"]:
        problems.append("the probe does not name an installed osprey_facility")
    commands = lane.check_commands(
        lane.CONNECTORS, Path("python"), probe["packages"], Path("w"), require_view=False
    )
    scan = commands[0][1]
    if scan[scan.index("-I") + 1 :][1:].count("osprey_facility") != 1:
        problems.append("the connectors scan does not read osprey_facility")
    return problems


def test_connectors_compat_scans_the_installed_facility(workflow: dict[str, Any]) -> None:
    assert importlib.util.find_spec("osprey_facility") is not None
    assert _connectors_compat_scans_facility_problems(workflow, _compat_lane_module()) == []


def test_connectors_compat_scans_the_installed_facility__mutation_drops_it_from_the_probe() -> None:
    lane = _compat_lane_module()
    stripped = ModuleType("stripped_compat_lane")
    stripped._PROBE = lane._PROBE.replace('+ (["osprey_facility"] if facility else [])', "")  # type: ignore[attr-defined]
    stripped.CONNECTORS = lane.CONNECTORS  # type: ignore[attr-defined]
    stripped.check_commands = lane.check_commands  # type: ignore[attr-defined]
    assert stripped._PROBE != lane._PROBE  # type: ignore[attr-defined]
    assert _connectors_compat_scans_facility_problems(_load_workflow(), stripped) == [
        "the probe does not name an installed osprey_facility",
        "the connectors scan does not read osprey_facility",
    ]


# -- framework-at-facility-floor, armed ---------------------------------------

_SCRATCH_GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


def _scratch_floor_root(tmp_path: Path, facility_floor: str) -> Path:
    """A tagged tree declaring ``osprey-facility>=facility_floor``."""
    root = tmp_path / "root"
    root.mkdir()
    deps = ["osprey-connectors>=2026.11.15", f"osprey-facility>={facility_floor}"]
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "scratch"\ndependencies = {json.dumps(deps)}\n'
    )
    # The connectors window as at HEAD; the facility one empty.
    for dist, listed, retired in (
        ("osprey-facility", [], []),
        ("osprey-connectors", ["2026.11.1"], ["2026.11.0"]),
    ):
        (root / "packages" / dist).mkdir(parents=True)
        (root / "packages" / dist / "pyproject.toml").write_text(
            f"[tool.{dist}.compat]\nframeworks = {json.dumps(listed)}\n"
            f"retired = {json.dumps(retired)}\n"
        )
    for argv in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "scratch"]):
        subprocess.run([*_SCRATCH_GIT, "-C", str(root), *argv], check=True, timeout=60)
    for tag in ("v2026.11.0", "v2026.11.1", "osprey-connectors-v2026.11.15"):
        subprocess.run([*_SCRATCH_GIT, "-C", str(root), "tag", tag], check=True, timeout=60)
    subprocess.run(
        [*_SCRATCH_GIT, "-C", str(root), "tag", f"osprey-facility-v{facility_floor}"],
        check=True,
        timeout=60,
    )
    return root


def _plan_outputs(key: str, root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_OUTPUT"}
    done = subprocess.run(
        [
            sys.executable,
            str(COMPAT_MATRIX_SCRIPT),
            "--package",
            key,
            "--root",
            str(root),
            "github-output",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return dict(line.split("=", 1) for line in done.stdout.splitlines())


def _render_needs(text: str, outputs: dict[str, dict[str, str]]) -> str:
    """``${{ needs.<job>.outputs.<name> }}`` replaced by the plan's outputs."""
    return re.sub(
        r"\$\{\{\s*needs\.([\w-]+)\.outputs\.([\w-]+)\s*\}\}",
        lambda m: outputs[m[1]][m[2]],
        text,
    )


def _armed_floor_argv(wf: dict[str, Any], root: Path) -> dict[str, list[str]]:
    """The armed facility floor lane's install and assert-installed argv, as the
    plans of ``root`` render them; fails when the plan would stand it down."""
    outputs = {key: _plan_outputs(key, root) for key in ("facility", "connectors")}
    plans = {_plan_job(key): outputs[key] for key in outputs}
    job = _jobs(wf)[_floor_job("facility")]
    assert job["steps"][1]["if"] == _floor_armed("facility")
    assert plans[_plan_job("facility")]["floor-applicable"] == "true", "the plan stands it down"
    env = {name: _render_needs(value, plans) for name, value in job["env"].items()}
    expand = lambda text: [os.path.expandvars(a) for a in shlex.split(text)]  # noqa: E731
    with mock.patch.dict(os.environ, env):
        install = expand(_floor_install(wf, "facility").splitlines()[-1])
        asserted = expand(_floor_step(wf, "facility", "Hold the lane to the floor")["run"])
    return {"install": install, "assert": asserted}


def test_the_armed_facility_floor_lane_selects_the_floor_wheel(
    workflow: dict[str, Any], tmp_path: Path
) -> None:
    """Against a tree that declares a facility floor, the plan arms the lane and
    its steps install and hold exactly that facility release, from the index,
    with the connectors floor."""
    argv = _armed_floor_argv(workflow, _scratch_floor_root(tmp_path, "2026.12.0"))
    install = argv["install"]
    assert install[:3] == ["uv", "pip", "install"]
    assert "osprey-facility==2026.12.0" in install
    assert "osprey-connectors==2026.11.15" in install
    assert not [a for a in install if "packages/osprey-facility" in a]
    assert argv["assert"][-2:] == ["--version", "2026.12.0"]
    assert "--module" in argv["assert"] and "osprey_facility" in argv["assert"]


def test_the_armed_facility_floor_lane__mutation_installs_head_facility(
    tmp_path: Path,
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _floor_step(mutated, "facility", "Install the framework with the floor")
    step["run"] = step["run"].replace('"osprey-facility==$FLOOR"', "-e ./packages/osprey-facility")
    with pytest.raises(AssertionError):
        test_the_armed_facility_floor_lane_selects_the_floor_wheel(mutated, tmp_path)


#: Runs ``argv[2]`` as ``__main__`` with ``argv[1]`` first on ``sys.path``.
_ON_PATH = (
    "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
    "sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name='__main__')"
)


@pytest.fixture(scope="module")
def head_facility_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """HEAD osprey_facility installed non-editable: its wheel, unpacked."""
    out = tmp_path_factory.mktemp("facility-wheel")
    subprocess.run(
        ["uv", "build", "--package", "osprey-facility", "--wheel", "--out-dir", str(out / "dist")],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        timeout=600,
    )
    (wheel,) = (out / "dist").glob("osprey_facility-*.whl")
    site = out / "site"
    with __import__("zipfile").ZipFile(wheel) as archive:
        archive.extractall(site)
    return site


# Every hatch-vcs wheel build of the checkout writes its src/*/_version.py.
@pytest.mark.xdist_group("real-checkout-wheel")
def test_the_armed_facility_floor_scan_passes_over_the_real_trees(
    workflow: dict[str, Any], head_facility_wheel: Path
) -> None:
    """The armed scan command over the real floor-consumer trees, HEAD facility
    as the stand-in floor, exits 0; a tree with no osprey_facility import site
    would exit 2."""
    argv = shlex.split(_floor_scan(workflow, "facility"))
    assert argv[1] == "-I"
    # `-I` ignores PYTHONPATH, so the unpacked wheel goes in by an explicit path.
    argv[:2] = [sys.executable, "-c", _ON_PATH, str(head_facility_wheel)]
    done = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr


# Every hatch-vcs wheel build of the checkout writes its src/*/_version.py.
@pytest.mark.xdist_group("real-checkout-wheel")
def test_the_facility_floor_suite_collects_with_the_facility_installed(
    head_facility_wheel: Path,
) -> None:
    """The named suite collects with HEAD facility from an installed wheel, not
    the workspace tree, ahead of the editable install."""
    env = {**outer_run_free_env(), "PYTHONPATH": str(head_facility_wheel)}
    probe = subprocess.run(
        [sys.executable, "-c", "import osprey_facility; print(osprey_facility.__file__)"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=True,
    )
    assert probe.stdout.strip().startswith(str(head_facility_wheel)), probe.stdout
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            *FACILITY_FLOOR_SUITE,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    assert " tests collected" in done.stdout or "tests collected" in done.stdout


# -- the nightly ---------------------------------------------------------------


@pytest.mark.parametrize("key", COMPAT_STREAMS)
def test_the_nightly_dispatch_names_a_release_and_the_connectors(
    nightly: dict[str, Any], key: str
) -> None:
    inputs = _on(nightly)["workflow_dispatch"]["inputs"]
    assert inputs["framework"]["default"] == ""
    assert inputs["connectors"]["default"] == "head"
    assert nightly["env"]["CONNECTORS"] == "${{ inputs.connectors || 'head' }}"
    plan = _jobs(nightly)[_nightly_plan_job(key)]["steps"][-1]
    assert plan["env"] == {"DISPATCHED": "${{ inputs.framework }}"}
    assert plan["run"] == (
        f'python3 scripts/ci/compat_matrix.py --package {key} github-output --framework "$DISPATCHED"'
    )


def test_the_nightly_runs_lane_a_for_every_compat_stream(nightly: dict[str, Any]) -> None:
    """One plan and one Lane A per stream, and nothing else."""
    jobs = set(_jobs(nightly))
    for key in COMPAT_STREAMS:
        assert {_nightly_plan_job(key), _compat_job(key)} <= jobs, key
    assert jobs - {NIGHTLY_REPORT_JOB} == set(NIGHTLY_LANE_JOBS) | set(NIGHTLY_PLAN_OF.values())


@pytest.mark.parametrize("job", NIGHTLY_LANE_JOBS)
def test_the_nightly_lanes_stand_down_only_on_the_empty_cell(
    nightly: dict[str, Any], job: str
) -> None:
    jobs = _jobs(nightly)
    assert "if" not in jobs[job], job
    assert jobs[job]["needs"] == NIGHTLY_PLAN_OF[job]
    assert jobs[job]["strategy"]["matrix"] == (
        f"${{{{ fromJSON(needs.{NIGHTLY_PLAN_OF[job]}.outputs.matrix) }}}}"
    )
    assert _stand_down_problems(nightly, job, COMPAT_LISTED, COMPAT_UNLISTED) == []


def test_the_nightly_lanes_stand_down__mutation_ungates_a_step() -> None:
    mutated = _load_nightly()
    _jobs(mutated)["connectors-compat"]["steps"][-1].pop("if")
    assert (
        len(_stand_down_problems(mutated, "connectors-compat", COMPAT_LISTED, COMPAT_UNLISTED)) == 1
    )


def _v1_contract_tag() -> str:
    """``V1_CONTRACT_TAG`` as the freeze guard states it, read without importing griffe."""
    tree = ast.parse(V1_FREEZE_SCRIPT.read_text(encoding="utf-8"))
    (value,) = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and any(isinstance(t, ast.Name) and t.id == "V1_CONTRACT_TAG" for t in node.targets)
    ]
    return value


def _contract_lane_problems(wf: dict[str, Any]) -> list[str]:
    """Why the contract lane is not the V1 tag's contract_v1, unchanged, on the
    connectors built at HEAD with no framework beside them, on every run."""
    job = _jobs(wf)[CONTRACT_JOB]
    lane = _compat_lane("connectors")
    runs = _runs(wf, CONTRACT_JOB)
    tag_checkouts = [
        step["with"]
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@") and "ref" in step["with"]
    ]
    expected = {
        "the lane is always on": "if" not in job
        and all("if" not in step for step in job["steps"][:-1]),
        "the merge gate reads it": CONTRACT_JOB in _jobs(wf)[GATE_JOB]["needs"],
        "CONTRACT_TAG is the freeze's V1_CONTRACT_TAG": job["env"]["CONTRACT_TAG"]
        == _v1_contract_tag(),
        "the tag is checked out into CONTRACT_DIR": tag_checkouts
        == [
            {
                "ref": "${{ env.CONTRACT_TAG }}",
                "path": job["env"]["CONTRACT_DIR"],
                "persist-credentials": False,
            }
        ],
        "HEAD's connectors go into the tag's environment": f"{lane} install-contract "
        '--contract-dir "$CONTRACT_DIR" --under-test head' in runs,
        "only the connectors are held to site-packages": f'{lane} pytest --python "$CONTRACT_DIR/'
        '.venv/bin/python" --cwd "$CONTRACT_DIR" --installed osprey_connectors -- ' in runs,
        "the suite is the tag's contract_v1": "-c packages/osprey-connectors/pyproject.toml "
        "packages/osprey-connectors/tests/osprey_connectors_tests/contract_v1 " in runs,
        "no framework is installed": "--framework" not in runs,
    }
    return [what for what, holds in expected.items() if not holds]


def test_the_contract_lane_runs_the_v1_tags_contract_on_the_head_connectors(
    workflow: dict[str, Any],
) -> None:
    assert _contract_lane_problems(workflow) == []


@pytest.mark.parametrize(
    ("mutate", "problem"),
    [
        pytest.param(
            lambda job, _wf: job["env"].update(CONTRACT_TAG="osprey-connectors-v2026.11.1"),
            "CONTRACT_TAG is the freeze's V1_CONTRACT_TAG",
            id="another-tag",
        ),
        pytest.param(
            lambda job, _wf: job.update({"if": "github.event_name == 'push'"}),
            "the lane is always on",
            id="gated",
        ),
        pytest.param(
            lambda _job, wf: _jobs(wf)[GATE_JOB]["needs"].remove(CONTRACT_JOB),
            "the merge gate reads it",
            id="ungated",
        ),
    ],
)
def test_the_contract_lane__mutation(mutate: Any, problem: str) -> None:
    mutated = _load_workflow()
    mutate(_jobs(mutated)[CONTRACT_JOB], mutated)
    assert _contract_lane_problems(mutated) == [problem]


def test_only_the_report_job_may_write_issues(nightly: dict[str, Any]) -> None:
    assert nightly["permissions"] == {"contents": "read"}
    jobs = _jobs(nightly)
    for name, job in jobs.items():
        if name != NIGHTLY_REPORT_JOB:
            assert "issues" not in json.dumps(job.get("permissions", {})), name
            assert "gh issue" not in json.dumps(job), name
    assert jobs[NIGHTLY_REPORT_JOB]["permissions"] == {"actions": "read", "issues": "write"}


def test_the_report_job_files_for_a_failed_scheduled_run(nightly: dict[str, Any]) -> None:
    """Every other job is needed, each plan's failure included, and a dispatched
    dry run files nothing."""
    report = _jobs(nightly)[NIGHTLY_REPORT_JOB]
    assert set(report["needs"]) == set(_jobs(nightly)) - {NIGHTLY_REPORT_JOB}
    assert report["if"] == "failure() && github.event_name == 'schedule'"
    assert all("uses" not in step for step in report["steps"]), "the report job checks nothing out"


def test_every_nightly_checkout_drops_its_credentials(nightly: dict[str, Any]) -> None:
    checkouts = [
        (name, step)
        for name, job in _jobs(nightly).items()
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    # Each plan and Lane A one.
    assert len(checkouts) == 2 * len(COMPAT_STREAMS)
    for name, step in checkouts:
        assert step["with"]["persist-credentials"] is False, (name, step.get("name"))


# ---------------------------------------------------------------------------
# The CANOPY contract job
# ---------------------------------------------------------------------------
#
# One job installs CANOPY and PyDMConverter at the commits the package
# declares and runs the check command's canopy-contract check against them. It
# always starts and decides inside itself whether the change needs the proof,
# so its result is `success` or `failure` and never `skipped`: the gate reads
# it as an always-on job, and a change into an integration base cannot merge
# on a job that did not run the contract.

CANOPY_CONTRACT_JOB = "canopy-contract"
_COMMIT_LITERAL_RE = re.compile(r"\b[0-9a-f]{40}\b")
#: The install step's requirement for each distribution, the environment
#: variable that carries its commit from the `pin` step's output, and the one
#: that carries its local clone from the `fetch` step's output.
CANOPY_CONTRACT_INSTALLS = {
    "canopy": ('"canopy[mcp,convert] @ git+file://', "CANOPY_COMMIT", "canopy", "CANOPY_CLONE"),
    "PyDMConverter": ('"PyDMConverter @ git+file://', "PYDM_COMMIT", "pydm", "PYDM_CLONE"),
}
#: The one step that holds the read credential beside the check that it is set.
CANOPY_CONTRACT_FETCH_STEP = "fetch"
#: A git command that is handed the credential helper for its own duration.
_CANOPY_CREDENTIALED_GIT_RE = re.compile(
    r'GIT_ASKPASS="\$askpass" GIT_TERMINAL_PROMPT=0 git (?:clone|-C "\$1" fetch) '
)
#: A write to the configuration every git command of the runner reads. A
#: ``--get`` form reads it.
_GIT_SHARED_CONFIG_RE = re.compile(r"\bgit\s+config\s+--(?:global|system)\b(?!\s+--get)")
_CREDENTIAL_IN_URL_RE = re.compile(r"https?://[^\s/\"']*@")
_BUILD_TOOL_RE = re.compile(r"\b(?:uv|uvx|pip|pip3|python|python3|pytest|npm|make)\b")


def _canopy_step(wf: dict[str, Any], step_id: str) -> dict[str, Any]:
    for step in _jobs(wf)[CANOPY_CONTRACT_JOB]["steps"]:
        if step.get("id") == step_id:
            return step
    raise AssertionError(f"job '{CANOPY_CONTRACT_JOB}' has no step with id '{step_id}'")


def _canopy_run_blocks(wf: dict[str, Any]) -> list[str]:
    return [str(s["run"]) for s in _jobs(wf)[CANOPY_CONTRACT_JOB]["steps"] if "run" in s]


def _canopy_git_configuration_writes(wf: dict[str, Any]) -> list[str]:
    """Each line of the job that writes git's global or system configuration."""
    return [
        line.strip()
        for run in _canopy_run_blocks(wf)
        for line in run.splitlines()
        if _GIT_SHARED_CONFIG_RE.search(line)
    ]


def test_canopy_contract_job_exists(workflow: dict[str, Any]) -> None:
    assert CANOPY_CONTRACT_JOB in _jobs(workflow)


def _outside_the_contract(members: Iterator[str], paths: tuple[str, ...]) -> list[str]:
    """The *members* (paths under ``tests/``) no directory in *paths* holds."""
    return sorted(m for m in members if not any(f"tests/{m}".startswith(f"{p}/") for p in paths))


def test_every_canopy_marked_module_is_in_the_contract_job() -> None:
    """The unit lane deselects ``canopy``; a marked module the contract does not run, no lane runs."""
    from tests._canopy_contract import contract_members

    members = contract_members(REPO_ROOT / "tests")
    assert members
    assert _outside_the_contract(iter(members), canopy_checks.CONTRACT_TESTS) == []


def test_every_canopy_marked_module_is_in_the_contract_job__mutation_drops_a_directory() -> None:
    from tests._canopy_contract import contract_members

    members = contract_members(REPO_ROOT / "tests")
    assert _outside_the_contract(iter(members), canopy_checks.CONTRACT_TESTS[:1])


def test_canopy_contract_job_exists__mutation_drops_job() -> None:
    mutated = _load_workflow()
    del mutated["jobs"][CANOPY_CONTRACT_JOB]
    with pytest.raises(AssertionError):
        test_canopy_contract_job_exists(mutated)


def test_gate_reads_canopy_contract_as_always_on(workflow: dict[str, Any]) -> None:
    """The lane ends `success` when the change does not need it, so `skipped`
    is never a legitimate result. The gate passes a skip, so the job must not
    be able to skip: no job-level `if:` and nothing it needs."""
    assert _gate_checks_lane(workflow, CANOPY_CONTRACT_JOB)
    job = _jobs(workflow)[CANOPY_CONTRACT_JOB]
    assert "if" not in job, (
        f"'{CANOPY_CONTRACT_JOB}' must carry no job-level `if:`: a skipped job says nothing"
    )
    assert "needs" not in job, f"'{CANOPY_CONTRACT_JOB}' must need nothing that could skip it"


def test_gate_reads_canopy_contract_as_always_on__mutation_needs_a_job() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[CANOPY_CONTRACT_JOB]["needs"] = ["test"]
    with pytest.raises(AssertionError, match="need nothing"):
        test_gate_reads_canopy_contract_as_always_on(mutated)


def test_gate_reads_canopy_contract_as_always_on__mutation_adds_a_job_level_if() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[CANOPY_CONTRACT_JOB]["if"] = "github.event_name == 'pull_request'"
    with pytest.raises(AssertionError, match="job-level"):
        test_gate_reads_canopy_contract_as_always_on(mutated)


def test_canopy_contract_installs_at_the_package_pin(workflow: dict[str, Any]) -> None:
    """Both distributions install at the commits the `pin` step read from the
    package. A commit written into the workflow is a second declaration that
    goes stale the first time the package's moves."""
    step = _canopy_step(workflow, "install")
    fetch = _canopy_step(workflow, CANOPY_CONTRACT_FETCH_STEP)
    for distribution, (requirement, variable, output, clone) in CANOPY_CONTRACT_INSTALLS.items():
        for name, holder in (("install", step), ("fetch", fetch)):
            assert holder["env"].get(variable) == f"${{{{ steps.pin.outputs.{output} }}}}", (
                f"the {name} step must take {distribution}'s commit from steps.pin.outputs.{output}"
            )
        assert step["env"].get(clone) == f"${{{{ steps.fetch.outputs.{output} }}}}", (
            f"the install step must take {distribution}'s clone from steps.fetch.outputs.{output}"
        )
        pinned = re.search(
            re.escape(requirement) + r"\$\{" + clone + r"\}@\$\{" + variable + r'\}"', step["run"]
        )
        assert pinned is not None, (
            f'the install step must install {requirement}${{{clone}}}@${{{variable}}}"'
        )
    # `uses:` is out of scope: every external action is pinned by commit on purpose.
    job = dict(_jobs(workflow)[CANOPY_CONTRACT_JOB])
    job["steps"] = [{k: v for k, v in step.items() if k != "uses"} for step in job["steps"]]
    literals = _COMMIT_LITERAL_RE.findall(json.dumps(job))
    assert literals == [], f"'{CANOPY_CONTRACT_JOB}' names a literal commit: {literals}"


@pytest.mark.parametrize("variable", ["CANOPY_COMMIT", "PYDM_COMMIT"])
def test_canopy_contract_installs_at_the_package_pin__mutation_writes_a_literal_commit(
    variable: str,
) -> None:
    mutated = _load_workflow()
    _canopy_step(mutated, "install")["env"][variable] = "1f23d209fcc7d7b87c7ddd6e731d5698135956e3"
    with pytest.raises(AssertionError, match="steps.pin.outputs"):
        test_canopy_contract_installs_at_the_package_pin(mutated)


def test_canopy_contract_installs_at_the_package_pin__mutation_pins_a_commit_in_run() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "install")
    assert "@${CANOPY_COMMIT}" in step["run"]
    step["run"] = step["run"].replace(
        "@${CANOPY_COMMIT}", "@1f23d209fcc7d7b87c7ddd6e731d5698135956e3"
    )
    with pytest.raises(AssertionError):
        test_canopy_contract_installs_at_the_package_pin(mutated)


def test_canopy_contract_installs_at_the_package_pin__mutation_drops_the_extras() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "install")
    assert "canopy[mcp,convert]" in step["run"]
    step["run"] = step["run"].replace("canopy[mcp,convert]", "canopy")
    with pytest.raises(AssertionError, match="must install"):
        test_canopy_contract_installs_at_the_package_pin(mutated)


def test_canopy_contract_installs_at_the_package_pin__mutation_installs_a_branch() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "install")
    step["run"] = step["run"].replace("@${PYDM_COMMIT}", "@main")
    with pytest.raises(AssertionError, match="must install"):
        test_canopy_contract_installs_at_the_package_pin(mutated)


#: The install step's export of uv.lock as constraints, and the file it writes.
_CANOPY_LOCK_EXPORT_RE = re.compile(
    r"uv export --frozen --no-hashes --no-emit-workspace(?P<extras>(?: --extra [\w-]+)+) \\\n"
    r'\s*> "(?P<file>[^"]+)"'
)


def test_canopy_contract_installs_under_the_lock(workflow: dict[str, Any]) -> None:
    """The pair installs with uv.lock's own install set as constraints, so it
    adds the distributions the lock does not hold and moves none it does: the
    contract reports on the versions every other lane tests. The constraints
    are exported after the locked sync, from the lock as written, for the
    extras that sync installed, without the workspace members (installed
    editable, which a constraint cannot name)."""
    install = _canopy_step(workflow, "install")["run"]
    sync = re.search(r"uv sync --locked(?P<extras>(?: --extra [\w-]+)+)\n", install)
    assert sync is not None, "the install step must sync from the lock"
    export = _CANOPY_LOCK_EXPORT_RE.search(install)
    assert export is not None, "the install step must export uv.lock's install set"
    assert export["extras"] == sync["extras"], "the constraints must cover the synced extras"
    constrained = re.search(r'uv pip install -c "' + re.escape(export["file"]) + '"', install)
    assert constrained is not None, "the install must be constrained by the exported lock"
    assert sync.start() < export.start() < constrained.start(), (
        "the sync, the export and the constrained install must run in that order"
    )


def test_canopy_contract_installs_under_the_lock__mutation_drops_the_constraints() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "install")
    assert 'uv pip install -c "$RUNNER_TEMP/lock-constraints.txt" \\\n' in step["run"]
    step["run"] = step["run"].replace('-c "$RUNNER_TEMP/lock-constraints.txt" \\\n', "")
    with pytest.raises(AssertionError, match="constrained by the exported lock"):
        test_canopy_contract_installs_under_the_lock(mutated)


def test_canopy_contract_installs_under_the_lock__mutation_exports_another_extra() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "install")
    step["run"] = step["run"].replace(
        "--no-emit-workspace --extra dev", "--no-emit-workspace --extra docs"
    )
    with pytest.raises(AssertionError, match="synced extras"):
        test_canopy_contract_installs_under_the_lock(mutated)


_PROVEN = {"canopy": "a" * 40, "PyDMConverter": "b" * 40}
_PROVEN_MODULE = REPO_ROOT / "src/osprey/integrations/canopy/proven.py"
_PROVEN_COMMITS_RE = re.compile(r"^PROVEN_COMMITS: dict\[str, str\] = \{\n.*?^\}\n", re.S | re.M)


def _proven_module_declaring(pins: dict[str, str]) -> str:
    """The shipped judgement module's source, with *pins* as its declaration."""
    source, replaced = _PROVEN_COMMITS_RE.subn(
        f"PROVEN_COMMITS: dict[str, str] = {pins!r}\n", _PROVEN_MODULE.read_text(encoding="utf-8")
    )
    assert replaced == 1, f"{_PROVEN_MODULE} declares PROVEN_COMMITS in an unexpected shape"
    return source


def _run_pin_step(
    wf: dict[str, Any], root: Path, tmp_path: Path
) -> tuple[subprocess.CompletedProcess[str], str]:
    """Run the `pin` step's shell from *root*, as the runner does before any install."""
    output = tmp_path / "github_output"
    output.write_text("", encoding="utf-8")
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", _canopy_step(wf, "pin")["run"]],
        capture_output=True,
        text=True,
        cwd=root,
        env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "GITHUB_OUTPUT": str(output)},
        check=False,
    )
    return done, output.read_text(encoding="utf-8")


def _checkout_declaring(tmp_path: Path, pins: dict[str, str]) -> Path:
    """A checkout holding only the judgement module, declaring *pins*."""
    root = tmp_path / "checkout"
    module = root / _PROVEN_MODULE.relative_to(REPO_ROOT)
    module.parent.mkdir(parents=True)
    module.write_text(_proven_module_declaring(pins), encoding="utf-8")
    return root


def test_canopy_contract_pin_reads_the_module_with_the_runner_python(
    workflow: dict[str, Any], tmp_path: Path
) -> None:
    """The pins come from running the stdlib-only module by path with the
    runner's own python3: nothing is installed yet, and no build tool runs."""
    step = _canopy_step(workflow, "pin")
    assert "python3 src/osprey/integrations/canopy/proven.py --pins" in step["run"]
    tools = set(_BUILD_TOOL_RE.findall(step["run"]))
    assert tools == {"python3"}, f"the pin step must run python3 alone, not {sorted(tools)}"
    done, output = _run_pin_step(workflow, _checkout_declaring(tmp_path, _PROVEN), tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert output.splitlines() == [
        f"canopy={_PROVEN['canopy']}",
        f"pydm={_PROVEN['PyDMConverter']}",
    ]


def test_canopy_contract_pin_reads_this_checkouts_pins(
    workflow: dict[str, Any], tmp_path: Path
) -> None:
    """Run against this checkout's own module, copied so the step's scratch
    file lands outside the repository."""
    from osprey.integrations.canopy.proven import PROVEN_COMMITS

    root = tmp_path / "checkout"
    module = root / _PROVEN_MODULE.relative_to(REPO_ROOT)
    module.parent.mkdir(parents=True)
    module.write_bytes(_PROVEN_MODULE.read_bytes())
    done, output = _run_pin_step(workflow, root, tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert output.splitlines() == [
        f"canopy={PROVEN_COMMITS['canopy']}",
        f"pydm={PROVEN_COMMITS['PyDMConverter']}",
    ]


@pytest.mark.parametrize(
    "pins",
    [
        {**_PROVEN, "canopy": "a" * 39},
        {**_PROVEN, "PyDMConverter": "B" * 40},
        {**_PROVEN, "canopy": "a" * 40 + " --upload-pack=x"},
        {"canopy": _PROVEN["canopy"]},
    ],
    ids=["short", "upper-case", "trailing-argument", "one-missing"],
)
def test_canopy_contract_pin_refuses_a_value_that_is_not_a_whole_commit(
    workflow: dict[str, Any], tmp_path: Path, pins: dict[str, str]
) -> None:
    """The commit reaches `git fetch` beside the credential, so the workflow's
    own shell checks it is 40 lower-case hex before writing any output."""
    done, output = _run_pin_step(workflow, _checkout_declaring(tmp_path, pins), tmp_path)
    assert done.returncode != 0, "the pin step must refuse a value that is not 40-hex"
    assert output == "", f"the pin step wrote outputs before refusing: {output!r}"


def test_canopy_contract_pin_refuses_a_value_that_is_not_a_whole_commit__mutation_drops_the_validation(
    tmp_path: Path,
) -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "pin")
    step["run"], dropped = re.subn(r"\^\[0-9a-f\]\{40\}\$", ".*", step["run"])
    assert dropped >= 1
    with pytest.raises(AssertionError, match="must refuse"):
        test_canopy_contract_pin_refuses_a_value_that_is_not_a_whole_commit(
            mutated, tmp_path, {**_PROVEN, "canopy": "a" * 39}
        )


def test_canopy_contract_token_reaches_only_env(workflow: dict[str, Any]) -> None:
    """A secret interpolated into `run:` is written into the script file the
    runner executes; through `env:` it stays a shell variable."""
    leaking = [run for run in _canopy_run_blocks(workflow) if "${{ secrets." in run]
    assert leaking == [], f"'{CANOPY_CONTRACT_JOB}' interpolates a secret into run: {leaking}"
    for step_id in ("credential", CANOPY_CONTRACT_FETCH_STEP):
        assert _canopy_step(workflow, step_id)["env"].get("TOKEN") == (
            "${{ secrets.CANOPY_READ_TOKEN }}"
        ), f"the {step_id} step must take the read credential through env: TOKEN"


def test_canopy_contract_token_reaches_only_env__mutation_interpolates_it_into_run() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, CANOPY_CONTRACT_FETCH_STEP)
    assert "${TOKEN}" in step["run"]
    step["run"] = step["run"].replace("${TOKEN}", "${{ secrets.CANOPY_READ_TOKEN }}")
    with pytest.raises(AssertionError, match="interpolates a secret"):
        test_canopy_contract_token_reaches_only_env(mutated)


def test_canopy_contract_token_reaches_only_env__mutation_drops_the_env_entry() -> None:
    mutated = _load_workflow()
    del _canopy_step(mutated, "credential")["env"]["TOKEN"]
    with pytest.raises(AssertionError, match="through env"):
        test_canopy_contract_token_reaches_only_env(mutated)


def test_canopy_contract_is_never_advisory(workflow: dict[str, Any]) -> None:
    job = _jobs(workflow)[CANOPY_CONTRACT_JOB]
    advisory = [
        scope.get("id") or scope.get("name") or "job"
        for scope in [job, *job["steps"]]
        if "continue-on-error" in scope
    ]
    assert advisory == [], f"'{CANOPY_CONTRACT_JOB}' declares continue-on-error on: {advisory}"


@pytest.mark.parametrize(
    "step_id", [None, "decide", "credential", "pin", "fetch", "install", "contract", "summary"]
)
def test_canopy_contract_is_never_advisory__mutation_adds_continue_on_error(
    step_id: str | None,
) -> None:
    mutated = _load_workflow()
    scope = (
        _jobs(mutated)[CANOPY_CONTRACT_JOB] if step_id is None else _canopy_step(mutated, step_id)
    )
    scope["continue-on-error"] = True
    with pytest.raises(AssertionError, match="continue-on-error"):
        test_canopy_contract_is_never_advisory(mutated)


def _canopy_holds_a_secret(step: dict[str, Any]) -> bool:
    return "secrets." in json.dumps(step)


def test_canopy_contract_credential_never_meets_the_build(workflow: dict[str, Any]) -> None:
    """The read credential and code the change controls never share a step.
    A step that holds a secret runs git alone and hands the credential to the
    clone and the fetch only; the steps that sync, install and test run with
    no secret, from local clones, and after a check that no URL rewrite is in
    git's configuration. Nothing in the job writes that configuration."""
    steps = _jobs(workflow)[CANOPY_CONTRACT_JOB]["steps"]
    mixed = [
        step.get("id") or step.get("name")
        for step in steps
        if _canopy_holds_a_secret(step)
        and ("uses" in step or _BUILD_TOOL_RE.search(str(step.get("run", ""))))
    ]
    assert mixed == [], f"these steps hold a secret and run a build tool or an action: {mixed}"
    holders = [step.get("id") for step in steps if _canopy_holds_a_secret(step)]
    assert holders == ["credential", CANOPY_CONTRACT_FETCH_STEP], (
        f"only the credential check and the fetch may hold a secret, got {holders}"
    )
    order = [step.get("id") for step in steps]
    assert (
        order.index(CANOPY_CONTRACT_FETCH_STEP) < order.index("install") < order.index("contract")
    ), "the fetch must come before the install, and the install before the contract"

    fetch = _canopy_step(workflow, CANOPY_CONTRACT_FETCH_STEP)["run"]
    assert "git clone" in fetch, "the fetch step must clone the repositories"
    credentialed = [line.strip() for line in fetch.splitlines() if "GIT_ASKPASS" in line]
    beyond = [line for line in credentialed if not _CANOPY_CREDENTIALED_GIT_RE.match(line)]
    assert credentialed and beyond == [], (
        f"the fetch step must name the credential helper on its clone and fetch alone: {beyond}"
    )
    written = _canopy_git_configuration_writes(workflow)
    assert written == [], f"'{CANOPY_CONTRACT_JOB}' writes git's shared configuration: {written}"
    in_urls = [run for run in _canopy_run_blocks(workflow) if _CREDENTIAL_IN_URL_RE.search(run)]
    assert in_urls == [], f"'{CANOPY_CONTRACT_JOB}' writes a credential into a URL: {in_urls}"

    install = _canopy_step(workflow, "install")["run"]
    guard = install.find("git config --global --get-regexp")
    assert 0 <= guard < install.index("uv sync"), (
        "the install step must refuse a leftover URL rewrite before it runs uv"
    )
    assert "https://" not in install, "the install step must install from the local clones only"

    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout.get("with", {}).get("persist-credentials") is False, (
        "the checkout must persist no credentials: later steps run the change's code"
    )


def test_canopy_contract_credential_never_meets_the_build__mutation_token_in_install() -> None:
    mutated = _load_workflow()
    _canopy_step(mutated, "install")["env"]["TOKEN"] = "${{ secrets.CANOPY_READ_TOKEN }}"
    with pytest.raises(AssertionError, match="hold a secret and run a build tool"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


@pytest.mark.parametrize("command", ["uv sync --extra dev", "pip install .", "python3 setup.py"])
def test_canopy_contract_credential_never_meets_the_build__mutation_build_in_fetch(
    command: str,
) -> None:
    mutated = _load_workflow()
    _canopy_step(mutated, CANOPY_CONTRACT_FETCH_STEP)["run"] += f"{command}\n"
    with pytest.raises(AssertionError, match="hold a secret and run a build tool"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


def test_canopy_contract_credential_never_meets_the_build__mutation_secret_in_contract() -> None:
    mutated = _load_workflow()
    _canopy_step(mutated, "contract").setdefault("env", {})["GH_TOKEN"] = "${{ secrets.X }}"
    with pytest.raises(AssertionError, match="hold a secret and run a build tool"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


@pytest.mark.parametrize(
    "line",
    [
        'git config --global url."https://x-access-token:${TOKEN}@github.com/".insteadOf x',
        'git config --global http.https://github.com/.extraheader "AUTHORIZATION: basic $auth"',
        "git config --system credential.helper store",
    ],
)
def test_canopy_contract_credential_never_meets_the_build__mutation_writes_git_configuration(
    line: str,
) -> None:
    """A credential in the runner's shared git configuration reaches every
    later git command of the job, the build's included."""
    mutated = _load_workflow()
    step = _canopy_step(mutated, CANOPY_CONTRACT_FETCH_STEP)
    step["run"] = step["run"].replace("fetch_at() {", f"{line}\nfetch_at() {{", 1)
    assert line in step["run"], "the fetch step moved; this mutation is stale"
    with pytest.raises(AssertionError, match="writes git's shared configuration"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


def test_canopy_contract_credential_never_meets_the_build__mutation_exports_the_helper() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, CANOPY_CONTRACT_FETCH_STEP)
    step["run"] = step["run"].replace(
        "fetch_at() {", 'export GIT_ASKPASS="$askpass"\nfetch_at() {', 1
    )
    with pytest.raises(AssertionError, match="on its clone and fetch alone"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


def test_canopy_contract_credential_never_meets_the_build__mutation_credential_in_the_url() -> None:
    """A clone from a URL that carries the credential stores it as the remote."""
    mutated = _load_workflow()
    step = _canopy_step(mutated, CANOPY_CONTRACT_FETCH_STEP)
    original = step["run"]
    step["run"] = original.replace(
        '"https://github.com/$2"', '"https://x-access-token:${TOKEN}@github.com/$2"'
    )
    assert step["run"] != original, "the clone URL moved; this mutation is stale"
    with pytest.raises(AssertionError, match="writes a credential into a URL"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


def _canopy_askpass_answer(tmp_path: Path, prompt: str, *, credential: str) -> str:
    """What the fetch step's helper answers git's *prompt*, built by the step's own lines."""
    fetch = _canopy_step(_load_workflow(), CANOPY_CONTRACT_FETCH_STEP)["run"]
    setup = fetch.split("fetch_at() {", 1)[0]
    assert "askpass=" in setup, "the fetch step no longer builds its helper before the clones"
    built = subprocess.run(
        ["bash", "-c", setup],
        env={"PATH": "/usr/bin:/bin", "RUNNER_TEMP": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    (helper,) = list(tmp_path.iterdir())
    assert credential not in helper.read_text(encoding="utf-8"), (
        "the helper file holds the credential"
    )
    answered = subprocess.run(
        [str(helper), prompt],
        env={"PATH": "/usr/bin:/bin", "TOKEN": credential},
        capture_output=True,
        text=True,
    )
    assert answered.returncode == 0, answered.stderr
    return answered.stdout


def test_canopy_contract_helper_answers_git_from_the_environment(tmp_path: Path) -> None:
    """Git asks the helper for a user name and then for a password; the
    credential is the password, read from the environment when git asks."""
    credential = "-n not%sa\\real token"
    user = _canopy_askpass_answer(
        tmp_path, "Username for 'https://github.com': ", credential=credential
    )
    assert user == "x-access-token\n"
    answer = _canopy_askpass_answer(
        tmp_path, "Password for 'https://x-access-token@github.com': ", credential=credential
    )
    assert answer == credential + "\n"


def test_canopy_contract_credential_never_meets_the_build__mutation_drops_the_guard() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "install")
    assert step["run"].count("--get-regexp") == 1
    step["run"] = step["run"].replace("--get-regexp", "--get")
    with pytest.raises(AssertionError, match="leftover URL rewrite"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


def test_canopy_contract_credential_never_meets_the_build__mutation_installs_from_remote() -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "install")
    step["run"] += 'uv pip install "x @ git+https://github.com/o/x"\n'
    with pytest.raises(AssertionError, match="local clones only"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


@pytest.mark.parametrize("value", [True, None])
def test_canopy_contract_credential_never_meets_the_build__mutation_checkout_persists(
    value: bool | None,
) -> None:
    mutated = _load_workflow()
    steps = _jobs(mutated)[CANOPY_CONTRACT_JOB]["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    if value is None:
        del checkout["with"]["persist-credentials"]
    else:
        checkout["with"]["persist-credentials"] = value
    with pytest.raises(AssertionError, match="persist no credentials"):
        test_canopy_contract_credential_never_meets_the_build(mutated)


def test_canopy_contract_keeps_its_sources_out_of_the_cache(workflow: dict[str, Any]) -> None:
    """The Actions cache is shared with every other workflow run of the
    repository; a CANOPY source tree or wheel saved there outlives the job
    that was allowed to read it."""
    steps = _jobs(workflow)[CANOPY_CONTRACT_JOB]["steps"]
    setups = [s for s in steps if str(s.get("uses", "")).startswith(SETUP_UV_ACTION)]
    assert len(setups) == 1, f"expected one setup-uv step, got {len(setups)}"
    assert setups[0].get("with", {}).get("enable-cache") is False, (
        f"'{CANOPY_CONTRACT_JOB}' must run setup-uv with enable-cache: false"
    )
    caching = [s["uses"] for s in steps if str(s.get("uses", "")).startswith("actions/cache")]
    assert caching == [], f"'{CANOPY_CONTRACT_JOB}' must save no cache, got {caching}"


@pytest.mark.parametrize("value", [True, "auto", None])
def test_canopy_contract_keeps_its_sources_out_of_the_cache__mutation_enables_it(
    value: bool | str | None,
) -> None:
    mutated = _load_workflow()
    steps = _jobs(mutated)[CANOPY_CONTRACT_JOB]["steps"]
    setup = next(s for s in steps if str(s.get("uses", "")).startswith(SETUP_UV_ACTION))
    if value is None:
        del setup["with"]["enable-cache"]
    else:
        setup["with"]["enable-cache"] = value
    with pytest.raises(AssertionError, match="enable-cache: false"):
        test_canopy_contract_keeps_its_sources_out_of_the_cache(mutated)


def test_canopy_contract_keeps_its_sources_out_of_the_cache__mutation_adds_a_cache_step() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[CANOPY_CONTRACT_JOB]["steps"].append({"uses": "actions/cache@v4"})
    with pytest.raises(AssertionError, match="must save no cache"):
        test_canopy_contract_keeps_its_sources_out_of_the_cache(mutated)


def _canopy_decision(
    wf: dict[str, Any], tmp_path: Path, event: str, head_repo: str = "als-apg/osprey"
) -> tuple[int, str]:
    """Run the decide step for *event*; its exit status and output.

    A pull request comes from *head_repo*; the workflow runs in ``als-apg/osprey``.
    """
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin",
        "EVENT_NAME": event,
        "HEAD_REPO": head_repo if event == "pull_request" else "",
        "REPO": "als-apg/osprey",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    done = subprocess.run(
        ["bash", "-c", _canopy_step(wf, "decide")["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode, output.read_text(encoding="utf-8")


#: The bases the workflow's triggers admit: every one is an integration base.
CANOPY_INTEGRATION_BASES = {"pull_request": ["main", "epic/**"], "push": ["main"]}


def test_canopy_contract_runs_on_every_change_into_an_integration_base(
    workflow: dict[str, Any], tmp_path: Path
) -> None:
    """The triggers admit only integration bases, so a same-repository pull
    request, a push and a dispatch each run the contract whatever they touch."""
    triggers = workflow[True]
    for event, bases in CANOPY_INTEGRATION_BASES.items():
        assert triggers[event]["branches"] == bases, (
            f"the {event} trigger admits {triggers[event]['branches']}, not the integration "
            f"bases {bases}; the decide step no longer reads the base"
        )
    for event in ("pull_request", "push", "workflow_dispatch"):
        assert _canopy_decision(workflow, tmp_path, event) == (0, "run=true\n"), (
            f"the decide step must run the contract for a {event}"
        )


def test_canopy_contract_runs_on_every_change__mutation_widens_the_trigger(
    tmp_path: Path,
) -> None:
    mutated = _load_workflow()
    mutated[True]["push"]["branches"].append("release/**")
    with pytest.raises(AssertionError, match="integration bases"):
        test_canopy_contract_runs_on_every_change_into_an_integration_base(mutated, tmp_path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"$EVENT_NAME" == "pull_request" && ', ""),
        ("run=true\n", "run=false\n"),
    ],
)
def test_canopy_contract_runs_on_every_change_into_an_integration_base__mutation(
    tmp_path: Path, old: str, new: str
) -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "decide")
    assert step["run"].count(old) == 1, f"{old!r} moved — mutation is stale"
    step["run"] = step["run"].replace(old, new)
    with pytest.raises(AssertionError):
        test_canopy_contract_runs_on_every_change_into_an_integration_base(mutated, tmp_path)


def test_canopy_contract_skips_a_fork_pull_request_and_says_so(
    workflow: dict[str, Any], tmp_path: Path
) -> None:
    """A pull request from a fork gets no secrets, so the credential step would
    fail it closed whatever it changes. The decide step skips the contract
    there with a summary line; a same-repository pull request still runs it."""
    assert _canopy_decision(workflow, tmp_path, "pull_request", "someone/osprey") == (
        0,
        "run=false\n",
    )
    summary = (tmp_path / "summary").read_text(encoding="utf-8")
    assert summary.startswith("CANOPY contract not run: a pull request from a fork"), summary
    assert _canopy_decision(workflow, tmp_path, "pull_request") == (0, "run=true\n")


def test_canopy_contract_skips_a_fork_pull_request_and_says_so__mutation_drops_the_check(
    tmp_path: Path,
) -> None:
    mutated = _load_workflow()
    step = _canopy_step(mutated, "decide")
    old = '"$HEAD_REPO" != "$REPO"'
    assert step["run"].count(old) == 1, f"{old!r} moved — mutation is stale"
    step["run"] = step["run"].replace(old, "false")
    with pytest.raises(AssertionError):
        test_canopy_contract_skips_a_fork_pull_request_and_says_so(mutated, tmp_path)


def test_canopy_contract_runs_the_check_under_pipefail(raw_workflow: dict[str, Any]) -> None:
    """The contract has one spelling, the check command's; the tee into the
    log must not swallow its exit status. Read as written: the call, not what
    it resolves to."""
    step = _canopy_step(raw_workflow, "contract")
    call = _check_calls(step)
    assert call == [["run", "canopy-contract"]], (
        f"the contract step must call {CHECK_SCRIPT} run canopy-contract; got {call}"
    )
    assert _resolved(call[0]), "the contract step's call resolves to no command"
    lines = _uncommented_lines(step["run"])
    calling = next(i for i, line in enumerate(lines) if CHECK_SCRIPT in line)
    assert "set -o pipefail" in "\n".join(lines[:calling]) or lines[calling].startswith(
        "set -o pipefail;"
    ), "the contract step must set pipefail before the piped call"
    assert "| tee canopy-contract.log" in lines[calling], "the contract step must tee its log"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("set -o pipefail\n", ""),
        ("run canopy-contract", "run pytest"),
        ("run canopy-contract 2>&1", "run canopy-contract -- -k smoke 2>&1"),
    ],
)
def test_canopy_contract_runs_the_check_under_pipefail__mutation(old: str, new: str) -> None:
    mutated = _load_raw_workflow()
    step = _canopy_step(mutated, "contract")
    assert step["run"].count(old) == 1, f"{old!r} moved — mutation is stale"
    step["run"] = step["run"].replace(old, new)
    with pytest.raises((AssertionError, check_set.Refused)):
        test_canopy_contract_runs_the_check_under_pipefail(mutated)


def _canopy_summary(wf: dict[str, Any], tmp_path: Path, log: str) -> str:
    """What the summary step writes to the run summary, after a run that logged *log*."""
    (tmp_path / "canopy-contract.log").write_text(log, encoding="utf-8")
    summary = tmp_path / "summary"
    summary.write_text("", encoding="utf-8")
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", _canopy_step(wf, "summary")["run"]],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "GITHUB_STEP_SUMMARY": str(summary)},
        check=True,
    )
    return summary.read_text(encoding="utf-8")


def test_canopy_contract_summary_is_the_checks_verdict(
    workflow: dict[str, Any], tmp_path: Path
) -> None:
    """The run summary carries the check's last line verbatim, which names
    the commits and the platform the contract ran on, passed or failed."""
    verdict = (
        "check: clean; CANOPY contract proven against canopy x, PyDMConverter y on Linux x86_64"
    )
    log = f"check: canopy-contract: uv run ...\ntests ran\ncheck: canopy-contract: ran\n{verdict}\n"
    assert _canopy_summary(workflow, tmp_path, log) == f"{verdict}\n"
    condition = _canopy_step(workflow, "summary")["if"]
    assert "always()" in condition and "steps.contract.outcome == 'failure'" in condition, (
        "the summary step must also name the pair of a failed run"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("run", 'echo "proven against CANOPY" >> "$GITHUB_STEP_SUMMARY"'),
        ("run", 'grep "^check: " canopy-contract.log | head -n 1 >> "$GITHUB_STEP_SUMMARY"'),
        ("if", "steps.contract.outcome == 'success'"),
    ],
)
def test_canopy_contract_summary_is_the_checks_verdict__mutation(
    tmp_path: Path, field: str, value: str
) -> None:
    mutated = _load_workflow()
    _canopy_step(mutated, "summary")[field] = value
    with pytest.raises(AssertionError):
        test_canopy_contract_summary_is_the_checks_verdict(mutated, tmp_path)


# ---------------------------------------------------------------------------
# One check set: the caller jobs run scripts/check.py and spell no check
# ---------------------------------------------------------------------------
#
# A check is declared once, in scripts/check.py, and CI is one of its callers.
# Three statements keep that true, each read from ci.yml as written: no step of
# a caller job spells a check, every check of the full tier is called by one,
# and every job the roll-up gate requires is a caller or a lane the declaration
# names.

#: A `run:` of a caller job that prepares the job or reports on it, and judges
#: nothing.
_SETUP_RUN_RES = (
    re.compile(r"uv sync --locked(?: --extra [\w-]+)*"),
    re.compile(r"npm ci"),
    re.compile(r'gh run cancel "\$GITHUB_RUN_ID" --repo "\$GITHUB_REPOSITORY"'),
    re.compile(r'echo "value=true" >> "\$GITHUB_OUTPUT"'),
    re.compile(r"sudo apt-get update && sudo apt-get install -y --no-install-recommends [\w -]+"),
    re.compile(
        r"python3 scripts/ci/diag_summary\.py ci-diag >> \"\$GITHUB_STEP_SUMMARY\" \|\| true"
    ),
    re.compile(
        r'curl -sSfL -o "\$RUNNER_TEMP/gitleaks\.tar\.gz" '
        r'"https://github\.com/gitleaks/gitleaks/releases/download/v\$\{GITLEAKS_VERSION\}/'
        r'gitleaks_\$\{GITLEAKS_VERSION\}_linux_x64\.tar\.gz"\n'
        r'echo "\$\{GITLEAKS_SHA256\}  \$RUNNER_TEMP/gitleaks\.tar\.gz" \| sha256sum -c -\n'
        r'sudo tar -C /usr/local/bin -xzf "\$RUNNER_TEMP/gitleaks\.tar\.gz" gitleaks'
    ),
)
#: The steps of a caller job that prepare or report in ways no pattern above
#: states, by job and step name; each has its own tests. A caller job a branch
#: adds names its own here.
CALLER_SETUP_STEPS: dict[str, tuple[str, ...]] = {
    # rest-b starts its container images' pulls and fetches the n10s jar before
    # its tests (test_rest_b_starts_pulling_*, test_rest_b_fetches_the_n10s_jar_*).
    UNIT_TEST_JOB: (
        "Start pulling the container suites' images",
        "Fetch the pinned neosemantics (n10s) jar for the graph suites",
        # Copies files into the lane's artifact (test_unit_lane_uploads_its_diagnostics).
        "Collect macOS crash reports",
    ),
    # The canopy-contract job decides whether the change needs the contract,
    # then reads the pins, fetches and installs CANOPY, and copies the verdict
    # into the run summary; each of those has its own tests below.
    "canopy-contract": (
        "Decide whether the change needs the contract",
        "Require the CANOPY read credential",
        "Read the proven commits from the package",
        "Fetch CANOPY and PyDMConverter at the proven commits",
        "Install CANOPY and PyDMConverter at the proven commits",
        "Name the proven commits",
    ),
}
#: The commands the checks run. One of these in a caller step is a check
#: spelled a second time.
LEAF_COMMANDS = (
    "ruff ",
    "mypy",
    "pytest",
    "tsc",
    "eslint",
    "actionlint",
    "vitest",
    "lint-imports",
    "npm run ",
    "build.mjs",
    "changelog_fragments.py",
    "check_config_keys.py",
    "plugin_version.py",
    "live_ca/gate.py",
    "uv lock --check",
    "git ls-files -ci",
    "make html",
    "make linkcheck",
    "twine",
    "uv build",
    "gitleaks git",
)
#: Full-tier checks no caller step names, each with the reason CI needs no step
#: for it.
CHECKS_WITHOUT_A_CI_STEP = {
    # Its files are test modules inside the parallel sweep, so the `pytest`
    # caller runs them on every CI run; a step of its own would run them twice.
    "invariant-tests": "its files are inside the parallel sweep the pytest caller runs",
    # The same holds for the CANOPY integration's marker rules: its file is
    # unmarked, so the sweep collects it.
    "canopy-marker": "its file is inside the parallel sweep the pytest caller runs",
    # The wall-clock budgets run alone in the lane that hosts their marker
    # (LANE_LEAVING_MARKERS), on a runner with no xdist workers beside them.
    "pytest-wallclock": "its suite runs serially in the lane that hosts the wallclock marker",
    # The same for the facility and panels wheel-contents tests: each standalone job builds
    # the wheel once and runs them against it (LANE_LEAVING_MARKERS).
    "facility-wheel-build": "its tests run in the lane that hosts the wheel_build marker",
    "panels-wheel-build": "its tests run in the lane that hosts the wheel_build marker",
    # A test module the sweep collects on a full-history checkout runs each of
    # these on the whole tree; SWEPT_CHECK_TESTS names it.
    "config-keys": "its guard and back-test run in a module of the parallel sweep",
    "connectors-public-names": "its tree scan runs in a module of the parallel sweep",
    "connectors-v1-freeze": "its guard and the tree's own run in a module of the parallel sweep",
    "hand-typed-sweeps": "its tree scan runs in a module of the parallel sweep",
}
#: The sweep's module that runs each exempted check above on the whole tree.
SWEPT_CHECK_TESTS = {
    "config-keys": ("tests/scripts/test_config_key_guard.py",),
    "connectors-public-names": ("tests/scripts/test_connectors_public_names.py",),
    "connectors-v1-freeze": ("tests/scripts/test_connectors_v1_freeze.py",),
    "hand-typed-sweeps": ("tests/scripts/test_check.py",),
}
#: The `if:` clause that puts a step on the runners that meet the venue.
VENUE_RUNNER_CLAUSES = {
    framework_checks.LIVE_CA_VENUE: "runner.os == 'Linux'",
    framework_checks.DARWIN_VENUE: "matrix.os == 'macos-latest'",
}


@pytest.fixture()
def raw_workflow() -> dict[str, Any]:
    return _load_raw_workflow()


def _leaf_commands(run: object) -> list[str]:
    """The check commands a ``run:`` script spells outside its check.py calls.

    A log file's name is not a command: ``ci-diag/pytest.log`` is where the
    unit step tees its output.
    """
    words = [
        word
        for line in _uncommented_lines(run)
        for word in _CHECK_CALL_RE.sub(" ", line).split()
        if not word.endswith(".log")
    ]
    text = " ".join(words) + " "
    return [leaf for leaf in LEAF_COMMANDS if leaf in text]


def _caller_steps(wf: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Every step of a caller job that runs a script, with its job."""
    return [
        (job, step)
        for job in check_set.CALLER_JOBS
        for step in _jobs(wf)[job]["steps"]
        if "run" in step
    ]


def _addopts_words() -> list[str]:
    """The words of pyproject's ``[tool.pytest.ini_options].addopts``."""
    return shlex.split(_load_pyproject()["tool"]["pytest"]["ini_options"]["addopts"])


def _callers_repeating_addopts(wf: dict[str, Any]) -> list[str]:
    """Each caller's pass-through word that addopts already gives pytest."""
    configured = set(_addopts_words())
    problems = []
    for job, step in _caller_steps(wf):
        for call in _check_calls(step):
            passed = call[call.index("--") + 1 :] if "--" in call else []
            problems.extend(
                f"{job}: '{step.get('name')}' passes {word}"
                for word in passed
                if word in configured
            )
    return problems


def test_no_caller_repeats_the_configured_pytest_options(raw_workflow: dict[str, Any]) -> None:
    """pyproject's addopts is the one home of pytest's verbosity and traceback
    style. A caller that passes one of its words again runs pytest with it
    twice, so ``-v`` becomes ``-vv`` and a failing log buries the failure."""
    assert _addopts_words(), "pyproject sets no addopts; this pin is stale"
    assert _callers_repeating_addopts(raw_workflow) == []


def test_no_caller_repeats_the_configured_pytest_options__mutation_adds_v() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace(" -- --durations=50", " -- -v --durations=50")
    assert step["run"] != original, "the unit step's flags moved; mutation is stale"
    with pytest.raises(AssertionError):
        test_no_caller_repeats_the_configured_pytest_options(mutated)


#: The one CI step that passes execution flags through the check command: the
#: unit sweep, whose durations, timeout, workers and coverage flags are not yet
#: part of the pytest check's declaration. Every other step leaves execution to
#: the declaration, so each check runs on CI as it runs on a laptop.
EXECUTION_FLAGS_EXCEPTION = (UNIT_TEST_JOB, "Run unit tests")


def _steps_passing_execution_flags(wf: dict[str, Any]) -> list[str]:
    """Each step outside the exception that passes words after ``--`` to the
    check command, and the exception when it no longer passes any."""
    problems = []
    exception_passes = False
    for job, body in _jobs(wf).items():
        for step in body.get("steps", []):
            for call in _check_calls(step):
                if "--" not in call:
                    continue
                if (job, step.get("name")) == EXECUTION_FLAGS_EXCEPTION:
                    exception_passes = True
                    continue
                passed = " ".join(call[call.index("--") + 1 :])
                problems.append(
                    f"{job}: '{step.get('name')}' passes {passed!r} through {CHECK_SCRIPT}"
                )
    if not exception_passes:
        problems.append(
            f"{EXECUTION_FLAGS_EXCEPTION} passes no execution flags; drop the exception"
        )
    return problems


def test_no_ci_step_passes_execution_flags_through_the_check_command(
    raw_workflow: dict[str, Any],
) -> None:
    """Execution flags are a laptop affordance: on CI a check runs with what its
    declaration says, verbosity included, set in one place."""
    assert _steps_passing_execution_flags(raw_workflow) == []


def test_no_ci_step_passes_execution_flags__mutation_the_pty_step_passes_v() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, TERMINAL_HOST.job, TERMINAL_HOST.step)
    step["run"] = f"{step['run'].rstrip()} -- -v"
    assert _steps_passing_execution_flags(mutated) == [
        f"{TERMINAL_HOST.job}: '{TERMINAL_HOST.step}' passes '-v' through {CHECK_SCRIPT}"
    ]


def test_no_ci_step_passes_execution_flags__mutation_the_sweep_drops_its_flags() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, *EXECUTION_FLAGS_EXCEPTION)
    old = " -- --durations=50 --timeout=600 --timeout-method=signal -n 4 $COV_ARGS"
    assert step["run"].count(old) == 1, f"{old!r} moved — mutation is stale"
    step["run"] = step["run"].replace(old, "")
    assert _steps_passing_execution_flags(mutated) == [
        f"{EXECUTION_FLAGS_EXCEPTION} passes no execution flags; drop the exception"
    ]


def _is_setup(job: str, step: dict[str, Any]) -> bool:
    return step.get("name") in CALLER_SETUP_STEPS.get(job, ())


@functools.cache
def _refusal(call: tuple[str, ...]) -> str | None:
    """Why ``check.py`` refuses *call* (``None`` = it resolves), probed once per
    call per process: resolving scans the test tree for wall-clock budgets.
    Cached for the run, so a mutation test that patches what it reads calls
    ``_refusal.__wrapped__(...)``."""
    try:
        _resolved(list(call))
    except (check_set.Refused, SystemExit) as refusal:
        return str(refusal)
    return None


def _spelled_checks(wf: dict[str, Any]) -> list[str]:
    """What is wrong with the caller jobs' steps as callers, one line per defect."""
    problems = []
    for job, step in _caller_steps(wf):
        where = f"{job}: '{step.get('name')}'"
        calls = _check_calls(step)
        run = str(step["run"]).strip()
        setup = _is_setup(job, step)
        if setup and calls:
            problems.append(f"{where} is declared a setup step and calls {CHECK_SCRIPT}")
        elif not calls and not setup and not any(p.fullmatch(run) for p in _SETUP_RUN_RES):
            problems.append(f"{where} is neither a setup step nor a call of {CHECK_SCRIPT}")
        for call in calls:
            if call[:1] != ["run"]:
                problems.append(f"{where} must call `{CHECK_SCRIPT} run ID`; got {call}")
                continue
            refusal = _refusal(tuple(call))
            if refusal is not None:
                problems.append(f"{where} makes a call {CHECK_SCRIPT} refuses: {refusal}")
        spelled = _leaf_commands(step["run"])
        if spelled:
            problems.append(f"{where} spells {spelled}")
    return problems


def test_no_caller_step_spells_a_check(raw_workflow: dict[str, Any]) -> None:
    """Two spellings of one check drift apart, and the one a contributor runs
    locally is then not the one that gates the merge. So a caller job's step
    either prepares the job or names a check, and the command it names is one
    the declaration accepts."""
    assert _caller_steps(raw_workflow), "the caller jobs run no script; this scan is stale"
    assert _spelled_checks(raw_workflow) == []


def test_no_caller_step_spells_a_check__mutation_restores_the_ruff_command() -> None:
    mutated = _load_raw_workflow()
    _find_named_step(mutated, LINT_JOB, MYPY_STEP)["run"] = "uv run ruff check ."
    assert _spelled_checks(mutated) == [
        f"lint: '{MYPY_STEP}' is neither a setup step nor a call of {CHECK_SCRIPT}",
        f"lint: '{MYPY_STEP}' spells ['ruff ']",
    ]


def test_no_caller_step_spells_a_check__mutation_spells_actionlint() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, LINT_JOB, MYPY_STEP)
    step["run"] = f"{step['run'].rstrip()} && uv run actionlint"
    assert _spelled_checks(mutated) == [f"lint: '{MYPY_STEP}' spells ['actionlint']"]


def test_no_caller_step_spells_a_check__mutation_spells_the_secret_scan() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, LINT_JOB, GITLEAKS_SCAN_STEP)
    step["run"] = 'gitleaks git --log-opts="$BASE..HEAD" --no-banner --redact'
    assert _spelled_checks(mutated) == [
        f"lint: '{GITLEAKS_SCAN_STEP}' is neither a setup step nor a call of {CHECK_SCRIPT}",
        f"lint: '{GITLEAKS_SCAN_STEP}' spells ['gitleaks git']",
    ]


def test_no_caller_step_spells_a_check__mutation_spells_one_beside_a_call() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, FRONTEND_JS_JOB, FRONTEND_JS_STEP)
    step["run"] = f"{step['run'].rstrip()} && npm run test:js"
    assert _spelled_checks(mutated) == [f"frontend-js: '{FRONTEND_JS_STEP}' spells ['npm run ']"]


def test_no_caller_step_spells_a_check__mutation_passes_a_selection() -> None:
    """A selection flag after ``--`` would make the step a second declaration
    of what the sweep runs; the command refuses it."""
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, UNIT_TEST_JOB, "Run unit tests")
    original = step["run"]
    step["run"] = original.replace(" -n 4 $COV_ARGS", " -n 4 -k smoke $COV_ARGS")
    assert step["run"] != original, "the unit step's flags moved; mutation is stale"
    (problem,) = _spelled_checks(mutated)
    assert problem.startswith(f"test: 'Run unit tests' makes a call {CHECK_SCRIPT} refuses: -k")


def test_no_caller_step_spells_a_check__mutation_runs_a_tier() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, LINT_JOB, MYPY_STEP)
    step["run"] = step["run"].replace("check.py run ", "check.py quick ")
    (problem,) = _spelled_checks(mutated)
    assert problem.startswith(f"lint: '{MYPY_STEP}' must call `{CHECK_SCRIPT} run ID`")


def test_no_caller_step_spells_a_check__mutation_adds_a_step_that_is_neither() -> None:
    mutated = _load_raw_workflow()
    _jobs(mutated)["docs"]["steps"].append({"name": "Count pages", "run": "ls docs/build/html"})
    assert _spelled_checks(mutated) == [
        f"docs: 'Count pages' is neither a setup step nor a call of {CHECK_SCRIPT}"
    ]


def test_a_log_file_name_is_not_a_spelled_check() -> None:
    assert _leaf_commands("x 2>&1 | tee ci-diag/pytest.log\ngrep -m1 y ci-diag/pytest.log") == []
    assert _leaf_commands("uv run pytest tests/  # serial") == ["pytest"]
    assert _leaf_commands("echo ok  # was: uv run mypy src/") == []
    assert _leaf_commands("python3 scripts/check.py run pytest mypy | tee out.log") == []


def _called_checks(wf: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Each check id a caller step names after ``run``, with the steps that name it."""
    by_id = {check.id for check in check_set.CHECKS}
    called: dict[str, list[dict[str, Any]]] = {}
    for _job, step in _caller_steps(wf):
        for call in _check_calls(step):
            for word in call[1:] if call[:1] == ["run"] else []:
                if word in by_id:
                    called.setdefault(word, []).append(step)
    return called


def _swept(path: str, unit: Any) -> bool:
    """Whether the parallel sweep collects the test module at *path*."""
    ignored = any(
        path == entry or path.startswith(entry.rstrip("/") + "/") for entry, _host in unit.ignores
    )
    rooted = any(path.startswith(root.rstrip("/") + "/") for root in unit.roots)
    return rooted and not path.startswith(TERMINAL_HOST.path) and not ignored


def _checks_missing_from_ci(wf: dict[str, Any], unit: Any = None) -> list[str]:
    """What is wrong with CI as a caller of the full tier, one line per defect."""
    unit = unit or framework_checks.UNIT_SELECTION
    called = _called_checks(wf)
    problems = []
    for check in check_set.CHECKS:
        if "full" not in check.tiers:
            continue
        steps = called.get(check.id, [])
        if check.id in CHECKS_WITHOUT_A_CI_STEP:
            if steps:
                problems.append(f"{check.id}: a caller step runs it; drop its exemption")
        elif not steps:
            problems.append(f"{check.id}: no caller step runs it")
        elif check.venue:
            clause = VENUE_RUNNER_CLAUSES[check.venue]
            off_venue = [step.get("name") for step in steps if clause not in str(step.get("if"))]
            if off_venue:
                problems.append(f"{check.id}: {off_venue} is not held to {clause}")
    declared = {check.id for check in check_set.CHECKS}
    problems += [
        f"{name}: exempted and not declared"
        for name in sorted(set(CHECKS_WITHOUT_A_CI_STEP) - declared)
    ]
    problems += [
        f"{check_id}: {path} is outside the parallel sweep"
        for check_id, paths in {**INVARIANT_CHECKS, **SWEPT_CHECK_TESTS}.items()
        for path in paths
        if not _swept(path, unit)
    ]
    return problems


def test_every_full_check_is_called_on_ci(raw_workflow: dict[str, Any]) -> None:
    """A check the full tier runs and CI does not is a check a pushed change
    passes without. Every full-tier check is named by a caller step, and a
    check bound to a venue by a step held to runners that meet it; each
    exemption is named beside its reason in ``CHECKS_WITHOUT_A_CI_STEP``, and
    the reason of ``invariant-tests`` is a fact this test holds: every file of
    it is collected by the parallel sweep."""
    assert _checks_missing_from_ci(raw_workflow) == []


def test_every_full_check_is_called_on_ci__mutation_the_sweep_ignores_an_invariant_test() -> None:
    """The exemption of ``invariant-tests`` holds only while the sweep runs
    its files: an ignore over one of them leaves it run by nothing on CI."""
    unit = framework_checks.UNIT_SELECTION
    path = "tests/deployment/test_ci_workflow_wiring.py"
    narrowed = dataclasses.replace(unit, ignores=(*unit.ignores, (path, "none")))
    assert _checks_missing_from_ci(_load_raw_workflow(), narrowed) == [
        f"invariant-tests: {path} is outside the parallel sweep"
    ]


def test_every_full_check_is_called_on_ci__mutation_the_sweep_ignores_a_swept_check() -> None:
    """The exemption of ``config-keys`` holds only while the sweep collects the
    module that runs its guard and back-test."""
    unit = framework_checks.UNIT_SELECTION
    path = "tests/scripts/test_config_key_guard.py"
    narrowed = dataclasses.replace(unit, ignores=(*unit.ignores, (path, "none")))
    assert _checks_missing_from_ci(_load_raw_workflow(), narrowed) == [
        f"config-keys: {path} is outside the parallel sweep"
    ]


def test_every_full_check_is_called_on_ci__mutation_drops_mypy_from_the_batch() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, LINT_JOB, MYPY_STEP)
    assert step["run"].count(" mypy ") == 1, "the batch moved; mutation is stale"
    step["run"] = step["run"].replace(" mypy ", " ")
    assert _checks_missing_from_ci(mutated) == ["mypy: no caller step runs it"]


#: The engine packages' public-name checks, each run by the lint step's one batch.
ENGINE_PUBLIC_NAMES = ("pyorbit-public-names", "dt4acc-public-names")


def test_the_lint_step_runs_the_engine_packages_public_names(raw_workflow: dict[str, Any]) -> None:
    """An engine package's public API is held narrow by its own check; the lint
    step runs each of them, so a stray export fails the merge, not a later read."""
    step = _find_named_step(raw_workflow, LINT_JOB, MYPY_STEP)
    named = {word for call in _check_calls(step) for word in call[1:]}
    assert set(ENGINE_PUBLIC_NAMES) <= named


def test_the_lint_step_runs_the_engine_packages_public_names__mutation_drops_dt4acc() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, LINT_JOB, MYPY_STEP)
    assert step["run"].count(" dt4acc-public-names") == 1, "the batch moved; mutation is stale"
    step["run"] = step["run"].replace(" dt4acc-public-names", "")
    with pytest.raises(AssertionError):
        test_the_lint_step_runs_the_engine_packages_public_names(mutated)
    assert _checks_missing_from_ci(mutated) == ["dt4acc-public-names: no caller step runs it"]


def test_every_full_check_is_called_on_ci__mutation_runs_live_ca_on_every_cell() -> None:
    """Off its venue the check reports that it did not run and exits clean, so
    a step on a macOS cell would be green over nothing."""
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, SERIAL_SUITES_JOB, LIVE_CA_STEP)
    del step["if"]
    (problem,) = _checks_missing_from_ci(mutated)
    assert problem.startswith(f"live-ca: ['{LIVE_CA_STEP}']")


def test_every_full_check_is_called_on_ci__mutation_calls_an_exempted_check() -> None:
    mutated = _load_raw_workflow()
    _jobs(mutated)[LINT_JOB]["steps"].append(
        {
            "name": "Run the wall-clock budgets",
            "run": "uv run python scripts/check.py run pytest-wallclock",
        }
    )
    assert _checks_missing_from_ci(mutated) == [
        "pytest-wallclock: a caller step runs it; drop its exemption"
    ]


@dataclass(frozen=True)
class CallerCall:
    """One ``check.py run`` call a caller step makes, as ci.yml spells it."""

    job: str
    step: str
    call: tuple[str, ...]

    @property
    def checks(self) -> tuple[str, ...]:
        declared = {check.id for check in check_set.CHECKS}
        return tuple(word for word in self.call[1:] if word in declared)


def _gate_calls(wf: dict[str, Any]) -> list[CallerCall]:
    """Every call a caller step makes that the full tier spells the same way.

    A call that passes execution flags or a shard, or names a check the full
    tier passes execution flags to, runs with flags of its own on CI; the
    lane-leaving-marker tests above hold those.
    """
    flagged = {check.id for check in check_set.CHECKS if check.tier_flags.get("full")}
    calls = []
    for job, step in _caller_steps(wf):
        for call in _check_calls(step):
            row = CallerCall(job, str(step.get("name")), tuple(call))
            if "--" in call or "--shard" in call or flagged & set(row.checks):
                continue
            calls.append(row)
    return calls


#: Read from ci.yml as written: the rows are the caller steps, not a table of them.
GATE_CALLS = _gate_calls(_load_raw_workflow())


def _ci_commands(row: CallerCall) -> list[str]:
    """The command lines *row*'s call resolves to, one shell line each."""
    return [_render(argv).replace("\n", " ") for argv in check_set.resolve(list(row.call))]


def test_the_caller_steps_make_gate_calls() -> None:
    assert GATE_CALLS, "no caller step calls a check the full tier spells alike; scan is stale"
    assert len({row.step for row in GATE_CALLS}) == len(GATE_CALLS)


@pytest.mark.parametrize("row", GATE_CALLS, ids=lambda row: row.step)
def test_the_gate_runs_each_ci_step_once(row: CallerCall, gate_source: str | None = None) -> None:
    """The full tier runs the call's checks, and each of its commands exactly
    once. A check implemented in Python runs no command of its own."""
    assert set(row.checks) <= {check.id for check in check_set.tier_checks("full")}
    source = _tier_source("full", CI_BASE) if gate_source is None else gate_source
    lines = source.splitlines()
    for command in _ci_commands(row):
        count = lines.count(command)
        assert count == 1, f"the full tier runs {command!r} {count} times, not once"


#: The calls whose checks run at least one command.
_COMMAND_CALLS = tuple(row for row in GATE_CALLS if check_set.resolve(list(row.call)))


@pytest.mark.parametrize("row", _COMMAND_CALLS, ids=lambda row: row.step)
def test_the_gate_runs_each_ci_step_once__mutation_drops_the_line(row: CallerCall) -> None:
    source = _tier_source("full", CI_BASE)
    first = _ci_commands(row)[0]
    mutated = "\n".join(line for line in source.splitlines() if line != first)
    assert mutated != source, f"the full tier has no {first!r}; mutation is stale"
    with pytest.raises(AssertionError):
        test_the_gate_runs_each_ci_step_once(row, mutated)


def test_the_gate_runs_each_ci_step_once__mutation_hardcodes_a_second_base() -> None:
    (row,) = [row for row in GATE_CALLS if row.step == CHANGELOG_STEP]
    source = _tier_source("full", CI_BASE)
    command = _ci_commands(row)[0]
    mutated = source.replace(command, command + " --base origin/main", 1)
    assert mutated != source, f"the full tier has no {command!r}; mutation is stale"
    with pytest.raises(AssertionError):
        test_the_gate_runs_each_ci_step_once(row, mutated)


def test_a_new_caller_step_is_a_gate_call_without_a_table_row() -> None:
    """A step a branch adds is held the moment it lands in ci.yml: nothing
    beside the workflow lists it."""
    mutated = _load_raw_workflow()
    _jobs(mutated)[LINT_JOB]["steps"].append(
        {
            "name": "List what git ignores, again",
            "run": "python3 scripts/check.py run tracked-ignored",
        }
    )
    assert "List what git ignores, again" in {row.step for row in _gate_calls(mutated)}


#: Required jobs that are neither a caller nor a lane, each with why. The baseline push
#: checks nothing, so no range should be told to run it and no test is hosted by it; the
#: gate needs it only so a failed push is not green.
GATED_NON_LANES = {BASELINE_PUSH_JOB: "commits what visual-theming-agent rendered; checks nothing"}


def _unknown_required_jobs(wf: dict[str, Any]) -> list[str]:
    """What is wrong with the roll-up gate's needs as the declaration reads them."""
    jobs = _jobs(wf)
    needs = jobs[GATE_JOB]["needs"]
    lanes = {lane.job for lane in check_set.LANES} | set(GATED_NON_LANES)
    callers = set(check_set.CALLER_JOBS)
    problems = [
        f"{job}: required, and neither a caller job nor a lane {CHECK_SCRIPT} names"
        for job in needs
        if job not in callers | lanes
    ]
    problems += [
        f"{job}: a caller job the gate does not require" for job in sorted(callers - set(needs))
    ]
    problems += [
        f"{job}: a caller job the workflow does not define" for job in sorted(callers - set(jobs))
    ]
    return problems


def test_every_required_job_is_a_caller_or_a_named_lane(raw_workflow: dict[str, Any]) -> None:
    """The check command names every CI lane it does not run. A required job
    it does not know is a job a clean local verdict says nothing about, and
    says nothing about saying nothing."""
    assert _unknown_required_jobs(raw_workflow) == []


def test_every_required_job_is_a_caller_or_a_named_lane__mutation_requires_an_unnamed_job() -> None:
    mutated = _load_raw_workflow()
    _jobs(mutated)["release-notes"] = {"runs-on": "ubuntu-latest", "steps": []}
    _jobs(mutated)[GATE_JOB]["needs"].append("release-notes")
    assert _unknown_required_jobs(mutated) == [
        f"release-notes: required, and neither a caller job nor a lane {CHECK_SCRIPT} names"
    ]


def test_every_required_job_is_a_caller_or_a_named_lane__mutation_gate_drops_a_caller() -> None:
    mutated = _load_raw_workflow()
    _jobs(mutated)[GATE_JOB]["needs"].remove("frontend-js")
    assert _unknown_required_jobs(mutated) == [
        "frontend-js: a caller job the gate does not require"
    ]


# ---------------------------------------------------------------------------
# Wiring every dedicated lane shares
#
# Each dedicated lane must exist, most must hold no LLM secret, and each must
# gate the merge. The per-lane sections above pin what is particular to a lane;
# these tables pin the common contracts once, a row per lane.
# ---------------------------------------------------------------------------


def _lane_matrix_problems(wf: dict[str, Any]) -> list[str]:
    """What breaks a matrix job's cells being the separate lanes they replaced."""
    problems = []
    for job_id in _LANE_MATRIX_JOBS:
        job = _jobs(wf)[job_id]
        if job["strategy"].get("fail-fast") is not False:
            problems.append(f"{job_id}: one failed cell cancels its siblings")
        if "matrix." in str(job.get("if", "")):
            problems.append(f"{job_id}: `matrix` is not available in a job-level `if:`")
    names: dict[str, str] = {}
    for lane in _lane_cells(wf):
        cell = _lane_job(wf, lane)
        caps = [cell.get("timeout-minutes")] + [
            s["timeout-minutes"] for s in cell["steps"] if "timeout-minutes" in s
        ]
        if not all(isinstance(cap, int) for cap in caps):
            problems.append(f"{lane}: a timeout that does not resolve to minutes: {caps}")
        if cell["name"] in names:
            problems.append(f"{lane}: renders the same check name as {names[cell['name']]}")
        names[cell["name"]] = lane
    return problems


def test_lane_matrix_cells_run_as_separate_lanes(workflow: dict[str, Any]) -> None:
    """Each cell replaced a job of its own: it must not be cancelled by a sibling,
    must keep a numeric timeout, and must render its own check name."""
    assert _lane_matrix_problems(workflow) == []


def test_lane_matrix_cells_run_as_separate_lanes__mutations() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _jobs(mutated)[STACK_JOB]["strategy"]["fail-fast"]
    assert _lane_matrix_problems(mutated) == [f"{STACK_JOB}: one failed cell cancels its siblings"]
    mutated = copy.deepcopy(_load_workflow())
    del _cell_entry(mutated, TILED_JOB)["step_timeout"]
    assert [p.split(":")[0] for p in _lane_matrix_problems(mutated)] == [TILED_JOB]
    mutated = copy.deepcopy(_load_workflow())
    _cell_entry(mutated, "single-user-narrowing-e2e")["name"] = _cell_entry(
        mutated, "dispatch-overlay-e2e"
    )["name"]
    assert _lane_matrix_problems(mutated) == [
        "dispatch-overlay-e2e: renders the same check name as single-user-narrowing-e2e"
    ]


#: Lanes whose job must exist under exactly this name.
_DEDICATED_LANES = [
    TILED_JOB,
    VA_JOB,
    ORM_JOB,
    OVERLAY_JOB,
    FLOOR_JOB,
    NEXTCLOUD_JOB,
    GCHAT_JOB,
    TEAMS_JOB,
    ARCHIVER_JOB,
    TWO_SHAPE_JOB,
    FULL_CHAIN_JOB,
]


@pytest.mark.parametrize("job", _DEDICATED_LANES)
def test_dedicated_lane_job_exists(workflow: dict[str, Any], job: str) -> None:
    assert job in _jobs(workflow) or job in _lane_cells(workflow)


@pytest.mark.parametrize("job", _DEDICATED_LANES)
def test_dedicated_lane_job_exists__mutation_drops_job(job: str) -> None:
    """Dropping the job (or its matrix cell) must fail the existence check."""
    mutated = copy.deepcopy(_load_workflow())
    _drop_lane(mutated, job)
    with pytest.raises(AssertionError):
        test_dedicated_lane_job_exists(mutated, job)


#: The lanes that must never hold the LLM gateway key, each with the reason a
#: secret appearing there would be wrong.
_SECRET_FREE_LANES = [
    TILED_JOB,
    VA_JOB,
    # The ORM roundtrip drives the bridge HTTP API directly — an LLM secret
    # appearing in its job would mean the lane's scope silently grew.
    ORM_JOB,
    # The Teams lane is deterministic end to end: loopback fakes for the token
    # endpoint, the Bot Connector and the queue receiver, and no agentic tier at
    # all. Handing it the gateway key would buy nothing and would move it into
    # the spend-posture classification, where it would have to be gated by
    # label — turning a lane that can honestly run on every pull request into
    # one that runs on a few.
    TEAMS_JOB,
    # Every test this lane selects carries ``model_free``, so the directory's
    # provider refusal does not apply to it; the workflow-level
    # ``OSPREY_E2E_PROVIDER`` is still present but not needed here. A gateway
    # key would buy nothing and would move the lane into the label-gated
    # posture it was built to leave.
    NO_MODEL_JOB,
    # Every stage drives the bridge HTTP API and the osprey CLI directly — an
    # LLM secret appearing here would mean the lane's scope silently grew.
    QUEUE_JOB,
    # Every assertion in that file is mechanical — seed duration, store size, a
    # setpoint round-trip, a noise-band step, document counts — and the
    # archiver read goes through the connector rather than an agent turn.
    ARCHIVER_JOB,
    # Every answer this lane reads comes off the runtime — published ports,
    # ``/proc/net/tcp``, container environment, the rendered compose document.
    TWO_SHAPE_JOB,
    # Every assertion in that file reads the store or the render; no model is
    # reached.
    GRAPH_RESEED_JOB,
    # The image's one agent turn runs in dockerfile-agent-e2e, a spending lane;
    # the key here would put a model call back on every pull request.
    DOCKERFILE_E2E_JOB,
    # `osprey up` only needs a non-empty provider key; the lane calls no model,
    # so it boots on a placeholder.
    DEPLOY_JOB,
    # The whole stack matrix, template and every cell: the auth perimeter and
    # terminal-auth cells, among others, build and probe images and reach no model.
    STACK_JOB,
]


@pytest.mark.parametrize("job", _SECRET_FREE_LANES)
def test_secret_free_lane_has_no_llm_secret(workflow: dict[str, Any], job: str) -> None:
    assert not _job_declares_secret(workflow, job, SECRET_TOKEN)


@pytest.mark.parametrize("job", _SECRET_FREE_LANES)
def test_secret_free_lane_has_no_llm_secret__mutation_adds_secret(job: str) -> None:
    """Injecting the secret into a step env must flip the check to failing."""
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"][_host(mutated, job)]["steps"].append(
        {"name": "inject", "env": {"ALS_APG_API_KEY": "${{ secrets.ALS_APG_API_KEY }}"}}
    )
    with pytest.raises(AssertionError):
        test_secret_free_lane_has_no_llm_secret(mutated, job)


def test_secret_free_lane_has_no_llm_secret__mutation_survives_lookalike() -> None:
    """A differently-spelled secret expression must NOT trip the assertion —
    proves the check matches the real token, not any 'secrets.' substring."""
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"][STACK_JOB]["steps"].append(
        {"name": "unrelated", "env": {"CODECOV_TOKEN": "${{ secrets.CODECOV_TOKEN }}"}}
    )
    assert not _job_declares_secret(mutated, TILED_JOB, SECRET_TOKEN)


# ---------------------------------------------------------------------------
# The qmd sidecar image: one layer cache, saved in main's scope only
# ---------------------------------------------------------------------------
#
# The image bakes in 2.1 GB of GGUF models fetched from huggingface.co during
# its build, and the layer cache that holds them is 2.5 GB. A PR can restore a
# cache saved on its own branch or on main and nowhere else, so an entry a PR
# saves serves that PR alone and evicts the repo's smaller caches. The rule
# pinned here: the warm-up job saves on pushes to main, every other caller of
# the shared action restores only, and every lane that deploys the sidecar
# starts it from the image the action built rather than building its own.

QMD_IMAGE_ACTION = "./.github/actions/build-qmd-image"
QMD_IMAGE_ACTION_YML = REPO_ROOT / ".github" / "actions" / "build-qmd-image" / "action.yml"
QMD_WARMUP_CONDITION = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
QMD_IMAGE_ENV = "OSPREY_QMD_IMAGE"
QMD_IMAGE_TAG = "osprey-qmd:ci"
QMD_CACHE_DIR = "/tmp/qmd-buildx-cache"
#: Saves either explicitly or in a post step; ``actions/cache/restore`` does neither.
CACHE_SAVING_ACTIONS = ("actions/cache@", "actions/cache/save@")
#: The input that turns the action's save on.
QMD_WARM_INPUT = "warm"

#: Every step that starts the qmd sidecar, by lane and step name. Each deploys
#: the demo preset with qmd left in, or (qmd-sidecar-e2e) starts
#: the sidecar directly. Kept by hand: which module's ``osprey up`` renders a
#: qmd service is a fact about its fixture, not about the workflow. A lane whose
#: fixture merges ``tests/e2e/_orm_stack.knowledge_services_off`` deploys no qmd
#: and is not listed.
QMD_DEPLOYING_STEPS: dict[str, tuple[str, ...]] = {
    "qmd-sidecar-e2e": (
        "Run qmd sidecar E2E",
        "Run the wall-clock budgets serially",
        "Run the multi-user shared-bundle sidecar E2E",
    ),
    # dispatch-stack-e2e's cells bar host-record-e2e, whose stack starts no qmd (`matrix.qmd_image`).
    **dict.fromkeys(
        (
            "dispatch-deploy-e2e",
            "single-user-narrowing-e2e",
            "dispatch-overlay-e2e",
            SCAN_AGENTIC_JOB,
        ),
        ("Run the dispatch stack E2E module",),
    ),
}


def _load_qmd_image_action() -> dict[str, Any]:
    return _load_action_yml(QMD_IMAGE_ACTION_YML)


@pytest.fixture()
def qmd_image_action() -> dict[str, Any]:
    return _load_qmd_image_action()


def _qmd_action_calls(wf: dict[str, Any]) -> list[tuple[str, int, dict[str, Any]]]:
    """Each lane's calls of the action, a matrix lane's as its cell runs them."""
    return [
        (name, index, step)
        for name, job in _lane_jobs(wf).items()
        for index, step in enumerate(job.get("steps", []))
        if step.get("uses") == QMD_IMAGE_ACTION
    ]


def _warms(step: dict[str, Any]) -> bool:
    return str((step.get("with") or {}).get(QMD_WARM_INPUT, "false")).lower() == "true"


def _saving_steps_outside_the_warmup(wf: dict[str, Any]) -> list[str]:
    """Every place in the workflow that would save a qmd layer cache, bar the warm-up's."""
    found = [
        f"{name}: '{step.get('name')}' calls the action with {QMD_WARM_INPUT}: true"
        for name, _, step in _qmd_action_calls(wf)
        if _warms(step) and name != QMD_WARMUP_JOB
    ]
    for name, job in _jobs(wf).items():
        for step in job.get("steps", []):
            uses = str(step.get("uses", ""))
            if uses.startswith(CACHE_SAVING_ACTIONS) and "qmd" in json.dumps(step.get("with")):
                found.append(f"{name}: '{step.get('name')}' saves a qmd cache with {uses}")
            if "qmd" in str(step.get("run", "")) and "--cache-to" in str(step.get("run", "")):
                found.append(f"{name}: '{step.get('name')}' exports a qmd layer cache")
    return found


def test_only_the_warmup_saves_the_qmd_cache(workflow: dict[str, Any]) -> None:
    """A PR lane that saved would write a 2.5 GB entry only that PR can read,
    which is what filled the repo's cache budget with copies of one layer set."""
    assert _saving_steps_outside_the_warmup(workflow) == []


def test_only_the_warmup_saves_the_qmd_cache__mutation_a_pr_lane_warms() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, SCAN_AGENTIC_JOB, "Build the qmd sidecar image")
    step["with"] = {QMD_WARM_INPUT: "true"}
    assert (
        f"{SCAN_AGENTIC_JOB}: 'Build the qmd sidecar image' calls the action with {QMD_WARM_INPUT}: true"
        in _saving_steps_outside_the_warmup(mutated)
    )


def test_only_the_warmup_saves_the_qmd_cache__mutation_a_lane_brings_its_own_cache() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)["qmd-sidecar-e2e"]["steps"].insert(
        0,
        {
            "name": "Cache the sidecar image layers",
            "uses": "actions/cache@v6",
            "with": {"path": QMD_CACHE_DIR, "key": "qmd-buildx-x"},
        },
    )
    assert len(_saving_steps_outside_the_warmup(mutated)) == 1


def test_only_the_warmup_saves_the_qmd_cache__mutation_a_lane_exports_layers() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(
        mutated, "qmd-sidecar-e2e", "Build the sidecar image with the model fetches skipped"
    )
    step["run"] += f"  --cache-to type=local,dest={QMD_CACHE_DIR}-new,mode=max\n"
    assert len(_saving_steps_outside_the_warmup(mutated)) == 1


def _unguarded_saves(action: dict[str, Any]) -> list[str]:
    """Steps of the action that save or export a cache without requiring warm mode."""
    guard = f"inputs.{QMD_WARM_INPUT} == 'true'"
    found = []
    for step in action["runs"]["steps"]:
        uses = str(step.get("uses", ""))
        saves = uses.startswith(CACHE_SAVING_ACTIONS) or "--cache-to" in str(step.get("run", ""))
        if saves and guard not in str(step.get("if", "")):
            found.append(str(step.get("name")))
        if uses.startswith("actions/cache@"):
            found.append(f"{step.get('name')} (actions/cache saves in its post step)")
    return found


def test_the_action_saves_only_in_warm_mode(qmd_image_action: dict[str, Any]) -> None:
    """The default call restores and builds; nothing it runs can write a cache."""
    assert _unguarded_saves(qmd_image_action) == []


def test_the_action_saves_only_in_warm_mode__mutation_drops_the_save_guard() -> None:
    mutated = copy.deepcopy(_load_qmd_image_action())
    save = next(s for s in mutated["runs"]["steps"] if "cache/save@" in str(s.get("uses", "")))
    del save["if"]
    assert _unguarded_saves(mutated) == [save["name"]]


def test_the_action_saves_only_in_warm_mode__mutation_restores_with_the_saving_action() -> None:
    mutated = copy.deepcopy(_load_qmd_image_action())
    restore = next(s for s in mutated["runs"]["steps"] if s.get("id") == "restore")
    restore["uses"] = "actions/cache@v6"
    assert len(_unguarded_saves(mutated)) == 2


def test_the_action_keeps_the_key_guards(qmd_image_action: dict[str, Any]) -> None:
    """The default shell sets no `pipefail`: a grep that matched nothing would
    key every pin set on the digest of the empty string. `-eq 3` fails loudly
    if the pin labels are renamed instead of keying on a partial match."""
    key = next(s for s in qmd_image_action["runs"]["steps"] if s.get("id") == "key")
    lines = _uncommented_lines(key["run"])
    assert lines[0] == "set -euo pipefail"
    assert any("-eq 3" in line and "wc -l" in line for line in lines)


def test_the_action_keeps_the_key_guards__mutation_drops_pipefail() -> None:
    mutated = copy.deepcopy(_load_qmd_image_action())
    key = next(s for s in mutated["runs"]["steps"] if s.get("id") == "key")
    key["run"] = key["run"].replace("set -euo pipefail\n", "", 1)
    with pytest.raises(AssertionError):
        test_the_action_keeps_the_key_guards(mutated)


def test_the_action_keeps_the_key_guards__mutation_drops_the_count() -> None:
    mutated = copy.deepcopy(_load_qmd_image_action())
    key = next(s for s in mutated["runs"]["steps"] if s.get("id") == "key")
    key["run"] = "\n".join(line for line in key["run"].splitlines() if "-eq 3" not in line)
    with pytest.raises(AssertionError):
        test_the_action_keeps_the_key_guards(mutated)


def _warmup_problems(wf: dict[str, Any]) -> list[str]:
    job = _jobs(wf)[QMD_WARMUP_JOB]
    problems = []
    if job.get("if") != QMD_WARMUP_CONDITION:
        problems.append(f"if: {job.get('if')!r}, expected {QMD_WARMUP_CONDITION!r}")
    calls = [step for name, _, step in _qmd_action_calls(wf) if name == QMD_WARMUP_JOB]
    if len(calls) != 1 or not _warms(calls[0]):
        problems.append(f"expected one call of {QMD_IMAGE_ACTION} with {QMD_WARM_INPUT}: true")
    return problems


def test_the_warmup_runs_only_on_pushes_to_main(workflow: dict[str, Any]) -> None:
    """Only a save on main is readable by every PR. A warm-up that also ran on
    PRs would be the per-PR save this job exists to replace."""
    assert _warmup_problems(workflow) == []


def test_the_warmup_runs_only_on_pushes_to_main__mutation_also_runs_on_prs() -> None:
    mutated = copy.deepcopy(_load_workflow())
    condition = f"{QMD_WARMUP_CONDITION} || github.event_name == 'pull_request'"
    _jobs(mutated)[QMD_WARMUP_JOB]["if"] = condition
    assert _warmup_problems(mutated) == [f"if: {condition!r}, expected {QMD_WARMUP_CONDITION!r}"]


def test_the_warmup_runs_only_on_pushes_to_main__mutation_any_branch_push() -> None:
    mutated = copy.deepcopy(_load_workflow())
    condition = "github.event_name == 'push'"
    _jobs(mutated)[QMD_WARMUP_JOB]["if"] = condition
    assert _warmup_problems(mutated) == [f"if: {condition!r}, expected {QMD_WARMUP_CONDITION!r}"]


def test_the_warmup_runs_only_on_pushes_to_main__mutation_forgets_warm_mode() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, QMD_WARMUP_JOB, "Warm the qmd layer cache").pop("with")
    assert len(_warmup_problems(mutated)) == 1


# ---------------------------------------------------------------------------
# The deploy layer cache: main writes it, the deploying lanes read it
# ---------------------------------------------------------------------------
#
# osprey.deployment.build_cache hands every image build OSPREY runs the specs in
# OSPREY_BUILD_CACHE_FROM / _TO. Main's warm-up builds the demo preset with both
# set; the lanes that deploy through `osprey up` set only the first, so PR code
# reads main's layers and never writes any. The two target images the virtual
# accelerator lanes build outside `osprey up` ride the same two variables,
# through the actions that build them.

DEPLOY_CACHE_READ_STEP = "Read the deploy image layers from main's cache"
#: The jobs that build images through `osprey up`. Not here: the podman-only
#: two-shape lane (podman reads neither variable), the Dockerfile lanes (their
#: own `docker build`, not OSPREY's) and lanes that start no container.
DEPLOY_CACHE_READERS = frozenset(
    {
        "agent-record-e2e",
        "deploy-e2e",
        "dispatch-stack-e2e",
        "e2e-no-model",
        "e2e-tests",
        "full-chain-auth-e2e",
        "gchat-bridge-e2e",
        "multi-user-deploy-lifecycle-e2e",
        "nextcloud-talk-bridge-e2e",
        "orm-roundtrip-e2e",
        "privilege-split-e2e",
        "qmd-sidecar-e2e",
        "stack-e2e",
        "target-switch-agentic-e2e",
        "va-live-e2e",
    }
)


def _deploy_cache_problems(wf: dict[str, Any]) -> list[str]:
    problems = []
    for name, job in _jobs(wf).items():
        reads = any(s.get("name") == DEPLOY_CACHE_READ_STEP for s in job.get("steps", []))
        if reads != (name in DEPLOY_CACHE_READERS | {DEPLOY_CACHE_WARMUP_JOB}):
            problems.append(f"{name}: reads the deploy layer cache: {reads}")
        if name != DEPLOY_CACHE_WARMUP_JOB and "OSPREY_BUILD_CACHE_TO" in json.dumps(job):
            problems.append(f"{name}: writes the deploy layer cache")
    read = _find_named_step(wf, DEPLOY_CACHE_WARMUP_JOB, DEPLOY_CACHE_READ_STEP)["run"]
    if "OSPREY_BUILD_CACHE_FROM=" not in read or "OSPREY_BUILD_CACHE_TO" in read:
        problems.append(f"the read step sets more than the source: {read}")
    if _jobs(wf)[DEPLOY_CACHE_WARMUP_JOB].get("if") != QMD_WARMUP_CONDITION:
        problems.append(f"{DEPLOY_CACHE_WARMUP_JOB} runs on more than pushes to main")
    return problems


DEPLOY_CACHE_WRITE_STEP = "Write this job's image layers to the cache"
DEPLOY_CACHE_DEMO_STEP = "Write the demo deployment's image layers to the cache"
#: The actions that pass the job's cache specs to a ``docker buildx build`` of their own.
TARGET_IMAGE_ACTIONS = (VA_IMAGE_ACTION, BENCH_IOC_ACTION)


def _target_image_cache_problems(wf: dict[str, Any]) -> list[str]:
    """Where a target-image build runs without the cache it is meant to read or write."""
    problems = []
    for name, job in _jobs(wf).items():
        names = [step.get("name") for step in job.get("steps", [])]
        builds = [i for a in TARGET_IMAGE_ACTIONS for i in _steps_using(wf, name, a)]
        if not builds:
            continue
        # The action reads the variable when it runs, so the step that sets it comes first.
        if DEPLOY_CACHE_READ_STEP not in names or names.index(DEPLOY_CACHE_READ_STEP) > min(builds):
            problems.append(f"{name}: builds a target image before it names main's cache")

    warmup = _jobs(wf)[DEPLOY_CACHE_WARMUP_JOB]
    names = [step.get("name") for step in warmup["steps"]]
    for action in TARGET_IMAGE_ACTIONS:
        if len(_steps_using(wf, DEPLOY_CACHE_WARMUP_JOB, action)) != 1:
            problems.append(f"{DEPLOY_CACHE_WARMUP_JOB}: does not write the layers of {action}")
    if problems:
        return problems
    order = [
        names.index("Log in to GHCR"),
        names.index(DEPLOY_CACHE_WRITE_STEP),
        # The demo images first: the VA action switches the job's default builder.
        names.index(DEPLOY_CACHE_DEMO_STEP),
        *(_steps_using(wf, DEPLOY_CACHE_WARMUP_JOB, action)[0] for action in TARGET_IMAGE_ACTIONS),
    ]
    if order != sorted(order):
        problems.append(
            f"{DEPLOY_CACHE_WARMUP_JOB}: login, sink, demo, VA, bench IOC run as {order}"
        )
    source = _find_named_step(wf, DEPLOY_CACHE_WARMUP_JOB, DEPLOY_CACHE_READ_STEP)["run"]
    sink = _find_named_step(wf, DEPLOY_CACHE_WARMUP_JOB, DEPLOY_CACHE_WRITE_STEP)["run"]
    spec = re.search(r"OSPREY_BUILD_CACHE_FROM=(\S+?)\"", source)
    if (
        spec is None
        or f'"OSPREY_BUILD_CACHE_TO={spec.group(1)},mode=max" >> "$GITHUB_ENV"' not in sink
    ):
        problems.append(f"the sink is not the source with every layer kept: {sink}")
    return problems


def test_the_target_images_read_and_write_the_deploy_layer_cache(workflow: dict[str, Any]) -> None:
    """A lane's target-image build reads what main's warm-up wrote for that recipe.

    No run on main built these two images before, so nothing a pull request
    could read was ever written. The warm-up builds them through the lanes' own
    actions with the sink set for the whole job, after logging in.
    """
    assert _target_image_cache_problems(workflow) == []


def test_the_target_images_read_and_write_the_deploy_layer_cache__mutation_warmup_skips_an_image() -> (
    None
):
    mutated = _load_workflow()
    steps = _jobs(mutated)[DEPLOY_CACHE_WARMUP_JOB]["steps"]
    del steps[_steps_using(mutated, DEPLOY_CACHE_WARMUP_JOB, BENCH_IOC_ACTION)[0]]
    assert _target_image_cache_problems(mutated) == [
        f"{DEPLOY_CACHE_WARMUP_JOB}: does not write the layers of {BENCH_IOC_ACTION}"
    ]


def test_the_target_images_read_and_write_the_deploy_layer_cache__mutation_sink_set_in_one_step() -> (
    None
):
    """The shape before: an ``export`` inside the demo step, which no later step sees."""
    mutated = _load_workflow()
    sink = _find_named_step(mutated, DEPLOY_CACHE_WARMUP_JOB, DEPLOY_CACHE_WRITE_STEP)
    sink["run"] = sink["run"].replace(' >> "$GITHUB_ENV"', "")
    assert len(_target_image_cache_problems(mutated)) == 1


def test_the_target_images_read_and_write_the_deploy_layer_cache__mutation_builds_before_the_demo() -> (
    None
):
    mutated = _load_workflow()
    steps = _jobs(mutated)[DEPLOY_CACHE_WARMUP_JOB]["steps"]
    names = [step.get("name") for step in steps]
    build = steps.pop(_steps_using(mutated, DEPLOY_CACHE_WARMUP_JOB, VA_IMAGE_ACTION)[0])
    steps.insert(names.index(DEPLOY_CACHE_DEMO_STEP), build)
    assert len(_target_image_cache_problems(mutated)) == 1


def test_the_target_images_read_and_write_the_deploy_layer_cache__mutation_a_lane_reads_too_late() -> (
    None
):
    mutated = _load_workflow()
    steps = _jobs(mutated)[VA_LIVE_JOB]["steps"]
    names = [step.get("name") for step in steps]
    steps.append(steps.pop(names.index(DEPLOY_CACHE_READ_STEP)))
    assert _target_image_cache_problems(mutated) == [
        f"{VA_LIVE_JOB}: builds a target image before it names main's cache"
    ]


def test_only_main_writes_the_deploy_layer_cache(workflow: dict[str, Any]) -> None:
    """Every PR lane reads what the warm-up writes, so a PR's own code must never write it."""
    assert _deploy_cache_problems(workflow) == []


def test_only_main_writes_the_deploy_layer_cache__mutation_a_lane_writes() -> None:
    mutated = _load_workflow()
    _jobs(mutated)["deploy-e2e"].setdefault("env", {})["OSPREY_BUILD_CACHE_TO"] = "type=inline"
    assert _deploy_cache_problems(mutated) == ["deploy-e2e: writes the deploy layer cache"]


def test_only_main_writes_the_deploy_layer_cache__mutation_a_lane_forgets_to_read() -> None:
    mutated = _load_workflow()
    steps = _jobs(mutated)["stack-e2e"]["steps"]
    steps[:] = [s for s in steps if s.get("name") != DEPLOY_CACHE_READ_STEP]
    assert _deploy_cache_problems(mutated) == ["stack-e2e: reads the deploy layer cache: False"]


def test_only_main_writes_the_deploy_layer_cache__mutation_warmup_on_any_push() -> None:
    mutated = _load_workflow()
    _jobs(mutated)[DEPLOY_CACHE_WARMUP_JOB]["if"] = "github.event_name == 'push'"
    assert _deploy_cache_problems(mutated) == [
        f"{DEPLOY_CACHE_WARMUP_JOB} runs on more than pushes to main"
    ]


def _qmd_deploy_problems(wf: dict[str, Any]) -> list[str]:
    """Every listed step runs after one restore-only build and starts that image."""
    problems = []
    callers = {name for name, _, _ in _qmd_action_calls(wf)} - {QMD_WARMUP_JOB}
    for name in sorted(callers - set(QMD_DEPLOYING_STEPS)):
        problems.append(f"{name}: builds the qmd image but no step here is listed as using it")
    for name, step_names in QMD_DEPLOYING_STEPS.items():
        calls = [index for job, index, _ in _qmd_action_calls(wf) if job == name]
        if len(calls) != 1:
            problems.append(f"{name}: calls {QMD_IMAGE_ACTION} {len(calls)} times, expected 1")
            continue
        job = _lane_job(wf, name)
        steps = job["steps"]
        for step_name in step_names:
            index = next((i for i, s in enumerate(steps) if s.get("name") == step_name), None)
            if index is None:
                problems.append(f"{name}: no step named '{step_name}'")
                continue
            if index < calls[0]:
                problems.append(f"{name}: '{step_name}' runs before the image is built")
            env = {**(job.get("env") or {}), **(steps[index].get("env") or {})}
            image = env.get(QMD_IMAGE_ENV)
            if image != QMD_IMAGE_TAG:
                problems.append(f"{name}: '{step_name}' sets {QMD_IMAGE_ENV}={image!r}")
    return problems


def test_every_qmd_deploying_step_starts_the_shared_image(workflow: dict[str, Any]) -> None:
    """Without the variable `osprey up` builds `<project>-qmd:local` itself,
    fetching the models from huggingface.co with no cache at all; with it but
    no build first, the start fails on an image that does not exist."""
    assert _qmd_deploy_problems(workflow) == []


def test_every_qmd_deploying_step_starts_the_shared_image__mutation_drops_the_variable() -> None:
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, SCAN_AGENTIC_JOB, "Run the dispatch stack E2E module")["env"][
        QMD_IMAGE_ENV
    ]
    assert f"{SCAN_AGENTIC_JOB}: 'Run the dispatch stack E2E module' sets {QMD_IMAGE_ENV}=None" in (
        _qmd_deploy_problems(mutated)
    )


def test_every_qmd_deploying_step_starts_the_shared_image__mutation_a_cell_drops_its_image() -> (
    None
):
    """A cell that loses its `qmd_image` neither builds the image nor names it."""
    mutated = copy.deepcopy(_load_workflow())
    del _cell_entry(mutated, SCAN_AGENTIC_JOB)["qmd_image"]
    assert _qmd_deploy_problems(mutated) == [
        f"{SCAN_AGENTIC_JOB}: calls {QMD_IMAGE_ACTION} 0 times, expected 1"
    ]


def test_every_qmd_deploying_step_starts_the_shared_image__mutation_drops_the_build() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)[DISPATCH_STACK_JOB]["steps"]
    steps.remove(_find_named_step(mutated, DISPATCH_STACK_JOB, "Build the qmd sidecar image"))
    assert f"{SCAN_AGENTIC_JOB}: calls {QMD_IMAGE_ACTION} 0 times, expected 1" in (
        _qmd_deploy_problems(mutated)
    )


def test_every_qmd_deploying_step_starts_the_shared_image__mutation_builds_too_late() -> None:
    mutated = copy.deepcopy(_load_workflow())
    steps = _jobs(mutated)["qmd-sidecar-e2e"]["steps"]
    build = next(s for s in steps if s.get("uses") == QMD_IMAGE_ACTION)
    steps.remove(build)
    steps.insert(
        steps.index(
            _find_named_step(
                mutated, "qmd-sidecar-e2e", "Run the multi-user shared-bundle sidecar E2E"
            )
        ),
        build,
    )
    assert len(_qmd_deploy_problems(mutated)) == 2


def test_every_qmd_deploying_step_starts_the_shared_image__mutation_unlisted_caller() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _jobs(mutated)["lint"]["steps"].append({"name": "x", "uses": QMD_IMAGE_ACTION})
    assert _qmd_deploy_problems(mutated) == [
        "lint: builds the qmd image but no step here is listed as using it"
    ]


# ---------------------------------------------------------------------------
# A failed cheap, deterministic lane cancels the rest of a pull request's run
# ---------------------------------------------------------------------------
#
# Only on a pull request: on a push or a dispatch every lane's signal matters.
# The cancel is a job of its own, so the failed lane keeps its red conclusion
# (cancelling from inside it would mark it cancelled and hide the failure). The
# gate runs `if: !cancelled()`, so a cancelled run leaves it unreported and the
# merge blocked. The docs lane counts only a failed build, not its link check,
# which fails with external sites.

CANCEL_JOB = "stop-on-failed-cheap-lane"
CANCELLING_LANES = ("docs", "frontend-js", "lint", "package", "plugin-smoke")
DOCS_BUILD_FAILED_STEP = "build-failed"


def _cancel_job_problems(wf: dict[str, Any]) -> list[str]:
    jobs = _jobs(wf)
    if CANCEL_JOB not in jobs:
        return [f"no {CANCEL_JOB} job"]
    job = jobs[CANCEL_JOB]
    problems = []
    if sorted(job.get("needs", [])) != sorted(CANCELLING_LANES):
        problems.append(f"cancelling lanes: {sorted(job.get('needs', []))}")
    cond = "".join(str(job.get("if", "")).split())
    if not cond.startswith("always()&&github.event_name=='pull_request'&&"):
        problems.append("the cancel is not limited to a pull-request run that reached its lanes")
    for lane in CANCELLING_LANES:
        if lane == "docs":
            if "needs.docs.outputs.build-failed=='true'" not in cond or "needs.docs.result" in cond:
                problems.append("docs: the cancel does not read the build-failed output alone")
        elif f"needs.{lane}.result=='failure'" not in cond:
            problems.append(f"{lane}: its failure does not cancel the run")
    if (job.get("permissions") or {}).get("actions") != "write":
        problems.append(f"{CANCEL_JOB}: no actions: write")
    if not any('gh run cancel "$GITHUB_RUN_ID"' in str(st.get("run", "")) for st in job["steps"]):
        problems.append(f"{CANCEL_JOB}: no step cancels the run")
    for name, other in jobs.items():
        if name != CANCEL_JOB and any(
            "gh run cancel" in str(st.get("run", "")) for st in other.get("steps", [])
        ):
            problems.append(f"{name}: cancels the run from inside a lane")
    docs = jobs["docs"]
    ids = [st.get("id") for st in docs["steps"]]
    names = [st.get("name") for st in docs["steps"]]
    if DOCS_BUILD_FAILED_STEP not in ids:
        problems.append("docs: no build-failed step")
    else:
        step = docs["steps"][ids.index(DOCS_BUILD_FAILED_STEP)]
        if str(step.get("if")) != "failure()":
            problems.append("docs: build-failed is not set on failure")
        if ids.index(DOCS_BUILD_FAILED_STEP) > names.index("Check for broken links"):
            problems.append("docs: build-failed comes after the link check")
        expected = f"${{{{ steps.{DOCS_BUILD_FAILED_STEP}.outputs.value }}}}"
        if (docs.get("outputs") or {}).get("build-failed") != expected:
            problems.append("docs: build-failed is not a job output")
    return sorted(problems)


def test_cheap_lanes_cancel_a_failed_pull_request_run(workflow: dict[str, Any]) -> None:
    assert _cancel_job_problems(workflow) == []
    assert _gate_stands_down_only_when_cancelled(workflow)


def test_cheap_lanes_cancel__mutations() -> None:
    def mutated(edit: Any) -> list[str]:
        wf = _load_workflow()
        edit(_jobs(wf))
        return _cancel_job_problems(wf)

    assert mutated(lambda jobs: jobs[CANCEL_JOB]["needs"].append("static-checks")) == [
        "cancelling lanes: ['docs', 'frontend-js', 'lint', 'package', 'plugin-smoke', "
        "'static-checks']"
    ]
    assert mutated(
        lambda jobs: jobs[CANCEL_JOB].update(
            {"if": jobs[CANCEL_JOB]["if"].replace("github.event_name == 'pull_request'", "true")}
        )
    ) == ["the cancel is not limited to a pull-request run that reached its lanes"]
    assert mutated(
        lambda jobs: jobs[CANCEL_JOB].update(
            {"if": jobs[CANCEL_JOB]["if"].replace("needs.package.result == 'failure'", "false")}
        )
    ) == ["package: its failure does not cancel the run"]
    assert mutated(
        lambda jobs: jobs[CANCEL_JOB].update(
            {
                "if": jobs[CANCEL_JOB]["if"].replace(
                    "needs.docs.outputs.build-failed == 'true'", "needs.docs.result == 'failure'"
                )
            }
        )
    ) == ["docs: the cancel does not read the build-failed output alone"]
    assert mutated(lambda jobs: jobs[CANCEL_JOB].update({"permissions": {}})) == [
        f"{CANCEL_JOB}: no actions: write"
    ]
    assert mutated(
        lambda jobs: jobs["lint"]["steps"].append({"run": 'gh run cancel "$GITHUB_RUN_ID"'})
    ) == ["lint: cancels the run from inside a lane"]

    def link_check_first(jobs: dict[str, Any]) -> None:
        steps = jobs["docs"]["steps"]
        steps.append(steps.pop([st.get("id") for st in steps].index(DOCS_BUILD_FAILED_STEP)))

    assert mutated(link_check_first) == ["docs: build-failed comes after the link check"]


# ---------------------------------------------------------------------------
# Supply chain and injection invariants over every workflow and composite action
# ---------------------------------------------------------------------------

#: Every file GitHub runs steps from: the workflows and the composite actions.
ACTIONS_DIR = REPO_ROOT / ".github" / "actions"
DEPENDABOT_YML = REPO_ROOT / ".github" / "dependabot.yml"
_USES_LINE = re.compile(r"^\s*(?:-\s+)?uses:\s*(?P<ref>\S+)(?P<comment>.*)$")
_SHA_PINNED = re.compile(r"^[\w.-]+/[\w.-]+(?:/[\w./-]+)?@[0-9a-f]{40}$")
_VERSION_COMMENT = re.compile(r"^\s+#\s*v\d+\.\d+\.\d+\b")


def _step_files() -> list[Path]:
    return sorted([*CI_YML.parent.glob("*.yml"), *ACTIONS_DIR.glob("*/action.yml")])


def _unpinned_uses(texts: dict[str, str]) -> list[str]:
    """Each external ``uses:`` that is not a full commit SHA with a ``# vX.Y.Z`` comment."""
    problems = []
    for name, text in texts.items():
        for number, line in enumerate(text.splitlines(), 1):
            match = _USES_LINE.match(line)
            if match is None or match["ref"].startswith("./"):
                continue
            if not _SHA_PINNED.match(match["ref"]) or not _VERSION_COMMENT.match(match["comment"]):
                problems.append(f"{name}:{number}: {line.strip()}")
    return problems


def _dependabot_action_dirs() -> list[str]:
    config = yaml.safe_load(DEPENDABOT_YML.read_text())
    (block,) = [u for u in config["updates"] if u["package-ecosystem"] == "github-actions"]
    return list(block.get("directories") or [block["directory"]])


def test_every_external_action_is_pinned_by_commit_and_dependabot_reaches_it() -> None:
    """A tag can be moved to any commit by whoever controls the action, and
    Dependabot's cooldown only quarantines what it proposes: a pinned SHA is
    the one reference that runs what was reviewed. The ``# vX.Y.Z`` comment
    is what Dependabot rewrites with it, and a composite action's directory
    is outside Dependabot's ``/`` unless listed."""
    texts = {str(p.relative_to(REPO_ROOT)): p.read_text() for p in _step_files()}
    assert len(texts) > len(list(CI_YML.parent.glob("*.yml"))), "no composite action found"
    assert _unpinned_uses(texts) == []
    dirs = _dependabot_action_dirs()
    uncovered = [
        str(p.parent.relative_to(REPO_ROOT))
        for p in ACTIONS_DIR.glob("*/action.yml")
        if not any(fnmatch.fnmatch(f"/{p.parent.relative_to(REPO_ROOT)}", d) for d in dirs)
    ]
    assert uncovered == [], f"Dependabot never updates the pins in {uncovered}"


def _the_one_changed_line(name: str, text: str, mutated: str) -> str:
    """The mutated line, spelled the way ``_unpinned_uses`` reports a problem."""
    changed = [
        (number, line)
        for number, (before, line) in enumerate(
            zip(text.splitlines(), mutated.splitlines(), strict=True), 1
        )
        if before != line
    ]
    assert len(changed) == 1, changed
    number, line = changed[0]
    return f"{name}:{number}: {line.strip()}"


def test_every_external_action_is_pinned_by_commit__mutation_back_to_a_tag() -> None:
    text = CI_YML.read_text()
    mutated = re.sub(r"actions/checkout@[0-9a-f]{40}", "actions/checkout@v7", text, count=1)
    assert mutated != text, "no SHA-pinned checkout -- mutation is stale"
    assert _unpinned_uses({"ci.yml": mutated}) == [_the_one_changed_line("ci.yml", text, mutated)]


def test_every_external_action_is_pinned_by_commit__mutation_drops_the_version_comment() -> None:
    text = CI_YML.read_text()
    mutated = re.sub(r"(actions/checkout@[0-9a-f]{40})\s+#[^\n]*", r"\1", text, count=1)
    assert mutated != text, "no commented checkout pin -- mutation is stale"
    assert _unpinned_uses({"ci.yml": mutated}) == [_the_one_changed_line("ci.yml", text, mutated)]


def _expressions_in_run(docs: dict[str, Any]) -> list[str]:
    """Each ``run:`` holding ``${{``: the expression is pasted into the script
    before the shell sees it, so any attacker-shaped value (a branch name, a
    title, an output) becomes code. Values go through ``env:`` instead."""
    found = []
    for name, doc in docs.items():
        jobs = (doc.get("jobs") or {}).items() if "jobs" in doc else [("runs", doc["runs"])]
        for job_name, job in jobs:
            for step in job.get("steps") or []:
                if "${{" in str(step.get("run", "")):
                    found.append(f"{name}: {job_name} / {step.get('name') or step.get('id')}")
    return found


def test_no_expression_is_pasted_into_a_run_script() -> None:
    docs = {str(p.relative_to(REPO_ROOT)): yaml.safe_load(p.read_text()) for p in _step_files()}
    assert _expressions_in_run(docs) == []


def test_no_expression_is_pasted_into_a_run_script__mutation_inlines_one() -> None:
    mutated = _load_raw_workflow()
    step = _find_named_step(mutated, "lint", "Run gitleaks (secret scan)")
    step["run"] = step["run"].replace('"$BASE"', '"${{ github.event.pull_request.base.ref }}"')
    assert _expressions_in_run({"ci.yml": mutated}) == ["ci.yml: lint / Run gitleaks (secret scan)"]


# ---------------------------------------------------------------------------
# Skip-gated lanes fail the session on any skipped test
# ---------------------------------------------------------------------------
#
# pytest exits 0 when every test it collected skipped, so a lane whose tests all
# skip for want of a runtime, an extra or a key reports green over nothing. The
# lanes below load scripts/ci/pytest_plugins/no_skips.py on their pytest steps,
# which fails the session on a skip and names it in a ``::error::`` annotation.
# What the plugin counts, under xdist too, is pinned by
# tests/scripts/test_no_skips_plugin.py; this pins that each lane loads it.

NO_SKIPS_PLUGIN_DIR = "scripts/ci/pytest_plugins"
#: Absolute, so a step's ``working-directory`` cannot hide the plugin from pytest.
NO_SKIPS_PLUGIN_PATH = "${{ github.workspace }}/" + NO_SKIPS_PLUGIN_DIR
_NO_SKIPS_LOAD = re.compile(r"(?:^|\s)-p\s+no_skips(?=\s|$)")
_NO_SKIPS_MESSAGE = re.compile(r'--no-skips-message\s+"[^"]+"')
_NO_SKIPS_PARTIAL = "--no-skips-allow-partial"
#: Each skip-gated job to the pytest steps its gate holds; ``None`` is every pytest step.
NO_SKIPS_GATED: dict[str, tuple[str, ...] | None] = {
    # Its container-backed suites skip by design on a runner without the image.
    BROWSER_AGENT_JOB: ("Run the watchdog browser suite",),
    NO_MODEL_JOB: None,
    RECORD_E2E_JOB: None,
    GCHAT_JOB: None,
    TEAMS_JOB: None,
    PRIVSPLIT_JOB: None,
    DOCKERFILE_AGENT_JOB: None,
    FULL_CHAIN_JOB: None,
    TARGET_SWITCH_AGENTIC_JOB: None,
    VA_LIVE_JOB: None,
    "agentic-per-preset": None,
    E2E_TESTS_JOB: None,
    DISPATCH_STACK_JOB: None,
    NEXTCLOUD_JOB: None,
    # One template step for every stack cell; a graph cell whose n10s jar is missing would skip.
    STACK_JOB: None,
}
#: The lanes whose gate tolerates a partial skip, so only a session that skipped
#: everything reds. privilege-split's audit module carries documented per-test
#: guards; ``e2e-tests`` runs the rest of tests/e2e/, whose skips are by design on
#: CI: the paid provider × model matrix is opt-in (OSPREY_LLM_MATRIX_ENABLE), the
#: proxy round-trip skips upstreams CI holds no key for, and the ARIEL scenarios
#: need a logbook backend no runner provisions (62 skipped beside 92 passed on a
#: green dispatch run).
NO_SKIPS_PARTIAL_JOBS = frozenset({PRIVSPLIT_JOB, E2E_TESTS_JOB})


def _shell_code(run: str) -> str:
    """*run* with continuation lines joined and comment lines dropped."""
    joined = re.sub(r"\\\n\s*", " ", run)
    return "\n".join(line for line in joined.splitlines() if not line.strip().startswith("#"))


def _no_skips_steps(wf: dict[str, Any], job_id: str) -> list[dict[str, Any]]:
    names = NO_SKIPS_GATED[job_id]
    steps = _jobs(wf)[job_id]["steps"]
    if names is None:
        return [s for s in steps if _PYTEST_RUN.search(_shell_code(str(s.get("run", ""))))]
    return [s for s in steps if s.get("name") in names]


def _no_skips_errors(wf: dict[str, Any], job_id: str) -> list[str]:
    """Why *job_id*'s gate would let a skipped test pass, one line per finding."""
    job = _jobs(wf)[job_id]
    steps = _no_skips_steps(wf, job_id)
    names = NO_SKIPS_GATED[job_id]
    if not steps or (names is not None and len(steps) != len(names)):
        return [f"{job_id}: the gated pytest steps {names or '(every one)'} are not all there"]
    errors = []
    for step in steps:
        where = f"{job_id} / {step.get('name')}"
        code = _shell_code(str(step.get("run", "")))
        calls = [line for line in code.splitlines() if _PYTEST_RUN.search(line)]
        if not calls:
            errors.append(f"{where}: runs no pytest")
        for call in calls:
            if not _NO_SKIPS_LOAD.search(call):
                errors.append(f"{where}: does not load `-p no_skips`")
            if not _NO_SKIPS_MESSAGE.search(call):
                errors.append(f"{where}: says nothing when the gate passes (--no-skips-message)")
            if (_NO_SKIPS_PARTIAL in call) != (job_id in NO_SKIPS_PARTIAL_JOBS):
                errors.append(
                    f"{where}: {_NO_SKIPS_PARTIAL} only in {sorted(NO_SKIPS_PARTIAL_JOBS)}"
                )
            if "||" in call or "set +e" in code or step.get("continue-on-error"):
                errors.append(f"{where}: the gate must fail the job, not just print")
        path = (_resolved_env(wf, job, step, "PYTHONPATH") or "").split(":")
        if NO_SKIPS_PLUGIN_PATH not in path:
            errors.append(f"{where}: PYTHONPATH must hold {NO_SKIPS_PLUGIN_PATH} for -p no_skips")
    return errors


def test_skip_gated_lanes_fail_on_any_skipped_test(workflow: dict[str, Any]) -> None:
    """Every gated lane loads the plugin on every pytest step it gates, where
    the plugin can be imported, with nothing swallowing the session's exit."""
    assert (REPO_ROOT / NO_SKIPS_PLUGIN_DIR / "no_skips.py").is_file()
    errors = [e for job_id in NO_SKIPS_GATED for e in _no_skips_errors(workflow, job_id)]
    assert errors == [], "\n".join(errors)
    loading = sorted(
        job_id
        for job_id, job in _jobs(workflow).items()
        if any(_NO_SKIPS_LOAD.search(_shell_code(str(s.get("run", "")))) for s in job["steps"])
    )
    assert loading == sorted(NO_SKIPS_GATED), "register every skip-gated lane in NO_SKIPS_GATED"


def _no_skips_lane_per_class() -> list[str]:
    """One skip-gated lane per lane class (``Lane.why``): the class's first in NO_SKIPS_GATED."""
    why = {lane.job: lane.why for lane in check_set.LANES}
    first: dict[str, str] = {}
    for job_id in NO_SKIPS_GATED:
        first.setdefault(why[job_id], job_id)
    return list(first.values())


def _first_gated_step(wf: dict[str, Any], job_id: str) -> dict[str, Any]:
    return _no_skips_steps(wf, job_id)[0]


@pytest.mark.parametrize("job_id", _no_skips_lane_per_class())
def test_skip_gated_lanes__mutation_drops_the_plugin(job_id: str) -> None:
    mutated = _load_workflow()
    step = _first_gated_step(mutated, job_id)
    step["run"] = re.sub(r"-p\s+no_skips", "", step["run"])
    with pytest.raises(AssertionError, match="does not load"):
        test_skip_gated_lanes_fail_on_any_skipped_test(mutated)


@pytest.mark.parametrize("job_id", _no_skips_lane_per_class())
def test_skip_gated_lanes__mutation_swallows_the_exit(job_id: str) -> None:
    mutated = _load_workflow()
    step = _first_gated_step(mutated, job_id)
    step["run"] = step["run"].rstrip() + " || true\n"
    with pytest.raises(AssertionError, match="must fail the job"):
        test_skip_gated_lanes_fail_on_any_skipped_test(mutated)


@pytest.mark.parametrize("job_id", _no_skips_lane_per_class())
def test_skip_gated_lanes__mutation_drops_the_plugin_path(job_id: str) -> None:
    mutated = _load_workflow()
    del _first_gated_step(mutated, job_id)["env"]["PYTHONPATH"]
    with pytest.raises(AssertionError, match="PYTHONPATH"):
        test_skip_gated_lanes_fail_on_any_skipped_test(mutated)


def test_skip_gated_lanes__mutation_uses_a_relative_plugin_path() -> None:
    mutated = _load_workflow()
    _first_gated_step(mutated, STACK_JOB)["env"]["PYTHONPATH"] = NO_SKIPS_PLUGIN_DIR
    with pytest.raises(AssertionError, match="PYTHONPATH must hold"):
        test_skip_gated_lanes_fail_on_any_skipped_test(mutated)


def test_skip_gated_lanes__mutation_tolerates_partial_skips() -> None:
    mutated = _load_workflow()
    step = _first_gated_step(mutated, DOCKERFILE_AGENT_JOB)
    step["run"] = step["run"].rstrip() + f" {_NO_SKIPS_PARTIAL}\n"
    with pytest.raises(AssertionError, match="only in"):
        test_skip_gated_lanes_fail_on_any_skipped_test(mutated)


def test_skip_gated_lanes__mutation_adds_an_ungated_pytest_step() -> None:
    """A new pytest step in a gated lane is gated too, or the lane can skip its way to green."""
    mutated = _load_workflow()
    _jobs(mutated)[GCHAT_JOB]["steps"].insert(
        -1, {"name": "Run more", "run": "uv run pytest tests/e2e/test_more.py -v\n"}
    )
    with pytest.raises(AssertionError, match="does not load"):
        test_skip_gated_lanes_fail_on_any_skipped_test(mutated)


def test_skip_gated_lanes__mutation_gates_an_unregistered_lane() -> None:
    with mock.patch.dict(NO_SKIPS_GATED):
        del NO_SKIPS_GATED[GCHAT_JOB]
        with pytest.raises(AssertionError, match="register every skip-gated lane"):
            test_skip_gated_lanes_fail_on_any_skipped_test(_load_workflow())


def test_every_spending_lane_and_stack_cell_fails_on_any_skipped_test(
    workflow: dict[str, Any],
) -> None:
    """A spending lane that skips its way to green spent nothing to prove nothing,
    and a stack cell that skips proves no stack. Each is gated, and no stack or
    dispatch-stack cell switches the gate off through its matrix values."""
    ungated = sorted(SPENDING_JOBS - set(NO_SKIPS_GATED))
    assert ungated == [], f"spending lanes without the no-skips gate: {ungated}"
    for job_id in (STACK_JOB, DISPATCH_STACK_JOB):
        assert job_id in NO_SKIPS_GATED and NO_SKIPS_GATED[job_id] is None
        cells = _cells(_jobs(workflow)[job_id])
        opted_out = sorted(str(c.get("lane")) for c in cells if "no_skips" in json.dumps(c))
        assert opted_out == [], f"stack cells that touch the no-skips gate: {opted_out}"


def test_every_spending_lane_and_stack_cell__mutation_drops_a_spending_lane() -> None:
    with mock.patch.dict(NO_SKIPS_GATED):
        del NO_SKIPS_GATED[NEXTCLOUD_JOB]
        with pytest.raises(AssertionError, match="spending lanes without"):
            test_every_spending_lane_and_stack_cell_fails_on_any_skipped_test(_load_workflow())


@pytest.mark.parametrize("job_id", [STACK_JOB, DISPATCH_STACK_JOB])
def test_every_spending_lane_and_stack_cell__mutation_opts_a_cell_out(job_id: str) -> None:
    mutated = _load_workflow()
    cell = _jobs(mutated)[job_id]["strategy"]["matrix"]["include"][-1]
    cell["pytest_args"] = "-p no:no_skips"
    with pytest.raises(AssertionError, match="stack cells that touch"):
        test_every_spending_lane_and_stack_cell_fails_on_any_skipped_test(mutated)


# ---------------------------------------------------------------------------
# `compat_matrix.py` reads the tags reachable from HEAD and refuses a
# shallow checkout. A job that calls it after the default one-commit checkout
# fails on its first run; in release.yml that run is a pushed release tag.
# ---------------------------------------------------------------------------


def _jobs_calling_the_compat_matrix_shallow(documents: dict[str, dict[str, Any]]) -> list[str]:
    """``<workflow>:<job>`` for each job that calls the script without full history."""
    shallow: list[str] = []
    for path, document in documents.items():
        for job_id, job in (document.get("jobs") or {}).items():
            steps = job.get("steps") or []
            if not any("compat_matrix.py" in str(s.get("run", "")) for s in steps):
                continue
            checkouts = [s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@")]
            if not any((s.get("with") or {}).get("fetch-depth") == 0 for s in checkouts):
                shallow.append(f"{path}:{job_id}")
    return sorted(shallow)


def test_every_job_that_reads_the_compat_matrix_checks_out_full_history() -> None:
    shallow = _jobs_calling_the_compat_matrix_shallow(_github_documents())
    assert shallow == [], f"jobs calling compat_matrix.py on a shallow checkout: {shallow}"


def test_every_job_that_reads_the_compat_matrix__mutation_drops_the_depth() -> None:
    documents = _github_documents()
    release = documents[".github/workflows/release.yml"]
    for step in release["jobs"]["verify-component-floors"]["steps"]:
        if str(step.get("uses", "")).startswith("actions/checkout@"):
            step["with"].pop("fetch-depth", None)
    assert _jobs_calling_the_compat_matrix_shallow(documents) == [
        ".github/workflows/release.yml:verify-component-floors"
    ]


# ---------------------------------------------------------------------------
# The engine package's lane: the suite on the host without PyORBIT3, the same
# suite and the acceptance suite in the package's test image, the wheel kept.
# ---------------------------------------------------------------------------

PYORBIT_JOB = "osprey-pyorbit"
PYORBIT_IMAGE_DIR = REPO_ROOT / "packages" / "osprey-pyorbit" / "tests" / "image"
PYORBIT_RUN = PYORBIT_IMAGE_DIR / "run.sh"
PYORBIT_CONTAINERFILE = PYORBIT_IMAGE_DIR / "Containerfile"
#: PyORBIT3's tag 3.1, the commit the engine is built and verified against.
PYORBIT_COMMIT = "51f0568f166cbc256f80f1b839617cd784b2e0d6"
PYORBIT_ACCEPTANCE = "tests/engines/pyorbit_acceptance"


def _pyorbit_steps(wf: dict[str, Any]) -> list[dict[str, Any]]:
    return _jobs(wf)[PYORBIT_JOB]["steps"]


def _pyorbit_step_running(wf: dict[str, Any], needle: str) -> tuple[int, dict[str, Any]]:
    hits = [
        (index, step)
        for index, step in enumerate(_pyorbit_steps(wf))
        if needle in str(step.get("run", ""))
    ]
    assert len(hits) == 1, f"want one {PYORBIT_JOB} step running {needle!r}, got {len(hits)}"
    return hits[0]


def test_the_pyorbit_lane_runs_on_amd64_and_gates_the_merge(workflow: dict[str, Any]) -> None:
    job = _jobs(workflow)[PYORBIT_JOB]
    assert job["runs-on"] == "ubuntu-latest"
    assert PYORBIT_JOB in _jobs(workflow)[GATE_JOB]["needs"]


def test_the_pyorbit_lane_installs_the_package_without_the_framework_or_pyorbit3(
    workflow: dict[str, Any],
) -> None:
    sync, _ = _pyorbit_step_running(workflow, "uv sync")
    _, refuse = _pyorbit_step_running(workflow, "find_spec")
    host, step = _pyorbit_step_running(workflow, "pytest -c packages/osprey-pyorbit/pyproject.toml")
    assert "uv sync --locked --package osprey-pyorbit" in _pyorbit_steps(workflow)[sync]["run"]
    for held in ("'osprey'", "'orbit'", "'osprey-framework'", "'pyorbit3'"):
        assert held in refuse["run"], held
    assert sync < host
    assert "packages/osprey-pyorbit/tests" in step["run"]
    assert "-m" not in shlex.split(step["run"]), "the host suite deselects nothing; it skips"


def test_the_pyorbit_lane_runs_the_package_and_acceptance_suites_in_the_image(
    workflow: dict[str, Any],
) -> None:
    _, step = _pyorbit_step_running(workflow, "tests/image/run.sh")
    assert "packages/osprey-pyorbit/tests" in step["run"]
    assert PYORBIT_ACCEPTANCE in step["run"]
    assert step["env"]["OSPREY_PYORBIT_CACHE_FROM"].startswith("type=local,src=")
    assert step["env"]["OSPREY_PYORBIT_CACHE_TO"].startswith("type=local,dest=")


def test_the_pyorbit_lane_saves_its_layer_cache_only_from_main(workflow: dict[str, Any]) -> None:
    saves = [
        step
        for step in _pyorbit_steps(workflow)
        if str(step.get("uses", "")).startswith("actions/cache/save@")
    ]
    assert len(saves) == 1
    assert saves[0]["if"] == "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    restores = [
        step
        for step in _pyorbit_steps(workflow)
        if str(step.get("uses", "")).startswith("actions/cache/restore@")
    ]
    assert len(restores) == 1 and "if" not in restores[0]


def test_the_pyorbit_lane_uploads_the_wheel_it_builds(workflow: dict[str, Any]) -> None:
    build, step = _pyorbit_step_running(workflow, "uv build --package osprey-pyorbit")
    assert "twine check" in step["run"]
    uploads = [
        (index, step)
        for index, step in enumerate(_pyorbit_steps(workflow))
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert len(uploads) == 1
    index, upload = uploads[0]
    assert index > build
    assert upload["with"]["path"] == "dist/osprey_pyorbit-*.whl"
    assert upload["with"]["if-no-files-found"] == "error"


# ---------------------------------------------------------------------------
# The dt4acc engine package's lane: the suite with dt4acc-lib and without the
# framework, the wheel kept, then the machine fixture with every package.
# ---------------------------------------------------------------------------

DT4ACC_JOB = "osprey-dt4acc"
DT4ACC_FIXTURE_TEST = "tests/facility/test_dt4acc_machine_fixture.py"


def _dt4acc_steps(wf: dict[str, Any]) -> list[dict[str, Any]]:
    return _jobs(wf)[DT4ACC_JOB]["steps"]


def _dt4acc_step_running(wf: dict[str, Any], needle: str) -> tuple[int, dict[str, Any]]:
    hits = [
        (index, step)
        for index, step in enumerate(_dt4acc_steps(wf))
        if needle in str(step.get("run", ""))
    ]
    assert len(hits) == 1, f"want one {DT4ACC_JOB} step running {needle!r}, got {len(hits)}"
    return hits[0]


def test_the_dt4acc_lane_runs_on_amd64_requires_the_library_and_gates_the_merge(
    workflow: dict[str, Any],
) -> None:
    job = _jobs(workflow)[DT4ACC_JOB]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["env"]["OSPREY_DT4ACC_REQUIRE_LIB"] == "1"
    assert DT4ACC_JOB in _jobs(workflow)[GATE_JOB]["needs"]
    assert not any("image" in str(step.get("run", "")) for step in _dt4acc_steps(workflow))


def test_the_dt4acc_lane_runs_the_suite_with_the_library_and_without_the_framework(
    workflow: dict[str, Any],
) -> None:
    sync, step = _dt4acc_step_running(workflow, "--package osprey-dt4acc --group lib")
    assert "uv sync --locked --package osprey-dt4acc --group lib" in step["run"]
    refuse, step = _dt4acc_step_running(workflow, "find_spec")
    for held in ("'osprey'", "'osprey-framework'"):
        assert held in step["run"], held
    host, step = _dt4acc_step_running(workflow, "pytest -c packages/osprey-dt4acc/pyproject.toml")
    assert "packages/osprey-dt4acc/tests" in step["run"]
    assert "--no-sync" in step["run"]
    assert "-m" not in shlex.split(step["run"]), "the suite deselects nothing"
    full, _ = _dt4acc_step_running(workflow, "uv sync --locked --all-packages")
    assert sync < refuse < host < full


def test_the_dt4acc_lane_uploads_the_wheel_it_builds_before_installing_the_framework(
    workflow: dict[str, Any],
) -> None:
    build, step = _dt4acc_step_running(workflow, "uv build --package osprey-dt4acc")
    assert "twine check" in step["run"]
    uploads = [
        (index, step)
        for index, step in enumerate(_dt4acc_steps(workflow))
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert len(uploads) == 1
    index, upload = uploads[0]
    assert index > build
    assert upload["with"]["path"] == "dist/osprey_dt4acc-*.whl"
    assert upload["with"]["if-no-files-found"] == "error"
    syncs = [
        index
        for index, step in enumerate(_dt4acc_steps(workflow))
        if "uv sync" in str(step.get("run", ""))
    ]
    assert len(syncs) == 2 and syncs[0] < build < syncs[1]


def test_the_dt4acc_lane_runs_the_machine_fixture_with_every_package_and_the_library(
    workflow: dict[str, Any],
) -> None:
    full, step = _dt4acc_step_running(workflow, "uv sync --locked --all-packages")
    assert "--group lib" in step["run"] and "--extra dev" in step["run"]
    fixture, step = _dt4acc_step_running(workflow, DT4ACC_FIXTURE_TEST)
    assert "uv run --locked --all-packages --group lib --extra dev" in step["run"]
    assert full < fixture


def test_the_pyorbit_image_builds_pyorbit3_at_its_pinned_commit_with_a_checksum() -> None:
    text = PYORBIT_CONTAINERFILE.read_text(encoding="utf-8")
    assert f"ARG PYORBIT_COMMIT={PYORBIT_COMMIT}\n" in text
    assert re.search(r"^ARG PYORBIT_SHA256=[0-9a-f]{64}$", text, re.M)
    assert re.search(r"^ADD --checksum=sha256:\$\{PYORBIT_SHA256\}", text, re.M)
    assert "libfftw3-dev" in text and "libfftw3-double3" in text
    assert "uv sync --locked --extra dev" in text


# The in-container script runs for real under bash, with `docker` and `python`
# replaced by recorders: what is pinned is what run.sh executes, not its text.
_RECORDING_DOCKER = """#!/usr/bin/env bash
# `docker run --rm IMAGE bash -c SCRIPT NAME ARG...` runs SCRIPT here.
printf '%s\\0' "$@" > "$RECORD_DIR/docker"
[ "$1" = run ] || exit 97
shift 3
exec "$@"
"""

_RECORDING_PYTHON = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$RECORD_DIR/python"
case "$*" in
    "-c import orbit.core") exit "${ORBIT_STATUS:-0}" ;;
    *pyorbit_acceptance*) exit "${REPO_STATUS:-0}" ;;
    *) exit "${PACKAGE_STATUS:-0}" ;;
esac
"""


def _run_pyorbit_runner(
    tmp_path: Path, *args: str, **statuses: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", _RECORDING_DOCKER), ("python", _RECORDING_PYTHON)):
        stub = bin_dir / name
        stub.write_text(body, encoding="utf-8")
        stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "RECORD_DIR": str(tmp_path),
        **statuses,
    }
    result = subprocess.run(
        ["bash", str(PYORBIT_RUN), "--no-build", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    calls_file = tmp_path / "python"
    calls = calls_file.read_text(encoding="utf-8").splitlines() if calls_file.exists() else []
    return result, calls


def test_the_pyorbit_runner_runs_the_package_suite_under_the_package_config(
    tmp_path: Path,
) -> None:
    result, calls = _run_pyorbit_runner(tmp_path)
    assert result.returncode == 0, result.stderr
    assert calls == [
        "-c import orbit.core",
        "-m pytest -c packages/osprey-pyorbit/pyproject.toml packages/osprey-pyorbit/tests",
    ]


def test_the_pyorbit_runner_runs_repository_targets_under_the_root_config(
    tmp_path: Path,
) -> None:
    result, calls = _run_pyorbit_runner(
        tmp_path,
        "./packages/osprey-pyorbit/tests/osprey_pyorbit_tests/test_imports.py",
        PYORBIT_ACCEPTANCE,
        "--",
        "-n",
        "4",
    )
    assert result.returncode == 0, result.stderr
    assert calls == [
        "-c import orbit.core",
        "-m pytest -c packages/osprey-pyorbit/pyproject.toml "
        "packages/osprey-pyorbit/tests/osprey_pyorbit_tests/test_imports.py -n 4",
        f"-m pytest {PYORBIT_ACCEPTANCE} -n 4",
    ]


@pytest.mark.parametrize("failing", ["PACKAGE_STATUS", "REPO_STATUS"])
def test_the_pyorbit_runner_fails_when_either_group_fails_and_runs_both(
    tmp_path: Path, failing: str
) -> None:
    result, calls = _run_pyorbit_runner(
        tmp_path, "packages/osprey-pyorbit/tests", PYORBIT_ACCEPTANCE, **{failing: "1"}
    )
    assert result.returncode != 0
    assert len([call for call in calls if call.startswith("-m pytest")]) == 2


def test_the_pyorbit_runner_refuses_an_image_where_orbit_does_not_import(
    tmp_path: Path,
) -> None:
    """A test that skips without PyORBIT3 must never skip in the image."""
    result, calls = _run_pyorbit_runner(tmp_path, ORBIT_STATUS="1")
    assert result.returncode != 0
    assert "PyORBIT3 does not import" in result.stderr
    assert not [call for call in calls if call.startswith("-m pytest")]


def test_the_pyorbit_runner_refuses_an_unknown_option(tmp_path: Path) -> None:
    result, calls = _run_pyorbit_runner(tmp_path, "-x")
    assert result.returncode == 2
    assert "pytest options go after --" in result.stderr
    assert calls == []
