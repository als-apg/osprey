"""The workflows' security posture and release gates, read from the parsed YAML.

What these hold: every external action is pinned by commit; no ``${{ }}``
expression is pasted into a ``run:`` script; every ``uv sync`` is locked; a
lane that spends model money runs only under the ``full-ci`` label or the
revalidation dispatch, and a lane without the secret stays without it; only
the baseline push job can write; the nightly and the CANOPY contract keep
their credentials away from repository code; a release publishes only past
its gates, upstream, with the OIDC scope on the one publishing job; and every
lane a release gate requires is a ci.yml job rendered under the name the gate
looks for.

Everything loads the workflow with ``yaml.safe_load`` and asserts against the
parsed structure, never a text match. YAML 1.1 parses the bare ``on:`` key to
the Python boolean ``True``; this module never indexes ``workflow["on"]``.
"""

from __future__ import annotations

import copy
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
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

import pytest
import yaml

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

#: The stack lanes' matrix job; each old lane id below names one of its cells (``lane:``).
STACK_JOB = "stack-e2e"
TILED_JOB = "tiled-roundtrip-e2e"
VA_JOB = "va-substrate-equivalence-e2e"
SECRET_TOKEN = "secrets.ALS_APG_API_KEY"
ORM_JOB = "orm-roundtrip-e2e"
QUEUE_JOB = "bluesky-queue-e2e"
ARCHIVER_JOB = "archiver-world-e2e"
DEPLOY_CACHE_WARMUP_JOB = "deploy-cache-warmup"
TWO_SHAPE_JOB = "two-shape-boot-e2e"
BENCHMARKS_JOB = "benchmarks"
TIER2_JOB = BENCHMARKS_JOB
TEAMS_JOB = "teams-slack-bridge-e2e"

NO_MODEL_JOB = "e2e-no-model"
#: One call of the check command in a step's script, up to the shell operator
#: that ends it. ``2>&1`` is a redirection of the call, not an operator.
_CHECK_CALL_RE = re.compile(
    r"(?:uv run python|python3) " + re.escape(CHECK_SCRIPT) + r"(?P<args>(?:2>&1|[^|&;\n#])*)"
)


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


#: The job that pushes what BROWSER_AGENT_JOB rendered: the one job holding a write scope.
BASELINE_PUSH_JOB = "visual-baselines-push"


TESTS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TESTS_ROOT.parent


DOCKERFILE_E2E_JOB = "dockerfile-e2e"


DEPLOY_JOB = "deploy-e2e"
_DEPENDABOT_GUARD = "github.event.pull_request.user.login != 'dependabot[bot]'"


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


def test_no_uv_run_relocks() -> None:
    """Every `uv run` that would lock and sync on its own runs after the job's
    `uv sync --locked`, or carries a flag under which it re-locks nothing. A
    local action's commands count where its caller runs it: the virtual
    accelerator's build action runs a bare `uv run`, held by its callers'
    locked syncs."""
    assert _runs_before_a_locked_sync(_github_documents()) == []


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


def test_spending_lanes_name_no_base_ref(workflow: dict[str, Any]) -> None:
    """The label is the only pull-request gate on a spending lane: no clause
    names the base branch. Widening the workflow trigger to another base
    therefore cannot start a spending lane on an unlabeled pull request."""
    scoped = sorted(job for job in SPENDING_JOBS if "base.ref" in _jobs(workflow)[job]["if"])
    assert scoped == [], f"spending lanes whose if: names a base ref: {scoped}"


#: The push job's one step of its own: pure git, it skips the push when the branch moved.
BASELINE_HEAD_GUARD = "Skip the commit if the branch moved past the rendered commit"
_PUSH_JOB_ACTIONS = (
    "actions/checkout@",
    "actions/download-artifact@",
    "stefanzweifel/git-auto-commit-action@",
)


def _write_scopes(wf: dict[str, Any]) -> dict[str, set[str]]:
    """``{job: write scopes}`` for each job of *wf* that holds any."""
    return {
        name: scopes
        for name, job in wf["jobs"].items()
        if (scopes := {s for s, v in (job.get("permissions") or {}).items() if v == "write"})
    }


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


def test_every_cell_of_a_spending_matrix_job_is_a_spending_lane(
    workflow: dict[str, Any] | None = None,
) -> None:
    """A job hosting spending lanes is never one lane: each cell is a spending
    lane of its own, so the gates require it by its own prefix, and a cell
    LANES does not name would be a cell no gate requires."""
    wf = workflow if workflow is not None else _load_workflow()
    hosted: dict[str, set[str]] = {}
    for lane in check_set.LANES:
        if lane.id != lane.job:
            hosted.setdefault(lane.job, set()).add(lane.id)
    assert hosted, "no job hosts several lanes: drop this test with the last one"
    for job_id, ids in hosted.items():
        spending = {i for i in ids if i in SPENDING_PREFIXES}
        if not spending:
            continue
        assert spending == ids, f"{job_id}: only {sorted(spending)} of its lanes spend"
        lanes = {_cell_lane(job_id, cell) for cell in _cells(_jobs(wf)[job_id])}
        assert lanes == ids, f"{job_id}: cells {sorted(lanes)} but LANES names {sorted(ids)}"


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


WORKFLOWS_DIR = CI_YML.parent


PUBLISH_JOB = "publish-to-pypi"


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


PACKAGE_RELEASE_YML = RELEASE_YML.with_name("release-package.yml")
PACKAGE_GATE_JOB = "verify-ci"
PACKAGE_BUILD_JOB = "build"
PACKAGE_INSTALL_JOB = "verify-install"
RELEASE_STREAMS_PATH = REPO_ROOT / "scripts" / "ci" / "release_streams.py"
#: The version every stream's tag is resolved at below.
TAGGED = "2026.12.0"
PACKAGE_ENVIRONMENTS = {
    "connectors": "pypi-connectors",
    "facility": "pypi-facility",
}
PACKAGE_DISTS = {
    "connectors": "osprey-connectors",
    "facility": "osprey-facility",
}
#: The lanes each stream's gate requires: the always-on lanes that prove the
#: package and, for a stream with a compatibility contract, its compat lane and
#: the framework at its floor. Facility also requires the framework at the
#: connectors floor, the lane in which HEAD facility runs at its own floor.
#: Both streams require the same jobs: the unit shards, the checks, the package
#: suites and the compatibility job.
PACKAGE_LANES = dict.fromkeys(
    ("connectors", "facility"), frozenset({"test", "checks", "package-suites", "compat"})
)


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


def _python3_on_path(tmp_path: Path) -> str:
    """A PATH whose ``python3`` is this interpreter (a runner's bare python3)."""
    shim = tmp_path / "python3-shim"
    shim.mkdir(exist_ok=True)
    link = shim / "python3"
    if not link.exists():
        link.symlink_to(sys.executable)
    return f"{shim}{os.pathsep}{os.environ['PATH']}"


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


GRAPH_RESEED_JOB = "graph-reseed-e2e"


RELEASE_STREAMS_SCRIPT = REPO_ROOT / "scripts" / "ci" / "release_streams.py"
NIGHTLY_YML = REPO_ROOT / ".github" / "workflows" / "compat-nightly.yml"


def _load_script(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # the frozen dataclasses resolve their module
    spec.loader.exec_module(module)
    return module


def _release_streams() -> Any:
    return _load_script("_wiring_release_streams", RELEASE_STREAMS_SCRIPT)


COMPAT_STREAMS = tuple(s.key for s in _release_streams().STREAMS if s.compat)


def _load_nightly() -> dict[str, Any]:
    return yaml.safe_load(NIGHTLY_YML.read_text())


@pytest.fixture()
def nightly() -> dict[str, Any]:
    return _load_nightly()


def _required_lane_problems(wf: dict[str, Any]) -> list[str]:
    """Each stream's required lane that is not a ci.yml job of that rendered
    name the gate waits for."""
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
    return problems


def test_every_streams_required_lanes_are_ci_jobs_of_their_names(
    workflow: dict[str, Any],
) -> None:
    assert _required_lane_problems(workflow) == []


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


CANOPY_CONTRACT_JOB = "canopy-contract"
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


def test_canopy_contract_token_reaches_only_env(workflow: dict[str, Any]) -> None:
    """A secret interpolated into `run:` is written into the script file the
    runner executes; through `env:` it stays a shell variable."""
    leaking = [run for run in _canopy_run_blocks(workflow) if "${{ secrets." in run]
    assert leaking == [], f"'{CANOPY_CONTRACT_JOB}' interpolates a secret into run: {leaking}"
    for step_id in ("credential", CANOPY_CONTRACT_FETCH_STEP):
        assert _canopy_step(workflow, step_id)["env"].get("TOKEN") == (
            "${{ secrets.CANOPY_READ_TOKEN }}"
        ), f"the {step_id} step must take the read credential through env: TOKEN"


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


QMD_WARMUP_CONDITION = "github.event_name == 'push' && github.ref == 'refs/heads/main'"


CANCEL_JOB = "stop-on-failed-cheap-lane"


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


# ---------------------------------------------------------------------------
# The merge queue: what a pull request does not run, the queue does

_OWN_REPO = "als-apg/osprey"


def _event(name: str, **pull_request: Any) -> dict[str, Any]:
    """The ``github`` context of one event, as far as the job conditions read it."""
    return {"event_name": name, "ref": "", "event": {"pull_request": pull_request}}


def _pull(login: str = "someone", repo: str = _OWN_REPO, base_ref: str = "main") -> dict[str, Any]:
    """An unlabelled pull request."""
    head, base = {"repo": {"full_name": repo}}, {"ref": base_ref}
    return _event("pull_request", user={"login": login}, head=head, base=base, labels=[])


MERGE_GROUP = _event("merge_group")
_CONDITION_TOKEN = re.compile(
    r"\s*(?:(?P<op>&&|\|\||==|!=|!|[(),])|(?P<text>'[^']*')|(?P<name>[A-Za-z_][\w.*-]*))"
)


def _runs_on(job: dict[str, Any], github: dict[str, Any]) -> bool:
    """Whether *job*'s ``if:`` holds for *github*, its needs having succeeded.

    The operators are Python's under other names; a context name becomes its value, a
    missing one the empty string, as GitHub reads it. A name or a function this does not
    know is an error, never a guess.
    """
    text = str(job.get("if", "true")).strip().removeprefix("${{").removesuffix("}}").strip()
    operators = {"&&": " and ", "||": " or ", "!": " not "}
    functions = {
        "contains": lambda items, item: item in items,
        "startsWith": lambda text, prefix: text.startswith(prefix),
        "always": lambda: True,
        "cancelled": lambda: False,
    }
    python, position = "", 0
    while position < len(text):
        token = _CONDITION_TOKEN.match(text, position)
        assert token, f"cannot read the condition at {text[position:]!r}"
        position = token.end()
        name = token["name"]
        if token["op"]:
            python += operators.get(token["op"], token["op"])
        elif token["text"]:
            python += token["text"]
        elif name in functions:
            python += name
        elif name == "true":
            python += "True"
        elif name == "github.event.pull_request.labels.*.name":
            python += repr(github["event"]["pull_request"].get("labels", []))
        elif name.startswith("inputs."):
            python += "''"
        elif name.startswith("needs."):
            python += "'success'"
        else:
            assert name == "github.repository" or name.startswith("github."), name
            value: Any = {**github, "repository": _OWN_REPO}
            for part in name.split(".")[1:]:
                value = value.get(part, "") if isinstance(value, dict) else ""
            python += repr(value)
    return bool(eval(python, {"__builtins__": {}}, functions))


def _gate(wf: dict[str, Any]) -> dict[str, Any]:
    return _jobs(wf)["all-checks-passed"]


def _queue_lanes(wf: dict[str, Any]) -> set[str]:
    return set(_gate(wf)["steps"][0]["env"]["QUEUE_LANES"].split())


def test_the_queue_runs_exactly_the_lanes_its_gate_requires(workflow: dict[str, Any]) -> None:
    """A lane the queue starts and the gate does not require could be skipped unseen; one
    the gate requires and the queue does not start would block every merge."""
    needs = _gate(workflow)["needs"]
    started = {job for job in needs if _runs_on(_jobs(workflow)[job], MERGE_GROUP)}
    assert started == _queue_lanes(workflow)
    outside = {job for job, body in _jobs(workflow).items() if _runs_on(body, MERGE_GROUP)}
    assert outside - started == {"all-checks-passed"}


def test_the_queue_spends_no_model_and_holds_no_secret(workflow: dict[str, Any]) -> None:
    lanes = _queue_lanes(workflow)
    assert lanes & SPENDING_JOBS == set()
    assert [job for job in sorted(lanes) if "secrets." in json.dumps(_jobs(workflow)[job])] == []


@pytest.mark.parametrize("login", ["someone", "dependabot[bot]"])
def test_no_lane_reaches_main_unrun(workflow: dict[str, Any], login: str) -> None:
    """Every required job runs on the pull request or in the queue, but for the
    model-spending lanes, which the label and the nightly run."""
    unrun = {
        job
        for job in _gate(workflow)["needs"]
        if not _runs_on(_jobs(workflow)[job], _pull(login))
        and not _runs_on(_jobs(workflow)[job], MERGE_GROUP)
    }
    # The push job needs a baseline to have been rendered, and is no check.
    assert unrun - {BASELINE_PUSH_JOB} == SPENDING_JOBS


def test_the_multi_user_lifecycle_runs_docker_on_the_pull_request_and_podman_in_the_queue(
    workflow: dict[str, Any],
) -> None:
    runtime = _jobs(workflow)["multi-user-deploy-lifecycle-e2e"]["strategy"]["matrix"]["runtime"]
    queue_arm = "github.event_name == 'merge_group' && '[\"podman\"]' ||"
    assert runtime.startswith(f"${{{{ fromJSON({queue_arm}")


def _gate_passes(wf: dict[str, Any], event: str, results: dict[str, str], **env: str) -> bool:
    """Whether the gate's own script passes *results*, every other job having succeeded."""
    needs = {job: {"result": results.get(job, "success")} for job in _gate(wf)["needs"]}
    (step,) = _gate(wf)["steps"]
    values = {
        "NEEDS": json.dumps(needs),
        "EVENT_NAME": event,
        "REVALIDATE": "false",
        "EPIC_PR": "false",
        **env,
    }
    done = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={
            "PATH": os.environ["PATH"],
            "PR_AUTHOR": "",
            "HEAD_BRANCH": "",
            "PR_NUMBER": "",
            "HAS_FULL_CI": "false",
            "QUEUE_LANES": step["env"]["QUEUE_LANES"],
            **values,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    assert (done.returncode == 0) == ("All CI checks passed" in done.stdout), done.stderr
    return done.returncode == 0


def test_the_gate_in_the_queue_refuses_a_lane_that_did_not_succeed(
    workflow: dict[str, Any],
) -> None:
    """A skipped required check counts as passed on GitHub, so only this script stands
    between a queue lane that never started and the merge."""
    lanes = _queue_lanes(workflow)
    skipped = {job: "skipped" for job in _gate(workflow)["needs"] if job not in lanes}
    assert _gate_passes(workflow, "merge_group", skipped)
    for lane in sorted(lanes):
        assert not _gate_passes(workflow, "merge_group", {**skipped, lane: "skipped"}), lane
    for result in ("failure", "cancelled"):
        assert not _gate_passes(workflow, "merge_group", {**skipped, "stack-e2e": result})


#: Runs for pull requests into main only, on origin/main too.
MAIN_ONLY_LANE = "multi-user-deploy-lifecycle-e2e"


@pytest.mark.parametrize("login", ["someone", "dependabot[bot]"])
def test_an_epic_pull_request_runs_the_queue_lanes_itself(
    workflow: dict[str, Any], login: str
) -> None:
    """An epic branch has no merge queue, so its pull requests run every lane but the
    model-spending ones and the one main keeps to itself, and the gate requires them."""
    epic = _pull(login, base_ref="epic/some-epic")
    unrun = {job for job in _gate(workflow)["needs"] if not _runs_on(_jobs(workflow)[job], epic)}
    assert unrun - {BASELINE_PUSH_JOB} == SPENDING_JOBS | {MAIN_ONLY_LANE}
    passes = functools.partial(_gate_passes, workflow, "pull_request", EPIC_PR="true")
    skipped = dict.fromkeys(unrun, "skipped")
    assert passes(skipped)
    for lane in sorted(_queue_lanes(workflow) - unrun):
        assert not passes({**skipped, lane: "skipped"}), lane


def _runs_the_pyorbit_image_suite(wf: dict[str, Any], tmp_path: Path, **env: str) -> bool:
    """What the deciding step answers for a change that touches nothing of the engine."""
    steps = _jobs(wf)["engine-packages"]["steps"]
    (decide,) = [step for step in steps if step.get("id") == "image"]
    git = tmp_path / "git"
    git.write_text("#!/bin/sh\nexit 0\n")  # `git diff --quiet`: no difference
    git.chmod(0o755)
    output = tmp_path / "output"
    output.write_text("")
    subprocess.run(
        ["bash", "-e", "-c", decide["run"]],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GITHUB_OUTPUT": str(output),
            "HAS_FULL_CI": "false",
            **env,
        },
        check=True,
        capture_output=True,
    )
    return {"run=true": True, "run=false": False}[output.read_text().strip()]


@pytest.mark.parametrize(
    ("event", "base", "runs"),
    [
        ("merge_group", "origin/", True),
        ("pull_request", "origin/epic/some-epic", True),
        ("pull_request", "origin/main", False),
    ],
)
def test_the_pyorbit_image_suite_is_left_out_only_on_a_pull_request_into_main(
    workflow: dict[str, Any], tmp_path: Path, event: str, base: str, runs: bool
) -> None:
    """The queue's gate reads the job's result, and the job succeeds without the suite."""
    assert _runs_the_pyorbit_image_suite(workflow, tmp_path, EVENT_NAME=event, BASE=base) == runs
    suite = [
        step
        for step in _jobs(workflow)["engine-packages"]["steps"]
        if "OSPREY_PYORBIT_CACHE_TO" in step.get("env", {})
    ]
    assert [step["if"] for step in suite] == ["steps.image.outputs.run == 'true'"]
    assert "engine-packages" in _queue_lanes(workflow)


def test_the_gate_reports_on_a_cancelled_queue_run(workflow: dict[str, Any]) -> None:
    assert _gate(workflow)["if"] == "${{ !cancelled() || github.event_name == 'merge_group' }}"


def test_the_gate_outside_the_queue(workflow: dict[str, Any]) -> None:
    """A pull request's skips pass and its failures do not; a revalidation runs every
    lane, but for the baseline push."""
    assert _gate_passes(workflow, "pull_request", {"stack-e2e": "skipped"})
    assert not _gate_passes(workflow, "pull_request", {"test": "failure"})
    dispatch = functools.partial(_gate_passes, workflow, "workflow_dispatch", REVALIDATE="true")
    assert dispatch({BASELINE_PUSH_JOB: "skipped"})
    assert not dispatch({BASELINE_PUSH_JOB: "failure"})
    assert not dispatch({"stack-e2e": "skipped"})
