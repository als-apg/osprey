"""MCP execution adapter — bridges the execute tool to the subprocess backend.

Agent-authored Python runs in exactly one place: a host subprocess wrapped by
:class:`~osprey.services.python_executor.execution.wrapper.ExecutionWrapper`,
which adds the limits monkeypatch, process isolation, and a timeout.

The outcome of a run is read from the record the wrapper persists
(``execution_metadata.json``) rather than from the child's exit status or its
pipes. That record is also what tells a timeout apart from a sandbox that ran
its script and then failed to exit: a killed child that left a record ran to
completion — and may have written to the machine — so it is reported from the
record, and only a child with no record is reported as a timeout.

The interpreter for that subprocess follows the *project venv* convention (see
:func:`resolve_agent_interpreter`), which is deliberately different from how
OSPREY-runtime processes (MCP servers, hooks) pick their interpreter: those
derive ``sys.executable`` so ``osprey`` stays importable, while agent code runs
in whatever environment the project installed for it.
"""

import ast
import asyncio
import contextlib
import io
import json
import logging
import math
import os
import re
import signal
import sys
import time
import tokenize
import traceback
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osprey.audit import posture
from osprey.mcp_server.approval_record import (
    APPROVAL_CONFIG_INVALID,
    APPROVAL_MISSING,
    PROMPTED_APPROVERS,
    Refusal,
    approval_ask_stamp,
    require_approval_record,
)
from osprey.mcp_server.sandbox_env import (
    PERIMETER_DENY_PORTS_ENV,
    PERIMETER_MARKER_ENV,
    configured_child_env_passthrough,
    scrub_sandbox_child_env,
)
from osprey.stores.artifact_manifest import (
    MAX_COLLECTED_ENTRIES,
    MAX_COLLECTED_TOTAL_BYTES,
    collect_artifacts,
    is_collectable_file,
)
from osprey.utils.execution_method import EXECUTION_METHOD_SUBPROCESS
from osprey.utils.workspace import NO_PROTECTED_PATHS_CONSEQUENCE, source_zone_entries
from osprey_connectors import posture_store
from osprey_connectors.config import get_facility_timezone
from osprey_connectors.posture_env import POSTURE_ENV_VAR
from osprey_connectors.safety_file import SHARED_FILE_MODE, atomic_replace, ensure_shared_dir

if TYPE_CHECKING:
    from osprey_connectors.control_context import ControlContext

logger = logging.getLogger("osprey.mcp_server.python_executor.executor")

# The sandbox child's environment policy lives in osprey.mcp_server.sandbox_env
# (imported above), never here. Two processes spawn agent-authored Python — this
# module and the lighter visualization sandbox in
# osprey.mcp_server.workspace.execution.sandbox_executor — and both must hand
# their child the same environment, so the allowlist, the credential scrub, the
# web-terminal address book and the perimeter-stamp names are defined once,
# there, and used under that one spelling here.

#: The one marker value that means "open"; anything else leaves the stamp inert.
#: Local to the reader, not the shared module: this is how the stamp is PARSED,
#: and the parse has exactly one call site.
_PERIMETER_OPEN_VALUE = "open"

#: The profile SOURCE zone, as repo-root-relative paths: ``profile.yml`` and
#: everything a build reads to produce a project — the ``agent/`` group of
#: convention directories, the ``project/`` verbatim mirror, the layer
#: and application directories, the saved preset copy under ``.osprey/``, and
#: the source files beside them. Executed code may not write into any of it, in
#: any execution mode: rewriting the profile is how a run changes what the
#: *next* run is allowed to do, which is a different boundary from the
#: control-system one and is not something readwrite approval buys.
#:
#: The top-level name each source-zone row of :mod:`osprey.repo_layout` occupies
#: at the deployment root, in declaration order, then the names earlier releases
#: kept sources under. A group such as ``agent`` is protected whole; a former
#: name stays protected because a repo ``osprey upgrade`` has not brought forward
#: still holds its sources there. The build's convention table
#: and its source-zone table are views of the same rows, so an entry added to
#: the source zone there is protected here without an edit. The declaration is
#: a leaf below ``osprey.cli`` and is read directly: importing the CLI would run
#: the whole Click command group inside the MCP server on every execution. The
#: guard refuses a write under any of these paths, so their order never changes
#: a decision; it only picks which root a static refusal names when a relative
#: path matches two of them.
PROFILE_SOURCE_ENTRIES: tuple[str, ...] = source_zone_entries()

#: The target stamp carried into the sandbox. These two names are the routing
#: contract between this module (the only writer of the stamp) and
#: :mod:`osprey.runtime` (its only reader); the same literals are spelled there
#: as ``ENV_CONTROL_TARGET`` / ``ENV_CONTROL_TARGET_GENERATION``, and
#: ``tests/runtime/test_executor_target_stamp.py`` pins the spellings equal.
ENV_CONTROL_TARGET = "OSPREY_CONTROL_TARGET"
ENV_CONTROL_TARGET_GENERATION = "OSPREY_CONTROL_TARGET_GENERATION"

#: Every name the stamp occupies. Cleared together on every launch, stamped or
#: not, so no inherited name survives into a sandbox that did not earn it.
#: :data:`ENV_LAUNCH_POSTURE` is deliberately NOT a member: it is stamped on
#: every launch, including the unstamped one, so it is never cleared.
_STAMP_ENV_NAMES = (
    ENV_CONTROL_TARGET,
    ENV_CONTROL_TARGET_GENERATION,
)

#: The per-target write posture the run was LAUNCHED under, stamped into the
#: sandbox environment and recorded in the in-flight marker. The format and the
#: reading side belong to
#: :mod:`osprey_connectors.posture_store`, which is where the sandbox's own
#: reference monitor asks the question; the name is imported from there rather
#: than re-spelled, because unlike the stamps above this one is read by a
#: module this process can import.
ENV_LAUNCH_POSTURE = posture_store.LAUNCH_POSTURE_ENV_VAR

#: The in-flight marker contract, spelled here and restated in
#: :mod:`osprey.mcp_server.control_system.tools.control_target`, which reads
#: these files from the other MCP server process.
#: ``tests/mcp_server/test_control_target_set.py`` pins the two spellings equal;
#: neither process imports the other for two string constants.
INFLIGHT_FILE_PREFIX = "exec_inflight_"
INFLIGHT_FILE_SUFFIX = ".json"

#: Which kind of client this process's markers describe. The reader names the
#: busy client from it, and the other surfaces that hold a marker — a notebook
#: cell above all — spell their own. Restated rather than imported for the same
#: reason as the file names above:
#: :data:`~osprey.mcp_server.control_system.target_eligibility.SURFACE_PYTHON_EXECUTOR`
#: is the reader's copy and ``tests/mcp_server/test_target_eligibility.py`` pins
#: the two equal.
INFLIGHT_SURFACE = "python_executor"

#: What :attr:`ExecutionResult.control_target` records for a run that carried no
#: stamp: the sandbox resolved its connector from the deployment config alone.
CONTROL_TARGET_BASELINE = "baseline"

#: :attr:`ExecutionResult.failure_kind` for a run that never started: reading the
#: config, creating the execution folder, loading the limits validator, or
#: spawning the interpreter failed. Nothing in the submitted code ran, so the
#: fault is the sandbox's, not the code's.
FAILURE_KIND_SETUP = "setup"
#: :attr:`ExecutionResult.failure_kind` for a run the sandbox killed at the
#: configured timeout.
FAILURE_KIND_TIMEOUT = "timeout"
#: :attr:`ExecutionResult.failure_kind` for a run that was never admitted
#: because the deployment is mid-switch: a controls server is between two
#: targets, so a sandbox stamped now could reach whichever one that server
#: happens to be holding. Nothing ran, and the answer is to run it again once
#: the switch lands — which is what makes it neither a setup failure (the
#: service is healthy) nor a script error (the code is fine).
FAILURE_KIND_SWITCH_IN_PROGRESS = "switch_in_progress"
#: :attr:`ExecutionResult.failure_kind` for a run that was never admitted
#: because the login has no control target: the record names none, so there is
#: no machine to stamp the sandbox with, and nothing falls back to the default.
FAILURE_KIND_NO_CONTROL_TARGET = "no_control_target"
#: :attr:`ExecutionResult.failure_kind` for a guarded call that was never
#: admitted: its tool needs an approval record (a governed tool always does),
#: and the approval hook left no matching record for this call. Nothing ran.
FAILURE_KIND_APPROVAL_MISSING = APPROVAL_MISSING
#: :attr:`ExecutionResult.failure_kind` for a readwrite run refused because the
#: rendered ``config.yml`` states an approval switch that is not true or false,
#: or an ``approval`` section that is not a mapping. Nothing ran, and calling
#: again cannot help: the fix is in the deployment's profile.
FAILURE_KIND_APPROVAL_CONFIG_INVALID = APPROVAL_CONFIG_INVALID
#: :attr:`ExecutionResult.failure_kind` for a readwrite run that did not start
#: because another guarded run holds its control target's lock. Nothing in the
#: submitted code ran; the error message names the holder's pid and start time.
#: Spelled like the sandbox wrapper's failure kind for the same refusal.
FAILURE_KIND_GUARDED_RUN_BUSY = "guarded_run_busy"
#: :attr:`ExecutionResult.failure_kind` for a run admitted after its code review
#: was skipped: the review was spared because :func:`admission_refusal` saw the
#: run declined, and by the launch the decline no longer held (a switch landed,
#: the target moved). Nothing ran, and calling again reviews it.
FAILURE_KIND_UNREVIEWED = "unreviewed"
#: :attr:`ExecutionResult.failure_kind` for a run refused because the
#: deployment's build output does not carry the protected-path list (see
#: :func:`read_run_protected_entries`). Nothing ran, and calling again cannot
#: help: the fix is ``osprey build``.
FAILURE_KIND_NO_PROTECTED_PATHS = "no_protected_paths"

#: The refusal for :data:`FAILURE_KIND_UNREVIEWED`.
UNREVIEWED_REFUSAL = (
    "not run: the code review was skipped because this run was about to be declined, and "
    "by the launch it no longer was (unreviewed). Call the tool again so the review can run."
)

#: Every :attr:`ExecutionResult.failure_kind` of a run whose submitted code never started.
NOT_STARTED_FAILURE_KINDS = frozenset(
    {
        FAILURE_KIND_SETUP,
        FAILURE_KIND_SWITCH_IN_PROGRESS,
        FAILURE_KIND_NO_CONTROL_TARGET,
        FAILURE_KIND_APPROVAL_MISSING,
        FAILURE_KIND_APPROVAL_CONFIG_INVALID,
        FAILURE_KIND_GUARDED_RUN_BUSY,
        FAILURE_KIND_UNREVIEWED,
        FAILURE_KIND_NO_PROTECTED_PATHS,
    }
)

#: Upper bound, in seconds, on winding down a cancelled run that has no finite
#: deadline: how long its child gets to exit after ``SIGINT`` before it is
#: killed, and how long reaping a killed child may take. A run WITH a deadline
#: is given the time left to it instead, so a cancel never cuts a run's own
#: clean exit shorter than the timeout that run was granted; a cancel that lands
#: at or after that deadline has no time left, and its child is killed at once.
CANCEL_DRAIN_CAP_S = 30.0

#: Seconds a run that reached its timeout gets to end on its own after
#: ``SIGINT`` before it is killed. The interrupt is the one a cancel sends: the
#: script's own handlers run (a measurement writes its setpoints back), the
#: wrapper records the run and releases the run lock.
TIMEOUT_INTERRUPT_GRACE_S = 30.0

#: Seconds a cancelled run's pipes get, after its child has exited, to deliver
#: what is still in them. A child's pipes normally close with it; this bounds
#: the wait when a descendant inherited them and holds them open.
_CANCEL_PIPE_GRACE_S = 1.0

#: Poll interval, in seconds, for a cancelled run's child to exit.
_CANCEL_EXIT_POLL_S = 0.02

#: Bytes per read while a cancelled run's pipes are drained.
_CANCEL_READ_CHUNK = 65536


@dataclass
class ExecutionResult:
    """Structured result from code execution via the adapter."""

    success: bool
    stdout: str
    stderr: str
    figures: list[Path] = field(default_factory=list)
    artifacts: list[dict] = field(default_factory=list)
    execution_method_used: str = EXECUTION_METHOD_SUBPROCESS
    execution_time_seconds: float | None = None
    error_message: str | None = None
    #: The control-system target this run was actually routed to — ``live``,
    #: ``va``, or :data:`CONTROL_TARGET_BASELINE` when no recorded control target
    #: was resolvable and the sandbox fell back to the deployment config.
    control_target: str = CONTROL_TARGET_BASELINE
    #: Why a failed run failed, when the sandbox itself is the reason:
    #: :data:`FAILURE_KIND_SETUP`, :data:`FAILURE_KIND_TIMEOUT`,
    #: :data:`FAILURE_KIND_SWITCH_IN_PROGRESS`,
    #: :data:`FAILURE_KIND_APPROVAL_MISSING`,
    #: :data:`FAILURE_KIND_APPROVAL_CONFIG_INVALID`,
    #: :data:`FAILURE_KIND_GUARDED_RUN_BUSY`,
    #: :data:`FAILURE_KIND_UNREVIEWED` or
    #: :data:`FAILURE_KIND_NO_PROTECTED_PATHS`. ``None`` for
    #: a run that started and whose own code raised — the only failure the
    #: submitted code can be blamed for. The response builder reads this to
    #: class the error envelope: a dead backend is an infrastructure outage,
    #: not a bug in the user's script.
    failure_kind: str | None = None
    #: Every channel the run's ``osprey.runtime`` attempted to write, in first
    #: attempt order and without repeats, read from the ledger the wrapper keeps
    #: in the execution folder. Filled after a timeout too — a killed run's
    #: ledger holds the attempts it reached. Empty for a readonly run and for a
    #: run that never started.
    written_channels: list[str] = field(default_factory=list)
    #: The folder the run executed in, for a run that ran its script; the files
    #: a tool reads back from its own run are named under it. ``None`` for a
    #: run that never started.
    execution_folder: Path | None = None
    #: The process id of the sandbox child this run started; ``None`` for a
    #: run that never started its child.
    pid: int | None = None
    #: What the code review said to the agent about a run it let proceed; ``None``
    #: when no review ran or it had nothing to say.
    code_review: str | None = None


def execution_timeout_seconds(value: object) -> float:
    """The configured execution timeout as a finite, positive number of seconds.

    The executor's kill at this timeout is the run's one time bound, so a run
    with no bound does not start: a bool, a non-number, a non-finite or a
    non-positive value raises.

    Raises:
        ValueError: The value is not a finite, positive number; the message
            names ``python_executor.execution_timeout_seconds`` and the value.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"python_executor.execution_timeout_seconds is {value!r}; "
            "it must be a finite, positive number of seconds"
        )
    return float(value)


def _read_config() -> dict:
    """Read execution-related config values from config.yml.

    Returns:
        dict: ``execution_method`` (always the resolved backend name, never the
        raw config string) and ``timeout``, always a finite, positive float in
        seconds; an absent key takes the shared default.

    Raises:
        ValueError: ``execution.execution_method`` is unknown, or
            ``python_executor.execution_timeout_seconds`` is not a finite,
            positive number (an explicit null included).
    """
    from osprey.utils.execution_method import (
        DEFAULT_EXECUTION_TIMEOUT_SECONDS,
        resolve_execution_method,
    )
    from osprey_connectors.workspace import load_osprey_config

    config = load_osprey_config()

    return {
        "execution_method": resolve_execution_method(config),
        "timeout": execution_timeout_seconds(
            config.get("python_executor", {}).get(
                "execution_timeout_seconds", DEFAULT_EXECUTION_TIMEOUT_SECONDS
            )
        ),
    }


def _resolve_project_root() -> Path:
    """Resolve the deployment repo root.

    This is the directory that contains ``var/agent_data/``, ``build/``, and
    ``.env``. Used as the subprocess ``cwd`` so that relative workspace paths
    (e.g. ``var/agent_data/data/002_archiver_read.json``) resolve correctly.

    Resolved directly rather than by taking the parent of the agent-data root:
    that only ever agreed with the repo root while the data directory sat
    exactly one level below it, which stopped being true when it moved under
    ``var/`` and was never true for a project that relocated it.
    """
    from osprey_connectors.workspace import load_osprey_config, resolve_project_root

    return resolve_project_root(load_osprey_config())


class ProtectedPathsRefusal(Exception):
    """A deployment's build output does not carry the protected-path list.

    Raised by :func:`read_run_protected_entries` before any child process
    starts. ``str(exc)`` is the whole refusal, naming ``osprey build``.
    """


def read_run_protected_entries(project_root: Path | None = None) -> tuple[str, ...]:
    """Return the protected-path entries one run is guarded by, or refuse.

    Called once per execution request, at its outermost entry, and the result
    is handed on to the pre-run check and to the guard. For a deployment — a
    resolved project root that holds ``profile.yml`` — the configuration file
    at the resolved location is read and parsed directly, never taken from the
    process-lifetime configuration cache, so a rebuild is seen by the next run
    without a restart. Outside a deployment there is no build to refuse, and
    the loaded configuration's entries are used when it carries a well-formed
    list; otherwise none.

    Args:
        project_root: The project root when the caller has already resolved
            one; ``None`` resolves it with :func:`_resolve_project_root`.

    Returns:
        The entries as written, possibly empty — an empty list is a valid set.

    Raises:
        ProtectedPathsRefusal: The project is a deployment and its
            configuration file is missing, unreadable or unparseable, or
            lacks the key, or carries it malformed.
    """
    from osprey.utils.workspace import (
        PROFILE_FILENAME,
        load_protected_paths,
        read_protected_paths,
    )
    from osprey_connectors.workspace import load_osprey_config, resolve_config_path

    root = project_root if project_root is not None else _resolve_project_root()
    if not (Path(root) / PROFILE_FILENAME).is_file():
        reading = read_protected_paths(load_osprey_config())
        return reading.entries if reading.present else ()

    entries, what = load_protected_paths(resolve_config_path())
    if what is None:
        return entries
    raise ProtectedPathsRefusal(
        f"not run: {what}, so the paths this deployment's profile names cannot be "
        f"protected; {NO_PROTECTED_PATHS_CONSEQUENCE}. Run `osprey build`, then call again."
    )


def _backstop_protected_entries(
    project_root: Path | None,
) -> tuple[tuple[str, ...], ExecutionResult | None]:
    """Read the entries for a run that was not handed any.

    Returns:
        ``(entries, None)`` to proceed, or ``((), result)`` with the
        :data:`FAILURE_KIND_NO_PROTECTED_PATHS` result to return instead.
    """
    try:
        return read_run_protected_entries(project_root), None
    except ProtectedPathsRefusal as refusal:
        message = str(refusal)
        return (), ExecutionResult(
            success=False,
            stdout="",
            stderr=message,
            execution_method_used=EXECUTION_METHOD_SUBPROCESS,
            error_message=message,
            failure_kind=FAILURE_KIND_NO_PROTECTED_PATHS,
        )


def resolve_protected_roots(
    project_root: Path | None = None,
    *,
    entries: Iterable[str],
    permitted_roots: Iterable[Path] | None = None,
) -> tuple[Path, ...]:
    """Resolve the paths executed code may not write into, in any mode.

    Six groups, all anchored on the deployment repo root:

    * The **render zone** (``build/``). Every ``osprey build`` re-creates it
      wholesale, so a write there is either lost at the next build or, worse,
      survives as a rendered config nobody wrote — the rendered ``config.yml``
      that the next run reads its own permissions out of lives here.
    * The **profile source set** (:data:`PROFILE_SOURCE_ENTRIES`) — what the
      build reads to produce that render.
    * The **pre-upgrade audit tree**
      (:data:`~osprey.utils.workspace.PRE_UPGRADE_AUDIT_RELPATH`), the
      ledger a deployment kept before the agent record. Nothing writes it, and
      it stays protected: a run that could rewrite it could erase or forge the
      evidence of what an earlier agent was refused.
    * The **agent-record roots** (``var/spool``, ``var/agent_record``,
      ``var/state`` and ``var/archive``): the spool the record is ingested
      from, the embedded record itself, the per-container state that holds the
      sidecar's revocations, and the archive — the lasting half of the audit
      trail, holding the same facts as the record. Each is written by OSPREY
      processes and never by executed code, which could otherwise forge or
      erase entries.
    * The **runtime-minted material**
      (:data:`~osprey.utils.workspace.RUNTIME_DIR_RELPATH`): the certificates
      ``osprey up`` mints for the containers it starts. Executed code that could
      replace them could swap the keys a running stack trusts.
    * The **paths the profile names** (*entries*, the build-written
      :data:`~osprey.utils.workspace.PROTECTED_PATHS_CONFIG_KEY` set): every
      input the deployment's agent reads its instructions, code or data from.
      Each is anchored by
      :func:`~osprey.utils.workspace.protected_roots_from_entries`; one that
      holds an unset placeholder or lands in a permitted root protects
      nothing. They are a separate argument rather than additions to
      :data:`PROFILE_SOURCE_ENTRIES`, which also bounds where
      ``code_review.prompt`` may sit and must not widen with them.

    Entries that do not exist yet are included on purpose: a repo without a
    ``tiers/`` directory is one where creating it is exactly the write to
    refuse.

    ``.env`` is not in this set because the secrets zone is refused on the read
    side as well, by :func:`resolve_secret_roots` and the guard's secret check;
    this set remains writes only.

    Args:
        project_root: Repo root. Defaults to the resolved project root.
        entries: The entries of the deployment's protected-path set, as
            :func:`~osprey.utils.workspace.read_protected_paths` returned them;
            empty for a project that carries none.
        permitted_roots: The roots agent code may write, against which the
            entries are anchored. Resolved by :func:`resolve_permitted_roots`
            when not given and there are entries to anchor.

    Returns:
        Absolute, resolved paths — de-duplicated, order preserved. The child
        gets these as literals and never re-derives them.
    """
    from osprey.utils.workspace import protected_write_roots

    root = Path(project_root) if project_root is not None else _resolve_project_root()
    root = root.resolve()
    entries = tuple(entries)
    permitted: Iterable[Path] = ()
    if entries:
        permitted = (
            tuple(permitted_roots) if permitted_roots is not None else resolve_permitted_roots(root)
        )
    return protected_write_roots(
        root,
        source_entries=PROFILE_SOURCE_ENTRIES,
        entries=entries,
        permitted_roots=permitted,
    )


def resolve_permitted_roots(
    project_root: Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[Path, ...]:
    """Resolve the paths carved back out of the protected set.

    The agent-data root is the agent's own zone — memory, sessions, artifacts,
    the data files an analysis leaves behind — and it is durable by design. It
    is read through :func:`~osprey_connectors.workspace.agent_data_base_dir`
    rather than assumed to be ``var/agent_data``, because a project may move it,
    and a moved data root that stopped being writable would break the agent's
    ordinary work with a safety message.

    The execution folder is *not* here: it does not exist until the run starts,
    so the wrapper adds it (see
    :meth:`~osprey.services.python_executor.execution.wrapper.ExecutionWrapper._get_filesystem_guard`).

    Args:
        project_root: Repo root. Defaults to the resolved project root.
        config: Loaded config mapping. Loaded here when not supplied.

    Returns:
        Absolute, resolved paths.
    """
    from osprey.utils.workspace import permitted_write_roots
    from osprey_connectors.workspace import load_osprey_config

    root = Path(project_root) if project_root is not None else _resolve_project_root()
    if config is None:
        config = load_osprey_config()

    return permitted_write_roots(root, config)


def resolve_secret_roots(project_root: Path | None = None) -> tuple[Path, ...]:
    """Resolve the directories whose env-chain files executed code may not open.

    These are where the env chain lives: the repo root, and the directory of
    the rendered ``config.yml``, which is the root in a container layout — the
    same two places :func:`osprey.mcp_env.load_dotenv_from_project` looks. The
    guard refuses a ``.env`` or ``.env.*`` file at any depth under either, for
    read and write, in every mode.

    Args:
        project_root: Repo root. Defaults to the resolved project root.

    Returns:
        Absolute, resolved paths — de-duplicated, order preserved.
    """
    from osprey_connectors.workspace import resolve_config_path

    root = Path(project_root) if project_root is not None else _resolve_project_root()
    return tuple(dict.fromkeys((root.resolve(), resolve_config_path().resolve().parent)))


def resolve_agent_interpreter(project_root: Path | None = None) -> Path:
    """Resolve the Python interpreter that runs agent-authored code.

    Agent code runs in the project's own virtual environment when the project
    ships one, so the packages an operator installed for their analysis code are
    the packages agent code can import. When there is no project venv, agent code
    falls back to the interpreter running OSPREY itself.

    This is *only* for agent code. OSPREY-runtime processes (MCP server launch
    commands, hook commands, registry substitution) must keep deriving
    ``sys.executable`` so that ``osprey`` stays importable.

    Args:
        project_root: Project directory to look for ``.venv`` in. Defaults to the
            resolved project root (the parent of the workspace root).

    Returns:
        Path: ``<project_root>/.venv/bin/python`` when it exists, otherwise
        :data:`sys.executable`.
    """
    if project_root is None:
        try:
            project_root = _resolve_project_root()
        except Exception:  # pragma: no cover - defensive: never fail resolution
            logger.debug("Project root not resolvable; using sys.executable", exc_info=True)
            return Path(sys.executable)

    venv_python = Path(project_root) / ".venv" / "bin" / "python"
    if venv_python.exists():
        return venv_python
    return Path(sys.executable)


def _create_execution_folder() -> Path:
    """Create a folder under the workspace, named for the facility-zone start time."""
    from osprey_connectors.workspace import resolve_agent_data_root

    base = resolve_agent_data_root() / "data" / "python_executions"
    base.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(get_facility_timezone()).strftime("%Y%m%d_%H%M%S")
    folder_name = f"{timestamp}_{uuid.uuid4().hex[:8]}"
    folder = base / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "figures").mkdir(exist_ok=True)
    return folder


def _load_limits_validator(target: str | None):
    """Load the LimitsValidator for the target this run is stamped against.

    The limits posture is per control target, so the policy embedded in the
    sandbox has to be the posture of the machine the sandbox will reach —
    resolved from the same target the stamp carries, not from a second look at
    the config.

    Args:
        target: The control target, as
            :func:`_apply_target_stamp` resolved it. A target that names no
            machine on this deployment gets the deployment-wide block, which is
            what the baseline is.

    Returns:
        An enforcing validator, a fail-safe one that blocks every write, or
        ``None`` when limits checking is off for this posture or the
        configuration could not be read at all.

        A configuration broken beyond that documented-unavailable set — a
        ``ValueError``, ``yaml.YAMLError`` or ``IsADirectoryError`` out of the
        config loader — is deliberately left to propagate and fail the
        execution (``execute_code`` turns it into a ``FAILURE_KIND_SETUP``
        result) rather than running agent code unchecked against a deployment
        that asked for checking. That is the opposite of
        :func:`_target_is_resolvable`, which swallows everything on purpose:
        an unstampable target costs the run only its target, while an
        unreadable limits posture would cost it the guard.

    Raises:
        TypeError: Propagated from ``from_config`` — a call that states the
            posture twice is a bug in this module, and answering it with a
            ``None`` validator would run the sandbox unchecked on a deployment
            that asked for checking.
    """
    try:
        from osprey_connectors.control_system import LimitsValidator

        return LimitsValidator.from_config(target=target)
    except (ImportError, FileNotFoundError, KeyError, RuntimeError):
        # Exactly the errors `from_config` documents as "configuration is not
        # available", plus the import itself failing. A blanket `except` here
        # would also swallow the TypeError it raises for a caller that states
        # the posture twice, turning that bug into a silently unvalidated run.
        logger.debug("Limits validator not available", exc_info=True)
        return None


class _SwitchInProgress(Exception):
    """A run that cannot be admitted because the deployment is mid-switch.

    Carries the controls servers responsible so the refusal can name them:
    an operator reading it has to know which process has to finish, or be
    killed, before execution resumes. Raised by :func:`_apply_target_stamp`
    and turned into an :class:`ExecutionResult` by :func:`_execute_via_local`
    — never seen outside this module.
    """

    def __init__(self, pids: tuple[int, ...]) -> None:
        self.pids = pids
        super().__init__(switch_in_progress_message(pids))


class _NoControlTarget(_SwitchInProgress):
    """A run that cannot be admitted because the login has no control target.

    Handled where :class:`_SwitchInProgress` is, with its own
    :attr:`failure_kind`, so the run is declined in the start's own words
    rather than stamped with the deployment's default.
    """

    failure_kind = FAILURE_KIND_NO_CONTROL_TARGET

    def __init__(self, sentence: str) -> None:
        self.pids = ()
        Exception.__init__(self, f"{FAILURE_KIND_NO_CONTROL_TARGET}. {sentence}")


def switch_in_progress_message(pids: tuple[int, ...]) -> str:
    """The refusal text for a run declined while a switch is in flight.

    Opens with the machine-readable ``switch_in_progress:<pids>`` token — the
    same shape the switch tool and the notebook kernel refuse with, so one
    string identifies the condition wherever it surfaces — and then says what
    an operator does about it.
    """
    named = ",".join(str(pid) for pid in pids) or "an unnamed server"
    return (
        f"switch_in_progress:{named}. A control-target switch is in flight on pid {named}, "
        "so nothing was executed. Re-run the code after the target switch completes."
    )


def _control_context_record() -> "ControlContext | None":
    """The deployment's control context, or ``None`` when there is none to read.

    One record per deployment instance, written by its owner and read by every
    client of it — this executor included. There is nothing to resolve and
    nothing to match: the file either parses or it does not.

    ``None`` (no agent-data root, no record, a record whose identity fields do
    not parse) means the run is stamped with nothing and reaches the deployment
    baseline. That is the same fail-closed outcome as having no state at all,
    and it is never a wrong target.

    Never raises — an unreadable state directory is the documented "state
    unavailable" outcome, not an execution failure.
    """
    try:
        from osprey_connectors import control_context

        return control_context.read_record()
    except Exception:
        logger.debug("Control context unavailable; execution runs unstamped", exc_info=True)
        return None


def _blocking_pids(record: "ControlContext") -> tuple[int, ...]:
    """The live controls servers that refuse this session a run on *record*.

    Empty when the fleet has settled, which is the only state a sandbox may be
    stamped in: while a server is applying a switch it is between two targets,
    and while THIS session's server has failed or is bound elsewhere, a run
    launched here would be pinned to a generation its own server never
    reached. The judgement itself is
    :func:`osprey_connectors.control_context.blocking_pids` — one
    implementation for the executor, the kernel's cell gate and the MCP write
    tools, so the three cannot disagree about what "settled" means.

    The session asked about is this process's own
    ``OSPREY_POSTURE_SESSION``. ``None`` — a bare ``claude``, a dispatch
    worker — owns no report, and is therefore held up only by a swap that is
    actually in flight, never by another session's failure.

    Failing to READ the fleet answers "nothing is blocking". The alternative is
    a deployment where a transient directory error refuses every execution, and
    the guarantee that a run cannot write to a machine nobody selected is not
    this check but the generation pin inside the sandbox, which is unaffected.
    """
    try:
        from osprey_connectors import control_context

        blocking: tuple[int, ...] = control_context.blocking_pids(
            record, control_context.live_reports(), posture.posture_session()
        )
        return blocking
    except Exception:
        logger.warning(
            "Could not check whether a control-target switch is in flight; "
            "the execution is admitted",
            exc_info=True,
        )
        return ()


def _target_is_resolvable(target: str) -> bool:
    """Whether this deployment can actually build a connector for *target*.

    The sandbox resolves the stamp through
    :func:`osprey_connectors.types.resolve_target`, which refuses ``live`` on a
    deployment that has never named its real machine — a development checkout
    on the simulator in process alone, say. Asking the same question here, against the same config the
    sandbox will read, keeps that refusal out of agent-authored code: an
    unresolvable target is declined at stamp time and the run proceeds on the
    baseline, instead of every execute() failing inside the sandbox on a
    ValueError the operator did not cause.

    A config that cannot be read at all also answers ``False``: not knowing
    whether the target resolves is not the same as knowing that it does.
    """
    try:
        from osprey_connectors.config import get_config_value
        from osprey_connectors.types import resolve_target

        section = get_config_value("control_system", {})
        resolve_target(section if isinstance(section, dict) else {}, target)
    except ValueError:
        logger.warning(
            "Control target %r is not resolvable on this deployment; execution runs unstamped",
            target,
        )
        return False
    except Exception:
        logger.debug(
            "Could not check target resolvability; execution runs unstamped", exc_info=True
        )
        return False
    return True


def _launch_posture(target: str | None) -> str:
    """The :data:`ENV_LAUNCH_POSTURE` value for a run about to start on *target*.

    The write verdict
    (:func:`~osprey_connectors.posture_store.write_verdict`) for *target* at the
    instant of launch, asked with the launch pin ignored — this IS the pin, and
    a pin that consulted itself would only ever echo the one this process
    inherited. That answer is pinned into the run rather than left to be
    re-asked. The verdict inside the sandbox still follows the operator, so a
    turn-off lands on the very next write; this pin is the other direction — a
    turn-on must not reach a run that started off, because the script is
    already running and nobody re-consented to what it does next. It reaches
    the next run.

    ``target`` is ``None`` for a run this executor could not place on a target,
    and the stamp then covers every target, sandboxed: the most restrictive
    answer, since there is no machine to ask the verdict about.

    Fails CLOSED. Every way of not being able to reach the verdict lands on
    ``sandbox``, which costs a readwrite run its control-system writes and
    costs a readonly run nothing — the trade every other reader in this
    contract makes.
    """
    permitted = False
    if target is not None:
        try:
            permitted = posture_store.write_verdict(
                posture.control_system_section(), target, ignore_launch_pin=True
            ).allowed
        except Exception:  # write_verdict never raises; an unreachable one grants nothing
            logger.warning(
                "Could not reach the write verdict for target %r; the run is launched sandboxed",
                target,
                exc_info=True,
            )
    value = posture_store.POSTURE_WRITES if permitted else posture_store.POSTURE_SANDBOX
    return posture_store.launch_posture_stamp(target, value)


def _apply_target_stamp(sandbox_env: dict[str, str]) -> str:
    """Stamp the deployment's control target into *sandbox_env*; return the target.

    The stamp is what routes the sandbox: :func:`osprey.runtime._get_connector`
    builds ``control_system.connector.<resolved type>`` from it, and the
    runtime's write path refuses once the generation moves under it.

    With no readable record — or a record naming a target this deployment
    cannot build — every stamp name is *removed* rather than left alone. This
    process's own environment can carry a stamp inherited from an ancestor, and
    passing that through would route agent code off a target this session never
    selected — the absence of a stamp has to mean "baseline", so it has to be
    spelled as absence.

    A record that IS readable is only stamped once the fleet has settled on it
    (:func:`_blocking_pids`). The generation the sandbox pins against has to be
    one the servers have actually reached; stamping mid-swap would hand the run
    a machine that is in the process of being taken away from it.

    :data:`ENV_LAUNCH_POSTURE` is stamped on BOTH paths, and is the one name
    here that is never removed: absence would read as "this run was never
    pinned", and an unstamped run is precisely the one whose target could not be
    named — the case the pin has to cover most restrictively, not least.

    Raises:
        _SwitchInProgress: When a live controls server refuses this session a
            run at the record's generation. Nothing is stamped and nothing has
            been spawned yet, so the caller answers with a failed
            :class:`ExecutionResult` rather than a half-configured sandbox.
    """
    # Every stamp name goes first: what this process inherited is never what
    # this run is entitled to, and the stamped path below re-adds exactly the
    # names it means.
    for name in _STAMP_ENV_NAMES:
        sandbox_env.pop(name, None)

    record = _control_context_record()
    if record is not None and record.target is None:
        from osprey.mcp_server.control_system.login_start import from_record

        no_target = from_record(record)
        raise _NoControlTarget("" if no_target is None else no_target.sentence)
    if record is not None and (blocking := _blocking_pids(record)):
        raise _SwitchInProgress(blocking)

    if record is None or record.target is None or not _target_is_resolvable(record.target):
        sandbox_env[ENV_LAUNCH_POSTURE] = _launch_posture(None)
        return CONTROL_TARGET_BASELINE

    target: str = record.target
    sandbox_env[ENV_CONTROL_TARGET] = target
    sandbox_env[ENV_CONTROL_TARGET_GENERATION] = str(record.generation)
    sandbox_env[ENV_LAUNCH_POSTURE] = _launch_posture(target)
    return target


def _check_approved_call(
    execution_mode: str,
    osprey_config: Mapping[str, Any],
    tool: str,
    approved: Mapping[str, str | None],
    *,
    control_target: str,
) -> Refusal | None:
    """Whether the call was approved, decided before it is spawned.

    A readonly run takes no run lock, and a tool that is not ask-capable
    (:func:`~osprey.cli.build_posture_check.ask_capable`) is put to nobody, so
    neither is checked. A governed tool is ask-capable whatever ``approval.*``
    says. An ask-capable call runs only when the approval hook's ask stamp for
    this tool call exists, names *tool*, and records every approved field the
    call carries with the same value — whichever approver filed it: a
    ``write_switch`` stamp from the ``allowed`` position is a record like a
    ``human`` one; the call must carry the target, ``pyaml_measure`` and
    ``pyaml_apply`` the view digest too
    (:func:`~osprey.mcp_server.approval_record.required_fields` for a guarded
    run), and that target must name the guarded-run directory
    *control_target* does. Nothing of the stamp reaches the sandbox. The
    record check is :func:`~osprey.mcp_server.approval_record.require_approval_record`;
    the guarded-run target check is this executor's own.

    Args:
        execution_mode: ``"readonly"`` or ``"readwrite"``.
        osprey_config: The rendered ``config.yml``.
        tool: The tool's short name, as ``approval.tools`` keys it.
        approved: The call's
            :data:`~osprey.mcp_server.approval_record.APPROVED_FIELDS`, ``None`` for an
            absent one.
        control_target: The target this run is stamped with.

    Returns:
        ``None`` when the call may run; else the
        :class:`~osprey.mcp_server.approval_record.Refusal` —
        ``approval_missing`` when a record is needed and the stamp is missing,
        names another tool, or disagrees with the call, or the call was
        approved for another target than the run's; ``approval_config_invalid``
        when the config states an ``approval.enabled`` that is not true or
        false, or an ``approval`` that is not a mapping.
    """
    if execution_mode != "readwrite":
        return None
    from osprey.cli.build_posture_check import ask_capable

    refusal = require_approval_record(tool, osprey_config, approved=approved, guarded_run=True)
    if refusal is not None:
        return refusal
    if not ask_capable(osprey_config, tool):
        return None
    approved_target = str(approved["approved_target"])
    approved_name = _guarded_run_name(approved_target)
    if approved_name is None or approved_name != _guarded_run_name(control_target):
        return Refusal(
            APPROVAL_MISSING,
            f"not run: this call was approved for target `{approved_target}`; the run is on "
            f"`{control_target}` (approval_missing). Call the tool again.",
        )
    return None


#: The tools whose code :func:`_check_store_path` reads: the code ``execute``
#: was given, and the file text ``execute_file`` is about to run.
STORE_PATH_TOOLS: frozenset[str] = frozenset({"execute", "execute_file"})

#: The refusal for store-naming code no person approved — no stamp, or a
#: ``write_switch`` one. The approval hook denies with the same words
#: (``osprey_approval._STORE_PATH_REASON``).
STORE_PATH_REFUSAL = (
    "not run: this code names the posture store, which only a call a person "
    "approves may touch, and no person is asked here (approval_missing). Remove "
    "the store's name from the code, or run it where approval asks."
)


def names_store(code: str) -> bool:
    """Whether *code* spells a path of the posture store, anywhere in its text.

    Case-sensitive. The record's file name counts wherever it stands. The
    directory's name counts as a whole word in a string literal, as Python
    reads it, or in a comment, so a path joined by a call or by ``/`` counts.
    It does not count as an identifier (a variable, a keyword argument),
    inside a longer name (a tool's name), or as the whole of a dict key, a
    subscript key or the key of a ``.get()`` call. Code that is not valid Python counts when the word is in
    it. A path assembled at run time is not caught.

    The names are :data:`~osprey_connectors.refusals.STORE_PATH_MARKERS`. The
    approval hook holds the same rule (``osprey_approval._names_store``); one
    case table pins both.
    """
    from osprey_connectors.refusals import STORE_PATH_MARKERS

    if not isinstance(code, str) or not code:
        return False
    directory, record = STORE_PATH_MARKERS
    if record in code:
        return True
    if directory not in code:
        return False
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(directory)}(?![A-Za-z0-9_])")
    try:
        tree = ast.parse(code)
        comments = [
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(code).readline)
            if tok.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, SyntaxError, ValueError):
        return True
    if any(word.search(comment) for comment in comments):
        return True
    keys: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys.update(id(key) for key in node.keys)
        elif isinstance(node, ast.Subscript):
            keys.add(id(node.slice))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
        ):
            keys.add(id(node.args[0]))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        value = node.value
        if isinstance(value, bytes):
            value = value.decode("latin-1")
        if not isinstance(value, str) or (id(node) in keys and value == directory):
            continue
        if word.search(value):
            return True
    return False


def _check_store_path(code: str, osprey_config: Mapping[str, Any], tool: str) -> Refusal | None:
    """Refuse store-naming code no person approved, in every execution mode.

    Separate from :func:`_check_approved_call`, which leaves readonly runs
    alone. Code that names the posture store (:func:`names_store`) runs only
    when the tool is ask-capable and the approval hook's ask stamp for this
    call names *tool* and was answered at a prompt: its ``approver`` is in
    :data:`~osprey.mcp_server.approval_record.PROMPTED_APPROVERS`. A
    ``write_switch`` stamp, filed at ``allowed`` with nobody asked, is a record
    for every other call but never for this one. An approval switch that is
    not a bool refuses first, as everywhere; then a dispatch run is refused
    before any stamp is read; then a tool that asks nobody; then a missing or
    unprompted stamp. Code that names no store is not checked here.

    Args:
        code: The code the run would execute (for ``execute_file``, the file's text).
        osprey_config: The rendered ``config.yml``.
        tool: The tool's short name, as ``approval.tools`` keys it.

    Returns:
        ``None`` when the code may run; else the
        :class:`~osprey.mcp_server.approval_record.Refusal` —
        ``approval_missing`` for store-naming code no person approved,
        ``approval_config_invalid`` when the config's approval switch is not
        true or false.
    """
    if tool not in STORE_PATH_TOOLS or not names_store(code):
        return None
    from osprey.cli.build_posture_check import approval_enabled_fault, ask_capable

    fault = approval_enabled_fault(osprey_config)
    if fault is not None:
        return Refusal(APPROVAL_CONFIG_INVALID, f"not run: {fault} (approval_config_invalid).")
    dispatch_run = os.environ.get(posture_store.DISPATCH_RUN_ENV_VAR) == "1"
    if dispatch_run or not ask_capable(osprey_config, tool):
        return Refusal(APPROVAL_MISSING, STORE_PATH_REFUSAL)
    if require_approval_record(tool, osprey_config) is not None:
        return Refusal(APPROVAL_MISSING, STORE_PATH_REFUSAL)
    from osprey.audit.call import current_tool_use_id

    stamp = approval_ask_stamp(current_tool_use_id())
    if stamp is None or stamp.get("approver") not in PROMPTED_APPROVERS:
        return Refusal(APPROVAL_MISSING, STORE_PATH_REFUSAL)
    return None


def _admission(
    code: str,
    mode: str,
    osprey_config: Mapping[str, Any],
    tool: str,
    approved: Mapping[str, str | None],
    sandbox_env: dict[str, str],
) -> tuple[str, Refusal | None]:
    """Run the checks that decide whether a launch may spawn its child.

    Args:
        code: The code the launch would receive.
        mode: ``"readonly"`` or ``"readwrite"``.
        osprey_config: The deployment's config.
        tool: The tool's short name, as ``approval.tools`` keys it.
        approved: The call's approved fields, ``None`` for an absent one.
        sandbox_env: Receives the control target's stamp.

    Returns:
        ``(control target, the refusal if there is one)``.

    Raises:
        _SwitchInProgress: When the deployment is mid-switch.
    """
    control_target = _apply_target_stamp(sandbox_env)
    refusal = _check_store_path(code, osprey_config, tool) or _check_approved_call(
        mode, osprey_config, tool, approved, control_target=control_target
    )
    return control_target, refusal


def admission_refusal(code: str, mode: str, tool: str, approved: Mapping[str, str | None]) -> bool:
    """Whether :func:`_execute_via_local` would decline this run before spawning it.

    :func:`_admission` with no effect: the stamp goes into a throwaway dict, and the control
    context, the config and the ask stamp are only read. The caller uses the answer to spare a
    review, then still calls :func:`execute_code`, which runs these checks again and produces
    the decline itself. The two reads can disagree (a switch lands between them), so a caller
    that spared a review on ``True`` says so to the launch, which then refuses a run it admits.

    Args:
        code: The code the launch would receive.
        mode: ``"readonly"`` or ``"readwrite"``.
        tool: The tool's short name, as ``approval.tools`` keys it.
        approved: The call's approved fields, ``None`` for an absent one.

    Returns:
        ``True`` when the run would be declined. ``False`` otherwise, including when a check
        could not answer: the review then still runs, because declining here on an unknown
        would launch the code unreviewed if :func:`execute_code` then admitted it.
    """
    from osprey_connectors.workspace import load_osprey_config

    try:
        _, refusal = _admission(code, mode, load_osprey_config(), tool, approved, {})
    except _SwitchInProgress:
        return True
    except Exception:
        logger.warning("Could not pre-check admission; reviewing anyway", exc_info=True)
        return False
    return refusal is not None


def _guarded_run_name(target: str) -> str | None:
    """The guarded-run directory name *target* resolves to, ``None`` when it names none."""
    from osprey_connectors.run_lock import guarded_run_target

    try:
        return guarded_run_target(target)
    except Exception:
        logger.debug("Target %r names no guarded-run directory", target, exc_info=True)
        return None


@contextlib.contextmanager
def _in_flight_marker(control_target: str, launch_posture: str | None = None):
    """Record that an execution is running, for as long as it runs.

    The control-system server refuses a target switch while a marker is live:
    the sandbox was stamped with a target and a generation at launch, so
    retiring the connector host under it would move the machine beneath a run
    that is still talking to it. The two servers are separate processes, so the
    claim travels through the directory they already share.

    The file is named for THIS process, which is the one that will remove it in
    the ``finally`` below. A marker whose PID names no live process is residue
    from a killed executor and the reader sweeps it — without that, one killed
    executor would make every later switch impossible.

    ``session`` is what the refusal names the busy client by: the reader
    compares it to its own posture session, so a run is attributed to the
    session that started it rather than to whatever process tree the reader
    happens to sit in — a question the reader cannot answer for a client it
    does not descend from. It is ``None`` for a process outside any session
    (a bare ``claude``, a dispatch worker), and the reader treats that as
    unattributable rather than as its own. ``surface`` says which kind of
    client this is; ``kernel_id`` belongs to the notebook surface and is
    always ``None`` here, carried so every marker has one shape.

    A marker that cannot be written is logged and skipped rather than failing
    the execution: the run is what the operator asked for, and the switch tool
    losing sight of it is the smaller harm — the marker is ADVISORY, and the
    guarantee that a run cannot be moved onto a machine nobody selected is the
    generation pin, which refuses this sandbox's writes once the session moves
    past the generation it launched under. See
    :mod:`osprey.mcp_server.control_system.tools.control_target` for the reader
    and for why the contract is stated on both sides.

    ``launch_posture`` is the :data:`ENV_LAUNCH_POSTURE` stamp this run carries,
    recorded verbatim so the marker states what the run launched under and not
    merely which machine it is on. It is what lets the posture route say *why*
    it will not widen while a run is live, and it is optional only because the
    marker is written for callers that have no posture to report (the tests that
    exercise the switch gate through this contextmanager).
    """
    path = None
    try:
        from osprey.mcp_server.control_system import target_state

        directory = target_state.state_dir()
        ensure_shared_dir(directory)
        path = (
            directory
            / f"{INFLIGHT_FILE_PREFIX}{os.getpid()}_{uuid.uuid4().hex}{INFLIGHT_FILE_SUFFIX}"
        )
        record = {
            "pid": os.getpid(),
            "session": posture.posture_session(),
            "surface": INFLIGHT_SURFACE,
            "kernel_id": None,
            "target": control_target,
            "launch_posture": launch_posture,
            "started_at": datetime.now().astimezone().isoformat(),
        }
        # A reader must never meet half a marker, so it is replaced whole
        # through atomic_replace.
        atomic_replace(
            path, json.dumps(record).encode("utf-8"), mode=SHARED_FILE_MODE, sync="best_effort"
        )
    except Exception:
        logger.warning(
            "Could not record the in-flight execution marker; a target switch during "
            "this run will not be refused",
            exc_info=True,
        )
        path = None

    try:
        yield
    finally:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - unwritable state dir
                logger.warning("Could not remove the in-flight execution marker %s", path)


def _perimeter_denied_ports(env: Mapping[str, str]) -> tuple[int, ...]:
    """Read the navigation-only perimeter deny-list off the parent's environment.

    The stamp is a pair (see :data:`PERIMETER_MARKER_ENV`): a marker naming the
    posture and a comma-separated list of the deployment's own web ports. The
    marker is what arms it — a deny-list without the posture that justifies it
    means the container was rendered under a method whose perimeter still asks
    callers for a credential, and denying ports there would only break panel
    traffic that is entitled to them.

    Parsed defensively rather than trusted: this is deployment-rendered input
    read at execution time, and a malformed entry must narrow the guard, never
    raise inside the run it is protecting. Unparseable and out-of-range entries
    are skipped individually, so one bad token cannot empty an otherwise valid
    list.

    Args:
        env: The parent process's UNSCRUBBED environment (``os.environ``) — not
            the scrubbed sandbox environment, which drops both names, so
            reading from there would always yield an empty deny-list. The child
            never receives either name.

    Returns:
        The denied ports, de-duplicated and ascending. Empty when the marker is
        absent or not ``"open"``, when no list is set, or when nothing in the
        list parsed — an empty tuple is the inert value, and the sandbox
        installs no port guard for it.

    What this function returns is the deny-list, not the guard: the guard
    itself is source rendered by the net-guard renderer and consumed via
    ``ExecutionWrapper.perimeter_denied_ports``, which emits nothing at all for
    an empty tuple. So the same caveat the wrapper documents applies here — the
    ports named below are refused to code that goes through the emitted guard,
    which is the sandbox's own socket layer and not a kernel-level boundary.
    """
    if (env.get(PERIMETER_MARKER_ENV) or "").strip() != _PERIMETER_OPEN_VALUE:
        return ()
    ports: set[int] = set()
    for entry in (env.get(PERIMETER_DENY_PORTS_ENV) or "").split(","):
        token = entry.strip()
        if not token:
            continue
        try:
            port = int(token)
        except ValueError:
            logger.warning("Ignoring non-numeric entry %r in %s", token, PERIMETER_DENY_PORTS_ENV)
            continue
        if 1 <= port <= 65535:
            ports.add(port)
        else:
            logger.warning("Ignoring out-of-range port %d in %s", port, PERIMETER_DENY_PORTS_ENV)
    return tuple(sorted(ports))


async def _execute_via_local(
    code: str,
    execution_mode: str,
    config: dict,
    execution_folder: Path,
    *,
    tool: str = "execute",
    approved_target: str | None = None,
    approved_view_sha256: str | None = None,
    expect_declined: bool = False,
    protected_entries: tuple[str, ...] | None = None,
) -> ExecutionResult:
    """Execute code in a host subprocess with the ExecutionWrapper.

    *tool* names the guarded tool the run is for; with the approved target and
    view digest it is checked against the call the approval hook recorded
    (:func:`_check_approved_call`). A call that should have been asked and was
    not, or was approved for another target, is refused before anything is
    spawned. *expect_declined* says a code review was skipped on the word of
    :func:`admission_refusal`, so a run admitted here after all is refused
    (:data:`FAILURE_KIND_UNREVIEWED`) instead of launched unreviewed.
    *protected_entries* are the entries :func:`read_run_protected_entries`
    returned for this run; ``None`` (not handed) reads them here, and a refusal
    comes back as a :data:`FAILURE_KIND_NO_PROTECTED_PATHS` result.
    """
    from osprey.services.python_executor.execution.wrapper import ExecutionWrapper
    from osprey_connectors.workspace import load_osprey_config

    # cwd = project root so user code can access workspace files via relative
    # paths (e.g. "_agent_data/data/002_archiver_read.json"). Resolved here,
    # ahead of the wrapper, because the guard roots baked into the generated
    # script are anchored on it: the child is handed absolute literals and
    # never re-derives the layout for itself.
    project_root = _resolve_project_root()
    if protected_entries is None:
        protected_entries, refused = _backstop_protected_entries(project_root)
        if refused is not None:
            return refused
    osprey_config = load_osprey_config()

    # The child gets the allowlist plus the deployment's passthrough names, with
    # the credential set and the sandbox-only drop on top, from one shared helper
    # so this path and the visualization sandbox cannot hand over different sets.
    sandbox_env = scrub_sandbox_child_env(
        os.environ, passthrough=configured_child_env_passthrough(osprey_config)
    )
    # The declared mode becomes a runtime property of the subprocess: the
    # connector base class refuses writes and the EPICS connector stays on
    # the read_only gateway when this says readonly, so a readonly run cannot
    # write however the call is spelled — the pre-execution regex only ever
    # saw the standard spellings.
    sandbox_env[POSTURE_ENV_VAR] = execution_mode
    # Which machine those writes and reads reach is the second runtime property
    # of the subprocess, and it is stamped for the same reason as the mode: the
    # sandbox is a fresh process that builds its own connector, so the target
    # has to travel with it rather than being re-derived there.
    #
    # Resolved before the wrapper is built because the limits posture is per
    # target: one read of the deployment's control context answers both what the
    # sandbox is stamped with and which posture is compiled into it. Reading it
    # twice would let a switch landing in between hand the sandbox one
    # machine's policy and another machine's stamp.
    #
    # A deployment mid-switch declines the run here, before anything is
    # spawned: the refusal is a fact about the fleet rather than about the
    # submitted code, so it comes back as a failed result naming the servers
    # to wait for, not as a traceback out of the sandbox.
    #
    # Whether this call was put to a human is decided here too, by the process
    # that launches the script, from the record the approval hook left for
    # this tool call; the sandbox is handed nothing of it. Code that names the
    # posture store is checked first, readonly runs included.
    try:
        control_target, refusal = _admission(
            code,
            execution_mode,
            osprey_config,
            tool,
            {"approved_target": approved_target, "approved_view_sha256": approved_view_sha256},
            sandbox_env,
        )
    except _SwitchInProgress as in_flight:
        return ExecutionResult(
            success=False,
            stdout="",
            stderr=str(in_flight),
            execution_method_used=EXECUTION_METHOD_SUBPROCESS,
            execution_time_seconds=0.0,
            error_message=str(in_flight),
            failure_kind=getattr(in_flight, "failure_kind", FAILURE_KIND_SWITCH_IN_PROGRESS),
        )
    if refusal is not None:
        return ExecutionResult(
            success=False,
            stdout="",
            stderr=refusal.message,
            execution_method_used=EXECUTION_METHOD_SUBPROCESS,
            execution_time_seconds=0.0,
            error_message=refusal.message,
            control_target=control_target,
            failure_kind=refusal.error_type,
        )
    if expect_declined:
        return ExecutionResult(
            success=False,
            stdout="",
            stderr=UNREVIEWED_REFUSAL,
            execution_method_used=EXECUTION_METHOD_SUBPROCESS,
            execution_time_seconds=0.0,
            error_message=UNREVIEWED_REFUSAL,
            control_target=control_target,
            failure_kind=FAILURE_KIND_UNREVIEWED,
        )
    limits_validator = _load_limits_validator(target=control_target)

    permitted_roots = resolve_permitted_roots(project_root, osprey_config)
    wrapper = ExecutionWrapper(
        limits_validator=limits_validator,
        execution_mode=execution_mode,
        protected_roots=resolve_protected_roots(
            project_root,
            entries=protected_entries,
            permitted_roots=permitted_roots,
        ),
        permitted_roots=permitted_roots,
        secret_roots=resolve_secret_roots(project_root),
        # Resolved by the parent and passed down as literals, exactly like the
        # guard roots above and for the same reason: the child is handed the
        # boundary rather than left to work out for itself which ports it is
        # sharing a network namespace with. Read from THIS process's
        # environment, which is where the deployment stamped it; the sandbox's
        # own environment carries neither name.
        #
        # This hands over the list only. The guard that enforces it is rendered
        # by the net-guard renderer and consumed via
        # `ExecutionWrapper.perimeter_denied_ports`, so it carries that
        # renderer's caveat rather than any stronger one this module could
        # claim.
        perimeter_denied_ports=_perimeter_denied_ports(os.environ),
        # The tool _check_approved_call admitted above. The sandbox's lock
        # context names it, and pyAML accepts a write only under a context
        # that names pyaml_measure or pyaml_apply.
        tool=tool,
    )
    wrapped_code = wrapper.create_wrapper(code, execution_folder)

    # Write wrapped script to execution folder
    script_path = execution_folder / "wrapped_script.py"
    script_path.write_text(wrapped_code, encoding="utf-8")

    timeout = config["timeout"]
    start_time = time.time()

    python_bin = str(resolve_agent_interpreter(project_root))

    # A switch of the recorded control target retires the connector host this run
    # was stamped against, so the switch tool has to be able to see that a run is
    # under way. The marker exists for exactly as long as the sandbox process,
    # and carries the posture stamp the sandbox launched under so a reader can
    # say which way this run may still be moved.
    with _in_flight_marker(control_target, sandbox_env.get(ENV_LAUNCH_POSTURE)):
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                python_bin,
                str(script_path),
                # This server reads its protocol messages from its own standard
                # input: a script that asked there would take one as its answer.
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(project_root),
                env=sandbox_env,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            stdout_text = stdout_bytes.decode("utf-8", errors="replace")
            stderr_text = stderr_bytes.decode("utf-8", errors="replace")
        except asyncio.CancelledError:
            # A cancel after the handle exists is answered before it
            # propagates, inside the marker, so the marker outlives the child.
            if proc is not None:
                await _interrupt_and_drain(proc, start_time, timeout, execution_folder)
            raise
        except TimeoutError:
            assert proc is not None  # the wait that timed out is the child's
            # A record already on disk means the script ran to completion and
            # the sandbox then failed to exit — a library's shutdown hook
            # wedged on the way out. That run may have written to the machine,
            # so it is reported from its record; the pipes were never drained,
            # so the record is the only account of its output.
            metadata = _read_execution_metadata(execution_folder)
            if metadata is not None:
                proc.kill()
                await proc.wait()
                elapsed = time.time() - start_time
                notice = (
                    f"The sandbox did not exit within {timeout} seconds after the script "
                    "finished and was killed; the outcome above is the script's own record."
                )
                logger.warning(
                    "Sandbox %s finished its script but did not exit within %ss; killed",
                    execution_folder.name,
                    timeout,
                )
                return _result_from_run(
                    execution_folder,
                    metadata,
                    stdout_text="",
                    stderr_text="",
                    returncode=proc.returncode,
                    elapsed=elapsed,
                    control_target=control_target,
                    pid=proc.pid,
                    stderr_notice=notice,
                )
            # No record: the script itself was still running. It gets the
            # interrupt a cancel sends, so it ends the way a stopped script
            # does, and is killed only if still alive at the grace.
            await _interrupt_and_drain(
                proc, start_time, timeout, execution_folder, bound=TIMEOUT_INTERRUPT_GRACE_S
            )
            await proc.wait()
            elapsed = time.time() - start_time
            metadata = _read_execution_metadata(execution_folder)
            if metadata is not None:
                # The script ended on the interrupt: a timeout all the same,
                # reported with the record the script left.
                logger.warning(
                    "Sandbox %s reached its timeout of %ss and ended on the interrupt",
                    execution_folder.name,
                    timeout,
                )
                interrupted = _result_from_run(
                    execution_folder,
                    metadata,
                    stdout_text="",
                    stderr_text="",
                    returncode=proc.returncode,
                    elapsed=elapsed,
                    control_target=control_target,
                    pid=proc.pid,
                    stderr_notice=(
                        f"Execution timed out after {timeout} seconds; the script was "
                        "interrupted and ended on its own."
                    ),
                )
                interrupted.success = False
                interrupted.error_message = f"Execution timed out after {timeout} seconds"
                interrupted.failure_kind = FAILURE_KIND_TIMEOUT
                return interrupted
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"Execution timed out after {timeout} seconds",
                execution_method_used=EXECUTION_METHOD_SUBPROCESS,
                execution_time_seconds=elapsed,
                error_message=f"Execution timed out after {timeout} seconds",
                control_target=control_target,
                failure_kind=FAILURE_KIND_TIMEOUT,
                written_channels=_read_written_channels(execution_folder),
                pid=proc.pid,
            )

        return _result_from_run(
            execution_folder,
            _read_execution_metadata(execution_folder),
            stdout_text=stdout_text,
            stderr_text=stderr_text,
            returncode=proc.returncode,
            elapsed=time.time() - start_time,
            control_target=control_target,
            pid=proc.pid,
        )


async def _interrupt_and_drain(
    proc: asyncio.subprocess.Process,
    start_time: float,
    timeout: Any,
    execution_folder: Path,
    *,
    bound: float | None = None,
) -> None:
    """Wind down a cancelled or timed-out run's child: SIGINT, drain, kill only at the bound.

    MCP cancels a tool call through an anyio cancel scope that re-cancels on
    every await, so the whole sequence runs shielded. ``SIGINT`` lets the
    wrapped script end the way an interrupted one does, a run's own clean
    exit: the wrapper ends the processes that the script forked, records the
    interrupt in the execution record and releases the run lock. The forked
    processes end with a killed child as well. Both pipes are read into
    buffers for the whole wind-down, so an echo larger than a pipe buffer
    cannot wedge the child and nothing read is lost when a wait is cut short.

    The wait is on the child's exit, not on its pipes: a program that inherited
    them (a detached EPICS helper) may hold them open long after the child is
    gone. The bound is the time left to the run's deadline — zero when
    that deadline has already passed, so such a child is killed at once — or
    :data:`CANCEL_DRAIN_CAP_S` when the run has no finite deadline. A child
    still alive at the bound is killed and reaped. Once it has exited the pipes
    get :data:`_CANCEL_PIPE_GRACE_S` to deliver what is left. A run that
    reached its timeout has no time left, so its caller passes *bound*
    (:data:`TIMEOUT_INTERRUPT_GRACE_S`).

    A still-running child is killed even when a native
    asyncio cancellation breaks through the shield; that cancellation then
    propagates. Under anyio cancellation this never raises: the caller
    re-raises the cancellation.
    """
    import anyio

    if bound is None:
        remaining: float | None = None
        if isinstance(timeout, int | float) and math.isfinite(timeout):
            remaining = max(0.0, start_time + timeout - time.time())
        bound = CANCEL_DRAIN_CAP_S if remaining is None else remaining
    out = bytearray()
    err = bytearray()

    async def _exited() -> None:
        # ``Process.wait`` also waits for the pipes to close; the return code
        # alone says the child is gone.
        while proc.returncode is None:
            await anyio.sleep(_CANCEL_EXIT_POLL_S)

    try:
        with anyio.CancelScope(shield=True):
            async with anyio.create_task_group() as readers:
                pipes_done = [
                    _start_pump(readers, proc.stdout, out),
                    _start_pump(readers, proc.stderr, err),
                ]
                with contextlib.suppress(ProcessLookupError):
                    proc.send_signal(signal.SIGINT)
                with anyio.move_on_after(bound):
                    await _exited()
                if proc.returncode is None:
                    logger.warning(
                        "Sandbox %s did not exit after SIGINT; killed",
                        execution_folder.name,
                    )
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with anyio.move_on_after(CANCEL_DRAIN_CAP_S):
                        await _exited()
                with anyio.move_on_after(_CANCEL_PIPE_GRACE_S):
                    for done in pipes_done:
                        await done.wait()
                readers.cancel_scope.cancel()
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()


def _start_pump(tg: Any, stream: asyncio.StreamReader | None, sink: bytearray) -> Any:
    """Start copying *stream* into *sink* until EOF; return the event set at EOF.

    Each chunk is appended as soon as it is read, so cancelling the copy loses
    nothing already read: a pending ``read`` leaves unread data in the stream.
    """
    import anyio

    done = anyio.Event()

    async def _pump() -> None:
        try:
            if stream is None:
                return
            while chunk := await stream.read(_CANCEL_READ_CHUNK):
                sink.extend(chunk)
        finally:
            done.set()

    tg.start_soon(_pump)
    return done


def _result_from_run(
    execution_folder: Path,
    metadata: dict | None,
    *,
    stdout_text: str,
    stderr_text: str,
    returncode: int | None,
    elapsed: float,
    control_target: str,
    pid: int | None,
    stderr_notice: str | None = None,
) -> ExecutionResult:
    """Build the result of a run that ran its script, from its record.

    The record the wrapper persists is preferred over the pipes and the exit
    status: the wrapper captures the script's output internally, and its
    ``success`` is the script's own outcome. The pipes and status are the
    fallback for a child that left no record at all. *stderr_notice*, when
    given, is appended to the reported stderr — a fact about the sandbox
    (it had to be killed) rather than about the script.
    """
    figures = _collect_figures(execution_folder)
    artifacts = collect_artifacts(execution_folder)

    failure_kind: str | None = None
    if metadata:
        final_stdout = metadata.get("stdout", stdout_text)
        final_stderr = metadata.get("stderr", stderr_text)
        success = metadata.get("success", returncode == 0)
        error_msg = metadata.get("error")
        # Only the wrapper's own lock entry marks a busy target; a busy lock
        # the user code asked for is the code's error.
        if not success and metadata.get("failure_kind") == FAILURE_KIND_GUARDED_RUN_BUSY:
            failure_kind = FAILURE_KIND_GUARDED_RUN_BUSY
    else:
        final_stdout = stdout_text
        final_stderr = stderr_text
        success = returncode == 0
        error_msg = stderr_text if not success else None

    if stderr_notice:
        final_stderr = f"{final_stderr.rstrip()}\n{stderr_notice}".lstrip()

    return ExecutionResult(
        success=success,
        stdout=final_stdout,
        stderr=final_stderr,
        figures=figures,
        artifacts=artifacts,
        execution_method_used=EXECUTION_METHOD_SUBPROCESS,
        execution_time_seconds=elapsed,
        error_message=error_msg,
        control_target=control_target,
        failure_kind=failure_kind,
        written_channels=_read_written_channels(execution_folder),
        execution_folder=execution_folder,
        pid=pid,
    )


def _read_written_channels(execution_folder: Path) -> list[str]:
    """Read the channels a run attempted to write from its write ledger. Never raises.

    One JSON object per line; a line that does not parse — the last one of a
    run killed mid-append — is skipped, so a truncated ledger yields the
    attempts that were fully recorded. A missing ledger is an empty list.
    """
    from osprey.services.python_executor.execution.wrapper import WRITES_LEDGER_FILENAME

    try:
        text = (execution_folder / WRITES_LEDGER_FILENAME).read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return []
    channels: list[str] = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        channel = entry.get("channel") if isinstance(entry, dict) else None
        if isinstance(channel, str) and channel and channel not in channels:
            channels.append(channel)
    return channels


def _read_execution_metadata(execution_folder: Path) -> dict | None:
    """Read execution_metadata.json from the execution folder."""
    import json

    metadata_path = execution_folder / "execution_metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            return metadata if isinstance(metadata, dict) else None
        except Exception:
            logger.debug("Failed to read execution metadata", exc_info=True)
    return None


def _collect_figures(execution_folder: Path) -> list[Path]:
    """Collect figure files from execution folder and its figures/ subdirectory.

    A figure is a regular file with one hard link, and ``figures/`` is a
    directory, never a link: the folder is written by agent code, and a link
    under a figure's name would hand the parent a file from outside it. At most
    ``MAX_COLLECTED_ENTRIES`` figures and ``MAX_COLLECTED_TOTAL_BYTES`` bytes are
    collected. Anything else is left out with a warning.
    """
    figures: list[Path] = []
    total_bytes = 0
    search_dirs = [execution_folder / "figures", execution_folder]
    for search_dir in search_dirs:
        if search_dir.is_symlink() or not search_dir.is_dir():
            continue
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.svg"):
            for candidate in sorted(search_dir.glob(ext)):
                if not is_collectable_file(candidate):
                    logger.warning("Figure not collected: %s is not a regular file", candidate)
                    continue
                size = candidate.lstat().st_size
                if (
                    len(figures) >= MAX_COLLECTED_ENTRIES
                    or total_bytes + size > MAX_COLLECTED_TOTAL_BYTES
                ):
                    logger.warning("Figure not collected: %s is past the run's cap", candidate)
                    continue
                total_bytes += size
                figures.append(candidate)
    return figures


async def execute_code(
    code: str,
    execution_mode: str,
    description: str,  # noqa: ARG001 - mirrors the execute tools' parameter; the description is recorded by the tool layer
    *,
    tool: str = "execute",
    approved_target: str | None = None,
    approved_view_sha256: str | None = None,
    expect_declined: bool = False,
    protected_entries: tuple[str, ...] | None = None,
) -> ExecutionResult:
    """Execute Python code in a host subprocess.

    Reads ``config.yml`` for the execution timeout, creates an isolated
    execution folder, and runs the wrapped code in a subprocess. The limits
    validator is loaded further in, where the deployment's control target is
    resolved, so that one read answers both which machine the sandbox reaches
    and which posture it enforces. The subprocess backend is the only backend
    OSPREY ships.

    Args:
        code: Python source code to execute.
        execution_mode: ``"readonly"`` or ``"readwrite"``.
        description: Human-readable description of what the code does.
        tool: The tool the run is for, as ``approval.tools`` keys it.
        approved_target: The control target the approval hook put into the
            call; ``None`` when the call carries none.
        approved_view_sha256: The pyAML view digest the approval hook put into
            the call; ``None`` when the call carries none.
        expect_declined: The caller skipped a blocking code review because
            :func:`admission_refusal` said this run would be declined; a run
            admitted after all is refused rather than launched unreviewed.
        protected_entries: The entries the caller's one
            :func:`read_run_protected_entries` call returned — an empty tuple
            is an empty set. ``None`` means not handed: they are read here,
            before an execution folder is created, and a deployment without
            the list is refused with :data:`FAILURE_KIND_NO_PROTECTED_PATHS`.

    Returns:
        :class:`ExecutionResult` with stdout, stderr, success status, figures,
        and the execution method that was actually used.
    """
    try:
        if protected_entries is None:
            protected_entries, refused = _backstop_protected_entries(None)
            if refused is not None:
                return refused
        config = _read_config()
        execution_folder = _create_execution_folder()

        return await _execute_via_local(
            code,
            execution_mode,
            config,
            execution_folder,
            tool=tool,
            approved_target=approved_target,
            approved_view_sha256=approved_view_sha256,
            expect_declined=expect_declined,
            protected_entries=protected_entries,
        )
    except Exception as exc:
        logger.error(
            "Execution setup failed (%s: %s)",
            type(exc).__name__,
            exc,
        )
        return ExecutionResult(
            success=False,
            stdout="",
            stderr=traceback.format_exc(),
            execution_method_used=EXECUTION_METHOD_SUBPROCESS,
            error_message=f"Execution setup failed: {exc}",
            failure_kind=FAILURE_KIND_SETUP,
        )
