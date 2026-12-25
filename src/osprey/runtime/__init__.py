"""Runtime utilities for generated Python code.

This module provides control-system-agnostic utilities for reading and writing
to control systems. It's designed to be used in generated Python code and
automatically configures itself from the global config.

Usage in generated code:
    >>> from osprey.runtime import write_channel, read_channel
    >>>
    >>> # Write to the control system (synchronous)
    >>> write_channel("BEAM:CURRENT", 500.0)
    >>>
    >>> # Read from the control system (synchronous)
    >>> value = read_channel("BEAM:CURRENT")
    >>> print(f"Current: {value}")

    Channel addresses in these examples are placeholders. Address grammar is
    the deployment's own — ask the control-system tools for real addresses
    rather than composing one from an example.

Configuration:
    The runtime uses the control system configuration from the global config.yml.

Limits Validation:
    Write operations are validated at two levels:
    1. Runtime-level: An injected LimitsValidator, set by the executor's
       execution wrapper and by nothing else, checks values before the connector
       is even called. This provides a safety net in subprocess execution where
       the connector may not be fully configured.
    2. Connector-level: The control system connector validates writes against its
       own configured limits database as a secondary check.

Write Outcomes:
    Writes go through the connector's ``write_channel_checked``, so a write that
    was refused, that failed, or whose readback did not confirm the setpoint
    raises instead of returning. Generated code never has to inspect a result
    object to find out whether the hardware took the value.

Control Target:
    The execution sandbox is launched with a *target stamp* — one of
    :data:`osprey_connectors.types.CONTROL_TARGETS` — in its environment,
    written by :mod:`osprey.mcp_server.python_executor.executor`. That stamp,
    not the config's own ``control_system.type``, decides which connector this
    runtime builds: the type is resolved through
    :func:`osprey_connectors.types.resolve_target`, so the factory reads
    ``control_system.connector.<that type>`` and ``connect()`` derives that
    target's gateways here rather than anywhere upstream. An unstamped process
    resolves its connector exactly as it always did.

    Writes are additionally *pinned* to the generation the stamp was taken at.
    A connector already built in this process is never re-pointed at another
    machine — holders do not reconnect across a switch — so once the session's
    target or generation moves, every further write raises
    :class:`ControlTargetChangedError` and the operator re-runs the code in a
    fresh sandbox. Reads are not pinned: reading the machine the run started on
    is the run being consistent with itself, not a hazard.

    A notebook kernel is the one process that outlives a switch, so it is the
    one exception to "one process, one stamp": its ``pre_run_cell`` rewrites the
    stamp from the deployment's record before every cell. Every kernel takes its
    connector from a :class:`~osprey_connectors.ipc.ConnectorHostPool`, so
    each stamp is served by a connector-host child of its own: a moved stamp
    stops the child in hand and selects a fresh one, and the kernel never holds
    a control-system client itself. A cell the kernel could route nowhere at all is refused by
    :func:`_get_connector` on its first control-system call.
"""

import asyncio
import atexit
import contextlib
import dataclasses
import json
import os
import threading
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from osprey_connectors.control_system import values_match
from osprey_connectors.logger import get_logger
from osprey_connectors.safety_file import SHARED_FILE_MODE, atomic_replace, ensure_shared_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from osprey_connectors.control_context import ControlContext
    from osprey_connectors.control_system import (
        ChannelLimitsConfig,
        ControlSystemConnector,
        LimitsValidator,
    )
    from osprey_connectors.settle import Landing
    from osprey_facility.records import FacilityRecords

logger = get_logger("runtime")

__all__ = [
    "write_channel",
    "read_channel",
    "read_channels",
    "write_channels",
    "settle",
    "settle_bounds",
    "channel_limits",
    "record_writes",
    "values_match",
    "cleanup_runtime",
    "ControlTargetChangedError",
    "NoControlTargetError",
    "SwitchInProgressError",
]

#: The target stamp this process was launched with. The same two literals are
#: spelled in :mod:`osprey.mcp_server.python_executor.executor`, which is their
#: only writer; ``tests/runtime/test_executor_target_stamp.py`` pins them equal.
ENV_CONTROL_TARGET = "OSPREY_CONTROL_TARGET"
ENV_CONTROL_TARGET_GENERATION = "OSPREY_CONTROL_TARGET_GENERATION"

#: Why this process may reach no control system at all, and whether a notebook
#: cell is open. Both are written by :mod:`osprey.jupyter_kernel`, their only
#: writer, and re-spelled here for the reason the two stamps above are: a
#: runtime that imported the kernel launcher would drag the notebook stack into
#: every sandbox. ``tests/runtime/test_jupyter_kernel.py`` pins them equal.
ENV_CONTROL_TARGET_REFUSAL = "OSPREY_CONTROL_TARGET_REFUSAL"
ENV_IN_CELL = "OSPREY_NOTEBOOK_IN_CELL"

#: Which kind of client the markers written here describe. Restated rather than
#: imported, under the same drift-guard rule the executor's own
#: ``INFLIGHT_SURFACE`` follows.
INFLIGHT_SURFACE = "notebook_kernel"

#: How a kernel spells itself as an audit session; a marker's ``kernel_id`` is
#: what follows the prefix.
KERNEL_SESSION_PREFIX = "kernel:"


class ControlTargetChangedError(RuntimeError):
    """This call reached no control system, because the target moved under it.

    Never a failed operation — nothing was attempted. It is raised by
    :func:`_assert_target_pin`, when the deployment's record has moved past the
    target and generation this process was stamped with, and, as
    :class:`SwitchInProgressError`, by :func:`_get_connector`, when the
    deployment is between two targets and there is nothing to route to.

    A sandbox cannot retry it: it holds its stamp for its whole life and the
    connector it built stays connected to that target's gateways. A notebook
    cell can — the kernel re-routes itself from the record before every cell,
    so re-running the cell is what picks the move up.
    """


class NoControlTargetError(ControlTargetChangedError):
    """This login has no control target, so this call was not routed.

    Raised by :func:`_get_connector` when the target this process would reach is
    not one the login's own ``control_system.target_switch.targets`` lists: the
    login's start was refused or is still unanswered, and nothing falls back to
    another target. The message names the start's refusal.
    """


class SwitchInProgressError(ControlTargetChangedError):
    """A control-target switch is in flight, so this call was not routed.

    Raised on the first control-system call of a notebook cell that
    ``pre_run_cell`` could route nowhere: while a controls server is applying a
    switch it is between two targets, and a connector built now could reach
    either one.

    Args:
        refusal: The value the kernel left behind —
            ``switch_in_progress:<pid>[,<pid>…]``. It opens the message, so the
            operator and any log reader meet the same token every other surface
            refuses with.
    """

    def __init__(self, refusal: str) -> None:
        self.refusal = refusal
        _, _, pids = refusal.partition(":")
        named = pids or "an unnamed server"
        super().__init__(
            f"{refusal}. A control-target switch is in progress on pid {named}; "
            "re-run the cell when the chip settles."
        )


# Module-level state
_runtime_connector: Any | None = None
#: The ``(target, generation)`` the connector above was built for. A kernel
#: re-stamps itself every cell, so this is what tells a rebuild from a reuse.
_connector_stamp: tuple[str | None, int | None] | None = None
_connector_lock = asyncio.Lock()
#: Whether this process takes its connector from a connector-host pool. Set only
#: by :func:`_route_connector_through_pool`.
_pool_routing = False
#: The pool an opted-in process draws its connector from, built on first need.
_connector_pool: Any | None = None
#: Bound on a connector-host child starting and answering its init frame, read
#: when the pool is built; ``None`` keeps the pool's own default.
_pool_start_timeout_s: float | None = None
#: The launch pin the pooled connector above was taken under. A child selects
#: its gateway on the posture it was spawned with, so a moved pin respawns it.
_connector_launch_pin: str | None = None
#: Whether the write verdict allowed writes to the pooled connector's target when
#: it was taken. A child selects its gateway on that verdict, so a turn-on or
#: turn-off of the switch respawns it the way a moved pin does.
_connector_writes: bool | None = None
#: The one event loop every pool call of this process runs on, and its guard.
_pool_loop: asyncio.AbstractEventLoop | None = None
_pool_loop_guard = threading.Lock()
#: The thread that runs ``_pool_loop`` and the pid of the process that started it.
_pool_loop_thread: threading.Thread | None = None
_pool_loop_pid: int | None = None
#: The in-flight marker this cell holds, or ``None``. Removed by
#: ``post_run_cell``, which is why the claim below re-checks the file rather
#: than trusting this name across cells.
_cell_marker: "Path | None" = None
#: The executor sandbox's own limits validator, injected by its execution
#: wrapper before user code runs. Nothing else sets it — a notebook kernel runs
#: no wrapper — so every other process validates at the connector alone.
_limits_validator: "LimitsValidator | None" = None
#: Callables told about every write this process makes, as ``fn(address, phase)``.
#: Registered only through :func:`_register_write_observer` and removed through
#: :func:`_unregister_write_observer`.
_write_observers: "list[Callable[[str, str], None]]" = []

#: Seconds a written setpoint's readback has to settle when :func:`settle` is
#: given no ``timeout_s``.
SETTLE_TIMEOUT_S = 5.0

#: The last facility file :func:`settle` parsed: its path, its ``st_mtime_ns``
#: and its records; read and replaced under :data:`_facility_lock`.
_facility_parsed: "tuple[Path, int, FacilityRecords] | None" = None
_facility_lock = threading.Lock()


def _stamped_target() -> str | None:
    """The control target this sandbox was launched for, or ``None``.

    The environment is the only source consulted. The state file is not read for
    routing even though it is readable from here: the stamp is what the host
    decided this run is for, and a process that re-derived its own target could
    route somewhere the execute call never reported.
    """
    target = os.environ.get(ENV_CONTROL_TARGET, "").strip()
    return target or None


def _stamped_generation() -> int | None:
    """The generation the stamp was taken at, or ``None`` if it is unusable."""
    raw = os.environ.get(ENV_CONTROL_TARGET_GENERATION, "").strip()
    try:
        return int(raw)
    except ValueError:
        return None


def _control_system_section() -> dict[str, Any]:
    """The deployment's ``control_system`` section, as loaded; empty when absent."""
    from osprey_connectors.config import get_config_value

    section = get_config_value("control_system", {})
    return section if isinstance(section, dict) else {}


def _route_connector_through_pool() -> None:
    """Take this process's connector from a connector-host pool.

    For a process whose stamp moves under it: one connector-host child serves
    each stamp, so a switch never re-points a client library that is already
    bound to the old target in this address space, and the process itself
    holds no control-system client on any deployment.

    The pooled connector is driven from one event loop for the life of the
    process, and :data:`_limits_validator` is never set where this is called,
    so the connector's own ``current_value_reader`` is never asked of the
    pooled handle: the child's reference monitor checks every write itself.
    """
    global _pool_routing

    _pool_routing = True


def _pool_mode() -> bool:
    """Whether this process's connector comes from the pool: every process routed through it."""
    return _pool_routing


def _pool_event_loop() -> asyncio.AbstractEventLoop:
    """The daemon loop every pool call of this process runs on.

    Started once per process; stopped and closed by :func:`_stop_pool_loop`,
    called by the runtime's exit hook or by a caller that ends this process's
    runtime. A process forked after the
    loop started inherits the loop but not its thread, so it is refused here.

    Raises:
        RuntimeError: In a process forked from the one that started the loop.
    """
    global _pool_loop, _pool_loop_thread, _pool_loop_pid

    with _pool_loop_guard:
        if _pool_loop is not None and os.getpid() != _pool_loop_pid:
            raise RuntimeError(
                "The runtime's connector loop was started in the parent of this forked "
                "process and cannot be used here; start the child with 'spawn' or "
                "'forkserver'."
            )
        if _pool_loop is None:
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever, name="osprey-runtime-connector-loop", daemon=True
            )
            thread.start()
            _pool_loop, _pool_loop_thread, _pool_loop_pid = loop, thread, os.getpid()
        return _pool_loop


def _stop_pool_loop() -> None:
    """Stop the pool's loop, wait for its thread and close the loop once the thread has ended.

    Idempotent; a no-op in a forked child, which holds no thread of the loop.
    A thread that does not stop keeps its loop open, since a running loop
    cannot be closed; the next call to :func:`_pool_event_loop` starts afresh.

    Raises:
        RuntimeError: If called from the loop's own thread, which cannot wait
            for itself to end.
    """
    global _pool_loop, _pool_loop_thread, _pool_loop_pid

    with _pool_loop_guard:
        loop, thread, pid = _pool_loop, _pool_loop_thread, _pool_loop_pid
        if loop is None:
            return
        if os.getpid() == pid and threading.current_thread() is thread:
            raise RuntimeError("The runtime's connector loop cannot be stopped from its own thread")
        _pool_loop = _pool_loop_thread = _pool_loop_pid = None
    if os.getpid() != pid or thread is None:
        return
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2.0)
    if thread.is_alive():
        logger.warning(
            "the runtime's connector loop thread did not stop within 2 s; its loop is left open"
        )
        return
    loop.close()


async def _pooled_connector_locked(target: str | None) -> Any:
    """The pool's connector for *target*, building the pool on first need.

    An unstamped cell is served the deployment's default target, the machine
    it would read with no switch made: ``va`` on a deployment serving the
    simulator in process. The lock must be held already.
    """
    global _connector_pool

    from osprey_connectors.types import default_target

    section = _control_system_section()
    if _connector_pool is None:
        from osprey_connectors.ipc import ConnectorHostPool
        from osprey_connectors.workspace import resolve_config_path

        options: dict[str, Any] = (
            {} if _pool_start_timeout_s is None else {"start_timeout_s": _pool_start_timeout_s}
        )
        _connector_pool = ConnectorHostPool(
            section, config_file=str(resolve_config_path()), **options
        )
    key = target if target is not None else default_target(section)
    logger.debug("Taking the connector for target %s from the connector-host pool", key)
    return await _connector_pool.connector(key)


def _pooled_writes_allowed(target: str | None) -> bool:
    """Whether the write verdict allows writes to the target the pool serves *target* as.

    The verdict the pool spawns a child under (launch pin honoured), so a moved
    answer is a child whose gateway no longer matches. Reads the record through
    its signature cache: one stat when it has not changed. Never raises.
    """
    from osprey_connectors import posture_store
    from osprey_connectors.types import default_target

    try:
        section = _control_system_section()
        key = target if target is not None else default_target(section)
    except Exception:
        logger.debug("No write verdict for the pooled connector", exc_info=True)
        return False
    return posture_store.write_verdict(section, key).allowed


def _launch_pin() -> str | None:
    """The launch posture pin in this process's environment, or ``None``."""
    from osprey_connectors import posture_store

    return os.environ.get(posture_store.LAUNCH_POSTURE_ENV_VAR)


def _target_connector_config() -> dict[str, Any] | None:
    """The ``control_system`` config this run's target selects, or ``None``.

    ``None`` means "no stamp": the caller passes it straight to the factory,
    which loads the section itself — byte-identical to the unstamped behaviour.

    With a stamp, the section is loaded here and its ``type`` is replaced by the
    type the target resolves to. That single substitution is what re-points the
    factory, because the resolved type is also the key of the block it reads
    settings from (``control_system.connector.<type>``). The rest of the section
    is passed through unchanged, so every target's gateways stay where the
    deployment configured them.

    Raises:
        ValueError: From :func:`~osprey_connectors.types.resolve_target` when
            the deployment has not named the machine this target means. It is
            deliberately not caught: falling back to the config's own type would
            answer "which machine am I on" with a different machine.
    """
    target = _stamped_target()
    if target is None:
        return None

    from osprey_connectors.config import get_config_value
    from osprey_connectors.types import resolve_target

    section = get_config_value("control_system", {})
    if not isinstance(section, dict):
        section = {}
    config = dict(section)
    config["type"] = resolve_target(section, target)
    return config


def _assert_not_refused() -> None:
    """Refuse the call outright when this cell was routed nowhere.

    ``IPython`` swallows an exception raised by a ``pre_run_cell`` callback, so
    the kernel's gate cannot refuse a cell where it decides to: it leaves the
    reason in the environment instead, and the cell's first control-system call
    raises it here — before the stamp is read, because a cell that was refused
    carries no stamp to read.

    Raises:
        SwitchInProgressError: If the kernel left a refusal for this cell.
    """
    refusal = os.environ.get(ENV_CONTROL_TARGET_REFUSAL, "").strip()
    if refusal:
        raise SwitchInProgressError(refusal)


def _refuse_without_a_target() -> None:
    """Refuse the call when this login may not be on the target this process would reach.

    First the record, which says so itself when the login has no control
    target, whatever this process's stamp or config: a sandbox stamped before
    the record moved is refused too. Then, for a login whose file lists its own
    targets, the target this process would reach: the stamp, or the
    deployment's default for an unstamped process, the same one
    :func:`_get_connector` would build for. Every other login passes.

    Raises:
        NoControlTargetError: The login has no control target, or the target
            is not one of its own.
    """
    from osprey.mcp_server.control_system.login_start import (
        from_record,
        login_targets,
        no_control_target_at,
    )
    from osprey_connectors.types import default_target

    record = _current_target_record()
    stated = None if record is None else from_record(record)
    if stated is not None:
        raise NoControlTargetError(stated.sentence)
    try:
        section = _control_system_section()
    except Exception:
        # No readable config cannot say which targets the login may be on, but
        # the record, read above, already says whether it has none; the
        # connector build below reads the same config and fails in its own words.
        return
    config = {"control_system": section}
    if login_targets(config) is None:
        return
    target = _stamped_target() or default_target(section)
    no_target = no_control_target_at(config, target, record)
    if no_target is not None:
        raise NoControlTargetError(no_target.sentence)


def _claim_cell() -> None:
    """Hold this cell against a target switch, from its first call onwards.

    A switch waits for every live in-flight marker, and this is the notebook's.
    It is written lazily because a cell that never touches the control system
    has nothing for a switch to wait on, and only while the kernel says a cell
    is open because a thread reaching the control system between cells is not
    something an operator could be asked to interrupt — its writes are held by
    :func:`_assert_target_pin` instead.

    ``post_run_cell`` removes the marker by this kernel's id, so a kernel that
    could not name itself writes none: a marker nothing can remove would refuse
    every later switch on this deployment. For the same reason the claim is
    re-checked against the file rather than against :data:`_cell_marker` alone,
    which still names the marker the previous cell's end deleted.

    Never raises. The marker is advisory — what stops a superseded run writing
    is the generation pin — so a state directory this process cannot write to
    costs a switch its wait, not the cell its run.
    """
    global _cell_marker

    if ENV_IN_CELL not in os.environ:
        return
    try:
        if _cell_marker is not None and _cell_marker.exists():
            return

        from osprey.audit import posture
        from osprey.mcp_server.control_system import target_state
        from osprey_connectors import posture_store

        session = posture.posture_session() or ""
        kernel_id = (
            session[len(KERNEL_SESSION_PREFIX) :]
            if session.startswith(KERNEL_SESSION_PREFIX)
            else ""
        )
        if not kernel_id:
            return

        directory = target_state.state_dir()
        ensure_shared_dir(directory)
        path = directory / (
            f"{target_state.INFLIGHT_FILE_PREFIX}{os.getpid()}_{uuid.uuid4().hex}"
            f"{target_state.INFLIGHT_FILE_SUFFIX}"
        )
        marker = {
            "pid": os.getpid(),
            "session": session,
            "surface": INFLIGHT_SURFACE,
            "kernel_id": kernel_id,
            "target": _stamped_target(),
            "launch_posture": os.environ.get(posture_store.LAUNCH_POSTURE_ENV_VAR),
            "started_at": datetime.now().astimezone().isoformat(),
        }
        # A reader must never meet half a marker, so it is replaced whole
        # through atomic_replace.
        atomic_replace(
            path, json.dumps(marker).encode("utf-8"), mode=SHARED_FILE_MODE, sync="best_effort"
        )
        _cell_marker = path
    except Exception:  # an unclaimed cell is not worth the cell
        logger.warning("Could not claim this cell against a target switch", exc_info=True)


async def _get_connector():
    """Get or create the connector this process's stamp names.

    Internal function called by the runtime utilities.

    When this process carries a target stamp, the connector is built for that
    target instead of for the config's baseline type, and the same target is
    stamped onto the instance so the reference monitor inside it reads the
    session posture for the target this run was launched against. An unstamped
    process is built for the deployment's default target
    (:func:`osprey_connectors.types.default_target`), the machine the pooled
    path serves it as, so its writes are decided by that machine's switch.

    A sandbox reaches the build once and reuses it for its whole life. A
    notebook kernel does not: it is re-stamped from the deployment's record
    before every cell, so a stamp that no longer matches the connector in hand
    means the ground moved between cells, and the connector is disconnected
    rather than re-pointed. In a process routed through the connector-host pool
    (:func:`_route_connector_through_pool`) that stops the stamp's child, and
    the next connector is a fresh child's; the launch pin is part of the
    comparison there, and so is whether the write verdict allows writes to the
    target, because a child selects its gateway on the posture it was spawned
    with: a turn-on lands the next write on a fresh child that selected the write
    gateway, a turn-off on one that did not. Only an unrouted process rebuilds its
    connector in process. The
    disconnect goes through :func:`_disconnect_locked` because
    ``_connector_lock`` is already held here and is not reentrant.

    Returns:
        ControlSystemConnector instance

    Raises:
        SwitchInProgressError: If the kernel routed this cell nowhere because a
            control-target switch is in flight. Nothing is built, and the
            connector this process already holds is left alone.
        NoControlTargetError: If this login may not be on the target this
            process would reach (:func:`_refuse_without_a_target`).
    """
    global _runtime_connector, _connector_stamp, _connector_launch_pin, _connector_writes

    _assert_not_refused()
    _refuse_without_a_target()
    _claim_cell()

    async with _connector_lock:
        pooled = _pool_mode()
        stamp = (_stamped_target(), _stamped_generation())
        launch_pin = _launch_pin() if pooled else None
        writes = _pooled_writes_allowed(stamp[0]) if pooled else None
        if _runtime_connector is not None and (
            stamp != _connector_stamp
            or launch_pin != _connector_launch_pin
            or writes != _connector_writes
        ):
            logger.debug("Control target moved to %s; replacing the connector", stamp)
            await _disconnect_locked()

        if pooled:
            if _runtime_connector is None:
                _runtime_connector = await _pooled_connector_locked(stamp[0])
                _connector_stamp = stamp
                _connector_launch_pin = launch_pin
                _connector_writes = writes
            return _runtime_connector

        if _runtime_connector is None:
            from osprey_connectors.factory import ConnectorFactory
            from osprey_connectors.types import default_target

            config = _target_connector_config()
            if config is None:
                logger.debug("Creating connector from global config")
            else:
                logger.debug(
                    "Creating connector for stamped target %s (type %s)",
                    stamp[0],
                    config["type"],
                )
            # An unstamped process is on the deployment's default target, as the
            # pooled path serves it: the monitor then decides its writes by that
            # machine's switch rather than refusing a machine it cannot name.
            target = stamp[0] if stamp[0] is not None else default_target(_control_system_section())
            _runtime_connector = await ConnectorFactory.create_control_system_connector(
                config=config, control_target=target
            )
            _connector_stamp = stamp

    return _runtime_connector


def _current_target_record() -> "ControlContext | None":
    """What the deployment's control context says *now*.

    One record per deployment instance, written by its owner: there is no
    identity for this process to carry and no directory for it to search. The
    file the stamp was taken from is the file the pin re-reads.

    ``None`` is returned when there is no agent-data root to resolve, when the
    record is missing, and when it is unreadable or corrupt. All of them mean
    the current generation is unknown, and the pin below treats unknown as a
    refusal: a write is the operation that cannot be taken back.
    """
    try:
        from osprey_connectors import control_context

        return control_context.read_record()
    except Exception:
        logger.debug("Control context unreadable from sandbox", exc_info=True)
        return None


def _assert_target_pin() -> None:
    """Refuse the write if the deployment is no longer on the stamped target.

    An unstamped process is not pinned at all — it never claimed a target, so
    there is nothing for it to have drifted from.

    The comparison is ``(target, generation)`` against the record and nothing
    else. Whether the fleet has finished converging on that generation is a
    question about admitting a NEW run, answered where runs are admitted (the
    executor's stamp, the kernel's cell gate); a process already holding a
    connector is judged only on whether the ground moved under it.

    This is a snapshot of the record taken just before the write, so a
    switch that lands in the window between the check and the write itself is
    not caught. That window is not a routing hole: this process's connector was
    bound to its target's gateways at ``connect()`` time and does not follow a
    switch — in a sandbox, which builds it once, and in a notebook kernel, whose
    connector is a connector-host child of its own for each stamp — so the write
    still goes where the stamp says. What the pin bounds is
    how long a superseded process keeps writing there — the switch lifecycle's
    drain, not this check, is what makes that window closed rather than merely
    small.

    Raises:
        ControlTargetChangedError: If the stamped generation or target does not
            match what the deployment's record currently says, or if that record
            cannot be read at all.
    """
    target = _stamped_target()
    if target is None:
        return

    from osprey.runtime.write_steps import PinVerdict, pin_verdict

    stamped_generation = _stamped_generation()
    record = _current_target_record()

    # An unknown stamped generation never matches, and an unreadable record is
    # refused like a moved one: a write is the operation that cannot be taken back.
    if pin_verdict(record, (target, stamped_generation)) is PinVerdict.MATCH:
        return

    stamped_description = (
        f"{target!r} generation {'unknown' if stamped_generation is None else stamped_generation}"
    )
    if record is not None:
        current_description = f"{record.target!r} generation {record.generation}"
    else:
        current_description = "unknown (the deployment's control context is missing or unreadable)"

    raise ControlTargetChangedError(
        "Refusing to write: this execution was started against control target "
        f"{stamped_description}, but the deployment is now on {current_description}. "
        "Connectors held by a running process never reconnect across a target "
        "change, so this process can only reach the target it started on. "
        "Re-run the code with execute() to get a sandbox on the current target."
    )


# ========================================================
# Write observers
# ========================================================

#: Phase names an observer receives. ``attempt`` fires once the target pin and
#: the local limits net have passed, immediately before the connector call.
#: After the call, a write whose value reached the control system is reported
#: ``landed`` when a re-read verified it and ``sent`` otherwise; a channel the
#: connector or the control system refused, with nothing sent, is reported
#: ``refused``. An ``attempt`` with no later phase means the outcome is unknown.
_WRITE_PHASE_ATTEMPT = "attempt"
_WRITE_PHASE_LANDED = "landed"
_WRITE_PHASE_SENT = "sent"
_WRITE_PHASE_REFUSED = "refused"


def _register_write_observer(fn: "Callable[[str, str], None]") -> None:
    """Register ``fn(address, phase)`` to hear about every write this process makes.

    Idempotent: registering the same callable again is a no-op. An observer
    that raises is logged at WARNING and never changes the write's outcome.
    """
    if fn not in _write_observers:
        _write_observers.append(fn)


def _unregister_write_observer(fn: "Callable[[str, str], None]") -> None:
    """Stop telling ``fn`` about writes; a callable not registered is a no-op."""
    with contextlib.suppress(ValueError):
        _write_observers.remove(fn)


@contextlib.contextmanager
def record_writes() -> "Iterator[list[tuple[str, str]]]":
    """Record the writes this process makes while the block is open.

    Yields a list that grows by one ``(address, phase)`` record each time a
    write made through :func:`write_channel`, :func:`write_channels` or
    :func:`osprey.runtime.guarded_run.command_write`, on any thread, reaches a
    phase:

    * ``"attempt"``: the target pin and the limits net passed; the connector
      call comes next.
    * ``"landed"``: the value reached the control system and a re-read
      verified it.
    * ``"sent"``: the value reached the control system, unverified.
    * ``"refused"``: the connector or the control system refused the channel;
      nothing was sent.

    A write refused before the connector call records nothing. A
    multi-channel write reports every channel's ``attempt`` before the
    connector call. When the connector returns its results, every channel's
    outcome is reported before the write raises for any of them. When the
    connector itself raises a refusal partway, the channel the refusal names is
    reported ``refused`` and no other outcome is reported. An ``attempt`` with
    no later phase means the outcome is unknown; the value may have gone out.

    Each block records into its own list, so nested and concurrent blocks
    never share records, and nothing is recorded once the block has closed.
    """
    records: list[tuple[str, str]] = []

    def record(address: str, phase: str) -> None:
        records.append((address, phase))

    _register_write_observer(record)
    try:
        yield records
    finally:
        _unregister_write_observer(record)


def _notify_write(address: str, phase: str) -> None:
    """Tell every registered observer about one channel's phase."""
    for observer in _write_observers:
        try:
            observer(address, phase)
        except Exception:
            logger.warning(
                f"Write observer {observer!r} raised on {address} [{phase}]; "
                "the write is unaffected",
                exc_info=True,
            )


def _phase_for_outcome(outcome: Any) -> str | None:
    """The post-call phase for a write outcome, or ``None`` when nothing was sent.

    Classified by :class:`WriteOutcome`, never by the exception a caller sees:
    ``confirmed`` is the only verified outcome (``landed``); ``mismatch``,
    ``unconfirmed``, ``failed`` and ``unrequested`` all put the value on the
    wire without verifying it held (``sent``); ``refused`` sent nothing
    (``refused``).
    """
    from osprey_connectors.control_system import WriteOutcome

    if outcome is None:
        return None
    if outcome == WriteOutcome.REFUSED:
        return _WRITE_PHASE_REFUSED
    if outcome == WriteOutcome.CONFIRMED:
        return _WRITE_PHASE_LANDED
    return _WRITE_PHASE_SENT


def _notify_outcome(address: str, outcome: Any) -> None:
    phase = _phase_for_outcome(outcome)
    if phase is not None:
        _notify_write(address, phase)


# ========================================================
# Internal async implementations
# ========================================================


async def _write_channel_async(channel_address: str, value: Any, **kwargs) -> None:
    """Internal async implementation for writing to a channel.

    The connector handles limits validation when available.
    The injected _limits_validator provides a safety net for subprocess execution
    where the connector's config-based validator may not be initialized.

    Returns normally only for a write that verifiably landed; every other outcome
    raises. See :func:`write_channel`.
    """
    # Pinned first, before the value is even validated: a write aimed at a
    # machine this process can no longer reach must not be described by an error
    # about its value.
    _assert_target_pin()

    connector = await _get_connector()

    # checked_write runs the safety net first: the injected limits validator
    # (set by the execution wrapper) catches violations even when the
    # connector's own validator isn't configured, and raises the raw
    # ChannelLimitsViolationError before the attempt is observed. The connector
    # is acquired first so the net can hand over that connector's own fresh-read
    # primitive: max_step is measured over the client the write is about to go
    # through, and a net that omitted it would refuse every max_step channel
    # before the connector that CAN measure it is reached.
    #
    # Then the attempt observer, then write_channel_checked — the reference
    # monitor's denial contract: it raises on a refusal (a connector-level limits
    # refusal normalised to ChannelWriteBlockedError 'LIMITS'), on a failed
    # write, AND on a write whose confirming re-read did not hold the setpoint.
    # Calling write_channel directly would let an unconfirmed write return
    # silently and get logged as "Wrote ...".
    from osprey.runtime.write_steps import checked_write
    from osprey_connectors.errors import ChannelWriteBlockedError, ChannelWriteFailedError

    confirm = kwargs.pop("confirm", None)
    timeout = kwargs.pop("timeout", None)
    if kwargs:
        raise TypeError(
            f"write_channel() got unexpected keyword argument(s): {', '.join(sorted(kwargs))}"
        )

    try:
        result = await checked_write(
            connector,
            channel_address,
            value,
            net=_limits_validator.validate if _limits_validator is not None else None,
            on_attempt=lambda address: _notify_write(address, _WRITE_PHASE_ATTEMPT),
            confirm=confirm,
            timeout=timeout,
        )
    except ChannelWriteBlockedError:
        # write_channel_checked raises it only for this channel's refusal.
        _notify_write(channel_address, _WRITE_PHASE_REFUSED)
        raise
    except ChannelWriteFailedError as exc:
        # The value reached the control system but did not come back verified.
        # ``outcome`` is unset only when a connector raised this itself rather
        # than returning a result; the exception still means the value went out.
        _notify_write(channel_address, _phase_for_outcome(exc.outcome) or _WRITE_PHASE_SENT)
        raise
    _notify_outcome(channel_address, result.outcome)

    # Reaching here means the outcome is confirmed, or confirmation was not
    # requested (unrequested) — every other outcome already raised above.
    if result.observed_value is not None:
        logger.debug(
            f"Wrote {channel_address} = {value} [{result.outcome}, "
            f"observed {result.observed_value}]"
        )
    else:
        logger.debug(f"Wrote {channel_address} = {value} [{result.outcome}]")


async def _read_channel_async(channel_address: str, **kwargs) -> Any:
    """Internal async implementation for reading from a channel."""
    connector = await _get_connector()
    channel_value = await connector.read_channel(channel_address, **kwargs)
    return channel_value.value


async def _read_channels_async(addresses: "Sequence[str]", timeout: float | None) -> list[Any]:
    """Internal async implementation for reading several channels in one call."""
    from osprey_connectors.errors import ChannelReadFailedError

    # Each distinct address is asked for once; a repeated one is answered from
    # the same reading.
    distinct = list(dict.fromkeys(addresses))
    if not distinct:
        return []

    connector = await _get_connector()
    result = await connector.read_multiple_channels(distinct, timeout=timeout)

    # A connector drops a channel whose read raised, and the EPICS family
    # reports a read timeout as a present ``None`` — both are a failed read.
    failed = [
        address for address in distinct if address not in result or result[address].value is None
    ]
    if failed:
        causes = await _read_failure_causes(connector, failed, timeout)
        first_cause = next((causes[address] for address in failed if address in causes), None)
        raise ChannelReadFailedError(failed, causes=causes) from first_cause
    return [result[address].value for address in addresses]


async def _read_failure_causes(
    connector: "ControlSystemConnector", failed: list[str], timeout: float | None
) -> dict[str, BaseException]:
    """Re-read each failed channel on its own and collect the exception it raises.

    A batch read keeps only which channels failed, not why. The single read
    raises the connector's own exception, which is what a caller branches on.
    The re-read only explains the failure: a channel that answers this time is
    still reported as failed, since the batch it belongs to did not read it.
    """
    kwargs = {} if timeout is None else {"timeout": timeout}
    results = await asyncio.gather(
        *(connector.read_channel(address, **kwargs) for address in failed),
        return_exceptions=True,
    )
    return {
        address: outcome
        for address, outcome in zip(failed, results, strict=True)
        if isinstance(outcome, BaseException)
    }


async def _write_channels_async(channel_values: dict[str, Any], **kwargs) -> None:
    """Internal async implementation for writing multiple channels."""
    if len(channel_values) == 1:
        [(address, value)] = channel_values.items()
        await _write_channel_async(address, value, **kwargs)
    else:
        # Same pin as the single-channel path, which the branch above reaches
        # through _write_channel_async. The pin is the only step shared with it:
        # the net, the attempts and write_multiple_channels below cover every
        # channel before any outcome is raised.
        _assert_target_pin()

        from osprey_connectors.control_system import raise_for_write_results
        from osprey_connectors.errors import ChannelLimitsViolationError, ChannelWriteBlockedError

        connector = await _get_connector()

        # Validate every value before any of them is sent, with the same
        # connector-supplied reader the single-channel path uses.
        if _limits_validator is not None:
            read_current = connector.current_value_reader()
            for channel_address, value in channel_values.items():
                _limits_validator.validate(channel_address, value, read_current=read_current)

        for channel_address in channel_values:
            _notify_write(channel_address, _WRITE_PHASE_ATTEMPT)

        try:
            results = await connector.write_multiple_channels(
                list(channel_values.items()), **kwargs
            )
        except (ChannelLimitsViolationError, ChannelWriteBlockedError) as exc:
            # A refusal raised partway names the one channel it refused; every
            # other channel's outcome stays unknown.
            if exc.channel_address in channel_values:
                _notify_write(exc.channel_address, _WRITE_PHASE_REFUSED)
            raise
        # Every channel's outcome is reported before any raise: a failure on one
        # channel must not hide that the others already went out.
        for result in results:
            _notify_outcome(result.channel_address, result.outcome)
        # Same denial contract as the single-channel path: a refusal or an
        # unconfirmed write must raise rather than return.
        raise_for_write_results(results)


def _run_async(coro) -> Any:
    """Run async coroutine synchronously.

    Handles both subprocess and Jupyter notebook contexts correctly.

    Only the loop probe sits inside the ``try``: the ``RuntimeError`` it
    raises is the one signal that there is no running loop. Whatever the
    coroutine itself raises — including :class:`ControlTargetChangedError`,
    which is a ``RuntimeError`` too — must propagate unchanged from either
    branch, never be mistaken for that signal and retried.
    """
    if _pool_mode():
        return _run_on_pool_loop(coro)

    try:
        # Try to get running loop (e.g., in Jupyter with nest_asyncio)
        asyncio.get_running_loop()
    except RuntimeError:
        # No running loop - we're in a subprocess, use asyncio.run()
        return asyncio.run(coro)

    # If we have a running loop, we need to run in a new thread
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future = executor.submit(asyncio.run, coro)
        return future.result()


def _run_on_pool_loop(coro) -> Any:
    """Run *coro* on the pool's loop and wait for it, from any thread or loop.

    The pool is bound to the first loop it is used on, so every call of a
    pooled process goes to that one loop. The coroutine's value or exception
    comes back unchanged.

    Raises:
        RuntimeError: If called from the pool's own loop, which would wait on
            itself, or from a forked child of the process that started it; the
            coroutine is closed unrun.
    """
    try:
        loop = _pool_event_loop()
    except RuntimeError:
        coro.close()
        raise
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        coro.close()
        raise RuntimeError(
            "The runtime's synchronous API cannot be called from its own connector loop"
        )
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


# ========================================================
# Public synchronous API
# ========================================================


def write_channel(channel_address: str, value: Any, **kwargs) -> None:
    """Write value to control system channel.

    Works with any configured control system.

    Synchronous function - no 'await' needed. This is a synchronous put, like
    an EPICS ``caput`` or a TANGO ``write_attribute``.

    Args:
        channel_address: Channel address to write to, in the grammar the
            deployment's control system uses
        value: Value to write (will be coerced to appropriate type)
        **kwargs: Additional arguments passed to connector
                  - timeout: Operation timeout in seconds
                  - confirm: Whether to re-read the channel and compare it
                    against the value sent. Omit (or pass None) to let the
                    channel resolve its own confirm default; pass True or
                    False to override it for this write.

    Raises:
        ChannelLimitsViolationError: If value violates channel safety limits
        ChannelWriteBlockedError: If the write was refused and no value was
            written — by policy, limits, or validation (never attempted), or by
            the control system itself (CONTROL_SYSTEM_REFUSED)
        ChannelWriteFailedError: If the write was attempted but did not come
            back confirmed — the control system did not take it (FAILED), a
            confirming re-read holds a different value (MISMATCH), or the
            write was not acknowledged in time or the confirming re-read itself
            failed (UNCONFIRMED)
        ControlTargetChangedError: If the session switched control target after
            this execution started; nothing was written
        TimeoutError: If operation times out

    Examples:
        >>> from osprey.runtime import write_channel
        >>> write_channel("BEAM:CURRENT", 500.0)
        >>> write_channel("MAGNET:FIELD", 2.5, timeout=10.0)
    """
    _run_async(_write_channel_async(channel_address, value, **kwargs))


def settle(demands: "Mapping[str, float]", *, timeout_s: float | None = None) -> None:
    """Wait until each written setpoint's readback is within its stated bound.

    Synchronous function - no 'await' needed. Call it after
    :func:`write_channel`. Each setpoint's readback (its ``pair`` in the
    render's facility file, else the setpoint itself) is read through the
    same connector until it is within the setpoint's ``tolerance`` of the
    demand; on the simulator a setpoint that states none settles within its
    readback's motion band. A setpoint with neither is not waited on.

    Args:
        demands: Setpoint address to the value written, in the channel's unit.
        timeout_s: Seconds the readbacks have to settle; :data:`SETTLE_TIMEOUT_S`
            when omitted.

    Raises:
        FileNotFoundError: No deployment config is found, or the render has no
            facility file; nothing was read.
        ValueError: An address is no setpoint in the facility file, or the
            facility file cannot be read or carries a header this reader does
            not read (the message names the rebuild, ``osprey build``); nothing
            was read.
        SettleTimeoutError: A readback was not within its bound in time
            (:class:`osprey_connectors.settle.SettleTimeoutError`, a ``TimeoutError``).
        SettleReadError: A readback that cannot be reached, is not a channel,
            or times out, or one that answered no value
            (:class:`osprey_connectors.settle.SettleReadError`, a
            ``ChannelReadFailedError``); names the readback. A lost connector
            raises its own error.

    Examples:
        >>> from osprey.runtime import settle, write_channel
        >>> write_channel("MAGNET:H01", 5.0)
        >>> settle({"MAGNET:H01": 5.0})
    """
    landings = _landings(demands)
    if landings:
        wait = SETTLE_TIMEOUT_S if timeout_s is None else timeout_s
        _run_async(_settle_async(landings, wait))


def settle_bounds(demands: "Mapping[str, float]") -> dict[str, float]:
    """How close each setpoint must read to its value to count as holding it.

    Synchronous function - no 'await' needed. The bound is the one
    :func:`settle` waits for: the setpoint's ``tolerance`` in the render's
    facility file, else on the simulator its readback's motion band. A
    setpoint with neither is left out.

    Args:
        demands: Setpoint address to a value in the channel's unit.

    Returns:
        Each setpoint that has a bound, mapped to it.

    Raises:
        FileNotFoundError: No deployment config is found, or the render has no
            facility file.
        ValueError: An address is no setpoint in the facility file, or the
            facility file cannot be read.

    Examples:
        >>> from osprey.runtime import settle_bounds
        >>> bounds = settle_bounds({"MAGNET:H01": 5.0})
    """
    return {landing.setpoint: landing.bound for landing in _landings(demands)}


async def _settle_async(landings: "list[Landing]", timeout_s: float) -> None:
    """Internal async implementation of :func:`settle`."""
    import osprey_connectors.settle as settle_step

    connector = await _get_connector()
    await settle_step.settle(connector, landings, timeout_s=timeout_s)


def _landings(demands: "Mapping[str, float]") -> "list[Landing]":
    """One landing per setpoint that has a bound, as the render's facility file states it.

    A further address of a wiring record settles as its record.
    """
    from osprey_connectors.settle import Landing, settle_bound
    from osprey_connectors.simulation.envelope import motion_envelope
    from osprey_connectors.types import is_simulated, resolve_control_system_type

    path, records = _facility_records()
    simulated: bool | None = None
    landings: list[Landing] = []
    for address, demand in demands.items():
        channel = records.record("channel", address)
        if channel is None or channel.get("role") != "setpoint":
            raise ValueError(f"{address} is no setpoint in {path}")
        own = records.record_address(address)
        held = records.channel(address) or channel
        pair = held.get("pair")
        readback = str(pair) if pair and pair != own else address
        if simulated is None:
            section = _target_connector_config() or _control_system_section()
            simulated = is_simulated(resolve_control_system_type(section))
        read = records.record("channel", readback) or {}
        motion = 0.0
        if simulated:
            start = records.engine_start(readback)
            motion = motion_envelope(read.get("simulation"), start=start)
        bound = settle_bound(
            held.get("tolerance"), float(demand), motion=motion, simulated=simulated
        )
        if bound is not None:
            landings.append(Landing(address, readback, float(demand), bound))
    return landings


def _facility_records() -> "tuple[Path, FacilityRecords]":
    """The render's facility file and its records.

    Parsed once per path and modification time.

    Raises:
        FileNotFoundError: No deployment config is found, or the render has no facility file.
        FacilityFileError: The facility file cannot be read, is not a JSON
            object, or carries a header this reader does not read; the message
            names the rebuild (:class:`osprey_facility.errors.FacilityFileError`,
            a ``ValueError``).
        ValueError: The facility file holds no ``channels`` list.
    """
    global _facility_parsed

    from osprey.channel_roster.sources import facility_file_path
    from osprey_connectors.config import get_full_configuration
    from osprey_facility.reading import load_facility
    from osprey_facility.records import FacilityRecords

    config = get_full_configuration()
    path = facility_file_path(config)
    try:
        mtime_ns = path.stat().st_mtime_ns
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} does not exist; run `osprey build` to render the facility file"
        ) from None
    with _facility_lock:
        parsed = _facility_parsed
    if parsed is not None and parsed[0] == path and parsed[1] == mtime_ns:
        return path, parsed[2]
    document = load_facility(path)
    records = document.get("channels")
    if not isinstance(records, list):
        raise ValueError(f"{path} holds no 'channels' list")
    held = FacilityRecords(document)
    with _facility_lock:
        _facility_parsed = (path, mtime_ns, held)
    return path, held


def read_channel(channel_address: str, **kwargs) -> Any:
    """Read value from control system channel.

    Works with any configured control system.

    Synchronous function - no 'await' needed. This is a synchronous get, like
    an EPICS ``caget`` or a TANGO ``read_attribute``.

    Args:
        channel_address: Channel address to read from, in the grammar the
            deployment's control system uses
        **kwargs: Additional arguments passed to connector
                  - timeout: Operation timeout in seconds

    Returns:
        Current value of the channel. An enum-typed channel reads as its
        integer state index; the matching state names ride on the reading's
        metadata as ``enum_label`` / ``enum_labels``, which the channel_read
        tool reports and which this value-only helper does not return.

        ``None`` when the connector reports the reading without a value. The
        EPICS-family connectors answer a read timeout that way instead of
        raising, so on those connectors ``None`` here means the channel did
        not answer. :func:`read_channels` treats the same ``None`` as a failed
        read and raises ``ChannelReadFailedError``.

    Raises:
        RuntimeError: If read operation fails
        TimeoutError: If operation times out on a connector that raises for
            a timeout

    Examples:
        >>> from osprey.runtime import read_channel
        >>> current = read_channel("BEAM:CURRENT")
        >>> print(f"Current: {current}")
    """
    return _run_async(_read_channel_async(channel_address, **kwargs))


def read_channels(addresses: "Sequence[str]", *, timeout: float | None = None) -> list[Any]:
    """Read several channels in one connector call.

    Synchronous function - no 'await' needed. The whole batch goes to the
    connector's ``read_multiple_channels`` at once, over the same connector
    ``read_channel`` uses.

    Args:
        addresses: Channel addresses to read, in the grammar the deployment's
            control system uses. A repeated address is read once and its value
            returned at every position it was asked for.
        timeout: Operation timeout in seconds, passed to the connector

    Returns:
        One value per address, in the order the addresses were given.

    Raises:
        TypeError: If ``addresses`` is a single string rather than a sequence
            of addresses
        ChannelReadFailedError: If any channel could not be read — the
            connector left it out of its result, or reported its value as
            ``None``. ``addresses`` on the error names every failed channel;
            no values are returned for the rest.

    Examples:
        >>> from osprey.runtime import read_channels
        >>> h01, h02 = read_channels(["MAGNET:H01", "MAGNET:H02"])
    """
    if isinstance(addresses, str):
        raise TypeError("read_channels takes a sequence of addresses, not a single string")
    values: list[Any] = _run_async(_read_channels_async(list(addresses), timeout))
    return values


def channel_limits(address: str) -> "ChannelLimitsConfig | None":
    """Return the configured limits for one channel, or ``None``.

    Reads the limits database of the validator the executor sandbox's prelude
    injected as ``_limits_validator``. That prelude is its only writer, so an
    in-process caller that ran no prelude — a notebook kernel, a test, a
    library imported outside the sandbox — always gets ``None`` here, even
    though its connector may still enforce limits of its own.

    Args:
        address: Channel address, spelled as it appears in the limits database.

    Returns:
        A copy of the channel's ``ChannelLimitsConfig`` (``min_value``,
        ``max_value``, ``max_step``, ``writable``) when a validator is injected
        and lists the address; ``None`` when no validator is injected or the
        address has no entry. Editing the copy leaves the limits the runtime
        enforces unchanged.
    """
    if _limits_validator is None:
        return None
    config: ChannelLimitsConfig | None = _limits_validator.limits.get(address)
    if config is None:
        return None
    return dataclasses.replace(config)


def write_channels(channel_values: dict[str, Any], **kwargs) -> None:
    """Write multiple channels.

    Convenience function for writing multiple channels. Writes are performed
    sequentially but all use the same connector.

    Synchronous function - no 'await' needed.

    Args:
        channel_values: Dictionary mapping channel names to values
        **kwargs: Additional arguments passed to each write (timeout, confirm
                  -- see write_channel). A batch carries one confirm for
                  every channel in it; omit it (or pass None) to let each
                  channel resolve its own confirm default instead.

    Raises:
        ChannelLimitsViolationError: If a value violates channel safety limits
        ChannelWriteBlockedError: If any write was refused and no value was
            written — by policy, limits, or validation (never attempted), or by
            the control system itself (CONTROL_SYSTEM_REFUSED). A batch stopped
            at its checks raises for the refused write, not for one it held back.
        ChannelWriteFailedError: If any write did not come back confirmed —
            FAILED, MISMATCH, or UNCONFIRMED. Writes before the failing one
            have already been applied.
        ControlTargetChangedError: If the session switched control target after
            this execution started; nothing was written

    Examples:
        >>> from osprey.runtime import write_channels
        >>> write_channels({
        ...     "MAGNET:H01": 5.0,
        ...     "MAGNET:H02": 5.2,
        ...     "MAGNET:H03": 4.8
        ... })
    """
    _run_async(_write_channels_async(channel_values, **kwargs))


async def _disconnect_locked() -> None:
    """Disconnect and drop the runtime connector. The lock must be held already.

    Split out of :func:`cleanup_runtime` for :func:`_get_connector`, which
    disconnects and rebuilds inside one critical section: ``asyncio.Lock`` is
    not reentrant, so a rebuild that called ``cleanup_runtime`` would wait on a
    lock it is holding itself.
    """
    global _runtime_connector, _connector_stamp, _connector_launch_pin, _connector_writes

    if _runtime_connector is None:
        return
    try:
        # Check if connector has cleanup method
        if hasattr(_runtime_connector, "disconnect"):
            await _runtime_connector.disconnect()
        elif hasattr(_runtime_connector, "close"):
            await _runtime_connector.close()
        logger.debug("Runtime connector cleaned up")
    except Exception as e:
        logger.warning(f"Error during connector cleanup: {e}")
    finally:
        _runtime_connector = None
        _connector_stamp = None
        _connector_launch_pin = None
        _connector_writes = None


async def cleanup_runtime() -> None:
    """Cleanup runtime resources.

    Disconnects connector and releases resources. Called automatically
    at end of execution, but can be called manually if needed.

    This is particularly useful for long-running notebook sessions to
    ensure connections don't become stale.

    A connector-host pool, when this process holds one, is closed on its own
    loop — whichever loop this is awaited on — and dropped, so a later call
    builds a fresh one.
    """
    loop = _pool_loop
    if _connector_pool is not None and loop is not None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            await _close_pool()
        else:
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_close_pool(), loop))
        return
    async with _connector_lock:
        await _disconnect_locked()


async def _close_pool() -> None:
    """Disconnect the pooled connector, close the pool and drop it, on its loop."""
    global _connector_pool

    async with _connector_lock:
        await _disconnect_locked()
        pool, _connector_pool = _connector_pool, None
        if pool is None:
            return
        try:
            await pool.close()
            logger.debug("Connector-host pool closed")
        except Exception as e:
            logger.warning(f"Error during connector-host pool cleanup: {e}")


# Register cleanup on module exit
def _cleanup_on_exit() -> None:
    """Close this process's runtime at interpreter exit.

    The pool is closed on its loop first, then the loop is stopped, joined and
    closed; a loop can outlive its pool, so the loop stop is unconditional. A
    process forked after the loop started holds neither the pool's children
    nor the loop's thread, so it leaves both to the parent.
    """
    if _pool_loop_pid is not None and os.getpid() != _pool_loop_pid:
        return
    if _runtime_connector is not None or _connector_pool is not None:
        # Best effort cleanup
        with contextlib.suppress(Exception):
            asyncio.run(cleanup_runtime())
    _stop_pool_loop()


atexit.register(_cleanup_on_exit)
