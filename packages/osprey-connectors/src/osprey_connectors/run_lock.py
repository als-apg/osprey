"""The run lock: one read-write run per control target.

A read-write run holds its control target's run lock for the whole run, so two
runs never drive one machine at once, from any process and any container of
the deployment. The lock is a non-blocking ``flock`` on
``<lock directory>/<target>/run.lock``. That only works if every process of
the deployment resolves the SAME file for a target, so the lock directory is
deployment-wide, never under a per-container agent-data root. Each target's
directory holds no file but ``run.lock``.

**The lock directory.** Every call that reaches the lock takes ``root``, the
directory holding one subdirectory per target. It is resolved in this order:

1. ``root``, when given;
2. :data:`LOCK_DIR_ENV_VAR` (``OSPREY_GUARDED_RUN_DIR``), when set and not blank;
3. ``<project root>/var/guarded_run``, when the process belongs to a deployment
   repo (:func:`~osprey_connectors.workspace.resolve_project_root`, accepted
   only when it holds the repo's ``profile.yml`` or a rendered config).

With none of these the call raises :class:`GuardedRunDirError`: there is no
default directory, and no run without a lock. A ``root`` or variable that is
not an absolute path is refused, because a relative one names another file in
every process started elsewhere.

The deploy provisions ``var/guarded_run/<target>/`` on the host before compose
runs and binds ``var/guarded_run`` read-write at the same place under the
container repo root of every container that runs the agent, so the path
resolved inside a container names the one host directory. A process run on the
host itself has no mount to rely on, and the directory is created here when it
is missing: ``var/`` at the process's default mode, ``guarded_run`` and each
target's directory at :data:`GUARDED_RUN_DIR_MODE`. A ``root`` given by
argument or variable is the caller's: it is opened as named and created at the
process's default mode when missing, and each target's directory under it at
:data:`GUARDED_RUN_DIR_MODE`.

The target's directory is keyed by the target NAME (``live``, ``va`` or
``standin``), so two runs aimed at one machine contend for one lock however
each was launched. A process carries the target it was stamped with
(``OSPREY_CONTROL_TARGET``); an unstamped process, and the executor's
``baseline`` stand-in for "no recorded target", are on the deployment's own
baseline target, and resolve to its name.

**The holder record.** :func:`lock` takes the target's lock without blocking
and writes its holder into the lock file, emptied on release: one JSON object
with the keys ``pid`` (int), ``started`` (ISO-8601 UTC, to the second),
``owner``, ``target``, ``identity`` and ``tool`` (each a string or ``null``).
It is a stored format that every release reads: a reader ignores a key it does
not know, and a key that is missing, or holds a value of another type, is
unknown. A second run on the target, from this or any other process or
container, raises :class:`OspreyRunBusy`, which names only what the record
names. A readonly run raises :class:`OspreyWriteRefused` before the lock is
taken.

The lock belongs to the process, not to the thread that took it. A process
holds one run lock at a time; a thread that asks again is busy like any second
run, and a caller that means to run under the process's hold says so
(``lock(target, join=True)``). The hold keeps the run's :class:`ActionContext`
(:func:`held_context`): whose run it is and on what target it was admitted.

A forked child never holds the run lock, at any moment, from any thread. A
lock entry, from the open of the directory to publishing the hold, and a
release run under one process-wide lock, and a fork takes that lock before it
forks, so it waits at most for a lock entry's system calls; the child then
closes every descriptor of the hold without unlocking the parent's. A child
started with ``subprocess`` or ``exec`` never inherits the lock, because its
descriptors are close-on-exec.

Nothing here records or restores a setpoint: a run that is killed or fails
leaves the machine where it stopped. A single write outside a run takes no
lock and is not checked against it.

This module imports only the standard library at import time, and the
package's ``types``, ``workspace`` and ``posture_env`` when a lock is asked
for. ``fcntl`` makes it POSIX-only.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import stat
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple

__all__ = [
    "BLUESKY_PLAN_TOOL",
    "ENV_CONTROL_IDENTITY",
    "GUARDED_RUN_DIR",
    "GUARDED_RUN_DIR_MODE",
    "LOCK_DIR_ENV_VAR",
    "LOCK_FILE_NAME",
    "ActionContext",
    "GuardedRunDirError",
    "OspreyRunBusy",
    "OspreyWriteRefused",
    "guarded_run_dir",
    "guarded_run_target",
    "held_context",
    "lock",
    "target_limits_off",
]

#: The environment variable naming the lock directory when no ``root`` is passed.
LOCK_DIR_ENV_VAR: Final = "OSPREY_GUARDED_RUN_DIR"

#: The lock directory's name under a deployment repo's state zone (``var/``).
GUARDED_RUN_DIR: Final = "guarded_run"

#: The lock a read-write run holds on its target for the whole run.
LOCK_FILE_NAME: Final = "run.lock"

#: The environment variable naming the control identity a process writes as;
#: the holder record names it, so a busy run says who holds the target.
ENV_CONTROL_IDENTITY: Final = "OSPREY_CONTROL_IDENTITY"

#: The mode a guarded-run directory created here gets: setgid, so files created
#: under it take the directory's group, and group-writable, so every process of
#: the deployment sharing that group can take the lock.
GUARDED_RUN_DIR_MODE: Final = 0o2775

#: The tool a Bluesky plan's hold names.
BLUESKY_PLAN_TOOL: Final = "bluesky_plan"

#: The target stamp a process was launched with. Private: the framework owns it
#: (``osprey.runtime.ENV_CONTROL_TARGET``, held equal to this by test).
_ENV_CONTROL_TARGET: Final = "OSPREY_CONTROL_TARGET"

#: Why a guarded run refuses to start in a readonly run. Carries the readonly
#: marker every readonly refusal shares.
_READONLY_REASON: Final = "readonly execution mode: a guarded run needs execution_mode='readwrite'"

#: The executor's spelling of "no recorded control target". It names no
#: machine, so it is never a directory; it resolves to the baseline's name.
_BASELINE_STAND_IN: Final = "baseline"

#: What every refusal of a name in a guarded-run directory ends with.
_FILES_ONLY: Final = "the guarded-run directory holds files only"

#: The mode a lock file created here gets, whatever the umask.
_FILE_MODE: Final = 0o664

#: The longest holder record read back; a record is well under 1 KiB.
_RECORD_READ_LIMIT: Final = 4096

#: What a busy refusal calls the holder, by the tool its record names.
_HOLDER_WORDS: Final = {
    BLUESKY_PLAN_TOOL: "a Bluesky plan",
    "pyaml_measure": "a pyAML measurement",
    "execute": "a script",
    "execute_file": "a script",
}


def _holder_words(tool: str | None) -> str:
    """The operator's words for a holder whose record names *tool*."""
    if tool is None:
        return "another guarded run"
    return _HOLDER_WORDS.get(tool, f"a {tool} run")


@dataclass(frozen=True)
class ActionContext:
    """Whose run a hold is, and on what it was admitted.

    Attributes:
        target: The control target the run drives.
        owner: The account the run acts for, ``None`` when it acts for nobody.
        approved_target: The target the run was admitted on; a run is never
            admitted on one target and driven on another.
        limits_off: Limits checking is explicitly off for ``target``: its
            limits posture is complete and states ``enabled: false``. A fact
            of the deployment, never the caller's: the lock refuses a context
            whose ``limits_off`` is not :func:`target_limits_off` of the target.
        tool: The tool the run was admitted for (``execute``, ``execute_file``,
            ``pyaml_measure``, :data:`BLUESKY_PLAN_TOOL`); ``None`` for a run
            that names none.
    """

    target: str
    owner: str | None
    approved_target: str
    limits_off: bool = False
    tool: str | None = None


class OspreyWriteRefused(Exception):
    """A write was refused and no value of the call was written.

    Treat it as a stop, not a retry.

    Attributes:
        reason: One-line reason taken from the refusal.
        channel_address: The refused channel, when the refusal names one.
    """

    def __init__(self, reason: str, channel_address: str | None = None) -> None:
        self.reason = reason
        self.channel_address = channel_address
        where = f" to '{channel_address}'" if channel_address else ""
        super().__init__(f"OSPREY refused the write{where}: {reason}")


class GuardedRunDirError(RuntimeError):
    """The guarded-run directory for a target cannot be resolved or written."""


class OspreyRunBusy(Exception):
    """Another guarded run holds the target's run lock; this run did not start.

    Every holder field is ``None`` when the record does not name it.

    Attributes:
        root: The guarded-run directory holding the lock.
        pid: The holder's process id as its record names it, ``None`` when the
            record could not be read.
        started: When the holder took the lock (ISO-8601), ``None`` when unknown.
        owner: The account the holder's run acts for.
        target: The control target the holder's run drives.
        identity: The control identity the holder writes as.
        tool: The tool the holder's run was admitted for.
    """

    def __init__(
        self,
        root: str,
        pid: int | None = None,
        started: str | None = None,
        owner: str | None = None,
        target: str | None = None,
        identity: str | None = None,
        tool: str | None = None,
    ) -> None:
        self.root = root
        self.pid = pid
        self.started = started
        self.owner = owner
        self.target = target
        self.identity = identity
        self.tool = tool

        # One line per fact the record names; a field it does not name has no line.
        named = (("owner", owner), ("since", started), ("pid", pid), ("identity", identity))
        subject = "the target" if target is None else f"target {target}"
        super().__init__(
            "\n".join(
                (
                    f"{subject} is busy: {_holder_words(tool)} is running on it",
                    *(f"{label} {value}" for label, value in named if value is not None),
                    f"lock {root}",
                )
            )
        )


# -- the run state of this process ---------------------------------------------------
#
# Every fact of the hold is a field of ``_STATE``, read and changed with ``_LOCK``
# held. Both are module globals read at the moment of use, so a forked child
# (``_reset_in_child``) and a test can replace them. ``_LOCK`` is held only across
# system calls, never across a deployment lookup, an import, a write or another
# lock's acquisition, so a fork may wait for it and a lock entry is never split
# by a fork.


@dataclass(frozen=True)
class _Hold:
    """The run lock this process holds.

    Attributes:
        target: The control target's name.
        directory: The target's guarded-run directory.
        fd: The locked lock file's descriptor.
        dir_fd: The open descriptor of ``directory``; the lock is opened relative to it.
        started: When the lock was taken (ISO-8601), as the holder record says.
        context: The run's :class:`ActionContext`, ``None`` when the lock was
            taken without one.
    """

    target: str
    directory: Path
    fd: int
    started: str
    dir_fd: int
    context: ActionContext | None = None


@dataclass
class _RunState:
    """Every fact of this process's run lock: the hold, ``None`` when none is held."""

    hold: _Hold | None = None


#: The one lock every reader and writer of :data:`_STATE` holds.
_LOCK = threading.Lock()

#: The state of this process's run lock.
_STATE = _RunState()

#: Whether the fork hooks (:func:`_register_fork_hook`) are registered in this process.
_FORK_HOOK_REGISTERED = False
_FORK_HOOK_GUARD = threading.Lock()


def _reset_in_child() -> None:
    """Give a forked child a new lock and a state that holds nothing.

    The child's copy of :data:`_LOCK` is held by the fork's own acquire and is
    replaced, never released. The parent's descriptors are closed before this
    is called.
    """
    global _LOCK, _STATE
    _LOCK = threading.Lock()
    _STATE = _RunState()


def _acquire_for_fork() -> None:
    """Take :data:`_LOCK` before this process forks.

    A lock entry and a release run under that lock, so a fork waits until the
    run state names every descriptor of the lock this process holds.
    """
    _LOCK.acquire()


def _release_after_fork() -> None:
    """Release, in the parent, the :data:`_LOCK` the fork took."""
    _LOCK.release()


def _drop_held_locks_in_child() -> None:
    """Close, in a forked child, the run lock and its directory the parent holds.

    A forked child shares the lock's open file description, so without this a
    child that outlives a killed holder would keep the target busy under a
    dead pid. The child closes its copies and never unlocks, which would
    release the parent's lock, then starts from a run state that holds nothing
    and a lock of its own.
    """
    hold = _STATE.hold
    if hold is not None:
        with contextlib.suppress(OSError):
            os.close(hold.fd)
        with contextlib.suppress(OSError):
            os.close(hold.dir_fd)
    _reset_in_child()


def _register_fork_hook() -> None:
    """Order this process's forks against the run lock, once per process."""
    global _FORK_HOOK_REGISTERED
    with _FORK_HOOK_GUARD:
        if not _FORK_HOOK_REGISTERED:
            os.register_at_fork(
                before=_acquire_for_fork,
                after_in_parent=_release_after_fork,
                after_in_child=_drop_held_locks_in_child,
            )
            _FORK_HOOK_REGISTERED = True


# -- the directory -------------------------------------------------------------------


def _open_dir(name: str | Path, *, dir_fd: int | None = None, where: Path) -> int:
    """Open the directory ``name`` for reading, never through a link at ``name``.

    Raises:
        GuardedRunDirError: ``name`` is a link or not a directory.
        FileNotFoundError: There is no ``name``.
        OSError: Any other failure to open, unchanged.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        return os.open(name, flags, dir_fd=dir_fd)
    except FileNotFoundError:
        raise
    except OSError as exc:
        # The open has failed; this only words the refusal.
        is_link = False
        with contextlib.suppress(OSError):
            is_link = stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode)
        if is_link:
            raise GuardedRunDirError(
                f"{where} is a link; a guarded-run directory is never a link"
            ) from None
        if exc.errno == errno.ENOTDIR:
            raise GuardedRunDirError(f"{where} is not a directory") from None
        raise


def _open_name(name: str, flags: int, *, dir_fd: int, create: bool) -> tuple[int, bool]:
    """Open ``name`` in ``dir_fd``; with *create*, create it exclusively when missing.

    A name removed between the exclusive create and the open of the existing
    file is tried once more, the second missing name raised.

    Returns:
        ``(fd, created)``.
    """
    if not create:
        return os.open(name, flags, dir_fd=dir_fd), False
    exclusive = flags | os.O_CREAT | os.O_EXCL
    for last in (False, True):
        try:
            return os.open(name, exclusive, _FILE_MODE, dir_fd=dir_fd), True
        except FileExistsError:
            pass
        try:
            return os.open(name, flags, dir_fd=dir_fd), False
        except FileNotFoundError:
            if last:
                raise
    raise AssertionError("unreachable: the second missing name is raised")


def _open_regular(
    name: str, flags: int, *, dir_fd: int, where: Path, create: bool = False
) -> tuple[int, bool]:
    """Open the lock file ``name`` in the open directory ``dir_fd``.

    The one way the lock file is opened. A link at ``name`` is not followed,
    the open never waits for the other end of a FIFO, and the descriptor is
    accepted only when it is a regular file with exactly one name; that is
    checked on the descriptor before anything reads, writes, truncates or
    changes the mode of it. Whether the file was created is the exclusive
    create's answer, never a look at the name.

    Returns:
        ``(fd, created)``: the blocking, close-on-exec descriptor and whether
        this call created the file.

    Raises:
        GuardedRunDirError: ``name`` is a link, has more than one hard link,
            is not a regular file, or was replaced while it was opened.
        FileNotFoundError: There is no ``name`` and ``create`` is not set.
        OSError: Any other failure to open, unchanged.
    """
    flags |= os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    replaced = False
    while True:
        try:
            fd, created = _open_name(name, flags, dir_fd=dir_fd, create=create)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise GuardedRunDirError(f"{where} is a link; {_FILES_ONLY}") from None
            if exc.errno in (errno.EISDIR, errno.ENXIO):
                raise GuardedRunDirError(f"{where} is not a regular file; {_FILES_ONLY}") from None
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise GuardedRunDirError(f"{where} is not a regular file; {_FILES_ONLY}")
            if st.st_nlink > 1:
                raise GuardedRunDirError(f"{where} has {st.st_nlink} hard links; {_FILES_ONLY}")
            if st.st_nlink == 0 and replaced:
                raise GuardedRunDirError(f"{where} was replaced while it was opened")
            if st.st_nlink == 1:
                os.set_blocking(fd, True)
                if created:
                    os.fchmod(fd, _FILE_MODE)
                return fd, created
        except BaseException:
            os.close(fd)
            raise
        # No name holds this file any more: a rename replaced it between the
        # open and the check. The name is opened once more.
        os.close(fd)
        replaced = True


def guarded_run_target(target: str | None) -> str:
    """The control-target name a guarded run's directory is keyed by.

    Args:
        target: The target the run is for. ``None`` reads the process's target
            stamp (``OSPREY_CONTROL_TARGET``). An absent stamp and the
            executor's ``baseline`` both mean the deployment's own baseline
            target, and resolve to the name
            :func:`osprey_connectors.types.baseline_target` gives the resolved
            config's ``control_system`` section.

    Returns:
        ``live``, ``va`` or ``standin``.

    Raises:
        GuardedRunDirError: If the name is not one of the control targets,
            which would otherwise become a directory of its own.
    """
    from osprey_connectors.types import CONTROL_TARGETS, baseline_target

    if target is None:
        target = os.environ.get(_ENV_CONTROL_TARGET, "").strip() or None
    if target is None or target == _BASELINE_STAND_IN:
        from osprey_connectors.workspace import load_osprey_config

        section = load_osprey_config().get("control_system")
        target = baseline_target(section if isinstance(section, dict) else {})
    if target not in CONTROL_TARGETS:
        raise GuardedRunDirError(
            f"Unknown control target {target!r} for a guarded run. "
            f"Valid targets are {', '.join(CONTROL_TARGETS)}."
        )
    return target


def _repo_root() -> Path:
    """The deployment repo root this process belongs to.

    Resolved the way every runtime path is anchored
    (:func:`osprey_connectors.workspace.resolve_project_root`), and accepted
    only when it holds the repo's ``profile.yml`` or a rendered config: that
    resolver ends in the working directory when nothing else answers, and a
    guarded-run directory planted wherever a process was started would be one
    no other process of the deployment finds.
    """
    from osprey_connectors.workspace import (
        _PROFILE_FILENAME,
        load_osprey_config,
        rendered_config_path,
        resolve_project_root,
    )

    root = resolve_project_root(load_osprey_config())
    markers = (root / _PROFILE_FILENAME, rendered_config_path(root), root / "config.yml")
    if not any(marker.is_file() for marker in markers):
        raise GuardedRunDirError(
            f"guarded runs need var/{GUARDED_RUN_DIR}: no deployment repo root "
            f"found (resolved {root}, which holds no {_PROFILE_FILENAME} or config.yml). "
            f"Outside a deployment, name the lock directory with {LOCK_DIR_ENV_VAR}."
        )
    return root


class _Base(NamedTuple):
    """Where the lock directory is.

    Attributes:
        path: The directory opened as named.
        levels: The shared levels under it that lead to the lock directory.
        label: How a refusal names the lock directory.
    """

    path: Path
    levels: tuple[str, ...]
    label: str


def _lock_base(root: Path | str | None) -> _Base:
    """Where the lock directory is, resolved as the module doc states.

    *root*, else :data:`LOCK_DIR_ENV_VAR`, is a base with no level of its own;
    a deployment repo's is ``var/`` with the level ``guarded_run``.

    Raises:
        GuardedRunDirError: The given directory is not absolute, or none is
            given and there is no deployment repo root.
    """
    if root is not None:
        text, source = str(root), "the run-lock root"
    else:
        text, source = os.environ.get(LOCK_DIR_ENV_VAR, ""), LOCK_DIR_ENV_VAR
    if text.strip():
        base = Path(text)
        if not base.is_absolute():
            raise GuardedRunDirError(
                f"{source} {text!r} is not an absolute path; every process must "
                "resolve the same lock directory"
            )
        return _Base(base, (), str(base))
    from osprey_connectors.workspace import _STATE_DIR_NAME

    return _Base(
        _repo_root() / _STATE_DIR_NAME,
        (GUARDED_RUN_DIR,),
        f"{_STATE_DIR_NAME}/{GUARDED_RUN_DIR}",
    )


def _open_levels(base: Path, levels: tuple[str, ...], *, create: bool) -> int:
    """Open ``base/levels...``, never through a link at any of *levels*.

    *base* is opened as named: only the deployment's owner, or the caller who
    named it, places it. Each of *levels* is shared by every identity that runs
    on the target, so each is opened relative to its parent's descriptor and
    refused when it is a link. With *create* a missing *base* is created with
    the process's default mode and each missing level at
    :data:`GUARDED_RUN_DIR_MODE`, set on the descriptor of the directory this
    call created; one that already exists keeps the mode it has, because inside
    a container it is the deploy's, and a concurrent process may have created it.

    Returns:
        The open descriptor of the last level.

    Raises:
        GuardedRunDirError: A level is a link or not a directory.
        FileNotFoundError: A level is missing and *create* is not set.
        OSError: A level cannot be created or opened.
    """
    if create:
        base.mkdir(parents=True, exist_ok=True)
    parent = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    where = base
    for name in levels:
        where = where / name
        try:
            made = False
            if create:
                try:
                    os.mkdir(name, dir_fd=parent)
                    made = True
                except FileExistsError:
                    # The deploy or a concurrent process made it: it is opened
                    # below as it is, and keeps the mode it has.
                    pass
            fd = _open_dir(name, dir_fd=parent, where=where)
        finally:
            os.close(parent)
        if made:
            try:
                os.fchmod(fd, GUARDED_RUN_DIR_MODE)
            except BaseException:
                os.close(fd)
                raise
        parent = fd
    return parent


def _open_run_dir(base: _Base, target: str, *, create: bool = True) -> int:
    """Open *target*'s guarded-run directory under *base*.

    Only system calls run here, so a caller may hold :data:`_LOCK`.

    Returns:
        The directory's open descriptor, which the caller closes.

    Raises:
        GuardedRunDirError: A level is a link, or the directory cannot be
            created or is not writable.
        FileNotFoundError: A level is missing and *create* is not set.
    """
    directory = _target_dir(base, target)
    try:
        fd = _open_levels(base.path, (*base.levels, target), create=create)
    except OSError as exc:
        if not create:
            raise
        raise GuardedRunDirError(
            f"guarded runs need {base.label}: cannot create {directory}: {exc}"
        ) from exc
    try:
        writable = os.access(".", os.W_OK | os.X_OK, dir_fd=fd)
    except BaseException:
        os.close(fd)
        raise
    if not writable:
        os.close(fd)
        raise GuardedRunDirError(f"guarded runs need {base.label}: {directory} is not writable.")
    return fd


def _target_dir(base: _Base, target: str) -> Path:
    """*target*'s guarded-run directory under *base*, not opened."""
    return base.path.joinpath(*base.levels, target)


def guarded_run_dir(target: str | None, *, root: Path | str | None = None) -> Path:
    """The directory holding the run lock of *target*, existing and writable.

    ``<lock directory>/<target name>/``, the lock directory resolved as the
    module doc states. Inside a container the deploy has provisioned and
    mounted it; anywhere else it is created when missing.

    Args:
        target: The target the run is for, or ``None`` for the process's own
            stamp (see :func:`guarded_run_target`).
        root: The lock directory, holding one subdirectory per target; ``None``
            reads :data:`LOCK_DIR_ENV_VAR`, then the deployment repo root.

    Returns:
        The absolute directory.

    Raises:
        GuardedRunDirError: No lock directory resolves, or the directory cannot
            be created or is not writable, or a guarded-run level is a link.
    """
    base = _lock_base(root)
    name = guarded_run_target(target)
    os.close(_open_run_dir(base, name))
    return _target_dir(base, name)


def target_limits_off(target: str) -> bool:
    """Whether limits checking is explicitly off for the control target *target*.

    The target's limits posture
    (:func:`osprey_connectors.types.target_limits_posture`) over the resolved
    config's ``control_system`` section: off only when the posture is complete
    and states ``enabled: false``. Silence and an unreadable block are not off.

    Args:
        target: A control-target name, as :func:`guarded_run_target` resolves it.

    Returns:
        ``True`` only for a complete posture with ``enabled`` ``False``.
    """
    from osprey_connectors.types import target_limits_posture
    from osprey_connectors.workspace import load_osprey_config

    section = load_osprey_config().get("control_system")
    posture = target_limits_posture(section if isinstance(section, dict) else {}, target)
    return not posture.incomplete and posture.enabled is False


# -- the holder record ---------------------------------------------------------------


def _utc_now() -> str:
    """The current UTC time as ISO-8601 to the second."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_holder(
    fd: int, owner: str | None, target: str, identity: str | None, tool: str | None
) -> str:
    """Record this process as the holder in the lock file ``fd`` it has locked.

    Returns:
        The ``started`` time the record holds.
    """
    started = _utc_now()
    record = {
        "pid": os.getpid(),
        "started": started,
        "owner": owner,
        "target": target,
        "identity": identity,
        "tool": tool,
    }
    holder = json.dumps(record).encode("utf-8")
    os.ftruncate(fd, 0)
    os.pwrite(fd, holder, 0)
    return started


#: What :func:`_read_holder` answers when the record cannot be read.
_UNKNOWN_HOLDER: Final[tuple[None, None, None, None, None, None]] = (
    None,
    None,
    None,
    None,
    None,
    None,
)


def _read_holder(
    fd: int,
) -> tuple[int | None, str | None, str | None, str | None, str | None, str | None]:
    """The ``(pid, started, owner, target, identity, tool)`` the lock file ``fd`` records.

    A key the record does not hold, or holds with the wrong type, is ``None``;
    a key it holds beyond these is ignored.
    """
    try:
        holder = json.loads(os.pread(fd, _RECORD_READ_LIMIT, 0) or b"null")
    except (OSError, ValueError):
        return _UNKNOWN_HOLDER
    if not isinstance(holder, dict):
        return _UNKNOWN_HOLDER
    pid = holder.get("pid")
    texts = [holder.get(key) for key in ("started", "owner", "target", "identity", "tool")]
    started, owner, target, identity, tool = [v if isinstance(v, str) else None for v in texts]
    return (
        pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
        started,
        owner,
        target,
        identity,
        tool,
    )


# -- the lock ------------------------------------------------------------------------


def _release(hold: _Hold) -> None:
    """Release *hold*.

    Does nothing when *hold* is not the one this process holds: a forked child
    closed its copy at the fork.
    """
    with _LOCK:
        state = _STATE
        if state.hold is not hold:
            return
        # The shared description is unlocked while the run state still names
        # its descriptor, and forgotten only after: a child forked before the
        # unlock closes its copy, and one forked after holds a copy that locks
        # nothing.
        try:
            with contextlib.suppress(OSError):
                os.ftruncate(hold.fd, 0)
            fcntl.flock(hold.fd, fcntl.LOCK_UN)
        finally:
            state.hold = None
            try:
                os.close(hold.fd)
            finally:
                os.close(hold.dir_fd)


@contextlib.contextmanager
def lock(
    target: str | None,
    *,
    join: bool = False,
    context: ActionContext | None = None,
    root: Path | str | None = None,
) -> Iterator[Path]:
    """Hold *target*'s run lock for the body.

    The lock is taken without blocking. Its holder record (pid, started, the
    context's owner, the target, the process's control identity from
    :data:`ENV_CONTROL_IDENTITY` and the context's tool) is written into the
    lock file and emptied on release. The hold keeps *context*; a context whose
    ``target`` or ``approved_target`` is not the resolved target, or whose
    ``limits_off`` is not :func:`target_limits_off` of it, is refused before
    anything is opened. The lock is held by this process, not by the thread
    that took it: a thread or task the body starts runs under it. A process
    holds one run lock at a time; asking again, from any thread, is busy like
    any second run, and asking for another target is refused. With *join* a
    caller runs under the hold this process already has on *target*, taking
    and releasing nothing, and takes the lock as without it when the process
    holds none. A join without a context runs under the held context
    unchanged; a join with a context other than the held one is refused. A
    forked child holds nothing; a child started with ``subprocess`` or
    ``exec`` never inherits the lock, because the lock's descriptor is not
    inheritable (PEP 446).

    Args:
        target: The target the run is for, or ``None`` for the process's own
            stamp (see :func:`guarded_run_target`).
        join: Run under this process's hold on *target* when it has one.
        context: Whose run this is and on what target it was admitted.
        root: The lock directory, holding one subdirectory per target; ``None``
            reads :data:`LOCK_DIR_ENV_VAR`, then the deployment repo root.

    Yields:
        The target's guarded-run directory.

    Raises:
        OspreyWriteRefused: This is a readonly run; no lock was taken.
        RuntimeError: This process holds the run lock on another target;
            *context* names another target than the resolved one, or says
            limits checking is off when the target's posture does not (or the
            reverse); or a join names a context other than the held one.
        GuardedRunDirError: No lock directory resolves, a directory on the way
            is a link, or the lock is a link, has more than one hard link or is
            not a regular file.
        OspreyRunBusy: Another run holds the target's lock.
        OSError: The lock could not be opened.
    """
    from osprey_connectors.posture_env import is_readonly_run

    if is_readonly_run():
        raise OspreyWriteRefused(_READONLY_REASON)
    name = guarded_run_target(target)
    if context is not None and (context.target != name or context.approved_target != name):
        raise RuntimeError(
            f"a run on {name} cannot hold a context for target {context.target} "
            f"admitted on {context.approved_target}"
        )
    if context is not None and context.limits_off != target_limits_off(name):
        said = "off" if context.limits_off else "on"
        raise RuntimeError(
            f"a run on {name} cannot hold a context that says limits checking is {said}: "
            f"the target's limits posture says otherwise"
        )
    identity = os.environ.get(ENV_CONTROL_IDENTITY) or None
    owner = None if context is None else context.owner
    tool = None if context is None else context.tool
    base = _lock_base(root)
    directory = _target_dir(base, name)
    where = directory / LOCK_FILE_NAME
    _register_fork_hook()
    hold: _Hold | None = None
    with _LOCK:
        held = _STATE.hold
        if held is not None and held.target != name:
            raise RuntimeError(
                f"this process holds the run lock on {held.target}; it cannot take one on {name}"
            )
        joined = join and held is not None
        if held is not None and joined and context is not None and context != held.context:
            raise RuntimeError(
                f"this process holds the run lock on {name} under another context; "
                "a join runs under the held one"
            )
        if not joined:
            dir_fd = _open_run_dir(base, name)
            try:
                fd, _created = _open_regular(
                    LOCK_FILE_NAME, os.O_RDWR, dir_fd=dir_fd, where=where, create=True
                )
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise OspreyRunBusy(str(directory), *_read_holder(fd)) from None
                    try:
                        started = _write_holder(fd, owner, name, identity, tool)
                    except BaseException:
                        with contextlib.suppress(OSError):
                            os.ftruncate(fd, 0)
                        raise
                except BaseException:
                    os.close(fd)
                    raise
            except BaseException:
                os.close(dir_fd)
                raise
            hold = _Hold(
                target=name,
                directory=directory,
                fd=fd,
                started=started,
                dir_fd=dir_fd,
                context=context,
            )
            _STATE.hold = hold
    if hold is None:
        # Joined: the hold is the process's, released by whoever took it.
        yield directory
        return
    try:
        yield directory
    finally:
        _release(hold)


def held_context() -> ActionContext | None:
    """The :class:`ActionContext` of the run lock this process holds.

    ``None`` when the process holds no run lock, or holds one taken without a
    context.
    """
    with _LOCK:
        hold = _STATE.hold
    return None if hold is None else hold.context
