"""Saved value sets: what a screen's save press keeps and its restore press reads back.

A CANOPY screen can save the present values of a set of channels under a name
and write them back later. The viewer keeps such a set with its host, and the
host is the web terminal: it answers the viewer's value-set route from this
store.

A set is one file, ``<repo root>/var/canopy_value_sets/<target>/<id>.json``,
holding ``{id, name, values, updated}``. The directory is keyed by the control
target's NAME, so a set saved against one target is never read for another,
and a set outlives every switch away from its target and back. It is
deployment-wide: the deploy provisions it and binds it into every web
terminal, so a set saved on one console is the set a restore on another
reads. A process run on the host itself has no mount to rely on, and the
directory is created here when it is missing.

The store holds values and nothing else. It writes nothing to a control
system: a restore is the viewer's own run of writes, each judged where every
write of a screen is judged. A save replaces the whole set, through a
temporary file renamed into place, so a reader sees the old set or the new
one and never a part of either.

This module is stdlib-only at import time.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import secrets
import stat
import time
from pathlib import Path
from typing import Any

__all__ = [
    "MAX_CHANNELS",
    "VALUE_SETS_DIR",
    "ValueSetRefused",
    "ValueSetStoreError",
    "read_set",
    "value_sets_dir",
    "write_set",
]

#: The directory under the repo's state zone (``var/``) holding one
#: subdirectory per control target.
VALUE_SETS_DIR = "canopy_value_sets"

#: What a set's id matches. The viewer derives the id from the set's name.
_SET_ID = re.compile(r"[a-z0-9-]{1,64}")

#: The most channels one set names.
MAX_CHANNELS = 2000

#: The longest set name, channel name and saved string, in characters.
_MAX_NAME_CHARS = 256
_MAX_TEXT_CHARS = 4096

#: The largest set file read back, in bytes.
_MAX_FILE_BYTES = 4 * 1024 * 1024

#: The mode a directory created here gets: setgid and group-writable, so every
#: web terminal of the deployment, each under its own uid, reads and replaces
#: the same sets.
_DIR_MODE = 0o2775

#: The mode a set file gets, whatever the umask.
_FILE_MODE = 0o664


class ValueSetRefused(ValueError):
    """A request names no usable set; nothing was read or stored.

    Attributes:
        detail: One sentence saying why, for the person at the screen.
    """

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class ValueSetStoreError(RuntimeError):
    """The store cannot be used, or a file in it holds no set.

    Attributes:
        detail: One sentence saying why, for the person at the screen.
    """

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def _repo_root() -> Path:
    """The deployment repo root this process belongs to.

    Raises:
        ValueSetStoreError: No deployment repo root is found.
    """
    from osprey.runtime.guarded_run import GuardedRunDirError
    from osprey.runtime.guarded_run import _repo_root as deployment_root

    try:
        return deployment_root()
    except GuardedRunDirError:
        raise ValueSetStoreError(
            "Saved values need the deployment's state directory, and no deployment was found."
        ) from None


def _open_target_dir(directory: Path) -> int:
    """Open *directory*, a target's store, creating its levels when they are missing.

    The store's root and the target's directory are shared by every identity
    of the deployment, so each is opened relative to its parent's descriptor
    and never through a link. A directory created here gets :data:`_DIR_MODE`;
    one that exists keeps the mode the deploy gave it.

    Returns:
        The directory's open descriptor, which the caller closes.

    Raises:
        ValueSetStoreError: A level is a link, is not a directory, or cannot
            be created or written.
    """
    unusable = ValueSetStoreError(f"The saved-values store at {directory} cannot be used.")
    state = directory.parent.parent
    try:
        state.mkdir(parents=True, exist_ok=True)
        parent = os.open(state, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        raise unusable from None
    for level in (directory.parent, directory):
        try:
            made = False
            try:
                os.mkdir(level.name, dir_fd=parent)
                made = True
            except FileExistsError:
                pass
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(level.name, flags, dir_fd=parent)
        except OSError:
            raise unusable from None
        finally:
            os.close(parent)
        if made:
            try:
                os.fchmod(fd, _DIR_MODE)
            except OSError:
                os.close(fd)
                raise unusable from None
        parent = fd
    if not os.access(".", os.W_OK | os.X_OK, dir_fd=parent):
        os.close(parent)
        raise unusable
    return parent


def _target_dir(target: str) -> Path:
    """Where the sets of the control target named *target* live, not opened.

    Raises:
        ValueSetStoreError: *target* is not a control target, or no deployment
            repo root is found.
    """
    from osprey.utils.workspace import STATE_DIR_NAME
    from osprey_connectors.types import CONTROL_TARGETS

    if target not in CONTROL_TARGETS:
        raise ValueSetStoreError(
            f"Saved values are kept per control target, and {target!r} is none."
        )
    return _repo_root() / STATE_DIR_NAME / VALUE_SETS_DIR / target


def value_sets_dir(target: str) -> Path:
    """The directory holding the saved sets of *target*, existing and writable.

    Args:
        target: The control target's name.

    Raises:
        ValueSetStoreError: *target* is not a control target, the repo root
            cannot be resolved, or the directory cannot be created or written.
    """
    directory = _target_dir(target)
    os.close(_open_target_dir(directory))
    return directory


def _checked_id(set_id: str) -> str:
    if not isinstance(set_id, str) or _SET_ID.fullmatch(set_id) is None:
        raise ValueSetRefused(
            "A saved set's id is 1 to 64 characters of lowercase letters, digits and hyphens."
        )
    return set_id


def _checked_values(values: object) -> dict[str, int | float | str]:
    """*values* as a map of channel name to the number or string saved for it."""
    if not isinstance(values, dict):
        raise ValueSetRefused("A saved set's values are a map of channel name to value.")
    if len(values) > MAX_CHANNELS:
        raise ValueSetRefused(f"A saved set names at most {MAX_CHANNELS} channels.")
    for channel, value in values.items():
        if not isinstance(channel, str) or not 0 < len(channel) <= _MAX_NAME_CHARS:
            raise ValueSetRefused(
                "A saved set names each channel by a name of 1 to 256 characters."
            )
        if isinstance(value, str):
            if len(value) > _MAX_TEXT_CHARS:
                raise ValueSetRefused(f"The value saved for {channel} is too long.")
        elif (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueSetRefused(f"The value saved for {channel} is not a number or a string.")
    return values


def _checked_body(body: object) -> tuple[str, dict[str, int | float | str]]:
    """The ``(name, values)`` of a save request's *body*."""
    if not isinstance(body, dict) or set(body) != {"name", "values"}:
        raise ValueSetRefused("A saved set is sent as its name and its values, and nothing else.")
    name = body["name"]
    if not isinstance(name, str) or not 0 < len(name) <= _MAX_NAME_CHARS:
        raise ValueSetRefused("A saved set's name is 1 to 256 characters.")
    return name, _checked_values(body["values"])


def _read(dir_fd: int, set_id: str) -> dict[str, Any] | None:
    """The set the open directory *dir_fd* holds under *set_id*, or ``None``.

    Raises:
        ValueSetStoreError: The name is a link or no regular file, or the file
            holds no set of this id.
    """
    unreadable = ValueSetStoreError(f"The saved set {set_id} cannot be read.")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(f"{set_id}.json", flags, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError:
        raise unreadable from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise unreadable
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(_MAX_FILE_BYTES + 1)
    except OSError:
        raise unreadable from None
    finally:
        os.close(fd)
    try:
        if len(raw) > _MAX_FILE_BYTES:
            raise ValueError("oversized")
        stored = json.loads(raw)
        if not isinstance(stored, dict) or stored.get("id") != set_id:
            raise ValueError("not this set")
        name, values = _checked_body({"name": stored.get("name"), "values": stored.get("values")})
    except (ValueError, RecursionError):
        raise unreadable from None
    answer: dict[str, Any] = {"id": set_id, "name": name, "values": values}
    if isinstance(stored.get("updated"), str):
        answer["updated"] = stored["updated"]
    return answer


def read_set(target: str, set_id: str) -> dict[str, Any] | None:
    """The set saved under *set_id* for *target*, or ``None`` when there is none.

    Args:
        target: The control target's name.
        set_id: The set's id.

    Returns:
        ``{id, name, values, updated}`` as it was stored.

    Raises:
        ValueSetRefused: *set_id* is no set id.
        ValueSetStoreError: The store cannot be used, or the file holds no set.
    """
    _checked_id(set_id)
    dir_fd = _open_target_dir(_target_dir(target))
    try:
        return _read(dir_fd, set_id)
    finally:
        os.close(dir_fd)


def write_set(target: str, set_id: str, body: object) -> tuple[dict[str, Any], bool]:
    """Store *body* as the whole set *set_id* of *target*, replacing what it held.

    Args:
        target: The control target's name.
        set_id: The set's id.
        body: The request's ``{name, values}``.

    Returns:
        ``(stored, created)``: the set as stored, and whether the id held
        none before.

    Raises:
        ValueSetRefused: *set_id* is no set id, or *body* is not a set;
            nothing was stored.
        ValueSetStoreError: The store cannot be used; nothing was stored.
    """
    _checked_id(set_id)
    name, values = _checked_body(body)
    stored = {
        "id": set_id,
        "name": name,
        "values": values,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = json.dumps(stored, allow_nan=False).encode("utf-8")
    final = f"{set_id}.json"
    temporary = f".{set_id}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    unwritable = ValueSetStoreError(f"The saved set {set_id} could not be stored.")
    dir_fd = _open_target_dir(_target_dir(target))
    try:
        try:
            os.stat(final, dir_fd=dir_fd, follow_symlinks=False)
            created = False
        except FileNotFoundError:
            created = True
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(temporary, flags, _FILE_MODE, dir_fd=dir_fd)
            try:
                os.fchmod(fd, _FILE_MODE)
                with os.fdopen(fd, "wb", closefd=False) as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(fd)
            finally:
                os.close(fd)
            os.rename(temporary, final, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except OSError:
            with contextlib.suppress(OSError):
                os.unlink(temporary, dir_fd=dir_fd)
            raise unwritable from None
    finally:
        os.close(dir_fd)
    return stored, created
