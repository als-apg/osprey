"""The environments made in the panel: files the service itself writes.

They live in ``environments/`` under ``$OSPREY_STATE_DIR``, one YAML file each,
in the format of :mod:`osprey_optimizer.environments.spec`. The file's name is
the environment's id, given at creation and kept when the environment is
renamed. Other files in the directory are not environments; a file in it that
no longer loads is read as unusable, never left out.

Beside them, :data:`RECORD_NAME` holds one JSON line per creation, change and
deletion: who, when, which environment, and the content as written (or, for a
deletion, as it was). The line is written first and taken back when the change
itself fails, so no change is without one.

Reading takes no lock: a file is replaced whole, so a reader sees the old
content or the new.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import yaml

from osprey_connectors.safety_file import (
    SHARED_FILE_MODE,
    SHARED_LOCK_MODE,
    atomic_replace,
    ensure_shared_dir,
)
from osprey_optimizer.environments.spec import (
    EnvironmentFile,
    EnvironmentOnDisk,
    content_revision,
    parse_environment,
    read_environment_file,
    reason_of,
)
from osprey_optimizer.models.config import Preset
from osprey_optimizer.models.protocols import (
    CompositeObservable,
    EnvironmentProtocol,
    ObservableMetadata,
    PVObservable,
)

if TYPE_CHECKING:
    from osprey_optimizer.models.api import EnvironmentInfo
    from osprey_optimizer.services.plugin_registry import EnvironmentRegistry

logger = logging.getLogger(__name__)

STATE_DIR_ENV = "OSPREY_STATE_DIR"
"""Names the service's own state directory; absolute, bound in every deployment."""

STORE_DIR_NAME = "environments"
RECORD_NAME = "record.jsonl"
_LOCK_NAME = ".lock"
_LOCK_TIMEOUT_S = 5.0
_LOCK_POLL_S = 0.02

_ID = re.compile(r"[0-9a-f]{32}")

STORED: Literal["stored"] = "stored"
"""The ``source`` of a stored environment in the list."""


class StoreUnavailableError(Exception):
    """Environments cannot be stored now; the message says what is missing."""


class EnvironmentChangedError(Exception):
    """The stored environment is no longer the one the caller saw."""


class EnvironmentCopy(NamedTuple):
    """A new stored environment, and what of its source it does not have."""

    environment: EnvironmentInfo
    left_out: list[str]


def _state_dir() -> Path | None:
    """The directory ``$OSPREY_STATE_DIR`` names; ``None`` when unset, blank or relative.

    A relative path would resolve inside the container, where nothing outlives it.
    """
    configured = os.environ.get(STATE_DIR_ENV, "").strip()
    return Path(configured) if configured and Path(configured).is_absolute() else None


def stored_environments() -> dict[str, EnvironmentOnDisk]:
    """Every stored environment by id, read from disk now, unusable ones included."""
    state = _state_dir()
    if state is None:
        return {}
    try:
        paths = sorted((state / STORE_DIR_NAME).iterdir())
    except FileNotFoundError:
        return {}
    except OSError as e:
        logger.error("The stored environments cannot be read: %s", e)
        return {}
    stored: dict[str, EnvironmentOnDisk] = {}
    for path in paths:
        if path.suffix != ".yml" or not _ID.fullmatch(path.stem):
            continue
        read = read_environment_file(path)
        if read.revision is None and not path.exists():
            continue  # deleted since the directory was read
        stored[path.stem] = read
    return stored


class EnvironmentStore:
    """Creates, changes, copies and deletes stored environments, one change at a time.

    ``registry`` lists every environment: a stored one never takes a name
    another environment has. Channel limits are not looked at here.

    Every method that changes something takes the ``login`` it is recorded for,
    and raises :class:`StoreUnavailableError` when nothing can be written.
    """

    def __init__(self, registry: EnvironmentRegistry) -> None:
        self._registry = registry

    def read(self, environment_id: str) -> EnvironmentOnDisk:
        """The stored environment ``environment_id`` as it is on disk, also an unusable one.

        Raises:
            KeyError: there is no such stored environment.
        """
        stored = stored_environments()
        if environment_id not in stored:
            raise KeyError(f"No stored environment has the id {environment_id!r}")
        return stored[environment_id]

    def create(self, content: EnvironmentFile, *, login: str) -> EnvironmentInfo:
        """Store ``content`` as a new environment.

        Raises:
            ValueError: ``login`` is blank, the content breaks a rule or its name is in use.
        """
        data = _serialize(content)
        with _locked() as directory:
            self._require_free(content.name)
            environment_id = uuid.uuid4().hex
            path = _file(directory, environment_id)
            _record_and_apply(
                directory, login, "create", environment_id, data, lambda: _replace(path, data)
            )
            return self._info(environment_id)

    def change(
        self, environment_id: str, content: EnvironmentFile, *, revision: str | None, login: str
    ) -> EnvironmentInfo:
        """Replace the content of a stored environment, its name included.

        Args:
            environment_id: the id it was created with, which it keeps.
            content: the whole new content.
            revision: the revision ``content`` was made from.
            login: who changes it.

        Raises:
            KeyError: there is no such stored environment.
            EnvironmentChangedError: its revision is no longer ``revision``.
            ValueError: ``login`` is blank, the content breaks a rule or its name is in use.
        """
        data = _serialize(content)
        with _locked() as directory:
            self._require_revision(environment_id, revision)
            self._require_free(content.name, besides=environment_id)
            path = _file(directory, environment_id)
            _record_and_apply(
                directory, login, "change", environment_id, data, lambda: _replace(path, data)
            )
            return self._info(environment_id)

    def delete(self, environment_id: str, *, revision: str | None, login: str) -> None:
        """Delete a stored environment, usable or not. Runs made with it keep their results.

        Raises:
            KeyError: there is no such stored environment.
            EnvironmentChangedError: its revision is no longer ``revision``.
            ValueError: ``login`` is blank.
        """
        with _locked() as directory:
            self._require_revision(environment_id, revision)
            path = _file(directory, environment_id)
            try:
                content = path.read_bytes()
            except OSError:
                content = None  # unreadable: the listed revision is None as well
            _record_and_apply(directory, login, "delete", environment_id, content, path.unlink)

    def copy(self, name: str, new_name: str, *, login: str) -> EnvironmentCopy:
        """Store a copy of environment ``name``, of any origin, as ``new_name``.

        A file or a stored environment is copied whole. A plugin is code, so its
        copy has the channels and ranges of its knobs, its measurements and its
        presets; ``left_out`` names what it does not have.

        Raises:
            KeyError: ``name`` is not an environment.
            ValueError: ``name`` is unusable, or a measurement of a plugin is
                not a channel or a reduction over channels; or as :meth:`create`.
        """
        spec = self._registry.get_spec(name)
        left_out: list[str] = []
        if spec is None:
            try:
                env = self._registry.load_environment(name, {})
                presets = self._registry.get_presets(name)
            except Exception as e:  # plugin code may raise anything
                raise ValueError(
                    f"Environment {name!r} cannot be copied, it does not load: {reason_of(e)}"
                ) from e
            spec, left_out = _spec_of_plugin(name, new_name, env, presets)
        created = self.create(spec.model_copy(update={"name": new_name}), login=login)
        return EnvironmentCopy(created, left_out)

    def _require_revision(self, environment_id: str, revision: str | None) -> None:
        if self.read(environment_id).revision != revision:
            raise EnvironmentChangedError(
                "The environment was changed since it was opened; load it again"
            )

    def _require_free(self, name: str, *, besides: str | None = None) -> None:
        """Refuse a name any other environment has, an unusable one included."""
        for info in self._registry.list_environments():
            if info.name == name and not (info.source == STORED and info.id == besides):
                raise ValueError(
                    f"The name {name!r} is already used by a {info.source} environment"
                )

    def _info(self, environment_id: str) -> EnvironmentInfo:
        return next(
            info
            for info in self._registry.list_environments()
            if info.source == STORED and info.id == environment_id
        )


def _file(directory: Path, environment_id: str) -> Path:
    return directory / f"{environment_id}.yml"


def _replace(path: Path, data: bytes) -> None:
    atomic_replace(path, data, mode=SHARED_FILE_MODE)


def _serialize(content: EnvironmentFile) -> bytes:
    """``content`` as the bytes of an environment file, which are sure to load again.

    Raises:
        ValueError: the content breaks a rule or is too large.
    """
    try:
        data = yaml.safe_dump(
            content.model_dump(mode="json", exclude_unset=True),
            sort_keys=False,
            allow_unicode=True,
        ).encode()
        parse_environment(data)
    except ValueError as e:
        raise ValueError(reason_of(e)) from e
    return data


@contextlib.contextmanager
def _locked() -> Iterator[Path]:
    """The store's directory, made if need be, held against every other writer.

    The lock is on an open file, so it holds between threads as between processes.
    """
    state = _state_dir()
    if state is None:
        raise StoreUnavailableError(
            f"No environment can be stored: {STATE_DIR_ENV} does not name an absolute directory"
        )
    if not state.is_dir():
        raise StoreUnavailableError(
            f"No environment can be stored: the state directory {state} does not exist"
        )
    directory = state / STORE_DIR_NAME
    try:
        ensure_shared_dir(directory)
        lock = os.open(
            directory / _LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, SHARED_LOCK_MODE
        )
    except OSError as e:
        raise _unavailable(directory, e) from e
    try:
        deadline = time.monotonic() + _LOCK_TIMEOUT_S
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise StoreUnavailableError(
                        "Another change to the stored environments does not finish; "
                        "nothing was written"
                    ) from None
                time.sleep(_LOCK_POLL_S)
            except OSError as e:
                raise _unavailable(directory, e) from e
        yield directory
    finally:
        os.close(lock)


def _unavailable(directory: Path, error: OSError) -> StoreUnavailableError:
    logger.warning("The environment store %s cannot be written: %s", directory, error)
    return StoreUnavailableError(
        f"Environments cannot be written in {directory}: {reason_of(error)}"
    )


def _record_and_apply(
    directory: Path,
    login: str,
    action: Literal["create", "change", "delete"],
    environment_id: str,
    content: bytes | None,
    apply: Callable[[], None],
) -> None:
    """Write the record's line, then make the change; take the line back when that fails."""
    if not login.strip():
        raise ValueError("An environment is changed by a login, and none is named")
    line = json.dumps(
        {
            "time": datetime.now(UTC).isoformat(),
            "login": login,
            "action": action,
            "id": environment_id,
            "revision": None if content is None else content_revision(content),
            "content": None if content is None else content.decode(errors="backslashreplace"),
        }
    ).encode()
    try:
        with open(directory / RECORD_NAME, "a+b", buffering=0, opener=_open_record) as record:
            size = record.seek(0, os.SEEK_END)
            if size:
                record.seek(size - 1)
                if record.read(1) != b"\n":  # a line cut short by a crash
                    line = b"\n" + line
            try:
                rest = memoryview(line + b"\n")
                while rest:
                    rest = rest[record.write(rest) :]
                os.fsync(record.fileno())
                apply()
            except OSError:
                record.truncate(size)
                raise
    except OSError as e:
        raise _unavailable(directory, e) from e


def _open_record(path: str, flags: int) -> int:
    return os.open(path, flags | os.O_NOFOLLOW, SHARED_FILE_MODE)


def _spec_of_plugin(
    name: str, new_name: str, env: EnvironmentProtocol, presets: Mapping[str, Preset]
) -> tuple[EnvironmentFile, list[str]]:
    """Plugin ``env`` as an environment file named ``new_name``, and what that leaves out.

    Raises:
        ValueError: a measurement is computed by the plugin, or the content breaks a rule.
    """
    left_out = [
        "the plugin's machine checks before a run",
        "the plugin's own way to write knobs and read measurements; "
        "the copy writes and reads the channels directly",
    ]
    variables: dict[str, Any] = {}
    for key, v in env.variables.items():
        variables[key] = {
            "setpoint": v.setpoint_pv,
            "readback": v.readback_pv,
            "min": v.min_value,
            "max": v.max_value,
            "step_size": v.step_size,
            "units": v.units,
            "description": v.description,
        }
        if v.max_step is not None:
            left_out.append(f"the largest step of knob {key!r} ({v.max_step})")
    observables: dict[str, Any] = {}
    for key, o in env.observables.items():
        observables[key] = _measurement(name, key, o)
        if o.min_value is not None or o.max_value is not None:
            left_out.append(f"the expected range of measurement {key!r}")
    content: dict[str, Any] = {
        "name": new_name,
        "variables": variables,
        "observables": observables,
        "default_objective": env.default_objective or None,
        "presets": {},
    }
    try:
        spec = EnvironmentFile.model_validate(content)
    except ValueError as e:
        raise ValueError(f"Environment {name!r} cannot be copied: {reason_of(e)}") from e
    for key, preset in presets.items():
        # A plugin's presets meet no rule before, so one that cannot come along is named.
        carried = {**content["presets"], key: preset.model_dump(exclude_unset=True)}
        try:
            spec = EnvironmentFile.model_validate({**content, "presets": carried})
        except ValueError as e:
            left_out.append(f"the preset {key!r}: {reason_of(e)}")
        else:
            content["presets"] = carried
    return spec, left_out


def _measurement(name: str, key: str, o: ObservableMetadata) -> dict[str, Any]:
    if isinstance(o, CompositeObservable):
        raise ValueError(
            f"Environment {name!r} cannot be copied: the plugin computes its measurement "
            f"{key!r}, which no channel holds"
        )
    if isinstance(o, PVObservable):
        source: dict[str, Any] = {"channel": o.readback_pv}
    else:
        source = {"reduce": o.reduce, "channels": o.channels}
    return {
        **source,
        "direction": o.direction,
        "units": o.units,
        "display_name": o.display_name,
        "description": o.description,
        "selectable_as_objective": o.selectable_as_objective,
        "target_value": o.target_value,
    }
