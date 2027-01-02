"""Service for managing environments.

Environments come from three places:

- environment files (YAML) in the environments directory, each served by the
  core ``ConnectorEnvironment``;
- Python plugins registered under the ``osprey.optimizer.environments`` entry
  point group, for facilities that need more than channels (shot gating,
  composite objectives, machine checks);
- the environments made in the panel
  (:mod:`~osprey_optimizer.services.environment_store`), in the format of the
  files and served the same way.

Files and plugins are found once per process, stored environments on every call.

Plugins are opt-in: only the entry points named in ``$OPTIMIZER_PLUGINS``
(comma-separated) are loaded, and with it unset the service serves no plugin. A
plugin implements ``set_variables`` itself, so it must reach the machine through
:class:`~osprey_optimizer.environments.interface.ConnectorInterface`, whose
every write is checked. Nothing yet enforces that for plugin code: enabling a
plugin trusts it.

An environment that cannot be served is listed as unusable with its reason and
hides no other. A name used by two files, or by a file and a plugin, makes all
of them unusable; a stored environment under such a name is the unusable one,
and the file or plugin is served.

Any of them may offer presets, named run setups a draft starts from: a file or a
stored environment under ``presets:``, a plugin class as ``PRESETS``, a mapping of
preset name to :class:`~osprey_optimizer.models.config.Preset` (or its
dict form).

Every environment has a revision, which changes when its content does
(:meth:`EnvironmentRegistry.get_revision`).
"""

import functools
import hashlib
import json
import logging
import os
from collections.abc import Mapping
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict

from osprey_optimizer.environments.connector_env import ConnectorEnvironment
from osprey_optimizer.environments.spec import (
    EnvironmentFile,
    EnvironmentOnDisk,
    check_content,
    read_environment_file,
    reason_of,
)
from osprey_optimizer.models.api import EnvironmentInfo
from osprey_optimizer.models.config import Preset
from osprey_optimizer.models.protocols import EnvironmentProtocol
from osprey_optimizer.services.environment_store import STORED, stored_environments

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "osprey.optimizer.environments"

# EnvironmentProtocol members a plugin class must expose. issubclass() cannot
# check a Protocol with properties, so get_environment_class verifies these
# attributes by hand.
_REQUIRED_PROTOCOL_MEMBERS = (
    "environment_type",
    "variables",
    "observables",
    "get_variables",
    "get_setpoints",
    "set_variables",
)


class UnusableEnvironmentError(ValueError):
    """The environment exists but cannot be served; the message says why."""


def enabled_plugins() -> set[str]:
    """The plugin names ``$OPTIMIZER_PLUGINS`` enables (comma-separated); none when unset."""
    configured = os.environ.get("OPTIMIZER_PLUGINS", "")
    return {name.strip() for name in configured.split(",") if name.strip()}


@functools.cache
def _discovered_environments() -> dict[str, EntryPoint]:
    """Scan the entry-point group for enabled plugins (cached: scanned once per process).

    An enabled name with no installed entry point is not among them; the
    registry lists it as unusable.
    """
    logger.info("Discovering environment plugins...")
    enabled = enabled_plugins()
    environments: dict[str, EntryPoint] = {}
    skipped: list[str] = []

    eps = entry_points(group=ENTRY_POINT_GROUP)
    for ep in eps:
        if ep.name not in enabled:
            skipped.append(ep.name)
            continue
        environments[ep.name] = ep
        logger.info("Discovered environment: %s", ep.name)

    if skipped:
        logger.info("Skipped plugin(s) not named in OPTIMIZER_PLUGINS: %s", sorted(skipped))
    return environments


def environments_dir() -> Path:
    """Where environment files live: ``$OPTIMIZER_ENVIRONMENTS_DIR``, else
    ``/app/environments`` (the service image), else ``./environments``."""
    configured = os.environ.get("OPTIMIZER_ENVIRONMENTS_DIR")
    if configured:
        return Path(configured)
    docker_path = Path("/app/environments")
    return docker_path if docker_path.exists() else Path("environments").resolve()


@functools.cache
def _environment_files() -> tuple[EnvironmentOnDisk, ...]:
    """Every environment file, unusable ones included (cached: read once per process)."""
    directory = environments_dir()
    if not directory.exists():
        logger.info("No environments directory at %s", directory)
        return ()
    return tuple(
        read_environment_file(path)
        for path in sorted([*directory.glob("*.yml"), *directory.glob("*.yaml")])
    )


class _Entry(NamedTuple):
    """One environment as listed, and what it is served from: ``spec``, or a plugin."""

    info: EnvironmentInfo
    spec: EnvironmentFile | None


def _entries() -> list[_Entry]:
    """Every environment of every origin, with the reason an unusable one has."""
    files = _environment_files()
    stored = stored_environments()
    plugins = _discovered_environments()
    missing = enabled_plugins() - set(plugins)

    # Who uses each name. A damaged file counts under the name it still
    # declares: mending it must not change what the name means.
    deployed: dict[str, list[str]] = {name: ["a plugin"] for name in {*plugins, *missing}}
    for file in files:
        if file.name is not None:
            deployed.setdefault(file.name, []).append(str(file.path))
    in_store: dict[str, list[str]] = {}
    for environment_id, file in stored.items():
        if file.name is not None:
            in_store.setdefault(file.name, []).append(f"the stored environment {environment_id}")

    entries: list[_Entry] = []
    for name in {*plugins, *missing}:
        problems = [
            "OPTIMIZER_PLUGINS names it and no installed package provides it"
            if name in missing
            else None,
            _shared_name(name, deployed[name]),
        ]
        info = EnvironmentInfo(
            id=name,
            name=name,
            display_name=_display_name(name),
            description="Standard registered environment plugin",
            source="plugin",
        )
        entries.append(_Entry(_judged(info, problems), None))
    for file in files:
        name = file.name or file.path.stem
        problems = [file.error, _shared_name(name, deployed[name] if file.name else [])]
        entries.append(_file_entry(file, name, name, "file", problems))
    for environment_id, file in stored.items():
        name = file.name or environment_id
        users = deployed.get(name, []) if file.name else []
        problems = [
            file.error,
            f"the name {name!r} is used by {' and '.join(users)}"
            if users
            else _shared_name(name, in_store[name] if file.name else []),
        ]
        entries.append(_file_entry(file, environment_id, name, STORED, problems))
    return entries


def _shared_name(name: str, users: list[str]) -> str | None:
    if len(users) < 2:
        return None
    return f"the name {name!r} is used by {' and '.join(users)}"


def _file_entry(
    file: EnvironmentOnDisk,
    environment_id: str,
    name: str,
    source: str,
    problems: list[str | None],
) -> _Entry:
    spec = file.spec
    info = EnvironmentInfo(
        id=environment_id,
        revision=file.revision,
        name=name,
        display_name=(spec.display_name if spec else "") or _display_name(name),
        description=(spec.description if spec else "") or None,
        source=source,
    )
    return _Entry(_judged(info, problems), spec)


def _judged(info: EnvironmentInfo, problems: list[str | None]) -> EnvironmentInfo:
    """``info``, unusable when there is a problem."""
    found = [p for p in problems if p is not None]
    return info.model_copy(update={"valid": False, "error": "; ".join(found)}) if found else info


def _display_name(name: str) -> str:
    return name.replace("_", " ").title()


@functools.cache
def _plugin_problem(name: str) -> str | None:
    """Why the class of installed plugin ``name`` does not load (cached: tried once per process)."""
    try:
        _load_plugin_class(name, _discovered_environments()[name])
    except Exception as e:  # plugin code may raise anything
        return f"the plugin does not load: {reason_of(e)}"
    return None


def _load_plugin_class(name: str, entry_point: EntryPoint) -> type[EnvironmentProtocol]:
    try:
        env_cls: type[EnvironmentProtocol] = entry_point.load()
        missing = [m for m in _REQUIRED_PROTOCOL_MEMBERS if not hasattr(env_cls, m)]
        if missing:
            raise TypeError(
                f"Environment class {env_cls!r} for '{name}' does not implement "
                f"EnvironmentProtocol: missing {missing}"
            )
        return env_cls
    except Exception:
        logger.exception("Failed to load environment '%s'", name)
        raise


class _FileEnvironment(ConnectorEnvironment):
    """An environment file as served, with the revision of the content it serves."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        revision: str | None,
        max_steps: Mapping[str, float | None] | None = None,
    ) -> None:
        super().__init__(config, max_steps=max_steps)
        self.content: EnvironmentFile = config["spec"]
        self.revision = revision


def _dump(models: Mapping[str, BaseModel]) -> dict[str, Any]:
    return {key: model.model_dump(mode="json") for key, model in models.items()}


def _plugin_presets(name: str, env_cls: type[EnvironmentProtocol]) -> dict[str, Preset]:
    declared = getattr(env_cls, "PRESETS", None) or {}
    try:
        return {key: Preset.model_validate(value) for key, value in declared.items()}
    except ValueError as e:
        raise ValueError(f"Environment {name!r} declares an invalid preset: {e}") from e


def _plugin_revision(name: str, env: EnvironmentProtocol, presets: Mapping[str, Preset]) -> str:
    dist = _discovered_environments()[name].dist
    content = {
        "variables": _dump(env.variables),
        "observables": _dump(env.observables),
        "presets": _dump(presets),
        "package_version": dist.version if dist is not None else None,
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _build_plugin(
    name: str, env_cls: type[EnvironmentProtocol], config: dict[str, Any]
) -> EnvironmentProtocol:
    env = env_cls(config)
    try:
        check_content(env.variables, env.observables)
    except ValueError as e:
        raise UnusableEnvironmentError(f"Environment {name!r} is unusable: {e}") from e
    return env


class EnvironmentSnapshot(BaseModel):
    """The environment a start checked: what its run works from and a restore of it writes to.

    Plain data, handed to the worker process and kept with the run's results. An
    environment is built from it without the registry, so neither follows an edit,
    a new name or a removal made since.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    revision: str
    channels: dict[str, str]
    """The setpoint channel of every knob."""
    content: EnvironmentFile | None
    """What the environment's file says; ``None`` for a plugin, which is code."""

    def build(
        self, config: dict[str, Any], *, max_steps: Mapping[str, float | None] | None = None
    ) -> EnvironmentProtocol:
        """The environment, built from ``config`` as :meth:`EnvironmentRegistry.load_environment` does.

        *max_steps* gives every knob its largest change per write; without it the
        environment takes them from its own values and the channel limits. A plugin
        states its own, so *max_steps* never reaches one.

        A plugin is built from the installed class, which may be another version
        by now: the caller compares what it relies on.

        Raises:
            UnusableEnvironmentError: the plugin is not enabled or not installed, or
                breaks a content rule.
        """
        if self.content is not None:
            return _FileEnvironment(
                {**config, "spec": self.content}, revision=self.revision, max_steps=max_steps
            )
        return _build_plugin(self.name, self._plugin_class(), config)

    def build_checked(
        self,
        name: str,
        config: dict[str, Any],
        *,
        max_steps: Mapping[str, float | None] | None = None,
    ) -> EnvironmentProtocol:
        """The run's environment, for the worker: an environment factory that knows one name.

        The worker binds *max_steps*, as :meth:`build` takes it, from the reviewed draft.

        A plugin is compared at every build, the one for the run's last write
        included. A plugin that takes its ranges or largest steps from the channel
        limits therefore has another revision once they change during a run: that
        run ends as an error and leaves the machine at the last point evaluated.

        Raises:
            ValueError: ``name`` is another environment's.
            UnusableEnvironmentError: as :meth:`build`, or the plugin's revision is
                not the one the start checked.
        """
        if name != self.name:
            raise ValueError(f"The run was checked on environment {self.name!r}, not {name!r}")
        env = self.build(config, max_steps=max_steps)
        if self.content is None:
            presets = _plugin_presets(name, self._plugin_class())
            if _plugin_revision(name, env, presets) != self.revision:
                raise UnusableEnvironmentError(
                    f"The plugin {name!r} is not the one the start checked; make a new draft "
                    "and review it"
                )
        return env

    def _plugin_class(self) -> type[EnvironmentProtocol]:
        entry_point = _discovered_environments().get(self.name)
        if entry_point is None:
            raise UnusableEnvironmentError(
                f"The plugin {self.name!r} is not enabled or not installed"
            )
        return _load_plugin_class(self.name, entry_point)


class EnvironmentRegistry:
    """Lists and loads the environments of every origin."""

    @classmethod
    def reset(cls) -> None:
        """Drop everything found once per process.  Intended for test isolation."""
        _discovered_environments.cache_clear()
        _environment_files.cache_clear()
        _plugin_problem.cache_clear()

    def discover_environments(self) -> None:
        """Find the environments and log each unusable one; none of them stops the caller."""
        for info in self.list_environments():
            if not info.valid:
                logger.warning(
                    "Environment %s (%s) is unusable: %s", info.name, info.id, info.error
                )

    def list_environments(self) -> list[EnvironmentInfo]:
        """Every environment, sorted by name; an unusable one has ``valid`` false and its reason.

        An unusable file that declares no name is listed under its file name. A
        plugin is listed without a revision: :meth:`get_revision` needs the
        plugin built from the configuration a draft names. For the same reason
        a fault that only shows when the plugin is built is not known here.
        """
        infos = [
            _judged(info, [_plugin_problem(info.name)])
            if info.source == "plugin" and info.valid
            else info
            for info, _ in _entries()
        ]
        return sorted(infos, key=lambda info: (info.name, info.source, info.error or ""))

    def _find(self, name: str) -> _Entry:
        """The one usable environment ``name``.

        Raises:
            KeyError: ``name`` is not an environment.
            UnusableEnvironmentError: every environment of that name is unusable.
        """
        entries = _entries()
        named = [entry for entry in entries if entry.info.name == name]
        if not named:
            raise KeyError(
                f"Environment '{name}' not found. Available: "
                f"{sorted({entry.info.name for entry in entries if entry.info.valid})}"
            )
        for entry in named:
            if entry.info.valid:
                return entry
        reasons = dict.fromkeys(entry.info.error or "" for entry in named)
        raise UnusableEnvironmentError(f"Environment {name!r} is unusable: {'; '.join(reasons)}")

    def get_spec(self, name: str) -> EnvironmentFile | None:
        """The content of environment ``name``; ``None`` for a plugin, which is code.

        Raises:
            KeyError: ``name`` is not an environment.
            UnusableEnvironmentError: ``name`` cannot be served.
        """
        return self._find(name).spec

    def get_presets(self, name: str) -> dict[str, Preset]:
        """The presets environment ``name`` offers, possibly none.

        Raises:
            KeyError: ``name`` is not an environment.
            ValueError: ``name`` cannot be served, or a plugin's ``PRESETS``
                does not validate.
        """
        spec = self.get_spec(name)
        if spec is not None:
            return dict(spec.presets)
        return _plugin_presets(name, self.get_environment_class(name))

    def get_revision(self, name: str, env: EnvironmentProtocol) -> str:
        """The revision of ``env``: a digest that changes with its content.

        For a file or a stored environment, the digest of the bytes ``env`` was
        read from, whatever is on disk by now. A plugin is code, so its revision
        covers what a person reviews of it, its variables, observables and
        presets, and the version of the package it comes from. These may
        follow the configuration a plugin is built from: ``env`` is ``name``
        as :meth:`load_environment` built it from the draft's configuration.

        Raises:
            KeyError: ``name`` is not a plugin, and ``env`` not from a file.
            ValueError: a plugin's ``PRESETS`` does not validate.
        """
        if isinstance(env, _FileEnvironment) and env.revision is not None:
            return env.revision
        return _plugin_revision(name, env, self.get_presets(name))

    def snapshot(self, name: str, env: EnvironmentProtocol) -> EnvironmentSnapshot:
        """What a run on ``env`` is handed: ``env`` is ``name`` as :meth:`load_environment` built it.

        Taken from ``env`` itself, so it holds what was checked, whatever ``name``
        means by now.

        Raises:
            KeyError, ValueError: as :meth:`get_revision`.
        """
        return EnvironmentSnapshot(
            name=name,
            revision=self.get_revision(name, env),
            channels={knob: meta.setpoint_pv for knob, meta in env.variables.items()},
            content=env.content if isinstance(env, _FileEnvironment) else None,
        )

    def get_environment_class(self, name: str) -> type[EnvironmentProtocol]:
        """Load the environment class for a given name.

        Args:
            name: Environment name

        Returns:
            Environment class implementing EnvironmentProtocol

        Raises:
            KeyError: If environment not found
            TypeError: If environment does not implement protocol
            UnusableEnvironmentError: If ``name`` cannot be served
        """
        if self.get_spec(name) is not None:
            return ConnectorEnvironment  # structural conformance
        return _load_plugin_class(name, _discovered_environments()[name])

    def load_environment(self, name: str, config: dict[str, Any]) -> EnvironmentProtocol:
        """Instantiate environment ``name`` from ``config``.

        Raises:
            KeyError: ``name`` is not an environment.
            UnusableEnvironmentError: ``name`` cannot be served, or is a plugin
                whose variables or observables break a content rule.
        """
        info, spec = self._find(name)
        if spec is not None:
            return _FileEnvironment({**config, "spec": spec}, revision=info.revision)
        return _build_plugin(name, self.get_environment_class(name), config)
