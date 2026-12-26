"""Names in a deployment repository that the installed OSPREY does not have.

``osprey validate`` and ``osprey build`` print each sentence as a warning. What the
check cannot tell is left out: a tool of a server the deployment declares itself, a
matcher that is a pattern, and an import :func:`osprey.apps.boundary.missing_imports`
passes over.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from osprey_connectors.errors import BuildProfileError

from .build_sources import DERIVED_PREFIX

if TYPE_CHECKING:
    from .build_profile_load import LoadedProfile
    from .build_profile_model import BuildProfile

_NO_TOOL = "a tool the installed OSPREY does not have"
_NO_SERVER = "a tool of a server neither the installed OSPREY nor this deployment has"
_NO_LISTED_TOOL = f"{_NO_TOOL} and no server of this deployment lists"

#: ``mcp__<server>``, ``mcp__<server>__<tool>`` or ``mcp__<server>__*``.
_TOOL_NAME = re.compile(r"mcp__([A-Za-z0-9][\w-]*?)(?:__([\w-]+|\*))?", re.ASCII)
_PLAIN_NAME = re.compile(r"[\w-]+", re.ASCII)

#: Permission lists that may name a server nobody has: they only keep tools away.
_DENY_LISTS = (".deny", ".remove_deny")


def import_warnings(root: Path, *, apps: bool) -> list[str]:
    """One sentence per OSPREY import in *root* whose module or name is missing.

    Args:
        root: The repository root.
        apps: Whether ``apps/`` is read too.
    """
    from osprey.apps.boundary import missing_imports

    return [
        f"{missing.file.relative_to(root).as_posix()}:{missing.line}: imports "
        + (f"`{missing.name}` from " if missing.name is not None else "")
        + f"`{missing.module}`, which the installed OSPREY does not have."
        for missing in missing_imports(_python_files(root, apps=apps))
    ]


def _python_files(root: Path, *, apps: bool) -> Iterator[Path]:
    """The repository's own Python files, in order; a linked directory is not followed.

    ``ops/services/`` is left out because a service's image may hold another OSPREY.
    """
    from osprey.repo_layout import entry
    from osprey_connectors.workspace import BUILD_DIR_NAME

    skipped = {root / BUILD_DIR_NAME, root / entry("var").path, root / entry("services").path}
    if not apps:
        skipped.add(root / entry("apps").path)
    for folder, directories, files in os.walk(root):
        here = Path(folder)
        directories[:] = sorted(
            name
            for name in directories
            if not name.startswith(".")
            and name != "node_modules"
            and here / name not in skipped
            and not _is_environment(here / name)
        )
        for name in sorted(files):
            if name.endswith(".py") and (here / name).is_file():
                yield here / name


def _is_environment(directory: Path) -> bool:
    """Whether *directory* is a Python environment, a venv or a conda one."""
    return (directory / "pyvenv.cfg").is_file() or (directory / "conda-meta").is_dir()


def tool_name_warnings(root: Path, overlays: tuple[Path, ...] = ()) -> list[str]:
    """One sentence per tool name of the deployment that no server has.

    Reads the permission lists, ``approval.tools`` and the hook matchers of the profile
    and of each login file, the triggers' ``allowed_tools``, and the ``tools:`` of the
    agent files. A name a login file inherits from the profile is given once. A
    framework server that is switched off still has its tools.

    Args:
        root: The repository root.
        overlays: The host variant's file, when one is selected.

    Raises:
        BuildProfileError: The profile does not resolve.
    """
    from osprey.registry.mcp import framework_tool_names

    from .build_profile import resolve_build_document
    from .profile_root import layer_files
    from .repo_resolver import PROFILE_FILENAME

    host = resolve_build_document(root / PROFILE_FILENAME, None, overlays, track_provenance=True)
    documents = [host]
    for _kind, layer in layer_files(root):
        try:
            documents.append(resolve_build_document(layer, None, overlays, track_provenance=True))
        except BuildProfileError:
            # A login file that does not resolve is refused by the callers' own checks.
            continue

    framework = framework_tool_names()
    declared = _declared_tools([document.profile for document in documents], framework)
    servers = {*declared, *host.profile.apps}

    warnings = []
    for (key, name), document in _first_stated(documents, _config_tool_names).items():
        problem = _problem(name, framework, servers)
        if problem is None or (problem == _NO_SERVER and key.endswith(_DENY_LISTS)):
            continue
        warnings.append(f"{_where(key, document, host)}: `{key}` names `{name}`, {problem}.")

    framework_names = frozenset().union(*framework.values())
    approvals = {
        (key, name): document
        for (key, name), document in _first_stated(documents, _approval_names).items()
        if name not in framework_names
    }
    listed = _listed_tools(root, declared, apps=bool(host.profile.apps)) if approvals else None
    if listed is not None:
        warnings += [
            f"{_where(f'{key}.{name}', document, host)}: `{key}` names `{name}`, {_NO_LISTED_TOOL}."
            for (key, name), document in approvals.items()
            if name not in listed
        ]

    for where, name in (
        *_trigger_tool_names(host.profile, root),
        *_agent_tool_names(root, host.profile.apps),
    ):
        problem = _problem(name, framework, servers)
        if problem is not None:
            warnings.append(f"{where} names `{name}`, {problem}.")
    return warnings


def _problem(name: str, framework: Mapping[str, frozenset[str]], servers: Set[str]) -> str | None:
    """What is wrong with one full tool name; ``None`` when nothing is, or nobody can tell.

    Args:
        name: The name as written. One that is no ``mcp__`` name is Claude Code's own.
        framework: The framework servers' tools.
        servers: The servers the deployment declares.
    """
    from osprey.agent_runner.tool_names import FOREIGN_MCP_NAMESPACES
    from osprey.utils.tool_rules import matches_denylist

    written = _TOOL_NAME.fullmatch(name)
    if written is None or matches_denylist(name, FOREIGN_MCP_NAMESPACES):
        return None
    server, tool = written.groups()
    if server in servers:
        return None
    if server not in framework:
        return _NO_SERVER
    return None if tool in (None, "*") or tool in framework[server] else _NO_TOOL


def _first_stated(
    documents: Iterable[LoadedProfile],
    names_in: Callable[[Mapping[str, Any]], Iterable[tuple[str, str]]],
) -> dict[tuple[str, str], LoadedProfile]:
    """Each key and tool name *names_in* finds, with the first of *documents* that has them."""
    first: dict[tuple[str, str], LoadedProfile] = {}
    for document in documents:
        for stated in names_in(document.profile.config):
            first.setdefault(stated, document)
    return first


def _where(key: str, document: LoadedProfile, host: LoadedProfile) -> str:
    """The file and line that set the ``config:`` leaf *key* of *document*.

    For a login file, the lines the profile does not have already: *key* is asked about
    only when what it holds is not the profile's.
    """
    assert document.provenance is not None and host.provenance is not None
    sources = [
        source
        for source in document.provenance.sources(key)
        if not source.startswith(DERIVED_PREFIX)
    ]
    inherited = host.provenance.sources(key) if document is not host else []
    return ", ".join([source for source in sources if source not in inherited] or sources)


def _config_tool_names(config: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Each full tool name of the permission lists and the hook matchers, with its key."""
    from .build_profile_emit import effective_config_subtree
    from .profile_conventions import declared_hooks, permission_entries

    permissions = effective_config_subtree(config, ("claude_code", "permissions"))
    for key, value in permissions.items():
        for name in permission_entries(value):
            yield f"claude_code.permissions.{key}", name
    for event, entries in declared_hooks(config).items():
        for hook in entries:
            matcher = hook.get("matcher") if isinstance(hook, Mapping) else None
            if isinstance(matcher, str) and _PLAIN_NAME.fullmatch(matcher):
                yield f"claude_code.hooks.{event}", matcher


def _approval_names(config: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Each short tool name ``approval.tools`` sets a policy for, with its key."""
    from .build_profile_emit import effective_config_subtree

    for name in effective_config_subtree(config, ("approval", "tools")):
        yield "approval.tools", name


def _declared_tools(
    profiles: Iterable[BuildProfile], framework: Mapping[str, frozenset[str]]
) -> dict[str, frozenset[str] | None]:
    """The servers the profiles declare, each with its short tool names.

    ``None`` for a server that lists no tools or a pattern: it may have any tool. A
    server that ``extends:`` a framework server has that server's tools.
    """
    from .build_profile_emit import effective_config_subtree

    declared: dict[str, frozenset[str] | None] = {}

    def declare(name: str, tools: frozenset[str] | None) -> None:
        earlier = declared.get(name, frozenset())
        declared[name] = None if tools is None or earlier is None else earlier | tools

    for profile in profiles:
        for name, server in profile.mcp_servers.items():
            declare(name, _permitted_tools(name, server.permissions, server.writes))
        spelled = effective_config_subtree(profile.config, ("claude_code", "servers"))
        for name, spec in spelled.items():
            if name in framework or not isinstance(spec, Mapping):
                continue
            if (extended := spec.get("extends")) is not None:
                declare(name, framework.get(str(extended)))
            else:
                declare(name, _permitted_tools(name, spec.get("permissions"), spec.get("writes")))
    return declared


def _permitted_tools(name: str, permissions: Any, writes: Any) -> frozenset[str] | None:
    """The short names a server's permission lists hold; ``None`` for none or a pattern."""
    from .profile_conventions import permission_entries

    lists = permissions if isinstance(permissions, Mapping) else {}
    tools = {
        tool.removeprefix(f"mcp__{name}__")
        for key in ("allow", "ask")
        for tool in permission_entries(lists.get(key))
    }
    if not tools or not all(_PLAIN_NAME.fullmatch(tool) for tool in tools):
        return None
    return frozenset(tools.union(permission_entries(writes)))


def _listed_tools(
    root: Path, declared: Mapping[str, frozenset[str] | None], *, apps: bool
) -> frozenset[str] | None:
    """Every short tool name the deployment's servers and applications list.

    ``None`` when a server lists none, or the applications cannot be read: a name nobody
    lists may then be theirs.
    """
    from osprey.apps.errors import AppManifestError

    from .build_profile_person import deployment_apps

    tools: set[str] = set()
    for listed in declared.values():
        if listed is None:
            return None
        tools |= listed
    if apps:
        try:
            manifests = deployment_apps(root).manifests
        except (AppManifestError, BuildProfileError):
            return None
        for served in (manifest.tools for manifest in manifests):
            if served is not None:
                tools.update(served.read)
                tools.update(tool.tool for tool in served.approval)
                tools.update(tool.tool for tool in served.confirm)
    return frozenset(tools)


def _trigger_tool_names(profile: BuildProfile, root: Path) -> Iterator[tuple[str, str]]:
    """Each tool a trigger of the deployment's own trigger file allows, with where it is."""
    from osprey.dispatch.trigger_config import load_triggers

    from .build_profile_presets import resolve_triggers_path

    if profile.dispatch is None or not profile.dispatch.triggers:
        return
    source = resolve_triggers_path(root, profile.dispatch.triggers)
    if source is None or source.bundled:
        return
    try:
        _config, triggers = load_triggers(str(source.path))
    except (OSError, ValueError, OverflowError, yaml.YAMLError):
        # A trigger file that does not load is refused by the profile's own checks.
        return
    for trigger in triggers:
        for name in dict.fromkeys(trigger.allowed_tools):
            yield f"{profile.dispatch.triggers}: `allowed_tools` of trigger `{trigger.name}`", name


def _agent_tool_names(root: Path, apps: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Each tool an agent file of the deployment or of a listed application names."""
    from osprey.repo_layout import entry

    from .validate_claude_artifacts import _normalised_text, _parse_frontmatter, _split_tools

    directories = [root / entry("agents").path]
    directories += [root / entry("apps").path / app / "agents" for app in sorted(apps)]
    for directory in directories:
        for path in sorted(directory.glob("*.md")):
            try:
                frontmatter = _parse_frontmatter(_normalised_text(path))
            except (OSError, UnicodeDecodeError):
                continue
            for name in dict.fromkeys(_split_tools((frontmatter or {}).get("tools"))):
                yield f"{path.relative_to(root).as_posix()}: `tools`", name
