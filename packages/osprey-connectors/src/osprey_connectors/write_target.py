"""Which machine a write tool call writes to, as the hooks place it.

The hooks place every hooked call before they judge it: the stdlib twin's
``hook_write_target`` (``osprey_target_state.py``) answers ``None`` for a call
that writes nothing, the session's target for an application tool, the real
machine for a facility write tool, the lane's target for a lane-addressed
framework tool, and the session's target for every other framework write tool. :func:`write_target_for_tool` is the package restatement
of that placement, for a surface that has to name the machine before the hook
has run — the operator chat's approval card (C-FRAME). A parity test
(``tests/hooks/test_write_target_parity.py``) pins the two against each other
for every write tool.

The placement is not the gateway role: which gateway a connector writes
through is the connector's own choice and says nothing about which machine's
switch covers the call.

:data:`KIND_BANNERS` holds the owner-facing banner for each machine kind
(C-WORDS), the words a card or chip shows beside the machine. They are not
:data:`~osprey_connectors.refusals.KIND_WORDS`, which a refusal phrase uses.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

from typing_extensions import override

from osprey_connectors import control_context, posture_store
from osprey_connectors.types import (
    CONTROL_TARGETS,
    TARGET_LIVE,
    default_target,
    published_machine_kind,
)

__all__ = [
    "KIND_BANNERS",
    "UNRESOLVED",
    "Unresolved",
    "frame_target",
    "write_target_for_tool",
]

logger = logging.getLogger(__name__)

#: The banner an owner reads beside each kind of machine (C-WORDS).
KIND_BANNERS: dict[str, str] = {
    "real": "Live — writes move hardware",
    "rehearsal": "Rehearsal — nothing moves",
    "virtual": "Virtual — nothing moves",
}

#: The write list a deployment with no rendered ``write_tools`` falls back to.
#: Restated from the hooks' ``_FALLBACK_WRITE_TOOLS`` (``osprey_hook_log.py``):
#: this package cannot import the framework, and the hooks cannot import this
#: package. The parity test pins the two.
_FALLBACK_WRITE_TOOLS: tuple[str, ...] = (
    "mcp__bluesky__queue_add",
    "mcp__bluesky__queue_start",
    "mcp__controls__channel_write",
    "mcp__phoebus__phoebus_drive",
    "mcp__python__execute",
    "mcp__python__execute_file",
    "mcp__python__pyaml_measure",
    "mcp__python__pyaml_apply",
)

#: The suffix of a whole-server matcher, ``mcp__<server>__.*``.
_MATCHER_WILDCARD = ".*"

#: The one framework tool whose call may write nothing: a readonly execution.
_EXECUTE_TOOL = "execute"

#: The hook_config key naming the tools a plan lane addresses, as the short names
#: of framework tools.
_LANE_ADDRESSED_KEY = "lane_addressed_tools"

#: The hook_config key naming the framework's own server prefixes, ``extends``
#: clones included. A tool is a framework tool only under one of them.
_FRAMEWORK_PREFIXES_KEY = "framework_prefixes"

#: The hook_config key naming the ``control_system.write_tools`` entries the
#: render appended to ``write_tools``: the deployment's own write tools.
_FACILITY_EXTRAS_KEY = "control_system_write_tools"

#: The hook_config key naming the facility (custom-server) write set: exact
#: names for a declaring server, ``mcp__<name>__.*`` for one with no list.
_FACILITY_WRITES_KEY = "facility_write_tools"

#: The hook_config key holding every application tool's approval declaration,
#: keyed by full tool name: an application writes to the session's target.
_APP_APPROVALS_KEY = "app_approvals"

#: The hook_config keys naming server prefixes, longest match stripped.
_PREFIX_KEYS = ("server_prefixes", "approval_prefixes")

#: The service key of the default lane, and every service key that can name a
#: lane, in render order. Restated from ``osprey.bluesky_bridge_connection``.
_LANE_ONE = "bluesky"
_LANE_KEYS = (_LANE_ONE, "bluesky_va", "bluesky_live", "bluesky_standin")


class Unresolved:
    """A write whose machine could not be placed: one instance, compared by identity.

    Distinct from ``None``, which :func:`write_target_for_tool` keeps for a call
    that writes nothing. A write nobody can place is refused by the hooks,
    never waved through as a read.
    """

    __slots__ = ()

    @override
    def __repr__(self) -> str:
        return "<unresolved>"

    __str__ = __repr__


#: The answer for a write whose machine cannot be placed.
UNRESOLVED = Unresolved()


def _entries(value: object) -> Iterable[object]:
    """A hook-config list as the hooks iterate it: nothing when unset or empty.

    A value that does not iterate raises :class:`TypeError`, as iterating it
    would, so :func:`write_target_for_tool` places that write nowhere.
    """
    if not value:
        return ()
    if not isinstance(value, Iterable):
        raise TypeError(f"a hook-config list is a {type(value).__name__}, which does not iterate")
    return value


def _is_write_tool(tool_name: str, write_tools: object) -> bool:
    """Whether *tool_name* is covered by *write_tools*: exact names and ``.*`` matchers."""
    for entry in _entries(write_tools):
        if not isinstance(entry, str):
            continue
        if entry == tool_name:
            return True
        if entry.endswith(_MATCHER_WILDCARD) and tool_name.startswith(
            entry[: -len(_MATCHER_WILDCARD)]
        ):
            return True
    return False


def _is_write_call(tool_input: object, builtin: str | None) -> bool:
    """Whether this call writes: only the framework's readonly (or modeless) ``execute`` does not."""
    if builtin != _EXECUTE_TOOL:
        return True
    if not isinstance(tool_input, Mapping):
        tool_input = {}
    return bool(tool_input.get("execution_mode", "readonly") != "readonly")


def _builtin_tool_name(tool_name: str, hook_config: Mapping[str, object]) -> str | None:
    """The framework tool *tool_name* is, by its short name, or ``None``.

    Only under one of the render's ``framework_prefixes``, the longest prefix the
    render names winning: an application or facility tool of the same name is
    its own server's tool, and a render that names no framework prefixes names
    no framework tool.
    """
    framework = [
        p for p in _entries(hook_config.get(_FRAMEWORK_PREFIXES_KEY)) if isinstance(p, str)
    ]
    matched = [
        p for p in (*framework, *_hook_prefixes(hook_config)) if p and tool_name.startswith(p)
    ]
    if not matched:
        return None
    prefix = max(matched, key=len)
    if prefix not in framework:
        return None
    return tool_name[len(prefix) :] or None


def _hook_prefixes(hook_config: Mapping[str, object]) -> list[str]:
    """Every server prefix *hook_config* names."""
    prefixes: list[str] = []
    for key in _PREFIX_KEYS:
        value = hook_config.get(key)
        if isinstance(value, list):
            prefixes.extend(p for p in value if isinstance(p, str))
    return prefixes


def _is_facility_tool(tool_name: str, hook_config: Mapping[str, object]) -> bool:
    """Whether *tool_name* is a write tool the deployment declared, not the framework.

    The rendered ``facility_write_tools`` set, plus the ``control_system.write_tools``
    entries the render appended. A render from before that key carried no exact
    names, so there the whole-server matchers in ``write_tools`` are the set.
    """
    declared = hook_config.get(_FACILITY_WRITES_KEY)
    if isinstance(declared, list):
        if _is_write_tool(tool_name, declared):
            return True
    else:
        for entry in _entries(hook_config.get("write_tools")):
            if (
                isinstance(entry, str)
                and entry.endswith(_MATCHER_WILDCARD)
                and _is_write_tool(tool_name, [entry])
            ):
                return True
    extras = _entries(hook_config.get(_FACILITY_EXTRAS_KEY))
    return tool_name in [extra for extra in extras if isinstance(extra, str)]


def _section(config: object) -> object:
    return config.get("control_system") if isinstance(config, Mapping) else None


def _lane_block(config: object, lane_key: str) -> Mapping[str, object]:
    services = config.get("services") if isinstance(config, Mapping) else None
    block = services.get(lane_key) if isinstance(services, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def _rendered_lanes(config: object) -> list[tuple[str, str]]:
    """``[(lane key, the target it serves)]`` in render order; lane one always present."""
    baseline = default_target(_section(config))
    lanes: list[tuple[str, str]] = []
    for key in _LANE_KEYS:
        block = _lane_block(config, key)
        if not block:
            continue
        declared = block.get("target")
        lanes.append((key, declared if isinstance(declared, str) and declared else baseline))
    if not any(key == _LANE_ONE for key, _ in lanes):
        lanes.insert(0, (_LANE_ONE, baseline))
    return lanes


def _lane_machine(config: object, tool_input: object) -> str | Unresolved:
    """The target the call's lane serves, or :data:`UNRESOLVED`."""
    lanes = _rendered_lanes(config)
    lane = tool_input.get("lane") if isinstance(tool_input, Mapping) else None
    if not lane:
        target = lanes[0][1] if len(lanes) == 1 else None
    else:
        target = next((served for key, served in lanes if key == lane), None)
    return target if target in CONTROL_TARGETS else UNRESOLVED


def _session_machine(
    config: object, record_path: Path | None, stamped: bool | None
) -> str | Unresolved:
    """The target the session is pointed at, or :data:`UNRESOLVED`.

    The record's target when it is readable. With no record at all, the
    baseline — but only when the agent-data root was stamped: an unstamped
    process that finds no record cannot tell "nobody switched" from "looked in
    the wrong place", and the hook refuses it as ``posture_unknown``.
    """
    if record_path is None:
        record, status = control_context.read_record_status()
    else:
        record, status = control_context.read_record_status(path=record_path)
    if record is not None:
        # A record on no target names no machine: the write is refused as unresolved.
        return UNRESOLVED if record.target is None else record.target
    if stamped is None:
        stamped = posture_store.stamped_agent_data_root() is not None
    if status != "missing" or not stamped:
        return UNRESOLVED
    return default_target(_section(config))


def write_target_for_tool(
    config: object,
    tool_name: str,
    tool_input: object,
    *,
    hook_config: Mapping[str, object] | None,
    record_path: Path | None = None,
    stamped: bool | None = None,
) -> str | None | Unresolved:
    """The machine a call writes to, placed as the hooks place it. Never raises.

    * ``None`` for a call that writes nothing: a tool outside the render's
      ``write_tools`` (the fallback list when the render names none), or a
      readonly execution.
    * The session's target for an application tool (``app_approvals``).
    * ``live`` for a facility write tool the deployment declared.
    * The lane's target for a lane-addressed framework tool.
    * The session's target for every other framework write tool.

    :data:`UNRESOLVED` wherever a write cannot be placed, including any failure
    while answering.

    Args:
        config: The loaded ``config.yml`` mapping, for the lane map and baseline.
        tool_name: The full tool name.
        tool_input: The call's arguments.
        hook_config: The render's ``.claude/hooks/hook_config.json`` mapping;
            ``None`` or ``{}`` reads as an empty one.
        record_path: The control-context record to read; ``None`` reads this
            process's own (:func:`osprey_connectors.control_context.record_path`).
        stamped: Whether the agent-data root of the process that will run the
            call is stamped; ``None`` asks this process's environment.
    """
    try:
        hooks: Mapping[str, object] = hook_config if isinstance(hook_config, Mapping) else {}
        write_tools = hooks.get("write_tools", _FALLBACK_WRITE_TOOLS)
        if not _is_write_tool(tool_name, write_tools):
            return None
        builtin = _builtin_tool_name(tool_name, hooks)
        if not _is_write_call(tool_input, builtin):
            return None
        apps = hooks.get(_APP_APPROVALS_KEY)
        if isinstance(apps, Mapping) and tool_name in apps:
            return _session_machine(config, record_path, stamped)
        if _is_facility_tool(tool_name, hooks):
            return TARGET_LIVE
        if builtin is not None and builtin in tuple(_entries(hooks.get(_LANE_ADDRESSED_KEY))):
            return _lane_machine(config, tool_input)
        return _session_machine(config, record_path, stamped)
    except Exception:
        logger.debug("Could not place the write of %s", tool_name, exc_info=True)
        return UNRESOLVED


def frame_target(
    target: str | None | Unresolved,
    *,
    state_dir: str | os.PathLike[str] | None = None,
) -> dict[str, str] | None:
    """C-FRAME's ``target``: ``{key, machine_kind, kind_words}``, or ``None``.

    ``None`` for a call that writes nothing and for one that cannot be placed.
    The kind is the published one (C-KIND), or the configuration's where no
    controls server runs.

    Args:
        target: An answer of :func:`write_target_for_tool`.
        state_dir: The servers' report directory; ``None`` reads this process's.
    """
    if not isinstance(target, str):
        return None
    kind: Literal["real", "rehearsal", "virtual"] = published_machine_kind(
        target, state_dir=state_dir
    )
    return {"key": target, "machine_kind": kind, "kind_words": KIND_BANNERS[kind]}
