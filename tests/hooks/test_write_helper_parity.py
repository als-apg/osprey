"""The hooks' stdlib write helpers against the connector functions they restate.

The PreToolUse hooks cannot import ``osprey_connectors`` (they run outside the
osprey venv), so ``osprey_hook_log`` restates ``write_target``'s tool-name
helpers and ``osprey_target_state`` restates ``posture_store``'s launch-pin term.
The connector originals are private: nothing outside their own module calls
them, and the hook copies are the only reason they are spelled twice. Two copies
of one rule drift silently, so each pair is driven here over one table of inputs
and must give the same answer for every row.

The signatures differ and stay different: the hook's ``is_write_call`` takes
the full tool name and resolves the framework tool from its own render; the
connector's takes the framework tool its caller already resolved. Only the
answers are compared.
"""

from __future__ import annotations

from types import MappingProxyType

import pytest

import osprey.templates.claude_code.claude.hooks.osprey_target_state as target_state
from osprey_connectors import posture_store, write_target

from .conftest import import_hook

PREFIXES = ["mcp__controls__", "mcp__controls_va__", "mcp__python__"]

#: Renders the framework-tool lookup is driven over: a clone, a facility
#: server spelled after a framework one, none named, and malformed lists.
HOOK_CONFIGS = [
    {
        "server_prefixes": [*PREFIXES, "mcp__pyva__", "mcp__bluesky__", "mcp__plc__"],
        "framework_prefixes": ["mcp__controls__", "mcp__python__", "mcp__pyva__", "mcp__bluesky__"],
    },
    {"server_prefixes": PREFIXES, "framework_prefixes": ["mcp__controls__"]},
    {"server_prefixes": PREFIXES},
    {"server_prefixes": None, "framework_prefixes": ["mcp__python__", 3, None]},
    {},
]

WRITE_TOOLS = [
    "mcp__controls__channel_write",
    "mcp__python__execute",
    "mcp__bluesky__.*",
    17,
    None,
]

TOOL_NAMES = [
    "mcp__controls__channel_write",
    "mcp__controls__channel_read",
    "mcp__controls_va__channel_write",
    "mcp__python__execute",
    "mcp__pyva__execute",
    "mcp__plc__execute",
    "mcp__python__execute_extra",
    "mcp__bluesky__queue_start",
    "mcp__bluesky__",
    "mcp__bluesky",
    "mcp__",
    "Bash",
    "",
]

TOOL_INPUTS = [
    {},
    {"execution_mode": "readonly"},
    {"execution_mode": "write"},
    {"execution_mode": None},
    {"code": "print(1)"},
    MappingProxyType({"execution_mode": "write"}),
    MappingProxyType({}),
    None,
    "execution_mode=write",
    ["execution_mode", "write"],
]

LAUNCH_STAMPS = [
    None,
    "",
    "   ",
    "live=sandbox",
    " va = sandbox ",
    "standin=sandbox",
    "*=sandbox",
    "live=writes",
    "*=writes",
    "live",
    "live=",
    "=sandbox",
    "nowhere=sandbox",
    "live=readonly",
    "live=sandbox=extra",
]

TARGETS = ["live", "va", "standin", None, ""]


@pytest.fixture(scope="module")
def hook_log():
    return import_hook("osprey_hook_log")


@pytest.mark.parametrize("write_tools", [WRITE_TOOLS, [], None, ["mcp__python__.*"]])
@pytest.mark.parametrize("tool_name", TOOL_NAMES)
def test_is_write_tool_agrees(hook_log, tool_name, write_tools):
    assert hook_log.is_write_tool(tool_name, write_tools) == write_target._is_write_tool(
        tool_name, write_tools
    )


@pytest.mark.parametrize("tool_input", TOOL_INPUTS, ids=repr)
@pytest.mark.parametrize("tool_name", TOOL_NAMES)
@pytest.mark.parametrize("hook_config", HOOK_CONFIGS, ids=range(len(HOOK_CONFIGS)))
def test_is_write_call_agrees(hook_log, monkeypatch, tool_name, tool_input, hook_config):
    monkeypatch.setattr(hook_log, "load_hook_config", lambda: hook_config)
    expected = write_target._is_write_call(
        tool_input, write_target._builtin_tool_name(tool_name, hook_config)
    )
    assert hook_log.is_write_call(tool_name, tool_input) is expected


@pytest.mark.parametrize("hook_config", HOOK_CONFIGS, ids=range(len(HOOK_CONFIGS)))
@pytest.mark.parametrize("tool_name", TOOL_NAMES)
def test_builtin_tool_name_agrees(hook_log, tool_name, hook_config):
    assert hook_log.builtin_tool_name(tool_name, hook_config) == write_target._builtin_tool_name(
        tool_name, hook_config
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("stamp", LAUNCH_STAMPS)
def test_launch_pin_term_agrees(monkeypatch, stamp, target):
    assert target_state.LAUNCH_POSTURE_ENV_VAR == posture_store.LAUNCH_POSTURE_ENV_VAR
    if stamp is None:
        monkeypatch.delenv(posture_store.LAUNCH_POSTURE_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(posture_store.LAUNCH_POSTURE_ENV_VAR, stamp)
    assert target_state.launch_pin_term(target) == posture_store._launch_pin_term(target)
