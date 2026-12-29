"""The agent's side: the tool server, and the approval that asks the person first."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml
from machine_state_app import APP_NAME, tools

from osprey.apps.manifest import AppManifest, parse_manifest
from osprey.apps.projection import project_login
from osprey.apps.rules import AppSelection, LoginSelection
from osprey.cli.templates.claude_code import _app_declarations
from osprey.mcp_server.startup import application_server
from osprey.profiles import presets
from osprey_connectors.workspace import reset_config_cache
from osprey_connectors_tests._harness import pin_identity, state_dir_under, write_control_context
from tests.hooks import conftest as hooks

APP_YML = Path(presets.__file__).parent / "apps" / APP_NAME / "app.yml"
CALL_ID = "toolu_1"


def read_manifest() -> AppManifest:
    """The application's declaration, as it ships."""
    return parse_manifest(yaml.safe_load(APP_YML.read_text()), app=APP_NAME)


def projected() -> dict[str, Any]:
    """What the build writes for a login that may write nothing to the machine."""
    return project_login(
        [read_manifest()],
        {"services": {APP_NAME: {"port": 9900}}},
        LoginSelection(
            audience="person",
            apps={APP_NAME: AppSelection(shown=True)},
            tier="never",
            shared_cards=(),
        ),
    )


def call(tool: str, **arguments: Any) -> dict[str, Any]:
    """The answer of *tool* as the agent gets it."""
    server = application_server(APP_NAME)
    tools.register(server)
    result = asyncio.run(server.call_tool(tool, arguments))
    assert result.structured_content is not None
    return result.structured_content


class Session:
    """One login's session: its approval hook, and the tool server beside it."""

    def __init__(self, hook: Callable[..., Any], config: Path, root: Path) -> None:
        self.hook = hook
        self.config = config
        self.root = root

    def asked(self, tool: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """What the person is shown, and the call they said yes to."""
        full_name = f"mcp__{APP_NAME}__{tool}"
        shown = self.hook(
            "osprey_approval.py",
            full_name,
            arguments,
            config_path=self.config,
            cwd=self.root,
            hook_config={
                "server_prefixes": [f"mcp__{APP_NAME}__"],
                "framework_prefixes": [],
                "approval_prefixes": [f"mcp__{APP_NAME}__"],
                "write_tools": [],
                "facility_write_tools": [],
                "governed_tools": [],
                "app_approvals": {},
                "app_confirms": _app_declarations(projected(), "confirm"),
            },
            hook_input_extra={
                "hook_event_name": "PreToolUse",
                "tool_use_id": CALL_ID,
                "session_id": "conversation",
                "permission_mode": "default",
            },
        )
        return hooks.ask_text(shown), shown["hookSpecificOutput"]["updatedInput"]


@contextmanager
def agent_session(
    hook: Callable[..., Any], config: Path, root: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Session]:
    """The session of an agent on the real machine that may write nothing to it."""
    agent_data = root / "agent_data"
    pin_identity(monkeypatch)
    # The hook files its records below the project, which is not this checkout.
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    monkeypatch.delenv("OSPREY_DISPATCH_RUN", raising=False)
    state_dir_under(agent_data).mkdir(parents=True)
    write_control_context(agent_data, target="live", switch={"live": "off"})
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(agent_data))
    monkeypatch.setenv("OSPREY_CONFIG", str(config))
    monkeypatch.setenv("OSPREY_APP_NAME", APP_NAME)
    reset_config_cache()
    try:
        yield Session(hook, config, root)
    finally:
        reset_config_cache()
