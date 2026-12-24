"""``osprey query`` over a render an older release made keeps its write tools disallowed.

Such a render lists a facility's write tools under ``control_system.write_tools``
in its ``config.yml`` and names them again in ``hook_config.json``. No current
render writes either, so the files are spelled out here as that release wrote
them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey.agent_runner.write_tools import read_only_disallowed_tools

CONFIG = """\
project_name: older
control_system:
  type: epics
  writes: asked
  write_tools:
    - mcp__beamline__move_motor
    - mcp__vacuum__.*
claude_code:
  servers:
    beamline:
      command: python3
      args: [-m, beamline]
"""

HOOK_CONFIG = {
    "server_name": "older",
    "write_tools": [
        "mcp__controls__channel_write",
        "mcp__beamline__move_motor",
        "mcp__vacuum__.*",
    ],
    "control_system_write_tools": ["mcp__beamline__move_motor", "mcp__vacuum__.*"],
}


def _older_render(root: Path, *, config: bool, hook_config: bool) -> Path:
    if config:
        (root / "config.yml").write_text(CONFIG, encoding="utf-8")
    if hook_config:
        hooks = root / ".claude" / "hooks"
        hooks.mkdir(parents=True)
        (hooks / "hook_config.json").write_text(json.dumps(HOOK_CONFIG), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("config", "hook_config"),
    [(True, True), (True, False), (False, True)],
    ids=["whole-render", "config-alone", "hook-config-alone"],
)
def test_the_listed_tools_stay_disallowed(tmp_path: Path, config: bool, hook_config: bool) -> None:
    disallowed = read_only_disallowed_tools(
        _older_render(tmp_path, config=config, hook_config=hook_config)
    )

    assert "mcp__beamline__move_motor" in disallowed
    # A whole-server matcher is disallowed in the form the SDK honors.
    assert "mcp__vacuum" in disallowed
