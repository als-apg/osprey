"""The longest reason an approval hook can write reaches the web chat whole.

An application's display lines are shown in full or not at all, and the text a hook
asks with is as long as they make it. The chat builds its card from what Claude Code
hands the permission callback, so the card shows every line only while Claude Code
passes a long reason on unchanged and leaves a hook's ask to a person. A later version
could change either without an error; these runs would fail on it.

One hook asks about one scripted ``Write``. The project is the test's own and holds
nothing but that hook, so nothing else can ask, refuse or allow. The session starts
through :func:`osprey.agent_runner.run_query`, which runs the installed Claude Code and
not the one bundled in the Agent SDK.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

import pytest
from claude_agent_sdk.types import PermissionResultDeny

from osprey.agent_runner import run_query
from tests.e2e.scripted_model import SCRIPTED_AUTH_TOKEN, ScriptedCall
from tests.hooks.conftest import import_hook

pytestmark = [pytest.mark.model_free, pytest.mark.harness_benchmark]

#: One character to the renderer; ``approval_text`` spells it out by its code point, so
#: no other letter the renderer leaves alone makes a longer text.
LETTER = "\U0001d400"
#: A model that has the ``auto`` mode. One that has none runs in ``default`` instead,
#: with no error, which is why the hook writes down the mode it was given.
MODEL = "claude-opus-5-6"
DECLINED = "Declined by the scripted operator."

#: Writes down the mode of the call it is asked about, then prints the prepared ask.
HOOK = """\
import json, pathlib, sys
here = pathlib.Path(__file__).parent
with open(here / "modes.txt", "a", encoding="utf-8") as modes:
    modes.write(json.load(sys.stdin)["permission_mode"] + "\\n")
sys.stdout.write((here / "ask.json").read_text(encoding="utf-8"))
"""


def longest_text() -> str:
    """What ``approval_text`` makes of the longest display list the renderer allows."""
    hook_log = import_hook("osprey_hook_log")
    render = import_hook("osprey_prompt_render")
    line = LETTER * render.MAX_DISPLAY_LINE_CHARS
    lines = render.render_display_lines([line] * render.MAX_DISPLAY_LINES)
    text = hook_log.approval_text((["Write"], []), "\n".join(lines), "Approve to proceed.")
    letters = render.MAX_DISPLAY_LINE_CHARS * render.MAX_DISPLAY_LINES
    assert text.count(hook_log.spelled_out(LETTER)) == letters, "the letter is not spelled out"
    return text


def asking_project(root: Path, reason: str) -> Path:
    """A project whose one hook asks about every ``Write``, with *reason*."""
    settings_dir = root / ".claude"
    settings_dir.mkdir(parents=True)
    script = settings_dir / "ask.py"
    script.write_text(HOOK, encoding="utf-8")
    ask = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": reason,
        }
    }
    (settings_dir / "ask.json").write_text(json.dumps(ask), encoding="utf-8")
    command = shlex.join([sys.executable, str(script)])
    entry = {"matcher": "Write", "hooks": [{"type": "command", "command": command}]}
    (settings_dir / "settings.json").write_text(
        json.dumps({"hooks": {"PreToolUse": [entry]}}), encoding="utf-8"
    )
    return root


@pytest.mark.parametrize("mode", ["default", "auto"])
async def test_the_longest_reason_reaches_the_permission_callback_whole(
    mode, tmp_path, scripted_model
):
    """One callback, with the hook's text character for character; a no stops the call."""
    text = longest_text()
    project = asking_project(tmp_path / "project", text)
    target = project / "written.txt"
    model = scripted_model(
        [[ScriptedCall("Write", {"file_path": str(target), "content": "landed"})]]
    )
    asked: list[tuple[str, str | None]] = []

    async def decline(tool_name, _tool_input, context):
        asked.append((tool_name, context.decision_reason))
        return PermissionResultDeny(message=DECLINED)

    result = await run_query(
        project,
        "Carry out the scripted steps.",
        disallowed_tools=[],
        max_turns=3,
        model=MODEL,
        permission_mode=mode,
        env={
            "CLAUDECODE": "",
            "ANTHROPIC_BASE_URL": model.base_url,
            "ANTHROPIC_AUTH_TOKEN": SCRIPTED_AUTH_TOKEN,
        },
        mcp_servers={},
        await_mcp_servers=(),
        can_use_tool=decline,
    )

    model.assert_script_consumed()
    modes = (project / ".claude" / "modes.txt").read_text(encoding="utf-8").split()
    assert modes == [mode], f"the hook ran under {modes}, not once under {mode!r}"
    assert [name for name, _ in asked] == ["Write"], "the person was not asked exactly once"
    shown = asked[0][1] or ""
    # Compared outside the assert, so pytest does not diff two texts this long.
    whole = shown == text
    assert whole, (
        f"{len(shown)} characters shown of {len(text)}, the same up to "
        f"{len(os.path.commonprefix([shown, text]))}: {shown[:200]!r}"
    )
    (call,) = result.tool_traces
    assert call.is_error and DECLINED in (call.result or ""), (call.result or "")[:200]
    assert not target.exists(), "the declined call ran"
