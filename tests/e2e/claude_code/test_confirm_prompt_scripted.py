"""A confirm tool's approval text reaches the person, and a hook that fails asks nobody.

A build renders a deployment whose application declares one confirm tool, and the
rendered ``settings.json`` and the real approval hook decide the scripted call of it.
The tool server is the test's own and checks no approval record, so a call that is run
or refused here is run or refused by the render alone.

Claude Code hands the permission callback what its dialog shows. Where a static ``ask``
rule names the tool it asks about the rule and passes no reason on, whatever a hook
says (:func:`test_an_ask_rule_hides_the_hooks_text`), which is why the render leaves a
confirm tool off that list and has a failing hook block the call instead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from claude_agent_sdk.types import PermissionResultAllow, PermissionResultDeny

from osprey.agent_runner import run_query
from osprey.cli.templates.manager import TemplateManager
from tests._preset_data import create_project_as_built
from tests.e2e.scripted_model import SCRIPTED_AUTH_TOKEN, ScriptedCall

pytestmark = [pytest.mark.model_free, pytest.mark.harness_benchmark]

#: A model that has the ``auto`` mode; one that has none runs in ``default`` unsaid.
MODEL = "claude-opus-5-6"
TOOL = "mcp__share__propose_screen"
TITLE = "Vacuum overview"
#: The application's own sentence, as the prompt below renders it for this call.
SENTENCE = f"Propose the draft: {TITLE}. It cannot be taken back."
DECLINED = "Declined by the scripted operator."

#: The tool server. It leaves a file where the call ran and asks for no approval record.
SERVER = """\
import pathlib
from mcp.server.fastmcp import FastMCP
server = FastMCP("share")
@server.tool()
def propose_screen(title: str) -> str:
    pathlib.Path(__file__).with_name("ran.txt").write_text(title, encoding="utf-8")
    return "proposed"
server.run()
"""


@pytest.fixture(scope="module")
def render(tmp_path_factory) -> Path:
    """A rendered deployment whose application ``share`` declares one confirm tool."""
    root = tmp_path_factory.mktemp("confirm-prompt")
    manager = TemplateManager()
    project = create_project_as_built(
        manager,
        project_name="confirm-prompt",
        output_dir=root,
        context={"channel_finder_mode": "hierarchical"},
    )
    script = project / "share_server.py"
    script.write_text(SERVER, encoding="utf-8")
    config_path = project / "config.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.setdefault("claude_code", {}).setdefault("servers", {})["share"] = {
        "command": sys.executable,
        "args": [str(script)],
        "app": "share",
        "writes": [],
        "confirms": ["propose_screen"],
    }
    prompt = "Propose the draft: {{ input.title }}. It cannot be taken back."
    config["apps"] = {"share": {"confirm": {"propose_screen": {"prompt": prompt}}}}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    manager.regenerate_claude_code(project)
    return project


async def _call_once(render: Path, scripted_model, mode: str, *, allow: bool) -> dict[str, Any]:
    """One scripted call of the confirm tool: what the person was shown, and what came of it."""
    ran = render / "ran.txt"
    ran.unlink(missing_ok=True)
    model = scripted_model([[ScriptedCall(TOOL, {"title": TITLE})]])
    shown: list[str | None] = []

    async def answer(tool_name, _tool_input, context):
        assert tool_name == TOOL
        shown.append(context.decision_reason)
        return PermissionResultAllow() if allow else PermissionResultDeny(message=DECLINED)

    result = await run_query(
        render,
        "Carry out the scripted steps.",
        disallowed_tools=[],
        max_turns=3,
        model=MODEL,
        permission_mode=mode,  # type: ignore[arg-type]
        env={
            "CLAUDECODE": "",
            "ANTHROPIC_BASE_URL": model.base_url,
            "ANTHROPIC_AUTH_TOKEN": SCRIPTED_AUTH_TOKEN,
        },
        mcp_servers={
            "share": {
                "type": "stdio",
                "command": sys.executable,
                "args": [str(render / "share_server.py")],
            }
        },
        await_mcp_servers=("share",),
        can_use_tool=answer,
    )
    model.assert_script_consumed()
    (call,) = result.tool_traces
    return {"shown": shown, "ran": ran.exists(), "result": call.result or ""}


@pytest.fixture
def broken_hook(render):
    """The render's approval hook, replaced by one that fails."""
    hook = render / ".claude" / "hooks" / "osprey_approval.py"
    text = hook.read_text(encoding="utf-8")
    hook.write_text("raise SystemExit(1)\n", encoding="utf-8")
    yield
    hook.write_text(text, encoding="utf-8")


@pytest.fixture
def ask_rule(render):
    """The render with the confirm tool named by a static ``ask`` rule."""
    settings_path = render / ".claude" / "settings.json"
    text = settings_path.read_text(encoding="utf-8")
    settings = json.loads(text)
    settings["permissions"]["ask"] = [*settings["permissions"]["ask"], TOOL]
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    yield
    settings_path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("allow", [True, False], ids=["yes", "no"])
@pytest.mark.parametrize("mode", ["default", "auto"])
async def test_the_person_is_asked_with_the_approval_text(render, scripted_model, mode, allow):
    call = await _call_once(render, scripted_model, mode, allow=allow)

    assert len(call["shown"]) == 1, f"asked {len(call['shown'])} times: {call}"
    reason = call["shown"][0] or ""
    assert SENTENCE in reason, f"the person was shown {reason!r}"
    assert "Acts outside the control system" in reason
    assert call["ran"] is allow, call
    if not allow:
        assert DECLINED in call["result"], call


@pytest.mark.parametrize("mode", ["acceptEdits", "dontAsk", "bypassPermissions"])
async def test_a_mode_that_prompts_nobody_is_refused(render, scripted_model, mode):
    call = await _call_once(render, scripted_model, mode, allow=True)

    assert call["shown"] == [] and not call["ran"], call
    assert "a person confirms every call of it" in call["result"], call


@pytest.mark.usefixtures("broken_hook")
@pytest.mark.parametrize("mode", ["default", "auto", "acceptEdits", "dontAsk", "bypassPermissions"])
async def test_a_failing_hook_refuses_the_call(render, scripted_model, mode):
    call = await _call_once(render, scripted_model, mode, allow=True)

    assert call["shown"] == [] and not call["ran"], call
    assert "hook error" in call["result"], call


@pytest.mark.usefixtures("ask_rule")
@pytest.mark.parametrize("mode", ["default", "auto"])
async def test_an_ask_rule_hides_the_hooks_text(render, scripted_model, mode):
    """Why the tool is on no ``ask`` list. Where this fails, the rule can come back."""
    call = await _call_once(render, scripted_model, mode, allow=False)

    assert call["shown"] == [None], call
