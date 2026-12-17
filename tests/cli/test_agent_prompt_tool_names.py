"""Subagent prompts name the tools they tell the agent to call the way its tool list does.

A subagent's tool list spells every tool in full (``mcp__<server>__<tool>``).
When the prompt body tells it to call ``submit_response`` bare, right after a
list of one server's tools, a model fills in that server's prefix and calls a
tool that does not exist. And a prompt that tells the agent to call a tool its
list does not grant sends it to a refusal.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import osprey

AGENTS_DIR = Path(osprey.__file__).parent / "templates/claude_code/claude/agents"
SUBMIT = "mcp__osprey_workspace__submit_response"
FACILITY = "mcp__osprey_workspace__facility_description"

AGENT_FILES = sorted(AGENTS_DIR.glob("*.md.j2"))


def _tools_line(text: str) -> str:
    match = re.search(r"^tools:(.*)$", text, re.MULTILINE)
    return match.group(1) if match else ""


def _body(text: str) -> str:
    """The prompt after its frontmatter, with any shared includes it pulls in."""
    body = text.split("\n---\n", 1)[-1]
    for include in re.findall(r'{%\s*include\s+"([^"]+)"', body):
        name = include.rsplit("/", 1)[-1]
        shared = AGENTS_DIR / "_shared" / name
        if shared.is_file():
            body += shared.read_text(encoding="utf-8")
    return body


@pytest.mark.parametrize("path", AGENT_FILES, ids=lambda p: p.name)
def test_submit_response_is_named_in_full(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if SUBMIT not in _tools_line(text):
        pytest.skip("this agent does not submit a response")
    bare = re.findall(r"`submit_response(?:\(\))?`", _body(text))
    assert not bare, f"{path.name} names submit_response without its server ({SUBMIT})"


@pytest.mark.parametrize("path", AGENT_FILES, ids=lambda p: p.name)
def test_facility_description_is_granted_where_the_prompt_asks_for_it(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if not re.search(r"[Cc]all `(?:mcp__osprey_workspace__)?facility_description", _body(text)):
        pytest.skip("this prompt does not ask for the facility description")
    assert FACILITY in _tools_line(text), (
        f"{path.name} tells the agent to call facility_description but its tools omit {FACILITY}"
    )
