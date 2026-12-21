"""Subagent prompts name the tools they tell the agent to call the way its tool list does.

A subagent's tool list spells every tool in full (``mcp__<server>__<tool>``).
When the prompt body tells it to call ``submit_response`` bare, right after a
list of one server's tools, a model fills in that server's prefix and calls a
tool that does not exist. And a prompt that tells the agent to call a tool its
list does not grant sends it to a refusal.

The prompts are read as the build writes them: each helper's frontmatter with
its body assembled from its pieces and the pieces every reader is given.
"""

from __future__ import annotations

import re

import pytest

from osprey.cli.templates.manager import TemplateManager
from tests._preset_data import create_project_as_built

SUBMIT = "mcp__osprey_workspace__submit_response"
FACILITY = "mcp__osprey_workspace__facility_description"

#: Helpers whose prompts must be on the render, so neither check passes empty.
SUBMITTING = {
    "channel-finder",
    "facility-knowledge-graph",
    "facility-knowledge",
    "logbook-search",
    "logbook-deep-research",
    "pyat-specialist",
}


@pytest.fixture(scope="module")
def helper_prompts(tmp_path_factory) -> dict[str, str]:
    project = create_project_as_built(
        TemplateManager(),
        facility_views=True,
        project_name="tool-names",
        output_dir=tmp_path_factory.mktemp("render"),
        data_bundle="demo",
        context={"channel_finder_mode": "graph"},
    )
    return {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted((project / ".claude" / "agents").glob("*.md"))
    }


def _tools_line(text: str) -> str:
    match = re.search(r"^tools:(.*)$", text, re.MULTILINE)
    return match.group(1) if match else ""


def _body(text: str) -> str:
    """The prompt after its frontmatter."""
    return text.split("\n---\n", 1)[-1]


def test_submit_response_is_named_in_full(helper_prompts: dict[str, str]) -> None:
    submitting = {name for name, text in helper_prompts.items() if SUBMIT in _tools_line(text)}
    assert submitting >= SUBMITTING, sorted(SUBMITTING - submitting)
    for name in sorted(submitting):
        bare = re.findall(r"`submit_response(?:\(\))?`", _body(helper_prompts[name]))
        assert not bare, f"{name} names submit_response without its server ({SUBMIT})"


def test_facility_description_is_granted_where_the_prompt_asks_for_it(
    helper_prompts: dict[str, str],
) -> None:
    asking = {
        name
        for name, text in helper_prompts.items()
        if re.search(r"[Cc]all `(?:mcp__osprey_workspace__)?facility_description", _body(text))
    }
    assert {"logbook-search", "logbook-deep-research"} <= asking, sorted(asking)
    for name in sorted(asking):
        assert FACILITY in _tools_line(helper_prompts[name]), (
            f"{name} tells the agent to call facility_description but its tools omit {FACILITY}"
        )
