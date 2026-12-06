"""One allow-list for an agent file's frontmatter, whoever writes the file."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from osprey.apps.agents import (
    AGENT_FRONTMATTER_KEYS,
    REFUSED_KEYS,
    agent_frontmatter_refusal,
    is_agent_file,
)

AGENT = ".claude/agents/helper.md"
TEMPLATES = Path(__file__).resolve().parents[2] / "src/osprey/templates/claude_code/claude/agents"


def _agent(**extra: str) -> str:
    lines = ["name: helper", "description: Explains a knob.", "tools: Read"]
    lines += [f"{key}: {value}" for key, value in extra.items()]
    return "---\n" + "\n".join(lines) + "\n---\n\n# Helper\n"


def test_the_list_is_the_app_agent_fields_plus_the_model_line():
    assert AGENT_FRONTMATTER_KEYS == {
        "name",
        "description",
        "summary",
        "tools",
        "disallowedTools",
        "maxTurns",
        "delegation",
        "delegates",
        "model",
    }


@pytest.mark.parametrize("template", sorted(TEMPLATES.glob("*.md.j2")), ids=lambda p: p.name)
def test_every_shipped_agent_stays_inside_the_list(template):
    """The framework's own agents answer to the list they define.

    Read from the template, whose Jinja tags sit inside the frontmatter, so a
    key is any line between the two fences that opens ``<key>:`` (after an
    optional ``{% ... %}`` tag).
    """
    fenced = re.search(
        r"^(?:\{%.*?%\})?---\n(.*?)\n---$", template.read_text(encoding="utf-8"), re.S | re.M
    )
    assert fenced is not None
    frontmatter = fenced.group(1)
    keys = {
        match.group(1)
        for line in frontmatter.splitlines()
        if (match := re.match(r"^(?:\{%.*?%\})?([A-Za-z_]+):", line))
    }
    assert keys and keys <= AGENT_FRONTMATTER_KEYS


@pytest.mark.parametrize(
    "key",
    sorted(
        {*REFUSED_KEYS, "skills", "memory", "isolation", "background", "initialPrompt"} - {"model"}
    ),
)
def test_a_key_that_widens_or_is_undecided_is_refused(key):
    refusal = agent_frontmatter_refusal(AGENT, _agent(**{key: "x"}))

    assert refusal is not None
    assert refusal.startswith(f"Refused: nothing was written to {AGENT}.")
    assert f"remove {key}." in refusal


def test_an_allowed_agent_passes():
    assert agent_frontmatter_refusal(AGENT, _agent(summary="Knob help.", model="haiku")) is None


def test_a_crlf_or_bom_body_is_read_like_any_other():
    text = "﻿" + _agent(hooks="x").replace("\n", "\r\n")
    assert "remove hooks." in agent_frontmatter_refusal(AGENT, text)


def test_frontmatter_that_cannot_be_read_is_refused():
    refusal = agent_frontmatter_refusal(AGENT, "---\nname: [unclosed\n---\n")
    assert refusal is not None and "YAML mapping" in refusal


def test_an_agent_without_frontmatter_is_not_refused():
    """Claude Code skips such a file; there is no key to carry."""
    assert agent_frontmatter_refusal(AGENT, "# Just notes\n") is None


@pytest.mark.parametrize(
    "rel_path",
    [".claude/rules/helper.md", ".claude/agents/sub/helper.md", ".claude/agents/helper.json"],
)
def test_a_path_that_is_not_an_agent_file_is_never_refused(rel_path):
    assert not is_agent_file(rel_path)
    assert agent_frontmatter_refusal(rel_path, _agent(hooks="x")) is None


def test_a_dotted_path_is_still_an_agent_file():
    assert is_agent_file("./.claude/agents/helper.md")
