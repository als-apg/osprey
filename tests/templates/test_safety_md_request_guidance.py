"""``safety.md`` tells the agent when to offer a request, where it has the tool.

The workspace server registers ``request_file`` only where the render offers
it (:func:`osprey.registry.mcp.request_tool_offered`). The rule reads the same
context key, so an agent is told about the tool exactly where it has it: with
the tool and no guidance it sends a person to "whoever maintains the limits
file", and with guidance and no tool it offers something it cannot do.
"""

from __future__ import annotations

import pytest

from osprey.cli.templates.manager import TemplateManager
from osprey.mcp_server.workspace.tools.request_file import (
    AGENT_KINDS,
    ATTEMPTED_VALUE_FACT,
    TOOL_NAME,
)
from osprey.registry.mcp import REQUEST_TOOL_KEY

HEADING = "## What Only a Deployment Admin Can Change"


def _render(**ctx) -> str:
    template = TemplateManager().jinja_env.get_template("claude_code/claude/rules/safety.md.j2")
    return template.render(**ctx)


def test_the_guidance_is_rendered_where_the_tool_is_offered():
    rule = _render(**{REQUEST_TOOL_KEY: True})
    assert HEADING in rule
    section = rule.split(HEADING, 1)[1].split("\n## ", 1)[0]
    assert f"`{TOOL_NAME}`" in section
    # The block is seen before a write is tried as often as after one.
    assert "No refused write is needed first" in section
    # Filing waits for the person; a request is never a route around a refusal.
    assert "only after the user says yes" in section
    assert "the refusal stands" in section


@pytest.mark.parametrize("ctx", [{}, {REQUEST_TOOL_KEY: False}], ids=["no-key", "not-offered"])
def test_the_guidance_is_absent_where_the_tool_is_not_offered(ctx):
    rule = _render(**ctx)
    assert HEADING not in rule
    assert TOOL_NAME not in rule


def test_every_kind_the_guidance_names_is_one_the_agent_may_file():
    section = _render(**{REQUEST_TOOL_KEY: True}).split(HEADING, 1)[1].split("\n## ", 1)[0]
    for kind in ("machine_data", "access", "environment", "problem"):
        assert f"`{kind}`" in section
        assert kind in AGENT_KINDS


def test_a_limit_request_names_the_channel_and_the_asked_value_as_the_tool_requires():
    """The rule names the two facts ``request_file`` requires for a limit request."""
    section = " ".join(
        _render(**{REQUEST_TOOL_KEY: True}).split(HEADING, 1)[1].split("\n## ", 1)[0].split()
    )
    assert "pass the channel as `subject_key`" in section
    assert f"the fact `{ATTEMPTED_VALUE_FACT}`, a number" in section


def test_the_rule_is_unchanged_around_the_guidance():
    """The section adds itself and moves nothing else."""
    with_tool = _render(**{REQUEST_TOOL_KEY: True})
    before, rest = with_tool.split(HEADING, 1)
    after = "## Data Integrity" + rest.split("## Data Integrity", 1)[1]
    assert (before + after).split() == _render().split()


def _section() -> str:
    rule = _render(**{REQUEST_TOOL_KEY: True})
    return " ".join(rule.split(HEADING, 1)[1].split("\n## ", 1)[0].split())


def test_the_guidance_says_what_closes_a_request():
    """A start closes a limit request with channel and value; a receiver closes the rest."""
    section = _section()
    assert "A limit request needs the channel and the value" in section
    assert "a start that admits the value closes the request on its own" in section
    assert "stays open until a deployment admin closes it with a note" in section
    assert "says what was filed and what closes it" in section


def test_write_access_is_asked_for_by_its_subject_alone():
    """The rule names the request the tool files for write access, and nothing else in it."""
    section = _section()
    assert "you cannot write on this login" in section
    assert "kind `access`, `subject_key` `write_access`, no facts and no title" in section
    assert "no channel, value or tier goes in the request" in section
    assert '"This login cannot write."' in section


def test_the_guidance_names_no_internal_word_for_the_user():
    """The rule forbids internal words and does not teach them itself."""
    section = _section()
    assert "never name a tool id, a refusal code, a tier word" in section
    assert "do not put them in a request's text either" in section
    for internal in (
        "checkable",
        "tier_never",
        "mcp__",
        "control context",
        "readwrite",
        "tier never",
    ):
        assert internal not in section


@pytest.mark.parametrize(
    "retired",
    ["until an admin answers", "accept", "answers", "decide", "waiting", "mark live", "is live"],
)
def test_the_guidance_uses_no_retired_request_words(retired):
    assert retired not in _section().lower()
