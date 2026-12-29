"""Pin how ``safety.md`` item 6 teaches the agent to read a write result.

Item 6 used to prescribe a verification level, and then to describe how the
deployment resolved one. Both are gone. A write now carries a single ``outcome``
word, set by the connector and read by everyone, so the rule has exactly one job
left: make the agent repeat that word and stop there. An agent that narrates a
write the machine never checked as a confirmed one tells an operator the machine
is in a state nobody established.

The other half of what the agent must pass on is the evidence behind the word --
the observed value and the alarm state the result carries -- and, when the result
carries no observed value, item 4 (read back after writing) covers the gap.

One test here is the rules half of a parity pin: the key the ``channel_write``
tool emits and the key this prose tells the agent to read are one string. Its
other half lives beside the tool, in
``tests/mcp_server/test_channel_write_tool.py``.

These tests exercise the real delivery path: ``safety.md`` is the authored
``safety`` piece the build composes into ``CLAUDE.md`` (catalog entry
``rules/safety``), so the assertions run against a scaffolded project's
``CLAUDE.md`` rather than the source file.
"""

import pytest
from tests._preset_data import create_project_as_built

from osprey.cli.templates.manager import TemplateManager

#: Every outcome word a write can carry. The rule lists them so the agent knows
#: the vocabulary is closed -- anything else it is tempted to say is invented.
OUTCOME_WORDS = ("confirmed", "mismatch", "unconfirmed", "unrequested", "refused", "failed")


@pytest.fixture(scope="module")
def rendered_safety_rule(tmp_path_factory) -> str:
    """Scaffold a project and return the safety piece of its ``CLAUDE.md``."""
    manager = TemplateManager()
    project_dir = create_project_as_built(
        manager,
        project_name="safety-verification-guidance",
        output_dir=tmp_path_factory.mktemp("safety-md"),
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
    )
    claude_md = (project_dir / "CLAUDE.md").read_text(encoding="utf-8")
    start = claude_md.find("# Safety Rules\n")
    assert start != -1, "the safety piece did not reach the generated CLAUDE.md"
    end = claude_md.find("\n# ", start + 1)
    return claude_md[start : end if end != -1 else len(claude_md)]


@pytest.fixture(scope="module")
def item_six(rendered_safety_rule: str) -> str:
    """Item 6 of the channel-write list, as one whitespace-normalised string."""
    start = rendered_safety_rule.find("\n6. **")
    assert start != -1, f"item 6 headline not found in: {rendered_safety_rule}"
    end = rendered_safety_rule.find("## Data Integrity")
    assert end != -1, f"'## Data Integrity' section not found in: {rendered_safety_rule}"
    return " ".join(rendered_safety_rule[start:end].split())


def test_retired_write_vocabulary_is_gone(item_six: str) -> None:
    """No level to override, no resolution chain, no state key to read."""
    for retired in ("verification", "level", "readback", "write_state", "callback"):
        assert retired not in item_six.lower(), f"item 6 still names {retired!r}: {item_six}"


def test_rule_names_the_outcome_key_the_tool_emits(item_six: str) -> None:
    """Rules half of the parity pin: one word names the key on both sides.

    The tool half asserts the payload carries the key its constant names; this
    half asserts the prose sends the agent to that same key. Renaming either
    side alone tells the agent to read something the payload does not contain --
    silently, because the tool still returns a valid result.
    """
    from osprey.mcp_server.control_system.tools.channel_write import OUTCOME_KEY

    assert f"`{OUTCOME_KEY}`" in item_six, f"item 6 does not name the emitted key: {item_six}"


def test_rule_lists_every_outcome_word(item_six: str) -> None:
    """The vocabulary is closed, so the rule spells all six words out."""
    for word in OUTCOME_WORDS:
        assert f"`{word}`" in item_six, f"item 6 is missing outcome word {word!r}: {item_six}"


def test_rule_forbids_reporting_anything_stronger(item_six: str) -> None:
    """The one failure mode this rule exists to prevent, named in the headline."""
    assert "and nothing stronger" in item_six
    assert "Never upgrade it" in item_six
    assert "it is not a confirmed write" in item_six


def test_rule_asks_for_the_observed_value_and_alarm_state(item_six: str) -> None:
    """The word alone is not a report -- the evidence travels with it."""
    assert "`observed_value`" in item_six
    assert "alarm state" in item_six


def test_rule_routes_a_value_less_result_to_rule_four(
    rendered_safety_rule: str, item_six: str
) -> None:
    """Item 6 and item 4 agree: read back only when the result has no observed value."""
    assert "If it carries no observed value" in item_six
    assert "read the channel back (rule 4)" in item_six

    start = rendered_safety_rule.find("\n4. **")
    assert start != -1, f"item 4 headline not found in: {rendered_safety_rule}"
    end = rendered_safety_rule.find("\n5. **")
    assert end != -1, f"item 5 headline not found in: {rendered_safety_rule}"
    item4 = rendered_safety_rule[start:end]
    assert "only when the result carries no observed value" in item4


def test_rule_leaves_the_confirm_decision_to_the_deployment(item_six: str) -> None:
    """What survives of "do not override the level": the agent does not decide
    whether a write is checked."""
    assert "the deployment's decision, not yours" in item_six


def test_the_safety_piece_is_always_on_for_everyone_and_short(rendered_safety_rule: str) -> None:
    """The safety rule is read by every session and helper, so it stays near
    its ruled size of about 200 words."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    piece = instruction_pieces().get("safety")
    assert [(r.reader, r.home, r.read) for r in piece.readers] == [
        ("everyone", "claude-md", "always")
    ]
    assert piece.kind == "authored"
    assert piece.condition is None and piece.safety
    assert len(rendered_safety_rule.split()) <= 240


def test_the_safety_piece_keeps_confinement_and_address_provenance(rendered_safety_rule):
    """Reading config or source is banned outright, not only as a workaround, and
    addresses come from the resolvers, the user or the session, never any tool."""
    prose = " ".join(rendered_safety_rule.split())
    assert (
        "Never read configuration, databases or source code for state, mode or "
        "another route, or guess them; tools are the authority." in prose
    )
    assert (
        "Use only addresses from a channel-finding or facility-knowledge tool, the user, "
        "or earlier session context" in prose
    )
