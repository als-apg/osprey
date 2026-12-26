"""Every artifact-filing subagent hands back a pointer, not a copy.

A subagent that calls ``submit_response`` has two outputs: the artifact, which
is durable and is what the gallery and downstream tools read, and the text it
returns to the parent session, which is transient context. When the return
text repeats the artifact body, the parent sees no reason to focus the
artifact and re-narrates the tables into chat instead — the user gets the
answer twice in the transcript and never in the gallery. The channel finder
always carried an explicit closing contract; the other agents ended on
``**Results** (artifact_id: 5): ...``, and a small model fills that ellipsis
with the whole artifact.

Two claims, rendered on ``demo`` in the graph paradigm so every
agent template is exercised:

1. **Every agent whose frontmatter carries ``submit_response`` ships the shared
   hand-back section**, and none ships the open-ended ellipsis.
2. **The orchestrator's artifacts skill tells it what to do with a hand-back**:
   focus the artifact and relay the headline, read it only when the next step
   needs the detail.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from osprey.cli.templates.manager import TemplateManager
from osprey.mcp_server.dispatch_worker.agent_surfaces import parse_project_agents
from tests._preset_data import create_project_as_built

_SUBMIT_RESPONSE = "mcp__osprey_workspace__submit_response"
_OPEN_ENDED_ELLIPSIS = re.compile(r"\(artifact_id: \d+\): \.\.\.")
#: The id-line label each agent hands back; the channel finder keeps the
#: ``**Channels found**`` list its report-format tests already pin.
_LABELS = {"channel-finder": "Channels found"}


@pytest.fixture(scope="module")
def rendered_project(tmp_path_factory) -> Path:
    return create_project_as_built(
        TemplateManager(),
        facility_views=True,
        project_name="handback-contract",
        output_dir=tmp_path_factory.mktemp("render"),
        data_bundle="demo",
        context={"channel_finder_mode": "graph"},
    )


def _artifacts_skill(project_dir: Path) -> str:
    """The main session's on-demand artifact guidance, as rendered."""
    return (project_dir / ".claude" / "skills" / "artifacts" / "SKILL.md").read_text(
        encoding="utf-8"
    )


def _submitting_agents(project_dir: Path) -> dict[str, str]:
    """Rendered prompt text of every agent whose tool surface carries ``submit_response``.

    Agent names come from the frontmatter the dispatch worker parses — the same
    rule that decides what is delegable — and equal the file stems on this render.
    """
    return {
        name: (project_dir / ".claude" / "agents" / f"{name}.md").read_text(encoding="utf-8")
        for name, tools in parse_project_agents(project_dir).items()
        if tools and _SUBMIT_RESPONSE in tools
    }


def test_fixture_renders_the_whole_roster(rendered_project):
    """Precondition: the agents under test are actually on this render."""
    names = set(_submitting_agents(rendered_project))
    assert {
        "channel-finder",
        "facility-knowledge-graph",
        "facility-knowledge",
        "logbook-search",
        "logbook-deep-research",
        "pyat-specialist",
    } <= names, names


def test_every_submitting_agent_ships_the_handback_section(rendered_project):
    for name, text in _submitting_agents(rendered_project).items():
        assert "## Handing Back" in text, f"{name}: no hand-back section"
        assert f"**{_LABELS.get(name, 'Results')}** (artifact_id: <id>)" in text, (
            f"{name}: the id line is not spelled out with its label"
        )
        assert "artifact_read" in text, f"{name}: must say the parent reads the artifact itself"
        assert not _OPEN_ENDED_ELLIPSIS.search(text), (
            f"{name}: the open-ended '(artifact_id: N): ...' invites echoing the artifact body"
        )


def test_a_handback_names_what_only_the_artifact_answers(rendered_project):
    """The parent sees the reply, not the artifact.

    A helper that files part of the answer and does not say so leaves the parent
    to report that part as missing from the source.
    """
    for name, text in _submitting_agents(rendered_project).items():
        handback = " ".join(text.split("## Handing Back", 1)[1].split())
        assert "a part of the question that only the artifact answers" in handback, name


def test_orchestrator_focuses_a_handed_back_artifact(rendered_project):
    rule = _artifacts_skill(rendered_project)
    assert "## Subagent Hand-Backs" in rule
    tail = rule.split("## Subagent Hand-Backs", 1)[1]
    assert "artifact_focus" in tail
    assert "artifact_read" in tail


def test_orchestrator_relays_the_handed_back_identifiers_in_full(rendered_project):
    rule = _artifacts_skill(rendered_project)
    tail = " ".join(rule.split("## Subagent Hand-Backs", 1)[1].split("\n## ", 1)[0].split())

    assert "relay the headline and the identifiers the hand-back lists" in tail
    assert "Write each identifier out in full, one per line" in tail
    assert "a range or a pattern" in tail


def test_orchestrator_reads_the_artifact_before_calling_a_fact_missing(rendered_project):
    """A hand-back is a pointer: a fact it leaves in the artifact is read there, not re-asked."""
    rule = _artifacts_skill(rendered_project)
    tail = " ".join(rule.split("## Subagent Hand-Backs", 1)[1].split("\n## ", 1)[0].split())

    assert "read the artifact with `artifact_read(artifact_id)` before you answer" in tail
    assert "quote the rows that answer the question" in tail
    assert "while an artifact you have not read holds it" in tail
    assert "only when the next step needs" not in tail


def test_orchestrator_delegates_the_operators_question(rendered_project):
    """A delegation carries the operator's question, not only the parent's next sub-step.

    Handed only a sub-step (a time window, a list of addresses), a subagent that
    finds the answer to the question itself reports it as a side note to the
    sub-step, and the parent drops it.
    """
    brief = (rendered_project / "CLAUDE.md").read_text(encoding="utf-8")
    agents = " ".join(brief.split("## Agents", 1)[1].split("\n## ", 1)[0].split())

    assert "with the operator's question in their words" in agents


def test_orchestrator_keeps_a_handed_back_answer(rendered_project):
    """A hand-back that answers the operator's question reaches the reply, with its source.

    What the parent measures itself stands beside that answer, never in its place.
    The rule governs every hand-back, so it is read at start, not in a skill the
    parent opens on demand, and it is said once.
    """
    brief = " ".join((rendered_project / "CLAUDE.md").read_text(encoding="utf-8").split())
    skill = " ".join(_artifacts_skill(rendered_project).split())

    assert brief.count("When a hand-back answers the operator's question") == 1
    assert "beside it, not in its place" in brief
    assert "answers the operator's question" not in skill


def test_diagnose_reads_every_session_and_the_cited_artifacts(rendered_project):
    skill = (rendered_project / ".claude" / "skills" / "diagnose" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    state = skill.split("### 2c. Workspace State", 1)[1].split("###", 1)[0]
    assert 'artifact_list(scope="all")' in state
    assert "artifact_read(artifact_id)" in state
    assert "different agent" not in state


def test_reuse_first_lists_this_conversation_and_widens_on_request(rendered_project):
    rule = _artifacts_skill(rendered_project)
    reuse = rule.split("## Reuse First", 1)[1].split("##", 1)[0]
    assert "`artifact_list()`" in reuse
    assert 'scope="all"' in reuse
    assert "`artifact_read`" in reuse, "a dispatched run reads the ids it was given"
    assert "`artifact_delete_all`" in reuse
    assert "[Gallery Focus]" in rule
