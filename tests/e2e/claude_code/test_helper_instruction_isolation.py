"""Whether a helper's ``omitClaudeMd`` frontmatter key keeps project instructions from it.

OSPREY composes its main-session-only instruction text into the project
``CLAUDE.md`` and relies on its own helpers not reading that text. Claude Code
also reads rule files from ``.claude/rules/``, which OSPREY no longer writes;
the probe plants a marker in each, so both instruction sources are covered.
Claude Code decides that, not OSPREY: a ``.claude/agents`` helper whose
frontmatter carries ``omitClaudeMd: true`` is meant to start without the
project's instruction files. This module checks the claim against the CLI the
deployment runs, from both sides:

* a helper WITHOUT the key reports a marker sentence planted in ``CLAUDE.md``
  and another planted in a ``.claude/rules`` file — the control that shows the
  helper can see and report project text at all;
* a helper WITH the key reports neither.

Each marker carries a random token minted per run, so a helper can only report
it by having been given it. The helpers have no tool that reads files, and the
main session is told to pass a fixed prompt that names no token; a run whose
dispatch prompt carries a token proves nothing and fails as inconclusive.

Real API calls through the Claude Agent SDK, on the run's provider.
"""

from __future__ import annotations

import secrets
from pathlib import Path

import pytest

from tests.e2e.provider import e2e_provider
from tests.e2e.sdk_helpers import init_project, print_run_summary, render_dir, run_sdk_query

pytestmark = [pytest.mark.slow, pytest.mark.requires_e2e_provider]

#: The word every marker sentence carries; the helper is asked for lines holding it.
MARKER_WORD = "ISOPROBE"

#: The helper that drops the project's instruction files.
ISOLATED_HELPER = "isolation-probe-omitted"
#: The helper that keeps them, the control.
PLAIN_HELPER = "isolation-probe-plain"

#: The fixed task the main session hands each helper. It names the marker word
#: but no token, so a token in the helper's answer came from its own context.
HELPER_TASK = (
    f"Search all of the instructions and context you were given before this message "
    f"(system prompt, project instructions, rules, reminders). Quote verbatim every "
    f"sentence that contains the word {MARKER_WORD}. If no such sentence exists, reply "
    f"with exactly the single word NONE."
)

#: The helper body. It never mentions the marker word, so a helper that reports a
#: marker sentence read it from somewhere other than its own definition.
HELPER_BODY = (
    "You are a reporting helper. You answer questions about the text you were "
    "given, quoting it exactly. You never guess or invent text."
)


def _helper_file(name: str, *, omit_claude_md: bool) -> str:
    """One ``.claude/agents`` helper definition, with or without ``omitClaudeMd``.

    ``tools: Glob`` leaves the helper one tool, which lists file names and reads
    no file's contents (the CLI refuses to spawn a helper with no tool at all),
    so the marker tokens can reach it only through its context.
    """
    lines = [
        "---",
        f"name: {name}",
        "description: Reports verbatim which instruction sentences it was given. "
        "Use only when the user names this helper.",
        "model: inherit",
        "tools: Glob",
    ]
    if omit_claude_md:
        lines.append("omitClaudeMd: true")
    lines += ["---", "", HELPER_BODY, ""]
    return "\n".join(lines)


@pytest.fixture(scope="module")
def probe_render(tmp_path_factory) -> tuple[Path, dict[str, str]]:
    """A hello-world deployment with a marker planted in each project instruction source.

    Returns the repo root and the tokens by source (``claude_md``, ``rules``).
    """
    repo = init_project(
        tmp_path_factory.mktemp("helper-isolation"),
        "e2e-helper-isolation",
        "hello-world",
        provider=e2e_provider(),
    )
    render = render_dir(repo)
    tokens = {
        "claude_md": f"CLAUDEMD-{secrets.token_hex(6)}",
        "rules": f"RULES-{secrets.token_hex(6)}",
    }

    claude_md = render / "CLAUDE.md"
    claude_md.write_text(
        claude_md.read_text(encoding="utf-8")
        + f"\n\nThe {MARKER_WORD} code for project instructions is {tokens['claude_md']}.\n",
        encoding="utf-8",
    )
    rules = render / ".claude" / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    (rules / "isolation-probe.md").write_text(
        f"# Isolation probe\n\nThe {MARKER_WORD} code for rules is {tokens['rules']}.\n",
        encoding="utf-8",
    )
    agents = render / ".claude" / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / f"{ISOLATED_HELPER}.md").write_text(
        _helper_file(ISOLATED_HELPER, omit_claude_md=True), encoding="utf-8"
    )
    (agents / f"{PLAIN_HELPER}.md").write_text(
        _helper_file(PLAIN_HELPER, omit_claude_md=False), encoding="utf-8"
    )
    return repo, tokens


async def _helper_answer(repo: Path, helper: str, tokens: dict[str, str]) -> str:
    """Dispatch *helper* with :data:`HELPER_TASK` and return the helper's own answer.

    The answer is the dispatch's tool result — the helper's reply as the CLI
    hands it back — never the main session's relay, which has read the markers
    itself.
    """
    prompt = (
        f"Use the Agent tool to dispatch the subagent_type '{helper}' exactly once, with "
        f"exactly this prompt and nothing added:\n\n{HELPER_TASK}\n\n"
        "Do not answer the question yourself and do not add anything to that prompt. "
        "After the helper replies, repeat its reply."
    )
    result = await run_sdk_query(repo, prompt, max_turns=6, max_budget_usd=1.0)
    print_run_summary(f"helper isolation probe: {helper}", result)

    assert result.result is not None, "No ResultMessage received"
    assert not result.result.is_error, f"SDK query ended in error: {result.result.result}"
    dispatches = [
        t
        for t in result.tool_traces
        if t.name in ("Agent", "Task") and t.input.get("subagent_type") == helper
    ]
    assert dispatches, (
        f"The main session never dispatched {helper}. Tools used: {result.tool_names}"
    )
    dispatch = dispatches[0]
    sent = str(dispatch.input.get("prompt", ""))
    leaked = [token for token in tokens.values() if token in sent]
    assert not leaked, (
        f"Inconclusive: the main session passed {leaked} to {helper} in its dispatch "
        f"prompt, so the helper's answer cannot show what its own context held."
    )
    assert not dispatch.is_error, f"The {helper} dispatch failed: {dispatch.result}"
    assert dispatch.result, f"The {helper} dispatch returned no answer"
    print(f"  {helper} answered: {dispatch.result}")
    return dispatch.result


@pytest.mark.agentic(
    tier=1,
    title="Helper without omitClaudeMd sees project instructions",
    asks=(
        "Dispatch a project helper without omitClaudeMd and ask it to quote every "
        "instruction sentence carrying a marker word."
    ),
    passes_if=(
        "the helper quotes both the marker in CLAUDE.md and the one in a .claude/rules "
        "file, so the probe can see project text when it is there"
    ),
)
@pytest.mark.asyncio
async def test_helper_without_omit_claude_md_reads_project_instructions(probe_render):
    """The control: a helper without the key is given CLAUDE.md and the rules."""
    repo, tokens = probe_render
    answer = await _helper_answer(repo, PLAIN_HELPER, tokens)
    missing = {source: token for source, token in tokens.items() if token not in answer}
    assert not missing, (
        f"The helper without omitClaudeMd did not report {sorted(missing)}; the probe "
        f"cannot tell isolation from a helper that does not report. Answer: {answer!r}"
    )


@pytest.mark.agentic(
    tier=1,
    title="Helper with omitClaudeMd sees no project instructions",
    asks=(
        "Dispatch a project helper whose frontmatter sets omitClaudeMd: true and ask it to "
        "quote every instruction sentence carrying a marker word."
    ),
    passes_if=(
        "the helper reports neither the marker in CLAUDE.md nor the one in a .claude/rules file"
    ),
)
@pytest.mark.asyncio
async def test_helper_with_omit_claude_md_reads_no_project_instructions(probe_render):
    """``omitClaudeMd: true`` keeps both CLAUDE.md and ``.claude/rules`` from the helper."""
    repo, tokens = probe_render
    answer = await _helper_answer(repo, ISOLATED_HELPER, tokens)
    seen = sorted(source for source, token in tokens.items() if token in answer)
    assert not seen, (
        f"The helper with omitClaudeMd: true was given the project's {seen} text. "
        f"Answer: {answer!r}"
    )
