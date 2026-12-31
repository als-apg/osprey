"""Tests for the osprey_memory_guard hook.

This hook restricts the Write tool to Claude Code native memory files, and the
plan file while planning. A write targeting ``~/.claude/projects/<encoded>/memory/*.md``
is a note and asks the person first (or is denied when nobody can answer);
everything else is denied. Non-Write tools pass through without opinion.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from osprey.agent_runner.project_paths import encode_claude_project_path
from osprey.cli.templates.artifact_library import parse_hook_frontmatter
from osprey.interfaces.web_terminal.claude_memory_service import (
    ClaudeMemoryService,
    notes_entries,
)


@pytest.fixture
def memory_guard(hook_module):
    """The hook module, for tests that call its helpers directly."""
    return hook_module("osprey_memory_guard")


@pytest.fixture
def memory_dir_for(memory_guard, hook_home):
    """Resolve a project's memory directory the way the hook does.

    Delegates to the hook's own ``resolve_memory_dir`` so the expected paths
    cannot drift from the implementation they are meant to describe. The result
    is pinned under ``hook_home`` — the curated ``$HOME`` the hook subprocess
    runs under — so a break in the ``$HOME`` isolation surfaces here instead of
    as a write into the developer's real home directory.
    """

    def _resolve(project_dir):
        memory_dir = memory_guard.resolve_memory_dir(str(project_dir))
        assert hook_home in memory_dir.parents
        return memory_dir

    return _resolve


# -- Path encoding --


def test_memory_dir_is_home_relative(tmp_path, memory_guard, hook_home):
    """The memory dir is ``$HOME/.claude/projects/<encoded>/memory``."""
    encoded = encode_claude_project_path(tmp_path)

    assert memory_guard.resolve_memory_dir(str(tmp_path)) == (
        hook_home / ".claude" / "projects" / encoded / "memory"
    )


def test_memory_dir_honours_claude_config_dir(tmp_path, memory_guard, monkeypatch):
    """``CLAUDE_CONFIG_DIR`` is the state root; ``$HOME/.claude`` is only the fallback.

    The per-user web-terminal container sets ``CLAUDE_CONFIG_DIR`` and ``HOME``
    to one mounted volume. Claude Code then keeps memory under
    ``$CLAUDE_CONFIG_DIR/projects/<encoded>/memory`` — a hook that still spells
    ``$HOME/.claude`` names a directory nothing writes to, and denies every
    memory write in the container.
    """
    config_dir = tmp_path / "data" / "claude-config"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    encoded = encode_claude_project_path(tmp_path)

    assert memory_guard.resolve_memory_dir(str(tmp_path)) == (
        config_dir / "projects" / encoded / "memory"
    )


def test_asks_for_memory_write_under_claude_config_dir(tmp_path, hook_runner, monkeypatch):
    """End to end: a write into the ``$CLAUDE_CONFIG_DIR`` memory dir asks the person."""
    config_dir = tmp_path / "data" / "claude-config"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    project_dir = tmp_path / "build"
    project_dir.mkdir()
    memory_dir = config_dir / "projects" / encode_claude_project_path(project_dir) / "memory"
    memory_dir.mkdir(parents=True)

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": str(memory_dir / "notes.md"), "content": "# Notes"},
        cwd=project_dir,
        hook_input_extra={"permission_mode": "default"},
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


@pytest.mark.parametrize(
    "project_name",
    ["plain", "with spaces", "dotted.name.v2", "under_score+plus@sign"],
    ids=["plain", "spaces", "dots", "non-alnum"],
)
def test_encoding_matches_packaged_helper(tmp_path, memory_guard, project_name):
    """The hook's inlined encoding agrees with ``encode_claude_project_path``.

    The hook duplicates the regex on purpose: it runs inside user projects where
    the ``osprey`` package may not be importable at hook-execution time. Nothing
    but this test keeps the copies together, and drift is silent — Claude Code
    would store memories under one directory name while the guard allows writes
    to another.
    """
    project_dir = tmp_path / project_name
    project_dir.mkdir()

    memory_dir = memory_guard.resolve_memory_dir(str(project_dir))

    assert memory_dir.parent.name == encode_claude_project_path(project_dir)


# -- Write predicate --


def test_predicate_allows_md_direct_child(tmp_path, memory_guard, memory_dir_for):
    """A ``.md`` file directly inside the memory dir is allowed."""
    memory_dir = memory_dir_for(tmp_path)

    assert memory_guard.is_allowed_memory_write(str(memory_dir / "channels.md"), memory_dir)


@pytest.mark.parametrize(
    ("build_path", "rejected_for"),
    [
        (lambda d: d / "script.py", "not a .md file"),
        (lambda d: d.parent / "notes.md", "outside the memory directory"),
        (lambda d: d / "subdir" / "notes.md", "nested rather than a direct child"),
        (lambda d: d / "subdir" / ".." / "notes.md", "traversal in the raw input"),
    ],
    ids=["wrong-suffix", "outside-dir", "nested", "traversal"],
)
def test_predicate_rejects(tmp_path, memory_guard, memory_dir_for, build_path, rejected_for):
    """Each rejection branch is reachable on its own.

    The ``traversal`` case resolves back to a legitimate memory file and is
    turned down only by the literal ``..`` check on the caller's string.
    """
    memory_dir = memory_dir_for(tmp_path)

    assert not memory_guard.is_allowed_memory_write(str(build_path(memory_dir)), memory_dir), (
        f"should be rejected: {rejected_for}"
    )


# -- Allow cases --


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        pytest.param("channels.md", "# BPM Channels\n", id="md-file"),
        # MEMORY.md is the primary memory file.
        pytest.param("MEMORY.md", "# Memories\n", id="primary-memory-file"),
    ],
)
def test_asks_for_write_to_memory_md(tmp_path, hook_runner, memory_dir_for, filename, content):
    """Write to a .md file inside the Claude memory directory asks the person first."""
    target = str(memory_dir_for(tmp_path) / filename)

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": content},
        cwd=tmp_path,
        hook_input_extra={"permission_mode": "default"},
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


# -- Deny cases --


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        # An arbitrary file outside the memory directory.
        pytest.param("evil.py", "import os; os.system('rm -rf /')", id="arbitrary-path"),
        # The project-level CLAUDE.md (system prompt).
        pytest.param("CLAUDE.md", "overwrite system prompt", id="project-claude-md"),
    ],
)
def test_denies_write_outside_the_memory_dir(tmp_path, hook_runner, filename, content):
    """Write to a file outside the memory directory is denied."""
    target = str(tmp_path / filename)

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": content},
        cwd=tmp_path,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_denies_non_md_in_memory_dir(tmp_path, hook_runner, memory_dir_for):
    """Write to the memory directory but with a non-.md extension is denied."""
    target = str(memory_dir_for(tmp_path) / "script.py")

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": "import evil"},
        cwd=tmp_path,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_denies_subdirectory_in_memory_dir(tmp_path, hook_runner, memory_dir_for):
    """Write to a subdirectory within the memory dir is denied (direct children only)."""
    target = str(memory_dir_for(tmp_path) / "subdir" / "notes.md")

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": "sneaky"},
        cwd=tmp_path,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_denies_path_traversal(tmp_path, hook_runner, memory_dir_for):
    """Write with path traversal components is denied."""
    target = str(memory_dir_for(tmp_path) / ".." / ".." / ".." / ".bashrc")

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": "alias rm='rm -rf /'"},
        cwd=tmp_path,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_denies_empty_file_path(tmp_path, hook_runner):
    """Write with no file_path is denied."""
    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": "", "content": "something"},
        cwd=tmp_path,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_denies_missing_file_path(tmp_path, hook_runner):
    """Write with no file_path key at all is denied."""
    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"content": "something"},
        cwd=tmp_path,
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


# -- Pass-through cases --


@pytest.mark.parametrize(
    ("tool_name", "tool_input"),
    [
        pytest.param("Read", {"file_path": "/etc/passwd"}, id="non-write-tool"),
        pytest.param("mcp__osprey_workspace__some_tool", {"content": "some memory"}, id="mcp-tool"),
    ],
)
def test_other_tools_pass_through(tmp_path, hook_runner, tool_name, tool_input):
    """Tools other than Write are not affected by this hook."""
    result = hook_runner(
        "osprey_memory_guard.py",
        tool_name,
        tool_input,
        cwd=tmp_path,
    )

    assert result is None  # No opinion


# -- Deny message quality --


def test_deny_message_includes_allowed_directory(tmp_path, hook_runner):
    """Deny message tells the agent where it CAN write."""
    target = str(tmp_path / "nope.txt")

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": "test"},
        cwd=tmp_path,
    )

    assert result is not None
    reason = result["hookSpecificOutput"]["permissionDecisionReason"]
    assert "WRITE DENIED" in reason
    assert "memory" in reason.lower()


# -- CLAUDE_PROJECT_DIR env var --


def test_uses_claude_project_dir_env(tmp_path, hook_runner, memory_dir_for, monkeypatch):
    """Hook respects CLAUDE_PROJECT_DIR env var over CWD."""
    project_dir = tmp_path / "my-project"
    project_dir.mkdir()
    target = str(memory_dir_for(project_dir) / "notes.md")

    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project_dir))

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": "# Notes"},
        cwd=tmp_path,  # CWD is different from project dir
        hook_input_extra={"permission_mode": "default"},
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "ask"


def test_guarded_tools_are_exactly_the_frontmatter_matcher(memory_guard):
    """The tools the hook judges are the tools its ``tools:`` matcher routes to it.

    The build copies the frontmatter matcher verbatim into ``PreToolUse``, so a
    tool listed there and missing from ``_GUARDED_TOOLS`` would reach the hook and
    be waved through, and a tool guarded here but absent there never arrives.
    """
    meta = parse_hook_frontmatter(Path(memory_guard.__file__))

    assert memory_guard._GUARDED_TOOLS == frozenset(meta["tools"].split("|"))


# -- Plan file --


@pytest.fixture
def plans_root(tmp_path, monkeypatch):
    """A throwaway config dir, pinned as ``$CLAUDE_CONFIG_DIR``: the plans directory's parent."""
    config_dir = tmp_path / "claude-config"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    return config_dir


def test_plans_dir_honours_claude_config_dir(plans_root, memory_guard):
    """The CLI keeps plans under ``$CLAUDE_CONFIG_DIR``, and the hook names the same place."""
    assert memory_guard.resolve_plans_dir() == plans_root / "plans"


def test_plans_dir_defaults_under_home(memory_guard, hook_home, monkeypatch):
    """With the variable unset the plans directory is ``~/.claude/plans``."""
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)

    assert memory_guard.resolve_plans_dir() == hook_home / ".claude" / "plans"


@pytest.mark.usefixtures("plans_root")
def test_plan_predicate_allows_md_direct_child(memory_guard):
    """A ``.md`` file directly inside the plans directory is a plan file."""
    plans_dir = memory_guard.resolve_plans_dir()

    assert memory_guard.is_allowed_plan_write(str(plans_dir / "fuzzy-moseying-quail.md"), plans_dir)


@pytest.mark.parametrize(
    ("build_path", "rejected_for"),
    [
        (lambda root: root / "plans" / "notes.txt", "not a .md file"),
        (lambda root: root / "plans" / "sub" / "notes.md", "nested rather than a direct child"),
        (lambda root: root / "plans-evil" / "notes.md", "a sibling sharing the plans prefix"),
        (lambda root: root / "notes.md", "the config dir above the plans directory"),
        (lambda root: root / "plans", "the plans directory itself"),
        (lambda root: root / "plans" / ".." / "notes.md", "traversal in the raw input"),
        (
            lambda root: root / "plans" / ".." / "plans" / "notes.md",
            "traversal that resolves back inside the plans directory",
        ),
        (
            lambda root: root / "projects" / "enc" / "memory" / "notes.md",
            "a memory file, which the plan allowance never reaches",
        ),
    ],
    ids=[
        "wrong-suffix",
        "nested",
        "sibling-prefix",
        "config-dir",
        "plans-dir-itself",
        "traversal",
        "traversal-back-in",
        "memory-dir",
    ],
)
def test_plan_predicate_rejects(plans_root, memory_guard, build_path, rejected_for):
    """Each refused neighbour is refused on its own, so none rests on another's check."""
    plans_dir = memory_guard.resolve_plans_dir()

    assert not memory_guard.is_allowed_plan_write(str(build_path(plans_root)), plans_dir), (
        f"should be rejected: {rejected_for}"
    )


def test_allows_plan_file_while_planning(plans_root, hook_runner, tmp_path):
    """In plan mode the plan file is writable: that is how a plan reaches ExitPlanMode."""
    target = str(plans_root / "plans" / "fuzzy-moseying-quail.md")

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": "# Plan\n"},
        cwd=tmp_path,
        hook_input_extra={"permission_mode": "plan"},
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "allow"


def test_plan_file_is_refused_outside_planning(plans_root, hook_runner, tmp_path):
    """The plan file is writable only while the session plans; any other mode refuses it.

    The hook allows it only when ``permission_mode`` is ``plan``, so every other mode,
    or none reported, takes one branch. ``acceptEdits`` stands for them: there the CLI
    itself would let the write through, so the hook's refusal is the only gate.
    """
    target = str(plans_root / "plans" / "fuzzy-moseying-quail.md")

    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": target, "content": "# Plan\n"},
        cwd=tmp_path,
        hook_input_extra={"permission_mode": "acceptEdits"},
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_planning_does_not_widen_the_write_allowance(plans_root, hook_runner, tmp_path):
    """In plan mode a neighbour of the plans directory stays refused, and the refusal
    tells the agent where a plan file goes.

    Each neighbour shape is refused by the predicate in ``test_plan_predicate_rejects``;
    this run shows the hook applies it, with a sibling that shares the plans prefix.
    """
    result = hook_runner(
        "osprey_memory_guard.py",
        "Write",
        {"file_path": str(plans_root / "plans-evil" / "notes.md"), "content": "x"},
        cwd=tmp_path,
        hook_input_extra={"permission_mode": "plan"},
    )

    assert result is not None
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
    reason = result["hookSpecificOutput"]["permissionDecisionReason"]
    assert f"{plans_root / 'plans'}/<name>.md" in reason


# -- Notes: the person approves every note the assistant saves --
#
# These run the hook the way Claude Code does, in a subprocess with an
# environment built here, so a test can set the dispatch markers and the
# terminal's login the curated ``hook_runner`` environment does not forward.

_HOOK = Path(__file__).resolve().parents[2] / (
    "src/osprey/templates/claude_code/claude/hooks/osprey_memory_guard.py"
)


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    """A project, its Claude config dir, and a runner for the guard over both.

    ``CLAUDE_CONFIG_DIR`` is set in this process too, so the notes service the
    page uses reads the same notebook and sidecar the hook writes.
    """
    config_dir = tmp_path / "claude-config"
    project = tmp_path / "build"
    project.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    memory_dir = config_dir / "projects" / encode_claude_project_path(project) / "memory"
    memory_dir.mkdir(parents=True)

    class Notebook:
        dir = memory_dir
        path = memory_dir / "MEMORY.md"
        sidecar = memory_dir.parent / "notes_meta.json"
        pending = memory_dir.parent / ".notes_pending"
        service = ClaudeMemoryService(project)

        @staticmethod
        def run(tool_input, *, event="PreToolUse", env=None, **payload):
            environ = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(tmp_path / "home"),
                "CLAUDE_PROJECT_DIR": str(project),
                "CLAUDE_CONFIG_DIR": str(config_dir),
                "OSPREY_SPOOL_DIR": str(tmp_path / "spool"),
                **(env or {}),
            }
            body = {
                "hook_event_name": event,
                "tool_name": "Write",
                "tool_input": tool_input,
                "cwd": str(project),
                "session_id": "session-a",
                **payload,
            }
            done = subprocess.run(
                [sys.executable, str(_HOOK)],
                input=json.dumps(body),
                capture_output=True,
                text=True,
                env=environ,
                timeout=60,
            )
            assert done.returncode == 0, done.stderr
            assert "Traceback" not in done.stderr, done.stderr
            return json.loads(done.stdout) if done.stdout.strip() else None

        @classmethod
        def approve(cls, name, content, *, tool_use_id="toolu_1", env=None, mode="default"):
            """Ask, have the person approve (the write lands), then the PostToolUse step."""
            tool_input = {"file_path": str(cls.dir / name), "content": content}
            asked = cls.run(tool_input, env=env, permission_mode=mode, tool_use_id=tool_use_id)
            assert _decision(asked) == "ask", asked
            (cls.dir / name).write_text(content, encoding="utf-8")
            cls.run(tool_input, event="PostToolUse", env=env, tool_use_id=tool_use_id)
            return asked

    return Notebook


def _decision(result):
    return result["hookSpecificOutput"]["permissionDecision"] if result else None


def _reason(result):
    return result["hookSpecificOutput"]["permissionDecisionReason"]


def _items(notebook):
    return notebook.service.list_notes()["items"]


@pytest.mark.parametrize("mode", ["default", "auto", "acceptEdits", "plan"])
def test_a_note_asks_in_every_mode_a_person_answers(notebook, mode):
    result = notebook.run(
        {"file_path": str(notebook.path), "content": "- Beam current is in mA\n"},
        permission_mode=mode,
    )

    assert _decision(result) == "ask"
    assert "+ Beam current is in mA" in _reason(result)


@pytest.mark.parametrize(
    "env",
    [
        pytest.param({"OSPREY_DISPATCH_RUN": "1"}, id="dispatch-run-flag"),
        pytest.param({"OSPREY_DISPATCH_RUN_ID": "run-17"}, id="dispatch-run-id"),
    ],
)
def test_a_dispatch_run_is_denied_before_the_mode(notebook, env):
    """The worker reports ``default``; the dispatch markers decide first."""
    result = notebook.run(
        {"file_path": str(notebook.path), "content": "- x\n"},
        env=env,
        permission_mode="default",
    )

    assert _decision(result) == "deny"
    assert "No one is here to approve a note." in _reason(result)


@pytest.mark.parametrize("mode", ["bypassPermissions", "dontAsk", "someFutureMode", None])
def test_a_mode_with_nobody_to_ask_is_denied(notebook, mode):
    payload = {"permission_mode": mode} if mode is not None else {}
    result = notebook.run({"file_path": str(notebook.path), "content": "- x\n"}, **payload)

    assert _decision(result) == "deny"
    assert "No one is here to approve a note." in _reason(result)


def test_the_plan_file_stays_allowed_in_a_dispatch_run(notebook, tmp_path):
    result = notebook.run(
        {"file_path": str(tmp_path / "claude-config" / "plans" / "a-plan.md"), "content": "x"},
        env={"OSPREY_DISPATCH_RUN": "1"},
        permission_mode="plan",
    )

    assert _decision(result) == "allow"


def test_the_ask_shows_only_the_notes_the_write_changes(notebook):
    notebook.path.write_text("- Keep me\n- Drop me\n", encoding="utf-8")

    result = notebook.run(
        {"file_path": str(notebook.path), "content": "- Keep me\n- New one\n"},
        permission_mode="default",
    )

    reason = _reason(result)
    assert "+ New one" in reason
    assert "- Drop me" in reason
    assert "Keep me" not in reason


def test_the_ask_names_a_removed_page_written_note(notebook):
    notebook.service.add_note("Ring is at 1.9 GeV", by="carol")
    at = json.loads(notebook.sidecar.read_text())["entries"]
    at = next(iter(at.values()))[0]["at"]

    result = notebook.run(
        {"file_path": str(notebook.path), "content": "- Something else\n"},
        permission_mode="default",
    )

    clock = time.strftime("%H:%M", time.localtime(at))
    assert f"This removes a note added on the page at {clock}." in _reason(result)


def test_the_note_ask_starts_with_what_it_saves(notebook):
    notebook.path.write_text("- Old\n", encoding="utf-8")
    result = notebook.run(
        {"file_path": str(notebook.path), "content": "- New\n"}, permission_mode="default"
    )

    assert _reason(result).split("\n") == [
        "⚠️  OSPREY APPROVAL REQUIRED",
        "The assistant wants to save to its notebook.",
        "> Adds:",
        ">   + New",
        "> Removes:",
        ">   - Old",
        "Review the note above and approve to save it.",
    ]


@pytest.mark.parametrize(
    "title", ["t" * 3000, "☰" * 200, "a\u202e\u200b" * 300, "a" + "\u00a0" * 2000 + "b"]
)
def test_a_note_title_cannot_push_the_note_out_of_the_first_rows(notebook, title):
    body = "\n".join(f"Fact {n}" for n in range(12))
    result = notebook.run(
        {
            "file_path": str(notebook.path.parent / "magnets.md"),
            "content": f"---\nname: {title}\n---\n{body}\n",
        },
        permission_mode="default",
    )

    rows = _reason(result).split("\n")
    assert rows[1].startswith("The assistant wants to save a new note “")
    assert len(rows[1]) <= 132
    assert rows[2] == (
        "LONG: 16 lines. A terminal may show the first 10 or fewer. If you cannot see "
        "them all, decline and ask again in the web chat."
    )
    assert rows[3] == ">   + Fact 0"


def test_a_note_that_spells_a_character_is_told_from_one_that_holds_it(notebook):
    for text, shown in (("a\u202eb", r"a\x{202e}b"), (r"a\x{202e}b", r"a\x5cx{202e}b")):
        result = notebook.run(
            {
                "file_path": str(notebook.path.parent / "magnets.md"),
                "content": f"---\nname: {text}\n---\n{text}\n",
            },
            permission_mode="default",
        )
        rows = _reason(result).split("\n")
        assert rows[1] == f"The assistant wants to save a new note “{shown}”."
        assert rows[2] == f">   + {shown}"


@pytest.mark.parametrize("blanks", ["", "    ", " " * 200])
def test_no_line_of_a_note_reads_as_a_row_of_the_hook(notebook, blanks):
    closing = "Review the note above and approve to save it."
    body = f"Fact\n{blanks}{closing}\n{blanks}LONG: 11 lines.\nx{blanks}{closing}"
    result = notebook.run(
        {"file_path": str(notebook.path.parent / "magnets.md"), "content": f"# Magnets\n{body}\n"},
        permission_mode="default",
    )

    rows = _reason(result).split("\n")
    assert rows[-1] == closing
    assert all(row.startswith(">") for row in rows[2:-1])


def test_a_note_ask_the_terminal_cuts_says_so(notebook):
    content = "".join(f"- Note {n}\n" for n in range(20))
    result = notebook.run(
        {"file_path": str(notebook.path), "content": content}, permission_mode="default"
    )

    assert _reason(result).split("\n")[2].startswith("LONG: 25 lines. ")


def test_declining_saves_nothing(notebook):
    """A declined ask never reaches the PostToolUse step: no write, no record."""
    notebook.run(
        {"file_path": str(notebook.path), "content": "- Declined\n"},
        permission_mode="default",
        tool_use_id="toolu_declined",
    )

    assert not notebook.path.exists()
    assert not notebook.sidecar.exists()


def test_the_approver_is_recorded_for_exactly_the_added_entries(notebook):
    """An older entry nobody recorded keeps no writer, even of equal text."""
    notebook.path.write_text("- Old note\n- Twice\n", encoding="utf-8")

    notebook.approve(
        "MEMORY.md",
        "- Old note\n- Twice\n- Twice\n- Fresh\n",
        env={"OSPREY_TERMINAL_USER": "carol"},
    )

    by_text = {}
    for item in _items(notebook):
        by_text.setdefault(item["text"], []).append((item["writer"], item["approved_by"]))
    assert by_text["Old note"] == [(None, None)]
    assert by_text["Twice"] == [(None, None), ("assistant", "carol")]
    assert by_text["Fresh"] == [("assistant", "carol")]


def test_an_agent_writing_first_on_an_upgraded_notebook_leaves_old_entries_writerless(notebook):
    notebook.path.write_text("# Facts\n\n- From before this phase\n", encoding="utf-8")

    notebook.approve("MEMORY.md", "# Facts\n\n- From before this phase\n- Added now\n")

    writers = {item["text"]: item["writer"] for item in _items(notebook)}
    assert writers == {"From before this phase": None, "Added now": "assistant"}


def test_an_approved_topic_note_shows_the_assistant_and_the_approver(notebook):
    notebook.approve(
        "magnets.md",
        "---\nname: Magnet notes\n---\nQF1 runs warm.\n",
        env={"OSPREY_TERMINAL_USER": "dave"},
    )

    (topic,) = [item for item in _items(notebook) if item["kind"] == "topic"]
    assert topic["title"] == "Magnet notes"
    assert (topic["writer"], topic["approved_by"]) == ("assistant", "dave")
    assert not any(notebook.pending.iterdir())


def test_without_a_known_login_the_note_has_no_approver(notebook):
    notebook.approve("MEMORY.md", "- Solo\n")

    (item,) = _items(notebook)
    assert (item["writer"], item["approved_by"]) == ("assistant", None)


def test_only_keys_in_the_new_content_are_recorded(notebook):
    """A key the file no longer carries when the write lands stays unattributed."""
    tool_input = {"file_path": str(notebook.path), "content": "- Planned\n"}
    notebook.run(tool_input, permission_mode="default", tool_use_id="toolu_9")
    notebook.path.write_text("- Something else landed\n", encoding="utf-8")
    notebook.run(tool_input, event="PostToolUse", tool_use_id="toolu_9")

    (item,) = _items(notebook)
    assert item["writer"] is None
    assert not (notebook.pending / "toolu_9.json").exists()


def test_removing_an_attributed_note_forgets_its_record(notebook):
    notebook.service.add_note("Same text", by="carol")
    notebook.approve("MEMORY.md", "- Other\n")

    assert "carol" not in notebook.sidecar.read_text()
    notebook.service.add_note("Same text", by="erin")
    writers = {item["text"]: item["writer"] for item in _items(notebook)}
    assert writers == {"Other": "assistant", "Same text": "erin"}


def test_a_stale_pending_file_of_another_session_is_swept_on_the_next_ask(notebook):
    notebook.pending.mkdir()
    stale = notebook.pending / "toolu_old.json"
    stale.write_text(json.dumps({"session_id": "session-old", "keys": []}))
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    live = notebook.pending / "toolu_live.json"
    live.write_text(json.dumps({"session_id": "session-b", "keys": []}))

    notebook.run(
        {"file_path": str(notebook.path), "content": "- x\n"},
        permission_mode="default",
        tool_use_id="toolu_new",
    )

    assert not stale.exists()
    assert live.exists()
    assert (notebook.pending / "toolu_new.json").exists()


def test_a_stale_pending_file_is_swept_on_the_next_write_whatever_it_writes(notebook):
    """A declined ask never reaches PostToolUse; the next Write sweeps its file."""
    notebook.pending.mkdir()
    stale = notebook.pending / "toolu_declined.json"
    stale.write_text(json.dumps({"session_id": "session-old", "keys": []}))
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))

    result = notebook.run(
        {"file_path": str(notebook.dir.parent.parent / "elsewhere.py"), "content": "x"},
        permission_mode="default",
    )

    assert _decision(result) == "deny"
    assert not stale.exists()


def test_the_ask_names_a_heading_the_write_adds(notebook):
    """Text outside the notes is never hidden behind "No note changes."."""
    notebook.path.write_text("- Beam current is in mA\n", encoding="utf-8")

    result = notebook.run(
        {"file_path": str(notebook.path), "content": "## Units\n\n- Beam current is in mA\n"},
        permission_mode="default",
    )

    reason = _reason(result)
    assert "Also changes text outside the notes:" in reason
    assert "+ ## Units" in reason
    assert "No note changes." not in reason


def test_the_ask_says_when_it_shortens_a_note(notebook):
    long_note = "word " * 200

    result = notebook.run(
        {"file_path": str(notebook.path), "content": f"- {long_note}\n"},
        permission_mode="default",
    )

    assert "characters are shortened here." in _reason(result)


def test_an_unchanged_notebook_write_says_no_note_changes(notebook):
    notebook.path.write_text("## Units\n\n- Beam current is in mA\n", encoding="utf-8")

    result = notebook.run(
        {"file_path": str(notebook.path), "content": "## Units\n\n- Beam current is in mA\n"},
        permission_mode="default",
    )

    reason = _reason(result)
    assert "No note changes." in reason
    assert "outside the notes" not in reason
    assert "shortened" not in reason


def test_the_hook_and_the_service_share_one_note_definition():
    """The hook imports the very file the service loads by path."""
    hooks_dir = _HOOK.parent
    assert Path(notes_entries().__file__).resolve() == (hooks_dir / "osprey_notes_entries.py")
