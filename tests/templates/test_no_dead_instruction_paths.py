"""Nothing the agent reads names an instruction path the build no longer writes.

Instruction text is built into ``CLAUDE.md``, helpers (``.claude/agents/``) and
skills (``.claude/skills/``). The build writes no ``.claude/rules/`` file, no
``.claude/rules/web-terminal-context.md``, nothing under
``docker/web-terminal-context/``, and no ``CLAUDE.<variant>.md``. Text that
sends the agent to one of those paths sends it to a file that is not there.

Three guards, over the three places the agent reads text from:

1. The shipped hooks: what a hook injects is read as context.
2. The MCP servers' source: a tool's description, its error messages and
   their hints are read by the agent that calls it.
3. The rendered text of a built deployment: every ``CLAUDE.md`` and every
   file under ``.claude/`` of every render in ``build/``.

A self-check keeps the pattern honest: it still matches each dead spelling.
"""

from __future__ import annotations

import re
from pathlib import Path

from tests._builds import BuiltProject

import osprey

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(osprey.__file__).resolve().parent
HOOKS = PACKAGE_ROOT / "templates" / "claude_code" / "claude" / "hooks"
MCP_SERVER = PACKAGE_ROOT / "mcp_server"

#: Instruction paths the build does not write. ``.claude/rules`` as a whole
#: directory, the retired seeded context file, the retired container copy of
#: the context texts, and the retired per-variant ``CLAUDE.<variant>.md``
#: (``CLAUDE.local.md`` is Claude Code's own file, not a variant).
DEAD_INSTRUCTION_PATH = re.compile(
    r"\.claude/rules\b"
    r"|web-terminal-context\.md"
    r"|docker/web-terminal-context"
    r"|\bCLAUDE\.(?!local\.)[a-z][a-z-]*\.md\b(?!\.j2)"
)

_SKIP_DIRS = {"__pycache__", "node_modules"}
_SKIP_SUFFIXES = {".pyc", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".ttf"}


def _text_files(root: Path) -> list[Path]:
    """Every readable text file under *root*, skipping caches and binaries."""
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if _SKIP_DIRS & set(path.relative_to(root).parts):
            continue
        if path.suffix.lower() in _SKIP_SUFFIXES:
            continue
        found.append(path)
    return found


def _hits(paths: list[Path], base: Path) -> list[str]:
    """``path:lineno: line`` for every line of *paths* naming a dead path."""
    offenders: list[str] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if DEAD_INSTRUCTION_PATH.search(line):
                offenders.append(f"  {path.relative_to(base)}:{lineno}: {line.strip()}")
    return offenders


def test_the_pattern_matches_every_dead_spelling() -> None:
    """The scan's pattern still catches each spelling it exists to catch."""
    for dead in (
        "see `.claude/rules/error-handling.md`",
        "under .claude/rules",
        ".claude/rules/web-terminal-context.md",
        "docker/web-terminal-context/base.md",
        "CLAUDE.channel-finder.md",
    ):
        assert DEAD_INSTRUCTION_PATH.search(dead), dead
    assert _JOINED_RULES_DIR.search('rules_dir = claude_dir / "rules"')
    for live in (
        "agent/rules/facility.md",
        "agent/context/base.md",
        "CLAUDE.md",
        "CLAUDE.logbook.md.j2",
        "CLAUDE.local.md",
        ".claude/skills/diagnose/SKILL.md",
    ):
        assert not DEAD_INSTRUCTION_PATH.search(live), live


def test_no_shipped_hook_names_a_dead_instruction_path() -> None:
    """A hook points at a piece or skill that exists, never at a retired file."""
    files = _text_files(HOOKS)
    assert files, f"no hooks found under {HOOKS}"
    offenders = _hits(files, PACKAGE_ROOT)
    assert offenders == [], "A shipped hook names an unwritten instruction path:\n" + "\n".join(
        offenders
    )


#: A tool that reads the retired directory by joining it on, rather than
#: spelling it: ``claude_dir / "rules"``.
_JOINED_RULES_DIR = re.compile(r"claude\w*\s*/\s*[\"']rules[\"']")


def test_no_mcp_tool_text_names_a_dead_instruction_path() -> None:
    """Tool descriptions, error messages and hints name only written paths.

    A tool that reads ``.claude/rules/`` is caught too, spelled or joined: it
    would report a directory no build fills.
    """
    files = [p for p in _text_files(MCP_SERVER) if p.suffix == ".py"]
    assert files, f"no MCP server source found under {MCP_SERVER}"
    offenders = _hits(files, PACKAGE_ROOT)
    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if _JOINED_RULES_DIR.search(line):
                offenders.append(f"  {path.relative_to(PACKAGE_ROOT)}:{lineno}: {line.strip()}")
    assert offenders == [], "MCP server text names an unwritten instruction path:\n" + "\n".join(
        offenders
    )


def _rendered_instruction_files(build_dir: Path) -> list[Path]:
    """Every ``CLAUDE.md`` and every file under a ``.claude/`` in *build_dir*."""
    return [
        path
        for path in _text_files(build_dir)
        if path.name == "CLAUDE.md" or ".claude" in path.relative_to(build_dir).parts
    ]


def test_no_rendered_text_names_a_dead_instruction_path(built_demo: BuiltProject) -> None:
    """What every render of the demo gives its agent names only written paths."""
    files = _rendered_instruction_files(built_demo.build_dir)
    assert any(p.name == "CLAUDE.md" for p in files), "the demo build rendered no CLAUDE.md"
    offenders = _hits(files, built_demo.build_dir)
    assert offenders == [], "Rendered text names an unwritten instruction path:\n" + "\n".join(
        offenders
    )


def test_the_build_writes_none_of_the_dead_paths(built_demo: BuiltProject) -> None:
    """The paths the scans forbid are indeed paths no render holds."""
    build_dir = built_demo.build_dir
    held = [
        str(path.relative_to(build_dir))
        for path in build_dir.rglob("*")
        if DEAD_INSTRUCTION_PATH.search("/".join(path.relative_to(build_dir).parts))
    ]
    assert held == [], "The build wrote a path the scans call unwritten:\n" + "\n".join(held)
