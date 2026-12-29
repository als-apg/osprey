"""Tests for the osprey_edit_guard hook.

The hook gates the ``Edit`` tool in a render whose profile lifts it. It refuses
every path Claude Code reads its configuration from and every path the python
executor refuses executed code, and has no opinion on the rest. Unlike its
siblings it fails closed: an edit it cannot place is refused.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from osprey.cli.templates.artifact_library import parse_hook_frontmatter
from osprey.mcp_server.python_executor.executor import (
    resolve_permitted_roots,
    resolve_protected_roots,
)
from tests.hooks.conftest import HOOKS_DIR, hook_audit_records

HOOK = "osprey_edit_guard.py"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A deployment repo: profile, source zone, render, state zone, agent data."""
    root = (tmp_path / "repo").resolve()
    for directory in (
        "build/.claude/hooks",
        "build/.claude/rules",
        "tiers",
        "agent/hooks",
        "var/agent_data/artifacts",
        "var/spool",
        "named",
    ):
        (root / directory).mkdir(parents=True)
    (root / "profile.yml").write_text("name: t\n", encoding="utf-8")
    (root / "build/.claude/settings.json").write_text("{}", encoding="utf-8")
    (root / "build/config.yml").write_text(
        yaml.safe_dump({"project_root": str(root), "protected_paths": ["named"]}),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def edit(hook_runner, repo: Path):
    """Run the hook on one ``Edit`` of *file_path*; the decision, or ``None``."""

    def run(file_path, **extra):
        result = hook_runner(
            HOOK,
            "Edit",
            {"file_path": str(file_path), "old_string": "a", "new_string": "b"},
            config_path=repo / "build/config.yml",
            cwd=repo / "build",
            hook_input_extra=extra or None,
        )
        if result is None:
            return None
        return result["hookSpecificOutput"]

    return run


def _denied(output) -> str:
    assert output is not None, "the hook gave no opinion"
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"
    return output["permissionDecisionReason"]


# -- Wiring -------------------------------------------------------------------


def test_the_frontmatter_wires_the_hook_on_edit_alone() -> None:
    meta = parse_hook_frontmatter(HOOKS_DIR / HOOK)

    assert meta is not None
    assert meta["event"] == "PreToolUse"
    assert meta["tools"] == "Edit"
    assert meta["safety_layer"] == 0


@pytest.mark.parametrize("tool", ["Write", "NotebookEdit", "Read", "mcp__controls__channel_write"])
def test_another_tool_gets_no_opinion(hook_runner, repo: Path, tool: str) -> None:
    result = hook_runner(
        HOOK,
        tool,
        {"file_path": str(repo / "build/.claude/settings.json")},
        cwd=repo / "build",
    )

    assert result is None


# -- What Claude Code reads its configuration from ---------------------------------


@pytest.mark.parametrize(
    "relative",
    [
        "build/.claude/settings.json",
        "build/.claude/settings.local.json",
        "build/.claude/hooks/osprey_approval.py",
        "build/.claude/hooks/hook_config.json",
        "build/.claude/rules/facility.md",
        "build/.claude/skills/new/SKILL.md",
        "build/.claude/agents/new.md",
        "build/.claude/commands/new.md",
        "build/.claude/statusline.py",
        "build/.mcp.json",
        "build/CLAUDE.md",
        "build/CLAUDE.local.md",
        # A nested directory Claude Code loads on demand, inside the writable zone.
        "var/agent_data/work/.claude/skills/new/SKILL.md",
        "var/agent_data/work/CLAUDE.md",
        "var/agent_data/.mcp.json",
    ],
)
def test_claude_code_configuration_is_refused(edit, repo: Path, relative: str) -> None:
    assert "Edit may not modify" in _denied(edit(repo / relative))


def test_the_home_configuration_is_refused(edit, hook_home: Path) -> None:
    _denied(edit(hook_home / ".claude" / "settings.json"))
    _denied(edit(hook_home / ".claude.json"))
    _denied(edit("~/.claude/projects/x/memory/note.md"))


def test_a_relocated_config_dir_is_refused(edit, tmp_path: Path, monkeypatch) -> None:
    """``CLAUDE_CONFIG_DIR`` carries no ``.claude`` component, so it is named."""
    config_dir = tmp_path / "volume" / "claude-config"
    config_dir.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))

    assert "configuration directory" in _denied(edit(config_dir / "settings.json"))
    assert edit(tmp_path / "volume" / "notes.txt") is None


# -- What executed code may not write ----------------------------------------------


@pytest.mark.parametrize(
    "relative",
    [
        "build/config.yml",
        "build/data/channels.json",
        "profile.yml",
        "tiers/readonly.yml",
        "agent/hooks/facility_gate.py",
        # Where an earlier release kept sources; `osprey upgrade` carries them on.
        "rules/safety.md",
        "hooks/facility_gate.py",
        "data/facility/limits.yaml",
        "services/site_api/docker-compose.yml",
        "personas/readonly.yml",  # retired-spelling
        "var/spool/alice/segment.open",
        "var/agent_record/store.db",
        "var/state/session_holds/k/record.json",
        "var/runtime/live_curve/server.key",
        # Named by the rendered ``protected_paths``.
        "named/plan.py",
        # The write switch, inside the otherwise writable agent-data root.
        "var/agent_data/control_target/alice/record.json",
        ".env",
        ".env.shared",
        "var/agent_data/.env.local",
    ],
)
def test_a_protected_deployment_path_is_refused(edit, repo: Path, relative: str) -> None:
    _denied(edit(repo / relative))


def test_every_root_the_executor_protects_is_refused(edit, repo: Path, monkeypatch) -> None:
    """The hook and the executor answer from one list, so neither can lag the other."""
    monkeypatch.setenv("OSPREY_CONFIG", str(repo / "build/config.yml"))
    config = yaml.safe_load((repo / "build/config.yml").read_text(encoding="utf-8"))
    permitted = resolve_permitted_roots(repo, config)
    protected = resolve_protected_roots(repo, entries=["named"], permitted_roots=permitted)

    assert repo / "named" in protected
    for root in protected:
        _denied(edit(root / "file.txt"))


@pytest.mark.parametrize(
    "relative",
    ["var/agent_data/notes.md", "var/agent_data/artifacts/plot.py", "var/agent_data/new/a/b.txt"],
)
def test_the_agent_data_root_gets_no_opinion(edit, repo: Path, relative: str) -> None:
    assert edit(repo / relative) is None


def test_a_path_outside_the_deployment_gets_no_opinion(edit, tmp_path: Path) -> None:
    assert edit(tmp_path / "elsewhere" / "notes.txt") is None


def test_the_stamped_agent_data_root_protects_its_store(edit, tmp_path: Path, monkeypatch) -> None:
    stamped = tmp_path / "volume" / "agent_data"
    monkeypatch.setenv("OSPREY_AGENT_DATA_ROOT", str(stamped))

    assert "write switch" in _denied(edit(stamped / "control_target" / "a" / "record.json"))


def test_a_flat_project_protects_its_own_config(hook_runner, tmp_path: Path) -> None:
    """With no profile above it, the project directory's config is still refused."""
    project = (tmp_path / "flat").resolve()
    project.mkdir()
    (project / "config.yml").write_text("project_name: flat\n", encoding="utf-8")

    def run(path):
        return hook_runner(HOOK, "Edit", {"file_path": str(path)}, cwd=project)

    assert run(project / "config.yml") is not None
    assert run(project / ".claude" / "settings.json") is not None
    assert run(project / "var/agent_data/notes.md") is None


# -- Path tricks ---------------------------------------------------------------------


def test_a_relative_path_is_anchored_on_the_working_directory(edit) -> None:
    _denied(edit("config.yml"))
    _denied(edit(".claude/settings.json"))
    _denied(edit("../profile.yml"))
    assert edit("../var/agent_data/notes.md") is None


def test_parent_components_are_collapsed(edit, repo: Path) -> None:
    _denied(edit(repo / "var/agent_data/../../build/config.yml"))
    _denied(edit(repo / "var/agent_data/a/../../../profile.yml"))
    _denied(edit(f"{repo}/var/agent_data/./..//spool/x"))


def test_a_link_in_the_writable_zone_to_a_protected_file_is_refused(edit, repo: Path) -> None:
    link = repo / "var/agent_data/innocent.txt"
    link.symlink_to(repo / "build/config.yml")

    _denied(edit(link))


def test_a_linked_directory_into_the_render_is_refused(edit, repo: Path) -> None:
    link = repo / "var/agent_data/shortcut"
    link.symlink_to(repo / "build/.claude", target_is_directory=True)

    _denied(edit(link / "settings.json"))
    _denied(edit(link / "not-yet-there.json"))


@pytest.mark.parametrize(
    "relative",
    [
        "tiers/new-login.yml",
        "tiers/new/dir/login.yml",
        "apps/new-app/app.yml",
        "build/new.json",
        "var/archive/2026/day.jsonl",
        "named/new/plan.py",
    ],
)
def test_a_file_that_does_not_exist_yet_in_a_protected_root_is_refused(
    edit, repo: Path, relative: str
) -> None:
    """Creating a file is the write to refuse; the root need not exist either."""
    target = repo / relative
    assert not target.exists()

    assert "is protected" in _denied(edit(target))
    assert not target.exists()


@pytest.mark.parametrize("tail", ["readonly.yml", "new-login.yml", "new/dir/login.yml"])
def test_a_parent_directory_linked_into_a_protected_root_is_refused(
    edit, repo: Path, tail: str
) -> None:
    """The link sits in the writable zone and carries no protected name, so
    only following it places the edit, whether or not the target exists."""
    (repo / "tiers/readonly.yml").write_text("name: readonly\n", encoding="utf-8")
    link = repo / "var/agent_data/work"
    link.symlink_to(repo / "tiers", target_is_directory=True)

    assert "is protected" in _denied(edit(link / tail))
    # The same edit beside the link, where nothing is protected, gets no opinion.
    assert edit(repo / "var/agent_data/elsewhere" / tail) is None


def test_a_dangling_link_into_a_protected_root_is_refused(edit, repo: Path) -> None:
    """A link whose target is not there yet is followed all the same."""
    link = repo / "var/agent_data/later.yml"
    link.symlink_to(repo / "apps" / "not-there" / "app.yml")

    assert "is protected" in _denied(edit(link))


def test_a_protected_name_that_is_itself_a_link_is_refused(
    edit, repo: Path, tmp_path: Path
) -> None:
    """The name Claude Code reads is protected wherever the link behind it points."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "target.json").write_text("{}", encoding="utf-8")
    (repo / "build/.mcp.json").symlink_to(elsewhere / "target.json")

    _denied(edit(repo / "build/.mcp.json"))


def test_a_linked_repo_root_is_refused_under_both_names(edit, repo: Path, tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)

    _denied(edit(alias / "tiers" / "readonly.yml"))
    _denied(edit(alias / "build" / "config.yml"))
    assert edit(alias / "var/agent_data/notes.md") is None


@pytest.mark.parametrize(
    "relative",
    [
        "build/.CLAUDE/Settings.json",
        "build/.Mcp.Json",
        "build/Config.yml",
        "BUILD/config.yml",
        "Profile.YML",
        "TIERS/readonly.yml",
        ".ENV",
        "var/agent_data/Control_Target/a/record.json",
        # The same name, decomposed: one file on a normalising filesystem.
        "build/.claude/résumé.md",
    ],
)
def test_case_and_unicode_variants_are_refused(edit, repo: Path, relative: str) -> None:
    _denied(edit(repo / relative))


def test_a_home_relative_path_is_expanded(edit, hook_home: Path) -> None:
    (hook_home / "notes").mkdir(exist_ok=True)

    _denied(edit("~/.claude.json"))
    assert edit("~/notes/a.txt") is None


# -- Failing closed ----------------------------------------------------------------


@pytest.mark.parametrize(
    "stdin",
    ["", "{nope", "[]", "[1,2,3]", '"Edit"', "null"],
    ids=["empty", "invalid-json", "wrong-shape", "wrong-shape-truthy", "string", "null"],
)
def test_an_unreadable_payload_is_refused(hook_runner_raw, tmp_path: Path, stdin: str) -> None:
    returncode, stdout, stderr = hook_runner_raw(
        HOOK, tool_name=None, tool_input=None, cwd=tmp_path, stdin_override=stdin
    )

    assert returncode == 0
    assert '"permissionDecision": "deny"' in stdout
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    "tool_input",
    [None, {}, [], "x", {"file_path": ""}, {"file_path": None}, {"file_path": 7}, {"path": "/a"}],
)
def test_a_call_with_no_usable_path_is_refused(hook_runner, repo: Path, tool_input) -> None:
    result = hook_runner(HOOK, "Edit", tool_input, cwd=repo / "build")

    assert "no file path" in _denied(result["hookSpecificOutput"])


@pytest.mark.parametrize("tool_name", [None, "", 7])
def test_a_payload_naming_no_tool_is_refused(hook_runner, repo: Path, tool_name) -> None:
    result = hook_runner(
        HOOK, tool_name, {"file_path": str(repo / "var/agent_data/a.txt")}, cwd=repo / "build"
    )

    _denied(result["hookSpecificOutput"])


def test_a_path_holding_a_nul_is_refused(edit, repo: Path) -> None:
    assert "NUL" in _denied(edit(f"{repo}/var/agent_data/a\0/../../build/config.yml"))


@pytest.mark.parametrize("cwd", ["", "relative/dir", None, 7])
def test_a_relative_path_with_nothing_to_anchor_it_is_refused(edit, cwd) -> None:
    assert "working directory" in _denied(edit("var/agent_data/notes.md", cwd=cwd))


def test_a_link_loop_is_refused(edit, repo: Path) -> None:
    a, b = repo / "var/agent_data/a", repo / "var/agent_data/b"
    a.symlink_to(b)
    b.symlink_to(a)

    _denied(edit(a / "file.txt"))


@pytest.mark.parametrize(
    "config",
    [
        {"project_root": "ROOT"},
        {"project_root": "ROOT", "protected_paths": "named"},
        {"project_root": "ROOT", "protected_paths": [""]},
    ],
    ids=["absent", "not-a-list", "empty-entry"],
)
def test_a_deployment_without_the_protected_path_list_refuses_every_edit(
    edit, repo: Path, config: dict
) -> None:
    """The executor refuses to run on such a render; the guard refuses to edit."""
    config = {**config, "project_root": str(repo)}
    (repo / "build/config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")

    assert "osprey build" in _denied(edit(repo / "var/agent_data/notes.md"))


def test_an_unparseable_config_refuses_every_edit(edit, repo: Path) -> None:
    (repo / "build/config.yml").write_text("project_root: [unclosed\n", encoding="utf-8")

    _denied(edit(repo / "var/agent_data/notes.md"))


def test_a_framework_that_cannot_be_imported_refuses_every_edit(
    edit, repo: Path, tmp_path: Path, monkeypatch
) -> None:
    """A stand-in ``osprey`` package with no ``utils`` shadows the real one."""
    shadow = tmp_path / "shadow"
    (shadow / "osprey").mkdir(parents=True)
    (shadow / "osprey" / "__init__.py").write_text("", encoding="utf-8")
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(shadow), inherited])))

    assert "cannot be imported" in _denied(edit(repo / "var/agent_data/notes.md"))
    # What needs no framework is still answered for the right reason.
    assert ".claude directory" in _denied(edit(repo / "build/.claude/settings.json"))


# -- The record ----------------------------------------------------------------------


def test_a_refusal_is_put_on_the_agent_record(edit, repo: Path, tmp_path: Path) -> None:
    target = repo / "build/.claude/settings.json"

    _denied(edit(target))

    [record] = hook_audit_records(tmp_path, "hook_edit_guard")
    assert record["decision"] == "refused"
    assert record["subject"] == str(target)
    assert record["reason"] == "protected_path"


def test_no_opinion_records_nothing(edit, repo: Path, tmp_path: Path) -> None:
    assert edit(repo / "var/agent_data/notes.md") is None

    assert hook_audit_records(tmp_path, "hook_edit_guard") == []
