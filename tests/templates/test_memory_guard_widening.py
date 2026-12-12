"""Coverage for the shipped ``osprey_memory_guard`` hook across every write tool.

Claude Code writes files through ``Write``, ``Edit`` and ``NotebookEdit``.
``Edit`` is denied by the ``DENY_DEFAULTS`` floor, and this guard gates the
other two; a tool the matcher leaves out reaches no hook at all, which a
rendered ``settings.json`` does not show, because it still carries a
``PreToolUse`` rule.

These tests pin the contract at the template level, where both spellings live:

* the ``tools:`` frontmatter names both tools, because that string is
  copied verbatim into the ``PreToolUse`` matcher
  (``osprey.cli.templates.claude_code`` builds the rule from it), so the
  frontmatter *is* the matcher;
* the ``NotebookEdit`` scope agrees with the ``Edit(//<agent_data_root>/<subdir>/**)``
  allow rules ``settings.json.j2`` renders — two independent spellings of one
  policy, which is exactly the pair that silently forks. The rule is spelled
  ``Edit(...)`` because Claude Code checks every file-editing tool, ``NotebookEdit``
  included, against ``Edit(path)`` rules only; a ``NotebookEdit(path)`` rule is
  never consulted and is reported as a misconfiguration at every agent start;
* each tool is actually gated end to end, by running the hook the way Claude
  Code runs it.

The behavioural cases go through a subprocess rather than an in-process import:
the hook's stdin/stdout JSON contract is the thing being checked, and a
subprocess is the only way to exercise it as shipped. ``$HOME`` is redirected at
a temp directory for every run, because the memory branch resolves
``~/.claude/projects/...`` and must never be pointed at the developer's real
home.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOKS_DIR = REPO_ROOT / "src" / "osprey" / "templates" / "claude_code" / "claude" / "hooks"
MEMORY_GUARD = HOOKS_DIR / "osprey_memory_guard.py"
SETTINGS_TEMPLATE = (
    REPO_ROOT / "src" / "osprey" / "templates" / "claude_code" / "claude" / "settings.json.j2"
)

#: Every file-writing tool the permission floor leaves reachable. The guard
#: must have an opinion about each one; a tool missing here is a tool the agent
#: can write through unchallenged.
WRITE_TOOLS = frozenset({"Write", "NotebookEdit"})

#: The agent-data subdirectories ``NotebookEdit`` is scoped to: the artifact
#: tree the gallery serves, and the notebooks tree the Jupyter panel serves.
ARTIFACTS_SUBDIR = "artifacts"
NOTEBOOKS_SUBDIR = "notebooks"
NOTEBOOK_SUBDIRS = frozenset({ARTIFACTS_SUBDIR, NOTEBOOKS_SUBDIR})

#: The template renders one absolute ``Edit(//<root>/<subdir>/**)`` rule per glob
#: of ``agent_output_edit_globs``; the hook declares the same subdirectories as a
#: tuple. The leading quote anchors the tool name so that a ``NotebookEdit(``
#: rule cannot pass as an ``Edit(`` one.
_TEMPLATE_ALLOW_RE = re.compile(
    r"""\{%- for glob in agent_output_edit_globs -%\}\s*"""
    r"""\{%- set _ = allow_entries\.append\('"Edit\(/' ~ glob ~ '\)"'\) -%\}"""
)
#: The rule form Claude Code does not consult for file-editing tools, as the
#: template would render it (quote-anchored, so a comment naming the form is
#: not a rendered rule).
_TEMPLATE_NOTEBOOKEDIT_RULE_RE = re.compile(r'"NotebookEdit\(')
_HOOK_SUBDIRS_RE = re.compile(r"_NOTEBOOK_SUBDIRS = \(([^)]*)\)")


def _template_notebook_subdirs() -> set[str]:
    """Every agent-data subdirectory the rendered ``Edit(...)`` allows name.

    The template renders each glob of ``agent_output_edit_globs`` as an absolute
    ``Edit`` rule, so the subdirectories are read from that function, once the
    template is shown to render exactly those globs.
    """
    from osprey.cli.templates.claude_code import agent_output_edit_globs

    assert _TEMPLATE_ALLOW_RE.search(SETTINGS_TEMPLATE.read_text(encoding="utf-8")), (
        "settings.json.j2 no longer renders agent_output_edit_globs as Edit rules"
    )
    root = Path("/srv/osprey")
    globs = agent_output_edit_globs({"project_root": str(root)}, root)
    return {PurePosixPath(glob).parent.name for glob in globs}


def _hook_notebook_subdirs() -> set[str]:
    """Every agent-data subdirectory the guard scopes ``NotebookEdit`` to."""
    match = _HOOK_SUBDIRS_RE.search(MEMORY_GUARD.read_text(encoding="utf-8"))
    assert match, "the guard no longer declares _NOTEBOOK_SUBDIRS"
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def _frontmatter() -> dict:
    """Parse the YAML frontmatter out of the hook's module docstring."""
    parts = MEMORY_GUARD.read_text(encoding="utf-8").split("---")
    return yaml.safe_load(parts[1])


@pytest.fixture
def hook_home(tmp_path):
    """A throwaway ``$HOME`` the hook subprocess resolves ``~`` against."""
    home = tmp_path / "home"
    home.mkdir()
    return home


@pytest.fixture
def project(tmp_path):
    """A project directory the hook can treat as both render and repo root."""
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    return project_dir


@pytest.fixture
def write_config(project):
    """Write a ``config.yml`` naming the project root and agent-data base dir.

    ``project_root`` is set explicitly so the hook's repo-root resolution stops
    at the config instead of walking out of ``tmp_path`` into whatever
    ``profile.yml`` happens to sit above it.
    """

    def _write(base_dir=None):
        config = {"project_root": str(project)}
        if base_dir is not None:
            config["agent_data"] = {"base_dir": base_dir}
        (project / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")

    return _write


@pytest.fixture
def run_guard(project, hook_home):
    """Run the guard as Claude Code does: JSON on stdin, JSON on stdout.

    The environment is built from scratch rather than inherited so a stray
    ``OSPREY_CONFIG`` in the developer's shell cannot redirect the config the
    hook reads.
    """

    def _run(tool_name, tool_input, env_extra=None, **payload_extra):
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(hook_home),
            "USERPROFILE": str(hook_home),
            "CLAUDE_PROJECT_DIR": str(project),
            **(env_extra or {}),
        }
        payload = json.dumps(
            {
                "tool_name": tool_name,
                "tool_input": tool_input,
                "cwd": str(project),
                **payload_extra,
            }
        )
        completed = subprocess.run(
            [sys.executable, str(MEMORY_GUARD)],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr
        assert "Traceback" not in completed.stderr, completed.stderr
        if not completed.stdout.strip():
            return None
        return json.loads(completed.stdout)

    return _run


def _decision(result):
    """Pull the permission decision out of a hook result, or ``None``."""
    if result is None:
        return None
    return result["hookSpecificOutput"]["permissionDecision"]


def memory_dir_for(hook_home, project):
    """The memory directory the hook computes, rebuilt from its documented rule."""
    encoded = re.sub(r"[^A-Za-z0-9-]", "-", str(project.resolve()))
    return hook_home / ".claude" / "projects" / encoded / "memory"


# -- Frontmatter is the matcher --


def test_frontmatter_declares_every_write_tool():
    """``tools:`` names both write tools.

    The build copies this string into the ``PreToolUse`` matcher verbatim, so a
    tool absent here never reaches the hook — the gap is invisible in the
    rendered settings, which still show a rule.
    """
    declared = {tool.strip() for tool in _frontmatter()["tools"].split("|")}

    assert declared == WRITE_TOOLS


def test_frontmatter_uses_alternation_not_commas():
    """The matcher is a regex, so the tools must be pipe-separated.

    A comma-separated list renders as a literal matcher that matches no tool
    name at all, which would take the guard dark while leaving the rule in
    place.
    """
    assert _frontmatter()["tools"] == "Write|NotebookEdit"


def test_guard_stays_the_outermost_pretooluse_gate():
    """Widening must not disturb the hook's ordering or wiring.

    The guard is a PreToolUse gate first; its PostToolUse step attributes the
    note an approved ask saved, so it is wired under both tool events.
    """
    meta = _frontmatter()

    assert [part.strip() for part in meta["event"].split(",")] == ["PreToolUse", "PostToolUse"]
    assert meta["wiring"] == "standalone"
    assert meta["safety_layer"] == 0


# -- Agreement with the rendered allow rule --


def test_settings_template_scopes_notebookedit_to_the_agent_data_subdirs():
    """``settings.json.j2`` grants file edits under those two trees and no other.

    The hook denies outside the same directories. If an allow rule is ever
    respelled or a third tree added, the hook's scope has to move with it or the
    two halves of one policy disagree.
    """
    assert _template_notebook_subdirs() == NOTEBOOK_SUBDIRS


def test_settings_template_renders_no_notebookedit_path_rules():
    """The allow rules are spelled ``Edit(path)``, never ``NotebookEdit(path)``.

    Claude Code matches every file-editing tool against ``Edit(path)`` rules
    only. A ``NotebookEdit(path)`` rule grants nothing and is reported as a
    misconfiguration at every agent start.
    """
    assert not _TEMPLATE_NOTEBOOKEDIT_RULE_RE.search(SETTINGS_TEMPLATE.read_text(encoding="utf-8"))


def test_hook_scopes_notebookedit_to_the_same_subdirectories():
    """The guard names exactly the subdirectories the allow rules do."""
    assert _hook_notebook_subdirs() == NOTEBOOK_SUBDIRS
    assert _hook_notebook_subdirs() == _template_notebook_subdirs()


# -- NotebookEdit is scoped to the agent-data artifacts and notebooks trees --


@pytest.mark.parametrize("subdir", sorted(NOTEBOOK_SUBDIRS))
def test_notebookedit_inside_an_allowed_subdir_is_allowed(run_guard, project, write_config, subdir):
    """A notebook under either agent-data tree is the agent's own."""
    write_config()
    target = project / "var" / "agent_data" / subdir / "run.ipynb"
    target.parent.mkdir(parents=True)

    result = run_guard("NotebookEdit", {"notebook_path": str(target)})

    assert _decision(result) == "allow"


@pytest.mark.parametrize("subdir", sorted(NOTEBOOK_SUBDIRS))
def test_notebookedit_nested_under_an_allowed_subdir_is_allowed(
    run_guard, project, write_config, subdir
):
    """The allow is recursive — ``<subdir>/**``, not just direct children."""
    write_config()
    target = project / "var" / "agent_data" / subdir / "2026" / "run.ipynb"
    target.parent.mkdir(parents=True)

    result = run_guard("NotebookEdit", {"notebook_path": str(target)})

    assert _decision(result) == "allow"


def test_notebookedit_outside_both_subdirs_is_denied(run_guard, project, write_config):
    """A notebook anywhere else is refused — this is the tool's whole gap."""
    write_config()
    target = project / "escape.ipynb"

    result = run_guard("NotebookEdit", {"notebook_path": str(target)})

    assert _decision(result) == "deny"


def test_notebookedit_into_memory_dir_is_denied(run_guard, project, hook_home, write_config):
    """The two scopes are separate: a notebook may not target the memory dir."""
    write_config()
    target = memory_dir_for(hook_home, project) / "notes.ipynb"

    result = run_guard("NotebookEdit", {"notebook_path": str(target)})

    assert _decision(result) == "deny"


@pytest.mark.parametrize("subdir", sorted(NOTEBOOK_SUBDIRS))
def test_notebookedit_honours_relocated_agent_data_root(run_guard, project, write_config, subdir):
    """An overridden ``agent_data.base_dir`` moves both allowed directories with it.

    ``settings.json.j2`` interpolates the same key into its allow rules, so a
    guard hard-coding the default would refuse the agent its own notebooks on
    any project that relocates the root.
    """
    write_config(base_dir="custom_state/agent_data")
    target = project / "custom_state" / "agent_data" / subdir / "run.ipynb"
    target.parent.mkdir(parents=True)

    result = run_guard("NotebookEdit", {"notebook_path": str(target)})

    assert _decision(result) == "allow"


@pytest.mark.parametrize("subdir", sorted(NOTEBOOK_SUBDIRS))
def test_notebookedit_at_default_root_denied_when_root_relocated(
    run_guard, project, write_config, subdir
):
    """Relocating the root also *narrows* the allow — the default no longer counts."""
    write_config(base_dir="custom_state/agent_data")
    target = project / "var" / "agent_data" / subdir / "run.ipynb"
    target.parent.mkdir(parents=True)

    result = run_guard("NotebookEdit", {"notebook_path": str(target)})

    assert _decision(result) == "deny"


@pytest.mark.parametrize("subdir", sorted(NOTEBOOK_SUBDIRS))
def test_notebookedit_traversal_is_denied(run_guard, project, write_config, subdir):
    """``..`` in the raw path is refused even when it resolves back inside."""
    write_config()
    allowed_dir = project / "var" / "agent_data" / subdir
    allowed_dir.mkdir(parents=True)
    target = allowed_dir / "sub" / ".." / "run.ipynb"

    result = run_guard("NotebookEdit", {"notebook_path": str(target)})

    assert _decision(result) == "deny"


def test_notebookedit_without_a_path_is_denied(run_guard, write_config):
    """A notebook edit naming no target is refused, not waved through."""
    write_config()

    result = run_guard("NotebookEdit", {"new_source": "print('hi')"})

    assert _decision(result) == "deny"


def test_notebookedit_deny_message_names_both_allowed_directories(run_guard, project, write_config):
    """The refusal points at both agent-data trees, not at the memory directory."""
    write_config()

    result = run_guard("NotebookEdit", {"notebook_path": str(project / "escape.ipynb")})

    reason = result["hookSpecificOutput"]["permissionDecisionReason"]
    assert "NOTEBOOK EDIT DENIED" in reason
    for subdir in NOTEBOOK_SUBDIRS:
        assert f"/{subdir}/" in reason


# -- The original Write contract is unchanged --


def test_write_to_memory_file_asks_the_person(run_guard, project, hook_home):
    """A note is saved only once the person approves it."""
    target = str(memory_dir_for(hook_home, project) / "MEMORY.md")

    result = run_guard(
        "Write", {"file_path": target, "content": "# Memories\n"}, permission_mode="default"
    )

    assert _decision(result) == "ask"


def test_write_outside_memory_dir_still_denied(run_guard, project):
    """Arbitrary ``Write`` remains refused."""
    result = run_guard("Write", {"file_path": str(project / "CLAUDE.md"), "content": "x"})

    assert _decision(result) == "deny"


def test_read_tool_passes_through(run_guard):
    """A tool that writes nothing gets no opinion, so other gates still decide."""
    result = run_guard("Read", {"file_path": "/etc/passwd"})

    assert result is None


# -- Wiring: both tool events, and no profile can drop the guard --


def test_a_multi_event_hook_gets_one_rule_per_event():
    """``event: PreToolUse, PostToolUse`` wires the guard under both tool events."""
    from osprey.cli.templates.claude_code import _build_framework_hook_rules

    pre, post = _build_framework_hook_rules(["memory-guard"])

    for rules in (pre, post):
        assert len(rules) == 1
        assert rules[0]["matcher"] == "Write|NotebookEdit"
        assert "osprey_memory_guard.py" in rules[0]["hooks"][0]["command"]
    assert pre[0] is not post[0]


def test_a_single_event_hook_stays_under_its_one_event():
    from osprey.cli.templates.claude_code import _build_framework_hook_rules

    pre, post = _build_framework_hook_rules(["plan-mode", "notebook-update"])

    assert ["osprey_plan_mode.py" in r["hooks"][0]["command"] for r in pre] == [True]
    assert ["osprey_notebook_update.py" in r["hooks"][0]["command"] for r in post] == [True]


@pytest.mark.parametrize(
    ("hooks", "write_denied", "expected"),
    [
        pytest.param(["approval"], False, ["approval", "memory-guard"], id="added"),
        pytest.param(["memory-guard", "approval"], False, ["memory-guard", "approval"], id="kept"),
        pytest.param(["approval"], True, ["approval"], id="write-denied"),
        pytest.param(["memory-guard"], True, ["memory-guard"], id="still-gates-notebookedit"),
    ],
)
def test_the_memory_guard_follows_the_write_deny(hooks, write_denied, expected):
    from osprey.cli.templates.claude_code import memory_guard_hook_selection

    assert memory_guard_hook_selection(hooks, write_denied) == expected


@pytest.fixture(scope="module")
def render_without_the_guard(tmp_path_factory):
    """A project rendered, its recorded selection stripped of the guard, re-rendered."""
    from tests._preset_data import create_project_as_built

    from osprey.cli.templates import manifest as manifest_mod
    from osprey.cli.templates.manager import TemplateManager

    manager = TemplateManager()
    project_dir = create_project_as_built(
        manager,
        project_name="no-guard",
        output_dir=tmp_path_factory.mktemp("render"),
        data_bundle="demo",
        context={"channel_finder_mode": "hierarchical"},
    )
    manifest_path = project_dir / ".osprey-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    artifacts = dict(
        manifest.get("artifacts") or manifest_mod.load_template_manifest("demo")["artifacts"]
    )
    assert "memory-guard" in artifacts["hooks"]
    artifacts["hooks"] = [h for h in artifacts["hooks"] if h != "memory-guard"]
    manifest["artifacts"] = artifacts
    manifest_path.write_text(json.dumps(manifest))
    for name in ("osprey_memory_guard.py", "osprey_notes_entries.py"):
        (project_dir / ".claude" / "hooks" / name).unlink(missing_ok=True)
    manager.regenerate_claude_code(project_dir)
    return project_dir


def test_a_profile_without_the_memory_guard_still_gets_it(render_without_the_guard):
    hooks_dir = render_without_the_guard / ".claude" / "hooks"
    settings = json.loads((render_without_the_guard / ".claude" / "settings.json").read_text())

    assert (hooks_dir / "osprey_memory_guard.py").is_file()
    for event in ("PreToolUse", "PostToolUse"):
        commands = [
            hook["command"]
            for rule in settings["hooks"][event]
            for hook in rule["hooks"]
            if rule.get("matcher") == "Write|NotebookEdit"
        ]
        assert any("osprey_memory_guard.py" in c for c in commands), (event, commands)


def test_the_rendered_note_definition_is_byte_identical_to_the_template(
    render_without_the_guard,
):
    rendered = render_without_the_guard / ".claude" / "hooks" / "osprey_notes_entries.py"

    assert rendered.read_bytes() == (HOOKS_DIR / "osprey_notes_entries.py").read_bytes()
