"""Tests for hook docstring YAML front matter.

Validates that each OSPREY hook template has a properly structured docstring
with YAML front matter (name, description, event) and an ASCII flow diagram.
"""

import ast
import re
from pathlib import Path

import pytest
import yaml

from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog

HOOKS_DIR = (
    Path(__file__).parents[2] / "src" / "osprey" / "templates" / "claude_code" / "claude" / "hooks"
)

# Shared libraries that live beside the hooks but are imported by them rather
# than wired as hooks themselves. They carry no front matter and are never
# invoked as scripts, so the front-matter rules below do not apply to them.
# The build catalog names them (``BuildArtifactCatalog.helpers()``), less the
# plan-mode guard: the approval hook imports it, and it is wired as a hook too.
_CATALOG = BuildArtifactCatalog.default()
_HOOK_ALSO_HELPER = "hooks/plan-mode"
HELPER_MODULES = {
    Path(a.output_path).name
    for a in _CATALOG.all_artifacts()
    if a.canonical_name in _CATALOG.helpers() and a.canonical_name != _HOOK_ALSO_HELPER
}

# Every hook script the build catalog ships: its ``hooks/`` Python rows, less
# the helper libraries above.
HOOK_FILES = sorted(
    Path(a.output_path).name
    for a in _CATALOG.all_artifacts()
    if a.canonical_name.startswith("hooks/")
    and a.output_path.endswith(".py")
    and (a.canonical_name not in _CATALOG.helpers() or a.canonical_name == _HOOK_ALSO_HELPER)
)

# Required fields for all hooks
REQUIRED_FIELDS = {"name", "description", "event"}


def test_hook_files_cover_every_hook():
    """Every hook script on disk is a catalog hook row, so none escapes these checks.

    HELPER_MODULES are excluded: they're the frontmatter-less shared libraries
    imported by the hooks above, not hooks themselves.
    """
    on_disk = {p.name for p in HOOKS_DIR.glob("osprey_*.py")} - HELPER_MODULES
    assert set(HOOK_FILES) == on_disk


def _load_docstring(hook_filename: str) -> str:
    """Return a hook's module docstring without importing it.

    Read from the AST rather than from ``__doc__`` because importing is
    destructive here. ``osprey_cf_feedback_capture.py`` runs its whole body at
    module scope and ends in ``sys.exit``, which would tear the test run down
    with it, and most of the others prepend their own directory to ``sys.path``
    at import time. This helper covers every hook, so it takes neither risk.
    """
    path = HOOKS_DIR / hook_filename
    assert path.exists(), f"Hook file not found: {path}"

    tree = ast.parse(path.read_text())
    docstring = ast.get_docstring(tree)
    assert docstring is not None, f"{hook_filename} has no module docstring"
    return docstring


def _parse_front_matter(docstring: str) -> tuple[dict, str]:
    """Extract YAML front matter and body from a docstring.

    Returns (fields_dict, body_text).
    """
    match = re.match(r"^---\n(.*?)\n---\n?(.*)", docstring, re.DOTALL)
    assert match, f"Docstring does not contain --- delimited front matter:\n{docstring[:200]}"

    yaml_block = match.group(1)
    body = match.group(2)

    fields = yaml.safe_load(yaml_block)
    assert isinstance(fields, dict), f"Front matter YAML is not a dict: {yaml_block}"

    return fields, body


@pytest.mark.parametrize("hook_file", HOOK_FILES, ids=lambda f: f.removesuffix(".py"))
class TestHookFrontMatter:
    """Validate front matter structure for all hooks."""

    def test_has_yaml_front_matter(self, hook_file):
        """Hook docstring contains parseable YAML front matter."""
        docstring = _load_docstring(hook_file)
        fields, _ = _parse_front_matter(docstring)
        assert fields, "Front matter should not be empty"

    def test_required_fields_present(self, hook_file):
        """Front matter contains name, description, and event."""
        docstring = _load_docstring(hook_file)
        fields, _ = _parse_front_matter(docstring)

        missing = REQUIRED_FIELDS - set(fields.keys())
        assert not missing, f"Missing required fields: {missing}"

    def test_event_is_valid(self, hook_file):
        """Every event named is a known Claude Code hook event.

        A hook may name several, comma-separated: one file can be registered on
        more than one event, and the turn-state reporter is registered on four
        because a turn has more than one edge.
        """
        docstring = _load_docstring(hook_file)
        fields, _ = _parse_front_matter(docstring)

        valid_events = {
            "PreToolUse",
            "PostToolUse",
            "PostToolUseFailure",
            "SessionStart",
            "UserPromptSubmit",
            "Stop",
            "StopFailure",
        }
        declared = [event.strip() for event in str(fields["event"]).split(",")]
        assert declared and all(event in valid_events for event in declared), (
            f"Invalid event '{fields['event']}', expected one or more of {valid_events}"
        )

    def test_has_ascii_diagram(self, hook_file):
        """Body contains an ASCII flow diagram in a code block."""
        docstring = _load_docstring(hook_file)
        _, body = _parse_front_matter(docstring)

        # Look for a fenced code block containing arrow characters
        assert "```" in body, "Body should contain a fenced code block with a flow diagram"
        # Check for arrow-like characters that indicate a flow diagram — either
        # box-drawing characters or plain-ASCII "-->" arrows.
        assert re.search(r"-->|[─►▼▲◄┼┌┐└┘│├┤]", body), (
            "Body should contain a flow diagram (box-drawing chars or ASCII arrows)"
        )

    def test_yaml_is_valid(self, hook_file):
        """Front matter YAML is valid and round-trips cleanly."""
        docstring = _load_docstring(hook_file)
        fields, _ = _parse_front_matter(docstring)

        # Verify all values are simple types (str, int, list, None)
        for key, value in fields.items():
            assert isinstance(value, (str, int, float, list, type(None))), (
                f"Field '{key}' has unexpected type {type(value).__name__}"
            )


# Individual hook-specific tests


class TestWritesCheckHook:
    def test_safety_layer_is_1(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_writes_check.py"))
        assert fields.get("safety_layer") == 1

    def test_tools_include_channel_write(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_writes_check.py"))
        assert "channel_write" in fields.get("tools", "")


class TestLimitsHook:
    def test_safety_layer_is_3(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_limits.py"))
        assert fields.get("safety_layer") == 3

    def test_tools_is_channel_write(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_limits.py"))
        assert "channel_write" in fields.get("tools", "")


class TestApprovalHook:
    def test_safety_layer_is_2(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_approval.py"))
        assert fields.get("safety_layer") == 2


class TestErrorGuidanceHook:
    def test_no_safety_layer(self):
        """Error guidance is not a safety gate — no safety_layer field."""
        fields, _ = _parse_front_matter(_load_docstring("osprey_error_guidance.py"))
        assert fields.get("safety_layer") is None

    def test_event_is_post_tool_use(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_error_guidance.py"))
        assert fields["event"] == "PostToolUse"


class TestNotebookUpdateHook:
    def test_safety_layer_is_99(self):
        """Notebook update is standalone-wired with lowest priority (99)."""
        fields, _ = _parse_front_matter(_load_docstring("osprey_notebook_update.py"))
        assert fields.get("safety_layer") == 99

    def test_event_is_post_tool_use(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_notebook_update.py"))
        assert fields["event"] == "PostToolUse"


class TestCodeReviewHook:
    def test_it_gates_notebook_edits_standalone(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_code_review.py"))
        assert fields["event"] == "PreToolUse"
        assert fields["tools"] == "NotebookEdit"
        assert fields["wiring"] == "standalone"

    def test_the_memory_guard_stays_the_outer_gate(self):
        review, _ = _parse_front_matter(_load_docstring("osprey_code_review.py"))
        guard, _ = _parse_front_matter(_load_docstring("osprey_memory_guard.py"))
        assert review["safety_layer"] > guard["safety_layer"]

    def test_the_timeout_is_the_deadline_of_the_default_settings(self):
        from osprey.services.code_review.settings import ReviewSettings, hook_deadline_s

        fields, _ = _parse_front_matter(_load_docstring("osprey_code_review.py"))
        assert fields["timeout"] == hook_deadline_s(ReviewSettings())


class TestMemoryGuardHook:
    def test_safety_layer_is_0(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_memory_guard.py"))
        assert fields.get("safety_layer") == 0

    def test_events_are_pre_and_post_tool_use(self):
        """It gates the write before it runs and attributes an approved note after."""
        fields, _ = _parse_front_matter(_load_docstring("osprey_memory_guard.py"))
        events = [event.strip() for event in fields["event"].split(",")]
        assert events == ["PreToolUse", "PostToolUse"]

    def test_tools_include_write(self):
        fields, _ = _parse_front_matter(_load_docstring("osprey_memory_guard.py"))
        assert "Write" in fields.get("tools", "")
