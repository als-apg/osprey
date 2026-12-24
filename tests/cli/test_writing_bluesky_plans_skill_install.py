"""The writing-bluesky-plans skill names what the code allows.

Its framework wiring and install are covered in ``test_demo_ui_skill_install.py``.
Each test here keys the skill's text to the code it describes: the validator's
import allowlists and the ``write_plan`` signature.
"""

import ast
import re
from pathlib import Path

import pytest

from osprey.services.bluesky_bridge import plan_validation

TEMPLATE_ROOT = Path(__file__).parent.parent.parent / "src" / "osprey" / "templates" / "claude_code"
AUTHORING_TOOLS = (
    Path(__file__).parent.parent.parent / "src" / "osprey" / "mcp_server" / "bluesky" / "tools"
)


class TestWritingBlueskyPlansSkillStructure:
    """The skill's allowlists and documented call follow the code's own."""

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "writing-bluesky-plans" / "SKILL.md"
        return path.read_text(encoding="utf-8")

    # --- the allowlist ---

    def test_documents_allowed_imports(self, skill_text):
        """The skill's enumeration is keyed to the validator's own constant so the
        prose cannot silently drift when ``_ALLOWED_TOP_LEVEL_MODULES`` changes.

        ``__future__`` is excluded: the validator allows it, but the skill
        deliberately tells authors never to write ``from __future__ import ...``
        in a plan body (the dry-run embeds the body mid-script, where a
        ``__future__`` import is a SyntaxError), so the prose must NOT list it.
        """
        for allowed in ("bluesky.plan_stubs", "bluesky.plans", "bluesky.preprocessors"):
            assert allowed in skill_text, f"Missing allowed import: {allowed}"
        for allowed in sorted(plan_validation._ALLOWED_TOP_LEVEL_MODULES - {"__future__"}):
            assert allowed in skill_text, f"Missing allowed import: {allowed}"

    def test_documents_the_current_write_plan_call(self, skill_text):
        """The call is four arguments, and channels are not among them.

        Pinned against the real tool signature rather than a literal, so a
        parameter added to or dropped from ``write_plan`` fails here instead of
        leaving the skill teaching a call the bridge would refuse. Read with
        ``ast`` rather than by import: the signature is a property of the
        source, and this test has no business starting an MCP server.
        """
        source = (AUTHORING_TOOLS / "authoring.py").read_text(encoding="utf-8")
        (defn,) = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "write_plan"
        ]
        params = [arg.arg for arg in defn.args.args]
        assert params == ["name", "writes", "body", "description"], (
            "write_plan's signature moved; the skill's documented call must move with it"
        )
        assert 'write_plan(name, writes, body, description="")' in skill_text

    def test_documents_the_osprey_modules_a_plan_may_import(self, skill_text):
        """Keyed to the validator's own constant, and bidirectional.

        Set equality rather than a membership loop: a loop catches a WIDENED
        allowlist (a new module the prose never mentions) but not a narrowed
        one, which would leave the skill telling authors to import something
        the validator now rejects -- stale prose staying green. The dotted
        ``osprey.*`` strings in this skill are exactly the allow-listed modules
        (``_osprey_connector`` in the pattern-scan section has no dot and does
        not match), so equality holds today and fails on drift in either
        direction. It also pins the "Exactly two" claim in the prose without
        asserting on that wording.
        """
        named = set(re.findall(r"osprey\.[\w.]*\w", skill_text))
        assert named == set(plan_validation._ALLOWED_OSPREY_SUBMODULES)
