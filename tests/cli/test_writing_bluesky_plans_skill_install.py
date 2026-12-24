"""Tests for the writing-bluesky-plans skill's prose.

Its framework wiring and install are covered in ``test_demo_ui_skill_install.py``.

The content assertions pin the session-plan flow as it actually runs: author
-> ``validate_plan`` (whose PASS also uploads the validated bytes for that
content hash) -> stage into the shared draft -> ``queue_add`` ->
``queue_start``.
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


def _prose(text: str) -> str:
    """Lowercased skill text with markdown decoration and line wrapping removed.

    Same helper as in ``test_operating_bluesky_plans_skill_install.py``: the
    sentence-level pins assert what the prose SAYS, so a cosmetic re-wrap or an
    emphasis change must not fail them, while a weakened sentence still does.
    """
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", text)).lower()


class TestWritingBlueskyPlansSkillStructure:
    """Content assertions: allowlist, validate-before-launch flow, bps.sleep guidance."""

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "writing-bluesky-plans" / "SKILL.md"
        return path.read_text(encoding="utf-8")

    # --- plan-file format ---

    def test_documents_both_gates_a_writing_plan_must_clear(self, skill_text):
        """The two refusals an author actually hits, with their own remedies.

        Quoted close enough to be recognizable when one lands: the load-gate
        quarantine (writes without a movable or triggered field) and the
        dry-run point-count rejection.
        """
        prose = _prose(skill_text)
        assert "declares writes: true but no movable or triggered channel field in params" in prose
        assert "declares writes: false but params has a triggered channel field" in prose
        assert "dry-run gate:" in prose
        assert "opened a run that declares no point count" in prose
        assert "declares that it moves channels but opened no run" in prose

    def test_documents_the_default_gate(self, skill_text):
        """A default its own field refuses quarantines the plan at load."""
        prose = _prose(skill_text)
        assert "every default, written or made by a factory, is held to the field's own" in prose
        assert "a plan whose default fails is quarantined at load" in prose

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

    @pytest.mark.parametrize(
        "names",
        [
            # Backticked: a bare "os" is also inside "osprey".
            pytest.param(
                ("`epics`", "`os`", "`subprocess`", "`ctypes`", "`importlib`", "`socket`"),
                id="forbidden-imports",
            ),
            pytest.param(
                ("caput(", "caget(", "_osprey_connector", "write_channel("), id="ca-pattern-scan"
            ),
            # The foot-gun.
            pytest.param(("bps.sleep", "time.sleep", "RunEngine"), id="bps-sleep-guidance"),
            pytest.param(("write_plan", "validate_plan"), id="write-and-validate-tools"),
            pytest.param(("set_draft", "queue_add", "queue_start", "list_plans"), id="run-tools"),
            # A PASS triggers a script upload for that content hash, and the verdict is
            # preserved regardless of how the upload went.
            pytest.param(("upload", "uploaded", "content_hash"), id="upload-block-on-validate"),
            # One panel carries exactly one mark; an author has to know which three
            # exist before choosing between them.
            pytest.param(
                ("Figure", "Panel", "LinesMark", "BarsMark", "HeatmapMark"), id="figure-vocabulary"
            ),
        ],
    )
    def test_documents_the_names_an_author_needs(self, skill_text, names):
        for name in names:
            assert name in skill_text, f"Missing from the skill: {name}"

    # --- author -> validate -> run -> contribute workflow ---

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

    def test_a_channel_without_a_limits_record_is_normal(self, skill_text):
        """A plan's default excursion never waits on a limits record."""
        assert "many channels have no record, which is normal" in _prose(skill_text)

    def test_documents_revalidation_on_edit(self, skill_text):
        """The validation record is content-hash keyed, and the hash is
        re-checked at enqueue AND at queue start."""
        lowered = skill_text.lower()
        assert "content hash" in lowered
        assert "session_plan_" in skill_text, "the re-validate signal is a session_plan_* code"

    # --- the plan's own view ---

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

    # --- explicit out-of-scope guidance ---

    def test_explicitly_rules_out_bba_and_tune_scan(self, skill_text):
        """BBA/tune-scan must appear only as a named anti-pattern, never as a
        plan option to author (memory: shipped plans are `orm` (ORM) +
        n-d `grid_scan` ONLY; bba/tune_scan "always creeps in")."""
        assert "propose a bba or tune-scan plan" in _prose(skill_text)
        assert "tune-scan" in skill_text
        assert "out of scope" in skill_text.lower()
        assert "only accelerator plan patterns" in _prose(skill_text)
