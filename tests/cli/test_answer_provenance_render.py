"""Static render guard for the answer-provenance / verify-first doctrine.

Renders the shipped orchestrator prompt surfaces through the real build
pipeline and asserts the verify-first provenance rule is present, coherent
(no leftover that a reader could take as contradicting it), and free of any
facility-specific source vocabulary:

* the ``control-operator`` output-style (the behaviorally load-bearing carrier,
  rendered into ``settings.json`` ``outputStyle``), and
* both orchestrator renders — ``CLAUDE.md`` (control) and its ARIEL variant.

This is the deterministic, CI-enforced guard for the change (SC1/SC2/SC7): no
API key. The verify-first behavior itself is exercised by the agentic preset
lanes, not by a dedicated judge test.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests._builds import BuiltProject

# Facility-specific *source identifiers* that must never leak into the shared,
# facility-agnostic core prompts (SC7). ``concept_id`` / ``texkey`` are literal
# source-idiom tokens; the third pattern catches a hard-coded PV / channel
# address like ``SR:C01-MG:PS1`` (uppercase run, colon, more address). Generic
# English ("a channel address", "an entry ID") intentionally does NOT match.
_FACILITY_ID_PATTERNS = (
    r"concept_id",
    r"texkey",
    r"\b[A-Z][A-Z0-9]{1,}:[A-Z0-9][\w:-]*\b",
)


def _markdown_section(text: str, heading: str) -> str:
    """Body of a top-level ``# heading`` section, up to the next top-level ``# ``.

    ``## sub`` headings inside the section are retained (they do not start with
    ``"# "``), so this cleanly isolates one section's edited prose.
    """
    body: list[str] = []
    capturing = False
    for line in text.splitlines():
        if line.strip() == heading:
            capturing = True
            continue
        if capturing and line.startswith("# ") and line.strip() != heading:
            break
        if capturing:
            body.append(line)
    return "\n".join(body)


def _assert_no_facility_identifier(region: str, where: str) -> None:
    for pattern in _FACILITY_ID_PATTERNS:
        match = re.search(pattern, region)
        assert match is None, (
            f"facility-specific source identifier {match.group(0)!r} "
            f"(pattern {pattern!r}) leaked into {where}"
        )


@pytest.fixture(scope="module")
def control_project(built_demo: BuiltProject) -> Path:
    """The demo preset's render, from the session's shared build: ``build/``."""
    return built_demo.build_dir


@pytest.fixture(scope="module")
def ariel_project(control_project: Path) -> Path:
    """The demo build's logbook-login render, where the ARIEL render lands."""
    render = control_project / f"{control_project.parent.name}-logbook"
    assert render.is_dir(), f"logbook render not built: {render}"
    return render


@pytest.fixture(scope="module")
def control_output_style(control_project: Path) -> str:
    path = control_project / ".claude" / "output-styles" / "control-operator.md"
    assert path.exists(), f"output-style not materialized: {path}"
    return path.read_text(encoding="utf-8")


class TestControlOperatorOutputStyle:
    """SC1 — the load-bearing output-style states verify-first coherently."""

    def test_states_verify_first_and_up_front_flag(
        self, control_project: Path, control_output_style: str
    ) -> None:
        # Verify-first is said once, in the identity piece of CLAUDE.md; the
        # style carries no second copy of it.
        claude = (control_project / "CLAUDE.md").read_text(encoding="utf-8")
        assert claude.count("Verify first") == 1
        assert "lead with that result" in claude
        # A plain, up-front not-tool-backed flag for the residual case (FR2).
        assert "not a tool-cited source" in claude
        assert "Verify first" not in control_output_style

    def test_forbids_answer_then_verify_trailer(self, control_project: Path) -> None:
        # The FR3 anti-pattern must be named and forbidden, not merely implied.
        claude = (control_project / "CLAUDE.md").read_text(encoding="utf-8")
        assert "I can check if you want" in claude
        assert "default first action" in claude

    def test_ships_conditional_provenance_summary_shape(self, control_output_style: str) -> None:
        # FR5: a substantive multi-tool answer closes with an explicit
        # provenance summary (sources + a confidence/scope note); a trivial
        # answer stays terse. Asserts the *conditional shape* rule, not three
        # fixed footer labels (the doctrine describes an outcome, not a format).
        style = control_output_style
        assert "Answer shape" in style
        assert "stays terse" in style
        assert "provenance summary" in style
        assert "confidence" in style.lower()

    def test_no_contradictory_leftover(self, control_output_style: str) -> None:
        # CF-1/FR6: an absolute prohibition ("fill gaps with textbook physics")
        # must not sit beside the ordered posture's rule for using general
        # knowledge with a flag — the two contradict each other.
        assert "textbook physics" not in control_output_style

    def test_epistemic_block_is_facility_agnostic(self, control_output_style: str) -> None:
        # SC7 — scoped to the edited section so the pre-existing archiver
        # formatting example (# Data Formatting) cannot false-trip the guard.
        epistemic = _markdown_section(control_output_style, "# Epistemic Discipline")
        assert epistemic.strip(), "Epistemic Discipline section not found in render"
        _assert_no_facility_identifier(epistemic, "the control-operator epistemic block")


class TestRenderParity:
    """SC2 — both orchestrator renders carry the verify-first posture."""

    def test_control_render_carries_posture(self, control_project: Path) -> None:
        claude = (control_project / "CLAUDE.md").read_text(encoding="utf-8")
        assert "Control System Assistant" in claude  # right rendered
        paragraph = self._posture_region(
            claude, r"\*\*Verify first, and flag anything you can't\.\*\*", r"\n\n"
        )
        assert "lead with that result" in paragraph
        assert "up front" in paragraph
        assert "not an afterthought" in paragraph
        _assert_no_facility_identifier(paragraph, "the control CLAUDE.md posture paragraph")

    def test_ariel_render_carries_posture(self, ariel_project: Path) -> None:
        claude = (ariel_project / "CLAUDE.md").read_text(encoding="utf-8")
        assert "Logbook Research Assistant" in claude  # ARIEL rendered
        assert "Control System Assistant" not in claude
        # The one verify-first statement every login reads.
        assert claude.count("Verify first") == 1
        paragraph = self._posture_region(
            claude, r"\*\*Verify first, and flag anything you can't\.\*\*", r"\n\n"
        )
        assert "lead with that result" in paragraph
        assert "an entry ID" in paragraph  # names ARIEL's own citation idiom (FR7)
        _assert_no_facility_identifier(paragraph, "the ARIEL CLAUDE.md posture paragraph")
        # The logbook's own citation rule stays in its output expectations.
        assert "`[entry_id]`" in claude

    @staticmethod
    def _posture_region(text: str, start: str, stop: str) -> str:
        match = re.search(rf"{start}.*?(?={stop})", text, re.S)
        assert match is not None, f"posture region not found (anchor {start!r})"
        return match.group(0)
