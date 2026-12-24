"""Tests for the operating-bluesky-plans skill's prose.

Its framework wiring and install are covered in ``test_demo_ui_skill_install.py``.

``TestOperatingBlueskyPlansStopHonesty`` pins that the skill tells the truth
about halting: that a plain ``queue_stop`` halts the queue only after the
running item finishes, that ``stop_run`` aborts the plan already in motion,
and that a failed abort is never reported as a halt. What the abort costs is
pinned in ``test_says_the_new_sentence_and_not_the_old``.
The class's last test is the inverse pin: wording that denies any abort ("no OSPREY
surface does", "out-of-band") must not sit next to the tool that performs
one, because that combination tells an agent not to reach for a working halt.
"""

import re
from pathlib import Path

import pytest

TEMPLATE_ROOT = Path(__file__).parent.parent.parent / "src" / "osprey" / "templates" / "claude_code"


def _prose(text: str) -> str:
    """Lowercased skill text with markdown decoration and line wrapping removed.

    The safety pins below assert on whole sentences, which in the source are
    line-wrapped and carry ``**bold**``/``*emphasis*``/``` `code` ``` markers.
    Matching the rendered prose instead of the raw bytes keeps a re-wrap or an
    emphasis change from failing a test whose subject is what the sentence
    SAYS -- while still failing loudly if the sentence itself is weakened.
    """
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", text)).lower()


class TestOperatingBlueskyPlansSkillStructure:
    """Content assertions: the refusal codes and the arming gates."""

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "operating-bluesky-plans" / "SKILL.md"
        return path.read_text(encoding="utf-8")

    def test_documents_bridge_refusal_codes(self, skill_text):
        """Refusals are machine-readable and relayed verbatim, so the skill must
        name the codes the agent branches on -- see the bridge's queue wire
        contract."""
        for code in (
            "launch_token_required",
            "launch_token_invalid",
            "session_plan_unvalidated",
            "session_plan_not_in_namespace",
            "browse_only_connector",
            "manager_unreachable",
            "environment_unavailable",
            "queue_request_rejected",
        ):
            assert code in skill_text, f"Missing refusal code: {code}"
        assert "detail.code" in skill_text, "the skill must say to branch on detail.code"

    def test_documents_arming_gates(self, skill_text):
        assert "control_system.writes" in skill_text
        assert "control_system.writes_enabled" not in skill_text
        assert "launch token" in skill_text


class TestOperatingBlueskyPlansStopHonesty:
    """Safety pins: the skill must describe each halt as exactly what it is.

    There are two, and they are not interchangeable. ``queue_stop`` halts
    the queue only AFTER the running item finishes; ``stop_run`` aborts the
    plan already moving hardware, via ``POST /queue/abort``. Prose that blurs
    them is read by whoever is deciding whether a queue-halt is enough, at the
    moment delay costs most.

    These pins replace the earlier set, which asserted that NO surface could
    abort and that ``stop_run`` was non-functional. Those were true of the
    retired ``POST /runs/{id}/stop`` and went false in the dangerous direction
    the moment a real abort was wired up -- an agent told not to reach for a
    tool that now works. The negative pin below is the same guard pointed the
    other way, so the retired wording cannot creep back.
    """

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "operating-bluesky-plans" / "SKILL.md"
        return path.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "phrases",
        [
            # ``queue_stop``'s limit must be stated, because a tool exists which does
            # not share it -- otherwise the two read as synonyms.
            pytest.param(
                (
                    "queue_stop",
                    "stops the queue after the currently running item finishes",
                    "does not abort a plan that is already moving hardware",
                ),
                id="stop-is-after-the-running-item",
            ),
            # ``stop_run`` aborts the RUNNING plan. The skill has to say so plainly and
            # route the agent to it, since ``queue_stop`` is what an agent will
            # otherwise reach for when someone says "stop".
            pytest.param(
                ("stop_run", "aborts the plan that is running right now"),
                id="stop_run-is-the-working-abort",
            ),
            # The one lie this surface must not tell. ``abort_pause_timeout`` means the
            # plan may still be running, and the skill must name the code and the
            # consequence rather than leaving "the abort failed" to interpretation.
            pytest.param(
                (
                    "abort_pause_timeout",
                    "nothing was aborted and the plan may still be running",
                    "nothing_running",
                ),
                id="a-failed-abort-is-never-reported-as-a-halt",
            ),
            # Halting must never have a failure mode: no writes check, no token, on
            # EITHER halt (``stop_run``'s ungated posture stated as plainly as
            # ``queue_stop``'s) -- and the armed withdrawal case stays distinguished.
            pytest.param(
                (
                    "ungated",
                    "no writes_enabled check, no launch token, here or at the bridge",
                    "cancel=true",
                ),
                id="both-halts-are-ungated",
            ),
        ],
    )
    def test_describes_each_halt_as_what_it_is(self, skill_text, phrases):
        prose = _prose(skill_text)
        for phrase in phrases:
            assert phrase in prose

    def test_the_retired_no_abort_wording_is_gone(self, skill_text):
        """Inverse drift: the prose written when nothing could abort must not
        survive alongside the tool that now can. Each phrase below asserted, in
        agent-facing text, that no halt existed for a moving plan."""
        prose = _prose(skill_text)
        for retired in (
            "no osprey surface does",
            "fails and stops nothing",
            "out-of-band",
            "nothing here aborts",
        ):
            assert retired not in prose, (
                f"the skill still carries pre-abort wording {retired!r} -- it now "
                f"contradicts stop_run"
            )


@pytest.mark.parametrize(
    ("present", "absent"),
    [
        # A channel with no limits record is swept, not left out or asked about.
        pytest.param(
            ("a limits record is optional", "say in the report what you chose"),
            "inside its allowed range",
            id="a-missing-limits-record-is-normal-and-the-agent-sizes-the-step",
        ),
        # An abort is not a free halt: it discards the rest of the plan, and a device
        # without a stop command keeps moving to its target. An agent that proposes
        # one without saying that has mis-sold it.
        pytest.param(
            (
                "one without keeps moving to its target",
                "returns nothing to a starting position",
            ),
            "the hardware is left wherever the plan had moved it",
            id="the-abort-states-what-it-costs",
        ),
    ],
)
def test_says_the_new_sentence_and_not_the_old(present, absent):
    path = TEMPLATE_ROOT / "claude" / "skills" / "operating-bluesky-plans" / "SKILL.md"
    prose = _prose(path.read_text(encoding="utf-8"))
    for phrase in present:
        assert phrase in prose
    assert absent not in prose
