"""Tests for the operating-bluesky-plans skill's prose.

Its framework wiring and install are covered in ``test_demo_ui_skill_install.py``.

The content assertions pin the draft-first run surface: the skill choreographs
``set_draft`` -> human review -> ``queue_add(draft_revision)`` ->
``queue_start`` -> watch, and must never name the deleted/renamed tools
(``create_run_*``, ``run_status``, ``read_run_data``, ``*_plan_draft``,
``launch_run``).

Two assertions here are safety pins rather than documentation checks, and
both fail in the direction that matters:

* ``test_no_stale_tool_names`` includes ``launch_run``. Neither that tool nor
  its route exists; prose naming it would send the agent at a dead surface.
* ``TestOperatingBlueskyPlansStopHonesty`` pins that the skill tells the truth
  about halting — that a plain ``queue_stop`` halts the queue only after the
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
    """Content assertions: the draft-first run surface and its choreography."""

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "operating-bluesky-plans" / "SKILL.md"
        return path.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "names",
        [
            pytest.param(("get_draft", "set_draft", "clear_draft"), id="draft-tools"),
            pytest.param(
                (
                    "queue_add",
                    "queue_list",
                    "queue_start",
                    "queue_stop",
                    "queue_remove",
                    "queue_status",
                ),
                id="queue-tools",
            ),
            pytest.param(
                ("get_run", "get_run_data", "get_run_figure", "list_runs", "list_plans"),
                id="watch-tools",
            ),
            pytest.param(
                ("stale_draft_revision", "draft_revision_already_launched"),
                id="revision-recovery-codes",
            ),
        ],
    )
    def test_documents_the_names_the_agent_uses(self, skill_text, names):
        for name in names:
            assert name in skill_text, f"Missing from the skill: {name}"

    def test_documents_enqueue_on_pinned_revision(self, skill_text):
        assert "queue_add" in skill_text
        assert "draft_revision" in skill_text

    def test_documents_add_then_start_only_when_stopped(self, skill_text):
        """Add comes first; start is a separate step taken only on a stopped queue.

        The queue is armed or stopped, and the skill must teach both halves:
        an add runs at once on an armed queue, and `queue_start` is for the
        stopped one -- never a reflex after every add.
        """
        assert skill_text.index("queue_add") < skill_text.index("queue_start")
        lowered = skill_text.lower()
        assert "armed" in lowered and "stopped" in lowered
        assert "only while the queue is stopped" in lowered

    @pytest.mark.parametrize(
        "phrases",
        [
            # get_run is status only; analysing a run starts from its rows.
            pytest.param(
                (
                    "reading a run back means get_run_data",
                    "before you analyse or report anything about it",
                    "holds no measured value",
                    "never analyse or report on a run you launched without first reading its rows "
                    "with get_run_data",
                ),
                id="reading-a-launched-run-back-is-get_run_data",
            ),
            pytest.param(
                (
                    "a value's unit is the one the run declares for its column",
                    "say the unit is not stated, never assume one",
                    "each entry of columns is {name, unit}, in the order a row's values follow",
                ),
                id="a-unit-is-the-one-the-run-declares",
            ),
        ],
    )
    def test_says_how_to_read_a_run_back(self, skill_text, phrases):
        prose = _prose(skill_text)
        for phrase in phrases:
            assert phrase in prose

    # --- the choreography ---

    def test_stage_complete_config_in_one_call(self, skill_text):
        """A partial draft is a launchable hazard -- staging must be one call."""
        assert "set_draft" in skill_text
        lowered = skill_text.lower()
        assert "piecemeal" in lowered
        assert "revision" in lowered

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

    def test_documents_capability_handling(self, skill_text):
        """A browse-only deployment composes and validates but never runs."""
        assert "can_execute" in skill_text
        assert "queue_status" in skill_text
        lowered = skill_text.lower()
        assert "browse-only" in lowered
        assert "verbatim" in lowered, "the capability detail carries the flip command verbatim"

    def test_documents_arming_gates(self, skill_text):
        assert "control_system.writes" in skill_text
        assert "control_system.writes_enabled" not in skill_text
        assert "launch token" in skill_text

    def test_points_at_authoring_skill(self, skill_text):
        assert "writing-bluesky-plans" in skill_text

    # --- must never name the deleted/renamed tools ---

    def test_no_stale_tool_names(self, skill_text):
        """``launch_run`` is in this list deliberately: the tool and its route
        were retired when plans moved into the queue server, so naming it in
        agent-facing prose would point at a dead surface."""
        for stale in (
            "create_run_intent",
            "create_run_",
            "run_status",
            "read_run_data",
            "get_plan_draft",
            "set_plan_draft",
            "clear_plan_draft",
            "launch_run",
        ):
            assert stale not in skill_text, f"Stale tool name leaked into skill: {stale}"

    def test_no_purged_run_vocabulary(self, skill_text):
        """``promote`` (the tier vocabulary is ``contribute``) and run-state
        ``intent`` must not reappear.

        The former ban on ``execute``/``executes``/``executing`` as a
        launch-synonym verb is deliberately gone: with the queue, "execute" is
        the wire vocabulary itself -- ``can_execute``, ``executable``,
        ``executing_queue`` -- and the skill has to say plainly which
        deployments cannot run plans."""
        assert not re.search(r"(?i)\bpromot", skill_text), "purged tier word 'promote' leaked"
        assert not re.search(r"(?i)\bintent\b", skill_text), "purged run-state word 'intent' leaked"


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


class TestOperatingBlueskyPlansFigureNarration:
    """Safety pins: how the skill tells an agent to read a run's figure.

    A figure is the one read whose payload can be misread into a claim about
    the machine. Each pin below guards a specific misreading that the
    ``get_run_figure`` docstring already refuses to make, so the skill and the
    tool cannot drift into telling an operator different stories:

    * a ``reason`` is the bridge's default view, which is real data -- prose
      that lets it read as a failure turns "this plan draws no view of its own"
      into "the plan went wrong";
    * a decimated series is thinned, not short, and a ``null`` is a gap rather
      than a zero or a count of missed readings;
    * a ``heatmap_summary``'s largest cells are the strongest readings, NOT an
      outlier test -- the ``orm`` plan ships real anomaly-score panels, and
      calling the summary's cells anomalies contradicts them.
    """

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "operating-bluesky-plans" / "SKILL.md"
        return path.read_text(encoding="utf-8")

    def test_documents_the_figure_read(self, skill_text):
        """The mark vocabulary an agent dispatches on has to be named."""
        assert "get_run_figure" in skill_text
        for kind in ("lines", "bars", "heatmap", "heatmap_summary"):
            assert kind in skill_text, f"Missing figure mark kind: {kind}"

    def test_points_at_the_tool_for_the_bounds(self, skill_text):
        """The projection's numbers live in the tool's docstring, which is the
        agent-facing statement of them. Restating them here is how the two
        drift into disagreeing about the budget."""
        prose = _prose(skill_text)
        assert "docstring states the bounds and the mark vocabulary in full" in prose
        assert "2000" not in skill_text, "the point budget belongs to the tool, not to prose"

    @pytest.mark.parametrize(
        "phrases",
        [
            pytest.param(
                (
                    "a reason is a default view, never an error",
                    "no_render",
                    "there is nothing wrong to report",
                ),
                id="a-reason-is-a-default-view-not-an-error",
            ),
            # Rows that could not be read come back as an error, not a figure, and the
            # difference between "could not read" and "recorded nothing" is the
            # difference between a retry and a wrong conclusion about the run.
            pytest.param(
                (
                    "service_unavailable",
                    "source_unavailable",
                    'never "the run recorded nothing"',
                ),
                id="unreadable-rows-are-an-error-not-an-empty-run",
            ),
            pytest.param(
                ("read it again rather than calling it final",), id="partial-means-read-again"
            ),
            pytest.param(
                (
                    "n of source_points points shown",
                    "never report the returned count as how many points the run took",
                ),
                id="decimation-is-narrated-as-thinning",
            ),
            pytest.param(
                (
                    "a null value is a gap, never a zero",
                    "never say how many readings were missed",
                ),
                id="nulls-are-gaps-never-zeros-or-counts",
            ),
            # The pin that protects the ``orm`` plan's real anomaly panels.
            pytest.param(
                (
                    "largest_magnitude",
                    "do not call them anomalies",
                    "never state a cell value the summary does not contain",
                ),
                id="heatmap-summary-cells-are-not-anomalies",
            ),
        ],
    )
    def test_guards_against_a_misreading(self, skill_text, phrases):
        prose = _prose(skill_text)
        for phrase in phrases:
            assert phrase in prose


class TestOperatingBlueskyPlansWatchToTheEnd:
    """A launched run is watched to a final state, and a run that outlasts the
    session is reported with how long it still needs, never as the measurement."""

    @pytest.fixture()
    def skill_text(self):
        path = TEMPLATE_ROOT / "claude" / "skills" / "operating-bluesky-plans" / "SKILL.md"
        return path.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "phrases",
        [
            pytest.param(
                ("watched until it reaches a final state", "wait_s", "how long it still needs"),
                id="a-launched-run-is-watched-to-its-end",
            ),
            pytest.param(
                ("take it, say which you took and why",),
                id="the-clearly-best-reading-is-taken-and-named",
            ),
        ],
    )
    def test_says_how_a_run_is_reported(self, skill_text, phrases):
        prose = _prose(skill_text)
        for phrase in phrases:
            assert phrase in prose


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
