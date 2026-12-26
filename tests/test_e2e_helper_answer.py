"""What the helper tests grade as a helper's answer: its hand-back and the reports it filed."""

from __future__ import annotations

from types import SimpleNamespace

from tests.e2e.claude_code.test_instruction_behaviour import SUBMIT_RESPONSE, _helper_answer

DISPATCH = SimpleNamespace(
    tool_use_id="dispatch-1", result="Six injection problems; see the report."
)


def _call(name: str, *, parent: str = "dispatch-1", is_error: bool = False, **input_: object):
    return SimpleNamespace(name=name, parent_tool_use_id=parent, is_error=is_error, input=input_)


def _run(*traces: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(tool_traces=list(traces))


def test_a_hand_back_without_a_filed_report_is_the_whole_answer():
    run = _run(_call("mcp__ariel__keyword_search", query="injection"))

    assert _helper_answer(run, DISPATCH) == DISPATCH.result


def test_the_report_the_helper_filed_is_part_of_its_answer():
    report = _call(
        SUBMIT_RESPONSE,
        title="Injection problems",
        content="Kicker misfire [DEMO-003].",
        entry_ids=["DEMO-003"],
    )

    answer = _helper_answer(_run(report), DISPATCH)

    assert answer.startswith(DISPATCH.result)
    assert "Kicker misfire [DEMO-003]." in answer
    assert "['DEMO-003']" in answer


def test_a_refused_report_and_another_session_s_report_are_left_out():
    refused = _call(SUBMIT_RESPONSE, is_error=True, title="t", content="refused report")
    main_session = _call(SUBMIT_RESPONSE, parent="other", title="t", content="main session report")

    assert _helper_answer(_run(refused, main_session), DISPATCH) == DISPATCH.result
