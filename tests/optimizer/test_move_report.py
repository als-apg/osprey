"""The record of a move that stopped on its way, and the error that carries it."""

import json
import pickle

import pytest
from pydantic import ValidationError

from osprey_optimizer.models.api import HistoricalRunDetails, JobResponse
from osprey_optimizer.models.enums import JobStatus
from osprey_optimizer.models.exceptions import MoveInterrupted, OptimizerServiceError
from osprey_optimizer.models.state import KnobLeft, MoveReport

CAUSES = [
    "cancelled",
    "write_failed",
    "write_refused",
    "readback_missing",
    "setpoint_unreadable",
    "moved_by_others",
    "setpoint_not_following",
    "worker_ended",
]


def _report(**overrides) -> MoveReport:
    fields = {
        "known": True,
        "between_points": True,
        "cause": "cancelled",
        "knobs": [
            KnobLeft(name="A:SP", last_written=1.5, uncertain=False),
            KnobLeft(name="B:SP", last_written=None, uncertain=True),
        ],
        "detail": "The run was cancelled between two points.",
    }
    return MoveReport(**(fields | overrides))


# The panel reads these names.
_REPORT_JSON = {
    "known": True,
    "between_points": True,
    "cause": "cancelled",
    "knobs": [
        {"name": "A:SP", "last_written": pytest.approx(1.5), "uncertain": False},
        {"name": "B:SP", "last_written": None, "uncertain": True},
    ],
    "detail": "The run was cancelled between two points.",
}


def _job(**fields) -> JobResponse:
    return JobResponse(job_id="j1", status=JobStatus.CANCELLED, **fields)


def _run_details(**fields) -> HistoricalRunDetails:
    return HistoricalRunDetails(
        timestamp="2026-01-01T00:00:00",
        config={},
        best_point=None,
        initial_point=None,
        data_records=None,
        **fields,
    )


def test_the_report_has_the_json_names_the_panel_reads():
    assert json.loads(_report().model_dump_json()) == _REPORT_JSON


@pytest.mark.parametrize("answer", [_job, _run_details])
def test_an_answer_carries_the_report_as_interrupted_move(answer):
    body = json.loads(answer(interrupted_move=_report()).model_dump_json())
    assert body["interrupted_move"] == _REPORT_JSON


@pytest.mark.parametrize("answer", [_job, _run_details])
def test_an_answer_without_a_stopped_move_says_null(answer):
    body = json.loads(answer().model_dump_json())
    assert body["interrupted_move"] is None


@pytest.mark.parametrize("cause", CAUSES)
def test_a_report_survives_json_with_every_cause(cause):
    report = _report(cause=cause)
    assert MoveReport.model_validate_json(report.model_dump_json()) == report


def test_an_unknown_cause_is_refused():
    with pytest.raises(ValidationError, match="cause"):
        _report(cause="gave_up")


def test_a_worker_that_ended_leaves_a_report_that_claims_nothing():
    report = MoveReport.worker_ended()
    assert report.cause == "worker_ended"
    assert report.known is False
    assert report.between_points is False
    assert report.knobs == []
    assert "not known" in report.detail


def test_two_ended_workers_do_not_share_a_knob_list():
    assert MoveReport.worker_ended().knobs is not MoveReport.worker_ended().knobs


def test_an_interrupted_move_keeps_its_report_and_the_original_error():
    original = RuntimeError("put failed")
    with pytest.raises(MoveInterrupted) as caught:
        try:
            raise original
        except RuntimeError as exc:
            raise MoveInterrupted(_report()) from exc
    assert caught.value.report == _report()
    assert caught.value.__cause__ is original
    assert str(caught.value) == _report().detail


def test_no_handler_of_the_optimizers_own_errors_catches_an_interrupted_move():
    assert not issubclass(MoveInterrupted, (OptimizerServiceError, OSError, ValueError))
    assert MoveInterrupted.__bases__ == (Exception,)


def test_an_interrupted_move_survives_pickling_with_its_report():
    copy = pickle.loads(pickle.dumps(MoveInterrupted(_report())))
    assert type(copy) is MoveInterrupted
    assert copy.report == _report()
    assert str(copy) == _report().detail
