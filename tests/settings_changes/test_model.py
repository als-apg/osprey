"""The change request records, their states' join rule and their JSON form."""

from __future__ import annotations

import dataclasses
import json

import pytest

from osprey.settings_changes.handles import FileKind
from osprey.settings_changes.model import (
    SCHEMA,
    UNCHECKED,
    ChangeModelError,
    Decision,
    DecisionState,
    DraftedBy,
    Line,
    Request,
    RequesterState,
    dump_decisions,
    dump_request,
    effective_state,
    file_kind_of,
    line_hash,
    load_decisions,
    load_request,
    scope_of,
)
from osprey.settings_registry import Scope

TOOL = "approval.tools.request_push"
LIMIT = "limits:SR:RF:01"
ROW = {"min_value": 0.0, "max_value": 10.0, "max_step": 1.0, "writable": True, "confirm": True}


def _sent(handle: str = TOOL, **changes) -> Line:
    line = Line.draft(handle, "always", "skip", marks={"loosens"}, reason="testing")
    return dataclasses.replace(
        line,
        state=RequesterState.SENT,
        source_fact={"value": "always", "set_in": "default"},
        **changes,
    )


def _decision(line: Line, state: DecisionState = DecisionState.ACCEPTED, **fields) -> Decision:
    base = {
        "request_id": "r1",
        "line": line.id,
        "state": state,
        "by": "admin",
        "line_hash": line_hash(line),
    }
    base.update(fields)
    return Decision(**base)


# -- where a target lands ----------------------------------------------------


@pytest.mark.parametrize(
    ("target", "scope", "kind"),
    [
        (TOOL, Scope.LOGIN, FileKind.PERSON),
        ("approval.tools.an_app_tool", Scope.LOGIN, FileKind.PERSON),
        ("approval.tools", Scope.TIER, FileKind.PROFILE),
        ("control_system.writes_enabled", Scope.DEPLOYMENT, FileKind.PROFILE),
        ("skills:setup-mode", None, FileKind.PROFILE),
        ("person-skill:logbook", None, FileKind.PERSON),
        (LIMIT, None, FileKind.LIMITS),
        ("watchdogs.beam.enabled", None, FileKind.PROFILE),
    ],
)
def test_scope_and_file_kind_follow_the_registry_and_handle_table(target, scope, kind):
    assert scope_of(target) == scope
    assert file_kind_of(target) is kind


def test_an_unknown_target_is_refused():
    with pytest.raises(ChangeModelError):
        file_kind_of("nonsense.key.x")
    with pytest.raises(ChangeModelError):
        Line.draft("nonsense.key.x", None, 1)


# -- lines -------------------------------------------------------------------


def test_a_draft_line_is_keyed_by_its_handle_and_derives_its_file():
    line = Line.draft(TOOL, "always", "skip", marks=["loosens"])
    assert line.id == line.handle == TOOL
    assert line.state is RequesterState.DRAFT
    assert line.scope is Scope.LOGIN and line.file_kind is FileKind.PERSON
    assert line.drafted_by is DraftedBy.PERSON
    assert line.marks == frozenset({"loosens"})
    assert line.reason == "" and line.source_fact is None and line.send_verdict is None


def test_a_line_id_other_than_its_handle_is_refused():
    line = Line.draft(TOOL, "always", "skip")
    with pytest.raises(ChangeModelError):
        dataclasses.replace(line, id="other")


def test_unknown_marks_and_states_are_refused():
    with pytest.raises(ChangeModelError):
        Line.draft(TOOL, "always", "skip", marks={"widens"})
    line = Line.draft(TOOL, "always", "skip")
    with pytest.raises(ChangeModelError):
        dataclasses.replace(line, state="accepted")  # a decision-side state


def test_line_values_are_frozen():
    line = Line.draft(LIMIT, None, {"min_value": 0, "tags": [1, 2]})
    with pytest.raises(TypeError):
        line.new["min_value"] = 5
    assert line.new["tags"] == (1, 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        line.reason = "x"  # type: ignore[misc]
    hash(line.marks)


def test_drafted_by_assistant_is_sticky_across_operator_edits():
    line = Line.draft(TOOL, "always", "skip")
    merged = line.edited(by=DraftedBy.ASSISTANT, new="selective")
    assert merged.drafted_by is DraftedBy.ASSISTANT and merged.new == "selective"
    after = merged.edited(by=DraftedBy.PERSON, reason="I need it", new="skip")
    assert after.drafted_by is DraftedBy.ASSISTANT
    assert after.reason == "I need it"
    assert line.edited(by=DraftedBy.PERSON, reason="x").drafted_by is DraftedBy.PERSON


@pytest.mark.parametrize("name", ["id", "handle", "drafted_by"])
def test_an_edit_cannot_change_the_target_or_clear_the_tag(name):
    line = Line.draft(TOOL, "always", "skip", by=DraftedBy.ASSISTANT)
    with pytest.raises(ChangeModelError, match=f"cannot change a line's {name}"):
        line.edited(by=DraftedBy.PERSON, **{name: "person"})


# -- line hash ---------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"old": "selective"},
        {"new": "selective"},
        {"reason": "another"},
        {"drafted_by": DraftedBy.ASSISTANT},
        {"source_fact": {"value": "skip"}},
        {"send_verdict": {"ok": True}},
    ],
    ids=lambda change: next(iter(change)),
)
def test_line_hash_covers_requester_content(change):
    line = _sent()
    assert line_hash(line) != line_hash(dataclasses.replace(line, **change))


@pytest.mark.parametrize(
    "change",
    [{"state": RequesterState.WITHDRAWN}, {"marks": frozenset({"tightens"})}],
    ids=lambda change: next(iter(change)),
)
def test_line_hash_ignores_what_is_not_requester_content(change):
    line = _sent()
    assert line_hash(line) == line_hash(dataclasses.replace(line, **change))


def test_line_hash_is_independent_of_key_order_and_list_spelling():
    a = Line.draft(LIMIT, None, {"min_value": 0.0, "max_value": 1.0, "tags": [1]})
    b = Line.draft(LIMIT, None, {"tags": (1,), "max_value": 1.0, "min_value": 0.0})
    assert line_hash(a) == line_hash(b)
    assert line_hash(a).startswith("sha256:")


# -- requests ----------------------------------------------------------------


def test_a_request_holds_one_line_per_target():
    line = Line.draft(TOOL, "always", "skip")
    with pytest.raises(ChangeModelError):
        Request(id="r1", sender="alice", created="2026-12-08T00:00:00Z", lines=(line, line))
    request = Request(id="r1", sender="alice", created="2026-12-08T00:00:00Z", lines=[line])
    assert request.lines == (line,)
    assert request.line(TOOL) is line and request.line("x") is None


# -- decisions ---------------------------------------------------------------


def test_base_fact_may_be_unchecked_an_object_or_null():
    line = _sent()
    assert _decision(line, base_fact=UNCHECKED).base_fact == UNCHECKED
    checked = _decision(line, base_fact={"value": "always"})
    assert checked.base_fact["value"] == "always"
    assert _decision(line, DecisionState.DECLINED, reason="no").base_fact is None
    with pytest.raises(ChangeModelError):
        _decision(line, base_fact="always")


@pytest.mark.parametrize("url", ["https://forge.example/pr/1", "http://forge.local/mr/2"])
def test_pull_request_urls_must_be_http(url):
    assert _decision(_sent(), DecisionState.IN_PULL_REQUEST, url=url, branch="b").url == url


@pytest.mark.parametrize(
    "url",
    ["javascript:alert(1)", "file:///etc/passwd", "ftp://x/y", "https://", "//forge/pr/1", ""],
)
def test_other_pull_request_urls_are_refused(url):
    with pytest.raises(ChangeModelError):
        _decision(_sent(), DecisionState.IN_PULL_REQUEST, url=url)


def test_a_url_exactly_when_in_a_pull_request():
    with pytest.raises(ChangeModelError):
        _decision(_sent(), DecisionState.IN_PULL_REQUEST)
    with pytest.raises(ChangeModelError):
        _decision(_sent(), DecisionState.ACCEPTED, url="https://forge/pr/1")


def test_preparing_records_branch_and_start():
    with pytest.raises(ChangeModelError):
        _decision(_sent(), DecisionState.PREPARING)
    d = _decision(
        _sent(),
        DecisionState.PREPARING,
        branch="settings/r1",
        preparing_since="2026-12-08T01:00:00Z",
    )
    assert d.branch == "settings/r1"


def test_decision_states_are_decision_side_only():
    with pytest.raises(ChangeModelError):
        _decision(_sent(), "sent")


# -- effective state ---------------------------------------------------------


def test_no_decision_reads_as_the_requester_state():
    line = _sent()
    assert effective_state(line, None) is RequesterState.SENT


@pytest.mark.parametrize("state", list(DecisionState))
def test_a_matching_decision_on_a_sent_line_wins(state):
    line = _sent()
    fields = {}
    if state is DecisionState.IN_PULL_REQUEST:
        fields = {"url": "https://forge/pr/1", "branch": "b"}
    if state is DecisionState.PREPARING:
        fields = {"branch": "b", "preparing_since": "t"}
    assert effective_state(line, _decision(line, state, **fields)) is state


def test_a_decision_is_void_once_the_line_content_changes():
    line = _sent()
    decision = _decision(line)
    edited = line.edited(by=DraftedBy.PERSON, reason="changed my mind")
    assert effective_state(edited, decision) is RequesterState.SENT
    tagged = line.edited(by=DraftedBy.ASSISTANT)
    assert effective_state(tagged, decision) is RequesterState.SENT


def test_a_decision_on_a_withdrawn_or_draft_line_is_void():
    line = _sent()
    decision = _decision(line)
    assert effective_state(dataclasses.replace(line, state=RequesterState.WITHDRAWN), decision) is (
        RequesterState.WITHDRAWN
    )
    assert (
        effective_state(dataclasses.replace(line, state=RequesterState.DRAFT), decision)
        is RequesterState.DRAFT
    )


def test_marks_changes_do_not_void_a_decision():
    line = _sent()
    decision = _decision(line)
    assert (
        effective_state(dataclasses.replace(line, marks=frozenset()), decision)
        is DecisionState.ACCEPTED
    )


def test_a_decision_on_another_line_is_an_error():
    other = _sent("approval.tools.an_app_tool")
    with pytest.raises(ChangeModelError):
        effective_state(_sent(), _decision(other))


# -- JSON --------------------------------------------------------------------


def _request() -> Request:
    tool = _sent(send_verdict={"ok": True}).edited(by=DraftedBy.ASSISTANT)
    limit = Line.draft(LIMIT, None, ROW, marks={"loosens", "acts_outside"}, reason="new channel")
    gone = Line.draft("watchdogs.beam.enabled", True, False, marks={"loosens"})
    return Request(
        id="r1", sender="alice", created="2026-12-08T00:00:00Z", lines=(tool, limit, gone)
    )


def test_a_request_round_trips_through_json_text():
    request = _request()
    doc = dump_request(request)
    assert doc["schema"] == SCHEMA
    again = load_request(json.loads(json.dumps(doc)))
    assert again == request
    assert [line_hash(line) for line in again.lines] == [line_hash(line) for line in request.lines]
    assert doc["lines"][1]["marks"] == ["loosens", "acts_outside"]
    assert doc["lines"][0]["drafted_by"] == "assistant"
    assert doc["lines"][2]["scope"] is None and doc["lines"][2]["file_kind"] == "profile"


def test_decisions_round_trip_through_json_text():
    request = _request()
    tool, limit, _ = request.lines
    decisions = (
        _decision(
            tool,
            DecisionState.IN_PULL_REQUEST,
            url="https://forge/pr/9",
            branch="b",
            base_fact=UNCHECKED,
        ),
        _decision(limit, DecisionState.DECLINED, reason="not now", marks={"loosens"}),
    )
    doc = dump_decisions("r1", decisions)
    assert doc["schema"] == SCHEMA
    request_id, again = load_decisions(json.loads(json.dumps(doc)))
    assert request_id == "r1" and again == decisions
    assert again[0].base_fact == UNCHECKED


def test_decisions_documents_file_one_request_and_one_decision_per_line():
    line = _sent()
    with pytest.raises(ChangeModelError):
        dump_decisions("r2", [_decision(line)])
    with pytest.raises(ChangeModelError):
        dump_decisions("r1", [_decision(line), _decision(line, DecisionState.DECLINED)])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(schema=SCHEMA + 1),
        lambda d: d.pop("schema"),
        lambda d: d.update(extra=1),
        lambda d: d["lines"][0].pop("handle"),
        lambda d: d["lines"][0].update(colour="red"),
        lambda d: d["lines"][0].update(state="in_pull_request"),
        lambda d: d["lines"][0].update(marks="loosens"),
        lambda d: d.update(lines={}),
        lambda d: d.update(sender=""),
    ],
)
def test_a_request_document_of_another_schema_or_shape_is_refused(mutate):
    doc = json.loads(json.dumps(dump_request(_request())))
    mutate(doc)
    with pytest.raises(ChangeModelError):
        load_request(doc)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(schema=0),
        lambda d: d["decisions"][0].update(url="javascript:x"),
        lambda d: d["decisions"][0].update(state="withdrawn"),
        lambda d: d["decisions"][0].pop("line_hash"),
        lambda d: d["decisions"][0].update(request_id="r2"),
    ],
)
def test_a_decisions_document_of_another_schema_or_shape_is_refused(mutate):
    line = _sent()
    doc = json.loads(
        json.dumps(
            dump_decisions(
                "r1",
                [_decision(line, DecisionState.IN_PULL_REQUEST, url="https://f/1", branch="b")],
            )
        )
    )
    mutate(doc)
    with pytest.raises(ChangeModelError):
        load_decisions(doc)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param({"min_value": float("nan")}, "is not a JSON number", id="nan"),
        pytest.param({1: "x"}, "key must be text", id="non-text-key"),
        pytest.param(object(), "is not a JSON value", id="object"),
    ],
)
def test_non_json_values_are_refused(value, match):
    with pytest.raises(ChangeModelError, match=match):
        Line.draft(LIMIT, None, value)
