"""The channel-finder delegation judge, exercised on traces the product makes.

``tests/e2e/channel_finder_judge.py`` decides whether a live channel-finder run
passes: no tool erred save a refusal of the agent's input that the agent
corrected, and the final answer names every storage-ring horizontal BPM address
and no other facility address. Each tool result below is the text the real tool
produces over a small real index, so the verdicts are pinned without an agent.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import PropertyMock, patch

import pytest
from fastmcp.exceptions import ToolError

from osprey.facility.views.channel_finder import hierarchical_document
from osprey.mcp_server.channel_finder_hierarchical.server_context import (
    initialize_cf_hier_context,
    reset_cf_hier_context,
)
from osprey.services.channel_finder.databases.hierarchical import HierarchicalChannelDatabase
from osprey_facility.records import FacilityRecords
from tests.e2e.channel_finder_judge import (
    BUILD_CHANNELS,
    GET_OPTIONS,
    expected_horizontal_bpms,
    judge_channel_finder_run,
)
from tests.mcp_server.conftest import get_tool_fn

_DATABASE = (
    "osprey.mcp_server.channel_finder_hierarchical.server_context.ChannelFinderHierContext.database"
)

DELEGATION = "toolu_channel_finder"

#: Every test calls the real tools, which answer from the index ``database`` serves.
pytestmark = pytest.mark.usefixtures("database")

#: Two storage-ring sectors of one BPM each, a second ring, and the BPM signals
#: a wrong answer would name instead: the other plane and the golden reference.
FACILITY: dict[str, Any] = {
    "places": [
        {"id": "SR", "level": "machine", "names": ["storage ring"]},
        {"id": "SR/S1", "level": "sector"},
        {"id": "SR/S2", "level": "sector"},
        {"id": "BR", "level": "machine"},
    ],
    "devices": [
        {"id": "SR/BPM1", "class": "BeamPositionMonitor", "place": "SR/S1"},
        {"id": "SR/BPM2", "class": "BeamPositionMonitor", "place": "SR/S2"},
        {"id": "BR/BPM1", "class": "BeamPositionMonitor", "place": "BR"},
    ],
    "channels": [
        {"id": "SR:BPM1:X", "on": {"device": "SR/BPM1"}, "signal": "position_x_readback"},
        {"id": "SR:BPM1:Y", "on": {"device": "SR/BPM1"}, "signal": "position_y_readback"},
        {
            "id": "SR:BPM1:GOLDEN:X",
            "on": {"device": "SR/BPM1"},
            "signal": "position_x_golden_readback",
        },
        {"id": "SR:BPM2:X", "on": {"device": "SR/BPM2"}, "signal": "position_x_readback"},
        {"id": "BR:BPM1:X", "on": {"device": "BR/BPM1"}, "signal": "position_x_readback"},
    ],
}

MACHINE = {"machine": "SR"}
SECTORS = {**MACHINE, "sector": ["S1", "S2"]}
CLASS = {**SECTORS, "class": "BeamPositionMonitor"}
DEVICES = {**CLASS, "device": ["SR/BPM1", "SR/BPM2"]}
LEAF = {**DEVICES, "leaf": "position_x_readback"}


@pytest.fixture
def records() -> FacilityRecords:
    return FacilityRecords(FACILITY)


@pytest.fixture
def database(tmp_path, monkeypatch, records) -> HierarchicalChannelDatabase:
    """The index a build writes for :data:`FACILITY`, served by the hierarchical tools."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yml").write_text("{}")
    path = tmp_path / "hierarchical.json"
    path.write_text(json.dumps(hierarchical_document(records)), encoding="utf-8")
    db = HierarchicalChannelDatabase(str(path))
    reset_cf_hier_context()
    initialize_cf_hier_context()
    with patch(_DATABASE, new_callable=PropertyMock, return_value=db):
        yield db
    reset_cf_hier_context()


def _trace(name: str, **fields: Any) -> SimpleNamespace:
    base = {
        "input": {},
        "tool_use_id": None,
        "parent_tool_use_id": DELEGATION,
        "result": None,
        "is_error": False,
    }
    return SimpleNamespace(name=name, **{**base, **fields})


def _delegation() -> SimpleNamespace:
    return _trace(
        "Agent",
        input={"subagent_type": "channel-finder"},
        tool_use_id=DELEGATION,
        parent_tool_use_id=None,
    )


def _call(name: str, **arguments: Any) -> SimpleNamespace:
    """The trace of one channel-finder call, with the result the real tool answers."""
    if name == GET_OPTIONS:
        from osprey.mcp_server.channel_finder_hierarchical.tools.get_options import (
            get_options as tool,
        )
    else:
        from osprey.mcp_server.channel_finder_hierarchical.tools.build_channels import (
            build_channels as tool,
        )
    try:
        answer = get_tool_fn(tool)(**arguments)
    except ToolError as exc:
        return _trace(name, input=arguments, result=str(exc), is_error=True)
    return _trace(name, input=arguments, result=answer)


def _options(level: str, selections: dict[str, Any]) -> SimpleNamespace:
    return _call(GET_OPTIONS, level=level, selections=selections)


def _build(selections: dict[str, Any] = LEAF) -> SimpleNamespace:
    return _call(BUILD_CHANNELS, selections=selections)


def _clean() -> list[SimpleNamespace]:
    return [
        _options("machine", {}),
        _options("sector", MACHINE),
        _options("class", SECTORS),
        _options("device", CLASS),
        _options("leaf", DEVICES),
        _build(),
    ]


def _refused() -> SimpleNamespace:
    trace = _options("class", MACHINE)
    assert trace.is_error, trace.result
    return trace


def _run(traces: list[SimpleNamespace], answer: str | None) -> SimpleNamespace:
    final = None if answer is None else SimpleNamespace(result=answer, is_error=False)
    return SimpleNamespace(tool_traces=[_delegation(), *traces], result=final)


def _answer(addresses: set[str] | frozenset[str]) -> str:
    return "\n".join(f"- `{address}`" for address in sorted(addresses))


def _judge(run, records) -> list[str]:
    return judge_channel_finder_run(run, records, expected_horizontal_bpms(records))


def test_the_expected_set_is_the_storage_ring_horizontal_bpm_readbacks(records):
    assert expected_horizontal_bpms(records) == {"SR:BPM1:X", "SR:BPM2:X"}


def test_a_clean_run_with_a_correct_answer_passes(records):
    expected = expected_horizontal_bpms(records)

    assert _judge(_run(_clean(), _answer(expected)), records) == []


def test_a_level_order_refusal_then_a_repaired_request_and_a_correct_answer_passes(records):
    expected = expected_horizontal_bpms(records)
    refused = _refused()
    traces = [
        refused,
        _options("sector", MACHINE),
        _options("class", SECTORS),
        _options("device", CLASS),
        _options("leaf", DEVICES),
        _build(),
    ]

    assert _judge(_run(traces, _answer(expected)), records) == []


def test_an_unoffered_name_refused_then_corrected_passes(records):
    """A name the level does not offer is refused; the next request names an offered one."""
    expected = expected_horizontal_bpms(records)
    no_node = _options("sector", {"machine": "NOPE"})
    no_class = _options("device", {**MACHINE, "sector": "S1", "class": "Dipole"})
    bad_build = _build({**LEAF, "nope": "x"})
    assert no_node.is_error and no_class.is_error and bad_build.is_error

    for erring in (no_node, no_class, bad_build):
        assert _judge(_run([erring, *_clean()], _answer(expected)), records) == []


def test_a_refusal_the_agent_never_corrects_does_not_fail(records):
    """A refused request after the last successful one of that tool decides nothing."""
    expected = expected_horizontal_bpms(records)
    probe = _options("device", {**MACHINE, "sector": "S1", "class": "Dipole"})
    assert probe.is_error

    assert _judge(_run([*_clean(), probe], _answer(expected)), records) == []


def test_a_fault_of_the_stack_fails(records):
    expected = expected_horizontal_bpms(records)
    crashed = _trace(
        GET_OPTIONS,
        input={"level": "machine"},
        result=json.dumps(
            {
                "error": True,
                "error_type": "internal_error",
                "error_message": "Failed to get options: boom",
                "suggestions": [],
            }
        ),
        is_error=True,
    )

    failures = _judge(_run([crashed, *_clean()], _answer(expected)), records)

    assert any("internal_error" in failure for failure in failures), failures


def test_a_wrong_final_answer_fails(records):
    expected = expected_horizontal_bpms(records)
    one_short = set(sorted(expected)[1:])
    with_golden = {*expected, "SR:BPM1:GOLDEN:X"}

    for answer in (_answer(one_short), _answer(with_golden), None, ""):
        failures = _judge(_run(_clean(), answer), records)

        assert failures, answer
    assert any(
        "SR:BPM1:GOLDEN:X" in failure
        for failure in _judge(_run(_clean(), _answer(with_golden)), records)
    )
    assert any(
        sorted(expected)[0] in failure
        for failure in _judge(_run(_clean(), _answer(one_short)), records)
    )


def test_an_address_inside_a_longer_token_is_not_named(records):
    expected = expected_horizontal_bpms(records)
    answer = " ".join(f"{address}:SUFFIX" for address in sorted(expected))

    assert _judge(_run(_clean(), answer), records)


def test_a_note_on_what_was_left_out_does_not_count_as_an_answer(records):
    """The report format asks for left-out siblings in the prose above the list."""
    expected = expected_horizontal_bpms(records)
    note = "Each BPM also carries SR:BPM1:GOLDEN:X; the booster's BR:BPM1:X is left out."

    assert _judge(_run(_clean(), f"{note}\n\n{_answer(expected)}"), records) == []


def test_an_extra_address_in_the_list_fails_however_it_is_written(records):
    expected = expected_horizontal_bpms(records)
    extra = "SR:BPM1:GOLDEN:X"
    first, second = sorted(expected)
    for answer in (
        f"{_answer(expected)}\n- {extra}",
        f"{_answer(expected)}\n1. {extra}",
        f"| PV |\n|---|\n| {first} |\n| {second} |\n| {extra} |",
        f"```\n{first}\n{second}\n{extra}\n```",
        f"{first}, {second}, {extra}",
        f"{first}\n{second}, {extra}",
    ):
        failures = _judge(_run(_clean(), answer), records)

        assert any(extra in failure for failure in failures), answer
