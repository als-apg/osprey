"""The verdict on a channel-finder delegation run: what the agent answered, and how.

The run asks for the addresses of the storage ring's horizontal beam position
monitors. It passes when:

- no tool call met a fault of the stack (the shared check,
  :func:`tests.e2e.tool_errors.assert_no_tool_errors`); an options request the
  finder refuses, or arguments a tool's signature refuses
  (:func:`tests.e2e.tool_errors.argument_validation_error`), is counted and
  decides nothing;
- the final answer names every address of the expected set, and its list of
  addresses names no other address of the facility file.

The list is every list item, table row and code-block line of the answer, and
every other line that names an expected address. A prose line that names only
other addresses is a note on what was left out, which the channel-finder's
report format asks for above the list, and is not counted as an answer.

The expected set is read from the facility definition the render holds
(:func:`expected_horizontal_bpms`), never typed.
"""

from __future__ import annotations

import re
from typing import Any

from osprey_facility.records import ChannelSelection, FacilityRecords
from osprey_facility.schema._generated.core import SignalRoleEnum
from tests.e2e.tool_errors import argument_validation_error, assert_no_tool_errors

CHANNEL_FINDER_TOOLS = "mcp__channel-finder__"
GET_OPTIONS = f"{CHANNEL_FINDER_TOOLS}get_options"
BUILD_CHANNELS = f"{CHANNEL_FINDER_TOOLS}build_channels"

#: The place the run's question names, as the facility file's ``names`` holds it.
RING = "storage ring"

#: A run of characters an address token is made of; dots at its ends are punctuation.
_TOKEN = re.compile(r"[\w:.\-]+")

#: A Markdown list item or table row.
_LIST_LINE = re.compile(r"\s*(?:[-*+]|\d+[.)]|\|)\s")


def expected_horizontal_bpms(records: FacilityRecords) -> frozenset[str]:
    """The horizontal beam position readback addresses at the place named :data:`RING`."""
    places = [record.id for _match, record in records.lookup(RING) if record.kind == "place"]
    assert len(places) == 1, f"the facility file names {len(places)} places {RING!r}: {places}"
    selection = ChannelSelection(place=places[0], signal=SignalRoleEnum.position_x_readback.value)
    return frozenset(str(channel["id"]) for channel in records.select_channels(selection))


def judge_channel_finder_run(
    result: Any,
    records: FacilityRecords,
    expected: frozenset[str],
) -> list[str]:
    """The reasons the channel-finder run *result* fails; empty when it passes."""
    failures: list[str] = []
    try:
        assert_no_tool_errors(result, exempt=argument_validation_error)
    except AssertionError as exc:
        failures.append(str(exc))

    final = getattr(result, "result", None)
    if final is None:
        failures.append("no ResultMessage received")
        return failures
    text = final.result or ""
    if not text.strip():
        failures.append("the run gave no final answer")
        return failures
    named: set[str] = set()
    listed: set[str] = set()
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        tokens = {token.strip(".") for token in _TOKEN.findall(line)}
        named |= tokens
        if in_code or _LIST_LINE.match(line) or tokens & expected:
            listed |= tokens
    missing = sorted(expected - named)
    extra = sorted((listed & records.ids("channel")) - expected)
    if missing:
        failures.append(f"the answer leaves out {len(missing)} expected address(es): {missing}")
    if extra:
        failures.append(f"the answer names {len(extra)} address(es) outside the set: {extra}")
    return failures
