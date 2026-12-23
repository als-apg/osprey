"""Agentic e2e: the graph answers a sector question by place path and position.

A deployment built from the ``demo`` preset, its store seeded with
the graph view the build writes, and an operator asking which beam position
monitors sit in one section and in what order the beam meets them. The graph
holds the answer as facts — each device's ``placePath``, ``sectionCode`` and
``sPositionM`` — so the agent has only to read them: under ``SR/`` in section
``SECT1`` the monitors are BPM01 to BPM06, at the positions of
:data:`SECTOR_BPMS`.

The deployment, the store and the seeding are the graph smoke's own fixtures
(:mod:`tests.e2e.test_graph_mcp_smoke`), so both questions are asked of a
corpus that reached the store by the same path.

The grade is deterministic: the answer names all six monitors, in position
order, and gives each one's position. :func:`listed_in_order` and
:func:`missing_positions` are that grade, and the offline ``-k floor`` tests
run them against hand-written prose with no Docker, no API key and no agent
session::

    uv run pytest tests/e2e/test_sector_bpms_agentic.py -k floor
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from osprey.agent_runner import expected_mcp_servers
from tests.e2e.sdk_helpers import HAS_SDK, is_claude_code_available, render_dir, run_sdk_query
from tests.e2e.test_graph_mcp_smoke import (  # noqa: F401 - fixtures used by name
    graph_project,
    graph_smoke_plugin_dir,
    graph_store_port,
)

logger = logging.getLogger(__name__)

#: The monitors under ``SR/`` whose section code is ``SECT1``, ordered by
#: ``sPositionM`` (metres), as the demo build's graph view holds them.
SECTOR_BPMS: tuple[tuple[str, float], ...] = (
    ("BPM01", 4.800),
    ("BPM02", 6.287),
    ("BPM03", 8.800),
    ("BPM04", 11.177),
    ("BPM05", 13.690),
    ("BPM06", 14.499),
)

#: Operator-style: it names a section and a kind of device, and nothing the
#: agent could pattern-match onto a tool.
OPERATOR_PROMPT = (
    "Which beam position monitors sit in section SECT1 under SR, in the order the "
    "beam meets them, and where along the beam path is each one?"
)

_BPM_NAME = re.compile(r"\bBPM\s*0*(\d+)\b", re.IGNORECASE)


def mentions(text: str) -> list[str]:
    """Every mention of a monitor in *text*, in order, by canonical name.

    ``BPM 1``, ``bpm01`` and ``SR/BPM01`` all name ``BPM01``.
    """
    return [f"BPM{int(match.group(1)):02d}" for match in _BPM_NAME.finditer(text)]


def listed_in_order(text: str, expected: list[str]) -> bool:
    """Whether *text* somewhere mentions the *expected* monitors one after another, in that order.

    Mentions of other monitors and repeats of the one just mentioned are passed
    over. So a listing in the right order passes whatever summary or range
    sentence stands before or after it ("from BPM01 to BPM06", "BPM01 through
    BPM06"), and such a sentence alone, a listing in another order, or one that
    leaves a monitor out does not.

    Args:
        text: The agent's prose.
        expected: The monitors' canonical names, in beam order.

    Returns:
        True when the expected sequence is a run of consecutive mentions.
    """
    run: list[str] = []
    for name in mentions(text):
        if name in expected and (not run or run[-1] != name):
            run.append(name)
    width = len(expected)
    return any(run[i : i + width] == expected for i in range(len(run) - width + 1))


_NUMBER = re.compile(r"\d+(?:\.\d+)?")

#: Half-width of the band a stated position must fall in, in metres: it takes
#: an answer rounded to one decimal and nothing coarser.
POSITION_BAND_M = 0.05


def missing_positions(text: str) -> list[str]:
    """The monitors of :data:`SECTOR_BPMS` whose position *text* never states.

    A position counts as stated when some number in *text* lies within
    :data:`POSITION_BAND_M` of it, read as metres or as millimetres.

    Args:
        text: The agent's prose.

    Returns:
        The canonical names whose position no number in *text* matches.
    """
    numbers = [float(n) for n in _NUMBER.findall(text)]
    return [
        name
        for name, s in SECTOR_BPMS
        if not any(
            abs(n - s) <= POSITION_BAND_M or abs(n - s * 1000) <= POSITION_BAND_M * 1000
            for n in numbers
        )
    ]


def _expected() -> list[str]:
    return [name for name, _ in SECTOR_BPMS]


@pytest.mark.slow
@pytest.mark.agentic(
    tier=1,
    title="List a sector's BPMs",
    asks="Which BPMs sit in sector 1 of the storage ring, in beam order, and where?",
    passes_if="all six BPMs, in beam order, each at its position",
)
@pytest.mark.requires_als_apg
@pytest.mark.skipif(not HAS_SDK, reason="claude_agent_sdk not installed")
@pytest.mark.skipif(not is_claude_code_available(), reason="claude CLI not available")
@pytest.mark.asyncio
async def test_the_agent_names_the_sector_bpms_by_position(
    graph_project: Path,  # noqa: F811
) -> None:
    """The agent reaches the graph and names BPM01 to BPM06 in position order, with positions."""
    render = render_dir(graph_project)
    assert "graph" in expected_mcp_servers(render), (
        "the readiness barrier would not wait for the graph server — .mcp.json "
        f"declares {sorted(expected_mcp_servers(render))}"
    )

    result = await run_sdk_query(graph_project, OPERATOR_PROMPT, max_turns=14, max_budget_usd=1.5)
    prose = "\n".join(result.text_blocks).strip()
    logger.info("tools called: %s", result.tool_names)

    # The barrier's snapshot tells an unconnected server (infrastructure)
    # apart from an agent that never reached the graph (model).
    graph_status = next(
        (s.get("status") for s in result.mcp_servers if s.get("name") == "graph"), None
    )
    assert graph_status == "connected", (
        f"the graph MCP server never reached 'connected' (status={graph_status!r}); "
        f"full snapshot: {[(s.get('name'), s.get('status')) for s in result.mcp_servers]}. "
        "This is an infrastructure failure, not a model miss."
    )

    graph_calls = [
        t for t in result.tool_traces if t.name.startswith("mcp__graph__") and not t.is_error
    ]
    assert graph_calls, (
        f"the agent answered without a successful graph call. Tools called: {result.tool_names}"
        f"\nprose:\n{prose}"
    )

    assert listed_in_order(prose, _expected()), (
        f"the answer mentions {mentions(prose)} and nowhere lists {_expected()} one after "
        f"another, the order the section holds them in by position\nprose:\n{prose}"
    )

    missing = missing_positions(prose)
    assert not missing, (
        f"the answer gives no position within {POSITION_BAND_M} m of the graph's "
        f"sPositionM for {missing}; expected {dict(SECTOR_BPMS)}\nprose:\n{prose}"
    )


# ---------------------------------------------------------------------------
# Offline dry-verification of the grade.
# ---------------------------------------------------------------------------

_ALL_SIX = ["BPM01", "BPM02", "BPM03", "BPM04", "BPM05", "BPM06"]

#: ``(case, prose, whether it lists all six in beam order)``.
_FLOOR_CASES: list[tuple[str, str, bool]] = [
    (
        "table",
        "| SR/BPM01 | 4.800 m |\n| SR/BPM02 | 6.287 m |\n| SR/BPM03 | 8.800 m |\n"
        "| SR/BPM04 | 11.177 m |\n| SR/BPM05 | 13.690 m |\n| SR/BPM06 | 14.499 m |",
        True,
    ),
    (
        "spaced_and_lowercase",
        "bpm 1 first, then BPM 2, bpm03, BPM04, BPM05 and finally bpm6",
        True,
    ),
    ("out_of_order", "BPM02, BPM01, BPM03, BPM04, BPM05, BPM06", False),
    ("one_missing", "BPM01, BPM02, BPM03, BPM05, BPM06", False),
    (
        "range_lead_in_then_listing",
        "BPM01 to BPM06 sit in SECT1: BPM01 at 4.8 m, BPM02 at 6.287 m, BPM03 at 8.8 m, "
        "BPM04 at 11.177 m, BPM05 at 13.69 m, BPM06 at 14.499 m",
        True,
    ),
    (
        # The answer a live run gave: a summary sentence naming both ends with
        # their positions, then the table, each later row naming its monitor twice.
        "ends_with_positions_then_table",
        "Six beam position monitors sit in SR section SECT1, from SR/BPM01 at 4.8 m to "
        "SR/BPM06 at 14.499 m along the beam path.\n\n"
        "| 1 | SR/BPM01 | 4.80000 | `SR:DIAG:BPM:01:POSITION:X` |\n"
        "| 2 | SR/BPM02 | 6.28686 | (same pattern, BPM 02) |\n"
        "| 3 | SR/BPM03 | 8.79990 | (same pattern, BPM 03) |\n"
        "| 4 | SR/BPM04 | 11.17693 | (same pattern, BPM 04) |\n"
        "| 5 | SR/BPM05 | 13.68997 | (same pattern, BPM 05) |\n"
        "| 6 | SR/BPM06 | 14.49874 | (same pattern, BPM 06) |",
        True,
    ),
    (
        "listing_then_closing_summary",
        "BPM01, BPM02, BPM03, BPM04, BPM05, BPM06. The beam meets BPM01 first and BPM06 last.",
        True,
    ),
    (
        "another_monitor_named_in_passing",
        "BPM01, BPM02, BPM03 (BPM07 is in the next section), BPM04, BPM05, BPM06",
        True,
    ),
    (
        "range_lead_in_then_listing_out_of_order",
        "BPM01\u2013BPM06: BPM02, BPM01, BPM03, BPM04, BPM05, BPM06",
        False,
    ),
    (
        "ends_with_positions_then_table_out_of_order",
        "From SR/BPM01 at 4.8 m to SR/BPM06 at 14.499 m.\n"
        "| SR/BPM01 |\n| SR/BPM03 |\n| SR/BPM02 |\n| SR/BPM04 |\n| SR/BPM05 |\n| SR/BPM06 |",
        False,
    ),
    (
        "ends_with_positions_then_table_one_missing",
        "From SR/BPM01 at 4.8 m to SR/BPM06 at 14.499 m.\n"
        "| SR/BPM01 |\n| SR/BPM02 |\n| SR/BPM03 |\n| SR/BPM05 |\n| SR/BPM06 |",
        False,
    ),
    ("range_only", "SECT1 under SR/ holds SR/BPM01 through SR/BPM06.", False),
    (
        "ends_with_positions_only",
        "Six monitors, from SR/BPM01 at 4.8 m to SR/BPM06 at 14.499 m along the beam path.",
        False,
    ),
]


@pytest.mark.harness_benchmark
@pytest.mark.parametrize(
    ("prose", "passes"),
    [pytest.param(prose, passes, id=f"floor-{case}") for case, prose, passes in _FLOOR_CASES],
)
def test_floor_listed_in_order(prose: str, passes: bool) -> None:
    assert listed_in_order(prose, _ALL_SIX) is passes


#: ``(case, prose, the monitors whose position it leaves out)``.
_POSITION_FLOOR_CASES: list[tuple[str, str, list[str]]] = [
    ("no_positions", "BPM01, BPM02, BPM03, BPM04, BPM05, BPM06", _ALL_SIX),
    (
        "one_off_by_a_metre",
        "BPM01 4.800 m, BPM02 6.287 m, BPM03 9.800 m, BPM04 11.177 m, "
        "BPM05 13.690 m, BPM06 14.499 m",
        ["BPM03"],
    ),
    (
        "rounded_to_centimetres",
        "BPM01 4.80 m, BPM02 6.29 m, BPM03 8.80 m, BPM04 11.18 m, BPM05 13.69 m, BPM06 14.50 m",
        [],
    ),
    (
        "rounded_to_decimetres",
        "BPM01 4.8 m, BPM02 6.3 m, BPM03 8.8 m, BPM04 11.2 m, BPM05 13.7 m, BPM06 14.5 m",
        [],
    ),
    (
        "millimetres",
        "BPM01 4800 mm, BPM02 6287 mm, BPM03 8800 mm, BPM04 11177 mm, "
        "BPM05 13690 mm, BPM06 14499 mm",
        [],
    ),
    *[
        (case, prose, [])
        for case, prose, _ in _FLOOR_CASES
        if case in ("table", "range_lead_in_then_listing", "ends_with_positions_then_table")
    ],
]


@pytest.mark.harness_benchmark
@pytest.mark.parametrize(
    ("prose", "missing"),
    [
        pytest.param(prose, missing, id=f"floor-{case}")
        for case, prose, missing in _POSITION_FLOOR_CASES
    ],
)
def test_floor_missing_positions(prose: str, missing: list[str]) -> None:
    assert missing_positions(prose) == missing


@pytest.mark.harness_benchmark
def test_floor_mentions_are_canonical_and_keep_repeats() -> None:
    assert mentions("bpm 1, SR/BPM02, BPM 02 and BPM6") == ["BPM01", "BPM02", "BPM02", "BPM06"]
