"""The no-effect lines ``scenario-files.rst`` shows are the lines ``osprey sim`` prints.

Each ``text`` block on the page that says "no effect" is one line of
:meth:`osprey.simulation.no_effect.NoEffect.line`, in the parentheses the CLI
prints it in. The test builds the view entry the block describes and compares
the printed line with the block, so a change to the wording on either side
fails here.
"""

from __future__ import annotations

from pathlib import Path

from osprey.simulation.no_effect import without_effect
from osprey_connectors.simulation.view import INACTIVE_NOT_SIMULATED
from tests.docs._rst_blocks import code_blocks

_PAGE = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "source"
    / "reference"
    / "configuration"
    / "scenario-files.rst"
)

#: The scenario the page's examples describe: one error and two faults on LTB.
_LINE_GONE = {
    "errors": {
        "LTB": {
            "targets": {"LTB:Q1": {"dx": 1.0e-4}},
            "stated": ["devices.LTB/Q1"],
            "inactive": INACTIVE_NOT_SIMULATED,
        }
    },
    "inactive_channel_faults": {
        address: {"fault": "unreachable", "inactive": INACTIVE_NOT_SIMULATED, "model": "LTB"}
        for address in ("LTB:Q1:SP", "LTB:Q2:SP")
    },
}


def test_the_pages_no_effect_lines_are_the_printed_lines() -> None:
    shown = [
        block
        for block in code_blocks(_PAGE.read_text(encoding="utf-8"), "text")
        if "no effect" in block
    ]
    printed = [
        f"({item.line()})" for item in without_effect({"line-gone": _LINE_GONE}, ["line-gone"])
    ]

    assert shown == printed
