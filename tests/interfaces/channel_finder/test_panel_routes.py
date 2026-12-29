"""The panel links written in Python spell a route exactly as the panel's route.js does.

The example links are the shared fixture route.test.mjs also reads.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from machine_state_app.link import comparison_link
from machine_state_app.shapes import GROUPS

from osprey.services.channel_directory.facts import panel_link

_FIXTURE = Path(__file__).parent / "fixtures" / "panel_routes.json"
_ENTRIES = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_NAMED = [e for e in _ENTRIES if e["route"]["view"] in ("channel", "server")]
_COMPARISONS = [e for e in _ENTRIES if e["route"]["view"] == "machine-state"]


@pytest.mark.parametrize("entry", _NAMED, ids=[e["hash"] for e in _NAMED])
def test_panel_link_spells_every_fixture_hash(entry: dict) -> None:
    route = entry["route"]
    link = panel_link(route["view"], route["params"]["name"])
    assert link["panel"] == "/panel/channel-finder/" + entry["hash"]


@pytest.mark.parametrize("char", list("!*'()/%: "))
def test_the_fixture_names_carry_every_hard_character(char: str) -> None:
    assert any(char in e["route"]["params"]["name"] for e in _NAMED)


@pytest.mark.parametrize("entry", _COMPARISONS, ids=[e["hash"] for e in _COMPARISONS])
def test_comparison_link_spells_every_fixture_hash(entry: dict) -> None:
    params = entry["route"]["params"]
    link = comparison_link(
        params["a"], params["b"], systems=params.get("system", ()), show=params.get("show")
    )
    assert link == "/panel/channel-finder/" + entry["hash"]


def test_the_fixture_opens_each_group_once() -> None:
    shown = [e["route"]["params"]["show"] for e in _COMPARISONS if "show" in e["route"]["params"]]
    assert sorted(shown) == sorted(GROUPS)


@pytest.mark.parametrize("char", list("!*'()/%+&=?#: "))
def test_the_fixture_comparisons_carry_every_hard_character(char: str) -> None:
    params = [e["route"]["params"] for e in _COMPARISONS]
    assert any(char in "".join([p["a"], p["b"], *p.get("system", [])]) for p in params)
