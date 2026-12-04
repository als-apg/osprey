"""``display.server_health_suffixes`` read once, for the IOC page and the fleet."""

from __future__ import annotations

from typing import Any

import pytest

from osprey.services.channel_directory.health_suffixes import (
    DEFAULT_HEALTH_SUFFIXES,
    HEALTH_ROLES,
    health_suffixes,
)

_DEFAULTS = {"heartbeat": "HEARTBEAT", "uptime": "UPTIME"}


@pytest.mark.parametrize(
    "display",
    [None, {}, {"server_health_suffixes": None}, {"server_health_suffixes": ["ALIVE"]}, "x"],
)
def test_nothing_listed_is_the_defaults(display: Any) -> None:
    assert health_suffixes(display) == _DEFAULTS


def test_a_listed_role_lays_over_the_defaults() -> None:
    display = {"server_health_suffixes": {"heartbeat": ":hb"}}

    assert health_suffixes(display) == {"heartbeat": ":hb", "uptime": "UPTIME"}


def test_the_engineer_has_a_suffix_only_when_listed() -> None:
    display = {"server_health_suffixes": {"engineer": ":ENGINEER"}}

    assert health_suffixes(display) == {**_DEFAULTS, "engineer": ":ENGINEER"}


def test_a_null_role_is_removed() -> None:
    display = {"server_health_suffixes": {"uptime": None, "engineer": None}}

    assert health_suffixes(display) == {"heartbeat": "HEARTBEAT"}


def test_every_role_null_leaves_none() -> None:
    display = {"server_health_suffixes": dict.fromkeys(HEALTH_ROLES)}

    assert health_suffixes(display) == {}


@pytest.mark.parametrize("listed", [{"heartbeat": ""}, {"heartbeat": 5}, {"pulse": ":hb"}])
def test_an_unusable_entry_changes_nothing(listed: dict[str, Any]) -> None:
    assert health_suffixes({"server_health_suffixes": listed}) == _DEFAULTS


def test_the_defaults_are_not_changed_by_a_reading() -> None:
    health_suffixes({"server_health_suffixes": {"heartbeat": None}})

    assert dict(DEFAULT_HEALTH_SUFFIXES) == _DEFAULTS


def test_the_roles_and_defaults_are_the_simulator_signals() -> None:
    pytest.importorskip("osprey_connectors.simulation.view")
    from osprey.services.channel_directory._connectors import ENGINEER
    from osprey.services.channel_directory.health_selectors import SIMULATED_SIGNALS

    assert set(HEALTH_ROLES) == set(SIMULATED_SIGNALS)
    assert dict(DEFAULT_HEALTH_SUFFIXES) == {
        role: signal for role, signal in SIMULATED_SIGNALS.items() if signal != ENGINEER
    }
