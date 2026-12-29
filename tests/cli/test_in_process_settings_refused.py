"""The build refuses a simulator setting the venue it names never reads.

``evolve`` and ``response_delay_ms`` are read by the simulator in process
only. On a deployment whose ``va`` runs in its container, and under the
stand-in's block, which always runs in its container, either would be read by
nothing, so the build names the line to remove.
"""

from __future__ import annotations

from typing import Any

import pytest

from osprey.cli.build_profile_deploy import limits_block_errors

_VA = "control_system.connector.virtual_accelerator"
_STANDIN = "control_system.connector.standin"
_TYPE = {"control_system.type": "virtual_accelerator"}


def _refusals(config: dict[str, Any], leaf: str) -> list[str]:
    return [e for e in limits_block_errors(config) if f".{leaf}`" in e]


@pytest.mark.parametrize(("leaf", "value"), [("evolve", True), ("response_delay_ms", 50)])
def test_an_in_process_setting_is_accepted_in_process(leaf: str, value: object) -> None:
    config = {**_TYPE, f"{_VA}.serving": "in_process", f"{_VA}.{leaf}": value}
    assert _refusals(config, leaf) == []


@pytest.mark.parametrize(("leaf", "value"), [("evolve", True), ("response_delay_ms", 50)])
@pytest.mark.parametrize(
    "serving", [{f"{_VA}.serving": "container"}, {}], ids=["stated", "default"]
)
def test_an_in_process_setting_is_refused_in_a_container(
    leaf: str, value: object, serving: dict[str, str]
) -> None:
    config = {**_TYPE, **serving, f"{_VA}.{leaf}": value}
    (error,) = _refusals(config, leaf)
    assert "in process only" in error
    assert f"`{_VA}.{leaf}`" in error


def test_a_nested_spelling_is_refused_in_a_container() -> None:
    config = {
        **_TYPE,
        "control_system": {"connector": {"virtual_accelerator": {"evolve": False}}},
    }
    (error,) = _refusals(config, "evolve")
    assert "in process only" in error


@pytest.mark.parametrize(("leaf", "value"), [("evolve", True), ("response_delay_ms", 50)])
def test_an_in_process_setting_under_the_standin_block_is_refused(leaf: str, value: object) -> None:
    config = {**_TYPE, f"{_VA}.serving": "in_process", f"{_STANDIN}.{leaf}": value}
    (error,) = _refusals(config, leaf)
    assert "always runs in its container" in error


def test_a_profile_that_states_no_type_is_not_refused() -> None:
    # No stated type is the fail-safe default, the simulator in process.
    assert _refusals({f"{_VA}.evolve": True}, "evolve") == []
