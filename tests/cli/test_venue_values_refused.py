"""The build refuses a venue value no reader accepts, and a venue on the stand-in.

The refusal of an unknown value names the two venues. The stand-in always runs in
its container, so a ``serving`` leaf under its connector block would be read by
nothing.
"""

from __future__ import annotations

from typing import Any

import pytest

from osprey.cli.build_profile_deploy import limits_block_errors

_VA = "control_system.connector.virtual_accelerator.serving"
_STANDIN = "control_system.connector.standin.serving"


def _errors(config: dict[str, Any]) -> list[str]:
    return limits_block_errors(config)


@pytest.mark.parametrize("value", ["container", "in_process"])
def test_a_venue_is_accepted(value: str) -> None:
    config = {"control_system.type": "virtual_accelerator", _VA: value}
    assert not [e for e in _errors(config) if "serving" in e]


@pytest.mark.parametrize("value", ["docker", "served"])
def test_an_unknown_venue_names_both_venues(value: str) -> None:
    config = {"control_system.type": "virtual_accelerator", _VA: value}
    (error,) = [e for e in _errors(config) if "serving" in e]
    assert repr(value) in error
    assert "'container'" in error
    assert "'in_process'" in error


@pytest.mark.parametrize(
    "config",
    [
        {_STANDIN: "container"},
        {"control_system": {"connector": {"standin": {"serving": "in_process"}}}},
    ],
    ids=["dotted", "nested"],
)
def test_a_serving_leaf_under_the_standin_block_is_refused(config: dict[str, Any]) -> None:
    config = {"control_system.type": "virtual_accelerator", **config}
    errors = [e for e in _errors(config) if "standin" in e]
    assert len(errors) == 1
    assert "always runs in its container" in errors[0]
