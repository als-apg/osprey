"""The vocabulary names a stage's position and move words and a detector's acquire words."""

from __future__ import annotations

import json

import pytest
import yaml

from osprey_facility import source_tree
from osprey_facility_tests._harness import REPO_ROOT

VOCABULARY_JSON = (
    REPO_ROOT / "packages/osprey-facility/src/osprey_facility/schema/_generated/vocabulary.json"
)
EXAMPLE_SIGNALS = (
    REPO_ROOT / "src/osprey/templates/facilities/example" / source_tree.path("signals")
)

STAGE_AND_ACQUISITION_ROLES = (
    "position_setpoint",
    "position_readback",
    "move_command",
    "move_status",
    "stop_command",
    "acquire_command",
    "acquire_status",
)


def _roles() -> dict[str, dict]:
    vocabulary = json.loads(VOCABULARY_JSON.read_text(encoding="utf-8"))
    return {record["name"]: record for record in vocabulary["signal_roles"]}


@pytest.mark.parametrize("role", STAGE_AND_ACQUISITION_ROLES)
def test_each_role_is_in_the_generated_vocabulary_with_a_description(role: str) -> None:
    roles = _roles()

    assert role in roles
    assert roles[role]["description"].strip()


def test_the_validator_accepts_these_roles() -> None:
    from osprey_facility.validate import signal_roles

    assert set(STAGE_AND_ACQUISITION_ROLES) <= signal_roles()


def test_the_example_facility_declares_none_of_these_roles() -> None:
    # An example with no signals file of its own declares no signal role.
    rows = (
        yaml.safe_load(EXAMPLE_SIGNALS.read_text(encoding="utf-8"))
        if EXAMPLE_SIGNALS.is_file()
        else []
    )
    declared = {row["name"] for row in rows}

    assert not declared & set(STAGE_AND_ACQUISITION_ROLES)
