"""Applying a scenario whose channel faults reach a channel the render does not simulate.

The simulator view lists such a fault under the scenario's
``inactive_channel_faults`` with why it has no effect; ``apply_scenarios``
activates the scenario without it and says so, one line per scenario.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.simulation.apply import apply_scenarios
from tests._simulator_view import write_scenarios_view

INACTIVE = {"fault": "unreachable", "inactive": "model not simulated"}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    write_scenarios_view(
        tmp_path,
        {
            "line-gone": {
                "description": "Faults two channels of a model this render does not serve.",
                "channel_faults": {"SR:Q1:SP": "unreachable"},
                "inactive_channel_faults": {"LINE:Q1:SP": INACTIVE, "LINE:Q2:SP": INACTIVE},
            },
            "ring-gone": {
                "description": "Faults a channel this render serves.",
                "channel_faults": {"SR:Q2:SP": "unreachable"},
            },
        },
    )
    (tmp_path / "config.yml").write_text(yaml.safe_dump({}), encoding="utf-8")
    return tmp_path


def test_a_fault_without_effect_is_applied_without_it_and_named(project: Path) -> None:
    result = apply_scenarios(
        project, ["line-gone", "ring-gone"], seed_logbook=False, seed_archive=False
    )

    assert result.active == ("nominal", "line-gone", "ring-gone")
    assert result.no_effect == ("line-gone: 2 channel faults have no effect (model not simulated)",)


def test_a_scenario_whose_faults_all_apply_names_nothing(project: Path) -> None:
    result = apply_scenarios(project, ["ring-gone"], seed_logbook=False, seed_archive=False)

    assert result.no_effect == ()
