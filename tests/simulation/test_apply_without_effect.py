"""Applying a scenario that states what the render does not simulate.

The simulator view lists a channel fault on a channel of a model the render
does not serve under the scenario's ``inactive_channel_faults``, and marks an
error on such a model ``inactive``; ``apply_scenarios`` activates the scenario
without them and says so (:func:`osprey.simulation.no_effect.without_effect`).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.simulation.apply import apply_scenarios
from tests._simulator_view import write_scenarios_view

INACTIVE = {"fault": "unreachable", "inactive": "model not simulated", "model": "LINE"}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    write_scenarios_view(
        tmp_path,
        {
            "line-gone": {
                "description": "Faults two channels of a model this render does not serve.",
                "channel_faults": {"SR:Q1:SP": "unreachable"},
                "inactive_channel_faults": {"LINE:Q1:SP": INACTIVE, "LINE:Q2:SP": INACTIVE},
                "errors": {
                    "LINE": {
                        "targets": {"LINE:Q1": {"dx": 1.0e-4}},
                        "stated": ["devices.LINE/Q1"],
                        "inactive": "model not simulated",
                    }
                },
            },
            "ring-gone": {
                "description": "Faults a channel this render serves.",
                "channel_faults": {"SR:Q2:SP": "unreachable"},
            },
        },
    )
    (tmp_path / "config.yml").write_text(yaml.safe_dump({}), encoding="utf-8")
    return tmp_path


def test_content_without_effect_is_applied_without_it_and_named(project: Path) -> None:
    result = apply_scenarios(
        project, ["line-gone", "ring-gone"], seed_logbook=False, seed_archive=False
    )

    assert result.active == ("nominal", "line-gone", "ring-gone")
    assert [item.line() for item in result.no_effect] == [
        "line-gone: errors at 1 location have no effect (model LINE not simulated): "
        "devices.LINE/Q1",
        "line-gone: 2 unreachable channel faults have no effect (model LINE not simulated): "
        "LINE:Q1:SP, LINE:Q2:SP",
    ]


def test_a_scenario_whose_content_all_applies_names_nothing(project: Path) -> None:
    result = apply_scenarios(project, ["ring-gone"], seed_logbook=False, seed_archive=False)

    assert result.no_effect == ()
