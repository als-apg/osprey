"""``osprey build`` and ``osprey facility validate`` run the check of scenario settings.

What the check refuses is tested in ``tests/simulation/test_scenario_settings.py``;
here it is replaced by one that refuses everything.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.main import cli
from osprey.simulation import scenario_settings
from osprey_facility.errors import FacilityBuildError
from tests._builds import init_project

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "command", [("build", "--skip-deps"), ("facility", "validate")], ids=["build", "validate"]
)
def test_the_command_stops_on_what_the_check_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...]
) -> None:
    refusal = FacilityBuildError(
        "value-invalid",
        "late",
        ["simulation/scenarios/late.yaml"],
        "write another",
        record_kind="scenario",
        detail="a value the setting does not take",
    )
    monkeypatch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
    monkeypatch.setattr(scenario_settings, "check_scenario_settings", lambda _validated: [refusal])
    repo = init_project(tmp_path, "hello-world", "demo")
    result = CliRunner().invoke(cli, [*command, "--repo", str(repo)])
    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines() == [
        "facility: value-invalid: scenario late — a value the setting does not take;"
        " fix: write another"
    ]
