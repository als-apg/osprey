"""The simulator in process is a venue of ``virtual_accelerator``, not a type.

It is ``control_system.type: virtual_accelerator`` with
``control_system.connector.virtual_accelerator.serving: in_process``. The build
refuses the ``serving`` leaf where no reader can honour it, and ``osprey set``
refuses the type ``mock``, naming that spelling.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile_deploy import limits_block_errors
from osprey.cli.set_cmd import set as set_command

#: The fix `osprey set` names.
NEW_SPELLING = "control_system.connector.virtual_accelerator.serving: in_process"


def test_a_serving_value_outside_the_two_venues_is_refused() -> None:
    errors = limits_block_errors(
        {
            "control_system.type": "virtual_accelerator",
            "control_system.connector.virtual_accelerator.serving": "mock",
        }
    )

    assert len(errors) == 1
    assert "'mock'" in errors[0]
    assert "'container' or 'in_process'" in errors[0]


def test_in_process_on_a_deployment_of_another_type_is_refused() -> None:
    """On an ``epics`` deployment ``va`` runs in its container (and the leaf
    would otherwise flip the host child that states its own type)."""
    errors = limits_block_errors(
        {
            "control_system.type": "epics",
            "control_system.connector.virtual_accelerator.serving": "in_process",
        }
    )

    assert len(errors) == 1
    assert "on this deployment `va` runs in its container" in errors[0]


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            {
                "control_system.type": "virtual_accelerator",
                "control_system.connector.virtual_accelerator.serving": "in_process",
            },
            id="in-process",
        ),
        pytest.param({"control_system.type": "virtual_accelerator"}, id="served"),
        pytest.param(
            {"control_system.connector.virtual_accelerator.serving": "in_process"}, id="no-type"
        ),
    ],
)
def test_the_new_spellings_pass(config: dict) -> None:
    assert limits_block_errors(config) == []


@pytest.mark.parametrize(
    "pair",
    ["connector=mock", "config.control_system.type=mock"],
)
def test_osprey_set_refuses_the_retired_type_before_writing(tmp_path: Path, pair: str) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    profile = repo / "profile.yml"
    profile.write_text("name: x\n", encoding="utf-8")

    result = CliRunner().invoke(set_command, ["--repo", str(repo), pair])

    assert result.exit_code != 0
    assert NEW_SPELLING in result.output
    assert profile.read_text(encoding="utf-8") == "name: x\n"
