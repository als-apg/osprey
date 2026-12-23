"""Every spelling of the retired ``mock`` type is refused, naming the new one.

The refusals ``mock`` shares with the other retired type, ``live_standin``, are
tabled here for both; the rest of that type's tests are in
``test_retired_standin_type.py``.

The simulator in process is ``control_system.type: virtual_accelerator`` with
``control_system.connector.virtual_accelerator.serving: in_process``. A profile,
an ``osprey set`` line or a connector build that still says ``mock`` is refused
at the site it reaches first, and each refusal quotes the same sentence, so an
operator reads one fix wherever they meet it. The ``serving`` leaf is refused
too where no reader can honour it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile import _parse_profile
from osprey.cli.build_profile_deploy import limits_block_errors
from osprey.cli.set_cmd import set as set_command
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import retired_type_message

#: Each retired type, with the fix every refusal of that name names.
NEW_SPELLING = {
    "mock": "control_system.connector.virtual_accelerator.serving: in_process",
    "live_standin": "the stand-in's connector type is `standin`",
}


@pytest.mark.parametrize("retired", NEW_SPELLING)
def test_the_connector_shorthand_is_refused(retired: str) -> None:
    with pytest.raises(BuildProfileError) as caught:
        _parse_profile({"name": "x", "connector": retired})

    assert str(caught.value) == retired_type_message(retired)
    assert NEW_SPELLING[retired] in str(caught.value)


@pytest.mark.parametrize(
    ("config", "retired"),
    [
        pytest.param({"control_system.type": "mock"}, "mock", id="mock-dotted"),
        pytest.param({"control_system": {"type": "mock"}}, "mock", id="mock-nested"),
        pytest.param(
            {"control_system.type": "live_standin"}, "live_standin", id="live_standin-dotted"
        ),
        pytest.param(
            {"control_system": {"type": "live_standin"}}, "live_standin", id="live_standin-nested"
        ),
    ],
)
def test_a_retired_type_value_is_refused(config: dict, retired: str) -> None:
    errors = limits_block_errors(config)

    assert len(errors) == 1
    assert retired_type_message(retired) in errors[0]


@pytest.mark.parametrize(
    ("config", "retired"),
    [
        pytest.param(
            {
                "control_system.type": "virtual_accelerator",
                "control_system.connector.mock.response_delay_ms": 10,
            },
            "mock",
            id="mock-dotted-leaf",
        ),
        pytest.param(
            {"control_system": {"type": "epics", "connector": {"mock": {}, "epics": {}}}},
            "mock",
            id="mock-empty-nested-block",
        ),
        pytest.param(
            {"control_system.type": "epics", "control_system.connector.live_standin.prefix": "S:"},
            "live_standin",
            id="live_standin-dotted-leaf",
        ),
    ],
)
def test_a_leftover_retired_block_is_refused(config: dict, retired: str) -> None:
    """A leftover block would count as a real machine when ``live`` is derived."""
    errors = limits_block_errors(config)

    assert len(errors) == 1
    assert f"`control_system.connector.{retired}` block" in errors[0]
    assert NEW_SPELLING[retired] in errors[0]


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


@pytest.mark.parametrize("key", ["connector", "config.control_system.type"])
@pytest.mark.parametrize("retired", NEW_SPELLING)
def test_osprey_set_refuses_the_retired_type_before_writing(
    tmp_path: Path, retired: str, key: str
) -> None:
    profile = tmp_path / "profile.yml"
    profile.write_text("name: x\n", encoding="utf-8")

    result = CliRunner().invoke(set_command, ["--repo", str(tmp_path), f"{key}={retired}"])

    assert result.exit_code != 0
    assert NEW_SPELLING[retired] in result.output
    assert profile.read_text(encoding="utf-8") == "name: x\n"
