"""The stand-in's connector type is ``standin``; ``live_standin`` is refused.

The type, its connector block ``control_system.connector.standin``, its service
``services.standin`` and the simulator instance it runs as all carry the target's
own name. A profile, an ``osprey set`` line, a rendered config or a container
that still says ``live_standin`` is refused with the one sentence that names the
new spelling, and ``osprey init --revalidate`` renames it in a profile that
still carries it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile import _parse_profile
from osprey.cli.build_profile_deploy import limits_block_errors
from osprey.cli.set_cmd import set as set_command
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import retired_type_message
from tests._builds import init_project

#: What every refusal of the retired type names.
NEW_SPELLING = "the stand-in's connector type is `standin`"


def test_the_connector_shorthand_is_refused() -> None:
    with pytest.raises(BuildProfileError) as caught:
        _parse_profile({"name": "x", "connector": "live_standin"})

    assert str(caught.value) == retired_type_message("live_standin")
    assert NEW_SPELLING in str(caught.value)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"control_system.type": "live_standin"}, id="dotted"),
        pytest.param({"control_system": {"type": "live_standin"}}, id="nested"),
    ],
)
def test_a_retired_type_value_is_refused(config: dict) -> None:
    errors = limits_block_errors(config)

    assert len(errors) == 1
    assert retired_type_message("live_standin") in errors[0]


def test_a_retired_connector_block_is_refused() -> None:
    errors = limits_block_errors(
        {"control_system.type": "epics", "control_system.connector.live_standin.prefix": "S:"}
    )

    assert len(errors) == 1
    assert "`control_system.connector.live_standin` block" in errors[0]
    assert NEW_SPELLING in errors[0]


@pytest.mark.parametrize(
    "pair", ["connector=live_standin", "config.control_system.type=live_standin"]
)
def test_osprey_set_refuses_the_retired_type_before_writing(tmp_path: Path, pair: str) -> None:
    profile = tmp_path / "profile.yml"
    profile.write_text("name: x\n", encoding="utf-8")

    result = CliRunner().invoke(set_command, ["--repo", str(tmp_path), pair])

    assert result.exit_code != 0
    assert NEW_SPELLING in result.output
    assert profile.read_text(encoding="utf-8") == "name: x\n"


def test_the_simulator_refuses_the_retired_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    from osprey.services.virtual_accelerator import entrypoint

    monkeypatch.setenv("VA_INSTANCE", "live_standin")
    with pytest.raises(SystemExit) as caught:
        entrypoint._resolve_instance()

    assert "VA_INSTANCE=live_standin is now VA_INSTANCE=standin" in str(caught.value)
    assert "osprey build" in str(caught.value)


def test_revalidate_renames_the_retired_type_in_a_profile(tmp_path: Path) -> None:
    from osprey.cli.build_profile_load import load_profile
    from osprey.cli.init_cmd import init

    repo = init_project(tmp_path, "demo", "old-standin-type")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert "connector" not in data
    profile.write_text(
        text + "connector: live_standin\n"
        "config:\n"
        "  control_system.connector.live_standin.prefix: 'S:'\n"
        if "\nconfig:" not in text
        else text.replace(
            "\nconfig:\n",
            "\nconnector: live_standin\nconfig:\n"
            "  control_system.connector.live_standin.prefix: 'S:'\n",
            1,
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    migrated = profile.read_text(encoding="utf-8")
    assert "live_standin" not in migrated
    assert "\nconnector: standin\n" in migrated
    assert "control_system.connector.standin.prefix: 'S:'" in migrated
    load_profile(profile)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "  control_system.connector.live_standin.prefix: 'S:'\n",
            "  control_system.connector.standin.prefix: 'T:'\n",
        ),
        (
            "  control_system.connector.live_standin:\n    prefix: 'S:'\n",
            "  control_system.connector:\n    standin:\n      prefix: 'T:'\n",
        ),
    ],
    ids=["dotted", "nested"],
)
def test_revalidate_refuses_a_profile_holding_both_blocks(
    tmp_path: Path, old: str, new: str
) -> None:
    """The retired block beside the new one is refused, never folded into it."""
    from osprey.cli.init_cmd import init

    repo = init_project(tmp_path, "demo", "both-standin-type")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert "\nconfig:\n" in text
    profile.write_text(text.replace("\nconfig:\n", "\nconfig:\n" + new + old, 1), encoding="utf-8")
    before = profile.read_text(encoding="utf-8")

    result = CliRunner().invoke(init, [str(repo), "--revalidate"])

    assert result.exit_code != 0
    output = " ".join(result.output.split())
    assert "`control_system.connector.live_standin`" in output
    assert "`control_system.connector.standin`" in output
    assert "remove `control_system.connector.live_standin`" in output
    assert profile.read_text(encoding="utf-8") == before
