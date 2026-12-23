"""``virtual_accelerator.live_standin`` is retired; ``virtual_accelerator.standin`` replaced it.

Every document that spells the old key is refused, naming the file it is
written in (or ``--set``), and ``osprey init --revalidate`` renames it in a
deployment that still carries it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile_load import load_profile
from osprey.cli.build_profile_resolve import cli_edit_layer
from osprey_connectors.errors import BuildProfileError
from tests._builds import init_project

_NOW = "`virtual_accelerator.live_standin` is now `virtual_accelerator.standin`"


def _write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "block",
    [{"virtual_accelerator": {"live_standin": True}}, {"virtual_accelerator.live_standin": True}],
    ids=["nested", "dotted"],
)
def test_the_profile_file_is_named(tmp_path: Path, block: dict) -> None:
    (tmp_path / "facility").mkdir()
    profile = _write_yaml(tmp_path / "profile.yml", {"name": "p", **block})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile(profile)

    message = str(excinfo.value)
    assert message.startswith(f"{profile}: {_NOW}")
    assert "osprey init --revalidate" in message


def test_an_extends_parent_is_named(tmp_path: Path) -> None:
    (tmp_path / "facility").mkdir()
    _write_yaml(
        tmp_path / "base.yml", {"name": "base", "virtual_accelerator": {"live_standin": True}}
    )
    profile = _write_yaml(tmp_path / "profile.yml", {"name": "p", "extends": "base.yml"})

    with pytest.raises(BuildProfileError) as excinfo:
        load_profile(profile)

    message = str(excinfo.value)
    assert message.startswith(f"{tmp_path / 'base.yml'}: {_NOW}")


def test_a_set_pair_is_named_with_the_pair_to_pass() -> None:
    with pytest.raises(BuildProfileError) as excinfo:
        cli_edit_layer(("virtual_accelerator.live_standin=true",))

    message = str(excinfo.value)
    assert message.startswith("--set: " + _NOW)
    assert "pass `--set virtual_accelerator.standin=<value>` instead" in message


def test_revalidate_renames_the_key_a_demo_deployment_carries(tmp_path: Path) -> None:
    from osprey.cli.init_cmd import init

    repo = init_project(tmp_path, "demo", "old-standin")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert text.count("\n  standin: true") == 1
    profile.write_text(
        text.replace("\n  standin: true", "\n  live_standin: true"), encoding="utf-8"
    )
    with pytest.raises(
        BuildProfileError, match="profile.yml: `virtual_accelerator.live_standin` is now"
    ):
        load_profile(profile)

    result = CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    assert profile.read_text(encoding="utf-8") == text
    assert load_profile(profile).virtual_accelerator is not None


def test_revalidate_refuses_a_profile_holding_both_keys(tmp_path: Path) -> None:
    """The old key beside the new one is refused, never folded into it."""
    from osprey.cli.init_cmd import init

    repo = init_project(tmp_path, "demo", "both-standin")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    assert text.count("\n  standin: true") == 1
    profile.write_text(
        text.replace("\n  standin: true", "\n  standin: true\n  live_standin: false"),
        encoding="utf-8",
    )
    before = profile.read_text(encoding="utf-8")

    result = CliRunner().invoke(init, [str(repo), "--revalidate"])

    assert result.exit_code != 0
    output = " ".join(result.output.split())
    assert "`virtual_accelerator.live_standin`" in output
    assert "`virtual_accelerator.standin`" in output
    assert "remove `virtual_accelerator.live_standin`" in output
    assert profile.read_text(encoding="utf-8") == before
