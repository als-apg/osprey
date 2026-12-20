"""``osprey init --revalidate`` moves a tier's ``control_system.type`` to its start.

A tier file may not set ``control_system.type``: the type is the deployment's.
A tier that set one to start its logins on another machine names that machine
as ``control_system.target_switch.start``, which a login asks for at its first
open through the ordinary gated switch. The rewrite makes that move for the
three connector types that name a target; any other type is left in place and
printed as a step.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.init_cmd import init
from osprey.cli.validate_cmd import validate

TIER = "tiers/readwrite.yml"
TYPE_LINE = "  control_system.type: {}\n"
START_LINE = "  control_system.target_switch.start: {}\n"


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tier-type") / "demo"
    result = CliRunner().invoke(init, [str(root), "--preset", "demo", "--no-git"])
    assert result.exit_code == 0, result.output
    return root


@pytest.fixture
def repo(materialized: Path, tmp_path: Path) -> Path:
    target = tmp_path / "demo"
    shutil.copytree(materialized, target)
    return target


def _set_tier_type(repo: Path, connector: str) -> str:
    path = repo / TIER
    text = path.read_text(encoding="utf-8")
    assert text.count("\nconfig:\n") == 1
    text = text.replace("\nconfig:\n", "\nconfig:\n" + TYPE_LINE.format(connector), 1)
    path.write_text(text, encoding="utf-8")
    return text


def _revalidate(repo: Path):
    return CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)


def _flat(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize(
    ("connector", "target"),
    [("epics", "live"), ("virtual_accelerator", "va"), ("live_standin", "standin")],
)
def test_a_tier_type_becomes_the_tier_start_in_its_place(
    repo: Path, connector: str, target: str
) -> None:
    before = _set_tier_type(repo, connector)

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    after = (repo / TIER).read_text(encoding="utf-8")
    assert after == before.replace(TYPE_LINE.format(connector), START_LINE.format(target))
    assert _flat(
        f"{TIER} set `control_system.type: {connector}`, which is the deployment's; "
        f"it now reads `control_system.target_switch.start: {target}`"
    ) in _flat(result.output)
    checked = CliRunner().invoke(validate, ["--repo", str(repo)])
    assert checked.exit_code == 0, checked.output


def test_the_rewrite_rests_once_made(repo: Path) -> None:
    _set_tier_type(repo, "epics")
    assert _revalidate(repo).exit_code == 0
    settled = (repo / TIER).read_text(encoding="utf-8")

    again = _revalidate(repo)

    assert again.exit_code == 0, again.output
    assert (repo / TIER).read_text(encoding="utf-8") == settled


def test_a_type_that_names_no_target_is_left_and_printed(repo: Path) -> None:
    before = _set_tier_type(repo, "mock")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert (repo / TIER).read_text(encoding="utf-8") == before
    assert _flat(
        f"{TIER} sets `control_system.type: mock`, which is the deployment's and names "
        "no start target; remove it, or set `control_system.target_switch.start` to "
        "`live`, `va` or `standin`"
    ) in _flat(result.output)


def test_a_tier_that_already_names_its_start_keeps_it_and_is_printed(repo: Path) -> None:
    path = repo / TIER
    text = _set_tier_type(repo, "epics").replace(
        "\nconfig:\n", "\nconfig:\n" + START_LINE.format("standin"), 1
    )
    path.write_text(text, encoding="utf-8")

    result = _revalidate(repo)

    assert result.exit_code == 0, result.output
    assert (
        yaml.safe_load(path.read_text(encoding="utf-8"))["config"] == yaml.safe_load(text)["config"]
    )
    assert _flat(
        f"{TIER} sets both `control_system.type: epics` and "
        "`control_system.target_switch.start: standin`; delete the type line"
    ) in _flat(result.output)
