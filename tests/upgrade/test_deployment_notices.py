"""The notices of the deployment row that no other module covers.

A notice asks for nothing the upgrade can check, so each test here shows that what
the notice tells its reader is so in the running code.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import at
import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_cmd import _copy_service_templates, _stage_source_zone
from osprey.cli.main import cli
from osprey.deployment.compose_generator import prepare_compose_files
from osprey.facility.views.pyaml import check_view_elements
from osprey.mcp_server.workspace.execution.sandbox_executor import (
    create_sandbox_execution_folder,
    execute_sandbox_code,
)
from osprey.simulation.engines import pyat as pyat_engine
from osprey.simulation.targets import active_scenarios
from osprey.upgrade.stamp import (
    DEPLOYMENT_ENTRIES,
    current_deployment_format,
    write_deployment_stamp,
)
from osprey_facility.errors import FacilityBuildError
from osprey_facility.layers.mml.response_check import judge
from osprey_facility.ledger import load_ledger
from osprey_facility.measurement_groups import measurement_groups
from tests._builds import init_project, run_build
from tests._simulator_view import write_scenarios_view
from tests.cli._lifecycle_build import invoke_build, stub_build
from tests.facility._pyaml_trees import measured_tree, view_inputs
from tests.facility.test_response_check import (
    LAYER_DIR,
    _block,
    _compared,
    _facility,
    _repo,
    _reverse_the_fourth_corrector,
    _with_rolled_correctors,
)
from tests.facility.test_rolled_steerer import _tree, _with_a_rolled_combined_corrector
from tests.hooks.conftest import import_hook
from tests.upgrade.entry_steps import write_files
from tests.upgrade.test_upgrade_from_2026_11 import UNEDITED, _unpack, _upgrade_to_current

TERMINAL, ADMIN = "web.terminal", "web.config_panel.enabled"


@pytest.mark.parametrize(
    "folder",
    [
        "053-web-terminal-and-admin-off",
        "054-scenarios-per-simulator",
        "055-login-image-base",
        "056-pyaml-names",
        "057-blank-bind-address",
        "058-line-tracks-one-turn",
        "059-steerer-role-follows-roll",
        "060-response-check-unjudged",
        "061-display-lines-whole",
        "062-plot-style-from-the-root",
    ],
)
def test_the_entry_is_a_notice(folder: str) -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    [entry] = [entry for entry in entries if entry.path.name == folder]
    assert entry.kind == "notice"


# --- 053-web-terminal-and-admin-off -------------------------------------------


def _stated(document: Path) -> dict[str, Any]:
    """What *document* states of the two keys."""
    config = yaml.safe_load(document.read_text(encoding="utf-8"))["config"]
    return {key: config[key] for key in (TERMINAL, ADMIN) if key in config}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("preset", "upgraded", "revalidated"),
    [
        ("hello-world", {"profile.yml": {}}, {"profile.yml": {TERMINAL: True, ADMIN: True}}),
        (
            "demo",
            {"profile.yml": {ADMIN: False}, "tiers/admin.yml": {ADMIN: True}},
            {
                "profile.yml": {TERMINAL: False, ADMIN: False},
                "tiers/admin.yml": {TERMINAL: True, ADMIN: True},
            },
        ),
    ],
)
def test_revalidate_turns_them_on_after_the_upgrade_left_them_off(
    tmp_path: Path, preset: str, upgraded: dict[str, Any], revalidated: dict[str, Any]
) -> None:
    snapshot = f"{preset}-2026.11.1"
    repo = _unpack(snapshot, tmp_path)
    _upgrade_to_current(repo, UNEDITED[snapshot])
    assert {rel: _stated(repo / rel) for rel in upgraded} == upgraded

    result = CliRunner().invoke(cli, ["init", str(repo), "--revalidate"])
    assert result.exit_code == 0, result.output
    assert {rel: _stated(repo / rel) for rel in revalidated} == revalidated


# --- 054-scenarios-per-simulator ----------------------------------------------


@pytest.mark.parametrize(
    ("default", "moved", "kept"), [("live", "va", "standin"), ("standin", "standin", "va")]
)
def test_apply_without_a_target_moves_one_simulator(
    tmp_path: Path, default: str, moved: str, kept: str
) -> None:
    config = {
        "claude_code": {"provider": "anthropic"},
        "deployed_services": ["virtual_accelerator", "standin"],
        "control_system": {"type": default, "connector": {default: {}}},
    }
    write_files(tmp_path, {"profile.yml": "extends: hello-world\n"})
    render = stub_build(tmp_path, config=yaml.safe_dump(config))
    write_scenarios_view(render, {"nominal": {}, "warm": {}, "cold": {}})

    def apply(*args: str) -> None:
        command = ["sim", "apply", "--yes", "--no-seed", *args, "--repo", str(tmp_path)]
        result = CliRunner().invoke(cli, command)
        assert result.exit_code == 0, result.output

    apply("--target", "va", "cold")
    apply("--target", "standin", "cold")
    apply("warm")
    assert active_scenarios(config, tmp_path, moved) == ["warm"]
    assert active_scenarios(config, tmp_path, kept) == ["cold"]


# --- 055-login-image-base -----------------------------------------------------


def test_the_image_of_a_login_starts_from_the_argument_and_has_no_default(tmp_path: Path) -> None:
    profile = {
        "name": "Demo",
        "project_name": "demo",
        "extends": "hello-world",
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        "config": {
            TERMINAL: False,
            "modules.web_terminals": {
                "enabled": True,
                "image_source": "local",
                "default_tier": "ops",
                "auth": {"method": "password", "allow_insecure_http": True},
                "users": [{"name": "bob", "index": 0}],
            },
        },
    }
    write_files(
        tmp_path,
        {"profile.yml": yaml.safe_dump(profile, sort_keys=False), "tiers/ops.yml": "name: Ops\n"},
    )
    write_deployment_stamp(tmp_path, current_deployment_format())
    result = invoke_build(tmp_path)
    assert result.exit_code == 0, result.output

    def base(project: str) -> list[str]:
        """The Dockerfile of *project* up to its first ``FROM``, without comments."""
        dockerfile = tmp_path / "build" / ".image" / project / "build" / "Dockerfile"
        lines = [
            line
            for line in dockerfile.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")
        ]
        [first, *_] = [at for at, line in enumerate(lines) if line.startswith("FROM ")]
        return lines[: first + 1]

    assert base("demo-ops") == [
        "ARG OSPREY_DEPLOYMENT_IMAGE",
        "FROM ${OSPREY_DEPLOYMENT_IMAGE}",
    ]
    assert not any("OSPREY_DEPLOYMENT_IMAGE" in line for line in base("demo"))


# --- 056-pyaml-names ----------------------------------------------------------


def _two_strengths_on_one_magnet(tree: dict[str, Any]) -> None:
    [setpoint] = [c for c in tree["records/channels.yaml"] if c["id"] == "QD:SP"]
    setpoint["on"] = {"device": "SR/QF"}


def _no_class(tree: dict[str, Any]) -> None:
    [device] = [d for d in tree["records/devices.yaml"] if d["id"] == "SR/QD"]
    del device["class"]


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (_two_strengths_on_one_magnet, "device SR/QF has 2 strength setpoints"),
        (_no_class, r"device SR/QD, whose class \(none stated\) is no magnet class"),
    ],
)
def test_the_build_of_a_pyaml_view_stops_and_names_the_device(
    tmp_path: Path, change: Any, said: str
) -> None:
    """2026.11.1 built the demo facility with either change."""
    tree = measured_tree()
    check_view_elements(view_inputs(tmp_path / "unchanged", tree))
    change(tree)
    with pytest.raises(FacilityBuildError, match=said):
        check_view_elements(view_inputs(tmp_path / "changed", tree))


# --- 057-blank-bind-address ---------------------------------------------------


@pytest.mark.parametrize(
    ("deployment", "published_on"),
    [
        ({"bind_address": ""}, "127.0.0.1"),
        ({}, "127.0.0.1"),
        ({"bind_address": "0.0.0.0"}, "0.0.0.0"),
    ],
)
def test_a_blank_address_publishes_where_an_unset_one_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: dict[str, str], published_on: str
) -> None:
    config = {
        "project_name": "demo",
        "project_root": str(tmp_path),
        "build_dir": str(tmp_path / "build"),
        "system": {"timezone": "UTC"},
        "deployment": deployment,
        "services": {"postgresql": {"path": "./services/postgresql", "port_host": 15432}},
        "deployed_services": ["postgresql"],
    }
    write_files(tmp_path, {"config.yml": yaml.safe_dump(config)})
    _copy_service_templates(tmp_path)
    monkeypatch.chdir(tmp_path)
    prepare_compose_files(str(tmp_path / "config.yml"))

    rendered = tmp_path / "build" / "services" / "postgresql" / "docker-compose.yml"
    services = yaml.safe_load(rendered.read_text(encoding="utf-8"))["services"]
    assert services["postgresql"]["ports"] == [f"{published_on}:15432:5432"]


# --- 058-line-tracks-one-turn -------------------------------------------------


def _line_settings(**block: Any) -> dict[str, Any]:
    twiss = {"beta": [10.0, 10.0], "alpha": [0.0, 0.0]}
    return {"pyat": {"solve": "single_pass", "twiss_in": twiss, "turn_by_turn": block}}


@pytest.fixture
def line_deck(tmp_path: Path) -> Path:
    elements = [at.Marker("START"), at.Drift("D1", 1.0), at.Monitor("BPM1")]
    path = tmp_path / "LINE.json"
    at.save_json(at.Lattice(elements, energy=2.0e9, periodicity=1), str(path))
    return path


@pytest.mark.parametrize(
    ("block", "said"),
    [
        ({"injection_element": "START", "turns": 250}, "turns is 250 on a single_pass model"),
        ({"injection_element": "D1"}, "injection_element D1 is not the first element"),
    ],
)
def test_the_build_of_a_line_stops_at_what_the_notice_names(
    line_deck: Path, block: dict[str, Any], said: str
) -> None:
    """2026.11.1 built both."""
    with pytest.raises(FacilityBuildError, match=said):
        pyat_engine.prepare(line_deck, _line_settings(**block), model="LINE")


def test_the_samples_the_notice_states_keep_the_length_of_the_arrays(line_deck: Path) -> None:
    """2026.11.1 gave an array its 10 samples before the shot and one for each of its 250 turns."""
    settings = _line_settings(injection_element="START", samples=10 + 250)
    block = pyat_engine.prepare(line_deck, settings, model="LINE").turn_by_turn
    assert block is not None
    assert (block.trigger_sample, block.turns, block.samples) == (10, 1, 260)


# --- 059-steerer-role-follows-roll --------------------------------------------


@pytest.mark.parametrize(
    ("degrees", "roles"),
    [(44, ["hcor"]), (45, []), (46, ["vcor"]), (134, ["vcor"]), (136, ["hcor"]), (-90, ["vcor"])],
)
def test_a_rolled_trim_is_in_the_role_the_notice_names(
    tmp_path: Path, degrees: int, roles: list[str]
) -> None:
    """2026.11.1 had it in ``hcor`` at every roll."""
    members = measurement_groups(view_inputs(tmp_path, _tree(math.radians(degrees))).records, "SR")

    assert [role for role in ("hcor", "vcor") if "TRIM:SP" in members[role]] == roles


def test_the_build_stops_at_a_role_the_roll_empties(tmp_path: Path) -> None:
    tree = _with_a_rolled_combined_corrector(_tree(math.pi / 2), math.pi / 4)

    with pytest.raises(FacilityBuildError, match="needs `groups.hcor`"):
        view_inputs(tmp_path, tree)


# --- 060-response-check-unjudged ----------------------------------------------


def test_the_response_check_fails_where_nothing_vouches_for_the_model() -> None:
    """2026.11.1 could pass both."""
    agreeing = [(1.0, 1.0)] * 10
    unjudged = _block("model", agreeing, judged=False)
    of_another = _block("model", agreeing, name="BPMy")
    of_another = replace(
        of_another,
        entries=tuple(replace(e, actuator_address="OTHER") for e in of_another.entries),
    )

    for blocks, figure in [
        ([unjudged], "judged blocks 0"),
        ([unjudged, of_another], "correctors not judged 1: A0"),
    ]:
        verdict = judge(blocks)
        assert (verdict.figure, verdict.passed) == (figure, False)


def test_the_response_check_fails_on_a_corrector_the_deck_rolls_and_the_machine_does_not(
    tmp_path: Path,
) -> None:
    """2026.11.1 judged it in its element's own axis alone, and passed on the family's median."""
    level = _repo(tmp_path / "level", "synthetic")
    repo = _with_rolled_correctors(
        level, tmp_path / "rolled", "HC_4_", roll=math.pi / 4, matching=False
    )
    path = _facility(repo) / LAYER_DIR / "SR.response.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    for block in response["blocks"]:
        block["origin"] = "measured"
    path.write_text(json.dumps(response), encoding="utf-8")

    verdict = judge(_compared(repo))

    assert (verdict.figure, verdict.passed) == ("above floor 0", False)


def test_the_response_check_fails_on_a_rolled_corrector_of_reversed_polarity(
    tmp_path: Path,
) -> None:
    """2026.11.1 judged no block of the plane it steers, and passed."""
    level = _repo(tmp_path / "level", "synthetic")
    repo = _with_rolled_correctors(level, tmp_path / "rolled", "HC_4_")
    _reverse_the_fourth_corrector(repo, "BPMy")

    verdict = judge(_compared(repo))

    assert (verdict.figure, verdict.passed) == ("columns not reversed 0 of 1", False)


# --- 061-display-lines-whole --------------------------------------------------


@pytest.mark.parametrize("item", [["SR:QF1", 2.0], {"SR:QF1": 2.0}], ids=["list", "mapping"])
def test_an_item_past_the_twentieth_line_is_checked(item: object) -> None:
    """2026.11.1 ignored the items after the twentieth."""
    prompt_render = import_hook("osprey_prompt_render")
    with pytest.raises(prompt_render.PromptTemplateError, match="display line 21 is a") as refused:
        prompt_render.render_display_lines(["a line"] * 20 + [item])
    assert not isinstance(refused.value, prompt_render.DisplayLinesNotShown)


def test_the_limits_the_notice_states_are_the_cards() -> None:
    """A line is counted escaped; over a limit the card says that it shows none."""
    prompt_render = import_hook("osprey_prompt_render")
    shown = prompt_render.render_display_lines(["x" * 200] * 500)
    assert shown == ["x" * 200] * 500
    for lines in (["x"] * 501, ["x" * 201], ["x" * 199 + "&"]):
        with pytest.raises(prompt_render.DisplayLinesNotShown):
            prompt_render.render_display_lines(lines)


# --- 062-plot-style-from-the-root ---------------------------------------------


@pytest.fixture
def styled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A deployment root, with a style in the home directory and one in MPLCONFIGDIR."""
    root, home, config = (tmp_path / name for name in ("deployment", "home", "config"))
    root.mkdir()
    for directory in (home / ".matplotlib", home / ".config" / "matplotlib", config):
        (directory / "stylelib").mkdir(parents=True)
        (directory / "matplotlibrc").write_text("lines.linewidth: 3.5\n", encoding="utf-8")
        (directory / "stylelib" / "own.mplstyle").write_text("lines.linewidth: 4.5\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MPLCONFIGDIR", str(config))
    monkeypatch.setattr("osprey_connectors.workspace.resolve_project_root", lambda *_: root)
    monkeypatch.setattr("osprey_connectors.workspace.load_osprey_config", lambda: {})
    return root


async def _line_width(code: str = "") -> float:
    """The line width a plot starts from, after *code*."""
    result = await execute_sandbox_code(
        f"import matplotlib\nimport matplotlib.style\n{code}\n"
        "print('WIDTH', matplotlib.rcParams['lines.linewidth'])",
        create_sandbox_execution_folder(),
    )
    assert result.success, result.stderr
    return float(result.stdout.split("WIDTH")[1])


async def test_a_plot_takes_its_style_from_the_deployment_root(styled: Path) -> None:
    """2026.11.1 took it from MPLCONFIGDIR, or from the home directory without one."""
    shipped = await _line_width()
    (styled / "matplotlibrc").write_text("lines.linewidth: 7.5\n", encoding="utf-8")

    assert shipped not in (3.5, 7.5)
    assert await _line_width() == 7.5


async def test_a_style_of_its_own_is_named_by_its_path(styled: Path) -> None:
    (styled / "stylelib").mkdir()
    (styled / "stylelib" / "own.mplstyle").write_text("lines.linewidth: 5.5\n", encoding="utf-8")

    assert await _line_width("matplotlib.style.use('stylelib/own.mplstyle')") == 5.5
    with pytest.raises(AssertionError, match="'own' is not a valid package style"):
        await _line_width("matplotlib.style.use('own')")


def test_the_build_knows_the_style_and_puts_it_in_the_image(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    repo, image = init_project(tmp_path, "hello-world", "styled"), tmp_path / "image"
    image.mkdir()
    (repo / "matplotlibrc").write_text("lines.linewidth: 7.5\n", encoding="utf-8")
    (repo / "stylelib").mkdir()
    (repo / "stylelib" / "own.mplstyle").write_text("lines.linewidth: 5.5\n", encoding="utf-8")
    (repo / "strayed").mkdir()

    with caplog.at_level(logging.WARNING):
        result = run_build(repo, "--skip-lifecycle")
    _stage_source_zone(repo, image, build_inputs=())

    assert result.exit_code == 0, result.output
    [warning] = [line for line in caplog.messages if "unrecognized top-level" in line]
    assert "1 unrecognized top-level entry/entries: strayed\n" in warning
    assert (image / "matplotlibrc").is_file()
    assert (image / "stylelib" / "own.mplstyle").is_file()
