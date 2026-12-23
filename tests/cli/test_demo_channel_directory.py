"""The demo preset's ``channel_directory`` section: VA-only, kept by a connector switch, turned off by a child.

The preset ships the section without ``type``, so a demo build lists the simulator's
channels and IOC health PVs and replays a packaged alarm feed with no EPICS service
and no Kafka client. ``osprey set connector=epics`` keeps the section and the build
(D7: a section without ``type`` is never a refusal), and a profile extending the
preset turns it off with ``channel_directory: null``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile_archiver import _expand_dotted
from osprey.cli.build_profile_resolve import resolve_build_document, resolve_build_profile
from osprey.cli.main import cli
from osprey.services.channel_directory.resolve import resolve_section
from osprey_connectors.workspace import BUILD_DIR_NAME
from tests._builds import BuiltProject, init_project
from tests.cli._lifecycle_build import invoke_build
from tests.fixtures.lifecycle_repo import (
    EXEMPLAR_DIRNAME,
    build_exemplar_repo,
    preserved_environ,
)

SERVER = "channel-directory"
SECTION = {
    "alarm_state": {"replay_file": "demo:example-alarms"},
    "fleet": {"period_s": 10},
}


def _build(repo: Path) -> Path:
    """Build *repo*; the render dir."""
    with preserved_environ():
        result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return repo / BUILD_DIR_NAME


def _config(render: Path) -> dict[str, Any]:
    return yaml.safe_load((render / "config.yml").read_text(encoding="utf-8"))


def _servers(render: Path) -> set[str]:
    return set(json.loads((render / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"])


def test_the_preset_states_the_section_as_one_nested_mapping() -> None:
    profile, _profile_dir = resolve_build_profile(None, "demo")

    assert profile.config["channel_directory"] == SECTION
    assert not [key for key in profile.config if key.startswith("channel_directory.")]


def test_the_preset_section_is_va_only() -> None:
    profile, _profile_dir = resolve_build_profile(None, "demo")

    resolved = resolve_section(_expand_dotted(profile.config))

    assert resolved is not None
    assert resolved.type is None
    assert resolved.replay_file == "demo:example-alarms"


def test_the_demo_build_renders_the_section_and_the_server(built_demo: BuiltProject) -> None:
    render = built_demo.build_dir

    assert _config(render)["channel_directory"] == SECTION
    assert SERVER in _servers(render)


def test_connector_epics_still_builds_with_the_section(tmp_path: Path) -> None:
    repo = build_exemplar_repo(tmp_path / EXEMPLAR_DIRNAME)
    switched = CliRunner().invoke(cli, ["set", "--repo", str(repo), "connector=epics"])
    assert switched.exit_code == 0, switched.output
    render = _build(repo)

    config = _config(render)
    assert config["control_system"]["type"] == "epics"
    assert config["channel_directory"] == SECTION
    assert SERVER in _servers(render)


def test_a_child_of_the_preset_turns_the_nested_section_off_with_null(tmp_path: Path) -> None:
    child = tmp_path / "profile.yml"
    child.write_text(
        "name: Narrowed\nproject_name: demo\nextends: demo\nconfig:\n  channel_directory: null\n",
        encoding="utf-8",
    )

    profile = resolve_build_document(child, None, ()).profile

    config = _expand_dotted(profile.config)
    assert config["channel_directory"] is None
    assert resolve_section(config) is None


@pytest.mark.parametrize("off", [False, True], ids=["stated", "null"])
def test_a_build_renders_the_server_only_with_the_section_on(tmp_path: Path, off: bool) -> None:
    repo = init_project(tmp_path, "hello-world", "small")
    profile = repo / "profile.yml"
    document = yaml.safe_load(profile.read_text(encoding="utf-8"))
    document["config"]["channel_directory"] = None if off else SECTION
    profile.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    render = _build(repo)

    assert (resolve_section(_config(render)) is None) is off
    assert (SERVER not in _servers(render)) is off
