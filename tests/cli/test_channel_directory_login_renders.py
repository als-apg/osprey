"""Of the shared logins, only the channel finder carries the ``channel-directory`` server.

The exemplar holds the three shared logins ``osprey init --preset demo`` writes; the
host's profile then replaces the preset's ``channel_directory`` section with a facility
directory and one build renders every login. The section reaches each login's
render through the deployment's config, so the logbook and knowledge logins
switch the server off by name.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from osprey_connectors.workspace import BUILD_DIR_NAME
from tests.cli._lifecycle_build import invoke_build
from tests.fixtures.lifecycle_repo import (
    EXEMPLAR_DIRNAME,
    build_exemplar_repo,
    preserved_environ,
)

SERVER = "channel-directory"
LOGINS = ("channel-finder", "logbook", "knowledge")
REPO = EXEMPLAR_DIRNAME
SECTION = {"type": "channelfinder", "settings": {"url": "https://directory.example/api"}}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The exemplar with a configured ``channel_directory`` section, built once."""
    repo = build_exemplar_repo(tmp_path_factory.mktemp("channel-directory-logins") / REPO)
    profile = repo / "profile.yml"
    document = yaml.safe_load(profile.read_text(encoding="utf-8"))
    document["config"]["channel_directory"] = SECTION
    profile.write_text(yaml.safe_dump(document, sort_keys=False), "utf-8")
    with preserved_environ():
        result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    return repo / BUILD_DIR_NAME


def _servers(render: Path) -> set[str]:
    return set(json.loads((render / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"])


def test_the_host_render_carries_the_server(built: Path) -> None:
    assert SERVER in _servers(built)


def test_only_the_channel_finder_login_carries_the_server(built: Path) -> None:
    logins = {login: SERVER in _servers(built / f"{REPO}-{login}") for login in LOGINS}

    assert logins == {"channel-finder": True, "logbook": False, "knowledge": False}


@pytest.mark.parametrize("login", ["logbook", "knowledge"])
def test_an_opted_out_login_names_the_switch_in_its_config(built: Path, login: str) -> None:
    config = yaml.safe_load((built / f"{REPO}-{login}" / "config.yml").read_text(encoding="utf-8"))

    assert config["claude_code"]["servers"][SERVER]["enabled"] is False


@pytest.mark.parametrize(
    "render", ["", *(f"{REPO}-{login}" for login in LOGINS)], ids=["host", *LOGINS]
)
def test_the_configured_section_reaches_the_render(built: Path, render: str) -> None:
    config = yaml.safe_load((built / render / "config.yml").read_text(encoding="utf-8"))

    assert config["channel_directory"] == SECTION
