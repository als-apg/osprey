"""The application in a rendered deployment: three shapes built for real, no container started.

A deployment may switch the application on before it has a list or a real
machine: it still builds, and the Channels tab shows no machine state view. A
rebuild keeps the saved states.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from machine_state_app import APP_NAME
from machine_state_app.shapes import Cell, ListEntry, SavedChannel
from machine_state_app.store import StateStore, state_directory

from osprey.apps.sdk.testing import Deployment, RenderedTree, plain_tree, synthetic_deployment
from osprey.interfaces.channel_finder.app import create_app
from osprey.profiles import presets
from osprey_connectors.config import config_anchored_at
from osprey_connectors.types import TARGET_LIVE, target_configured
from osprey_connectors.v2.record import parse_instant

APP_DIR = Path(presets.__file__).parent / "apps" / APP_NAME
LOGIN = "operator"
NOON = parse_instant("2027-01-05T12:00:00+00:00")
LIST = [{"channel": "Q1:SP", "system": "Magnets"}]
#: A real machine beside the simulator the deployment runs on. Nothing here connects to it.
REAL_MACHINE = {
    "config": {
        "control_system.connector.epics": {
            "timeout_s": 5.0,
            "gateways": {
                "read_only": {"address": "127.0.0.1", "port": 5999, "use_name_server": False}
            },
        }
    }
}


def _deployment(root: Path, *, has_list: bool = True, has_live: bool = True) -> Deployment:
    facility = plain_tree()
    if has_list:
        facility["machine_state.yaml"] = LIST
    return synthetic_deployment(
        root,
        apps={APP_NAME: APP_DIR},
        facility=facility,
        logins={LOGIN: "asked"},
        profile=REAL_MACHINE if has_live else None,
    )


@pytest.fixture
def view_is_on(monkeypatch: pytest.MonkeyPatch) -> Callable[[RenderedTree], Any]:
    """What the Channels tab of a render's login is told about the view."""

    def told(tree: RenderedTree) -> Any:
        config = tree.configs[LOGIN]
        monkeypatch.setenv("OSPREY_CONFIG", str(config))
        monkeypatch.setenv("CONFIG_FILE", str(config))
        with (
            config_anchored_at(config),
            TestClient(create_app(project_cwd=str(config.parent))) as client,
        ):
            answer = client.get("/api/info")
        assert answer.status_code == 200, answer.text
        return answer.json()["machine_state"]

    return told


@pytest.mark.parametrize(
    ("has_list", "has_live", "view"),
    [
        pytest.param(True, True, True, id="a list and a real machine"),
        pytest.param(False, True, False, id="no list"),
        pytest.param(True, False, False, id="no real machine"),
    ],
)
def test_every_shape_builds_and_the_view_needs_both(
    tmp_path: Path,
    view_is_on: Callable[[RenderedTree], Any],
    has_list: bool,
    has_live: bool,
    view: bool,
) -> None:
    tree = _deployment(tmp_path / "site", has_list=has_list, has_live=has_live).build()

    # The application is on in all three, so only the list and the machine decide.
    config = tree.config(LOGIN)
    assert config["web"]["panels"][APP_NAME]["enabled"] is True
    assert tree.serve(LOGIN, APP_NAME).app == APP_NAME
    assert tree.facility.get("machine_state") == (LIST if has_list else None)
    assert target_configured(config["control_system"], TARGET_LIVE) is has_live

    assert view_is_on(tree) is view


def _state_dir(tree: RenderedTree) -> Path:
    """The directory the backend keeps its states in, as the host path its mounts give it."""
    with tree.serve(LOGIN, APP_NAME).environment():
        return state_directory()


def _volumes(tree: RenderedTree) -> list[str]:
    compose = tree.build_dir / "services" / APP_NAME / "docker-compose.yml"
    return yaml.safe_load(compose.read_text(encoding="utf-8"))["services"][APP_NAME]["volumes"]


def _files(directory: Path) -> dict[str, tuple[bytes, int, int]]:
    """Every file below *directory*: its content, inode and time of change."""
    return {
        str(path.relative_to(directory)): (
            path.read_bytes(),
            path.stat().st_ino,
            path.stat().st_mtime_ns,
        )
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_a_second_build_keeps_the_saved_states(tmp_path: Path) -> None:
    deployment = _deployment(tmp_path / "site")
    first = deployment.build()
    state_dir = _state_dir(first)
    # On the host and outside the render, which every build writes anew.
    assert state_dir.is_relative_to(deployment.root.resolve())
    assert not state_dir.is_relative_to(first.build_dir.resolve())

    store = StateStore(state_dir)
    cell = Cell(value=1.5, at=NOON, severity=0)
    saved = store.save(
        name="Before the shutdown",
        comment="",
        at=NOON,
        source="live",
        channels={"Q1:SP": SavedChannel(entry=ListEntry(channel="Q1:SP"), unit="A", cell=cell)},
        person=LOGIN,
        by_agent=False,
    )
    store.mark_reference(saved.id, person=LOGIN, by_agent=False)
    kept = _files(state_dir)
    assert len(kept) == 2, "one state and the record"
    volumes = _volumes(first)

    second = deployment.build()

    assert _files(state_dir) == kept
    assert _state_dir(second) == state_dir
    assert _volumes(second) == volumes
