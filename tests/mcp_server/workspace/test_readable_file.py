"""Which files on disk the artifact tools hand to a person."""

import tempfile
from pathlib import Path

import pytest

from osprey.mcp_server.workspace.readable_file import readable_file
from osprey.mcp_server.workspace.tools.artifact_register import artifact_register
from osprey.stores.artifact_store import get_artifact_store
from tests.mcp_server.conftest import assert_raises_error, get_tool_fn


@pytest.fixture
def zones(tmp_path, monkeypatch):
    """A project, its agent data and a temporary directory, with nothing else readable."""
    project, data, temp, outside = (
        tmp_path / name for name in ("project", "agent_data", "temp", "outside")
    )
    for folder in (project, data, temp, outside):
        folder.mkdir()
    monkeypatch.setattr("osprey_connectors.workspace.load_osprey_config", dict)
    monkeypatch.setattr("osprey_connectors.workspace.resolve_project_root", lambda _config: project)
    monkeypatch.setattr("osprey_connectors.workspace.resolve_agent_data_root", lambda: data)
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    return {"project": project, "data": data, "temp": temp, "outside": outside}


@pytest.mark.parametrize("zone", ["project", "data", "temp"])
def test_a_file_the_agent_may_read_is_returned(zones, zone):
    path = zones[zone] / "plot.png"
    path.write_bytes(b"png")
    assert readable_file(path) == path.resolve()


def test_a_relative_path_is_anchored_on_the_project(zones):
    (zones["project"] / "table.csv").write_text("a\n")
    assert readable_file("table.csv") == (zones["project"] / "table.csv").resolve()


def test_a_file_elsewhere_is_refused(zones):
    path = zones["outside"] / "notes.txt"
    path.write_text("private")
    with pytest.raises(PermissionError):
        readable_file(path)


def test_climbing_out_of_the_project_is_refused(zones):
    (zones["outside"] / "notes.txt").write_text("private")
    with pytest.raises(PermissionError):
        readable_file("../outside/notes.txt")


def test_a_link_out_of_the_project_is_refused(zones):
    target = zones["outside"] / "notes.txt"
    target.write_text("private")
    link = zones["project"] / "innocent.txt"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        readable_file(link)


@pytest.mark.parametrize("name", [".env", ".env.users", ".ENV", "deep/.env.shared"])
def test_an_env_file_inside_the_project_is_refused(zones, name):
    path = zones["project"] / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("TOKEN=x")
    with pytest.raises(PermissionError):
        readable_file(path)


def test_a_link_to_an_env_file_is_refused(zones):
    (zones["project"] / ".env").write_text("TOKEN=x")
    link = zones["data"] / "table.csv"
    link.symlink_to(zones["project"] / ".env")
    with pytest.raises(PermissionError):
        readable_file(link)


@pytest.mark.parametrize(
    "name",
    ["var/runtime/bluesky_curve/bridge/proxy.key_secret", "var/state/x.json", "VAR/runtime/x"],
)
def test_the_deployments_own_state_is_refused(zones, name):
    path = zones["project"] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("secret-key")
    with pytest.raises(PermissionError):
        readable_file(name)


def test_agent_data_inside_the_state_folder_is_returned(zones, monkeypatch):
    data = zones["project"] / "var" / "agent_data"
    data.mkdir(parents=True)
    monkeypatch.setattr("osprey_connectors.workspace.resolve_agent_data_root", lambda: data)
    assert readable_file("var/agent_data/plot.png") == (data / "plot.png").resolve()


def test_the_configured_private_key_is_refused(zones, monkeypatch):
    security = {"certificate": "certs/client.pem", "private_key": "certs/client.key.pem"}
    config = {"control_system": {"connector": {"opcua": {"security": security}}}}
    monkeypatch.setattr("osprey_connectors.workspace.load_osprey_config", lambda: config)
    with pytest.raises(PermissionError):
        readable_file("certs/client.key.pem")
    assert readable_file("certs/client.pem") == (zones["project"] / "certs/client.pem").resolve()


@pytest.mark.usefixtures("zones")
@pytest.mark.parametrize("path", ["/proc/self/environ", "/proc/1/cmdline", "/etc/passwd"])
def test_a_system_file_is_refused(path):
    with pytest.raises(PermissionError):
        readable_file(path)


async def test_the_tool_stores_nothing_from_outside(zones):
    secret = zones["outside"] / "key.txt"
    secret.write_text("CONTENT-OF-THE-KEY")
    before = len(get_artifact_store().list_entries())
    with assert_raises_error(error_type="permission_denied") as caught:
        await get_tool_fn(artifact_register)(title="Notes", file_path=str(secret))
    assert "CONTENT-OF-THE-KEY" not in str(caught["envelope"])
    assert len(get_artifact_store().list_entries()) == before


async def test_the_tool_does_not_say_whether_a_file_outside_exists(zones):
    messages = []
    (zones["outside"] / "there.txt").write_text("x")
    for name in ("there.txt", "gone.txt"):
        with assert_raises_error(error_type="permission_denied") as caught:
            await get_tool_fn(artifact_register)(
                title="Notes", file_path=str(Path(zones["outside"]) / name)
            )
        messages.append(caught["envelope"]["error_message"].replace(name, "NAME"))
    assert messages[0] == messages[1]
