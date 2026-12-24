"""A login on one of its own targets whose list leaves the deployment's default out.

The login has a control target, so it is not refused as one without a target.
The holders pinned to the deployment's default target still answer from that
default whatever the login is on: a health run probes it, and Phoebus shows its
screens. For this login the default is a machine it may not use, so each of
them refuses with ``no_control_target`` instead of answering from it.

Both directions are covered: the real machine as the default with a login that
may be on the simulator only, and the simulator as the default with a login that
may be on the real machine only.
"""

from __future__ import annotations

import importlib

import pytest
import yaml

from osprey.mcp_server.control_system import login_start
from osprey_connectors import control_context
from osprey_connectors.control_context import ControlContext
from tests.mcp_server.conftest import assert_raises_error, get_tool_fn

_CONNECTORS = {
    "epics": {"gateways": {"read_only": {"address": "gw.invalid", "port": 5064}}},
    "virtual_accelerator": {"serving": "in_process"},
}

#: (control_system type, the login's own targets, the target its record sits on).
_SHAPES = {
    "va-on-an-epics-default": ("epics", ["va"], "va"),
    "live-on-a-va-default": ("virtual_accelerator", ["live"], "live"),
}

NO_TARGET = login_start.REASON_NO_CONTROL_TARGET


def _config(kind: str, targets: list[str]) -> dict:
    return {
        "control_system": {
            "type": kind,
            "writes": "allowed",
            "target_switch": {"targets": list(targets)},
            "connector": dict(_CONNECTORS),
        },
        "archiver": {"type": "mock_archiver"},
    }


@pytest.fixture(params=sorted(_SHAPES))
def login(request, tmp_path, monkeypatch, control_context_root):  # noqa: ARG001 - it stamps the root
    """The login's config on disk and its record on one of its own targets."""
    kind, targets, on = _SHAPES[request.param]
    config = _config(kind, targets)
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.dump(config), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONFIG_FILE", str(config_file))
    monkeypatch.setenv("OSPREY_CONFIG", str(config_file))
    control_context.write_record(ControlContext(target=on, generation=1))
    control_context.invalidate_cache()
    yield config
    control_context.invalidate_cache()


def test_the_login_is_on_a_target_of_its_own(login):
    from osprey.mcp_server.control_system.target_banner import resolve_target_situation

    situation = resolve_target_situation()

    assert situation.no_target is None
    assert situation.control_target in login["control_system"]["target_switch"]["targets"]


@pytest.mark.parametrize("handed", [False, True], ids=["section-only", "with-project-config"])
async def test_the_health_run_probes_nothing_on_the_default(login, handed):
    from osprey.health.runtime import HealthRuntime
    from osprey.runtime import NoControlTargetError

    config = login if handed else None
    async with HealthRuntime(login["control_system"], config=config) as health:
        with pytest.raises(NoControlTargetError, match="may be on"):
            await health.get_connector()
        with pytest.raises(NoControlTargetError):
            await health.get_archiver(login["archiver"])
        assert not health.ever_constructed


@pytest.mark.parametrize(
    ("module", "tool", "kwargs"),
    [
        ("bridge_tools", "phoebus_perceive", {}),
        ("bridge_tools", "phoebus_perceive_region", {"x": 0, "y": 0, "w": 10, "h": 10}),
        ("bridge_tools", "phoebus_snapshot", {"widget": "any"}),
        ("bridge_tools", "phoebus_open_panel", {"name": "anything"}),
        ("databrowser_tools", "phoebus_open_databrowser", {"channels": ["SR:DCCT"]}),
    ],
    ids=["perceive", "perceive-region", "snapshot", "open-panel", "databrowser"],
)
async def test_phoebus_shows_no_screens_of_the_default(login, module, tool, kwargs):  # noqa: ARG001
    found = getattr(importlib.import_module(f"osprey.mcp_server.phoebus.tools.{module}"), tool)

    with assert_raises_error(error_type=NO_TARGET):
        await get_tool_fn(found)(**kwargs)


def test_a_login_whose_list_holds_the_default_is_not_refused(
    tmp_path,
    monkeypatch,
    control_context_root,  # noqa: ARG001 - it stamps the root
):
    from osprey.health.runtime import _refuse_without_a_target
    from osprey.mcp_server.control_system.target_banner import refuse_off_the_default

    config = _config("epics", ["live", "va"])
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.dump(config), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONFIG_FILE", str(config_file))
    monkeypatch.setenv("OSPREY_CONFIG", str(config_file))
    control_context.write_record(ControlContext(target="va", generation=1))
    control_context.invalidate_cache()

    _refuse_without_a_target(config["control_system"], config)
    refuse_off_the_default(subject="Phoebus")
