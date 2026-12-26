"""A login on one of its own targets whose list leaves the deployment's default out.

The login has a control target, so it is not refused as one without a target.
A health run is pinned to the deployment's default target and probes that
default whatever the login is on. For this login the default is a machine it
may not use, so the run refuses with ``no_control_target`` instead of answering
from it.

Both directions are covered: the real machine as the default with a login that
may be on the simulator only, and the simulator as the default with a login that
may be on the real machine only.
"""

from __future__ import annotations

import pytest
import yaml

from osprey_connectors import control_context
from osprey_connectors.control_context import ControlContext

_CONNECTORS = {
    "epics": {"gateways": {"read_only": {"address": "gw.invalid", "port": 5064}}},
    "virtual_accelerator": {"serving": "in_process"},
}

#: (control_system type, the login's own targets, the target its record sits on).
_SHAPES = {
    "va-on-an-epics-default": ("epics", ["va"], "va"),
    "live-on-a-va-default": ("virtual_accelerator", ["live"], "live"),
}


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


def test_a_login_whose_list_holds_the_default_is_not_refused(
    tmp_path,
    monkeypatch,
    control_context_root,  # noqa: ARG001 - it stamps the root
):
    from osprey.health.runtime import _refuse_without_a_target

    config = _config("epics", ["live", "va"])
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.dump(config), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONFIG_FILE", str(config_file))
    monkeypatch.setenv("OSPREY_CONFIG", str(config_file))
    control_context.write_record(ControlContext(target="va", generation=1))
    control_context.invalidate_cache()

    _refuse_without_a_target(config["control_system"], config)
