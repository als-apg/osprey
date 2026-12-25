"""The bluesky plan-lane axis: one lane per control-system target, opt-in.

``bluesky.second_lane`` turns the single bluesky stack every project has today
into one stack per switchable target, so a session switched away from the
deployment baseline still has a lane to queue plans on. The properties pinned
here are the ones a rendered deployment depends on and a reader cannot check by
eye:

* default OFF renders exactly what it rendered before the field existed
  (the regression pin — every existing project is this case);
* a lane is named for the TARGET it serves, not for its index, in either
  baseline direction;
* the two lanes never share a port, and tiled — the one shared component —
  stays on lane 1;
* the LIVE lane's gateway address is a required compose variable, verbatim and
  UNCONDITIONALLY, because ``live`` always means the facility's own machine;
* the VA and STANDIN lanes have no such requirement, because each addresses a
  container this deployment runs for itself at a port the build already knows;
* the lane service keys are spelled in exactly one module, and every other
  holder imports them from it.

Harness follows ``test_build_injectors_comment_anchoring.py``: a literal
config.yml written into ``tmp_path``, the injector called directly, then
assertions on the parsed result.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from pathlib import Path

import pytest
import yaml as pyyaml
from jinja2 import Environment, nodes

import osprey
from osprey.bluesky_bridge_connection import (
    LANE_KEYS,
    LANE_ONE,
    SECOND_LANE_KEYS,
    lane_control_identity,
)
from osprey.cli.build_injectors import (
    _LIVE_LANE_CA_NAME_SERVERS,
    _STANDIN_COMPOSE_SERVICE,
    _inject_bluesky,
    _standin_lane_ca_name_servers,
)
from osprey.cli.build_profile import _parse_profile
from osprey.cli.build_profile_schema import (
    SECOND_LANE_PORT_STRIDE,
    BlueskyConfig,
    BlueskyExternalConfig,
    VAConfig,
)
from osprey.port_layout import DEFAULT_PORT_BASE, default_port
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import CONTROL_TARGETS

#: Lane 1's bridge port at the layout's own base — what a profile that names no
#: ``deployment.port_base`` and no ``bluesky.port`` gets. Derived rather than
#: written out so this file pins the RELATIONSHIP between the lanes and the
#: block, not a number that moves whenever the block does.
LANE_ONE_PORT = default_port("bluesky")

#: Lane 2's bridge port at the same base — the slot the block reserves for it,
#: one above lane 1.
LANE_TWO_PORT = default_port("bluesky_second_lane")

#: The tiled catalog's port, which stays on lane 1.
TILED_PORT = default_port("tiled")

CONFIG_TEMPLATE = """\
control_system:
  type: "{cs_type}"

services:
  postgresql:
    path: ./services/postgresql

# Services to deploy with `osprey up`
deployed_services:
  - postgresql

# ============================================================
# SAFETY CONTROLS
# ============================================================

# Approval workflow for sensitive operations
approval:
  enabled: true
"""


#: The ``cs_type`` that writes the simulator served in process.
IN_PROCESS = "in_process"


def _write_config(project_path: Path, cs_type: str = "epics") -> None:
    project_path.mkdir(parents=True, exist_ok=True)
    text = CONFIG_TEMPLATE.format(cs_type=cs_type)
    if cs_type == IN_PROCESS:
        text = text.replace(
            f'  type: "{IN_PROCESS}"\n',
            '  type: "virtual_accelerator"\n'
            "  connector:\n"
            "    virtual_accelerator:\n"
            "      serving: in_process\n",
        )
    (project_path / "config.yml").write_text(text, encoding="utf-8")


def _read_config(project_path: Path) -> dict:
    return pyyaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))


def _declare_lane_target(project_path: Path, lane_key: str, target: str) -> None:
    """Put a hand-written ``target`` on a lane block.

    The shape a profile's ``config:`` overlay leaves behind: it is merged into
    config.yml before the injectors run, so this is what ``_inject_bluesky``
    finds when it loads the file.
    """
    config = _read_config(project_path)
    block = config["services"].get(lane_key) or {}
    config["services"][lane_key] = {**block, "target": target}
    (project_path / "config.yml").write_text(pyyaml.safe_dump(config), encoding="utf-8")


def _pass_through(project_path: Path, *names: str, lane_key: str = "bluesky") -> None:
    """List host variables on a lane's ``env:`` passthrough axis."""
    config = _read_config(project_path)
    block = config["services"].get(lane_key) or {}
    config["services"][lane_key] = {**block, "env": list(names)}
    (project_path / "config.yml").write_text(pyyaml.safe_dump(config), encoding="utf-8")


#: A facility-run RE Manager, the shape ``bluesky.external`` takes.
EXTERNAL = BlueskyExternalConfig(
    zmq_control_addr="tcp://qserver-host:60615", insecure_plaintext=True
)


def _line_no(text: str, needle: str) -> int:
    for i, line in enumerate(text.splitlines()):
        if needle in line:
            return i
    raise AssertionError(f"{needle!r} not found in:\n{text}")


# ---------------------------------------------------------------------------
# Default: single lane, unchanged
# ---------------------------------------------------------------------------


def test_schema_default_is_single_lane() -> None:
    """The lane axis is opt-in — nothing about an existing profile changes."""
    assert BlueskyConfig().second_lane is False


def test_single_lane_render_is_byte_identical_to_pre_lane_shape(tmp_path: Path) -> None:
    """Two injections that differ only in an untouched knob render the same text.

    Byte equality, not parsed equality: the lane axis writes its keys inside the
    same ``anchored_put`` the block already used, and a stray blank line or
    re-anchored comment would be a rendered-config regression the parsed form
    cannot see.
    """
    first = tmp_path / "a"
    second = tmp_path / "b"
    _write_config(first)
    _write_config(second)

    _inject_bluesky(BlueskyConfig(plan_dir="/facility/plans"), first, VAConfig())
    _inject_bluesky(
        BlueskyConfig(plan_dir="/facility/plans", second_lane=False), second, VAConfig()
    )

    assert (first / "config.yml").read_text(encoding="utf-8") == (second / "config.yml").read_text(
        encoding="utf-8"
    )


def test_a_single_lane_beside_a_co_deployed_simulator_declares_the_simulator(
    tmp_path: Path,
) -> None:
    """An ``epics`` deployment that also deploys the virtual accelerator.

    The compose template addresses an undeclared single lane at the
    co-deployed ``virtual-accelerator`` container, so the lane runs plans on the
    simulator whatever ``control_system.type`` says. Its ``target`` is that
    machine, ``va``, so the session's plan gate compares against where plans
    actually run.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    _inject_bluesky(BlueskyConfig(), project, VAConfig())

    lane = _read_config(project)["services"]["bluesky"]
    assert lane["target"] == "va"
    assert "ca_name_servers" not in lane


def test_an_in_process_single_lane_declares_the_simulator(tmp_path: Path) -> None:
    """A lane whose worker builds the in-process simulator serves ``va``."""
    project = tmp_path / "project"
    _write_config(project, cs_type=IN_PROCESS)

    _inject_bluesky(BlueskyConfig(), project)

    assert _read_config(project)["services"]["bluesky"]["target"] == "va"


# ---------------------------------------------------------------------------
# A declared lane target: checked where the build knows the wiring, required
# where it cannot
# ---------------------------------------------------------------------------


def _refusal(project: Path, bluesky: BlueskyConfig, va: VAConfig | None = None) -> str:
    with pytest.raises(BuildProfileError) as excinfo:
        _inject_bluesky(bluesky, project, va)
    return str(excinfo.value)


def _names_key_and_targets(message: str) -> None:
    assert "services.bluesky.target" in message
    for target in CONTROL_TARGETS:
        assert repr(target) in message


@pytest.mark.parametrize("cs_type", ["epics", "virtual_accelerator"])
def test_a_channel_access_lane_with_no_address_is_refused(tmp_path: Path, cs_type: str) -> None:
    """With no simulator, no stand-in and no host address, the lane reaches nothing.

    The compose template gives such a lane no Channel Access address, so no
    declaration could make it true. The build says how to give it one.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type=cs_type)

    message = _refusal(project, BlueskyConfig())

    assert "Channel Access address" in message
    assert "EPICS_CA_NAME_SERVERS" in message
    assert "services.bluesky.env" in message
    _names_key_and_targets(message)


@pytest.mark.parametrize("name", ["EPICS_CA_NAME_SERVERS", "EPICS_CA_ADDR_LIST"])
def test_a_lane_addressed_by_the_host_without_a_declared_target_is_refused(
    tmp_path: Path, name: str
) -> None:
    """The host's own value reaches the worker, and the build cannot read it."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")
    _pass_through(project, "HTTPS_PROXY", name)

    message = _refusal(project, BlueskyConfig())

    assert name in message
    _names_key_and_targets(message)


@pytest.mark.parametrize("target", ["live", "va", "standin"])
def test_a_lane_addressed_by_the_host_serves_the_target_it_declares(
    tmp_path: Path, target: str
) -> None:
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")
    _pass_through(project, "EPICS_CA_NAME_SERVERS")
    _declare_lane_target(project, "bluesky", target)

    _inject_bluesky(BlueskyConfig(), project)

    lane = _read_config(project)["services"]["bluesky"]
    assert lane["target"] == target
    assert lane["env"] == ["EPICS_CA_NAME_SERVERS"]
    assert "ca_name_servers" not in lane


@pytest.mark.parametrize("va", [None, VAConfig()], ids=["no-simulator", "simulator"])
def test_an_external_worker_without_a_declared_target_is_refused(
    tmp_path: Path, va: VAConfig | None
) -> None:
    """A facility-run RE Manager's worker lives outside compose.

    The compose file's Channel Access address reaches only the bridge
    container, so it says nothing about the machine the worker runs plans on,
    and a deployed simulator beside it changes nothing.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    message = _refusal(project, BlueskyConfig(external=EXTERNAL), va)

    assert "bluesky.external" in message
    _names_key_and_targets(message)


@pytest.mark.parametrize("va", [None, VAConfig()], ids=["no-simulator", "simulator"])
def test_an_external_worker_serves_the_target_it_declares(
    tmp_path: Path, va: VAConfig | None
) -> None:
    """Declared ``live`` beside a deployed simulator stays ``live``: the
    compose wiring is not where the external worker's machine is decided."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")
    _declare_lane_target(project, "bluesky", "live")

    _inject_bluesky(BlueskyConfig(external=EXTERNAL), project, va)

    assert _read_config(project)["services"]["bluesky"]["target"] == "live"


#: Deployments whose own wiring would name a machine for a lane in compose:
#: an external worker is judged by none of them.
_EXTERNAL_BESIDE = [
    pytest.param("standin", VAConfig(standin=default_port("va_standin")), id="stand-in"),
    pytest.param(IN_PROCESS, None, id="in-process"),
    pytest.param("epics", VAConfig(), id="simulator"),
]


@pytest.mark.parametrize(("cs_type", "va"), _EXTERNAL_BESIDE)
def test_an_external_worker_on_any_deployment_must_declare_its_target(
    tmp_path: Path, cs_type: str, va: VAConfig | None
) -> None:
    project = tmp_path / "project"
    _write_config(project, cs_type=cs_type)

    message = _refusal(project, BlueskyConfig(external=EXTERNAL), va)

    assert "bluesky.external" in message
    _names_key_and_targets(message)


@pytest.mark.parametrize(("cs_type", "va"), _EXTERNAL_BESIDE)
@pytest.mark.parametrize("declared", ["live", "va", "standin"])
def test_an_external_worker_on_any_deployment_serves_what_it_declares(
    tmp_path: Path, cs_type: str, va: VAConfig | None, declared: str
) -> None:
    """No declaration contradicts the deployment's wiring, because none of it
    reaches the external worker; and the lane gets no dial of the build's."""
    project = tmp_path / "project"
    _write_config(project, cs_type=cs_type)
    _declare_lane_target(project, "bluesky", declared)

    _inject_bluesky(BlueskyConfig(external=EXTERNAL), project, va)

    lane = _read_config(project)["services"]["bluesky"]
    assert lane["target"] == declared
    assert "ca_name_servers" not in lane


@pytest.mark.parametrize(
    ("cs_type", "va", "wired", "declared"),
    [
        pytest.param("epics", VAConfig(), "va", "live", id="simulator"),
        pytest.param(
            "standin",
            VAConfig(standin=default_port("va_standin")),
            "standin",
            "va",
            id="stand-in",
        ),
        pytest.param(IN_PROCESS, None, "va", "live", id="in-process"),
    ],
)
def test_a_declared_target_that_contradicts_the_wiring_is_refused(
    tmp_path: Path, cs_type: str, va: VAConfig | None, wired: str, declared: str
) -> None:
    """Where the build knows the machine, a different declaration is a mistake,
    and the refusal names both."""
    project = tmp_path / "project"
    _write_config(project, cs_type=cs_type)
    _declare_lane_target(project, "bluesky", declared)

    message = _refusal(project, BlueskyConfig(), va)

    assert "services.bluesky.target" in message
    assert repr(declared) in message
    assert repr(wired) in message


@pytest.mark.parametrize("name", ["EPICS_CA_NAME_SERVERS", "EPICS_CA_ADDR_LIST"])
@pytest.mark.parametrize(
    ("cs_type", "bluesky", "va", "lane_key", "address"),
    [
        pytest.param(
            "epics",
            BlueskyConfig(),
            VAConfig(port=5064),
            "bluesky",
            "virtual-accelerator:5064",
            id="simulator",
        ),
        pytest.param(
            "epics",
            BlueskyConfig(external=EXTERNAL),
            VAConfig(port=5064),
            "bluesky",
            "virtual-accelerator:5064",
            id="external-beside-a-simulator",
        ),
        pytest.param(
            "standin",
            BlueskyConfig(),
            VAConfig(standin=default_port("va_standin")),
            "bluesky",
            f"standin:{default_port('va_standin')}",
            id="stand-in",
        ),
        pytest.param(
            "epics",
            BlueskyConfig(second_lane=True),
            VAConfig(),
            "bluesky",
            "EPICS_CA_NAME_SERVERS",
            id="pair-live-lane",
        ),
        pytest.param(
            "epics",
            BlueskyConfig(second_lane=True),
            VAConfig(),
            "bluesky_va",
            "virtual-accelerator",
            id="pair-va-lane",
        ),
    ],
)
def test_a_host_address_on_a_lane_the_build_addresses_is_refused(
    tmp_path: Path,
    cs_type: str,
    bluesky: BlueskyConfig,
    va: VAConfig,
    lane_key: str,
    address: str,
    name: str,
) -> None:
    """Two sources for one lane's Channel Access address leave its machine to
    whichever the container happens to read, so the build names both."""
    project = tmp_path / "project"
    _write_config(project, cs_type=cs_type)
    _pass_through(project, name, lane_key=lane_key)
    if bluesky.external is not None:
        _declare_lane_target(project, "bluesky", "live")

    message = _refusal(project, bluesky, va)

    assert f"services.{lane_key}.env" in message
    assert name in message
    assert address in message


def test_a_declared_target_that_matches_the_wiring_is_accepted(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")
    _declare_lane_target(project, "bluesky", "va")

    _inject_bluesky(BlueskyConfig(), project, VAConfig())

    assert _read_config(project)["services"]["bluesky"]["target"] == "va"


def test_a_declared_target_that_contradicts_a_two_lane_render_is_refused(
    tmp_path: Path,
) -> None:
    """Both lanes of a pair are wired by the build, so the same check holds."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")
    _declare_lane_target(project, "bluesky", "va")

    message = _refusal(project, BlueskyConfig(second_lane=True), VAConfig())

    assert "'va'" in message
    assert "'live'" in message


# ---------------------------------------------------------------------------
# Two lanes
# ---------------------------------------------------------------------------


def test_va_baseline_renders_a_live_second_lane(tmp_path: Path) -> None:
    """VA baseline: lane 1 = va (keys unchanged), lane 2 = live, named for it."""
    project = tmp_path / "project"
    _write_config(project, cs_type="virtual_accelerator")

    _inject_bluesky(BlueskyConfig(second_lane=True), project)

    config = _read_config(project)
    lane1 = config["services"]["bluesky"]
    lane2 = config["services"]["bluesky_live"]

    assert lane1["target"] == "va"
    assert lane1["port"] == LANE_ONE_PORT
    assert lane2["target"] == "live"
    assert lane2["path"] == "./services/bluesky"
    assert lane2["port"] == LANE_ONE_PORT + SECOND_LANE_PORT_STRIDE

    # The live lane refuses to come up on an unset gateway; the VA lane's
    # gateway is co-deployed, so it carries no such requirement.
    assert lane2["ca_name_servers"] == _LIVE_LANE_CA_NAME_SERVERS
    assert lane2["ca_name_servers"].startswith("${EPICS_CA_NAME_SERVERS:?")
    assert "ca_name_servers" not in lane1

    # tiled is the one shared component: lane 1 only.
    assert lane1["tiled_enabled"] is False
    assert lane1["tiled_port"] == TILED_PORT
    assert "tiled_enabled" not in lane2
    assert "tiled_port" not in lane2

    assert config["deployed_services"] == ["postgresql", "bluesky", "bluesky_live"]


def test_live_baseline_renders_a_va_second_lane(tmp_path: Path) -> None:
    """Live baseline: the mirror image — lane 1 = live, lane 2 = va.

    The requirement follows the TARGET, not the lane index: here it is lane 1
    that talks to the live machine, so lane 1 is the block that carries it.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())

    config = _read_config(project)
    lane1 = config["services"]["bluesky"]
    lane2 = config["services"]["bluesky_va"]

    assert lane1["target"] == "live"
    assert lane2["target"] == "va"
    assert "bluesky_live" not in config["services"]

    assert lane1["ca_name_servers"] == _LIVE_LANE_CA_NAME_SERVERS
    assert "ca_name_servers" not in lane2

    assert lane1["port"] != lane2["port"]
    # Pinned against the layout rather than against lane 1 + the stride: the
    # point of the one-port stride is that lane 2 lands on the slot the block
    # already reserves for it, and only this spelling would notice the two
    # drifting apart.
    assert lane2["port"] == LANE_TWO_PORT
    assert "tiled_port" not in lane2

    assert config["deployed_services"] == ["postgresql", "bluesky", "bluesky_va"]


def test_second_lane_carries_facility_plan_keys(tmp_path: Path) -> None:
    """Plans belong to the facility, not to a target — both lanes carry them."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    _inject_bluesky(
        BlueskyConfig(
            second_lane=True,
            plan_dir="/facility/plans",
            excluded_plans=["scan_a", "scan_b"],
        ),
        project,
        VAConfig(),
    )

    config = _read_config(project)
    for lane_key in ("bluesky", "bluesky_va"):
        lane = config["services"][lane_key]
        assert lane["plan_dir"] == "/facility/plans"
        assert lane["excluded_plans"] == os.pathsep.join(["scan_a", "scan_b"])


def test_no_lane_carries_a_devices_file(tmp_path: Path) -> None:
    """The worker's device file is the build's view, so neither lane's block
    names one."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())

    config = _read_config(project)
    for lane_key in ("bluesky", "bluesky_va"):
        assert "devices_file" not in config["services"][lane_key]


def test_second_lane_keeps_section_banner_and_list_intact(tmp_path: Path) -> None:
    """Both lanes land inside their sections, ahead of the SAFETY banner."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())

    text = (project / "config.yml").read_text(encoding="utf-8")
    assert _line_no(text, "- bluesky_va") < _line_no(text, "# SAFETY CONTROLS")
    assert _line_no(text, "  bluesky_va:") < _line_no(text, "# Services to deploy")
    assert _line_no(text, "# SAFETY CONTROLS") < _line_no(text, "approval:")


def test_second_lane_rerun_is_idempotent(tmp_path: Path) -> None:
    """A second build re-renders both lanes without duplicating either."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())
    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())

    deployed = _read_config(project)["deployed_services"]
    assert deployed.count("bluesky") == 1
    assert deployed.count("bluesky_va") == 1


def test_turning_the_second_lane_off_again_leaves_no_lane_keys(tmp_path: Path) -> None:
    """Lane 1 is regenerated whole, so its lane keys go when the axis does.

    A build renders ``config.yml`` anew before the injectors run, so a deploy
    that tried two lanes and went back to one starts from a block with no
    ``target``/``ca_name_servers`` pair, and the single lane keeps only what
    its own wiring writes. (The lane-2 BLOCK is a separate service key; the
    author drops it from ``deployed_services``, as with any other service.)
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")
    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())
    assert _read_config(project)["services"]["bluesky"]["target"] == "live"

    _write_config(project, cs_type="epics")
    _inject_bluesky(BlueskyConfig(second_lane=False), project, VAConfig())

    lane1 = _read_config(project)["services"]["bluesky"]
    assert lane1["target"] == "va"
    assert "ca_name_servers" not in lane1


def test_authored_env_is_carried_on_both_lanes(tmp_path: Path) -> None:
    """``env:`` belongs to the author — the whole-block rewrite keeps it, per lane."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    # Both lanes pre-declare an env passthrough, as `_inject_profile_services`
    # or a dotted `config:` override would have left them.
    text = (project / "config.yml").read_text(encoding="utf-8")
    text = text.replace(
        "services:\n",
        "services:\n"
        "  bluesky:\n"
        "    env:\n"
        "      - HTTPS_PROXY\n"
        "  bluesky_va:\n"
        "    env:\n"
        "      - NO_PROXY\n",
        1,
    )
    (project / "config.yml").write_text(text, encoding="utf-8")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())

    services = _read_config(project)["services"]
    assert services["bluesky"]["env"] == ["HTTPS_PROXY"]
    assert services["bluesky_va"]["env"] == ["NO_PROXY"]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cs_type", "match"),
    [
        # An in-process or ``doocs`` deployment has no Channel Access lane to serve.
        pytest.param(IN_PROCESS, "switchable deployment baseline", id="in-process"),
        pytest.param("doocs", "switchable deployment baseline", id="doocs"),
        # The lane the baseline names has to have a machine behind it.
        pytest.param(
            "standin", r"virtual_accelerator\.standin", id="standin-without-a-stand-in-port"
        ),
    ],
)
def test_second_lane_refuses_a_baseline_it_cannot_serve(
    tmp_path: Path, cs_type: str, match: str
) -> None:
    project = tmp_path / "project"
    _write_config(project, cs_type=cs_type)

    with pytest.raises(BuildProfileError, match=match):
        _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig())


def test_live_baseline_second_lane_refuses_without_a_va_service(tmp_path: Path) -> None:
    """A VA lane with no virtual accelerator to address is refused at build time.

    The lane would render, deploy, and connect to nothing — a plan queued on it
    would sit there looking merely slow. The build can see this one coming (the
    VA soft-IOC is the deployment's own service), so it says so instead.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    with pytest.raises(BuildProfileError, match="deploys none"):
        _inject_bluesky(BlueskyConfig(second_lane=True), project, None)

    # Refused before anything was written: no half-rendered pair left behind.
    assert "bluesky_va" not in (_read_config(project)["services"] or {})


def test_live_baseline_second_lane_is_allowed_with_a_va_service(tmp_path: Path) -> None:
    """The same profile with a ``virtual_accelerator:`` block renders both lanes."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig(port=5064))

    services = _read_config(project)["services"]
    assert services["bluesky"]["target"] == "live"
    assert services["bluesky_va"]["target"] == "va"


def test_va_baseline_second_lane_needs_no_va_block(tmp_path: Path) -> None:
    """No mirror check on a VA baseline — the live lane fails loudly at up-time.

    Its second lane is the LIVE lane, whose gateway is a facility address the
    build cannot verify; that is what ``${EPICS_CA_NAME_SERVERS:?}`` is for.
    Refusing here would only refuse the deployments that are correct.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="virtual_accelerator")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, None)

    services = _read_config(project)["services"]
    assert services["bluesky_live"]["ca_name_servers"] == _LIVE_LANE_CA_NAME_SERVERS


def test_the_stride_is_the_distance_between_the_two_lane_slots() -> None:
    """The stride is not a number of its own — it is the block's own spacing.

    ``bluesky`` and ``bluesky_second_lane`` are adjacent slots, so a stride that
    stopped agreeing with them would derive a lane-2 port the block had reserved
    for nobody while leaving its own slot empty.
    """
    assert SECOND_LANE_PORT_STRIDE == LANE_TWO_PORT - LANE_ONE_PORT
    assert BlueskyConfig(second_lane=True).second_lane_port() == LANE_TWO_PORT


def test_derived_lane_port_lands_on_the_reserved_slot_of_the_configured_block() -> None:
    """A deployment that moved its whole block gets the pair inside that block.

    The base is the caller's to resolve, so this is the path a build takes on a
    project with a ``deployment.port_base``: hand the base in, and the check
    that follows is run against that deployment's slots, not the layout's own.
    """
    base = DEFAULT_PORT_BASE + 5000
    config = BlueskyConfig(second_lane=True, port=default_port("bluesky", base=base))

    assert config.second_lane_port(base=base) == default_port("bluesky_second_lane", base=base)


def test_derived_lane_port_refuses_to_collide_with_tiled() -> None:
    """The derivation is re-checked against the ports the author may have moved."""
    config = BlueskyConfig(second_lane=True, tiled_enabled=True, tiled_port=LANE_TWO_PORT)
    with pytest.raises(ValueError, match="tiled_port"):
        config.second_lane_port()


def test_derived_lane_port_refuses_to_leave_the_port_range() -> None:
    config = BlueskyConfig(second_lane=True, port=65535)
    with pytest.raises(ValueError, match="1\\.\\.65535"):
        config.second_lane_port()


def test_derived_lane_port_ignores_a_disabled_tiled_port() -> None:
    """A tiled port nothing publishes cannot collide with anything."""
    config = BlueskyConfig(second_lane=True, tiled_enabled=False, tiled_port=LANE_TWO_PORT)
    assert config.second_lane_port() == LANE_TWO_PORT


def test_an_absolute_lane_one_port_that_lands_lane_two_on_a_slot_is_refused() -> None:
    """The cost of deriving lane 2: an absolute ``bluesky.port`` moves both.

    One below the tiled slot is the case a reader would not see coming — lane 1
    looks free, and it is lane 2 that lands on a published port. The refusal has
    to name the slot in the way, because the number alone says nothing about
    which service the author has to move.
    """
    config = BlueskyConfig(second_lane=True, port=default_port("tiled") - 1)

    with pytest.raises(ValueError) as excinfo:
        config.second_lane_port()

    message = str(excinfo.value)
    assert "'tiled'" in message
    assert str(default_port("tiled")) in message
    # The way out is named by the config key that moves the slot in the way.
    assert "services.bluesky.tiled_port" in message


def test_a_lane_two_port_on_a_facility_slot_is_refused_without_a_config_key() -> None:
    """The facility band has no framework key to move it, so the remedy is the
    other one — take the block's own pair back."""
    config = BlueskyConfig(second_lane=True, port=default_port("facility") - 1)

    with pytest.raises(ValueError) as excinfo:
        config.second_lane_port()

    message = str(excinfo.value)
    assert "'facility'" in message
    assert "drop the bluesky.port override" in message


def test_a_lane_two_port_clear_of_every_slot_is_allowed() -> None:
    """Only an exact slot hit refuses. A facility that deliberately parks the
    pair between slots is making a choice, not a mistake."""
    config = BlueskyConfig(second_lane=True, port=default_port("facility") + 40)

    assert config.second_lane_port() == default_port("facility") + 41


# ---------------------------------------------------------------------------
# The stand-in lane, and the live lane it no longer speaks for
# ---------------------------------------------------------------------------

#: The stand-in port the preset ships, reused here so the rendered dial in
#: these assertions is the one an operator actually gets. The preset writes
#: ``standin: true`` and the loader places it on the layout's stand-in
#: slot, so that is what this reads.
STANDIN_PORT = default_port("va_standin")
STANDIN_DIAL = f"standin:{STANDIN_PORT}"


def test_the_stand_in_dial_names_the_compose_service_not_the_config_key() -> None:
    """The lane dials a CONTAINER, so the name is the hyphenated compose key.

    Spelled out here rather than derived, because the whole value of the
    derivation is that it agrees with the VA compose template's
    ``instance_key | replace('_', '-')`` — a test that recomputed it the same
    way would agree with a typo just as happily.
    """
    assert _STANDIN_COMPOSE_SERVICE == "standin"
    assert _standin_lane_ca_name_servers(VAConfig(standin=STANDIN_PORT)) == STANDIN_DIAL


@pytest.mark.parametrize("virtual_accelerator", [None, VAConfig(), VAConfig(port=5065)])
def test_a_standin_lane_with_no_stand_in_to_dial_is_refused(
    virtual_accelerator: VAConfig | None,
) -> None:
    """No stand-in port, no container to address — refused, not left dangling.

    The build can see this one coming: the stand-in soft IOC is the
    deployment's own service, so a lane serving ``standin`` on a profile that
    deploys none would render, come up, and queue plans at nothing.
    """
    with pytest.raises(BuildProfileError, match=r"virtual_accelerator\.standin"):
        _standin_lane_ca_name_servers(virtual_accelerator)


@pytest.mark.parametrize(
    ("cs_type", "live_lane_key"),
    [("virtual_accelerator", "bluesky_live"), ("epics", "bluesky")],
)
@pytest.mark.parametrize("standin", [None, STANDIN_PORT])
def test_the_live_lane_always_requires_its_gateway_variable(
    tmp_path: Path, cs_type: str, live_lane_key: str, standin: int | None
) -> None:
    """``live`` means the facility's own machine, stand-in deployed or not.

    The pin for the whole point of making the stand-in a third target: while it
    was deployed *as* ``live``, a live lane on such a project dialed the
    co-deployed container, so ``live`` meant one machine on one deployment and
    another on the next. Now the requirement is unconditional in BOTH baseline
    directions, and a project that adds a stand-in changes nothing about the
    gateway its live lane asks for.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type=cs_type)

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig(standin=standin))

    services = _read_config(project)["services"]
    addressing = services[live_lane_key]["ca_name_servers"]
    assert addressing == _LIVE_LANE_CA_NAME_SERVERS
    assert addressing.startswith("${EPICS_CA_NAME_SERVERS:?")
    assert "standin" not in addressing


def test_a_standin_baseline_renders_a_standin_lane_and_a_va_lane(tmp_path: Path) -> None:
    """The shipped shape: a stand-in baseline pairs with the VA lane.

    Lane 1 serves ``standin`` and dials the co-deployed container, so there is
    nothing for the operator to supply and nothing for ``osprey up`` to refuse
    over — which is what makes ``osprey build && osprey up`` a no-edit story on
    a profile that sets both the stand-in and ``bluesky.second_lane``. Lane 2
    is the VA lane, NOT the live lane: a deployment handed a stand-in precisely
    so it would need no facility gateway must not be given a lane that demands
    one.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="standin")

    _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig(standin=STANDIN_PORT))

    config = _read_config(project)
    services = config["services"]
    assert services["bluesky"]["target"] == "standin"
    assert services["bluesky"]["ca_name_servers"] == STANDIN_DIAL

    # The VA lane is untouched: its gateway was always co-deployed, and the
    # stand-in is a second machine rather than a change to that one.
    assert services["bluesky_va"]["target"] == "va"
    assert "ca_name_servers" not in services["bluesky_va"]
    assert "bluesky_live" not in services
    assert config["deployed_services"] == ["postgresql", "bluesky", "bluesky_va"]


def test_the_stand_in_moves_nothing_on_a_deployment_that_is_not_baselined_on_it(
    tmp_path: Path,
) -> None:
    """Two VA-baseline renders differing only in `standin` are IDENTICAL.

    Byte-level, because the claim is about blast radius, and because it is the
    exact claim that used to be false: the stand-in once rewrote the live
    lane's gateway on any deployment that declared one. It is now a target a
    deployment is BASELINED on or not, so declaring the port without baselining
    on it must not touch the rendered plan lanes at all — not a value, not a
    port, not a deployed_services entry, not a re-anchored comment.
    """
    without = tmp_path / "without"
    with_standin = tmp_path / "with"
    for project in (without, with_standin):
        _write_config(project, cs_type="virtual_accelerator")

    _inject_bluesky(BlueskyConfig(second_lane=True), without, VAConfig())
    _inject_bluesky(BlueskyConfig(second_lane=True), with_standin, VAConfig(standin=STANDIN_PORT))

    rendered = (without / "config.yml").read_text(encoding="utf-8")
    assert rendered == (with_standin / "config.yml").read_text(encoding="utf-8")
    assert "standin" not in rendered


def test_a_stand_in_dial_survives_a_rebuild_unquoted(tmp_path: Path) -> None:
    """`standin:<port>` is a plain YAML scalar, and stays one on re-injection.

    The dial carries a colon, which is the character that decides whether the
    emitter wrote a scalar or something the next build reads back as a mapping.
    A second injection reads the file it wrote, so this is the round trip that
    would catch it.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="standin")
    va = VAConfig(standin=STANDIN_PORT)

    _inject_bluesky(BlueskyConfig(second_lane=True), project, va)
    first = (project / "config.yml").read_text(encoding="utf-8")
    _inject_bluesky(BlueskyConfig(second_lane=True), project, va)

    assert (project / "config.yml").read_text(encoding="utf-8") == first
    assert _read_config(project)["services"]["bluesky"]["ca_name_servers"] == STANDIN_DIAL


def test_a_single_lane_deploy_beside_a_stand_in_carries_no_gateway_key(tmp_path: Path) -> None:
    """`ca_name_servers` stays LANE-SCOPED. A co-deployed stand-in does not widen it.

    A one-lane deployment on the VA baseline serves the VA and nothing else, so
    it declares no lane identity at all — writing the dial anyway would hand
    the single lane an addressing key it never had, and the stand-in running
    beside it is a machine this lane does not serve.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="virtual_accelerator")

    _inject_bluesky(BlueskyConfig(), project, VAConfig(standin=STANDIN_PORT))

    services = _read_config(project)["services"]
    assert "ca_name_servers" not in services["bluesky"]
    assert services["bluesky"]["target"] == "va"


def test_a_single_lane_deploy_on_the_stand_in_dials_the_stand_in(tmp_path: Path) -> None:
    """The one single lane that declares its target.

    A lane with no ``target`` is addressed by the compose template's fallback,
    and that fallback is the co-deployed virtual accelerator. On a stand-in
    baseline that is the WRONG machine: the deployment runs two soft IOCs, and
    a bare single lane would queue every plan against the simulator while the
    bridge reported the stand-in. So this lane — alone among single lanes —
    carries the target the baseline names and the dial that reaches it, and
    still renders no sibling: one lane, pointed at the right machine.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="standin")

    _inject_bluesky(BlueskyConfig(), project, VAConfig(standin=STANDIN_PORT))

    config = _read_config(project)
    lane = config["services"]["bluesky"]
    assert lane["target"] == "standin"
    assert lane["ca_name_servers"] == STANDIN_DIAL
    for key in SECOND_LANE_KEYS.values():
        assert key not in config["services"], key
    assert config["deployed_services"] == ["postgresql", "bluesky"]


def test_a_single_lane_deploy_on_the_stand_in_refuses_without_a_stand_in_port(
    tmp_path: Path,
) -> None:
    """The refusal the two-lane case gets, for the same reason: the lane the
    baseline names has to have a machine behind it."""
    project = tmp_path / "project"
    _write_config(project, cs_type="standin")

    with pytest.raises(BuildProfileError, match=r"virtual_accelerator\.standin"):
        _inject_bluesky(BlueskyConfig(), project, VAConfig())


# ---------------------------------------------------------------------------
# Profile round-trip
# ---------------------------------------------------------------------------


def test_profile_round_trip() -> None:
    """``bluesky.second_lane`` survives the profile parser, and defaults off."""
    profile = _parse_profile(pyyaml.safe_load("name: lanes\nbluesky:\n  second_lane: true\n"))
    assert profile.bluesky is not None
    assert profile.bluesky.second_lane is True

    profile = _parse_profile(pyyaml.safe_load(f"name: lanes\nbluesky:\n  port: {LANE_ONE_PORT}\n"))
    assert profile.bluesky is not None
    assert profile.bluesky.second_lane is False


# ---------------------------------------------------------------------------
# The declared lane target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lane_key", list(LANE_KEYS))
def test_a_lane_target_that_names_no_control_target_is_refused(
    tmp_path: Path, lane_key: str
) -> None:
    """The one lane-target mistake no runtime signal can repair.

    A target that does not RESOLVE is a deployment that has not described its
    machine yet, and the bridge falls back to the baseline for it. A target
    that is not one of :data:`~osprey_connectors.types.CONTROL_TARGETS` is a
    typo, and it would fall back forever while the author went on believing the
    lane served what they wrote.
    Every lane key is swept, not just the ones this build renders: a block left
    behind by a profile that once set ``second_lane`` keeps its target, and the
    bridge reads it whether or not this build wrote it.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")
    _declare_lane_target(project, lane_key, "prod")

    with pytest.raises(BuildProfileError) as excinfo:
        _inject_bluesky(BlueskyConfig(), project, VAConfig())

    message = str(excinfo.value)
    assert f"services.{lane_key}.target" in message
    assert "'prod'" in message
    for target in CONTROL_TARGETS:
        assert repr(target) in message


def test_a_lane_whose_target_resolves_to_nothing_is_named_at_build_time(
    tmp_path: Path, caplog
) -> None:
    """A VA baseline's live lane has no connector block, and should be told so.

    Not a refusal — that lane is the shipped, correct case, and its gateway
    arrives at ``osprey up`` as EPICS_CA_NAME_SERVERS. What it does not have is
    a block of its own, so it inherits the deployment-wide write posture, and
    the build is where an author can still do something about that.
    """
    project = tmp_path / "project"
    _write_config(project, cs_type="virtual_accelerator")

    with caplog.at_level(logging.WARNING):
        _inject_bluesky(BlueskyConfig(second_lane=True), project, None)

    assert "bluesky_live" in caplog.text
    assert "control_system.connector.epics" in caplog.text


def test_a_live_baseline_pair_names_no_lane_at_build_time(tmp_path: Path, caplog) -> None:
    """Both of its targets resolve, so neither lane is short of anything."""
    project = tmp_path / "project"
    _write_config(project, cs_type="epics")

    with caplog.at_level(logging.WARNING):
        _inject_bluesky(BlueskyConfig(second_lane=True), project, VAConfig(port=5064))

    assert "control_system.connector" not in caplog.text


# ---------------------------------------------------------------------------
# One registry of lane service keys
# ---------------------------------------------------------------------------

#: The one module allowed to spell a lane service key. Everything else under
#: ``src/osprey`` imports from it.
_LANE_REGISTRY_MODULE = "bluesky_bridge_connection.py"

#: Deployed into a project's own venv and run by Claude Code as a standalone
#: script, so it can import nothing from OSPREY at all — its lane literals are
#: restated on purpose, and ``tests/registry/test_target_switch_pins.py`` is
#: what keeps them in step. Excluded here rather than exempted quietly.
_STANDALONE_TEMPLATES = "templates"

#: An upgrade entry reads the keys an older release wrote, so it states them
#: itself: the registry's keys are those of this release, and an entry whose
#: words moved with them would stop finding the older ones.
_UPGRADE_ENTRIES = ("upgrade", "entries")

#: The panel module that addresses lane 1. JavaScript cannot import the Python
#: registry, so its copy of the key is pinned by test instead.
_LANE_CLIENT_JS = (
    Path(osprey.__file__).parent
    / "interfaces"
    / "bluesky_web"
    / "panels"
    / "bluesky"
    / "lane-client.js"
)


def test_the_lane_service_keys_are_spelled_in_exactly_one_module() -> None:
    """No module but the registry writes a lane key as a string literal.

    The drift this forbids is not cosmetic. A holder that respells a lane key
    keeps working right up until a key is ADDED, at which point it silently
    provisions, sweeps or projects a lane short — a bridge with no launch token
    minted for it, a lane the Reach Contract cannot dial, a device file staged
    for two lanes out of three. Nothing fails; the deployment is simply missing
    a machine. Importing from one registry makes that impossible by
    construction, and this test is what keeps it imported.

    Exact-match on whole string constants, so prose that NAMES a lane in a
    docstring or a comment is untouched — the rule is about the value a module
    computes with, not about what it is allowed to explain.
    """
    package_root = Path(osprey.__file__).parent
    lane_keys = set(SECOND_LANE_KEYS.values())

    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root)
        if path.name == _LANE_REGISTRY_MODULE or relative.parts[0] == _STANDALONE_TEMPLATES:
            continue
        if relative.parts[:2] == _UPGRADE_ENTRIES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in lane_keys:
                offenders.append(f"{relative}:{node.lineno} spells {node.value!r}")

    assert offenders == [], (
        "Lane service keys belong to osprey.bluesky_bridge_connection. Import "
        "SECOND_LANE_KEYS or LANE_KEYS instead of respelling them:\n  " + "\n  ".join(offenders)
    )


def test_no_template_spells_a_lane_service_key() -> None:
    """No Jinja template writes a second-lane key as a string constant.

    A template that respells a lane key renders a lane short the moment the
    registry grows: ``osprey up`` provisions the new lane, and the compose file
    hands no container its address. Templates read the keys from the render
    context's ``bluesky_second_lane_keys`` instead.

    Only Jinja constants count. Parsing drops ``{# #}`` comments and YAML ``#``
    lines are template data, so prose that names a lane stays allowed, the same
    rule the module test above applies to docstrings. No template is exempt:
    the ``.py`` rule's exemption covers the standalone hook scripts, and no
    template is one.
    """
    package_root = Path(osprey.__file__).parent
    lane_keys = set(SECOND_LANE_KEYS.values())
    env = Environment()

    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.j2")):
        relative = path.relative_to(package_root)
        tree = env.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.find_all(nodes.Const):
            if node.value in lane_keys:
                offenders.append(f"{relative}:{node.lineno} spells {node.value!r}")

    assert offenders == [], (
        "Templates read lane service keys from the render context's "
        "bluesky_second_lane_keys instead of respelling them:\n  " + "\n  ".join(offenders)
    )


def test_the_panel_addresses_lane_one_by_the_registry_key() -> None:
    """The panel's own ``LANE_ONE`` is the registry's, spelled once.

    JavaScript cannot import the Python registry, so this literal is the one
    respelling the rule above cannot reach. It is load-bearing: every request
    the panel addresses to lane 1 goes out bare, and a respelled key would
    address a lane the sidecar does not serve.
    """
    source = _LANE_CLIENT_JS.read_text(encoding="utf-8")
    assert f"export const LANE_ONE = '{LANE_ONE}';" in source, (
        f"{_LANE_CLIENT_JS} must spell lane 1's service key as the registry "
        f"does ({LANE_ONE!r}); found:\n"
        + "\n".join(line for line in source.splitlines() if "LANE_ONE =" in line)
    )


def test_the_registry_covers_every_control_target() -> None:
    """A lane can serve any target, so every target has a lane key.

    The registry restates the target names as literals to stay a leaf module;
    this is what makes that safe. A target added to the connector package with
    no lane key here would be a machine no deployment could queue plans on, and
    the build would name the lane ``None``.
    """
    from osprey_connectors import types as connector_types

    assert set(SECOND_LANE_KEYS) == set(connector_types.CONTROL_TARGETS)
    assert LANE_KEYS == (LANE_ONE, *SECOND_LANE_KEYS.values())
    assert len(set(LANE_KEYS)) == len(LANE_KEYS)


#: The control-identity charset: a Linux account name a lane service runs as.
#: Restated here, not imported, so the registry module stays a leaf.
_IDENTITY_CHARSET = re.compile(r"^[a-z_][a-z0-9._-]{0,31}$")

#: An RFC 1123 label: lowercase alphanumerics and hyphens, alphanumeric at
#: both ends, at most 63 characters.
_RFC1123_LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")


@pytest.mark.parametrize(
    ("lane", "identity"),
    [
        ("bluesky", "osprey-bluesky"),
        ("bluesky_va", "osprey-bluesky-va"),
        ("bluesky_live", "osprey-bluesky-live"),
        ("bluesky_standin", "osprey-bluesky-standin"),
    ],
)
def test_lane_control_identity_names_each_lane(lane: str, identity: str) -> None:
    assert lane_control_identity(lane) == identity


def test_lane_control_identity_covers_every_lane_key() -> None:
    """Every registry key has an identity, and no two lanes share one."""
    identities = [lane_control_identity(lane) for lane in LANE_KEYS]
    assert len(set(identities)) == len(LANE_KEYS)


@pytest.mark.parametrize("lane", LANE_KEYS)
def test_lane_control_identity_is_a_valid_account_and_host_name(lane: str) -> None:
    identity = lane_control_identity(lane)
    assert len(identity) <= 32
    assert _IDENTITY_CHARSET.fullmatch(identity), identity
    assert _RFC1123_LABEL.fullmatch(identity), identity


@pytest.mark.parametrize("lane", ["", "bluesky-va", "BLUESKY", "va", "tiled", "bluesky_nope"])
def test_lane_control_identity_refuses_a_lane_outside_the_registry(lane: str) -> None:
    with pytest.raises(ValueError, match="bluesky plan lane"):
        lane_control_identity(lane)
