"""A login with no control target, through every entry point that would reach a machine.

The deployment's default target is the real machine (``epics``); the login's
file says it may be on the simulator only (``targets: [va]``), whose start the
switch has not answered yet. The record is opened the way a controls server
opens it at startup (:func:`claim_control_context` with the login's config),
and every test then calls one public entry point and asserts that it refuses,
or answers "none", instead of reading, writing, planning or reporting against
the default target.

The ordinary paths are pinned elsewhere; this file holds only the refusals. The
window in which the record is ahead of the connector-host child is pinned on a
real child pair in ``tests/integration/test_login_targets_pair.py``.
"""

from __future__ import annotations

import json

import pytest
import yaml

from osprey.mcp_server.control_system import login_start
from osprey.mcp_server.control_system.server_context import (
    claim_control_context,
    initialize_server_context,
)
from osprey_connectors import control_context
from osprey_connectors.identity import acting_identity
from tests.facility.served_tree import served_tree
from tests.mcp_server.conftest import assert_raises_error, extract_response_dict, get_tool_fn

#: The deployment's default target is the real machine; the login may be on the simulator only.
CONFIG = {
    "control_system": {
        "type": "epics",
        # The tier allows writes, so a refusal below is the login's, not the tier's.
        "writes": "allowed",
        "target_switch": {"targets": ["va"]},
        "connector": {
            "epics": {"gateways": {"read_only": {"address": "gw.invalid", "port": 5064}}},
            "virtual_accelerator": {"serving": "in_process"},
        },
    },
    "archiver": {"type": "mock_archiver"},
}

_READ = {
    "channels": ["SR:DCCT"],
    "start_time": "2024-01-15T10:00:00",
    "end_time": "2024-01-15T10:05:00",
}

NO_TARGET = login_start.REASON_NO_CONTROL_TARGET

pytestmark = pytest.mark.usefixtures("project")


@pytest.fixture
def project(tmp_path, monkeypatch, control_context_root):  # noqa: ARG001 - it stamps the root
    """The rendered login: its config on disk, the server context built from it, the record opened."""
    project = served_tree(tmp_path, readings=["SR:DCCT"]).parent.parent
    monkeypatch.chdir(project)
    config_file = project / "config.yml"
    config_file.write_text(yaml.dump(CONFIG), encoding="utf-8")
    monkeypatch.setenv("CONFIG_FILE", str(config_file))
    monkeypatch.setenv("OSPREY_CONFIG", str(config_file))
    initialize_server_context()
    claim_control_context(baseline="live", targets=("live", "va"), config=CONFIG)
    control_context.invalidate_cache()
    return project


# -- the record says so ------------------------------------------------------------


def test_the_owner_writes_the_login_s_missing_target_into_the_record():
    record = control_context.read_record()

    assert record is not None
    assert record.target is None
    assert record.no_target == control_context.NoTarget(targets=("va",), start="va")
    payload = json.loads(control_context.record_path().read_text(encoding="utf-8"))
    assert payload["schema"] == 2


# -- the controls server -----------------------------------------------------------


async def test_channel_read_is_refused():
    from osprey.mcp_server.control_system.tools.channel_read import channel_read

    with assert_raises_error(error_type=NO_TARGET) as caught:
        await get_tool_fn(channel_read)(channels=["SR:DCCT"])

    assert "no control target" in caught["envelope"]["error_message"]


async def test_channel_write_is_refused():
    from osprey.mcp_server.control_system.tools.channel_write import channel_write

    with assert_raises_error(error_type=NO_TARGET):
        await get_tool_fn(channel_write)(operations=[{"channel": "SR:DCCT", "value": 1.0}])


async def test_archiver_read_is_refused_rather_than_serving_the_default_s_history():
    from osprey.mcp_server.control_system.tools.archiver_read import archiver_read

    result = None
    with assert_raises_error(error_type=NO_TARGET):
        result = await get_tool_fn(archiver_read)(**_READ)
    assert result is None or extract_response_dict(result)["status"] != "success"


async def test_the_roster_says_the_login_is_on_no_target():
    from osprey.mcp_server.control_system.tools.control_target import control_target

    roster = json.loads(await get_tool_fn(control_target)())

    assert roster["summary"]["target"] in (None, login_start.NO_TARGET_WORD)


async def test_a_render_without_the_key_over_a_record_on_no_target_names_no_target(monkeypatch):
    """The record says the login is on none, so the summary does too, as every call refuses."""
    import copy

    from osprey.mcp_server.control_system.server_context import get_server_context
    from osprey.mcp_server.control_system.tools.control_target import control_target

    keyless = copy.deepcopy(CONFIG)
    del keyless["control_system"]["target_switch"]
    context = get_server_context()
    monkeypatch.setattr(context.config, "raw", keyless)
    assert login_start.login_targets(context.config.raw) is None
    assert control_context.read_record().target is None

    roster = json.loads(await get_tool_fn(control_target)())

    assert roster["summary"]["target"] is None
    assert roster["summary"]["no_control_target"]["reason"] == NO_TARGET
    assert "no control target" in roster["description"]


# -- scripts, sessions and the actions a client composes ---------------------------


def test_a_script_s_read_is_refused():
    import osprey.runtime as runtime

    with pytest.raises(runtime.NoControlTargetError):
        runtime.read_channel("SR:DCCT")


async def test_a_session_opened_now_serves_nothing(monkeypatch):
    from osprey.runtime import session
    from osprey_connectors import posture_store

    # A session process runs bound to its login's record directory, under a name.
    monkeypatch.setenv(
        posture_store.CONTROL_CONTEXT_DIR_ENV_VAR, str(control_context.record_path().parent)
    )
    monkeypatch.setenv("OSPREY_AUDIT_IDENTITY", acting_identity())

    opened = await session.ControlSession.open(surface="test")
    try:
        assert opened.binding.state == session.STATE_UNSERVABLE
        assert opened.connector is None
    finally:
        await opened.close()


def test_a_process_beside_the_sessions_names_no_target():
    from osprey.runtime import session

    assert session.served_target() is None


def test_an_action_composed_against_the_default_is_refused():
    from osprey.runtime import session

    judgement = session.judge_action("live@0", confirmed=True)

    assert judgement.target is None
    assert judgement.refusal is not None
    assert judgement.refusal.outcome == session.OUTCOME_REFUSED
    assert "no control target" in judgement.refusal.message


def test_the_executor_declines_the_run():
    from osprey.mcp_server.python_executor import executor

    with pytest.raises(executor._SwitchInProgress) as caught:
        executor._apply_target_stamp({})

    assert caught.value.failure_kind == executor.FAILURE_KIND_NO_CONTROL_TARGET


def test_the_executor_admits_no_readwrite_run():
    """Refused as the login having no target, not as a target named 'None'."""
    from osprey.mcp_server.python_executor.tools import _execution_gates as gates

    assert gates._launch_target(CONFIG["control_system"]) is None
    with assert_raises_error(error_type=NO_TARGET) as caught:
        gates.enforce_posture_clamp("readwrite", tool="execute")

    assert caught["envelope"]["details"]["targets"] == ["va"]


def test_the_kernel_names_the_refusal_without_the_re_run_hint():
    from osprey import jupyter_kernel
    from osprey.runtime import NoControlTargetError

    refusal = NoControlTargetError("This login has no control target.")

    assert jupyter_kernel._hint_for(refusal) is None
    codes = dict(jupyter_kernel._refusal_codes())
    assert codes[NoControlTargetError] == NO_TARGET


# -- baseline-pinned holders -------------------------------------------------------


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
async def test_phoebus_shows_no_target_s_screens(module, tool, kwargs):
    import importlib

    found = getattr(importlib.import_module(f"osprey.mcp_server.phoebus.tools.{module}"), tool)

    with assert_raises_error(error_type=NO_TARGET):
        await get_tool_fn(found)(**kwargs)


@pytest.mark.parametrize("handed", [False, True], ids=["section-only", "with-project-config"])
async def test_the_health_run_reads_no_channel_and_no_archive(handed):
    from osprey.health.runtime import HealthRuntime
    from osprey.runtime import NoControlTargetError

    config = CONFIG if handed else None
    async with HealthRuntime(CONFIG["control_system"], config=config) as health:
        with pytest.raises(NoControlTargetError):
            await health.get_connector()
        with pytest.raises(NoControlTargetError):
            await health.get_archiver(CONFIG["archiver"])


def test_the_optimizer_is_refused():
    from osprey.mcp_server.optimizer import server_context as optimizer

    with assert_raises_error(error_type=NO_TARGET):
        optimizer.control_target()


@pytest.mark.parametrize("lane", [None, "bluesky"])
def test_a_plan_lane_is_refused(lane):
    from osprey.mcp_server.bluesky.server_context import BridgeContext

    with assert_raises_error(error_type=NO_TARGET):
        BridgeContext().addressed_lane(lane)


# -- the channel directory, CANOPY and application backends ------------------------


async def test_the_channel_directory_answers_its_no_source_form(project):
    from osprey.services.channel_directory.service import NO_TARGET_REASON, DirectoryService

    directory = DirectoryService(CONFIG, project_dir=project)
    try:
        assert await directory.target() == login_start.NO_TARGET_WORD
        assert await directory.backend("alarm_state") == (None, None, NO_TARGET_REASON)
        connector, _source, reason = await directory.archive()
        assert connector is None and reason is not None
        assert await directory.snapshot() is None
    finally:
        await directory.aclose()


def test_the_viewer_is_offered_no_value_sets_and_no_plan_queue():
    from osprey.interfaces.web_terminal.routes import proxy

    assert proxy._viewer_host_routes() == {}


def test_an_application_backend_answers_for_no_target(control_context_root, monkeypatch):
    """A shared backend holds the deployment config, not the login's render: the record decides."""
    from osprey.apps.sdk._target import owner_target
    from osprey_connectors.posture_store import (
        CONTROL_CONTEXT_TREE_ENV_VAR,
        CONTROL_TREE_MARKER_NAME,
        STATE_DIR_NAME,
    )

    tree = control_context_root / STATE_DIR_NAME
    (tree / CONTROL_TREE_MARKER_NAME).write_text("", encoding="utf-8")
    monkeypatch.setenv(CONTROL_CONTEXT_TREE_ENV_VAR, str(tree))
    section = {
        key: value for key, value in CONFIG["control_system"].items() if key != "target_switch"
    }

    assert owner_target(section, acting_identity()) is None


# -- the switch -----------------------------------------------------------------------


async def test_a_target_off_the_list_is_not_already_there_when_the_record_sits_on_it():
    """A record left on the default (written before the list) does not make it the login's."""
    from osprey.mcp_server.control_system.tools.control_target import control_target_set

    control_context.write_record(control_context.ControlContext(target="live", generation=3))
    control_context.invalidate_cache()

    with assert_raises_error() as caught:
        await get_tool_fn(control_target_set)(target="live")

    assert caught["envelope"]["details"]["reason"] == login_start.REASON_NOT_LOGIN_TARGET
    assert control_context.read_record().generation == 3
