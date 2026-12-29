"""A login's own targets on a real child pair: the record ahead of the serving child.

When a start or a switch is applied, the record's owner moves the record first;
each controls server brings its connector-host child to the new target on its
next reconcile. Between the two the record names a target the login may be on
while the child that would answer is still on the old one. For a login whose
file leaves that old target out, a call in that window must be refused, not
answered by the child: the old target is the one the login may not read.

Driven on the same pair of mock connectors as
``test_target_switch_mock_pair.py`` (``live`` answers 101.0, ``va`` 202.0), so
which machine answered is proven by value.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.mcp_server.control_system import login_start, server_context
from osprey.mcp_server.control_system.connector_host_manager import ConnectorHostManager
from osprey.mcp_server.control_system.server_context import MCPServerConfig
from osprey.mcp_server.control_system.tools.channel_read import channel_read
from osprey_connectors import control_context
from tests.fixtures.control_context import context_for
from tests.integration._mock_pair_connectors import (
    LIVE_PROBE,
    LIVE_TYPE,
    SHARED_CHANNEL,
    VA_PROBE,
    VA_SEED,
)
from tests.integration.test_target_switch_mock_pair import (  # noqa: F401 - fixtures, used by name
    CALL_TIMEOUT_S,
    SPAWN_TIMEOUT_S,
    child_environment,
    fixture_dir,
    state_root,
)
from tests.mcp_server.conftest import assert_raises_error, get_tool_fn


def raw_config() -> dict[str, Any]:
    """The pair's deployment, defaulting to ``live``, for a login that may be on ``va`` only."""
    return {
        "control_system": {
            "type": LIVE_TYPE,
            "target_switch": {"targets": ["va"]},
            "connector": {
                LIVE_TYPE: {"probe_channel": LIVE_PROBE},
                "virtual_accelerator": {"probe_channel": VA_PROBE},
            },
        },
        "archiver": {"type": "mongodb_archiver"},
    }


@pytest.fixture
def config_file(tmp_path) -> Path:
    path = tmp_path / "config.yml"
    path.write_text(yaml.dump(raw_config()), encoding="utf-8")
    return path


@pytest.fixture
async def pair(config_file, monkeypatch):
    """A switch-capable server context on a real supervisor, its child on ``live``."""
    manager = ConnectorHostManager(
        MCPServerConfig(raw=raw_config(), config_path=config_file),
        drain_timeout_s=1.0,
        probe_timeout_s=CALL_TIMEOUT_S,
        spawn_timeout_s=SPAWN_TIMEOUT_S,
        terminate_grace_s=2.0,
    )
    manager.reset_state()
    context = context_for(manager)
    monkeypatch.setattr(server_context, "_registry", context)
    yield manager, context
    with contextlib.suppress(Exception):
        await manager.shutdown()


async def _read(channel: str) -> Any:
    payload = json.loads(
        await get_tool_fn(channel_read)(channels=[channel], include_metadata=False)
    )
    return payload["summary"]["readings"][channel]["value"]


async def test_a_read_while_the_child_is_still_on_an_unlisted_target_is_refused(pair):
    manager, context = pair
    # The child comes up on the deployment's default, which this login may not be on.
    await manager.ensure_started()
    assert context.switch_capable is True
    assert manager.active_target() == "live"

    # The start is applied: the owner has moved the record, the child has not followed yet.
    control_context.write_record(control_context.ControlContext(target="va", generation=1))
    control_context.invalidate_cache()

    with assert_raises_error(error_type=login_start.REASON_NO_CONTROL_TARGET):
        await get_tool_fn(channel_read)(channels=[SHARED_CHANNEL], include_metadata=False)
    with assert_raises_error(error_type=login_start.REASON_NO_CONTROL_TARGET):
        await context.control_system()

    # Once the child is on the login's own target, the same read is answered from it.
    await manager.reconcile("va", 1)
    assert await _read(SHARED_CHANNEL) == VA_SEED


async def test_a_handle_taken_on_a_listed_target_is_refused_once_the_record_leaves_it(pair):
    """The check is made at every call, not only when the handle was handed out."""
    manager, context = pair
    control_context.write_record(control_context.ControlContext(target="va", generation=1))
    control_context.invalidate_cache()
    await manager.reconcile("va", 1)
    handle = await context.control_system()
    assert (await handle.read_channel(SHARED_CHANNEL, timeout=CALL_TIMEOUT_S)).value == VA_SEED

    # A deployment rebuilt without the target moves the record to its default.
    control_context.write_record(control_context.ControlContext(target="live", generation=2))
    control_context.invalidate_cache()

    with assert_raises_error(error_type=login_start.REASON_NO_CONTROL_TARGET):
        await handle.read_channel(SHARED_CHANNEL, timeout=CALL_TIMEOUT_S)
