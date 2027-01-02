"""Tests for the bluesky MCP server context and HTTP boundary.

Covers: BridgeContext env resolution, config.yml fallback, singleton
init/reset, and the ``_http_get_json``/``_http_post_json`` unreachable-bridge
error envelope (patched ``httpx``, no network).
"""

from unittest.mock import patch

import httpx
import pytest
import yaml
from fastmcp.exceptions import ToolError

from osprey.mcp_server.bluesky.server_context import (
    _TIMEOUT,
    BridgeContext,
    _http_get_json,
    _http_post_json,
    get_server_context,
    initialize_server_context,
    reset_server_context,
)
from osprey.port_layout import default_port
from osprey.utils.direct_httpx import DirectClient


def _write_config(tmp_path, config_dict):
    """Write a config.yml to tmp_path and return the path."""
    config_file = tmp_path / "config.yml"
    config_file.write_text(yaml.dump(config_dict))
    return config_file


# ---------------------------------------------------------------------------
# Env resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("attr", "env", "env_val", "cfg_val", "expected"),
    [
        pytest.param(
            "bridge_url",
            "BLUESKY_BRIDGE_URL",
            "http://127.0.0.1:8123/",
            "http://10.0.0.5:9000",
            "http://127.0.0.1:8123",
            id="bridge_url",
        ),
        pytest.param(
            "launch_token",
            "BLUESKY_LAUNCH_TOKEN",
            "env-token",
            "config-token",
            "env-token",
            id="launch_token",
        ),
    ],
)
def test_env_wins_over_config(tmp_path, monkeypatch, attr, env, env_val, cfg_val, expected):
    """The BLUESKY_* env var wins outright over config.yml."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {attr: cfg_val}})
    monkeypatch.setenv(env, env_val)

    context = BridgeContext()
    context.initialize()

    assert getattr(context, attr) == expected


def test_env_absent_no_config_uses_defaults(tmp_path, monkeypatch):
    """With no env vars and no config.yml, sane fail-closed defaults apply."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BLUESKY_BRIDGE_URL", raising=False)
    monkeypatch.delenv("BLUESKY_LAUNCH_TOKEN", raising=False)
    monkeypatch.delenv("OSPREY_CONFIG", raising=False)

    context = BridgeContext()
    context.initialize()

    assert context.bridge_url == f"http://127.0.0.1:{default_port('bluesky')}"
    assert context.launch_token is None


# ---------------------------------------------------------------------------
# Config fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("attr", "env", "cfg_val", "expected"),
    [
        pytest.param(
            "bridge_url",
            "BLUESKY_BRIDGE_URL",
            "http://192.168.1.10:8600/",
            "http://192.168.1.10:8600",
            id="bridge_url",
        ),
        pytest.param(
            "launch_token", "BLUESKY_LAUNCH_TOKEN", "dev-token", "dev-token", id="launch_token"
        ),
    ],
)
def test_config_fallback(tmp_path, monkeypatch, attr, env, cfg_val, expected):
    """bluesky.<attr> in config.yml is used when the env var is unset."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(env, raising=False)
    _write_config(tmp_path, {"bluesky": {attr: cfg_val}})

    context = BridgeContext()
    context.initialize()

    assert getattr(context, attr) == expected


# ---------------------------------------------------------------------------
# Singleton init/reset
# ---------------------------------------------------------------------------


def test_initialize_idempotent(tmp_path, monkeypatch):
    """Calling initialize() multiple times is a no-op after the first."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})

    context = BridgeContext()
    context.initialize()
    context.initialize()  # second call should be a no-op

    assert context.bridge_url == "http://127.0.0.1:8600"


def test_singleton_access(tmp_path, monkeypatch):
    """get_server_context() returns the same instance after initialize."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})

    initialize_server_context()
    ctx1 = get_server_context()
    ctx2 = get_server_context()

    assert ctx1 is ctx2

    reset_server_context()


def test_get_before_initialize_raises():
    """get_server_context() raises before initialize_server_context()."""
    reset_server_context()
    with pytest.raises(RuntimeError, match="not initialized"):
        get_server_context()


def test_reset_clears_singleton(tmp_path, monkeypatch):
    """reset_server_context() clears the singleton so get raises again."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})

    initialize_server_context()
    reset_server_context()

    with pytest.raises(RuntimeError, match="not initialized"):
        get_server_context()


# ---------------------------------------------------------------------------
# HTTP boundary — unreachable bridge
# ---------------------------------------------------------------------------


def test_http_get_json_unreachable_raises_error_envelope(tmp_path, monkeypatch):
    """_http_get_json raises a bluesky_bridge_unreachable ToolError on connection failure."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})
    initialize_server_context()

    with patch.object(
        DirectClient, "request", side_effect=httpx.ConnectError("connection refused")
    ):
        with pytest.raises(ToolError) as exc_info:
            _http_get_json("/runs")

    assert "bluesky_bridge_unreachable" in str(exc_info.value)

    reset_server_context()


def test_http_post_json_unreachable_raises_error_envelope(tmp_path, monkeypatch):
    """_http_post_json raises a bluesky_bridge_unreachable ToolError on connection failure."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})
    initialize_server_context()

    with patch.object(
        DirectClient, "request", side_effect=httpx.ConnectError("connection refused")
    ):
        with pytest.raises(ToolError) as exc_info:
            _http_post_json("/runs/abc/launch", {}, headers={"X-Launch-Token": "t"})

    assert "bluesky_bridge_unreachable" in str(exc_info.value)

    reset_server_context()


def test_http_post_json_uses_the_shared_timeout_by_default(tmp_path, monkeypatch):
    """The shared 15s is what every single-call bridge route gets.

    Negative control for the per-call override below: without this, a test that
    only asserts the override could pass even if the override had leaked into
    ``_TIMEOUT`` and slowed every tool's failure on a dead bridge to minutes.
    """
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})
    initialize_server_context()

    response = httpx.Response(200, json={}, request=httpx.Request("POST", "http://x"))
    with patch.object(DirectClient, "request", return_value=response) as post:
        _http_post_json("/queue/start", {})

    assert post.call_args.kwargs["timeout"] == _TIMEOUT

    reset_server_context()


def test_http_post_json_accepts_a_per_call_timeout_override(tmp_path, monkeypatch):
    """A route whose server-side work composes many manager calls needs longer
    than the shared default, and must be able to say so per request rather than
    by raising the default for everyone. ``stop_run``'s abort is that route."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})
    initialize_server_context()

    response = httpx.Response(200, json={}, request=httpx.Request("POST", "http://x"))
    with patch.object(DirectClient, "request", return_value=response) as post:
        _http_post_json("/queue/abort", {}, timeout=120.0)

    assert post.call_args.kwargs["timeout"] == 120.0

    reset_server_context()


def test_http_get_json_success_returns_status_and_body(tmp_path, monkeypatch):
    """_http_get_json returns (status_code, parsed_json) on a normal response."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, {"bluesky": {"bridge_url": "http://127.0.0.1:8600"}})
    initialize_server_context()

    fake_response = httpx.Response(200, json={"runs": []}, request=httpx.Request("GET", "http://x"))
    with patch.object(DirectClient, "request", return_value=fake_response):
        status, body = _http_get_json("/runs")

    assert status == 200
    assert body == {"runs": []}

    reset_server_context()
