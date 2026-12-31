"""Tests for the shared ``CLAUDE_CODE_*`` env-strip helper.

Verifies that both the operator (SDK) path and the interactive PTY path strip
Claude Code internal session variables while preserving the telemetry switches
(every ``CLAUDE_CODE_*`` member of ``TELEMETRY_ENV_VARS``) and unrelated
variables (including ``OTEL_*``, which does not carry the stripped prefix).

Also verifies the second deny step in the same shared helper: the sensitive
credential names owned by ``osprey.utils.sensitive_env`` are removed by
``build_base_child_env``, while operational keys (``PATH``, ``OSPREY_WEB_PORT``)
survive. That every child path inherits the deny step is proved in
``tests/mcp_server/test_d2_web_secret_scrub.py``, over the whole canonical list.

The last section verifies the deliberate exception to that deny step: the
**panel token** is put back on both web-terminal child paths, because the
agent's MCP panel tools and its hooks are answered 401 without it. Those tests
drive the real seams — a real ``create_app`` for the credentials, the real
``_build_extra_env``/``build_pty_env`` pair for the PTY child, the real
``build_operator_child_env`` for the SDK child — rather than asserting against a
synthesised dict, because the defect they pin was that nothing connected the
seams, not that any one of them was wrong.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from osprey.agent_runner.clean_env import (
    SHELL_ENV_FILE,
    SHELL_ENV_FILE_VAR,
    build_base_child_env,
    build_clean_env,
    strip_claude_code_env,
)
from osprey.build.claude_code_telemetry import TELEMETRY_ENV_VARS
from osprey.interfaces.web_terminal.pty_manager import build_pty_env
from osprey.port_layout import default_port


def test_strips_internal_session_markers():
    """Keys with the CLAUDECODE / CLAUDE_CODE_ prefixes are removed."""
    result = strip_claude_code_env(
        {
            "CLAUDE_CODE_FOO": "1",
            "CLAUDE_CODE_ENTRYPOINT": "cli",
            "CLAUDECODE": "1",
            "PATH": "/usr/bin",
        }
    )
    assert "CLAUDE_CODE_FOO" not in result
    assert "CLAUDE_CODE_ENTRYPOINT" not in result
    assert "CLAUDECODE" not in result
    assert result["PATH"] == "/usr/bin"


def test_preserves_the_nonessential_traffic_switch():
    """The images set ``CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`` so a site
    without internet access sees no outbound calls beyond the model API. It is
    configuration, not a session marker, so it survives the strip on every
    launch path; dropped here, the PTY child would dial out again."""
    result = strip_claude_code_env({"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"})
    assert result == {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


def test_preserves_the_claude_login_token():
    """``CLAUDE_CODE_OAUTH_TOKEN`` is how a host without a browser signs in to a
    Claude subscription. It is the operator's credential, as a provider key is,
    and not a session marker: dropped here, the chat and the terminal of a
    provider that launches on a login would start signed out."""
    result = strip_claude_code_env(
        {"CLAUDE_CODE_OAUTH_TOKEN": "token", "CLAUDE_CODE_SESSION_ID": "abc"}
    )
    assert result == {"CLAUDE_CODE_OAUTH_TOKEN": "token"}


def test_preserves_every_telemetry_switch():
    """Every prefixed telemetry switch survives; session markers do not."""
    switches = {
        "CLAUDE_CODE_ENABLE_TELEMETRY",
        "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA",
    }
    result = strip_claude_code_env(
        {**dict.fromkeys(switches, "1"), "CLAUDE_CODE_ENTRYPOINT": "cli"}
    )
    assert switches <= set(result)
    assert "CLAUDE_CODE_ENTRYPOINT" not in result
    assert {k for k in TELEMETRY_ENV_VARS if k.startswith("CLAUDE_CODE_")} == switches


def test_preserves_otel_and_unrelated_keys():
    """OTEL_* keys (no stripped prefix) and unrelated vars pass through."""
    result = strip_claude_code_env(
        {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4317",
            "OTEL_METRIC_EXPORT_INTERVAL": "5000",
            "HOME": "/home/op",
            "CLAUDE_CODE_FOO": "1",
        }
    )
    assert result["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector:4317"
    assert result["OTEL_METRIC_EXPORT_INTERVAL"] == "5000"
    assert result["HOME"] == "/home/op"
    assert "CLAUDE_CODE_FOO" not in result


def test_returns_a_copy():
    """The helper does not mutate its input mapping."""
    source = {"CLAUDE_CODE_FOO": "1", "PATH": "/usr/bin"}
    result = strip_claude_code_env(source)
    assert result is not source
    assert "CLAUDE_CODE_FOO" in source  # original untouched


def test_build_clean_env_retains_telemetry_switch(monkeypatch):
    """The operator (SDK) path retains the telemetry master switch."""
    monkeypatch.setenv("CLAUDE_CODE_ENABLE_TELEMETRY", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4317")

    env = build_clean_env()

    assert env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert "CLAUDE_CODE_ENTRYPOINT" not in env
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector:4317"


def test_build_pty_env_retains_telemetry_switch(monkeypatch):
    """The interactive PTY path retains the telemetry master switch."""
    monkeypatch.setenv("CLAUDE_CODE_ENABLE_TELEMETRY", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4317")

    env = build_pty_env()

    assert env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert "CLAUDE_CODE_ENTRYPOINT" not in env
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector:4317"
    # Behavior preserved: terminal type vars still set.
    assert env["TERM"] == "xterm-256color"
    assert env["COLORTERM"] == "truecolor"


def test_build_pty_env_retains_the_tracing_switches(monkeypatch):
    """The interactive PTY path keeps the switches that turn tracing on."""
    monkeypatch.setenv("CLAUDE_CODE_ENABLE_TELEMETRY", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENHANCED_TELEMETRY_BETA", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")

    env = build_pty_env()

    assert env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert env["CLAUDE_CODE_ENHANCED_TELEMETRY_BETA"] == "1"
    assert "CLAUDE_CODE_ENTRYPOINT" not in env


def test_build_pty_env_applies_extra_env_last(monkeypatch):
    """Caller-supplied extra_env overlays the resolved environment."""
    monkeypatch.setenv("CLAUDE_CODE_FOO", "1")
    env = build_pty_env({"MY_VAR": "hello", "TERM": "dumb"})
    assert env["MY_VAR"] == "hello"
    assert env["TERM"] == "dumb"  # extra_env wins over the default
    assert "CLAUDE_CODE_FOO" not in env


def test_build_base_child_env_drops_sensitive_credentials(monkeypatch):
    """Subprocess children never inherit the shared sensitive-credential set."""
    monkeypatch.setenv("OSPREY_TERMINAL_SECRET", "operator-secret")
    monkeypatch.setenv("OSPREY_PANEL_TOKEN", "panel-token")
    monkeypatch.setenv("EVENT_DISPATCHER_TOKEN", "dispatcher-token")
    monkeypatch.setenv("BLUESKY_LAUNCH_TOKEN", "launch-token")

    env = build_base_child_env()

    assert "OSPREY_TERMINAL_SECRET" not in env
    assert "OSPREY_PANEL_TOKEN" not in env
    assert "EVENT_DISPATCHER_TOKEN" not in env
    assert "BLUESKY_LAUNCH_TOKEN" not in env


def test_build_base_child_env_matches_launch_token_suffix(monkeypatch):
    """A future bridge following the ``*_LAUNCH_TOKEN`` convention is covered."""
    monkeypatch.setenv("SOME_FUTURE_BRIDGE_LAUNCH_TOKEN", "t")

    assert "SOME_FUTURE_BRIDGE_LAUNCH_TOKEN" not in build_base_child_env()


def test_sensitive_strip_preserves_operational_keys(monkeypatch):
    """PATH and OSPREY_WEB_PORT survive the sensitive strip."""
    monkeypatch.setenv("OSPREY_WEB_PORT", "8080")
    monkeypatch.setenv("OSPREY_TERMINAL_SECRET", "operator-secret")

    env = build_base_child_env()

    assert env["OSPREY_WEB_PORT"] == "8080"
    assert env.get("PATH"), "PATH must survive the strip"
    assert "OSPREY_TERMINAL_SECRET" not in env


def test_sensitive_strip_does_not_mutate_process_environment(monkeypatch):
    """Building a child env leaves this process's own environment intact."""
    monkeypatch.setenv("EVENT_DISPATCHER_TOKEN", "dispatcher-token")

    build_base_child_env()

    assert os.environ["EVENT_DISPATCHER_TOKEN"] == "dispatcher-token"


# -- the panel token: the one credential deliberately put back --------------


@pytest.fixture
def single_user_launch(monkeypatch):
    """A clean single-user launch: no carriers set, no credentials settled yet.

    ``setenv`` then ``delenv`` rather than a bare ``delenv``: monkeypatch only
    records an undo entry for a name it actually removed, so a key the code
    under test writes itself (``mint_and_announce`` publishes the operator
    secret) would otherwise survive into the next test.
    """
    from osprey.interfaces.web_auth import (
        BIND_HOST_ENV,
        OPERATOR_SECRET_ENV,
        PANEL_TOKEN_ENV,
        reset_web_credentials,
    )

    for name in (OPERATOR_SECRET_ENV, PANEL_TOKEN_ENV, BIND_HOST_ENV):
        monkeypatch.setenv(name, "__unset_by_test__")
        monkeypatch.delenv(name)
    reset_web_credentials()
    yield
    reset_web_credentials()


#: Whether a launcher published the carrier before the app was built. With it,
#: the app closes the carrier it read; without it, the app mints its own holder.
#: Both web-terminal child paths must hand the child the holder's token either way.
_CARRIER = pytest.mark.parametrize(
    "announced", [True, False], ids=["launcher-carrier", "no-carrier"]
)


@_CARRIER
@pytest.mark.usefixtures("single_user_launch")
def test_pty_child_gets_the_panel_token_and_never_the_operator_secret(announced):
    """The interactive terminal's child holds the weak credential, not the strong one.

    ``build_pty_env`` hands its result to ``Popen(env=...)`` as the child's
    complete environment, so whatever is missing here is missing from the agent
    session and from every MCP server it starts. Before the panel token was
    overlaid, that meant every panel-tier call the agent made — the panel tools,
    the SessionStart context hook, the workspace-delta hook, the approval hook's
    focus POST — went out with no bearer and was answered 401 in silence.
    """
    from osprey.interfaces.web_auth import (
        OPERATOR_SECRET_ENV,
        PANEL_TOKEN_ENV,
        get_web_credentials,
        mint_and_announce,
    )
    from osprey.interfaces.web_terminal.app import create_app
    from osprey.interfaces.web_terminal.routes.websocket import _build_extra_env

    if announced:
        mint_and_announce("127.0.0.1", default_port("web"))  # the launcher publishes the carrier
    app = create_app()  # ... which becomes the server, closing it again
    credentials = get_web_credentials(app)

    extra_env = _build_extra_env(
        SimpleNamespace(app=app, headers={}), claude_session_id=None, telemetry_session_id=None
    )
    env = build_pty_env(extra_env)

    assert env[PANEL_TOKEN_ENV] == credentials.panel_token
    assert env[SHELL_ENV_FILE_VAR] == str(SHELL_ENV_FILE)  # its shell commands start without it
    assert OPERATOR_SECRET_ENV not in env
    assert credentials.operator_secret not in env.values()
    # Negative control: a gutted env would satisfy every absence above.
    assert env["TERM"] == "xterm-256color"


@_CARRIER
@pytest.mark.usefixtures("single_user_launch")
def test_sdk_operator_child_gets_the_panel_token_and_never_the_operator_secret(tmp_path, announced):
    """The chat/operator SDK session's env carries the same weak credential.

    The SDK overlays this dict onto ``os.environ`` rather than replacing it, so
    the assertion about the operator secret is made against that merge — the
    absence of a key from the overlay would prove nothing on its own.
    """
    from osprey.interfaces.web_auth import (
        OPERATOR_SECRET_ENV,
        PANEL_TOKEN_ENV,
        get_web_credentials,
        mint_and_announce,
    )
    from osprey.interfaces.web_terminal.app import create_app
    from osprey.interfaces.web_terminal.operator_session import build_operator_child_env

    if announced:
        mint_and_announce("127.0.0.1", default_port("web"))
    app = create_app()
    credentials = get_web_credentials(app)

    overlay = build_operator_child_env(str(tmp_path))
    sdk_child_env = {**os.environ, **overlay}

    assert overlay[PANEL_TOKEN_ENV] == credentials.panel_token
    assert overlay[SHELL_ENV_FILE_VAR] == str(SHELL_ENV_FILE)
    assert OPERATOR_SECRET_ENV not in sdk_child_env
    assert credentials.operator_secret not in sdk_child_env.values()
    assert "PATH" in sdk_child_env
