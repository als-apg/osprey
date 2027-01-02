"""Tests for osprey.agent_runner.primitives provider-env resolution.

Focus: the auth-var propagation contract that the in-context channel-finder
benchmark depends on. The in_context backend spawns an MCP stdio subprocess
that inherits only a tiny safe-list and then expands config.yml's
``api_key: ${SECRET}`` against its own env — so ``provider_env_for_project``
MUST carry the *raw* secret var (e.g. ``CBORG_API_KEY``), not just the
auth-token var (``ANTHROPIC_AUTH_TOKEN``).

Regression guard for the single-source refactor: the deleted benchmark
``sdk_env`` propagated the raw secret; the unified one initially did not, which
silently broke proxy-provider auth for the in_context backend.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

from osprey.agent_runner import primitives, sdk_env
from osprey.agent_runner.primitives import provider_env_for_project
from tests._agent_cli import STUB_AGENT_CLI
from tests._scoped_stdlib import scoped


def _write_config(project_dir: Path, provider: str) -> None:
    """Write a minimal config.yml selecting *provider* for the claude_code path."""
    (project_dir / "config.yml").write_text(
        f"claude_code:\n  provider: {provider}\n  model: claude-haiku-4-5\n"
    )


# ---------------------------------------------------------------------------
# Raw-secret propagation (proxy providers: auth_env_var != auth_secret_env)
# ---------------------------------------------------------------------------


def test_the_sdk_message_ceiling_holds_every_picture_an_osprey_tool_returns() -> None:
    """A picture a tool returns inline never ends the run that asked for it.

    The CLI hands the SDK each message as one stream line, and a main-session
    tool result carries its content twice: in the message and in the
    ``tool_use_result`` echo beside it. Each picture cap, base64-encoded and
    doubled, with the text beside it, fits under the ceiling every run is
    given. The SDK's own default (1 MiB) does not hold a 512 KiB picture so
    doubled.
    """
    import math

    from osprey.imaging.formats import RENDITION_MAX_BYTES
    from osprey.mcp_server.facility_knowledge.server import MAX_IMAGE_BLOCK_BYTES
    from osprey.mcp_server.workspace.tools.artifact_query import _MAX_IMAGE_SIZE

    text_beside = 64 * 1024
    for cap in (_MAX_IMAGE_SIZE, MAX_IMAGE_BLOCK_BYTES, RENDITION_MAX_BYTES):
        line = 2 * (4 * math.ceil(cap / 3)) + text_beside
        assert line <= primitives.SDK_MESSAGE_MAX_BYTES, cap


def test_proxy_provider_propagates_both_auth_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cborg: both ANTHROPIC_AUTH_TOKEN (CLI auth) and the raw CBORG_API_KEY
    (MCP-subprocess ${SECRET} expansion) must carry the secret."""
    _write_config(tmp_path, "cborg")
    monkeypatch.setenv("CBORG_API_KEY", "sk-cborg-secret")

    env = provider_env_for_project(tmp_path)

    assert env["ANTHROPIC_AUTH_TOKEN"] == "sk-cborg-secret"
    assert env["CBORG_API_KEY"] == "sk-cborg-secret", (
        "raw secret var must be propagated so config.yml ${CBORG_API_KEY} "
        "expands inside the MCP stdio subprocess"
    )


def test_the_login_token_is_blanked_for_a_launch_that_must_not_carry_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK lays this env over ``os.environ``, so a gateway launch names the
    token and empties it; a keyless launch on a login leaves it to be inherited."""
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login")
    monkeypatch.setenv("CBORG_API_KEY", "sk-cborg-secret")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    _write_config(tmp_path, "cborg")
    assert provider_env_for_project(tmp_path)["CLAUDE_CODE_OAUTH_TOKEN"] == ""

    _write_config(tmp_path, "anthropic")
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in provider_env_for_project(tmp_path)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-key")
    assert provider_env_for_project(tmp_path)["CLAUDE_CODE_OAUTH_TOKEN"] == ""

    # A base URL left in the shell is the one the SDK child inherits.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example.org")
    assert provider_env_for_project(tmp_path)["CLAUDE_CODE_OAUTH_TOKEN"] == ""


def test_provider_override_propagates_raw_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provider= override (used by the benchmark sweep) also propagates the
    raw secret for the overridden provider, not the config's."""
    _write_config(tmp_path, "anthropic")
    monkeypatch.setenv("ALS_APG_API_KEY", "sk-als-secret")
    # als-apg ships no endpoint of its own, so a deployment names one; here the
    # break-glass variable stands in for the deployment's providers.yml entry.
    monkeypatch.setenv("ALS_APG_BASE_URL", "https://gw.test/v1")

    env = provider_env_for_project(tmp_path, provider="als-apg")

    assert env["ANTHROPIC_AUTH_TOKEN"] == "sk-als-secret"
    assert env["ALS_APG_API_KEY"] == "sk-als-secret"


# ---------------------------------------------------------------------------
# Raw-endpoint propagation (gateway providers that ship no default base_url)
# ---------------------------------------------------------------------------


def test_gateway_provider_propagates_raw_base_url_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The raw endpoint var travels beside the raw secret.

    ``ANTHROPIC_BASE_URL`` is the CLI's variable and carries the endpoint with
    its ``/v1`` stripped, so it cannot stand in for the gateway's own. The MCP
    subprocess expands ``base_url: ${ALS_APG_BASE_URL}`` from config.yml against
    its own environment; without the variable the provider refuses the call for
    a missing endpoint.
    """
    _write_config(tmp_path, "als-apg")
    monkeypatch.setenv("ALS_APG_API_KEY", "sk-als-secret")
    monkeypatch.setenv("ALS_APG_BASE_URL", "https://gw.test/v1")

    env = provider_env_for_project(tmp_path)

    assert env["ALS_APG_BASE_URL"] == "https://gw.test/v1"


def test_in_context_backend_env_carries_the_gateway_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The benchmark's direct backend hands that variable to the subprocess.

    ``mcp.client.stdio`` replaces the parent environment with
    ``{**get_default_environment(), **env}`` — a six-name safe-list plus what
    the caller passes — so a variable absent from this dict is absent from the
    server, whatever the shell exported.
    """
    from osprey.services.channel_finder.benchmarks.backends.in_context_backend import (
        InContextBackend,
    )

    _write_config(tmp_path, "als-apg")
    monkeypatch.setenv("ALS_APG_API_KEY", "sk-als-secret")
    monkeypatch.setenv("ALS_APG_BASE_URL", "https://gw.test/v1")

    backend = InContextBackend(tmp_path, "als-apg/claude-haiku-4-5-20251001")

    assert backend._env["ALS_APG_BASE_URL"] == "https://gw.test/v1"
    assert backend._env["ALS_APG_API_KEY"] == "sk-als-secret"


# ---------------------------------------------------------------------------
# Custom request headers
# ---------------------------------------------------------------------------


def test_litellm_gateway_merges_attribution_into_the_operators_custom_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A LiteLLM gateway adds its attribution beside the operator's own headers."""
    _write_config(tmp_path, "cborg")
    monkeypatch.setenv("CBORG_API_KEY", "sk-cborg-secret")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Corp-Trace: abc123")

    env = provider_env_for_project(tmp_path)

    lines = env["ANTHROPIC_CUSTOM_HEADERS"].splitlines()
    assert lines[0] == "X-Corp-Trace: abc123"
    assert any(line.startswith("x-litellm-end-user-id: ") for line in lines)
    assert any(line.startswith("x-litellm-tags: ") for line in lines)


def test_a_direct_provider_carries_the_operators_custom_headers_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A direct provider gets the operator's headers and no attribution."""
    _write_config(tmp_path, "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Corp-Trace: abc123")

    env = provider_env_for_project(tmp_path)

    assert env["ANTHROPIC_CUSTOM_HEADERS"] == "X-Corp-Trace: abc123"


def test_no_custom_headers_without_an_operator_value_or_a_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither an operator value nor a gateway means the variable is not set."""
    _write_config(tmp_path, "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)

    env = provider_env_for_project(tmp_path)

    assert "ANTHROPIC_CUSTOM_HEADERS" not in env


# ---------------------------------------------------------------------------
# Direct provider: auth_env_var == auth_secret_env (anthropic)
# ---------------------------------------------------------------------------


def test_direct_provider_sets_single_auth_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """anthropic: the two var names coincide (ANTHROPIC_API_KEY) — still set."""
    _write_config(tmp_path, "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")

    env = provider_env_for_project(tmp_path)

    assert env["ANTHROPIC_API_KEY"] == "sk-ant-secret"


# ---------------------------------------------------------------------------
# .env override: a project-level .env wins over a stale shell export
# ---------------------------------------------------------------------------


def test_project_dotenv_overrides_shell_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A freshly-configured key in the project .env overrides a stale shell
    export (mirrors inject_provider_env's dotenv precedence)."""
    pytest.importorskip("dotenv")
    _write_config(tmp_path, "cborg")
    monkeypatch.setenv("CBORG_API_KEY", "sk-stale-shell")
    (tmp_path / ".env").write_text("CBORG_API_KEY=sk-fresh-from-dotenv\n")

    env = provider_env_for_project(tmp_path)

    assert env["CBORG_API_KEY"] == "sk-fresh-from-dotenv"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "sk-fresh-from-dotenv"


# ---------------------------------------------------------------------------
# Failure mode: unresolvable provider raises (fail loud, not silent {})
# ---------------------------------------------------------------------------


def test_unresolvable_provider_raises(tmp_path: Path) -> None:
    """No claude_code block → no resolvable provider → RuntimeError, not {}."""
    (tmp_path / "config.yml").write_text("api:\n  providers: {}\n")

    with pytest.raises(RuntimeError, match="no resolvable provider"):
        provider_env_for_project(tmp_path)


def test_the_no_provider_error_names_the_key_the_operator_sets(tmp_path: Path) -> None:
    """The remedy has to be one an operator can carry out.

    This branch fires when the key is unset, so it names that key and the file
    it is set in — not a five-name provider list (an *unknown* name gets the
    registry-derived union elsewhere) and not a test-only helper.
    """
    (tmp_path / "config.yml").write_text("api:\n  providers: {}\n")

    with pytest.raises(RuntimeError) as excinfo:
        provider_env_for_project(tmp_path)

    message = str(excinfo.value)
    assert "claude_code.provider" in message
    assert "profile.yml" in message
    assert "osprey build" in message
    assert "init_project" not in message


# ---------------------------------------------------------------------------
# sdk_env composition
# ---------------------------------------------------------------------------


def test_sdk_env_bypasses_nested_guard_without_project() -> None:
    """sdk_env() with no project returns the CLAUDECODE bypass and the
    background-tasks disable flag (so subagent delegation runs synchronously
    and its results are drained in-turn rather than backgrounded)."""
    assert sdk_env() == {
        "CLAUDECODE": "",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
    }


def test_sdk_env_merges_provider_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """sdk_env(project) includes CLAUDECODE plus the resolved provider env,
    including the raw secret var."""
    _write_config(tmp_path, "cborg")
    monkeypatch.setenv("CBORG_API_KEY", "sk-cborg-secret")

    env = sdk_env(tmp_path)

    assert env["CLAUDECODE"] == ""
    assert env["CBORG_API_KEY"] == "sk-cborg-secret"
    assert env["ANTHROPIC_BASE_URL"]  # provider env block merged in


# ---------------------------------------------------------------------------
# ${VAR} expansion for custom / non-native providers (#307)
# ---------------------------------------------------------------------------

_ARGO_CONFIG = """\
api:
  providers:
    argo:
      base_url: ${ARGO_PROD_URL}
      default_model: claudesonnet45
      models: [claudehaiku45, claudesonnet45, claudeopus41]
claude_code:
  provider: argo
"""


def test_custom_provider_base_url_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom provider's ${VAR} base_url is expanded (not passed literally)."""
    monkeypatch.delenv("ARGO_PROD_URL", raising=False)
    (tmp_path / "config.yml").write_text(_ARGO_CONFIG)
    (tmp_path / ".env").write_text("ARGO_PROD_URL=https://argo.example/v1\nARGO_API_KEY=sk-argo\n")

    env = provider_env_for_project(tmp_path)

    # ${VAR} expanded, and /v1 stripped for the Claude-Code-facing var (issue #312).
    assert env["ANTHROPIC_BASE_URL"] == "https://argo.example"
    assert "${ARGO_PROD_URL}" not in env["ANTHROPIC_BASE_URL"]


def test_native_provider_env_block_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a literal-URL native config still resolves to the exact
    same env block as the raw resolver — locks the e2e no-op guarantee.

    The guarantee is about an UNFORCED run, so the e2e force variables are
    cleared first: a shell (or a CI workflow) that forces one model onto every
    e2e lane would otherwise rewrite the model vars and fail this on the
    environment rather than on the resolver.
    """
    from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

    monkeypatch.delenv("OSPREY_E2E_FORCE_MODEL", raising=False)
    monkeypatch.delenv("OSPREY_E2E_PROXY_BASE_URL", raising=False)
    _write_config(tmp_path, "cborg")
    monkeypatch.setenv("CBORG_API_KEY", "sk-cborg-secret")

    env = provider_env_for_project(tmp_path)
    direct = ClaudeCodeModelResolver.resolve({"provider": "cborg", "model": "claude-haiku-4-5"}, {})

    for key, value in direct.env_block.items():
        assert env[key] == value


# ---------------------------------------------------------------------------
# OSPREY_E2E_FORCE_MODEL — derived force-key set (#350 / #357)
# ---------------------------------------------------------------------------


def test_e2e_force_derives_forced_keys_from_single_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_apply_e2e_overrides`` forces ``{ANTHROPIC_MODEL} ∪
    TIER_MODEL_ENV_VARS.values()`` (derived, not a literal tuple) plus
    ``CLAUDE_CODE_SUBAGENT_MODEL``, and stays consistent with the resolved
    env_block.

    A model var present in env_block but absent from the force list would send
    the wrong model on background calls; an agent's frontmatter names its id
    directly, so the subagent var is what redirects it.
    """
    from osprey.agent_runner.primitives import _apply_e2e_overrides
    from osprey.agent_runner.provider_env import (
        TIER_MODEL_ENV_VARS,
        ClaudeCodeModelResolver,
    )

    monkeypatch.setenv("OSPREY_E2E_FORCE_MODEL", "forced-model-x")
    spec = ClaudeCodeModelResolver.resolve(
        {"provider": "cborg", "agent_models": {"channel-finder": "claude-sonnet-5"}}
    )

    forced = _apply_e2e_overrides(spec)

    derived = {"ANTHROPIC_MODEL"} | set(TIER_MODEL_ENV_VARS.values())
    # Every derived key present in env_block is rewritten to the forced model.
    for key in derived:
        if key in forced.env_block:
            assert forced.env_block[key] == "forced-model-x"
    # The forced-key set is a subset of what resolve() can produce — no key is
    # forced that env_block could never carry (the drift guard).
    assert derived <= set(forced.env_block) | {"ANTHROPIC_MODEL"}
    # The main model, every alias and every agent collapse onto the forced model.
    assert forced.default_model_id == "forced-model-x"
    assert set(forced.alias_models.values()) == {"forced-model-x"}
    assert forced.agent_model("channel-finder") == "forced-model-x"
    assert forced.env_block["CLAUDE_CODE_SUBAGENT_MODEL"] == "forced-model-x"


def test_e2e_force_inert_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """With neither override env var set, the spec is returned unchanged."""
    from osprey.agent_runner.primitives import _apply_e2e_overrides
    from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

    monkeypatch.delenv("OSPREY_E2E_FORCE_MODEL", raising=False)
    monkeypatch.delenv("OSPREY_E2E_PROXY_BASE_URL", raising=False)
    spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"})

    assert _apply_e2e_overrides(spec) is spec


# ---------------------------------------------------------------------------
# The record login an agent spawn exports under
# ---------------------------------------------------------------------------


def _anthropic_config(project_dir: Path) -> None:
    """Write a config whose Claude Code block uses the anthropic provider."""
    (project_dir / "config.yml").write_text(
        "claude_code:\n  provider: anthropic\n",
        encoding="utf-8",
    )


class TestRecordLoginAtSpawn:
    """An agent spawn exports to the agent record under its login, or not at all.

    A spawn without a record login is never refused: it runs and exports
    nothing.
    """

    @pytest.fixture(autouse=True)
    def _host_launch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OSPREY_AGENT_RECORD_LOGIN", raising=False)
        monkeypatch.delenv("OSPREY_AGENT_RECORD_OFF", raising=False)
        monkeypatch.setenv("OSPREY_AGENT_RECORD_URL", "http://127.0.0.1:10061")

    def test_a_missing_login_exports_nothing(self, tmp_path: Path) -> None:
        _anthropic_config(tmp_path)

        env = provider_env_for_project(tmp_path)

        assert env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "0"
        assert env["OTEL_LOGS_EXPORTER"] == "none"
        assert "OTEL_EXPORTER_OTLP_HEADERS" not in env

    def test_a_login_exports_to_the_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _anthropic_config(tmp_path)
        monkeypatch.setenv("OSPREY_AGENT_RECORD_LOGIN", "operator:s3cret")

        env = provider_env_for_project(tmp_path)

        assert env["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
        assert env["OTEL_EXPORTER_OTLP_LOGS_ENDPOINT"] == "http://127.0.0.1:10061/v1/logs"
        assert "Authorization=Basic " in env["OTEL_EXPORTER_OTLP_HEADERS"]


class TestTheMcpReadinessBudgetIsNamedForWhatItGates:
    """``OSPREY_MCP_READY_TIMEOUT``: the readiness barrier's ceiling.

    It gates production ``osprey query`` (exit 1 when a declared server never
    registers), the interactive session, and the dispatch worker — not only
    E2E, which is what the old ``OSPREY_E2E_`` spelling implied.

    The reader takes the environment as an argument, so these cases hand it a
    dict rather than reloading the module: a reload would rebind the module's
    classes while every importer keeps the originals.
    """

    def test_the_default_applies_with_neither_name_set(self) -> None:
        assert primitives._mcp_ready_timeout_from_env({}) == 90.0

    def test_the_new_name_is_read(self) -> None:
        assert primitives._mcp_ready_timeout_from_env({"OSPREY_MCP_READY_TIMEOUT": "12"}) == 12.0

    def test_the_old_name_still_works_for_one_release(self) -> None:
        """A host that already sets the E2E spelling keeps its value."""
        assert primitives._mcp_ready_timeout_from_env({"OSPREY_E2E_MCP_READY_TIMEOUT": "7"}) == 7.0

    def test_the_new_name_wins_when_both_are_set(self) -> None:
        assert (
            primitives._mcp_ready_timeout_from_env(
                {
                    "OSPREY_MCP_READY_TIMEOUT": "12",
                    "OSPREY_E2E_MCP_READY_TIMEOUT": "7",
                }
            )
            == 12.0
        )

    def test_the_module_constant_comes_from_this_process_environment(self) -> None:
        """The barrier's own default is what the reader answers for this host."""
        assert primitives.MCP_READY_TIMEOUT_S == primitives._mcp_ready_timeout_from_env(os.environ)
        assert primitives._MCP_READY_TIMEOUT_S == primitives.MCP_READY_TIMEOUT_S


class _ScriptedMcpStatusClient:
    """A stand-in for ``ClaudeSDKClient`` that answers ``get_mcp_status()`` with
    a fixed snapshot and counts how often the barrier asked."""

    def __init__(self, servers: list[dict[str, Any]]) -> None:
        self._servers = servers
        self.calls = 0

    async def get_mcp_status(self) -> dict[str, Any]:
        self.calls += 1
        return {"mcpServers": self._servers}


def _server(name: str, status: str) -> dict[str, Any]:
    return {"name": name, "status": status, "tools": [], "error": None}


class TestTheReadinessBarrierStopsOnEveryTerminalMcpStatus:
    """A status the CLI will not revise without a reconnect ends the wait.

    ``event_dispatcher`` is reachable only through a web terminal's panel proxy,
    the one in-container holder of the dispatcher bearer. A render that carries
    the entry but runs where the proxy is not — ``osprey chat``, a dispatch
    worker — gets ``needs-auth`` (nothing supplies the bearer) or ``failed``
    (nothing listening). Both are final, so such a run must reach its first turn
    immediately instead of spending the whole readiness budget on a server that
    was never going to register.
    """

    @pytest.mark.parametrize(
        "status",
        [
            # ``needs-auth`` is the SDK's own literal for a server that answered but
            # would not admit us; no amount of waiting supplies the credential.
            pytest.param("needs-auth", id="needs-auth"),
            # The other terminal status, pinned beside it so the pair cannot drift.
            pytest.param("failed", id="failed"),
        ],
    )
    async def test_a_terminal_snapshot_returns_before_the_deadline(self, status: str) -> None:
        client = _ScriptedMcpStatusClient([_server("event_dispatcher", status)])

        started = time.monotonic()
        servers = await primitives.await_mcp_ready(
            client, {"event_dispatcher"}, timeout_s=5.0, poll_s=0.01
        )

        assert time.monotonic() - started < 1.0
        assert client.calls == 1
        assert [s["status"] for s in servers] == [status]

    async def test_a_pending_snapshot_still_waits(self) -> None:
        """``pending`` is a server still starting: the barrier exists for it, so
        it keeps polling to the deadline and then hands back what it last saw."""
        client = _ScriptedMcpStatusClient([_server("event_dispatcher", "pending")])

        started = time.monotonic()
        servers = await primitives.await_mcp_ready(
            client, {"event_dispatcher"}, timeout_s=0.05, poll_s=0.01
        )

        assert time.monotonic() - started >= 0.05
        assert client.calls > 1
        assert [s["status"] for s in servers] == ["pending"]

    def test_the_terminal_statuses_are_the_three_final_ones(self) -> None:
        assert primitives._MCP_TERMINAL_STATUSES == frozenset({"connected", "failed", "needs-auth"})


# ---------------------------------------------------------------------------
# build_agent_options: every option a caller sets reaches the agent options
# ---------------------------------------------------------------------------


class _RoutedSpec:
    """The slice of a resolved provider spec the options builder reads."""

    def __init__(self, *, needs_proxy: bool = False, provider: str = "anthropic") -> None:
        self.needs_proxy = needs_proxy
        self.auth_env_var = "ANTHROPIC_AUTH_TOKEN"
        self.upstream_base_url = "https://gateway.example/v1" if needs_proxy else None
        self.provider = provider
        self.supports_images = None
        self.default_model_id = f"{provider}-main"


async def _hook(
    _input: Any, _tool_use_id: str | None, _context: Any
) -> dict[str, Any]:  # pragma: no cover - never invoked
    return {}


async def _can_use_tool(
    _name: str, _input: dict[str, Any], _context: Any
) -> Any:  # pragma: no cover - never invoked
    return None


def _stderr_sink(_line: str) -> None:  # pragma: no cover - never invoked
    return None


class TestBuildAgentOptions:
    _ROUTED_ENV = {"CLAUDECODE": "", "ANTHROPIC_BASE_URL": "https://api.example"}

    @pytest.fixture()
    def routing(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """Stub the project-routing lookups; each stub records its calls."""
        from unittest.mock import MagicMock

        stubs = {
            "sdk_env": MagicMock(side_effect=lambda *_a, **_k: dict(self._ROUTED_ENV)),
            "resolve_default_model": MagicMock(return_value="main-model"),
            "_resolve_project_spec": MagicMock(return_value=_RoutedSpec()),
            "start_proxy_for": MagicMock(return_value=8123),
        }
        for name, stub in stubs.items():
            monkeypatch.setattr(primitives, name, stub)
        return stubs

    @pytest.mark.usefixtures("routing")
    def test_defaults_build_exactly_the_options_osprey_query_gets(self, tmp_path: Path) -> None:
        from claude_agent_sdk import ClaudeAgentOptions

        options = primitives.build_agent_options(tmp_path, disallowed_tools=["Write"])

        assert options == ClaudeAgentOptions(
            model="main-model",
            cwd=str(tmp_path),
            permission_mode="bypassPermissions",
            max_turns=25,
            max_budget_usd=2.0,
            env={**self._ROUTED_ENV, "CLAUDE_CODE_ENABLE_TODO_TOOLS": "1"},
            setting_sources=["project"],
            disallowed_tools=["Write"],
            mcp_servers=str(tmp_path / ".mcp.json"),
            strict_mcp_config=True,
            cli_path=STUB_AGENT_CLI,
            extra_args={"thinking-display": "summarized"},
            max_buffer_size=primitives.SDK_MESSAGE_MAX_BYTES,
        )

    @pytest.mark.parametrize("config", [None, "claude_code: {}\n"], ids=["no-config", "unpinned"])
    @pytest.mark.parametrize("caller_env", [None, {}], ids=["routed", "caller-env"])
    @pytest.mark.usefixtures("routing", "real_agent_cli")
    def test_build_agent_options_always_sets_cli_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        config: str | None,
        caller_env: dict[str, str] | None,
    ) -> None:
        """An unset ``cli_path`` sends the SDK to the binary bundled in its package."""

        if config is not None:
            (tmp_path / "config.yml").write_text(config, encoding="utf-8")
        scoped(
            monkeypatch,
            "osprey.utils.shell_resolver",
            "shutil",
            which=lambda *_a, **_k: "/opt/bin/claude",
        )

        options = primitives.build_agent_options(tmp_path, disallowed_tools=[], env=caller_env)

        assert options.cli_path == "/opt/bin/claude"

    @pytest.mark.usefixtures("routing", "real_agent_cli")
    def test_build_agent_options_passes_the_projects_pinned_build_as_cli_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from osprey.agent_runner import launcher

        (tmp_path / "config.yml").write_text(
            "claude_code:\n  cli_version: '2.1.146'\n", encoding="utf-8"
        )
        scoped(
            monkeypatch,
            "osprey.utils.shell_resolver",
            "shutil",
            which=lambda *_a, **_k: "/usr/local/bin/claude",
        )
        monkeypatch.setattr(launcher, "_probe_cli_version", lambda _exe: "2.1.146")

        options = primitives.build_agent_options(tmp_path, disallowed_tools=[])

        assert options.cli_path == "/usr/local/bin/claude"

    @pytest.mark.parametrize("resolved", [None, "", "claude", "bin/claude", Path("/x/claude")])
    @pytest.mark.usefixtures("routing", "real_agent_cli")
    def test_options_without_a_resolved_absolute_cli_path_cannot_be_built(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolved: Any
    ) -> None:
        """Whatever the resolver hands back, the SDK is never left to its bundle."""
        from osprey.agent_runner import launcher
        from osprey.agent_runner.errors import AgentCliUnavailableError

        monkeypatch.setattr(launcher, "project_agent_cli_path", lambda _dir: resolved)

        with pytest.raises(AgentCliUnavailableError, match="bundled inside its own package"):
            primitives.build_agent_options(tmp_path, disallowed_tools=[], env={})

    @pytest.mark.parametrize("found", ["2.1.999", None], ids=["another-version", "no-claude"])
    @pytest.mark.parametrize("caller_env", [None, {}], ids=["routed", "caller-env"])
    @pytest.mark.usefixtures("real_agent_cli")
    def test_no_options_are_built_and_nothing_is_started_without_the_pinned_build(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        routing: dict[str, Any],
        found: str | None,
        caller_env: dict[str, str] | None,
    ) -> None:
        from osprey.agent_runner import launcher
        from osprey.agent_runner.errors import AgentCliUnavailableError

        (tmp_path / "config.yml").write_text(
            "claude_code:\n  cli_version: '2.1.146'\n", encoding="utf-8"
        )
        scoped(
            monkeypatch,
            "osprey.utils.shell_resolver",
            "shutil",
            which=lambda *_a, **_k: "/usr/local/bin/claude" if found else None,
        )
        monkeypatch.setattr(launcher, "_probe_cli_version", lambda _exe: found)

        with pytest.raises(AgentCliUnavailableError) as refused:
            primitives.build_agent_options(tmp_path, disallowed_tools=[], env=caller_env)

        assert "npm install -g @anthropic-ai/claude-code@2.1.146" in str(refused.value)
        # The refusal comes before the run is routed: no proxy was started for it.
        routing["start_proxy_for"].assert_not_called()

    @pytest.mark.parametrize("setting_sources", [None, ["project"], []], ids=repr)
    @pytest.mark.parametrize(
        "mcp_servers",
        [None, {"cf": {"command": "cf-mcp"}}, Path("/p/.mcp.json")],
        ids=["default", "mapping", "path"],
    )
    @pytest.mark.usefixtures("routing")
    def test_every_run_is_strict_about_mcp_servers(
        self, tmp_path: Path, setting_sources: Any, mcp_servers: Any
    ) -> None:
        options = primitives.build_agent_options(
            tmp_path,
            disallowed_tools=[],
            setting_sources=setting_sources,
            mcp_servers=mcp_servers,
        )

        assert options.strict_mcp_config is True

    @pytest.mark.usefixtures("routing")
    def test_the_project_layer_loads_the_rendered_config(self, tmp_path: Path) -> None:
        options = primitives.build_agent_options(tmp_path, disallowed_tools=[])

        assert options.mcp_servers == str(tmp_path / ".mcp.json")

    @pytest.mark.usefixtures("routing")
    def test_a_run_without_the_project_layer_loads_no_server(self, tmp_path: Path) -> None:
        options = primitives.build_agent_options(tmp_path, disallowed_tools=[], setting_sources=[])

        assert options.mcp_servers == {}

    @pytest.mark.parametrize("setting_sources", [None, []], ids=repr)
    @pytest.mark.usefixtures("routing")
    def test_caller_named_servers_replace_the_rendered_config(
        self, tmp_path: Path, setting_sources: Any
    ) -> None:
        servers = {"cf": {"command": "cf-mcp"}}
        config = tmp_path / "elsewhere" / "servers.json"

        from_mapping = primitives.build_agent_options(
            tmp_path,
            disallowed_tools=[],
            setting_sources=setting_sources,
            mcp_servers=servers,  # type: ignore[arg-type]
        )
        from_path = primitives.build_agent_options(
            tmp_path, disallowed_tools=[], setting_sources=setting_sources, mcp_servers=config
        )

        assert from_mapping.mcp_servers == servers
        assert from_path.mcp_servers == str(config)

    @pytest.mark.parametrize(
        ("kwargs", "field_name", "expected"),
        [
            ({"allowed_tools": ("Read", "mcp__x__*")}, "allowed_tools", ["Read", "mcp__x__*"]),
            ({"system_prompt": "be terse"}, "system_prompt", "be terse"),
            ({"session_id": "sid-1"}, "session_id", "sid-1"),
            ({"resume": "sid-0"}, "resume", "sid-0"),
            ({"stderr": _stderr_sink}, "stderr", _stderr_sink),
            ({"can_use_tool": _can_use_tool}, "can_use_tool", _can_use_tool),
            (
                {"mcp_servers": {"cf": {"command": "cf-mcp"}}},
                "mcp_servers",
                {"cf": {"command": "cf-mcp"}},
            ),
            ({"mcp_servers": Path("/p/.mcp.json")}, "mcp_servers", "/p/.mcp.json"),
            ({"max_turns": None}, "max_turns", None),
            ({"max_budget_usd": None}, "max_budget_usd", None),
            ({"permission_mode": None}, "permission_mode", None),
            ({}, "extra_args", {"thinking-display": "summarized"}),
            (
                {"persist_session": False},
                "extra_args",
                {"thinking-display": "summarized", primitives.NO_SESSION_PERSISTENCE_FLAG: None},
            ),
        ],
        ids=[
            "allowed_tools",
            "system_prompt",
            "session_id",
            "resume",
            "stderr",
            "can_use_tool",
            "mcp_servers-mapping",
            "mcp_servers-path",
            "max_turns-omitted",
            "max_budget_usd-omitted",
            "permission_mode-omitted",
            "thinking-display",
            "persist_session-off",
        ],
    )
    @pytest.mark.usefixtures("routing")
    def test_each_option_reaches_the_agent_options(
        self,
        tmp_path: Path,
        kwargs: dict[str, Any],
        field_name: str,
        expected: Any,
    ) -> None:
        options = primitives.build_agent_options(tmp_path, disallowed_tools=[], **kwargs)

        assert getattr(options, field_name) == expected

    @pytest.mark.parametrize(
        ("display", "expected"),
        [
            (("omitted", True), {"thinking-display": "omitted"}),
            (("summarized", False), {}),
            (("omitted", False), {}),
        ],
        ids=["omitted", "withheld-summarized", "withheld-omitted"],
    )
    @pytest.mark.usefixtures("routing")
    def test_the_thinking_display_flag_is_passed_only_when_the_cli_accepts_it(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        display: tuple[str, bool],
        expected: dict[str, str],
    ) -> None:
        """A Claude Code too old for the flag gets no flag rather than a refused launch."""
        from osprey.agent_runner import launcher

        seen: list[Path] = []

        def _display(project_dir: Path) -> launcher.ThinkingDisplay:
            seen.append(project_dir)
            return launcher.ThinkingDisplay(*display)

        monkeypatch.setattr(launcher, "project_thinking_display", _display)

        options = primitives.build_agent_options(tmp_path, disallowed_tools=[])

        assert options.extra_args == expected
        assert seen == [tmp_path]

    @pytest.mark.usefixtures("routing")
    def test_a_preset_system_prompt_reaches_the_agent_options(self, tmp_path: Path) -> None:
        preset = {"type": "preset", "preset": "claude_code", "append": "Answer briefly."}

        options = primitives.build_agent_options(
            tmp_path,
            disallowed_tools=[],
            system_prompt=preset,  # type: ignore[arg-type]
        )

        assert options.system_prompt == preset

    @pytest.mark.usefixtures("routing")
    def test_pre_tool_use_hooks_become_one_unscoped_matcher(self, tmp_path: Path) -> None:
        options = primitives.build_agent_options(
            tmp_path, disallowed_tools=[], pre_tool_use_hooks=[_hook]
        )

        assert options.hooks is not None
        assert list(options.hooks) == ["PreToolUse"]
        [matcher] = options.hooks["PreToolUse"]
        assert matcher.matcher is None
        assert matcher.hooks == [_hook]

    @pytest.mark.usefixtures("routing")
    def test_no_hooks_leave_the_hooks_field_unset(self, tmp_path: Path) -> None:
        options = primitives.build_agent_options(tmp_path, disallowed_tools=[])

        assert options.hooks is None

    def test_a_caller_env_is_kept_and_nothing_is_resolved(
        self, tmp_path: Path, routing: dict[str, Any]
    ) -> None:
        env = {"ANTHROPIC_BASE_URL": "https://caller.example", "ANTHROPIC_MODEL": "m-x"}

        options = primitives.build_agent_options(tmp_path, disallowed_tools=[], env=env)

        assert options.env == {**env, "CLAUDE_CODE_ENABLE_TODO_TOOLS": "1"}
        assert env == {"ANTHROPIC_BASE_URL": "https://caller.example", "ANTHROPIC_MODEL": "m-x"}
        assert options.model is None
        for name in (
            "sdk_env",
            "resolve_default_model",
            "_resolve_project_spec",
            "start_proxy_for",
        ):
            routing[name].assert_not_called()

    def test_a_provider_override_routes_env_model_and_proxy_through_that_provider(
        self, tmp_path: Path, routing: dict[str, Any]
    ) -> None:
        routing["sdk_env"].side_effect = lambda *_a, **_k: {
            "CLAUDECODE": "",
            "ANTHROPIC_BASE_URL": "https://gateway.example",
            "ANTHROPIC_AUTH_TOKEN": "sk-gw",
        }
        routing["resolve_default_model"].return_value = "argo-main"
        routing["_resolve_project_spec"].return_value = _RoutedSpec(
            needs_proxy=True, provider="argo"
        )

        options = primitives.build_agent_options(tmp_path, disallowed_tools=[], provider="argo")

        routing["sdk_env"].assert_called_once_with(tmp_path, provider="argo")
        routing["resolve_default_model"].assert_called_once_with(tmp_path, provider="argo")
        routing["_resolve_project_spec"].assert_called_once_with(tmp_path, provider="argo")
        routing["start_proxy_for"].assert_called_once_with(
            routing["_resolve_project_spec"].return_value, options.env
        )
        assert routing["start_proxy_for"].call_args.args[1] is options.env
        assert options.model == "argo-main"
        assert options.env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8123"

    @pytest.mark.usefixtures("routing")
    def test_env_and_provider_together_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="env and provider are exclusive"):
            primitives.build_agent_options(
                tmp_path, disallowed_tools=[], env={"A": "1"}, provider="argo"
            )

    @pytest.mark.usefixtures("routing")
    def test_session_id_and_resume_together_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="session_id and resume are exclusive"):
            primitives.build_agent_options(
                tmp_path, disallowed_tools=[], session_id="new", resume="old"
            )

    def test_resolve_default_model_honours_a_provider_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str | None] = []

        def _spec(_project_dir: Path, *, provider: str | None = None) -> _RoutedSpec:
            seen.append(provider)
            return _RoutedSpec(provider=provider or "anthropic")

        monkeypatch.setattr(primitives, "_resolve_project_spec", _spec)

        assert primitives.resolve_default_model(tmp_path) == "anthropic-main"
        assert primitives.resolve_default_model(tmp_path, provider="argo") == "argo-main"
        assert seen == [None, "argo"]


class TestResolveChatModels:
    """The models a chat can switch to: the served ids, main model first."""

    @staticmethod
    def _spec(**fields: Any) -> Any:
        from osprey.agent_runner.provider_env import ClaudeCodeModelSpec

        return ClaudeCodeModelSpec(provider="gw", default_model_id="claude-sonnet-5", **fields)

    def test_the_main_model_leads_the_served_ids_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = self._spec(served_models=["claude-opus-5-5", "claude-sonnet-5", "gpt-6-sol"])
        monkeypatch.setattr(primitives, "_resolve_project_spec", lambda *_a, **_k: spec)

        assert primitives.resolve_chat_models(tmp_path) == [
            "claude-sonnet-5",
            "claude-opus-5-5",
            "gpt-6-sol",
        ]

    def test_a_provider_that_lists_none_offers_the_alias_models(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = self._spec(
            alias_models={
                "haiku": "claude-haiku-4-5",
                "sonnet": "claude-sonnet-5",
                "opus": "claude-opus-5",
            }
        )
        monkeypatch.setattr(primitives, "_resolve_project_spec", lambda *_a, **_k: spec)

        assert primitives.resolve_chat_models(tmp_path) == [
            "claude-sonnet-5",
            "claude-haiku-4-5",
            "claude-opus-5",
        ]
