"""The bedrock provider launches Claude Code on its own Bedrock backend."""

from __future__ import annotations

from osprey.agent_runner.provider_env import (
    ClaudeCodeModelResolver,
    detect_managed_policy_conflicts,
    inject_provider_env,
)
from osprey.models.providers.litellm_adapter import get_litellm_model_name

REGIONAL = "https://bedrock-runtime.us-east-2.amazonaws.com"


def _spec(api_providers: dict | None = None):
    return ClaudeCodeModelResolver.resolve(
        {"provider": "bedrock"}, api_providers or {}, include_telemetry=False
    )


def test_the_launch_selects_the_bedrock_backend_and_no_gateway():
    spec = _spec()

    assert spec.env_block["CLAUDE_CODE_USE_BEDROCK"] == "1"
    assert (
        spec.env_block["ANTHROPIC_BEDROCK_BASE_URL"]
        == "https://bedrock-runtime.us-east-1.amazonaws.com"
    )
    assert "ANTHROPIC_BASE_URL" not in spec.env_block
    assert not spec.needs_proxy
    assert spec.gateway is None


def test_the_configured_endpoint_names_the_region():
    spec = _spec({"bedrock": {"base_url": REGIONAL + "/"}})

    assert spec.env_block["ANTHROPIC_BEDROCK_BASE_URL"] == REGIONAL


def test_the_agent_is_sent_its_tools_directly():
    assert _spec().env_block["ENABLE_TOOL_SEARCH"] == "false"


def test_every_alias_runs_an_inference_profile_the_catalog_serves():
    spec = _spec()

    assert spec.default_model_id == "us.anthropic.claude-sonnet-5-5"
    assert spec.alias_models == {
        "haiku": "us.anthropic.claude-haiku-5-5",
        "sonnet": "us.anthropic.claude-sonnet-5-5",
        "opus": "us.anthropic.claude-opus-5-5",
    }


def test_the_key_survives_the_scrub_and_stale_routes_do_not():
    environ = {
        "AWS_BEARER_TOKEN_BEDROCK": "bedrock-key",
        "ANTHROPIC_BASE_URL": "https://stale-gateway.example.org",
        "ANTHROPIC_AUTH_TOKEN": "stale-token",
        "ANTHROPIC_API_KEY": "stale-key",
    }

    inject_provider_env(environ, _spec())

    assert environ["AWS_BEARER_TOKEN_BEDROCK"] == "bedrock-key"
    assert environ["CLAUDE_CODE_USE_BEDROCK"] == "1"
    assert "ANTHROPIC_BASE_URL" not in environ
    assert "ANTHROPIC_AUTH_TOKEN" not in environ
    assert "ANTHROPIC_API_KEY" not in environ


def test_another_provider_scrubs_a_stale_bedrock_key_and_selector():
    spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"}, include_telemetry=False)
    environ = {
        "ANTHROPIC_API_KEY": "key",
        "AWS_BEARER_TOKEN_BEDROCK": "stale",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "ANTHROPIC_BEDROCK_BASE_URL": REGIONAL,
    }

    inject_provider_env(environ, spec)

    assert "AWS_BEARER_TOKEN_BEDROCK" not in environ
    assert "CLAUDE_CODE_USE_BEDROCK" not in environ
    assert "ANTHROPIC_BEDROCK_BASE_URL" not in environ


def test_a_managed_policy_key_is_named_without_its_value(tmp_path):
    policy = tmp_path / "managed-settings.json"
    policy.write_text('{"env": {"AWS_BEARER_TOKEN_BEDROCK": "policy-secret"}}')
    environ = {"AWS_BEARER_TOKEN_BEDROCK": "bedrock-key"}
    inject_provider_env(environ, _spec())

    conflicts = detect_managed_policy_conflicts(environ, [policy])

    assert [conflict.var for conflict in conflicts] == ["AWS_BEARER_TOKEN_BEDROCK"]


def test_osprey_own_calls_take_litellms_bedrock_route():
    assert (
        get_litellm_model_name("bedrock", "us.anthropic.claude-haiku-5-5")
        == "bedrock/us.anthropic.claude-haiku-5-5"
    )
