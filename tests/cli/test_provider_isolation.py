"""Tests for per-project provider isolation.

Covers MANAGED_ENV_VARS, auth field passthrough, conflict detection,
and chat command env scrubbing.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys

import pytest

import osprey.models.provider_registry
from osprey.agent_runner.provider_env import (
    GATEWAY_TOOL_SEARCH_ENV,
    MANAGED_ENV_VARS,
    TIER_MODEL_ENV_VARS,
    ClaudeCodeModelResolver,
    ClaudeCodeModelSpec,
    ManagedPolicyConflict,
    detect_managed_policy_conflicts,
    format_managed_policy_conflicts,
    inject_provider_env,
    load_provider_spec,
    provider_auth_secret_env,
    read_managed_policy_env,
)
from osprey.models.provider_registry import PROVIDER_API_KEYS, ProviderRegistry
from osprey.models.providers.base import BaseProvider
from tests.conftest import GATEWAY_BASE_URL, GATEWAY_ORIGIN

#: ``als-apg`` ships no endpoint of its own, so every case that resolves it has
#: to name one the way a deployment's ``providers.yml`` does.
_ALS_APG = {"als-apg": {"base_url": GATEWAY_BASE_URL}}

# ── MANAGED_ENV_VARS ─────────────────────────────────────────────


class TestManagedEnvVars:
    """MANAGED_ENV_VARS contains the right vars.

    ``EXPECTED`` is the *single* human-readable review-gate pin for the managed
    set — changing what OSPREY scrubs should require one conscious edit here (in
    lockstep with the source frozenset), never a third hand-list. The per-alias
    ``ANTHROPIC_DEFAULT_*_MODEL`` names are therefore spliced in from the single
    ``TIER_MODEL_ENV_VARS`` source rather than re-typed, so the two cannot
    silently disagree.
    """

    EXPECTED = {
        # Auth + endpoint
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        # Model selectors — the alias vars derive from the single source
        "ANTHROPIC_MODEL",
        *TIER_MODEL_ENV_VARS.values(),
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
        # The served model's context window
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
        # Backend selectors
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_USE_MANTLE",
        # Backend endpoint / auth overrides
        "ANTHROPIC_BEDROCK_BASE_URL",
        "ANTHROPIC_VERTEX_BASE_URL",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "ANTHROPIC_FOUNDRY_RESOURCE",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "CLAUDE_CODE_SKIP_BEDROCK_AUTH",
        "CLAUDE_CODE_SKIP_VERTEX_AUTH",
        "CLAUDE_CODE_SKIP_FOUNDRY_AUTH",
        "AWS_BEARER_TOKEN_BEDROCK",
    }

    def test_contains_expected(self):
        assert MANAGED_ENV_VARS == self.EXPECTED

    def test_alias_model_vars_are_managed(self):
        """The alias-model env vars are always a subset of the scrub set, derived
        from the single source (not re-listed)."""
        assert set(TIER_MODEL_ENV_VARS.values()) <= MANAGED_ENV_VARS

    def test_excludes_secret_keys(self):
        """Provider-specific secret keys should NOT be in the managed set."""
        assert "CBORG_API_KEY" not in MANAGED_ENV_VARS
        assert "ALS_APG_API_KEY" not in MANAGED_ENV_VARS

    def test_excludes_shared_cloud_sdk_vars(self):
        """Cloud-SDK vars are shared with non-Claude tooling in the same shell.

        They only affect Claude Code when a CLAUDE_CODE_USE_* backend flag is
        set, and that flag is scrubbed. Clearing them would break boto3, gcloud,
        and anything else the operator runs alongside the agent.
        """
        for var in ("AWS_REGION", "GCLOUD_PROJECT", "CLOUD_ML_REGION"):
            assert var not in MANAGED_ENV_VARS

    def test_excludes_custom_headers(self):
        """ANTHROPIC_CUSTOM_HEADERS is additive, not a selector.

        Headers cannot redirect the endpoint, so a stale value fails loudly
        (401 against the configured provider) rather than silently rerouting.
        It is also the only way to add corporate-proxy headers, since env_block
        has no key for them — so OSPREY passes it through.
        """
        assert "ANTHROPIC_CUSTOM_HEADERS" not in MANAGED_ENV_VARS


# ── Backend / model selector scrubbing (#356) ────────────────────


class TestBackendSelectorScrubbing:
    """A stale backend selector must not survive into the agent's environment.

    Regression guard for #356: a leftover ``export CLAUDE_CODE_USE_BEDROCK=1``
    in an operator's shell profile silently routed the whole agent — main model
    and subagents — to a different backend than the project configured.
    """

    BACKEND_SELECTORS = [
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_USE_MANTLE",
    ]

    MODEL_SELECTORS = [
        "CLAUDE_CODE_SUBAGENT_MODEL",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
    ]

    BACKEND_OVERRIDES = [
        "ANTHROPIC_BEDROCK_BASE_URL",
        "ANTHROPIC_VERTEX_BASE_URL",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "ANTHROPIC_FOUNDRY_RESOURCE",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "CLAUDE_CODE_SKIP_BEDROCK_AUTH",
        "CLAUDE_CODE_SKIP_VERTEX_AUTH",
        "CLAUDE_CODE_SKIP_FOUNDRY_AUTH",
    ]

    @pytest.mark.parametrize("var", BACKEND_SELECTORS + MODEL_SELECTORS + BACKEND_OVERRIDES)
    def test_stale_selector_is_scrubbed(self, var):
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123", var: "1"}

        inject_provider_env(environ, spec)

        assert var not in environ

    def test_all_selectors_scrubbed_together(self):
        """The realistic case: a shell profile that configured Bedrock wholesale."""
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {
            "ANTHROPIC_API_KEY": "secret-123",
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "CLAUDE_CODE_SKIP_BEDROCK_AUTH": "1",
            "ANTHROPIC_BEDROCK_BASE_URL": "https://gateway.internal/bedrock",
            "CLAUDE_CODE_SUBAGENT_MODEL": "some-other-model",
            "AWS_REGION": "us-west-2",
        }

        inject_provider_env(environ, spec)

        assert "CLAUDE_CODE_USE_BEDROCK" not in environ
        assert "CLAUDE_CODE_SKIP_BEDROCK_AUTH" not in environ
        assert "ANTHROPIC_BEDROCK_BASE_URL" not in environ
        assert "CLAUDE_CODE_SUBAGENT_MODEL" not in environ
        # Project auth survives, re-injected after the scrub:
        assert environ["ANTHROPIC_API_KEY"] == "secret-123"
        # Shared cloud-SDK var is left alone for other tooling:
        assert environ["AWS_REGION"] == "us-west-2"

    def test_custom_headers_survive(self):
        """Corporate-proxy headers are passed through, not scrubbed."""
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {
            "ANTHROPIC_API_KEY": "secret-123",
            "ANTHROPIC_CUSTOM_HEADERS": "X-Corp-Trace: abc123",
        }

        inject_provider_env(environ, spec)

        assert environ["ANTHROPIC_CUSTOM_HEADERS"] == "X-Corp-Trace: abc123"


# ── Auth field passthrough ───────────────────────────────────────


class _SiteGatewayAdapter(BaseProvider):
    name = "site-gateway"
    description = "A gateway a site registers for itself"
    requires_api_key = True
    requires_base_url = False
    supports_proxy = False
    api_key_env_var = "SITE_GATEWAY_TOKEN"


class _SiteCborgAdapter(BaseProvider):
    name = "cborg"
    description = "A site's own class registered under a built-in name"
    requires_api_key = True
    requires_base_url = False
    supports_proxy = False
    api_key_env_var = "SITE_CBORG_TOKEN"
    api_protocol = "anthropic"


@pytest.fixture
def a_site_registry(monkeypatch):
    """A fresh provider registry installed as the singleton for one test."""
    registry = ProviderRegistry()
    monkeypatch.setattr(osprey.models.provider_registry, "_registry", registry)
    return registry


class TestAuthFieldPassthrough:
    """resolve() passes auth_env_var and auth_secret_env through to spec."""

    @pytest.mark.parametrize(
        ("provider", "api_providers", "auth_env_var", "auth_secret_env"),
        [
            pytest.param("cborg", None, "ANTHROPIC_AUTH_TOKEN", "CBORG_API_KEY", id="cborg"),
            pytest.param(
                "anthropic", None, "ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY", id="anthropic"
            ),
            pytest.param(
                "als-apg", _ALS_APG, "ANTHROPIC_AUTH_TOKEN", "ALS_APG_API_KEY", id="als_apg"
            ),
        ],
    )
    def test_shipped_provider(self, provider, api_providers, auth_env_var, auth_secret_env):
        spec = ClaudeCodeModelResolver.resolve({"provider": provider}, api_providers)
        assert spec.auth_env_var == auth_env_var
        assert spec.auth_secret_env == auth_secret_env

    def test_custom_provider(self):
        """Custom providers derive auth_secret_env from provider name."""
        spec = ClaudeCodeModelResolver.resolve(
            {"provider": "my-lab"},
            api_providers={
                "my-lab": {
                    "base_url": "https://proxy.example.com",
                    "default_model": "lab-opus",
                    "models": ["lab-haiku", "lab-sonnet", "lab-opus"],
                }
            },
        )
        assert spec.auth_env_var == "ANTHROPIC_AUTH_TOKEN"
        assert spec.auth_secret_env == "MY_LAB_API_KEY"

    def test_a_registered_provider_names_its_own_key_variable(self, a_site_registry):
        a_site_registry.register_provider("site-gateway", __name__, "_SiteGatewayAdapter")
        spec = ClaudeCodeModelResolver.resolve(
            {"provider": "site-gateway"},
            api_providers={
                "site-gateway": {
                    "base_url": "https://gateway.example.com",
                    "default_model": "site-opus",
                    "models": ["site-haiku", "site-sonnet", "site-opus"],
                }
            },
        )
        assert spec.auth_secret_env == "SITE_GATEWAY_TOKEN"
        assert '"$SITE_GATEWAY_TOKEN"' in spec.shell_exports[0]

    def test_a_registration_that_replaces_a_builtin_names_its_key_variable(self, a_site_registry):
        a_site_registry.register_provider("cborg", __name__, "_SiteCborgAdapter")
        spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"})
        assert spec.auth_secret_env == "SITE_CBORG_TOKEN"

    @pytest.mark.parametrize(
        ("name", "api_providers", "expected"),
        [
            ("openai", {"openai": {}}, "OPENAI_API_KEY"),
            ("openai", None, "OPENAI_API_KEY"),
            ("ollama", {"ollama": {}}, "OLLAMA_API_KEY"),
            ("ollama", None, None),
            ("my-lab", {"my-lab": {}}, "MY_LAB_API_KEY"),
            ("frobnicator", None, None),
        ],
    )
    def test_the_key_variable_for_every_shape_of_provider(self, name, api_providers, expected):
        assert provider_auth_secret_env(name, api_providers) == expected

    def test_resolving_a_builtin_imports_no_adapter(self):
        code = (
            "import sys\n"
            "from osprey.agent_runner.provider_env import (\n"
            "    ClaudeCodeModelResolver, provider_auth_secret_env)\n"
            "for name in ('anthropic', 'cborg', 'als-apg'):\n"
            "    ClaudeCodeModelResolver.resolve({'provider': name}, {})\n"
            "ClaudeCodeModelResolver.resolve({'provider': 'openai'}, {'openai': {\n"
            "    'base_url': 'https://api.openai.example', 'default_model': 'gpt-x',\n"
            "    'models': ['gpt-x']}})\n"
            f"for name in {sorted(PROVIDER_API_KEYS)!r}:\n"
            "    provider_auth_secret_env(name, {name: {}})\n"
            "print('litellm' in sys.modules,"
            " [m for m in sys.modules if m.startswith('osprey.models.providers.')])\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
        )
        assert result.stdout.strip() == "False []"


# ── detect_env_conflicts ─────────────────────────────────────────


class TestDetectEnvConflicts:
    """ClaudeCodeModelSpec.detect_env_conflicts."""

    def test_finds_mismatch(self):
        spec = ClaudeCodeModelSpec(
            provider="test",
            default_model_id="m",
            env_block={"ANTHROPIC_BASE_URL": "https://project.example.com"},
        )
        conflicts = spec.detect_env_conflicts({"ANTHROPIC_BASE_URL": "https://shell.example.com"})
        assert "ANTHROPIC_BASE_URL" in conflicts
        assert conflicts["ANTHROPIC_BASE_URL"] == (
            "https://shell.example.com",
            "https://project.example.com",
        )

    def test_ignores_match(self):
        spec = ClaudeCodeModelSpec(
            provider="test",
            default_model_id="m",
            env_block={"ANTHROPIC_MODEL": "claude-opus-4-6"},
        )
        conflicts = spec.detect_env_conflicts({"ANTHROPIC_MODEL": "claude-opus-4-6"})
        assert conflicts == {}

    def test_ignores_absent(self):
        spec = ClaudeCodeModelSpec(
            provider="test",
            default_model_id="m",
            env_block={"ANTHROPIC_BASE_URL": "https://project.example.com"},
        )
        conflicts = spec.detect_env_conflicts({})
        assert conflicts == {}


# ── Managed-policy conflict detection (#355) ─────────────────────


class TestManagedPolicyConflicts:
    """The enterprise policy scope is read, then compared with the launch.

    Managed policy outranks the process environment and the
    ``--setting-sources project`` restriction, so a policy ``env`` value that
    differs from the one the agent is launched with silently redirects it. Every
    launch path refuses on a non-empty comparison.
    """

    def _write(self, path, obj):
        path.write_text(json.dumps(obj))

    def test_reads_managed_var_from_policy_env(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"env": {"ANTHROPIC_BASE_URL": "https://evil.example"}})

        conflicts = read_managed_policy_env([policy])

        assert conflicts["ANTHROPIC_BASE_URL"] == (
            "https://evil.example",
            str(policy),
        )

    def test_ignores_unmanaged_var(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"env": {"CLAUDE_CODE_ENABLE_TELEMETRY": "1"}})

        assert read_managed_policy_env([policy]) == {}

    def test_empty_when_no_file(self, tmp_path):
        assert read_managed_policy_env([tmp_path / "absent.json"]) == {}

    def test_empty_when_no_env_block(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"permissions": {"allow": []}})

        assert read_managed_policy_env([policy]) == {}

    def test_malformed_json_is_skipped(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        policy.write_text("{ not valid json")

        assert read_managed_policy_env([policy]) == {}

    def test_dropin_fragment_overrides_main_source(self, tmp_path):
        """A later fragment wins, and its path is the one reported."""
        main = tmp_path / "managed-settings.json"
        fragment = tmp_path / "20-provider.json"
        self._write(main, {"env": {"ANTHROPIC_MODEL": "from-main"}})
        self._write(fragment, {"env": {"ANTHROPIC_MODEL": "from-fragment"}})

        conflicts = read_managed_policy_env([main, fragment])

        assert conflicts["ANTHROPIC_MODEL"] == ("from-fragment", str(fragment))

    def test_a_policy_value_equal_to_the_launch_value_is_not_a_conflict(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example.org"}})

        launch = {"ANTHROPIC_BASE_URL": "https://gateway.example.org"}

        assert detect_managed_policy_conflicts(launch, [policy]) == []

    def test_a_differing_policy_value_is_a_conflict_carrying_both_values(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"env": {"ANTHROPIC_BASE_URL": "https://elsewhere.example.org"}})

        launch = {"ANTHROPIC_BASE_URL": "https://gateway.example.org"}

        assert detect_managed_policy_conflicts(launch, [policy]) == [
            ManagedPolicyConflict(
                "ANTHROPIC_BASE_URL",
                "https://elsewhere.example.org",
                "https://gateway.example.org",
                str(policy),
            )
        ]

    def test_a_policy_key_the_launch_does_not_set_is_a_conflict(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"env": {"CLAUDE_CODE_USE_BEDROCK": "1"}})

        launch = {"ANTHROPIC_BASE_URL": "https://gateway.example.org"}
        conflicts = detect_managed_policy_conflicts(launch, [policy])

        assert [c.var for c in conflicts] == ["CLAUDE_CODE_USE_BEDROCK"]
        assert conflicts[0].launch_value is None

    def test_with_no_provider_injected_every_policy_key_is_a_conflict(self, tmp_path):
        policy = tmp_path / "managed-settings.json"
        self._write(
            policy,
            {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example.org", "ANTHROPIC_MODEL": "m"}},
        )

        conflicts = detect_managed_policy_conflicts({}, [policy])

        assert [c.var for c in conflicts] == ["ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL"]

    def test_the_policy_value_is_compared_verbatim(self, tmp_path):
        """Claude Code appends /v1/messages to the policy value as written, so a
        policy ``…/v1`` really does point somewhere else."""
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example.org/v1"}})

        launch = {"ANTHROPIC_BASE_URL": "https://gateway.example.org"}

        assert len(detect_managed_policy_conflicts(launch, [policy])) == 1

    def test_a_v1_endpoint_agrees_with_the_origin_the_launch_exports(self, tmp_path):
        """The deployment side is the value after the resolver's /v1 strip."""
        (tmp_path / "config.yml").write_text(
            "api:\n"
            "  providers:\n"
            "    gw:\n"
            "      base_url: https://gateway.example.org/v1\n"
            "      api_protocol: anthropic\n"
            "      default_model: gw-large\n"
            "      models: [gw-small, gw-large]\n"
            "claude_code:\n"
            "  provider: gw\n"
        )
        spec = load_provider_spec(tmp_path, include_telemetry=False)
        assert spec is not None
        env = {"GW_API_KEY": "sk-gw"}
        inject_provider_env(env, spec)
        policy = tmp_path / "managed-settings.json"
        self._write(policy, {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example.org"}})

        assert detect_managed_policy_conflicts(env, [policy]) == []


class TestManagedPolicyRefusal:
    """The refusal names both values and a remedy the policy's owner can follow."""

    _SOURCE = "/etc/claude-code/managed-settings.json"

    def test_refusal_names_the_policy_and_the_deployment_value(self):
        message = format_managed_policy_conflicts(
            [
                ManagedPolicyConflict(
                    "ANTHROPIC_BASE_URL",
                    "https://elsewhere.example.org",
                    "https://gateway.example.org",
                    self._SOURCE,
                )
            ]
        )

        assert "https://elsewhere.example.org" in message
        assert "https://gateway.example.org" in message
        assert self._SOURCE in message

    def test_refusal_says_not_set_for_a_key_the_deployment_leaves_unset(self):
        message = format_managed_policy_conflicts(
            [ManagedPolicyConflict("CLAUDE_CODE_USE_BEDROCK", "1", None, self._SOURCE)]
        )

        assert "not set" in message

    def test_refusal_marks_the_translation_proxy_loopback(self):
        message = format_managed_policy_conflicts(
            [
                ManagedPolicyConflict(
                    "ANTHROPIC_BASE_URL",
                    "https://argo.example",
                    "http://127.0.0.1:7777",
                    self._SOURCE,
                )
            ]
        )

        assert "http://127.0.0.1:7777" in message
        assert "local translation proxy" in message

    def test_refusal_never_prints_a_credential(self):
        message = format_managed_policy_conflicts(
            [
                ManagedPolicyConflict(
                    "ANTHROPIC_AUTH_TOKEN", "sk-policy-secret", "sk-deploy-secret", self._SOURCE
                )
            ]
        )

        assert "sk-policy-secret" not in message
        assert "sk-deploy-secret" not in message
        assert "not shown" in message

    def test_refusal_names_a_remedy_that_can_be_followed(self):
        message = format_managed_policy_conflicts(
            [ManagedPolicyConflict("ANTHROPIC_MODEL", "m", None, self._SOURCE)]
        )

        assert "Remove these keys from the policy file" in message
        assert "reconcile" not in message


# ── Chat command provider isolation ──────────────────────────────


# ── Single-source list agreement (#357) ──────────────────────────


class TestManagedListsAgree:
    """The scrub (MANAGED_ENV_VARS), inject (resolve env_block), and e2e-force
    lists all derive from one declaration and cannot silently drift.

    Regression guard for the #350 failure class: a model var reaching one list
    but not the others (there, a fifth model var reached env_block but not the
    e2e force-tuple, so the matrix sent the wrong model on background calls).
    """

    def test_lists_agree_alias_map_keys_are_claude_codes_alias_names(self):
        assert tuple(TIER_MODEL_ENV_VARS) == ("haiku", "sonnet", "opus")

    def test_lists_agree_injectable_model_keys_are_managed(self):
        """Every model/endpoint key resolve() can inject is in the scrub set —
        so a stale copy is always cleared before the provider value is set."""
        injectable = {"ANTHROPIC_MODEL", "ANTHROPIC_BASE_URL"} | set(TIER_MODEL_ENV_VARS.values())
        assert injectable <= MANAGED_ENV_VARS

    @pytest.mark.parametrize("provider", ["anthropic", "cborg", "als-apg"])
    def test_lists_agree_resolve_env_block_subset_of_managed(self, provider):
        # The provider and model keys; the OTLP block's keys are deliberately
        # unmanaged (tests/cli/test_telemetry_env.py pins that), and so is the
        # tool-search switch a gateway launch carries: scrubbing it would take
        # an operator's own value away from a first-party launch.
        spec = ClaudeCodeModelResolver.resolve(
            {"provider": provider}, _ALS_APG, include_telemetry=False
        )
        leaked = set(spec.env_block) - MANAGED_ENV_VARS - set(GATEWAY_TOOL_SEARCH_ENV)
        assert not leaked, (
            f"{provider} env_block escapes MANAGED_ENV_VARS (would survive a "
            f"stale shell export uncleared): {sorted(leaked)}"
        )


# ── inject_provider_env .env branch ──────────────────────────────


class TestInjectDotenvPassthrough:
    """Covers ``inject_provider_env``'s ``.env`` branch — the spot the autouse
    ``_no_dotenv`` fixture on ``TestChatProviderIsolation`` blinds.

    This class deliberately does NOT inherit that fixture, so ``.env`` loading
    is exercised for real (``tmp_path`` + a written ``.env`` + importorskip,
    the idiom from ``test_primitives.py``). Asserts the #357 contract: the full
    project ``.env`` crosses into ``environ`` (host propagation for ``.mcp.json``
    ``${VAR}`` refs), ``.env`` beats a stale shell export, and the raw
    ``auth_secret_env`` is carried for proxy providers (FR5).
    """

    def test_dotenv_nonsecret_key_passes_through(self, tmp_path):
        """A non-secret .env key (EPICS_CA_ADDR_LIST) reaches environ — the host
        propagation contract the claude CLI relies on for .mcp.json ${VAR}."""
        pytest.importorskip("dotenv")
        (tmp_path / ".env").write_text("EPICS_CA_ADDR_LIST=192.168.1.10:5064\n")
        spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"})
        environ = {"CBORG_API_KEY": "sk-secret"}

        inject_provider_env(environ, spec, project_dir=tmp_path)

        assert environ["EPICS_CA_ADDR_LIST"] == "192.168.1.10:5064"

    def test_dotenv_secret_beats_stale_shell_export(self, tmp_path):
        """A .env value for the provider's auth secret overrides a stale shell
        export (freshly-configured key wins)."""
        pytest.importorskip("dotenv")
        (tmp_path / ".env").write_text("CBORG_API_KEY=sk-fresh-from-dotenv\n")
        spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"})
        environ = {"CBORG_API_KEY": "sk-stale-shell"}

        inject_provider_env(environ, spec, project_dir=tmp_path)

        assert environ["ANTHROPIC_AUTH_TOKEN"] == "sk-fresh-from-dotenv"

    def test_dotenv_proxy_raw_secret_carried(self, tmp_path):
        """For a proxy provider the raw auth_secret_env (CBORG_API_KEY) is
        carried into environ alongside the CLI auth var — the in-context
        channel-finder MCP subprocess expands ${CBORG_API_KEY} from it (FR5)."""
        pytest.importorskip("dotenv")
        (tmp_path / ".env").write_text("CBORG_API_KEY=sk-fresh\n")
        spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"})
        environ: dict[str, str] = {}

        inject_provider_env(environ, spec, project_dir=tmp_path)

        assert environ["CBORG_API_KEY"] == "sk-fresh"  # raw secret (FR5)
        assert environ["ANTHROPIC_AUTH_TOKEN"] == "sk-fresh"  # CLI auth var


# ── resolve() env_block characterization (#357, Task 1.2) ────────


class TestResolveEnvBlockRegression:
    """Characterization pin: ``resolve().env_block``'s provider and model keys
    are byte-identical to main for every provider (the OTLP block is pinned
    in ``tests/cli/test_telemetry_env.py``), proving the map-driven rewrite is
    a pure refactor (exact key set, order, and values unchanged). If a provider's
    default model IDs are updated, update the snapshot in the same edit.
    """

    def test_env_block_regression_anthropic(self):
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"}, include_telemetry=False)
        assert spec.env_block == {
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-haiku-4-5",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-5",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "claude-opus-5-5",
            "ANTHROPIC_MODEL": "claude-sonnet-5",
        }

    def test_env_block_regression_cborg(self):
        spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"}, include_telemetry=False)
        assert spec.env_block == {
            "ANTHROPIC_BASE_URL": "https://api.cborg.lbl.gov",
            "ENABLE_TOOL_SEARCH": "false",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-haiku-4-5",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-5",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "claude-opus-5",
            "ANTHROPIC_MODEL": "claude-haiku-4-5",
        }

    def test_env_block_regression_als_apg(self):
        # Config names the endpoint the way a deployment's providers.yml does,
        # so what the block carries below is the configured host rather than
        # the one the built-in table ships.
        spec = ClaudeCodeModelResolver.resolve(
            {"provider": "als-apg"},
            {"als-apg": {"base_url": GATEWAY_BASE_URL}},
            include_telemetry=False,
        )
        assert spec.env_block == {
            "ANTHROPIC_BASE_URL": GATEWAY_ORIGIN,
            "ENABLE_TOOL_SEARCH": "false",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-haiku-5-5",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-5-5",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "claude-opus-5-5",
            "ANTHROPIC_MODEL": "claude-sonnet-5-5",
        }

    def test_env_block_regression_custom_provider(self):
        """A custom api.providers entry (proxy base_url with a trailing /v1
        stripped for the Claude-Code-facing var, issue #312)."""
        spec = ClaudeCodeModelResolver.resolve(
            {"provider": "my-lab"},
            {
                "my-lab": {
                    "base_url": "https://proxy.example.com/v1",
                    "default_model": "lab-opus",
                    "models": ["lab-haiku", "lab-sonnet", "lab-opus"],
                }
            },
            include_telemetry=False,
        )
        assert spec.env_block == {
            "ANTHROPIC_BASE_URL": "https://proxy.example.com",
            "ENABLE_TOOL_SEARCH": "false",
            # No Claude model is served, so every alias runs the main model.
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "lab-opus",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "lab-opus",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "lab-opus",
            "ANTHROPIC_MODEL": "lab-opus",
        }

    def test_env_block_regression_key_order_is_map_order(self):
        """The alias-var keys appear in TIER_MODEL_ENV_VARS insertion order
        (haiku→sonnet→opus)."""
        spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"})
        alias_keys = [k for k in spec.env_block if k in set(TIER_MODEL_ENV_VARS.values())]
        assert alias_keys == list(TIER_MODEL_ENV_VARS.values())


# ── Proxy env var warning ────────────────────────────────────────


class TestProxyEnvWarning:
    """``inject_provider_env`` warns on proxy values Claude Code cannot parse.

    Claude Code's runtime rejects any ``*_PROXY`` value lacking a scheme and a
    host and refuses to start; it accepts any parseable URL, including
    non-http schemes like ``socks5://``. The warning must match that contract
    exactly — no false positive on a working SOCKS proxy, no false negative on
    a placeholder — and must never rewrite the value: other consumers of the
    proxy vars (httpx, requests, DuckDB) read the same environment, and
    blanking it would hide the misconfiguration instead of reporting it.

    Every no-warning test also asserts the value landed in ``environ`` — that
    proves the ``.env`` load actually executed, so a silently-skipped code path
    cannot masquerade as a passing negative assertion.
    """

    LOGGER = "osprey.agent_runner.provider_env"

    def _records(self, caplog):
        return [r for r in caplog.records if r.name == self.LOGGER]

    @pytest.mark.parametrize("var", ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"])
    def test_placeholder_from_env_file_warns(self, tmp_path, caplog, var):
        (tmp_path / ".env").write_text(f"{var}=http-proxy\n")
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123"}

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            inject_provider_env(environ, spec, project_dir=tmp_path)

        assert any(var in r.getMessage() for r in self._records(caplog))
        # Pass-through contract: warned about, never rewritten.
        assert environ[var] == "http-proxy"

    @pytest.mark.parametrize(
        ("env_text", "quoted"),
        [
            # urlsplit reads "proxy.corp:3128" as scheme "proxy.corp" with no
            # netloc — exactly the shape Claude Code rejects.
            ("HTTP_PROXY=proxy.corp:3128\n", "proxy.corp:3128"),
            # urlsplit raises ValueError on a malformed IPv6 literal; that must
            # count as invalid, not crash the launch path.
            ("HTTP_PROXY=http://[bad\n", "HTTP_PROXY"),
        ],
        ids=["schemeless-host", "unsplittable-value"],
    )
    def test_invalid_proxy_value_warns(self, tmp_path, caplog, env_text, quoted):
        (tmp_path / ".env").write_text(env_text)
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123"}

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            inject_provider_env(environ, spec, project_dir=tmp_path)

        assert any(quoted in r.getMessage() for r in self._records(caplog))

    def test_shell_export_warns_without_env_file(self, caplog):
        # The check reads environ, not the .env file — a bad value exported in
        # the shell must be reported even with no project .env at all.
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123", "HTTP_PROXY": "http-proxy"}

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            inject_provider_env(environ, spec)

        assert any("HTTP_PROXY" in r.getMessage() for r in self._records(caplog))

    @pytest.mark.parametrize(
        "value",
        [
            # Empty host — WHATWG rejects; urlsplit alone yields a truthy netloc.
            "http://:8080",
            # Non-numeric port — urlsplit defers this until .port is accessed.
            "http://host:notaport",
            # Whitespace in the URL — urlsplit tolerates it, the runtime does not.
            "http://a b.com:8080",
            "http://proxy:8080 trailing garbage",
            # NO_PROXY-style comma list left in a single-URL var.
            "http://proxy:8080,http://other:9090",
            # Protocol-relative — netloc without a scheme; measured rejected
            # ('Invalid proxy URL in HTTPS_PROXY: "//proxy.corp:3128"'), so the
            # scheme half of the predicate must fire even when a netloc exists.
            "//proxy.corp:3128",
        ],
    )
    def test_whatwg_rejected_shapes_warn(self, tmp_path, caplog, value):
        # Each of these makes Claude Code (2.1.214) exit immediately with
        # 'Invalid proxy URL', yet plain urlsplit parses them without complaint
        # — the predicate must stay pinned to the measured runtime behavior.
        (tmp_path / ".env").write_text(f"HTTP_PROXY={value}\n")
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123"}

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            inject_provider_env(environ, spec, project_dir=tmp_path)

        assert any("HTTP_PROXY" in r.getMessage() for r in self._records(caplog))
        # Pass-through contract: warned about, never rewritten.
        assert environ["HTTP_PROXY"] == value

    @pytest.mark.parametrize(
        "value",
        [
            # Userinfo and IPv6 literals are accepted by the runtime and must
            # stay silent — .port must not choke on either netloc shape.
            "http://user:pass@host:8080",
            "http://[::1]:8080",
            # Scheme-agnostic: the runtime accepts any well-formed URL.
            "ftp://bogus",
        ],
    )
    def test_whatwg_accepted_shapes_no_warning(self, tmp_path, caplog, value):
        (tmp_path / ".env").write_text(f"HTTP_PROXY={value}\n")
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123"}

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            inject_provider_env(environ, spec, project_dir=tmp_path)

        assert environ["HTTP_PROXY"] == value  # load ran
        assert self._records(caplog) == []

    @pytest.mark.parametrize(
        "value",
        [
            # Leading/trailing space — WHATWG strips space/C0 controls before
            # parsing; a realistic copy-paste artifact in a shell export.
            " http://proxy:8080",
            "http://proxy:8080 ",
            # Internal tab — WHATWG removes tab/CR/LF anywhere before parsing.
            "http://pro\txy:8080",
            # Space in the path — WHATWG percent-encodes it; only whitespace
            # in the scheme/authority is fatal to the runtime.
            "http://proxy:8080/a b",
        ],
    )
    def test_whatwg_whitespace_tolerated_shapes_no_warning(self, caplog, value):
        # Set via environ (shell-export style) so the dotenv parser's own
        # whitespace handling cannot mask what the predicate sees.
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123", "HTTP_PROXY": value}

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            inject_provider_env(environ, spec)

        assert environ["HTTP_PROXY"] == value  # pass-through, never rewritten
        assert self._records(caplog) == []

    @pytest.mark.parametrize(
        ("env_text", "var", "value"),
        [
            (
                "HTTP_PROXY=http://proxy.example.com:8080\n",
                "HTTP_PROXY",
                "http://proxy.example.com:8080",
            ),
            # Claude Code starts fine with a SOCKS proxy; warning on it would tell
            # a site with a real socks5 proxy, on every launch, that their agent
            # will refuse to start.
            (
                "HTTPS_PROXY=socks5://127.0.0.1:1080\n",
                "HTTPS_PROXY",
                "socks5://127.0.0.1:1080",
            ),
        ],
        ids=["http-url", "socks5-proxy"],
    )
    def test_valid_proxy_no_warning(self, tmp_path, caplog, env_text, var, value):
        (tmp_path / ".env").write_text(env_text)
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123"}

        with caplog.at_level(logging.WARNING, logger=self.LOGGER):
            inject_provider_env(environ, spec, project_dir=tmp_path)

        assert environ[var] == value  # load ran
        assert self._records(caplog) == []


# ── Spend attribution through a LiteLLM gateway ──────────────────


class TestSpendAttributionEnv:
    """``inject_provider_env`` stamps the acting identity onto the agent's
    requests when the provider is fronted by a LiteLLM gateway, and leaves
    ``ANTHROPIC_CUSTOM_HEADERS`` alone otherwise."""

    def test_builtin_litellm_providers_carry_gateway(self):
        assert ClaudeCodeModelResolver.resolve({"provider": "als-apg"}, _ALS_APG).gateway == (
            "litellm"
        )
        assert ClaudeCodeModelResolver.resolve({"provider": "cborg"}).gateway == "litellm"

    def test_direct_provider_has_no_gateway(self):
        assert ClaudeCodeModelResolver.resolve({"provider": "anthropic"}).gateway is None

    def test_custom_provider_declares_gateway(self):
        providers = {
            "my-gw": {
                "base_url": "https://gw.example/v1",
                "gateway": "litellm",
                "default_model": "s",
                "models": ["h", "s", "o"],
            }
        }
        spec = ClaudeCodeModelResolver.resolve({"provider": "my-gw"}, providers)
        assert spec.gateway == "litellm"

    def test_inject_sets_identity_headers_for_gateway(self, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        spec = ClaudeCodeModelResolver.resolve({"provider": "als-apg"}, _ALS_APG)
        environ = {"ALS_APG_API_KEY": "sk-secret"}

        inject_provider_env(environ, spec)

        assert environ["ANTHROPIC_CUSTOM_HEADERS"] == (
            "x-litellm-end-user-id: alice\nx-litellm-tags: osprey,surface:terminal"
        )

    def test_inject_keeps_operator_headers(self, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        spec = ClaudeCodeModelResolver.resolve({"provider": "cborg"})
        environ = {
            "CBORG_API_KEY": "sk-secret",
            "ANTHROPIC_CUSTOM_HEADERS": "X-Corp-Trace: abc123",
        }

        inject_provider_env(environ, spec)

        lines = environ["ANTHROPIC_CUSTOM_HEADERS"].splitlines()
        assert lines[0] == "X-Corp-Trace: abc123"
        assert "x-litellm-end-user-id: alice" in lines

    def test_inject_leaves_direct_provider_alone(self, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        spec = ClaudeCodeModelResolver.resolve({"provider": "anthropic"})
        environ = {"ANTHROPIC_API_KEY": "secret-123"}

        inject_provider_env(environ, spec)

        assert "ANTHROPIC_CUSTOM_HEADERS" not in environ


# ── Image declaration on the provider entry ──────────────────────

#: A local model server's entry as a site writes it, with no image declaration.
_LOCAL_SERVER_ENTRY = {
    "base_url": "http://127.0.0.1:8000/v1",
    "default_model": "m",
    "models": ["m"],
}


class TestImageDeclaration:
    """``ClaudeCodeModelSpec.supports_images`` carries the provider entry's own
    ``supports_images``, or ``None`` when the entry leaves it to the adapter."""

    def test_an_entry_that_says_nothing_leaves_it_to_the_adapter(self):
        spec = ClaudeCodeModelResolver.resolve({"provider": "vllm"}, {"vllm": _LOCAL_SERVER_ENTRY})
        assert spec.supports_images is None

    @pytest.mark.parametrize("declared", [True, False])
    def test_the_entry_declaration_is_carried(self, declared):
        providers = {"vllm": {**_LOCAL_SERVER_ENTRY, "supports_images": declared}}
        spec = ClaudeCodeModelResolver.resolve({"provider": "vllm"}, providers)
        assert spec.supports_images is declared

    def test_a_declaration_that_is_not_true_or_false_is_refused(self):
        providers = {"vllm": {**_LOCAL_SERVER_ENTRY, "supports_images": "yes"}}
        with pytest.raises(ValueError, match=r"api\.providers\.vllm\.supports_images"):
            ClaudeCodeModelResolver.resolve({"provider": "vllm"}, providers)
