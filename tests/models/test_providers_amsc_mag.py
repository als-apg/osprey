"""Tests for the AmSC Model Access Gateway provider.

A model id with a cloud suffix (``<model>@<vendor>``) goes upstream as written,
since MAG reads the cloud from it. These tests check that, that no request
carries a temperature, and that ``amsc-i2``, a name no longer built in, is
refused like any other unknown one (chat, health check, embedding modules, agent
launch). Nothing here touches the network.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from osprey.models.provider_registry import get_provider_registry
from osprey.models.providers.amsc_mag import AMSCMAGProviderAdapter
from osprey.models.providers.litellm_adapter import execute_litellm_completion

_URL = "https://mag.example/v1"


class TestRequests:
    def test_no_request_carries_a_temperature(self):
        assert AMSCMAGProviderAdapter.accepts_temperature("gpt-6-luna") is False

    @patch("osprey.models.providers.litellm_adapter.litellm")
    def test_a_pinned_id_goes_upstream_as_written_with_the_attribution(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        mock_litellm.completion.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="hi", tool_calls=None))]
        )

        execute_litellm_completion(
            provider="amsc-mag",
            message="hi",
            model_id="claude-haiku-5-5@amazon",
            api_key="k",
            base_url=_URL,
            temperature=0.0,
        )

        kwargs = mock_litellm.completion.call_args.kwargs
        assert kwargs["model"] == "openai/claude-haiku-5-5@amazon"
        assert kwargs["api_base"] == _URL
        assert kwargs["user"] == "alice"
        assert kwargs["extra_headers"] == {"x-litellm-tags": "osprey,surface:terminal"}
        assert "temperature" not in kwargs


@pytest.mark.parametrize("name", ["amsc-i2", "no-such-gateway"])
class TestAnUnknownName:
    def test_the_registry_does_not_hold_it(self, name):
        assert get_provider_registry().get_provider(name) is None

    def test_a_chat_call_is_refused(self, name):
        from osprey.models.completion import get_chat_completion

        with pytest.raises(ValueError, match=f"^Unknown provider: {name}$"):
            get_chat_completion("hi", provider=name, model_id="claude-haiku")

    async def test_the_health_canary_warns(self, name):
        from osprey.health.models import Status
        from osprey.health.probes import ProbeContext
        from osprey.health.probes.provider_canary import run
        from osprey.health.runtime import HealthRuntime

        ctx = ProbeContext(runtime=HealthRuntime({}), config={"api": {"providers": {}}})
        result = await run({"name": name}, ctx)

        assert (result.status, result.message) == (Status.WARNING, "Unknown provider")

    def test_an_embedding_module_is_refused(self, name):
        from osprey.services.ariel_search.enhancement.provider_resolver import resolve_provider
        from osprey.services.ariel_search.exceptions import ModuleConfigError

        key = "ariel.enhancement_modules.text_embedding.provider"
        with pytest.raises(ModuleConfigError, match=f"'{name}' is not a provider that serves"):
            resolve_provider(name, provider_key=key, default=None)

    def test_the_agent_launch_is_refused(self, name):
        from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

        with pytest.raises(ValueError, match=f"^Unknown Claude Code provider '{name}'"):
            ClaudeCodeModelResolver.resolve({"provider": name}, {})
