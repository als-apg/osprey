"""Tests for the AmSC Model Access Gateway provider.

A model id with a cloud suffix (``<model>@<vendor>``) goes upstream as written,
since MAG reads the cloud from it. These tests check that, that no request
carries a temperature, and that the retired ``amsc-i2`` name is refused with a
pointer to ``amsc-mag`` (chat, health check, embedding modules, agent launch).
Nothing here touches the network.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from osprey.models.provider_registry import retired_provider_notice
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


class TestTheRetiredName:
    def test_the_notice_names_the_replacement_and_its_key(self):
        notice = retired_provider_notice("amsc-i2")
        assert notice is not None
        assert "amsc-mag" in notice
        assert "AMSC_MAG_API_KEY" in notice
        assert "claude-sonnet-5-5" in notice

    def test_a_chat_call_naming_it_is_refused_with_the_notice(self):
        from osprey.models.completion import get_chat_completion

        with pytest.raises(ValueError, match="amsc-mag"):
            get_chat_completion("hi", provider="amsc-i2", model_id="claude-haiku")

    async def test_the_health_canary_reports_the_notice(self):
        from osprey.health.models import Status
        from osprey.health.probes import ProbeContext
        from osprey.health.probes.provider_canary import run
        from osprey.health.runtime import HealthRuntime

        # An api.providers block left by an old build must not turn it into a skip.
        config = {"api": {"providers": {"amsc-i2": {"base_url": "https://i2.example/v1"}}}}
        ctx = ProbeContext(runtime=HealthRuntime({}), config=config)
        result = await run({"name": "amsc-i2"}, ctx)

        assert result.status is Status.WARNING
        assert result.message == retired_provider_notice("amsc-i2")

    def test_an_embedding_module_naming_it_is_refused_with_the_notice(self):
        from osprey.services.ariel_search.enhancement.provider_resolver import resolve_provider
        from osprey.services.ariel_search.exceptions import ModuleConfigError

        key = "ariel.enhancement_modules.text_embedding.provider"
        with pytest.raises(ModuleConfigError, match="amsc-mag"):
            resolve_provider("amsc-i2", provider_key=key, default=None)

    def test_the_agent_launch_is_refused_with_the_notice(self):
        from osprey.agent_runner.provider_env import ClaudeCodeModelResolver

        api_providers = {"amsc-i2": {"base_url": "https://i2.example/v1"}}
        with pytest.raises(ValueError, match="amsc-mag"):
            ClaudeCodeModelResolver.resolve({"provider": "amsc-i2"}, api_providers)
