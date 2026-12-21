"""Tests for the AmSC Model Access Gateway provider and its routing header.

A model id with a vendor suffix (``<model>@<vendor>``) sends that vendor in
``X-AmSC-MAG-Provider``; a bare id sends no header and MAG picks the vendor.
These tests check that mapping, that the LiteLLM call paths (completion,
health check) send the header (the translation proxy's tests live with the
proxy), and that the retired
``amsc-i2`` name is refused with a pointer to ``amsc-mag`` (chat, health check,
embedding modules, agent launch). Nothing here touches the network.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from osprey.models.provider_registry import retired_provider_notice
from osprey.models.providers.amsc_mag import MAG_PROVIDER_HEADER, AMSCMAGProviderAdapter
from osprey.models.providers.base import BaseProvider
from osprey.models.providers.litellm_adapter import (
    check_litellm_health,
    execute_litellm_completion,
)

_URL = "https://mag.example/v1"


class TestVendorMapping:
    @pytest.mark.parametrize(
        ("model_id", "vendor"),
        [
            ("gpt-6-luna@openai", "openai"),
            ("gpt-6-luna@microsoft", "microsoft"),
            ("claude-sonnet-5-5@google", "google"),
            ("claude-sonnet-5-5@amazon", "amazon"),
            ("nomic-embed-text@cborg", "cborg"),
        ],
    )
    def test_a_pinned_id_names_its_vendor(self, model_id, vendor):
        assert AMSCMAGProviderAdapter.request_headers(model_id) == {MAG_PROVIDER_HEADER: vendor}

    @pytest.mark.parametrize(
        "model_id", ["claude-sonnet-5-5", "gpt-6-luna", "gemini-3.8-flash", "model@nowhere"]
    )
    def test_a_bare_or_unknown_pin_sends_no_header(self, model_id):
        assert AMSCMAGProviderAdapter.request_headers(model_id) == {}

    @pytest.mark.parametrize(
        ("model_id", "fixed"),
        [
            ("claude-sonnet-5-5@Google", "claude-sonnet-5-5@google"),
            ("gpt-6-luna@openai ", "gpt-6-luna@openai"),
        ],
    )
    def test_a_miswritten_suffix_sends_no_header_and_warns_once(self, model_id, fixed, caplog):
        import osprey.models.providers.amsc_mag as amsc_mag

        amsc_mag._warn_miswritten_suffix.cache_clear()
        with caplog.at_level("WARNING", logger=amsc_mag.__name__):
            assert AMSCMAGProviderAdapter.request_headers(model_id) == {}
            assert AMSCMAGProviderAdapter.request_headers(model_id) == {}

        warnings = [r for r in caplog.records if r.name == amsc_mag.__name__]
        assert len(warnings) == 1
        assert repr(fixed) in warnings[0].getMessage()

    def test_a_provider_that_declares_nothing_sends_no_header(self):
        assert BaseProvider.request_headers("gpt-6-luna") == {}

    def test_no_request_carries_a_temperature(self):
        assert AMSCMAGProviderAdapter.accepts_temperature("gpt-6-luna") is False


class TestLiteLLMCallPaths:
    @patch("osprey.models.providers.litellm_adapter.litellm")
    def test_a_completion_names_the_vendor_beside_the_attribution(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("OSPREY_TERMINAL_USER", "alice")
        mock_litellm.completion.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="hi", tool_calls=None))]
        )

        execute_litellm_completion(
            provider="amsc-mag",
            message="hi",
            model_id="gpt-6-luna@openai",
            api_key="k",
            base_url=_URL,
        )

        kwargs = mock_litellm.completion.call_args.kwargs
        assert kwargs["model"] == "openai/gpt-6-luna@openai"
        assert kwargs["api_base"] == _URL
        assert kwargs["user"] == "alice"
        assert kwargs["extra_headers"] == {
            "x-litellm-tags": "osprey,surface:terminal",
            MAG_PROVIDER_HEADER: "openai",
        }
        assert "temperature" not in kwargs

    @patch("osprey.models.providers.litellm_adapter.litellm")
    def test_the_health_probe_names_the_vendor(self, mock_litellm):
        ok, _ = check_litellm_health("amsc-mag", "k", _URL, model_id="claude-haiku-5-5@google")

        assert ok
        assert mock_litellm.completion.call_args.kwargs["extra_headers"] == {
            MAG_PROVIDER_HEADER: "google"
        }


class TestTheRetiredName:
    def test_the_notice_names_the_replacement_and_its_key(self):
        notice = retired_provider_notice("amsc-i2")
        assert notice is not None
        assert "amsc-mag" in notice
        assert "AMSC_MAG_API_KEY" in notice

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
